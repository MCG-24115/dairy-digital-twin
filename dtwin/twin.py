"""The digital twin proper: observation, state estimation, calibration, prediction, decision.

Physical side ("reality"): an actor Engine with hidden true parameters (they differ from
the nominal values the twin starts with) and, optionally, real Pune weather replayed as
its heat regime.

Observation interface (``observe_reports``). The twin never reads the Engine's internals
except through this function. Every quantity the twin uses has one status:

* measured  - the brand's own systems, exact: plant stock, powder, cash, reefers, the
              loads on the road, every order it received, its own production, its own
              Monday plan and Thursday flag, weather / festival / flood / hub-failure /
              rival-promotion flags (public or own events).
* reported  - shop and partner reports with multiplicative noise (2 % by default):
              kirana stock by age per hub (R12 -> U7), kirana sales per hub, dark-store,
              warehouse/shelf and Mumbai stock, and their sales.
* estimated - the twin's own stocks, propagated by its stock-and-flow model and never
              overwritten: loyal / app / rival households, Mumbai household pools,
              shopkeeper caution, shop sales memory, partners' smoothed demand, the
              3-day fill (needs demand, which nobody observes), collection shortfall,
              and the demand level (calibrated from sales).
* hidden    - never available: true demand including lost sales, each shop's caution
              and memory, ward weakness, per-household demand.

Digital side: the stock-and-flow port (sfd.py). ``TwinState`` keeps one SFD instance
that is advanced day by day with the observed drivers and the action actually applied,
re-synced every Monday on the measured and reported stocks only, and calibrated on
observed sales (``Demand scale`` multiplies per-household demand). It is used to

* predict the next 7 days (fidelity is logged against what reality then does), and
* choose the Monday action by simulating candidate actions 14 days ahead (Twin-MPC),
  which is sent back to reality: the closed loop that makes it a twin and not a model.

``sync_sfd`` is the earlier full-state copy. It reads hidden states (caution, memory,
household pools) and is kept only as the labelled "oracle" benchmark.
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from .config import CURD, DAYS_PER_YEAR, NHUB, PRODUCTS, Params
from .policies import Habit, heat_aware_action
from .sfd import SFD

OTHER = [0, 2, 3]
_SPREAD = None

OBSERVABILITY = [
    # quantity, status, source, noise
    ("Plant stock, powder, cash, reefers, loads on the road", "measured", "brand ERP / fleet", "none"),
    ("Orders received from kiranas (per hub), dark stores, warehouse, Mumbai", "measured", "order book", "none"),
    ("Production, Monday plan, Thursday flag, action applied", "measured", "brand", "none"),
    ("Heat wave, festival, supply stress, flood / route, hub failure, rival promotion", "measured",
     "IMD, calendar, own events", "none"),
    ("Kirana stock by age per hub", "reported", "shop stock reports R12 -> hub reports U7", "2 % lognormal per hub"),
    ("Kirana sales per hub (daily)", "reported", "hub reports U7", "2 % lognormal per hub-week"),
    ("Dark-store, warehouse + supermarket shelf, Mumbai shelf stock", "reported", "partner reports",
     "2 % lognormal"),
    ("Loyal / app / rival households, Mumbai pools", "estimated", "twin's own SFD stocks", "-"),
    ("Shopkeeper caution, shop sales memory, partners' smoothed demand", "estimated", "twin's own SFD stocks", "-"),
    ("3-day kirana fill, collection shortfall", "estimated", "twin's own SFD stocks", "-"),
    ("Demand level (per-household demand)", "estimated", "calibrated on observed sales", "-"),
    ("True demand incl. lost sales, each shop's caution and memory, ward weakness", "hidden", "-", "-"),
]


def _spread():
    global _SPREAD
    if _SPREAD is None:
        from .calibrate import load_spread
        _SPREAD = load_spread()
    return _SPREAD          # milk, paneer, butter -> the SFD's "Other" group


def group2(x: np.ndarray) -> np.ndarray:
    """[..., 4 products] -> [..., 2 groups] (Curd, Other)."""
    x = np.asarray(x, float)
    return np.stack([x[..., CURD], x[..., OTHER].sum(-1)], -1)


def by_hub(e, x_shop: np.ndarray) -> np.ndarray:
    out = np.zeros((NHUB,) + x_shop.shape[1:])
    np.add.at(out, e.shop_hub, x_shop)
    return out


def by_hub_ds(e, x: np.ndarray) -> np.ndarray:
    out = np.zeros((NHUB,) + x.shape[1:])
    np.add.at(out, e.ds_hub, x)
    return out


def sfd_params_for(e, demand_scale: float = 1.0, tp: Params | None = None) -> dict:
    """SFD parameters for the twin. ``tp`` = the twin's own (nominal) parameters; when given,
    the twin does not see reality's hidden values (demand per household, ward weakness).
    The hub risk ranking is the brand's own (it decides which hubs get a second drop)."""
    p = tp or e.p
    weak = np.array([e.weakness[h * 3:(h + 1) * 3].mean() for h in range(NHUB)]) if tp is None else np.ones(NHUB)
    pc = p.arr("per_capita")
    hm, fm = p.arr("heat_mult"), p.arr("festival_mult")
    w_other = pc[OTHER] / pc[OTHER].sum()
    mpu = p.arr("milk_per_unit")
    wp = p.wholesale
    proc = p.arr("processing") * p.scale
    return {
        "Hub share": np.asarray(p.hub_share, float) / np.sum(p.hub_share),
        "Ward weakness": weak,
        "Hub risk rank": e.hub_risk_rank.astype(float),
        "Per household units": group2(pc) * demand_scale,
        "Heat demand multiplier": np.array([hm[CURD], (hm[OTHER] * w_other).sum()]),
        "Festival demand multiplier": np.array([fm[CURD], (fm[OTHER] * w_other).sum()]),
        "Milk per unit": np.array([mpu[CURD], (mpu[OTHER] * w_other).sum()]),
        "Wholesale price": np.array([wp[CURD], (wp[OTHER] * w_other).sum()]),
        "Processing cost": np.array([proc[CURD], (proc[OTHER] * w_other).sum()]),
        "Base milk collection": p.milk_base, "Kiranas": float(p.n_kirana),
        "Initial kirana households": p.households_kirana,
        "Native app households total": p.households_app_native,
        "Supermarket households": p.households_supermarket,
        "Initial Mumbai households": p.mumbai_households,
        "Battery fridge share": p.battery_share, "Returns policy": float(p.returns_policy),
        "Normal cut chance": p.p_cut_normal, "Heat cut chance": p.p_cut_heat,
        "Reefer fleet": float(p.reefers),
        "Rival return rate": p.p_rival_return,
        "Demand spread": _spread(),                      # fitted to the engine (calibrate.py)
    }


# ====================================================================== observation interface
def observe_reports(e, rng=None, noise: float = 0.02) -> dict:
    """Everything the twin may read about reality at the current day (see module docstring).
    Measured values are exact; reported values carry lognormal noise."""
    rng = rng or np.random.default_rng([e.seed, 77, e.t])
    nz = (lambda shape: rng.lognormal(-noise ** 2 / 2, noise, shape)) if noise > 0 else (lambda shape: np.ones(shape))
    t, lg = e.t, e.log
    lo = max(0, t - 7)
    R = dict(t=t)
    # ---- measured
    R["plant"] = group2(e.plant.sum(-1))
    R["powder"], R["cash"] = e.powder, e.cash
    R["working"], R["broken"] = float(e.working), float(e.broken)
    R["held"] = group2(e.held.sum(-1))
    R["arriving"] = group2(e.arriving.sum(-1))
    R["kir_orders_hub"] = group2(by_hub(e, e.korder))
    R["ds_orders_hub"] = group2(by_hub_ds(e, e.dsorder))
    R["mt_orders"] = group2(e.mtorder)
    R["mum_orders"] = group2(e.mumorder)
    R["orders7"] = group2(np.mean(e.week_orders, 0)) if e.week_orders else None
    R["production7"] = group2(lg["production"][lo:t].mean(0)) if t > 0 else None
    R["heat"], R["fest"], R["stress"], R["promo"] = e.heat, e.fest, e.stress, e.promo
    R["thursday"] = float(e.thursday)
    # ---- reported (noisy)
    kst = by_hub(e, e.kst) * nz((NHUB, 1, 1))                     # [5, 4, A]
    stage_curd = np.clip(np.arange(kst.shape[-1]), 1, 4)
    stage_oth = np.clip(np.arange(kst.shape[-1]), 1, 2)
    ages = {}
    for s in (1, 2, 3, 4):
        curd = kst[:, CURD, stage_curd == s].sum(-1)
        oth = kst[:, OTHER][:, :, stage_oth == s].sum((1, 2)) if s <= 2 else np.zeros(NHUB)
        ages[s] = np.stack([curd, oth], -1)
    R["kir_stock_ages"] = ages
    R["ds_stock"] = group2(by_hub_ds(e, e.dsst.sum(-1))) * nz((NHUB, 1))
    R["mt_stock"] = group2(e.mt_w.sum(-1) + e.mt_s.sum(-1)) * nz(1)
    R["mum_shelf"] = group2(e.mum.sum(-1)) * nz(1)
    # kirana sales per hub, last 7 days (hub reports), one noise draw per hub for the week
    R["kir_sales_days"] = (lg["h_kir_sold"][lo:t] * nz((1, NHUB))) if t > 0 else np.zeros((0, NHUB))
    return R


def _day_drivers(e, d: int, tp: Params | None = None) -> tuple[dict, dict]:
    """Observed drivers of day d: (exo for SFD.step, parameter overrides for that day). Rates come from
    the twin's own parameters ``tp`` (never reality's): the crunch flag is announced, its rate is not."""
    q = tp or Params()
    lg = e.log
    flood = float(lg["flood"][d])
    exo = {"Heat wave": float(lg["heat"][d]), "Festival": float(lg["festival"][d]),
           "Supply stress": float(lg["stress"][d]), "Flood": flood,
           "Demand multiplier": day_mult(e, d, q, forecast=False)}
    if flood:
        exo["Route capacity share"] = float(lg["route"][d])
    P = {"Rival promotion start": float(d), "Rival promotion length": float(lg["promo"][d]),
         "Normal reefer failure rate": q.reefer_fail_crunch if lg["crunch"][d] else q.reefer_fail,
         "Reefer crunch length": 0.0, "Curd spike length": 0.0}
    hf = lg["h_failed"][d]
    if hf.any():
        P.update({"Failed hub": float(np.argmax(hf) + 1), "Hub failure start": float(d), "Hub failure length": 1.0})
    else:
        P["Failed hub"] = 0.0
    week = (d % 364) // 7
    if d >= e.warmup_days and week in e.sc.curd_spike_weeks:
        P.update({"Curd spike start": float(d), "Curd spike length": 1.0})
    return exo, P


def group_mult(q: Params, m4: np.ndarray) -> np.ndarray:
    """4-product multiplier -> the SFD's (Curd, Other), Other weighted by per-household demand."""
    pc = q.arr("per_capita")
    w = pc[OTHER] / pc[OTHER].sum()
    return np.array([m4[CURD], float((m4[OTHER] * w).sum())])


def day_mult(e, d: int, q: Params, forecast: bool) -> np.ndarray:
    """The twin's demand multiplier for day d (Curd, Other): measured tmax for past days, the week's
    forecast (Monday's 7-day tmax) for this week, climatology beyond; public festival calendar; weekday."""
    from .engine import demand_multiplier
    if not forecast:
        tmax, fest = float(e.log["tmax"][d]), float(e.log["festival"][d])
    else:
        wk0 = e.t - e.t % 7
        tmax = float(e.week_tmax[d - wk0]) if wk0 <= d < wk0 + 7 else float(e.clim_mean[d % DAYS_PER_YEAR])
        fest = float((d % DAYS_PER_YEAR) // 7 in e.fest_weeks.get(e.cal_year(d), frozenset())) \
            if q.festival_calendar and e.fest_weeks else float(e.fest)
    return group_mult(q, demand_multiplier(q, tmax, fest, d % 7))


def _lever_params(action: dict, thursday_on: float) -> dict:
    return {"Heat aware rule": 0.0, "Forecast mode": float(action["forecast"]),
            "Volume margin": float(action["margin"]), "Kiranas first lever": float(action["kfirst"]),
            "Second drop hubs": float(action["second"]), "Mumbai divert": float(action["divert"]),
            "Thursday check on": thursday_on}


class TwinState:
    """The twin's own stock-and-flow state.

    mode = "synced"   : re-synced every Monday on measured + reported stocks (observable only)
           "open loop": synced once (first call), afterwards only propagated with observed drivers
           "oracle"   : full-state copy of the engine every Monday (reads hidden states; benchmark)
    """

    def __init__(self, tp: Params | None = None, mode: str = "synced", calibrate: bool = True, gain: float = 0.3,
                 noise: float = 0.02):
        self.tp, self.mode, self.calibrate, self.gain, self.noise = tp, mode, calibrate, gain, noise
        self.m: SFD | None = None
        self.demand_scale = 1.0
        self.action = dict(forecast=0, margin=0.05, kfirst=0, second=0, divert=0)
        self.calib_rows = []
        self.base_phu = None

    # ---------------------------------------------------------------- propagate with observed drivers
    def _advance(self, e) -> np.ndarray:
        """Step the twin from its own day to e.t; returns its predicted kirana sales per day per hub."""
        out = []
        while self.m.t < e.t:
            d = self.m.t
            exo, P = _day_drivers(e, d, self.tp)
            P.update(_lever_params(self.action, 0.0))
            if e.log["thursday"][d]:                      # the Thursday flag is the brand's own, measured
                P.update({"Kiranas first lever": 1.0, "Second drop hubs": 5.0})
            self.m.P.update({k: (np.asarray(v, float) if isinstance(v, (list, tuple, np.ndarray)) else float(v))
                             for k, v in P.items()})
            V = self.m.step(exo=exo)
            out.append(V["Kirana sales"].sum(1))
        return np.array(out).reshape(-1, NHUB)

    def _apply_reports(self, R: dict):
        S = self.m.S
        S["Plant stock"] = R["plant"].copy()
        for s in (1, 2, 3, 4):
            S[f"Kirana stock age {s}"] = R["kir_stock_ages"][s].copy()
        S["Dark store stock"] = R["ds_stock"].copy()
        S["Modern trade stock"] = R["mt_stock"].copy()
        # 'arriving' trucks are shelved first thing tomorrow, so they count as Mumbai shelf stock
        S["Mumbai shelf"] = R["mum_shelf"] + R["arriving"]
        S["In transit to Mumbai"] = R["held"] + 1e-9
        S["Cash"], S["Powder stock"] = R["cash"], R["powder"]
        S["Working reefers"], S["Broken reefers"] = R["working"], R["broken"]
        if R["orders7"] is not None:
            S["Smoothed plant orders"] = R["orders7"].copy()
        S["Hub orders yesterday"] = R["kir_orders_hub"].copy()
        S["Dark store request"] = R["ds_orders_hub"].copy()
        S["Modern trade request"] = R["mt_orders"].copy()
        S["Mumbai request smooth"] = R["mum_orders"].copy()
        if R["production7"] is not None:
            S["Average production"] = R["production7"].copy()
        S["Heat at Monday"] = float(R["heat"])
        S["Thursday sample"] = R["thursday"]

    def _set_scale(self):
        self.m.P["Per household units"] = self.base_phu * self.demand_scale

    def update(self, e, R: dict | None = None):
        """Bring the twin to today (Monday): propagate, calibrate on observed sales, re-sync."""
        R = R if R is not None else observe_reports(e, noise=self.noise)
        if self.mode == "oracle":
            self.m = sync_sfd(e, demand_scale=1.0, tp=self.tp, horizon=0)
            return
        if self.m is None:
            self.m = SFD(overrides=sfd_params_for(e, 1.0, self.tp))
            self.base_phu = self.m.P["Per household units"].copy()
            self.m.t = e.t
            self._apply_reports(R)
            return
        pred = self._advance(e)
        if self.calibrate and len(pred) and len(R["kir_sales_days"]) == len(pred):
            obs, prd = float(R["kir_sales_days"].sum()), float(pred.sum())
            ratio = float(np.clip(obs / max(1.0, prd), 0.8, 1.25))
            # sales are censored by stockouts on both sides (the SFD predicts sales, not demand), so
            # the fixed point ratio = 1 is the demand level that reproduces the observed sales
            self.demand_scale *= 1 + self.gain * (ratio - 1)
            self._set_scale()
            self.calib_rows.append(dict(t=e.t, observed=obs, predicted=prd, ratio=ratio,
                                        demand_scale=self.demand_scale))
        if self.mode == "synced":
            self._apply_reports(R)

    def set_action(self, action: dict):
        self.action = dict(action)

    # ---------------------------------------------------------------- predict
    def plan_model(self, e, action: dict, horizon: int) -> SFD:
        """Copy of the twin with the candidate action and regimes held at today's value
        (certainty equivalent) over the horizon."""
        m = copy.deepcopy(self.m)
        t = e.t
        P = {"Heat wave start": float(t), "Heat wave length": float(horizon if e.heat else 0),
             "Festival start": float(t), "Festival length": float(horizon if e.fest else 0),
             "Supply stress start": float(t), "Supply stress length": float(horizon if e.stress else 0),
             "Curd spike length": 0.0,
             "Rival promotion start": float(t), "Rival promotion length": float(horizon if e.promo else 0),
             "Reefer crunch length": 0.0}
        lg = e.log
        if e.flood_today:                                # flood today: the ANNOUNCED closure length is used
            fl = e.sc.flood or (0, 7)
            P["Flood start"], P["Flood length"] = float(t - e.flood_day_in), float(fl[1])
        else:
            P["Flood length"] = 0.0
        q = self.tp or Params()                            # the twin's nominal rates, not reality's
        P["Normal reefer failure rate"] = q.reefer_fail_crunch if (t > 0 and lg["crunch"][t - 1]) else q.reefer_fail
        if e.hub_failed.any():
            P.update({"Failed hub": float(np.argmax(e.hub_failed) + 1), "Hub failure start": float(t),
                      "Hub failure length": float(horizon)})
        else:
            P["Failed hub"] = 0.0
        P.update(_lever_params(action, 1.0))
        m.P.update({k: (np.asarray(v, float) if isinstance(v, (list, tuple, np.ndarray)) else float(v))
                    for k, v in P.items()})
        return m

    def simulate(self, e, action: dict, horizon: int = 14) -> tuple[float, pd.DataFrame]:
        q = self.tp or Params()
        exo = [{"Demand multiplier": day_mult(e, e.t + i, q, forecast=True)} for i in range(horizon)]
        return _rollout(self.plan_model(e, action, horizon), horizon, exo)


def _rollout(m: SFD, horizon: int, exo: list | None = None) -> tuple[float, pd.DataFrame]:
    rows, total = [], 0.0
    for i in range(horizon):
        V = m.step(exo=exo[i] if exo else None)
        total += V["Reward rate"]
        rows.append(dict(t=m.t - 1, kir_sales=float(V["Kirana sales"].sum()), kir_dem=float(V["Kirana demand"].sum()),
                         pune_fill=V["Pune kirana fill"], mum_sales=float(V["Mumbai sales"].sum()),
                         mum_dem=float(V["Mumbai demand"].sum()), kir_waste=float(V["Kirana waste"].sum()),
                         plant_stock=float(V["Plant stock"].sum()), cash=V["Cash"],
                         production=float(V["Production"].sum())))
    return total, pd.DataFrame(rows)


# ====================================================================== oracle full-state sync (benchmark)
def sync_sfd(e, demand_scale: float = 1.0, noise: float = 0.0, rng=None, horizon: int = 14,
             action: dict | None = None, tp: Params | None = None) -> SFD:
    """ORACLE: build an SFD whose stocks equal the engine's state at the current day, including
    hidden states no report contains (caution, sales memory, household pools). Exogenous regimes
    are held at their current value over the horizon (certainty equivalent). Benchmark only."""
    rng = rng or np.random.default_rng(0)
    nz = (lambda shape: rng.lognormal(-noise ** 2 / 2, noise, shape)) if noise > 0 else (lambda shape: 1.0)
    t = e.t
    P = sfd_params_for(e, demand_scale, tp)
    P["Heat wave start"], P["Heat wave length"] = float(t), float(horizon if e.heat else 0)
    P["Festival start"], P["Festival length"] = float(t), float(horizon if e.fest else 0)
    P["Supply stress start"], P["Supply stress length"] = float(t), float(horizon if e.stress else 0)
    P["Curd spike length"] = 0.0
    P["Rival promotion start"], P["Rival promotion length"] = float(t), float(horizon if e.promo else 0)
    fl = e.sc.flood
    if e.flood_today:
        P["Flood start"], P["Flood length"] = float(t - (e.doy() - fl[0])), float(fl[1])
    else:
        P["Flood length"] = 0.0
    rc = e.sc.reefer_crunch
    crunch = e.in_eval() and bool(rc) and rc[0] <= e.doy() < rc[0] + rc[1]
    P["Normal reefer failure rate"] = e.p.reefer_fail_crunch if crunch else e.p.reefer_fail
    P["Reefer crunch length"] = 0.0
    if e.hub_failed.any():
        P["Failed hub"] = float(np.argmax(e.hub_failed) + 1)
        P["Hub failure start"], P["Hub failure length"] = float(t), float(horizon)
    else:
        P["Failed hub"] = 0.0
    if action is not None:
        P.update(_lever_params(action, 1.0))
    m = SFD(overrides=P)
    S = m.S
    S["Plant stock"] = group2(e.plant.sum(-1))
    kst = by_hub(e, e.kst) * nz((NHUB, 1, 1))
    stage_curd = np.clip(np.arange(kst.shape[-1]), 1, 4)
    stage_oth = np.clip(np.arange(kst.shape[-1]), 1, 2)
    for s in (1, 2, 3, 4):
        curd = kst[:, CURD, stage_curd == s].sum(-1)
        oth = kst[:, OTHER][:, :, stage_oth == s].sum((1, 2)) if s <= 2 else np.zeros(NHUB)
        S[f"Kirana stock age {s}"] = np.stack([curd, oth], -1)
    S["Loyal households"] = e.loyal.copy()                      # hidden in reality
    S["App households"] = e.app_native + e.migrant              # hidden in reality
    S["Rival households"] = e.rival.copy()                      # hidden in reality
    S["Dark store stock"] = group2(by_hub_ds(e, e.dsst.sum(-1)))
    S["Modern trade stock"] = group2(e.mt_w.sum(-1) + e.mt_s.sum(-1))
    # 'arriving' trucks are shelved first thing tomorrow, so they count as Mumbai shelf stock
    S["Mumbai shelf"] = group2(e.mum.sum(-1) + e.arriving.sum(-1))
    S["In transit to Mumbai"] = group2(e.held.sum(-1)) + 1e-9
    S["Mumbai loyal households"] = e.mum_loyal                  # hidden in reality
    S["Mumbai rival households"] = e.mum_rival
    S["Mumbai loose milk households"] = e.mum_loose
    S["Caution"] = by_hub(e, e.k) / e.n_shops_hub               # hidden in reality
    S["Cash"] = e.cash
    S["Powder stock"] = e.powder
    S["Collection shortfall"] = e.shortfall
    S["Working reefers"], S["Broken reefers"] = float(e.working), float(e.broken)
    S["Pune kirana fill 3 day"] = float(np.mean(e.fill_hist[-3:])) if e.fill_hist else 1.0
    if e.week_orders:
        S["Smoothed plant orders"] = group2(np.mean(e.week_orders, 0))
    S["Hub orders yesterday"] = group2(by_hub(e, e.korder))
    S["Kirana sales memory"] = group2(by_hub(e, e.memory))      # hidden in reality
    S["Dark store request"] = group2(by_hub_ds(e, e.dsorder))
    S["Dark store smoothed demand"] = group2(by_hub_ds(e, e.ds_smooth))
    S["Modern trade request"] = group2(e.mtorder)
    S["Modern trade smoothed sales"] = group2(e.mt_smooth)
    S["Mumbai request smooth"] = group2(e.mumorder)
    S["Mumbai smoothed demand"] = group2(e.mum_smooth)
    lo = max(0, t - 7)
    if t > 0:
        S["Average production"] = group2(e.log["production"][lo:t].mean(0))
    S["pipe heat"] = [float(e.log["heat"][d]) if d >= 0 else 0.0 for d in range(t - 7, t)]
    dm = []
    for d in range(t - 7, t):
        h = e.log["heat"][d] if d >= 0 else 0.0
        f = e.log["festival"][d] if d >= 0 else 0.0
        dm.append((1 + (P["Heat demand multiplier"] - 1) * h) * (1 + (P["Festival demand multiplier"] - 1) * f))
    S["pipe dm"] = dm
    S["Heat at Monday"] = float(e.heat)
    S["Thursday sample"] = float(e.thursday)
    m.t = t
    return m


def simulate_action(e, action: dict, horizon: int = 14, demand_scale: float = 1.0, tp: Params | None = None,
                    noise: float = 0.0, rng=None) -> tuple[float, pd.DataFrame]:
    """Oracle rollout (full-state sync); used by tests and the oracle benchmark."""
    m = sync_sfd(e, demand_scale=demand_scale, horizon=horizon, action=action, tp=tp, noise=noise, rng=rng)
    q = tp or e.p
    exo = [{"Demand multiplier": day_mult(e, e.t + i, q, forecast=True)} for i in range(horizon)]
    return _rollout(m, horizon, exo)


# ====================================================================== the planner
class TwinMPC:
    """Digital-twin planner: observe -> propagate -> calibrate -> re-sync -> search the 96 actions -> act."""
    name = "Twin-MPC"

    KNOBS = [("second", (0, 2, 5)), ("kfirst", (0, 1)), ("margin", (0.0, 0.05, 0.08, 0.16)),
             ("forecast", (0, 1)), ("divert", (0, 1))]

    def __init__(self, horizon=14, passes=2, calibrate=True, warmup_policy=None, gain=0.3, min_gain=0.003,
                 twin_params: Params | None = None, report_noise: float = 0.02, seed: int = 0, oracle: bool = False):
        self.tp, self.noise = twin_params, report_noise
        # leave the Heat-aware default only for a predicted gain above 0.3 % (a margin for model error;
        # not a robustness guarantee)
        self.min_gain = min_gain
        self.horizon, self.passes, self.calibrate, self.gain = horizon, passes, calibrate, gain
        self.warmup_policy = warmup_policy or Habit()
        self.state = TwinState(tp=twin_params, mode="oracle" if oracle else "synced", calibrate=calibrate, gain=gain,
                               noise=report_noise)
        self.pred_rows, self.decisions = [], []

    @property
    def calib_rows(self):
        return self.state.calib_rows

    @property
    def demand_scale(self):
        return self.state.demand_scale

    def monday(self, obs, e):
        self.state.update(e)
        if not e.in_eval():
            a = self.warmup_policy.monday(obs, e)
            self.state.set_action(a)
            return a
        best = heat_aware_action(obs)
        cache = {}

        def score(a):
            key = tuple(a[k] for k, _ in self.KNOBS)
            if key not in cache:
                cache[key] = self.state.simulate(e, a, self.horizon)
            return cache[key][0]

        best_score = score(best)
        default, default_score = dict(best), best_score
        for _ in range(self.passes):
            improved = False
            for knob, options in self.KNOBS:
                for o in options:
                    if o == best[knob]:
                        continue
                    cand = dict(best, **{knob: o})
                    sc = score(cand)
                    if sc > best_score + 1e-6:
                        best, best_score, improved = cand, sc, True
            if not improved:
                break
        if best_score - default_score < self.min_gain * abs(default_score):
            best, best_score = default, default_score
        key = tuple(best[k] for k, _ in self.KNOBS)
        pred = cache[key][1].head(7).copy()
        pred["week_start"] = e.t
        self.pred_rows.append(pred)
        self.decisions.append(dict(t=e.t, evaluated=len(cache), score=best_score,
                                   demand_scale=self.state.demand_scale, **best))
        self.state.set_action(best)
        return best

    # ------------------------------------------------------------- fidelity after the run
    def fidelity(self, e) -> pd.DataFrame:
        if not self.pred_rows:
            return pd.DataFrame()
        return attach_observed(pd.concat(self.pred_rows, ignore_index=True), e)


def attach_observed(pred: pd.DataFrame, e) -> pd.DataFrame:
    """Join predictions with what reality then did (ground truth, not reports)."""
    c = e.city_frame().set_index("day")
    pred = pred.copy()
    pred["obs_kir_sales"] = c.loc[pred.t, "kir_sold"].values
    pred["obs_pune_fill"] = c.loc[pred.t, "kir_fill"].values
    pred["obs_mum_sales"] = c.loc[pred.t, "mum_sold"].values
    pred["lead"] = pred.t - pred.week_start + 1
    return pred


# ====================================================================== matched-trajectory estimator test
class ObserverPolicy:
    """Wraps a decision policy and, every Monday, lets several twin estimators forecast the
    next 7 days of the *same* reality trajectory from the *same* report sample, issued at the
    same time, for the same action, with the same exogenous information (regimes held at the
    Monday value). Differences in forecast error are then due to the estimators alone."""

    def __init__(self, inner, estimators: dict, eval_only: bool = True, noise: float = 0.02, horizon: int = 7):
        self.inner, self.est, self.eval_only, self.noise, self.horizon = inner, estimators, eval_only, noise, horizon
        self.name = f"{getattr(inner, 'name', 'policy')} + observers"
        self.rows = []
        tp = next(iter(estimators.values())).tp
        # one shared warm-up estimator: at the start of evaluation every variant receives a copy of it,
        # so the variants differ only by their update mechanism from then on (audit: common start state)
        self.base = TwinState(tp=tp, mode="synced", calibrate=False, noise=noise)
        self.started = False

    def monday(self, obs, e):
        a = self.inner.monday(obs, e)
        R = observe_reports(e, noise=self.noise)
        if not e.in_eval():
            self.base.update(e, R)
            self.base.set_action(a)
            return a
        if not self.started:
            self.started = True
            for st in self.est.values():
                if st.mode != "oracle" and self.base.m is not None:
                    st.m = copy.deepcopy(self.base.m)
                    st.base_phu = self.base.base_phu.copy()
                    st.demand_scale = self.base.demand_scale
                    st.action = dict(self.base.action)
        for name, st in self.est.items():
            st.update(e, R)
            _, df = st.simulate(e, a, self.horizon)
            df["week_start"], df["variant"] = e.t, name
            self.rows.append(df)
            st.set_action(a)
        return a

    def week_end(self, *args):
        if hasattr(self.inner, "week_end"):
            self.inner.week_end(*args)

    def fidelity(self, e) -> pd.DataFrame:
        return attach_observed(pd.concat(self.rows, ignore_index=True), e)


def mape(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.mean(np.abs(a - b) / np.maximum(1e-9, np.abs(b))))
