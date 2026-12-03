"""Small specialist models, each owning one question, each updated daily from the feed, each fast.

M1 DemandSensor  true demand per hub x channel x product, censoring-corrected, with a forecast band
M2 SupplyModel   milk intake now and over the horizon (season, heat, flood shortfall)
M3 RiskModel     outage risk per ward (Beta posteriors), late vans per hub, reefer failure rate
M4 RetailModel   shopkeeper order inflation (bullwhip) and loyal / app / rival households per hub

They use the twin's own nominal parameters ``q`` (never reality's) and public data (climatology,
festival calendar). None of them touches the engine.
"""
from __future__ import annotations

import numpy as np

from ..config import DAYS_PER_YEAR, NHUB, NPROD, NWARD, Params
from ..engine import climatology, demand_multiplier, festival_weeks

# lost share of demand = KAPPA x (share of outlets that ran out): fitted on simulated ground truth
# (3 runs x 1 year, kirana R2 = 0.73); the engine is the twin's training world, so this is legitimate
KAPPA = dict(kir=0.22, ds=0.20, mt=0.25, mum=0.25)
CHANNELS = ("kir", "ds", "mt", "mum")


def future_days(O: dict, horizon: int, q: Params) -> list:
    """(tmax, festival, weekday, doy) for the next `horizon` days: the week's forecast from Monday's
    7-day tmax, climatology beyond; the public festival calendar of today's year."""
    mean, _ = climatology()
    fw = festival_weeks()
    out = []
    t0 = O["t"] + 1
    wk0 = O["t"] - O["dow"]
    for i in range(horizon):
        t = t0 + i
        doy = t % DAYS_PER_YEAR
        tm = float(O["tmax_week"][t - wk0]) if wk0 <= t < wk0 + 7 else float(mean[doy])
        year = O["cal_year"] + (1 if doy < O["doy"] and t > O["t"] else 0)
        fest = int(doy // 7 in fw.get(year, frozenset())) if q.festival_calendar and fw else int(O["fest"])
        out.append((tm, fest, t % 7, doy))
    return out


class DemandSensor:
    """M1. Local-level Kalman filter on log(censoring-corrected demand / known drivers) per cell.

    demand_hat = sales / (1 - KAPPA * stockout share); y = log(demand_hat / (ref * m(tmax, festival, weekday)))
    L_t = L_{t-1} + w (sd 1 %/day); y = L + v, var(v) = 1/demand (Poisson) + report noise + censoring term.
    exp(L) is the demand level against the nominal plan: a hidden local shift shows up here.
    """

    def __init__(self, q: Params, drift_sd: float = 0.01):
        self.q = q
        pc = q.arr("per_capita")
        hs = np.asarray(q.hub_share, float)
        hs = hs / hs.sum()
        self.ref = dict(kir=q.households_kirana * hs[:, None] * pc[None, :],
                        ds=q.households_app_native * hs[:, None] * pc[None, :],
                        mt=q.households_supermarket * pc, mum=q.mumbai_households * pc)
        self.L = {c: np.zeros_like(v) for c, v in self.ref.items()}
        self.P = {c: np.full_like(v, 0.02) for c, v in self.ref.items()}
        self.Q = drift_sd ** 2
        self.hist = []                     # per day: {c: (sales, demand_hat, z)}

    def update(self, O: dict):
        m = demand_multiplier(self.q, O["tmax"], O["fest"], O["dow"])
        rec = {}
        for c in CHANNELS:
            sales, so = np.asarray(O[f"{c}_sales"], float), np.asarray(O[f"{c}_so"], float)
            so = so if so.shape == sales.shape else np.broadcast_to(so, sales.shape)
            dhat = sales / np.maximum(0.05, 1 - KAPPA[c] * so)
            base = self.ref[c] * m
            y = np.log((dhat + 0.5) / (base + 0.5))
            R = 1.0 / (dhat + 1.0) + 0.03 ** 2 + 0.05 * so
            Pp = self.P[c] + self.Q
            z = (y - self.L[c]) / np.sqrt(Pp + R)
            K = Pp / (Pp + R)
            mask = np.ones_like(y, bool)
            if c in ("kir", "ds"):
                mask = np.broadcast_to((O["hub_failed"] < 0.5)[:, None], y.shape)   # failed hub: no signal
            self.L[c] = np.where(mask, self.L[c] + K * (y - self.L[c]), self.L[c])
            self.P[c] = np.where(mask, (1 - K) * Pp, Pp)
            rec[c] = (sales, dhat, np.where(mask, z, 0.0))
        self.hist.append(rec)

    def level(self, c: str) -> np.ndarray:
        return np.exp(self.L[c])

    def hub_level(self) -> np.ndarray:
        """Kirana demand level per hub (demand-weighted over products)."""
        w = self.ref["kir"]
        return (np.exp(self.L["kir"]) * w).sum(1) / w.sum(1)

    def forecast(self, days: list) -> dict:
        """{c: (mean [H, ...], sd [H, ...])} daily demand in model units."""
        out = {}
        for c in CHANNELS:
            mu = np.stack([self.ref[c] * np.exp(self.L[c] + self.P[c] / 2) *
                           demand_multiplier(self.q, tm, f, dw) for tm, f, dw, _ in days])
            sd = np.sqrt(mu + mu ** 2 * (self.P[c] + 0.03 ** 2))
            out[c] = (mu, sd)
        return out

    def window(self, c: str, days: int, k: int = 0):
        """Sum of (sales, demand_hat) over the `days` days ending `k` days ago (product axis kept)."""
        h = self.hist[max(0, len(self.hist) - days - k): len(self.hist) - k]
        if not h:
            return None
        s = sum(r[c][0] for r in h)
        d = sum(r[c][1] for r in h)
        return s, d


class SupplyModel:
    """M2. Milk intake against the nominal season x heat curve, as an EWMA ratio that captures stress and
    flood shortfalls; over the horizon the ratio recovers toward 1 with the collection recovery time."""

    def __init__(self, q: Params):
        self.q = q
        self.ratio = 1.0
        self.hist = []

    def nominal(self, doy: int, heat: int) -> float:
        q = self.q
        season = q.flush_mult if (doy >= 308 or doy < 63) else (q.lean_mult if 91 <= doy < 182 else 1.0)
        return q.milk_base * season * (q.heat_milk if heat else 1.0)

    def update(self, O: dict):
        r = O["milk"] / max(1.0, self.nominal(O["doy"], O["heat"]))
        self.ratio = 0.6 * self.ratio + 0.4 * r
        self.hist.append(dict(t=O["t"], milk=O["milk"], ratio=r, ratio_s=self.ratio))

    def forecast(self, days: list, heat_now: int) -> np.ndarray:
        """Expected litres per day over the horizon (heat held at today's state)."""
        rec = self.q.collection_recovery
        return np.array([self.nominal(doy, heat_now) * (1 - (1 - self.ratio) * np.exp(-i / rec))
                         for i, (_, _, _, doy) in enumerate(days)])


class RiskModel:
    """M3. Beta posteriors per ward for the daily cut chance (normal and heat regimes), mean cut hours;
    late-van share per hub; reefer failure rate. Ward weakness is LEARNT from notifications."""

    def __init__(self, q: Params, strength: float = 60.0):
        self.q = q
        self.an = np.full(NWARD, q.p_cut_normal * strength)
        self.bn = np.full(NWARD, (1 - q.p_cut_normal) * strength)
        self.ah = np.full(NWARD, q.p_cut_heat * strength / 3)
        self.bh = np.full(NWARD, (1 - q.p_cut_heat) * strength / 3)
        self.hours = np.array([np.mean(q.cut_hours_normal), np.mean(q.cut_hours_heat)])
        self.late_a = np.full(NHUB, q.p_late_normal * 200)
        self.late_b = np.full(NHUB, (1 - q.p_late_normal) * 200)
        self.fail_a, self.fail_b = q.reefer_fail * 1000, (1 - q.reefer_fail) * 1000
        self.prev_working = None
        self.hist = []

    def update(self, O: dict):
        cut, hrs = O["cut"], O["cut_hours"]
        ok = ~np.isnan(cut)
        c = np.nan_to_num(cut)
        if O["heat"]:
            self.ah += np.where(ok, c, 0)
            self.bh += np.where(ok, 1 - c, 0)
        else:
            self.an += np.where(ok, c, 0)
            self.bn += np.where(ok, 1 - c, 0)
        got = ok & (c > 0)
        if got.any():
            self.hours[int(O["heat"])] = 0.9 * self.hours[int(O["heat"])] + 0.1 * float(np.nanmean(hrs[got]))
        late = np.asarray(O["late"], float)
        self.late_a += late * self.q.routes_per_hub
        self.late_b += (1 - late) * self.q.routes_per_hub
        if self.prev_working is not None:
            fails = max(0.0, self.prev_working - O["working"])
            self.fail_a += fails
            self.fail_b += max(0.0, self.prev_working - fails)
        self.prev_working = O["working"]
        self.hist.append(dict(t=O["t"], cut_share=float(np.nanmean(cut)), late=float(late.mean())))

    def ward_p(self, heat: int) -> np.ndarray:
        return self.ah / (self.ah + self.bh) if heat else self.an / (self.an + self.bn)

    def weakness(self) -> np.ndarray:
        """Relative ward weakness, mean 1, from the learnt normal-regime cut chances."""
        p = self.ward_p(0)
        w = np.log(1 - np.clip(p, 1e-6, 0.99)) / np.log(1 - self.q.p_cut_normal)
        return w / w.mean()

    def hub_dead_hours(self, heat: int) -> np.ndarray:
        e = self.ward_p(heat) * self.hours[int(heat)]
        return np.array([e[h * 3:(h + 1) * 3].mean() for h in range(NHUB)])

    def hub_late(self) -> np.ndarray:
        return self.late_a / (self.late_a + self.late_b)

    def reefer_fail(self) -> float:
        return self.fail_a / (self.fail_a + self.fail_b)


class RetailModel:
    """M4. (a) Order inflation per hub = orders / sales, relative to its own first-4-weeks level
    (a rising index is shopkeepers padding orders: the bullwhip loop). (b) Household pools per hub,
    propagated in expectation with the twin's nominal switching rates and the ESTIMATED lost sales."""

    def __init__(self, q: Params):
        self.q = q
        hs = np.asarray(q.hub_share, float)
        hs = hs / hs.sum()
        self.loyal = q.households_kirana * hs
        self.migrant = np.zeros(NHUB)
        self.rival = self.loyal * (1 - q.brand_share) / q.brand_share
        self.ratio, self.ratio_ref, self.n = np.ones(NHUB), None, 0
        self.caution0 = 0.5 * (q.k_base_low + q.k_base_high)
        self.hist = []

    def update(self, O: dict, kir_dhat: np.ndarray):
        q = self.q
        sales = np.asarray(O["kir_sales"], float)
        r = O["kir_order"].sum(1) / np.maximum(1.0, sales.sum(1))
        self.ratio = np.where(O["hub_failed"] > 0.5, self.ratio, 0.85 * self.ratio + 0.15 * r)
        self.n += 1
        if self.n == 28:
            self.ratio_ref = self.ratio.copy()
        lost = np.maximum(0.0, kir_dhat - sales).sum(1)
        fill = np.where(kir_dhat.sum(1) > 0, sales.sum(1) / np.maximum(1e-9, kir_dhat.sum(1)), 1.0)
        visits = lost / q.units_per_visit
        to_app = visits * q.p_to_app
        to_riv = (visits - to_app) * min(1.0, q.p_to_rival * (1 + O["promo"]))
        s = 1 / (1 + np.exp(-(fill - q.winback_mid) / q.winback_width))
        win = self.migrant * q.p_winback * s
        back = self.rival * q.p_rival_return
        to_app, to_riv = np.minimum(to_app, self.loyal), np.minimum(to_riv, self.loyal)
        self.loyal = self.loyal + win + back - to_app - to_riv
        self.migrant = self.migrant + to_app - win
        self.rival = self.rival + to_riv - back
        self.hist.append(dict(t=O["t"], loyal=float(self.loyal.sum()), inflation=float(self.inflation().mean())))

    def inflation(self) -> np.ndarray:
        return self.ratio / self.ratio_ref if self.ratio_ref is not None else np.ones(NHUB)

    def caution(self) -> np.ndarray:
        """Caution estimate per hub for the twin's engine: the base caution scaled by order inflation."""
        return np.clip(self.caution0 * self.inflation(), self.q.k_min, self.q.k_max)

    def share(self) -> float:
        tot = self.loyal.sum() + self.migrant.sum() + self.rival.sum()
        return float(self.loyal.sum() / max(1.0, tot))
