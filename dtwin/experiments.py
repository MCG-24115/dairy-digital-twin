"""Experiments: scenarios x policies x seeds with common random numbers, the learner, the
digital-twin loop on real weather, sensitivity, and the SFD reference runs. Everything is
written through schema.write() so the dashboard reads exactly what is produced here."""
from __future__ import annotations

import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from . import schema
from .config import DAYS_PER_YEAR, HUBS, Params, real_params, register_rows
from .engine import SCENARIOS, Engine
from .metrics import bootstrap_ci, goals, to_date
from .policies import Habit, HeatAware, QLearner, train_learner
from .realdata import REAL
from .sfd import SFD, SFD_POLICIES, SFD_SCENARIOS
from .twin import OBSERVABILITY, ObserverPolicy, TwinMPC, TwinState, mape

OUT = schema.OUT
Q_PATH = OUT / "learned_q.npz"
POLICIES = ["Habit", "Heat-aware", "Learned", "Twin-MPC"]


def make_policy(name):
    if name == "Habit":
        return Habit()
    if name == "Heat-aware":
        return HeatAware()
    if name == "Learned":
        return QLearner.load(Q_PATH)
    if name == "Twin-MPC":
        # the twin starts from the nominal parameters and sees only measured + reported quantities
        return TwinMPC(twin_params=base_params())
    raise KeyError(name)


def base_params() -> Params:
    return real_params()


def run_id(scenario, policy, seed):
    return f"{scenario}|{policy}|{seed}"


def make_engine(scenario, policy, seed=0, years=2, pdict=None, **kw) -> Engine:
    """The engine of one grid run (same parameters, policy and warm-up as the grid)."""
    p = Params(**pdict) if pdict else base_params()
    return Engine(params=p, scenario=SCENARIOS[scenario], policy=make_policy(policy), seed=seed, years=years,
                  warmup_years=1, **kw)


def run_one(args):
    scenario, policy, seed, years, showcase, pdict = args
    # every seed-0 showcase run also logs the Live city tables (extra logging only, no RNG use)
    e = make_engine(scenario, policy, seed, years, pdict, log_shops=showcase == "shops", log_live=bool(showcase))
    pol = e.policy
    e.run()
    if showcase:
        from .live import live_frames, write_live
        write_live(live_frames(e), scenario, policy)
    city, hub, ward = e.city_frame(), e.hub_frame(), e.ward_frame()
    g = goals(city, hub, ward)
    rid = run_id(scenario, policy, seed)
    row = dict(run_id=rid, scenario=scenario, policy=policy, seed=seed, max_residual=e.max_residual, **g)
    res = dict(row=row)
    if showcase:
        tag = dict(run_id=rid, scenario=scenario, policy=policy, seed=seed)
        ev0 = e.warmup_days
        city = city[city.day >= ev0].assign(**tag)
        city["date"] = to_date(city.day - ev0)
        hub = hub[hub.day >= ev0].assign(**tag)
        hub["date"] = to_date(hub.day - ev0)
        ward = ward[ward.day >= ev0].assign(**tag)
        wk = e.weekly_frame()
        wk = wk[wk.t >= ev0].assign(**tag)
        rv = e.review_frame()
        rv = rv[rv.t >= ev0].assign(**tag)
        res.update(city=city, hub=hub, ward=ward, weekly=wk, reviews=rv)
        if showcase == "shops":
            sl = e.shop_log
            T0 = ev0
            n = e.p.n_kirana
            days = np.arange(T0, e.days)
            sd = pd.DataFrame({"run_id": rid, "day": np.repeat(days, n), "shop_id": np.tile(np.arange(n), len(days))})
            for k, v in sl.items():
                sd[k] = v[T0:].reshape(-1)
            res["shop_daily"] = sd
            res["shops"] = e.shop_master()
        if isinstance(pol, TwinMPC):
            res["twin_decisions"] = pd.DataFrame(pol.decisions)
    return res


def _pool_map(fn, jobs, procs):
    if procs <= 1:
        return [fn(j) for j in jobs]
    with Pool(procs) as pool:
        return pool.map(fn, jobs, chunksize=1)


# ------------------------------------------------------------------ the learner
def train(episodes=160, verbose=True):
    p = base_params()

    def make_engine(seed, policy):
        return Engine(params=p, scenario=SCENARIOS["Baseline"], policy=policy, seed=seed, years=1, warmup_years=0)

    ql = train_learner(make_engine, episodes=episodes, verbose=verbose)
    OUT.mkdir(parents=True, exist_ok=True)
    ql.save(Q_PATH)
    lc = pd.DataFrame(ql.history)
    for c in ("policy_change",):
        if c not in lc:
            lc[c] = np.nan
    schema.write(lc, "learning_curve")
    return ql


# ------------------------------------------------------------------ the main grid
def grid(seeds=20, years=2, procs=2, scenarios=None, policies=None, verbose=True):
    scenarios = scenarios or list(SCENARIOS)
    policies = policies or POLICIES
    jobs = []
    for sc in scenarios:
        for pol in policies:
            for s in range(seeds):
                # seed 0 = showcase (daily tables + live tables); one run also keeps the legacy shop_daily
                show = ("shops" if (sc == "Baseline" and pol == "Heat-aware" and s == 0) else True) if s == 0 else False
                jobs.append((sc, pol, s, years, show, None))
    t0 = time.time()
    # run the slow Twin-MPC jobs first so the two workers stay balanced
    jobs.sort(key=lambda j: j[1] != "Twin-MPC")
    res = _pool_map(run_one, jobs, procs)
    if verbose:
        print(f"    {len(jobs)} runs in {time.time() - t0:.0f} s")
    runs = pd.DataFrame([r["row"] for r in res])
    schema.write(runs, "runs")
    cat = lambda k: pd.concat([r[k] for r in res if k in r], ignore_index=True) if any(k in r for r in res) else None
    wards = pd.read_csv(REAL / "pune_wards.csv")
    city, hub, ward, weekly = cat("city"), cat("hub"), cat("ward"), cat("weekly")
    ward = ward.merge(wards[["ward_idx", "office", "hub"]], on="ward_idx", how="left")
    schema.write(city, "city_daily")
    schema.write(hub, "hub_daily")
    schema.write(ward, "ward_daily")
    schema.write(weekly, "weekly")
    rv = cat("reviews")
    if rv is not None:
        schema.write(rv, "reviews")
    shops = cat("shops")
    if shops is not None:
        shops = shops.merge(wards[["ward_idx", "office"]], on="ward_idx", how="left")
        lon, lat = shop_points(shops.office.values, seed=7)
        shops["lat"], shops["lon"] = lat, lon
        schema.write(shops, "shops")
        schema.write(cat("shop_daily"), "shop_daily")
    summarise(runs)
    return runs


def _in_rings(x, y, rings):
    """Even-odd point-in-polygon over a list of rings (lon, lat arrays)."""
    inside = np.zeros_like(x, bool)
    for r in rings:
        xs, ys = r[:, 0], r[:, 1]
        xj, yj = np.roll(xs, 1), np.roll(ys, 1)
        for x1, y1, x2, y2 in zip(xs, ys, xj, yj):
            cond = ((y1 > y) != (y2 > y)) & (x < (x2 - x1) * (y - y1) / np.where(y2 == y1, 1e-12, y2 - y1) + x1)
            inside ^= cond
    return inside


def shop_points(offices, seed=7):
    """Synthetic shop locations: uniform inside each shop's ward polygon (DataMeet boundaries).
    They are illustrative, not real shop addresses."""
    gj = json.loads((REAL / "pune_wards.geojson").read_text())
    rings = {}
    for ft in gj["features"]:
        g = ft["geometry"]
        polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
        rings.setdefault(ft["properties"]["office"], []).extend(np.asarray(p[0])[:, :2] for p in polys)
    rng = np.random.default_rng(seed)
    lon, lat = np.full(len(offices), np.nan), np.full(len(offices), np.nan)
    for off in pd.unique(offices):
        idx = np.where(offices == off)[0]
        rs = rings.get(off)
        if not rs:
            continue
        allp = np.vstack(rs)
        (x0, y0), (x1, y1) = allp.min(0), allp.max(0)
        got = []
        while sum(len(g) for g in got) < len(idx):
            x = rng.uniform(x0, x1, 4 * len(idx))
            y = rng.uniform(y0, y1, 4 * len(idx))
            ok = _in_rings(x, y, rs)
            got.append(np.c_[x[ok], y[ok]])
        pts = np.vstack(got)[:len(idx)]
        lon[idx], lat[idx] = pts[:, 0], pts[:, 1]
    return lon, lat


# metrics where a smaller value is the better outcome (for paired 'better_share')
LOWER_IS_BETTER = {"bullwhip", "waste_total_share", "waste_milk", "waste_curd", "waste_paneer", "waste_butter",
                   "rival_households_end", "mumbai_rival_end"}

SUMMARY_METRICS = ["kir_fill", "ds_fill", "mt_fill", "mum_fill", "profit_per_day", "reward_per_day", "bullwhip",
                   "waste_total_share", "waste_milk", "waste_curd", "waste_paneer", "rival_households_end",
                   "mumbai_rival_end", "n_goals_met", "G1", "G2", "G4", "G5", "G6", "G7", "G8"]


def summarise(runs: pd.DataFrame):
    rows, prow = [], []
    for (sc, pol), g in runs.groupby(["scenario", "policy"]):
        for m in SUMMARY_METRICS:
            mean, lo, hi = bootstrap_ci(g[m].astype(float))
            rows.append(dict(scenario=sc, policy=pol, metric=m, mean=mean, lo=lo, hi=hi, n=len(g)))
    base = runs[runs.policy == "Habit"].set_index(["scenario", "seed"])
    for (sc, pol), g in runs[runs.policy != "Habit"].groupby(["scenario", "policy"]):
        g = g.set_index(["scenario", "seed"])
        idx = g.index.intersection(base.index)
        for m in SUMMARY_METRICS:
            d = g.loc[idx, m].astype(float) - base.loc[idx, m].astype(float)
            mean, lo, hi = bootstrap_ci(d)
            better = (d < 0) if m in LOWER_IS_BETTER else (d > 0)
            prow.append(dict(scenario=sc, policy=pol, metric=m, diff=mean, lo=lo, hi=hi, n=len(d),
                             better_share=float(better.mean())))
    schema.write(pd.DataFrame(rows), "summary")
    schema.write(pd.DataFrame(prow), "paired")


# ------------------------------------------------------------------ SFD reference runs
def sfd_runs():
    rows = []
    for sc, ov in SFD_SCENARIOS.items():
        for pol, pv in SFD_POLICIES.items():
            d = SFD(overrides={**ov, **pv}).run().reset_index()
            d.insert(0, "policy", pol)
            d.insert(0, "scenario", sc)
            rows.append(d)
    df = pd.concat(rows, ignore_index=True)
    schema.write(df, "sfd_daily")
    return df


# ------------------------------------------------------------------ the twin on real weather
HIDDEN_TRUTH = dict(per_capita_scale=1.05, k_base_shift=0.05, weakness_sigma=0.45)


def reality_params(base: Params) -> Params:
    """The 'physical' city differs from what the twin assumes (it never sees these numbers)."""
    from .realdata import load_calibration
    cal = load_calibration()
    pc = tuple(np.array(base.per_capita) * HIDDEN_TRUTH["per_capita_scale"])
    p = base.with_(per_capita=pc, k_base_low=base.k_base_low + HIDDEN_TRUTH["k_base_shift"],
                   k_base_high=base.k_base_high + HIDDEN_TRUTH["k_base_shift"],
                   weakness_sigma=HIDDEN_TRUTH["weakness_sigma"])
    if cal:
        p = p.with_(p_cut_normal=cal["grid"]["cut_chance_per_day"])
    return p


def complete_weather_years() -> list:
    """Model years with complete daily Open-Meteo coverage (incomplete years are never replayed)."""
    d = pd.read_csv(REAL / "pune_daily_model.csv")
    full = d.groupby("year").mdoy.nunique()
    return sorted(int(y) for y in full[full == DAYS_PER_YEAR].index)


def weather_years(seed: int) -> tuple:
    """Two consecutive complete real Pune years per seed (2017-18, 2018-19, ..., 2023-24, then repeat).
    Only complete years qualify (audit: 2022 was 70 days in the old source and was filled as 'no heat')."""
    ys = complete_weather_years()
    pairs = [(a, b) for a, b in zip(ys[:-1], ys[1:]) if b == a + 1]
    return pairs[seed % len(pairs)]


def real_weather_feed(years=(2018, 2019)) -> dict:
    """{model day: real tmax} for consecutive model years; raises if any day is missing."""
    d = pd.read_csv(REAL / "pune_daily_model.csv")
    feed = {}
    for yi, y in enumerate(years):
        g = d[d.year == y].set_index("mdoy").tmax
        if len(g) != DAYS_PER_YEAR:
            raise ValueError(f"weather year {y} is incomplete ({len(g)} days)")
        for k, v in g.items():
            feed[yi * DAYS_PER_YEAR + int(k)] = float(v)
    return feed


TWIN_VARIANTS = ["Habit", "Heat-aware", "Twin-MPC (observable, calibrated)", "Twin-MPC (observable, not calibrated)",
                 "Twin-MPC (oracle state)"]
OUTCOME_COLS = ("kir_fill", "mum_fill", "profit_per_day", "reward_per_day", "waste_total_share")


def _twin_policy(variant, p):
    if variant == "Habit":
        return Habit()
    if variant == "Heat-aware":
        return HeatAware()
    if variant == "Twin-MPC (observable, calibrated)":
        return TwinMPC(twin_params=p, calibrate=True)
    if variant == "Twin-MPC (observable, not calibrated)":
        return TwinMPC(twin_params=p, calibrate=False)
    if variant == "Twin-MPC (oracle state)":
        return TwinMPC(twin_params=p, calibrate=False, oracle=True)
    raise KeyError(variant)


def _twin_closed_job(args):
    """Closed loop: the policy acts on the hidden-truth reality with real weather."""
    variant, seed, years = args
    p = base_params()
    truth = reality_params(p)
    yrs = weather_years(seed)
    pol = _twin_policy(variant, p)
    e = Engine(params=truth, scenario=SCENARIOS["Baseline"], policy=pol, seed=seed, years=years,
               weather_feed=real_weather_feed(yrs), cal_years=yrs)
    e.run()
    g = goals(e.city_frame(), e.hub_frame(), e.ward_frame())
    row = dict(variant=variant, seed=seed, weather_years=f"{yrs[0]}-{yrs[1]}", **{k: g[k] for k in OUTCOME_COLS})
    res = dict(row=row)
    if isinstance(pol, TwinMPC):
        res["decisions"] = pd.DataFrame(pol.decisions).assign(variant=variant, seed=seed)
    return res


def _twin_observer_job(args):
    """Matched trajectory: one reality (Heat-aware in control), every estimator forecasts it from the
    same report sample at the same Mondays, for the same action, with the same exogenous information."""
    seed, years = args
    p = base_params()
    truth = reality_params(p)
    est = {"open loop (synced once)": TwinState(tp=p, mode="open loop", calibrate=False),
           "synced, not calibrated": TwinState(tp=p, mode="synced", calibrate=False),
           "synced + calibrated": TwinState(tp=p, mode="synced", calibrate=True),
           "oracle full-state sync": TwinState(tp=p, mode="oracle", calibrate=False)}
    obs = ObserverPolicy(HeatAware(), est)
    yrs = weather_years(seed)
    e = Engine(params=truth, scenario=SCENARIOS["Baseline"], policy=obs, seed=seed, years=years,
               weather_feed=real_weather_feed(yrs), cal_years=yrs)
    e.run()
    fid = obs.fidelity(e).assign(seed=seed)
    cal = pd.concat([pd.DataFrame(st.calib_rows).assign(variant=k) for k, st in est.items() if st.calib_rows],
                    ignore_index=True).assign(seed=seed)
    return dict(fid=fid, cal=cal)


def twin_experiment(seeds=10, observer_seeds=5, years=2, procs=2, verbose=True):
    t0 = time.time()
    # (1) estimator fidelity on matched trajectories
    obs = _pool_map(_twin_observer_job, [(s, years) for s in range(observer_seeds)], procs)
    fidelity = pd.concat([r["fid"] for r in obs], ignore_index=True)
    schema.write(fidelity, "twin_fidelity")
    schema.write(pd.concat([r["cal"] for r in obs], ignore_index=True), "twin_calibration")
    # (2) closed-loop decisions, several seeds and real weather years, paired against Heat-aware
    jobs = [(v, s, years) for s in range(seeds) for v in TWIN_VARIANTS]
    jobs.sort(key=lambda j: not j[0].startswith("Twin"))
    res = _pool_map(_twin_closed_job, jobs, procs)
    out = pd.DataFrame([r["row"] for r in res])
    schema.write(out, "twin_outcomes")
    out.to_csv(OUT / "twin_outcomes.csv", index=False)
    dec = [r["decisions"] for r in res if "decisions" in r]
    if dec:
        schema.write(pd.concat(dec, ignore_index=True), "twin_decisions")
    ref = out[out.variant == "Heat-aware"].set_index("seed")
    prow = []
    for v, g in out[out.variant != "Heat-aware"].groupby("variant"):
        g = g.set_index("seed").loc[ref.index]
        for m in OUTCOME_COLS:
            d = g[m] - ref[m]
            mean, lo, hi = bootstrap_ci(d)
            better = (d < 0) if m in LOWER_IS_BETTER else (d > 0)
            prow.append(dict(variant=v, metric=m, diff=mean, lo=lo, hi=hi, n=len(d), better_share=float(better.mean())))
    schema.write(pd.DataFrame(prow), "twin_paired")
    schema.write(pd.DataFrame(OBSERVABILITY, columns=["quantity", "status", "source", "noise"]), "twin_observability")
    if verbose:
        f = fidelity[fidelity.t >= DAYS_PER_YEAR]
        for v, g in f.groupby("variant"):
            print(f"    {v:28s} kirana-sales MAPE (leads 1-7, {g.seed.nunique()} seeds) "
                  f"{mape(g.kir_sales, g.obs_kir_sales):.4f}")
        print(out.groupby("variant")[list(OUTCOME_COLS)].mean().round(4).to_string())
        print(f"    twin experiment in {time.time() - t0:.0f} s")
    return fidelity, out


# ------------------------------------------------------------------ sensitivity (calibration register)
def _sens_job(args):
    name, level, value, seed, scenario = args
    p = base_params()
    if name == "data: MSEDCL outage durations":
        p = real_params(grid_from_data=True)
    elif name == "data: Pune heat chain (2017-21)":
        p = real_params(heat_from_data=True)
    elif name != "nominal":
        p = p.with_(**{name: type(getattr(p, name))(value)})
    e = Engine(params=p, scenario=SCENARIOS[scenario], policy=HeatAware(), seed=seed, years=2).run()
    g = goals(e.city_frame(), e.hub_frame(), e.ward_frame())
    return dict(param=name, level=level, value=value, seed=seed, scenario=scenario, kir_fill=g["kir_fill"],
                mum_fill=g["mum_fill"],
                profit_per_day=g["profit_per_day"], waste_total_share=g["waste_total_share"])


def sensitivity(seeds=4, procs=2, verbose=True):
    """One-at-a-time sweep of the calibration register (Heat-aware policy). Each parameter is swept
    under the scenario where it acts (a flood-only parameter under S1) and compared with the nominal
    run of that same scenario and seeds. It does not test whether the policy ranking is robust."""
    reg = register_rows()
    scens = sorted({r[4] for r in reg} | {"Baseline"})
    jobs = [("nominal", "nominal", 0.0, s, sc) for sc in scens for s in range(seeds)]
    jobs += [(n, "data", 1.0, s, "Baseline") for n in ("data: MSEDCL outage durations", "data: Pune heat chain (2017-21)")
             for s in range(seeds)]
    for name, lo, hi, _, sc in reg:
        for level, v in (("low", lo), ("high", hi)):
            jobs += [(name, level, v, s, sc) for s in range(seeds)]
    t0 = time.time()
    res = pd.DataFrame(_pool_map(_sens_job, jobs, procs))
    metrics = ["kir_fill", "mum_fill", "profit_per_day", "waste_total_share"]
    nom = res[res.param == "nominal"].groupby("scenario")[metrics].mean()
    rows = []
    for (name, level, sc), g in res.groupby(["param", "level", "scenario"]):
        label = name if name != "nominal" else f"nominal ({sc})"
        for m in metrics:
            rows.append(dict(param=label, level=level, value=float(g.value.iloc[0]), scenario=sc, metric=m,
                             mean=float(g[m].mean()), delta_vs_nominal=float(g[m].mean() - nom.loc[sc, m])))
    df = pd.DataFrame(rows)
    schema.write(df, "sensitivity")
    if verbose:
        print(f"    {len(jobs)} sensitivity runs in {time.time() - t0:.0f} s")
    return df


def copy_real_tables():
    w = pd.read_csv(REAL / "weather_daily.csv", parse_dates=["date"])
    schema.write(w, "weather_daily")
    schema.write(pd.read_csv(REAL / "pune_heat_weeks.csv"), "real_heat_weeks")
    schema.write(pd.read_csv(REAL / "pune_wards.csv"), "wards")
    schema.write(pd.read_csv(REAL / "msedcl_reliability.csv"), "msedcl")
    (OUT / "pune_wards.geojson").write_text((REAL / "pune_wards.geojson").read_text())
