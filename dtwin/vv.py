"""Verification, validation and credibility checks (VVC). Each check returns one row:
check, category, counted, metric, value, threshold, passed, detail. Results go to outputs/vv_checks.

Verification  = did we build the model right (code matches the spec and the .mdl, mass balance,
                determinism, extreme conditions, worked examples run through the implementation,
                regression tests for bugs found in review).
Validation    = did we build the right model (model output against real data and stylised facts;
                SFD vs engine consistency; the twin's predictive fidelity).

Only falsifiable checks are ``counted``. Rows that cannot fail by construction are kept for the
record but not counted:
* input provenance - a real number was used as an input (e.g. census hub shares); this is not
                     validation of the model's behaviour,
* calibration      - a quantity that was fitted to pass (C1 kirana fill),
* unit test        - true by definition (size of the decision space),
* information      - a reported result without a pass/fail meaning (closed-loop twin vs Heat-aware).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import schema
from .config import MILK, NWARD, PRODUCTS, Params, real_params
from .engine import SCENARIOS, Engine, Scenario, cut_chance, kirana_order, shift_ages
from .policies import HeatAware
from .realdata import REAL, load_calibration
from .sfd import run_sfd

ROWS = []


def check(name, category, metric, value, threshold, passed, detail="", counted=True):
    ROWS.append(dict(check=name, category=category, counted=bool(counted), metric=metric,
                     value=float(value) if value is not None else np.nan,
                     threshold=str(threshold), passed=bool(passed), detail=detail))
    return passed


# ================================================================ verification
def v_sfd_vs_pysd():
    ref = schema.OUT / "pysd_baseline.csv"
    try:
        if not ref.exists():
            import warnings
            import pysd
            warnings.filterwarnings("ignore")
            m = pysd.read_vensim(str(schema.ROOT / "models" / "dairy_sfd_final.mdl"))
            m.run().to_csv(ref)
        r = pd.read_csv(ref, index_col=0)
        d = run_sfd(pysd_init_quirk=True)
        errs = [np.abs(d[c].values - r[c].values.astype(float)).max() / max(np.abs(r[c].values.astype(float)).max(), 1e-9)
                for c in d.columns if c in r.columns]
        check("V1 SFD port = Vensim file (PySD)", "verification", "max relative error over all series", max(errs), "< 1e-6",
              max(errs) < 1e-6, f"{len(errs)} series of dairy_sfd_final.mdl compared day by day for 365 days")
        d2 = run_sfd()
        diff = float(max(np.abs(d2[c] - d[c]).max() for c in d.columns))
        check("V1b PySD start-up artefact changes no reported series", "verification",
              "max difference over all series, with vs without the artefact", diff, "= 0", diff < 1e-12,
              "PySD starts the 3-day fill smooth from a zero input (0.667 on day 1). With the week-0 guard on the "
              "Thursday trigger (.mdl and port) it no longer fires the Thursday check, so no output depends on it.")
    except Exception as ex:  # pysd not installed
        check("V1 SFD port = Vensim file (PySD)", "verification", "max relative error", None, "< 1e-6", False, repr(ex))


def v_conservation(runs: pd.DataFrame):
    m = float(runs.max_residual.max()) if "max_residual" in runs else np.nan
    check("V2 Units in = units out + waste", "verification", "max daily residual (model units), all runs", m, "< 1e-6",
          m < 1e-6, f"{len(runs)} runs, every day, every product, whole system (plant, trucks, shops, stores, Mumbai)")


def v_households_and_sales(p):
    e = Engine(params=p, seed=1, years=1, warmup_years=0).run()
    h = e.hub_frame()
    tot = (h.loyal + h.migrant + h.rival).groupby(h.day).sum()
    dev = float(np.abs(tot - p.households_kirana / p.brand_share).max())
    check("V3 Households conserved", "verification", "max deviation of loyal+migrant+rival from the kirana market "
          f"({p.households_kirana / p.brand_share:,.0f})", dev, "< 1e-6",
          dev < 1e-6, "kirana pools per hub move between loyal, app migrants and rival only")
    c = e.city_frame()
    neg = 0.0
    for ch in ("kir", "ds", "mt", "mum"):
        neg = max(neg, float((c[f"{ch}_sold"] - c[f"{ch}_dem"]).max()))
    check("V4 Sold <= demand, lost >= 0", "verification", "max(sold - demand)", neg, "<= 0", neg <= 1e-9)
    check("V4b No negative stocks", "verification", "min stock over every day and every stock array", e.min_stock,
          ">= -1e-9", e.min_stock >= -1e-9, "tracked at the end of every day, not only at the end of the run")
    hsum = float(np.abs(h.groupby("day").kir_sold.sum().values - c.kir_sold.values).max())
    check("V7 Shop reports add up to hub and city totals", "verification", "max |sum hubs - city|", hsum, "< 1e-6",
          hsum < 1e-6, "R12 stock reports -> U7 hub reports -> brand summary")


def v_determinism(p):
    a = Engine(params=p, seed=3, years=1, warmup_years=0).run().city_frame()
    b = Engine(params=p, seed=3, years=1, warmup_years=0).run().city_frame()
    same = float(np.abs(a.select_dtypes("number").values - b.select_dtypes("number").values).max())
    check("V6 Deterministic given the seed", "verification", "max difference between two identical runs", same, "= 0",
          same == 0)
    c = Engine(params=p, seed=3, years=1, warmup_years=0, policy=HeatAware()).run().city_frame()
    w = float(np.abs(a.heat - c.heat).max() + np.abs(a.milk_noise - c.milk_noise).max())
    check("V6b Common random numbers across policies", "verification",
          "heat and milk-noise difference, Habit vs Heat-aware", w, "= 0", w == 0,
          "exogenous tape only; demand and behaviour draws are paired but their outcomes depend on the policy")
    e1 = Engine(params=p, scenario=SCENARIOS["Baseline"], seed=0, years=2).run()
    e2 = Engine(params=p, scenario=SCENARIOS["S2 Hotter summer"], seed=0, years=2).run()
    d = float(np.abs(e1.log["milk_noise"] - e2.log["milk_noise"]).max())
    check("V6c Same shock tape across scenarios", "verification",
          "milk-noise difference, Baseline vs S2 (seed 0, 2 years)", d, "= 0", d == 0,
          "per-process, per-day random streams: the heat intervention does not shift any other draw")


def v_extremes(p):
    e = Engine(params=p.with_(milk_base=0.0), seed=0, years=1, warmup_years=0).run()
    c = e.city_frame()
    late = c[c.day > 30]
    prod = float(sum(late[f"production_{x}"] for x in ("milk", "curd", "paneer", "butter")).sum())
    check("V5a Extreme: no milk -> no production after stocks run out", "verification",
          "units produced after day 30 (powder empty)", prod, "= 0", prod < 1e-6)
    check("V5b Extreme: no milk -> shelves empty", "verification", "kirana fill after day 30", late.kir_fill.mean(),
          "< 0.05", late.kir_fill.mean() < 0.05)
    e = Engine(params=p.with_(p_cut_normal=0.0, p_cut_heat=0.0, fridge_cover=50.0, p_late_normal=0, p_late_heat=0),
               seed=0, years=1, warmup_years=0).run()
    sour = float(e.log["kir_sour_p"].sum() + e.log["ds_sour_p"].sum())
    check("V5c Extreme: no outages -> no souring", "verification", "units soured in dead fridges (kiranas + dark stores)",
          sour, "= 0", sour == 0, "all remaining waste is expiry")
    sc = Scenario("hub2 down", hub_failure=(1, 10, 20))
    e = Engine(params=p, scenario=sc, seed=0, years=1, warmup_years=0).run()
    h = e.hub_frame()
    dl = float(h[(h.hub == "H2") & h.day.between(11, 29)].kir_deliv.sum())
    check("V5d Extreme: failed hub receives nothing (U9)", "verification", "units delivered to H2 while failed", dl, "= 0",
          dl == 0)
    e = Engine(params=p.with_(households_kirana=1e-9, households_app_native=1e-9, households_supermarket=1e-9,
                              mumbai_households=1e-9), seed=0, years=1, warmup_years=0).run()
    s = float(e.city_frame().kir_sold.sum())
    check("V5e Extreme: no households -> no sales", "verification", "kirana units sold", s, "= 0", s == 0)


def v_worked_examples(p):
    order = float(kirana_order(1.2, 100.0, 1.0, 20.0))
    check("V8a PDF worked example R7 (engine function)", "verification", "kirana_order(k=1.2, f=100, cover=1, stock=20)",
          order, "= 110", order == 110, "the same function the engine uses at tick 16")
    pc = float(cut_chance(0.35, 3.0))
    check("V8b PDF worked example G1 (engine function)", "verification", "cut_chance(p=0.35, w=3)", pc, "= 0.725",
          abs(pc - 0.7254) < 1e-3, "the same function the engine uses at tick 8")
    m = float(Params().gross_margin[MILK] / Params().scale)
    check("V8c PDF worked example milk margin (Params)", "verification", "Params().gross_margin per milk pack (Rs)", m,
          "= 2.5", abs(m - 2.5) < 1e-9)
    from .config import ACTIONS
    from .policies import N_STATES
    check("V8d Decision space", "unit test", "actions x states", len(ACTIONS) * N_STATES, "= 96 x 144",
          len(ACTIONS) == 96 and N_STATES == 144, "true by definition", counted=False)


def v_regressions(p):
    """Counterexamples found in review, kept as checks so they cannot come back."""
    # Mumbai: expired arrivals are discarded, never sold
    e = Engine(params=p, seed=0, years=1, warmup_years=0)
    for _ in range(10):
        e.day()
    e.mum[:] = 0.0
    e.arriving[:] = 0.0
    e.arriving[MILK, int(e.SL[MILK])] = 100.0
    sold_before = e.log["mum_sold_p"][e.t, MILK]
    t = e.t
    e.day()
    sold = float(e.log["mum_sold_p"][t, MILK] - sold_before)
    tw = float(e.log["mum_transit_waste_p"][t, MILK])
    check("V9 Mumbai never sells expired arrivals", "verification", "milk units sold from 100 expired arrivals", sold,
          "= 0 (all 100 counted as transit waste)", sold == 0 and abs(tw - 100) < 1e-9, f"transit waste {tw:.0f}")
    # dark stores: the dawn drop is on the shelf when the outage hits
    q = p.with_(p_cut_normal=1.0, p_cut_heat=1.0, cut_hours_normal=(8.0, 8.0), cut_hours_heat=(8.0, 8.0),
                ds_backup_hours=0.0)
    e = Engine(params=q, seed=0, years=1, warmup_years=0)
    for _ in range(10):
        e.day()
    e.dsst[:] = 0.0
    t = e.t
    e.day()
    sour = float(e.log["ds_sour_p"][t].sum())
    check("V10 Dark-store dawn stock is exposed to the outage", "verification",
          "units soured at empty-at-dawn dark stores after an 8 h outage, no backup", sour, "> 0", sour > 0,
          "dawn drop and morning orders happen before the outage tick; afternoon drop after it")
    # butter's 15+ tail survives a long outage
    S = np.zeros((1, 4, 16))
    S[0, 3, 15] = 100.0
    k = np.array([[0, 0, 0, 5]])
    kept = float(shift_ages(S, k, np.array([False, False, False, True]))[0, 3].sum())
    check("V11 Long-life tail not lost to array truncation", "verification", "butter units left after 5 days of "
          "forced ageing in the 15+ bin", kept, "= 100", abs(kept - 100) < 1e-9)
    # rationing notice: a failed hub sends none, so caution does not ratchet up during the failure
    sc = Scenario("hub2 down", hub_failure=(1, 30, 14))
    a = Engine(params=p, scenario=sc, seed=0, years=1, warmup_years=0).run().hub_frame()
    b = Engine(params=p, seed=0, years=1, warmup_years=0).run().hub_frame()
    ka = a[(a.hub == "H2") & (a.day == 43)].caution.iloc[0]
    kb = b[(b.hub == "H2") & (b.day == 43)].caution.iloc[0]
    check("V12 No rationing notice from a failed hub (U9)", "verification",
          "H2 mean caution at the end of a 14-day failure minus the same day without failure", ka - kb, "<= 0.02",
          ka - kb <= 0.02)


# ================================================================ validation against real data
def d_real_data(p, runs):
    cal = load_calibration()
    e = Engine(params=p, seed=0, years=1, warmup_years=0).run()
    c = e.city_frame()
    pune = float((c.kir_dem + c.ds_dem - sum(c[f"spill_{x.lower()}"] for x in PRODUCTS) + c.mt_dem).mean())
    mum = float(c.mum_dem.mean())
    check("D1 Pune volume (1:10)", "validation", "model units/day vs 80,475 (4.0 lakh L real)", pune, "within 5 %",
          abs(pune / 80475 - 1) < 0.05, "external Pune demand (spilled customers counted once)")
    check("D2 Mumbai volume (1:10)", "validation", "model units/day vs 70,400 (3.5 lakh L real)", mum, "within 5 %",
          abs(mum / 70400 - 1) < 0.05)
    litres = float(sum((c[f"kir_dem_{x.lower()}"] + c[f"ds_dem_{x.lower()}"] - c[f"spill_{x.lower()}"] +
                        c[f"mt_dem_{x.lower()}"]).mean() * v for x, v in zip(PRODUCTS, p.milk_per_unit)) * p.scale)
    share = litres / 19e5
    check("D3 Market share plausibility", "validation", "model Pune litres/day / city demand (19 lakh L)", share,
          "0.10-0.35", 0.10 <= share <= 0.35, f"model {litres / 1e5:.2f} lakh L/day of milk equivalent")
    # D4/D5 power grid vs MSEDCL, from the model's own outages (its own heat frequency)
    g = cal.get("grid", {})
    w = e.ward_frame()
    p_model = float(w.cut.mean())
    real_p = g.get("cut_chance_per_day", np.nan)
    check("D4 Outage frequency vs MSEDCL SAIFI", "validation",
          "share of ward-days with a cut (= chance a consumer is interrupted on a day)", p_model,
          f"within x2 of {real_p:.3f}", 0.5 <= p_model / real_p <= 2.0,
          f"model: simulated ward-days incl. its own heat weeks. Real: SAIFI {g.get('saifi_per_month', 0):.2f} "
          f"interruptions per consumer per month / 30. Order of magnitude: one cut per cut-day assumed")
    mean_h = float(w.cut_hours[w.cut > 0].mean())
    caidi = g.get("caidi_min", np.nan) / 60
    check("D5 Outage duration vs MSEDCL CAIDI", "validation", "model mean hours per interruption", mean_h,
          f"within x2 of {caidi:.2f} h", 0.5 <= mean_h / caidi <= 2.0,
          "averaged over interruptions (hot days weigh more, as they have more cuts). v2: normal-day cuts use "
          "MSEDCL's urban CAIDI (~44 min) and SAIFI; heat-day cuts (1-4 h, 20 %/day) remain [assumed] because no "
          "Apr-May MSEDCL report is transcribed yet.")
    hc = cal.get("heat_chain", {})
    hw = float(runs[(runs.scenario == "Baseline") & (runs.policy == "Habit")].heat_weeks.mean())
    real_hw = hc.get("heat_weeks_per_year", np.nan)
    check("D6 Heat-wave weeks per year vs Pune data", "validation", "simulated heat weeks per evaluation year",
          hw, f"within x2 of {real_hw:.1f}", 0.5 <= hw / max(1e-9, real_hw) <= 2.0,
          f"real (Open-Meteo 2017-2024, >= {p.hot_days} days >= {p.hot_c:.0f} C in a model week): onset "
          f"{hc.get('onset_summer', 0):.2f}, persistence {hc.get('persist_summer', 0):.2f}. v2: the engine draws daily "
          f"tmax from the data climatology with the data's AR(1) persistence, so heat weeks are no longer a "
          f"hand-set chain.")
    mrp_l = p.mrp[0] * 2
    pr = cal.get("price_rs_per_litre", {})
    check("D7 Milk price vs Dept of Consumer Affairs", "input provenance", "model MRP Rs/litre", mrp_l,
          f"between Pune {pr.get('Pune', 55)} and Mumbai {pr.get('Mumbai', 64)} (+/- 5 %)",
          pr.get("Pune", 55) * 0.95 <= mrp_l <= pr.get("Mumbai", 64) * 1.05, "MRP is an input", counted=False)
    # D8 flood: the simulated collection during a flood against the same seed without it
    fl = Scenario("flood test", flood=(100, 7))
    a = Engine(params=p, scenario=fl, seed=0, years=1, warmup_years=0).run().log["milk"]
    b = Engine(params=p, seed=0, years=1, warmup_years=0).run().log["milk"]
    ratio = float(np.mean(a[101:107] / b[101:107]))
    check("D8 Flood-day collection (simulated)", "validation", "collection on flood days 2-7 / same days without flood",
          ratio, "= 2.5/13 lakh L (Gokul 2019) +/- 0.02", abs(ratio - 2.5 / 13) < 0.02,
          f"day 1 ratio {a[100] / b[100]:.2f}: the shortfall stock is updated at the end of the flood's first day "
          f"(engine and SFD alike), so collection drops from day 2")
    fl_ = cal.get("flood", {})
    check("D8b Monsoon extreme-rain frequency (Mumbai)", "validation", "days >= 204.5 mm per year at Santacruz",
          fl_.get("extreme_rain_days_per_year", np.nan), "> 0.5 (S1 is a plausible yearly risk)",
          fl_.get("extreme_rain_days_per_year", 0) > 0.5,
          f"{fl_.get('share_in_june_sept', 0):.0%} of them in June-September; ~{fl_.get('rain_missing_share', 0):.0%} "
          f"of days missing, so this is a lower bound")
    hubs = pd.read_csv(REAL / "pune_hubs.csv")
    err = float(np.abs(np.array(p.hub_share) - hubs.hub_share.values).max())
    check("D9 Hub shares from Census 2011", "input provenance", "max |model - census| hub share", err, "< 1e-6",
          err < 1e-6, "15 PMC ward offices -> 5 hubs; an input, not validation", counted=False)


def d_stylised(city, runs):
    bw = runs[(runs.scenario == "Baseline") & (runs.policy == "Habit")].bullwhip.mean()
    check("D10 Bullwhip ratio > 1 (stylised fact)", "validation", "Var(plant orders) / Var(external demand)", bw, "> 1",
          bw > 1, "orders amplify demand: caution padding after late vans and rationing (R2, R11)")
    s2 = runs[(runs.scenario == "S2 Hotter summer") & (runs.policy == "Habit")].kir_fill.mean()
    b0 = runs[(runs.scenario == "Baseline") & (runs.policy == "Habit")].kir_fill.mean()
    check("D11 Hotter summer hurts availability", "validation", "kirana fill S2 - Baseline (Habit)", s2 - b0, "< 0",
          s2 < b0)
    s5 = city[(city.scenario == "S5 Hub failure") & (city.policy == "Habit")]
    if len(s5):
        hub = schema.read("hub_daily")
        h = hub[(hub.scenario == "S5 Hub failure") & (hub.policy == "Habit")]
        d_fail = h[(h.hub == "H4") & h.day.between(364 + 182, 364 + 195)].kir_fill.mean()
        d_ok = h[(h.hub != "H4") & h.day.between(364 + 182, 364 + 195)].kir_fill.mean()
        check("D12 Hub failure is local", "validation", "H4 fill minus other hubs during the failure", d_fail - d_ok,
              "< -0.2", d_fail - d_ok < -0.2, "the city average hides a local collapse")


def d_consistency():
    f = schema.OUT / "sfd_calibration.json"
    if not f.exists():
        return
    c = json.loads(f.read_text())
    for k in ("kir_fill", "ds_fill", "mt_fill", "mum_fill"):
        diff = c["sfd_after"][k] - c["engine_mean"][k]
        fitted = k == "kir_fill"
        check(f"C1 SFD vs engine mean ({k})", "calibration (fitted)" if fitted else "consistency",
              "SFD - engine mean (calendar run)", diff, "within +/- 1 point", abs(diff) <= 0.01,
              f"Demand spread fitted to {c['demand_spread']:.2f} to make this zero (file value 1.0 gave "
              f"{c['sfd_before'][k]:.4f}): a calibration result, not a check" if fitted else "not fitted, a pure check",
              counted=not fitted)


def d_twin():
    f = schema.read("twin_fidelity")
    if not len(f):
        return
    from .experiments import HIDDEN_TRUTH
    f = f[f.t >= 364]

    def mape(g):
        return float((g.kir_sales / g.obs_kir_sales - 1).abs().mean())
    vals = {v: mape(g) for v, g in f.groupby("variant")}
    n = f.seed.nunique()
    syn = vals.get("synced + calibrated", np.nan)
    check("T1 Twin one-week-ahead accuracy", "twin", "MAPE of daily kirana sales, leads 1-7", syn, "< 0.05",
          syn < 0.05, f"{n} seeds x 52 weekly forecasts, observable-only twin (measured + reported with 2 % noise); "
                      f"reality has hidden parameters and real Pune weather")
    olm = vals.get("open loop (synced once)", np.nan)
    nc = vals.get("synced, not calibrated", np.nan)
    check("T2 Re-sync beats an open-loop model", "twin", "open-loop MAPE minus sync-only MAPE (same weeks, leads 1-7)",
          olm - nc, "> 0", olm - nc > 0, f"open loop {olm:.4f} vs sync-only {nc:.4f} (neither calibrated): every "
                                         f"variant starts from the same warm-up state, one reality, one report stream")
    check("T3 In-loop calibration improves the twin", "twin", "MAPE not calibrated minus calibrated", nc - syn, "> 0",
          nc - syn > 0, f"oracle full-state sync (reads hidden states, not calibrated): "
                        f"{vals.get('oracle full-state sync', np.nan):.4f}")
    cal = schema.read("twin_calibration")
    c = cal[cal.variant == "synced + calibrated"]
    est = float(c.groupby("seed").demand_scale.apply(lambda s: s.tail(10).mean()).mean()) if len(c) else np.nan
    truth = HIDDEN_TRUTH["per_capita_scale"]
    check("T4 Calibration recovers the hidden demand level", "twin", "estimated demand scale (last 10 weeks, mean of "
          "seeds)", est, f"within 3 % of the hidden {truth}", abs(est / truth - 1) < 0.03,
          "calibrated on observed sales only; the level is confounded with the twin's own household and caution "
          "estimates, so it need not equal the hidden value exactly")
    tp = schema.read("twin_paired")
    r = tp[(tp.variant == "Twin-MPC (observable, calibrated)") & (tp.metric == "reward_per_day")]
    if len(r):
        r = r.iloc[0]
        check("T5 Closed loop: Twin-MPC vs Heat-aware (reward)", "information", "paired reward difference, Rs/day",
              r["diff"], "reported, not a pass/fail", True,
              f"95 % CI [{r.lo:,.0f}, {r.hi:,.0f}], {int(r.n)} seeds and real weather years", counted=False)


def run_all(verbose=True):
    ROWS.clear()
    p = real_params()
    runs = schema.read("runs")
    city = schema.read("city_daily")
    v_sfd_vs_pysd()
    v_conservation(runs)
    v_households_and_sales(p)
    v_determinism(p)
    v_extremes(p)
    v_worked_examples(p)
    v_regressions(p)
    d_real_data(p, runs)
    d_stylised(city, runs)
    d_consistency()
    d_twin()
    from .live import vv_live
    vv_live.run(check)
    df = pd.DataFrame(ROWS)
    schema.write(df, "vv_checks")
    if verbose:
        for r in df.itertuples():
            tag = ("PASS" if r.passed else "FAIL") if r.counted else "info"
            print(f"    [{tag}] {r.check}: {r.value:.4g} ({r.threshold})")
        k = df[df.counted]
        print(f"    {int(k.passed.sum())}/{len(k)} falsifiable checks pass; {int((~df.counted).sum())} provenance / "
              f"calibration / information rows not counted")
    return df
