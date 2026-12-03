"""V&V of the live twin (v2). Rows go into the same vv_checks table as dtwin/vv.py (category 'live').

L1  the feed carries no hidden quantity                                (verification)
L2  frozen reports: changing reality's hidden internals does not change the twin's inputs  (verification)
L3  mass balance holds with every redistribution lever active          (verification)
L4  weighted rationing is exact (sum = supply, equal weights = pro rata)  (verification)
L5  demand sensor: weekly hub demand estimate vs the hidden truth      (validation)
L6  hidden local demand shift detected within 14 days, few false alarms (validation)
L7  heat weeks per year in the engine vs the Open-Meteo data           (validation)
L8  closed loop on the hidden-truth reality: Option A vs Heat-aware (true goals met, profit)  (information)
L9  closed loop: Option B vs Option A                                   (information)
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from .. import schema
from ..config import DAYS_PER_YEAR, real_params
from ..engine import SCENARIOS, Engine, waterfill
from ..policies import HeatAware
from .feed import observe_day

HIDDEN_WORDS = ("dem", "lost", "loyal", "migrant", "rival", "caution", "memory", "dmult", "weakness")


def run(check):
    p = real_params()
    # L1
    e = Engine(params=p, seed=0, years=1, warmup_years=0)
    for _ in range(30):
        e.day()
    O = observe_day(e)
    bad = [k for k in O if any(w in k for w in HIDDEN_WORDS)]
    check("L1 Feed carries no hidden quantity", "live", "hidden-looking fields in the daily feed", len(bad), "= 0",
          len(bad) == 0, f"{len(O)} fields; checked against {HIDDEN_WORDS}")
    # L2 frozen reports
    from .supervisor import Supervisor
    sup = Supervisor(p, verify=False)
    e = Engine(params=p, seed=1, years=1, warmup_years=0, policy=HeatAware())
    for _ in range(40):
        e.day()
        sup.observe(observe_day(e))
    a = sup.inputs(sup.last_O)
    e.k[:] = 2.2
    e.loyal[:] *= 0.5
    e.hub_dmult[:] = 1.3
    e.p = e.p.with_(reefer_fail=0.9)
    b = sup.inputs(sup.last_O)
    diff = max(float(np.max(np.abs(np.asarray(a["mu"][c]) - np.asarray(b["mu"][c])))) for c in a["mu"])
    check("L2 Frozen reports: hidden internals do not move the twin", "live",
          "max change of the twin's demand forecast after changing caution, households, demand level, reefer rate",
          diff, "= 0", diff == 0, "the twin's inputs are built from the feed and its own specialists only")
    # L3 mass balance with all levers
    lev = dict(forecast=1, margin=0.08, kfirst=0, second=0, divert=1, plan_mult=np.array([1.1, 1.2, 1.3, 0.9]),
               chan_w=np.array([[1, 1, 1, 1], [1, 0.5, 1, 1], [0.6, 0.6, 0.6, 0.6], [0.3, 0.3, 0.3, 0.3]]),
               hub_w=np.linspace(0.4, 1, 5)[:, None] * np.ones((5, 4)), push=np.full(5, 0.1),
               second_hubs=np.array([1, 0, 1, 0, 1.0]), divert_share=0.15, ds_room_mult=1.5)
    from ..policies import Fixed
    e = Engine(params=p.with_(milk_base=60_000.0), seed=2, years=1, warmup_years=0, policy=Fixed(lev))
    e.inject("heat", days=10)
    for _ in range(60):
        e.day()
    check("L3 Mass balance with every v2 lever active", "live", "max daily residual (model units)", e.max_residual,
          "< 1e-6", e.max_residual < 1e-6, "plan_mult, chan_w, hub_w, push, second_hubs, divert_share, ds_room_mult, "
                                            "a heat injection and a milk shortage (60k L/day)")
    # L4 waterfill
    req = np.array([[100.0], [100.0], [50.0]])
    g = waterfill(req, np.array([150.0]), np.ones((3, 1)))
    g2 = waterfill(req, np.array([150.0]), np.array([[2.0], [1.0], [1.0]]))
    err = abs(g.sum() - 150) + abs(g2.sum() - 150) + abs(g[0, 0] - 60)
    check("L4 Weighted rationing is exact", "live", "|sum - supply| + |pro-rata error|", err, "< 1e-6", err < 1e-6,
          f"pro rata {np.round(g.ravel(), 2).tolist()}; protected row {np.round(g2.ravel(), 2).tolist()}")
    # L5 demand sensor accuracy (hub x week, kirana)
    errs = []
    for s in range(3):
        sup = Supervisor(p, verify=False)
        e = Engine(params=p.with_(hub_demand_mult=(0.95, 1.05, 1.0, 0.9, 1.1)), seed=s, years=1, warmup_years=0,
                   policy=HeatAware())
        est, tru = [], []
        for _ in range(DAYS_PER_YEAR - 1):
            e.day()
            sup.observe(observe_day(e))
            est.append(sup.sensor.hist[-1]["kir"][1].sum(1))
            tru.append(e.log["hp_kir_dem"][e.t - 1].sum(1))
        E, T = np.array(est)[56:], np.array(tru)[56:]
        n = len(E) // 7 * 7
        Ew, Tw = E[:n].reshape(-1, 7, 5).sum(1), T[:n].reshape(-1, 7, 5).sum(1)
        errs.append(np.abs(Ew / Tw - 1).mean())
    m = float(np.mean(errs))
    check("L5 Demand sensor: weekly hub demand vs hidden truth", "live", "MAPE of censoring-corrected weekly kirana "
          "demand per hub", m, "< 0.03", m < 0.03, "3 seeds, hidden hub demand levels 0.90-1.10, after 8 weeks")
    # L6 hidden-shift detection
    from .controller import LiveTwin
    delays, false_alarms = [], 0
    for s in range(4):
        L = LiveTwin(seed=100 + s, years=1, hidden_truth=True, auto=True)
        L.planning = False
        L.step(140)
        n0 = len(L.sup.recog.log)
        false_alarms += n0
        hub = s % 5
        L.inject("demand_shift", hub=hub, mult=0.88 if s % 2 == 0 else 1.12)
        t_inj = L.e.t
        L.step(28)
        hits = [r for r in L.sup.recog.log[n0:] if r["hub"] == f"H{hub + 1}"]
        delays.append(hits[0]["t"] - t_inj if hits else 99)
    md = float(np.max(delays))
    check("L6 Hidden local demand shift detected", "live", "worst detection delay over 4 shifts of +-12 % (days)", md,
          "<= 14", md <= 14, f"delays {delays}; alarms before any shift (140 days x 4 runs): {false_alarms}")
    check("L6b CUSUM false alarms before any shift", "live", "alarms in 4 x 140 days without an injected shift",
          false_alarms, "<= 4", false_alarms <= 4, "k = 0.5, h = 6 on pooled standardised innovations per hub")
    # L7 heat weeks
    from ..realdata import load_calibration
    cal = load_calibration().get("temperature", {})
    hw = []
    for s in range(10):
        e = Engine(params=p, seed=s, years=1, warmup_years=0).run()
        hw.append(e.log["heat"].sum() / 7)
    real = cal.get("heat_weeks_per_year", np.nan)
    check("L7 Heat weeks per year vs Open-Meteo Pune (2017-2024)", "live", "mean simulated heat weeks / year (10 seeds)",
          float(np.mean(hw)), f"within +-50 % of {real:.2f}", abs(np.mean(hw) / real - 1) <= 0.5,
          f"simulated {np.round(hw, 1).tolist()}; real by year {cal.get('heat_weeks_by_year')}")
    # P1 provenance: every output table written by this run
    ids = schema.run_ids()
    ids.pop("vv_checks", None)
    other = sorted(n for n, i in ids.items() if i != schema.RUN["id"])
    check("P1 All output tables come from this run", "verification", "tables whose run id differs from this run's",
          len(other), "= 0", len(other) == 0, ("from other runs: " + ", ".join(other)) if other else
          f"{len(ids)} tables stamped {schema.RUN['id']} (config {schema.RUN['config_hash']})")
    # L8 / L9 closed loop (information)
    tp = schema.read("twin_v2_paired")
    pols = sorted(tp.policy.unique()) if len(tp) else []
    pick = lambda pre: next((p for p in pols if p.startswith(pre) and "mean of" in p),
                            next((p for p in pols if p.startswith(pre)), pre))
    for pol, ref, name in (("Twin (Option A)", "Heat-aware", "L8 Closed loop: Option A vs Heat-aware"),
                           (pick("Twin (Option B)"), "Heat-aware", "L9 Closed loop: Option B vs Heat-aware"),
                           (pick("Twin (B on A)"), "Heat-aware", "L10 Closed loop: B on A vs Heat-aware")):
        for metric in ("n_goals_met", "profit_per_day", "G1_worst_gap"):
            r = tp[(tp.policy == pol) & (tp.metric == metric) & (tp.scenario == "Baseline")]
            if len(r):
                r = r.iloc[0]
                check(f"{name} ({metric})", "information", f"paired difference vs {ref}, true goals, real weather",
                      r["diff"], f"95 % CI [{r.lo:,.4g}, {r.hi:,.4g}]", bool(r.lo > 0), f"{int(r.n)} seeds; better in "
                      f"{r.better_share:.0%}", counted=False)
