"""Calibration of the stock-and-flow twin to the actor engine (and of both to real data).

The SFD stands for each hub's ~96 shops with one aggregate and a normal-loss stockout term.
Its 'Demand spread' (shop demand spread in Poisson standard deviations) absorbs what the
aggregate cannot see: lognormal shop sizes, lognormal fridges, late routes. We fit it so the
SFD's kirana fill equals the engine's multi-seed mean on the same deterministic calendar.
"""
from __future__ import annotations

import json

import numpy as np

from .config import NHUB, Params, real_params
from .engine import Engine, Scenario
from .policies import Habit
from .schema import OUT
from .sfd import SFD
from .twin import sfd_params_for

CALENDAR = Scenario("Calendar (SFD baseline)", calendar=True)


def engine_reference(p: Params, seeds=8, years=2):
    rows = []
    for s in range(seeds):
        e = Engine(params=p, scenario=CALENDAR, policy=Habit(), seed=s, years=years).run()
        c = e.city_frame()
        c = c[c.is_eval]
        rows.append(dict(kir_fill=c.kir_sold.sum() / c.kir_dem.sum(), ds_fill=c.ds_sold.sum() / c.ds_dem.sum(),
                         mt_fill=c.mt_sold.sum() / c.mt_dem.sum(), mum_fill=c.mum_sold.sum() / c.mum_dem.sum()))
    e0 = Engine(params=p, scenario=CALENDAR, policy=Habit(), seed=0, years=1)
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}, {k: float(np.std([r[k] for r in rows]))
                                                                        for k in rows[0]}, e0


def sfd_fill(e0, spread, extra=None):
    P = sfd_params_for(e0)
    P["Demand spread"] = spread
    P.update(extra or {})
    d = SFD(overrides=P).run(364)
    ks = sum(d[c] for c in d.columns if c.startswith("Kirana sales["))
    kd = sum(d[c] for c in d.columns if c.startswith("Kirana demand["))
    ms = sum(d[c] for c in d.columns if c.startswith("Mumbai sales["))
    md = sum(d[c] for c in d.columns if c.startswith("Mumbai demand["))
    dss = sum(d[c] for c in d.columns if c.startswith("Dark store sales["))
    dsd = sum(d[c] for c in d.columns if c.startswith("Dark store demand["))
    mts = sum(d[c] for c in d.columns if c.startswith("Modern trade sales["))
    mtd = sum(d[c] for c in d.columns if c.startswith("Modern trade demand["))
    return dict(kir_fill=float(ks.sum() / kd.sum()), mum_fill=float(ms.sum() / md.sum()),
                ds_fill=float(dss.sum() / dsd.sum()), mt_fill=float(mts.sum() / mtd.sum()))


def fit_demand_spread(p: Params | None = None, seeds=8, verbose=True):
    p = p or real_params()
    ref, sd, e0 = engine_reference(p, seeds)
    lo, hi = 0.5, 6.0
    before = sfd_fill(e0, 1.0)
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        f = sfd_fill(e0, mid)["kir_fill"]
        if f > ref["kir_fill"]:
            lo = mid
        else:
            hi = mid
    spread = 0.5 * (lo + hi)
    after = sfd_fill(e0, spread)
    res = dict(engine_mean=ref, engine_sd=sd, sfd_before=before, sfd_after=after, demand_spread=spread, seeds=seeds)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "sfd_calibration.json").write_text(json.dumps(res, indent=2))
    if verbose:
        print(f"    engine kirana fill {ref['kir_fill']:.4f} (sd {sd['kir_fill']:.4f}); SFD before "
              f"{before['kir_fill']:.4f} -> spread {spread:.3f} -> {after['kir_fill']:.4f}")
        for k in ("ds_fill", "mt_fill", "mum_fill"):
            print(f"      {k}: engine {ref[k]:.4f}  SFD {after[k]:.4f}")
    return res


def load_spread(default=1.0):
    f = OUT / "sfd_calibration.json"
    return json.loads(f.read_text())["demand_spread"] if f.exists() else default
