"""The twin's own high-fidelity model: an actor Engine with the twin's NOMINAL parameters whose state is
re-built from the latest reports (stocks by age, orders, fleet, cash) and the specialists' estimates
(households, caution, demand level per hub, ward weakness). It never reads reality's engine.

Candidate plans are checked by Monte Carlo rollouts over the horizon with common random numbers
(the same rollout seeds for every candidate), then combined with the observed window so far to give
P(goal met at the end of the horizon) per goal.
"""
from __future__ import annotations

import numpy as np

from ..config import DAYS_PER_YEAR, NHUB, NPROD, Params
from ..engine import SCENARIOS, Engine
from ..policies import Fixed
from .goals import Goal, PIDX


def build_twin_engine(q: Params, O: dict, sup, seed: int) -> Engine:
    """Engine positioned at the start of day O['t'] + 1, in the twin's estimated state."""
    t0 = O["t"] + 1
    years = t0 // DAYS_PER_YEAR + 2
    lvl = np.clip(sup.sensor.hub_level(), 0.5, 1.5)
    E = Engine(params=q.with_(hub_demand_mult=tuple(float(v) for v in lvl)), scenario=SCENARIOS["Baseline"],
               policy=Fixed(dict(sup.current_action)), seed=seed, years=years, warmup_years=0,
               cal_years=tuple(O["cal_year"] - t0 // DAYS_PER_YEAR + i for i in range(years)))
    E.t = t0
    # ---- measured stocks and flows
    E.plant = np.array(O["plant_age"], float)
    E.powder = float(O["powder"])
    E.powder_batches = [[O["t"], float(O["powder"])]] if O["powder"] > 0 else []
    E.cash = float(O["cash"])
    E.working, E.broken = int(O["working"]), int(O["broken"])
    E.held, E.arriving = np.array(O["held_age"], float), np.array(O["arriving_age"], float)
    E.korder = np.asarray(O["kir_order"], float)[E.shop_hub] * E.share[:, None]
    E.dsorder = np.asarray(O["ds_order"], float)[E.ds_hub] / q.ds_per_hub
    E.mtorder, E.mumorder = np.array(O["mt_order"], float), np.array(O["mum_order"], float)
    E.week_orders = [r for r in np.asarray(O["week_orders"], float)]
    # ---- reported stocks (by age)
    E.kst = np.asarray(O["kir_stock_age"], float)[E.shop_hub] * E.share[:, None, None]
    E.dsst = np.asarray(O["ds_stock_age"], float)[E.ds_hub] / q.ds_per_hub
    E.mt_w, E.mt_s = np.array(O["mt_w_age"], float), np.array(O["mt_s_age"], float)
    E.mum = np.array(O["mum_stock_age"], float)
    # ---- estimated hidden states (specialists)
    E.loyal, E.migrant, E.rival = sup.retail.loyal.copy(), sup.retail.migrant.copy(), sup.retail.rival.copy()
    E.k = sup.retail.caution()[E.shop_hub].copy()
    s7 = sup.sensor.window("kir", 7)
    if s7 is not None:
        E.memory = (s7[1] / 7.0)[E.shop_hub] * E.share[:, None]
    d7 = sup.sensor.window("ds", 7)
    if d7 is not None:
        E.ds_smooth = (d7[1] / 7.0)[E.ds_hub] / q.ds_per_hub
    m7, u7 = sup.sensor.window("mt", 7), sup.sensor.window("mum", 7)
    if m7 is not None:
        E.mt_smooth, E.mum_smooth = m7[1] / 7.0, u7[1] / 7.0
    E.weakness = sup.risk.weakness()
    E.shortfall = float(max(0.0, 1 - sup.supply.ratio)) if O["flood"] else 0.0
    # ---- measured regimes and announced events
    E.heat, E.fest, E.promo = int(O["heat"]), int(O["fest"]), int(O["promo"])
    E.promo_left = 1 if O["promo"] else 0
    E.stress = 0
    E.week_tmax = np.array(O["tmax_week"], float)
    E.thursday = int(O["thursday"])
    E.action = dict(sup.current_action)
    E.plan = np.array(O["plan"], float)
    E.fill_hist = list(sup.fill_hist[-14:])
    E.mult_last_week = E.mult()
    if O["flood"]:
        E.events.append(dict(kind="flood", start=t0 - 1, end=t0 + 6))
    for hb in np.where(np.asarray(O["hub_failed"]) > 0.5)[0]:
        E.events.append(dict(kind="hub_failure", start=t0 - 1, end=t0 + 7, hub=int(hb)))
    if O["crunch"]:
        E.events.append(dict(kind="crunch", start=t0 - 1, end=t0 + 7))
    return E


def rollout_metrics(E: Engine, t0: int, days: int) -> dict:
    lg = E.log
    sl = slice(t0, t0 + days)
    out = dict(kir_sold=lg["kir_sold_p"][sl].sum(0), kir_dem=lg["kir_dem_p"][sl].sum(0),
               ds_sold=lg["ds_sold_p"][sl].sum(0), ds_dem=lg["ds_dem_p"][sl].sum(0),
               mt_sold=lg["mt_sold_p"][sl].sum(0), mt_dem=lg["mt_dem_p"][sl].sum(0),
               mum_sold=lg["mum_sold_p"][sl].sum(0), mum_dem=lg["mum_dem_p"][sl].sum(0),
               waste=(lg["kir_waste_p"][sl] + lg["ds_waste_p"][sl] + lg["mt_waste_p"][sl] + lg["mum_waste_p"][sl] +
                      lg["plant_waste"][sl]).sum(0), production=lg["production"][sl].sum(0),
               profit=float((lg["revenue"][sl] - lg["cost"][sl]).sum() / days),
               reward=float(lg["reward"][sl].sum() / days), loyal_end=float(E.loyal.sum()),
               ward_waste=lg["w_waste"][sl].sum(0),
               cash_min=float(lg["cash"][sl].min()))
    return out


def goal_prob(goals: list[Goal], book, mets: list[dict], days: int, loyal_now: float) -> dict:
    """P(goal met at the end of the horizon): observed window so far + simulated horizon, per rollout."""
    out = {}
    for g in goals:
        hits, vals = [], []
        past = book.rows[-max(0, g.window - days):] if g.window > days else []
        for m in mets:
            if g.metric == "fill":
                s = sum(r["sales"][g.channel] for r in past) + m[f"{g.channel}_sold"] if past else m[f"{g.channel}_sold"]
                d = sum(r["demand"][g.channel] for r in past) + m[f"{g.channel}_dem"] if past else m[f"{g.channel}_dem"]
                if g.product != "all":
                    s, d = s[PIDX[g.product]], d[PIDX[g.product]]
                else:
                    s, d = np.sum(s), np.sum(d)
                v = float(s / d) if d > 0 else 1.0
            elif g.metric == "waste":
                i = PIDX[g.product]
                w = sum(r["waste"][i] for r in past) + m["waste"][i]
                p = sum(r["production"][i] for r in past) + m["production"][i]
                v = float(w / p) if p > 0 else 0.0
            elif g.metric == "loyal_change":
                a = book.rows[max(0, len(book.rows) - (g.window - days) - 1)]["loyal"] if book.rows else loyal_now
                v = m["loyal_end"] / a - 1 if a > 0 else 0.0
            elif g.metric == "cash":
                v = m["cash_min"]
            elif g.metric == "ward_waste_share":
                ww = sum(r["ward_waste"] for r in past) + m["ward_waste"] if past else m["ward_waste"]
                v = float(ww.max() / ww.sum()) if (ww.sum() > 0 and len(past) + days >= 90) else 0.0
            else:
                continue
            vals.append(v)
            hits.append(g.met(v))
        out[g.id] = dict(p=float(np.mean(hits)), value=float(np.mean(vals)))
    return out


def evaluate_plans(q: Params, O: dict, sup, plans: dict, goals: list[Goal], days: int = 7, rollouts: int = 4,
                   seed0: int = 50_000) -> dict:
    """{plan name: dict(goals={id: {p, value}}, profit, reward)} with common rollout seeds."""
    res = {}
    t0 = O["t"] + 1
    for name, a in plans.items():
        mets = []
        for r in range(rollouts):
            E = build_twin_engine(q, O, sup, seed=seed0 + 1000 * O["t"] + r)
            E.policy = Fixed(dict(a))
            E.set_action(dict(a), replan=True)
            for _ in range(days):
                E.day()
            mets.append(rollout_metrics(E, t0, days))
        res[name] = dict(goals=goal_prob(goals, sup.book, mets, days, sup.retail.loyal.sum()),
                         profit=float(np.mean([m["profit"] for m in mets])),
                         reward=float(np.mean([m["reward"] for m in mets])), action=a)
    return res
