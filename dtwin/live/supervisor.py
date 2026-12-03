"""Option A: the rule supervisor, i.e. the course's decision-space exploration loop (lectures 16-19):

    identify which measures fall short -> candidate levers that move them -> choose and simulate ->
    repeat over candidates -> if no candidate meets a goal, say which limit blocks it and downgrade.

Every day: feed -> specialists -> goals (on the twin's own estimates) -> situations.
Sunday night and whenever a severe new situation appears (need-based sync): build the redistribution
candidates (allocator LP at three risk appetites + the as-is plan + the Heat-aware rule), check each in
the twin's own engine (Monte Carlo, common random numbers), pick by priority-weighted P(goals met),
then profit, and explain. In 'auto' mode the plan is sent to the actuator; in 'advise' mode it waits
for the manager's approval.
"""
from __future__ import annotations

from collections import deque

import numpy as np
import pandas as pd

from ..config import HUBS, NHUB, NPROD, PRODUCTS, Params, real_params
from ..policies import heat_aware_action
from . import allocator
from .goals import GoalBook, goal_score, load_goals
from .recognise import Recogniser
from .specialists import DemandSensor, RetailModel, RiskModel, SupplyModel, future_days
from .verify import evaluate_plans

PLAN_VARIANTS = [("Plan: balanced", 0.0, 1.0), ("Plan: availability first", 0.02, 3.0), ("Plan: lean", -0.01, 0.4)]


class Supervisor:
    name = "Twin (Option A)"

    def __init__(self, q: Params | None = None, goals=None, horizon: int = 7, rollouts: int = 4, auto: bool = True,
                 verify: bool = True, replan_on_alarm: bool = True, agent=None):
        self.q = q or real_params()
        self.goals = goals or load_goals()
        self.sensor, self.supply = DemandSensor(self.q), SupplyModel(self.q)
        self.risk, self.retail = RiskModel(self.q), RetailModel(self.q)
        self.book = GoalBook()
        self.recog = Recogniser()
        self.current_action = dict(forecast=1, margin=0.08, kfirst=0, second=0, divert=0)
        self.horizon, self.rollouts, self.auto, self.verify = horizon, rollouts, auto, verify
        self.replan_on_alarm = replan_on_alarm
        self.fill_hist, self.status, self.situations = [], None, []
        self.req = deque(maxlen=7)
        self.last_O, self.recommendation, self.decisions = None, None, []
        self.seen = {}
        self.pending = None                # advise mode: a recommendation waiting for approval
        # B on A: an RL strategy agent (stable-baselines3 model) proposes; this supervisor's verifier gates it
        self.agent, self.overrides, self.thu_hist = agent, [], []

    # ------------------------------------------------------------------ daily sync
    def observe(self, O: dict):
        q = self.q
        self.sensor.update(O)
        self.supply.update(O)
        self.risk.update(O)
        h = self.sensor.hist[-1]
        self.retail.update(O, h["kir"][1])
        sales = {c: h[c][0] for c in h}
        dem = {c: h[c][1] for c in h}
        waste = O["kir_waste"].sum(0) + O["ds_waste"].sum(0) + O["mt_waste"] + O["mum_waste"] + O["plant_waste"]
        self.book.add(O["t"], sales, dem, waste, O["production"], self.retail.loyal.sum(), O["cash"],
                      ward_waste=O.get("kir_waste_ward"))
        self.fill_hist = (self.fill_hist + [float(sales["kir"].sum() / max(1.0, dem["kir"].sum()))])[-14:]
        self.thu_hist = (self.thu_hist + [int(O["thursday"])])[-7:]
        self.req.append(dict(kir=np.asarray(O["kir_req"], float), ds=np.asarray(O["ds_order"], float),
                             mt=np.asarray(O["mt_deliv"], float), mum=np.asarray(O["mum_order"], float),
                             orders=O["week_orders"][-1] if len(O["week_orders"]) else O["plan"]))
        fd = future_days(O, 7, q)
        O["fest_ahead"] = "A festival" if (not O["fest"] and any(f for _, f, _, _ in fd)) else ""
        self.status = self.book.evaluate(self.goals)
        self.situations = self.recog.update(O, self.sensor, self.supply, self.risk, self.retail, self.status, q)
        self.last_O = O
        return self.status

    def needs_plan(self, O: dict) -> bool:
        if (O["t"] + 1) % 7 == 0:
            return True                                              # Sunday night: next week's plan
        if not self.replan_on_alarm or len(self.sensor.hist) < 28:
            return False
        new = [s for s in self.situations if s["severity"] >= 0.8 and s["kind"] not in ("Goal off track",)
               and O["t"] - self.seen.get(s["kind"] + str(s["hubs"]), -99) > 7]
        for s in new:
            self.seen[s["kind"] + str(s["hubs"])] = O["t"]
        return bool(new)

    # ------------------------------------------------------------------ planning
    def inputs(self, O: dict) -> dict:
        q = self.q
        days = future_days(O, self.horizon, q)
        fc = self.sensor.forecast(days)
        mu = {c: v[0].mean(0) for c, v in fc.items()}
        sd = {c: np.sqrt((v[1] ** 2).mean(0)) for c, v in fc.items()}
        R = list(self.req)
        req = {c: np.mean([r[c] for r in R], 0) for c in ("kir", "ds", "mt", "mum")}
        # orders follow demand with a lag: scale requests by the forecast demand change this week
        for c in ("kir", "ds"):
            past = self.sensor.window(c, 7)
            if past is not None:
                req[c] = req[c] * np.clip(mu[c] / np.maximum(1e-9, past[1] / 7.0), 0.8, 1.5)
        room = q.ds_room_days * self.sensor.ref["ds"] * (1 + q.arr("morning_share"))[None, :]
        orders7 = np.mean([r["orders"] for r in R], 0)
        return dict(mu=mu, sd=sd, req=req, room_base=room, plant=np.asarray(O["plant"], float),
                    milk=float(self.supply.forecast(days, O["heat"]).mean()),
                    powder_l=float(min(q.powder_capacity, O["powder"] / self.horizon) * q.powder_l_per_kg),
                    plan_base=orders7 * 1.08, days=days)

    def second_drops(self, O: dict, sol: dict) -> np.ndarray:
        """A second drop at a hub pays when the margin it recovers (plus the goal value, from the LP's
        own penalty) beats the route cost; heat-wave outages also call for fresh afternoon stock."""
        q = self.q
        w = self.sensor.window("kir", 7)
        if w is None:
            return np.zeros(NHUB)
        lost = np.maximum(0.0, (w[1] - w[0]) / 7.0)                       # units/day per hub x product
        # goal value only for products whose kirana availability goal is off track today
        off = np.zeros(NPROD)
        if self.status is not None:
            st = self.status.set_index("id")
            for p, pn in enumerate(PRODUCTS):
                gid = f"G1-kir-{pn.lower()}"
                if gid in st.index and not bool(st.loc[gid, "met"]):
                    off[p] = 1.0
        unit_value = q.gross_margin + off * q.wholesale
        value = 0.4 * (lost * unit_value[None, :]).sum(1)
        cost = q.routes_per_hub * q.route_trip_cost
        dead = self.risk.hub_dead_hours(int(O["heat"]))
        return ((value > cost) | (O["heat"] & (dead > 0.3))).astype(float) * (1 - np.asarray(O["hub_failed"]))

    def protect_g6(self, push: np.ndarray) -> np.ndarray:
        """G6 lever: when one ward's share of kirana waste nears the 20 % cap, no van top-up in its hub
        (top-ups put stock where it is least likely to sell)."""
        g6 = next((g for g in self.goals if g.group == "G6"), None)
        if g6 is None or len(self.book.rows) < 7:
            return push
        h = self.book.rows[-g6.window:]
        ww = sum(r["ward_waste"] for r in h)
        if ww.sum() <= 0 or ww.max() / ww.sum() < g6.target - 0.03:
            return push
        out = push.copy()
        for w in np.argsort(-ww)[:2]:
            if ww[w] / ww.sum() >= g6.target - 0.03:
                out[int(w) // 3] = 0.0
        return out

    def candidates(self, O: dict, inp: dict) -> tuple[dict, dict]:
        base = heat_aware_action(dict(heat=O["heat"]))
        cands = {"As is": dict(self.current_action), "Heat-aware rule": base}
        sols = {}
        for name, app, ws in PLAN_VARIANTS:
            sol = allocator.solve(inp, self.goals, self.q, appetite=app, weight_scale=ws)
            if not sol.get("ok"):
                continue
            a = allocator.to_action(sol, inp, self.q, base)
            sh = self.second_drops(O, sol)
            a["second_hubs"], a["second"] = sh, int(sh.sum())
            a["push"] = self.protect_g6(np.asarray(a.get("push", np.zeros(NHUB)), float))
            dup = next((n for n, b in cands.items() if _same(a, b)), None)
            if dup is None:                      # merge plans that translate to the same levers
                cands[name], sols[name] = a, sol
            elif dup in sols:
                pass
        return cands, sols

    def recommend(self, O: dict | None = None) -> dict:
        O = O or self.last_O
        inp = self.inputs(O)
        cands, sols = self.candidates(O, inp)
        agent_name = None
        if self.agent is not None:                    # B on A: the agent's plan joins the candidates
            from .agent import decode, features, strategy_plan
            x = features(self, O, int(sum(self.thu_hist)))
            act, _ = self.agent.predict(x, deterministic=True)
            strat = decode(act)
            agent_name = "Agent (B) plan"
            cands[agent_name] = strategy_plan(self, strat)
        w = {g.id: g.weight for g in self.goals}
        if self.verify:
            ev = evaluate_plans(self.q, O, self, cands, self.goals, days=self.horizon, rollouts=self.rollouts)
        else:                                                         # LP-only (fast; used inside RL training)
            ev = {n: dict(goals={g: dict(p=1.0, value=v) for g, v in sols[n]["fills"].items()},
                          profit=sols[n]["objective"], reward=sols[n]["objective"], action=a)
                  for n, a in cands.items() if n in sols}
            if not ev:
                ev = {"Heat-aware rule": dict(goals={}, profit=0.0, reward=0.0, action=cands["Heat-aware rule"])}
        rows = []
        for n, r in ev.items():
            gp = r["goals"]
            sc = sum(w[g] * gp[g]["p"] for g in gp) / max(1e-9, sum(w[g] for g in gp))
            rows.append(dict(plan=n, goal_score=sc, profit_per_day=r["profit"], reward_per_day=r["reward"],
                             **{f"P[{g}]": gp[g]["p"] for g in gp}))
        table = pd.DataFrame(rows).sort_values(["goal_score", "profit_per_day"], ascending=False)
        top = table.iloc[0]
        close = table[table.goal_score >= top.goal_score - 0.01]
        best = close.sort_values("profit_per_day", ascending=False).iloc[0].plan
        if agent_name is not None and agent_name in set(table.plan):
            # the safety gate, against what A alone would choose (best goals, then profit, among the others):
            # keep B's plan if its verified goal score is clearly better, or ties on goals within 2 % of A's profit
            ag = table.set_index("plan").loc[agent_name]
            others = table[table.plan != agent_name]
            if len(others):
                o_top = others.iloc[0].goal_score
                ref = others[others.goal_score >= o_top - 0.01].sort_values("profit_per_day", ascending=False).iloc[0]
            else:
                ref = ag
            keep = bool(ag.goal_score >= ref.goal_score + 0.01 or
                        (ag.goal_score >= ref.goal_score - 0.01 and
                         ag.profit_per_day >= ref.profit_per_day - 0.02 * abs(ref.profit_per_day)))
            best = agent_name if keep else str(ref.plan)
            self.overrides.append(dict(t=O["t"], agent_score=float(ag.goal_score), best_other=str(ref.plan),
                                       other_score=float(ref.goal_score), agent_profit=float(ag.profit_per_day),
                                       other_profit=float(ref.profit_per_day), overridden=not keep,
                                       strategy="; ".join(f"{k}={v}" for k, v in strat.items())))
        action = cands[best]
        # infeasibility and downgrade proposals
        infeasible = []
        for g in self.goals:
            if g.id not in ev[best]["goals"]:
                continue
            pb = ev[best]["goals"][g.id]["p"]
            if pb < 0.5:
                bestv = max((ev[n]["goals"][g.id]["value"] for n in ev), key=lambda v: v if g.op != "<=" else -v)
                prop = g.floor if g.op == "<=" else None
                if g.op in (">=", ">"):
                    prop = max(g.floor, np.floor(bestv * 200) / 200)
                    esc = bestv < g.floor
                else:
                    prop = min(g.floor, np.ceil(bestv * 200) / 200)
                    esc = bestv > g.floor
                sol = sols.get(best) or (next(iter(sols.values())) if sols else {})
                infeasible.append(dict(goal=g.id, name=g.name, target=g.target, best_achievable=bestv, p_best=pb,
                                       proposed_target=prop, escalate=bool(esc),
                                       limits=[b["limit"] for b in sol.get("binding", [])[:4]]))
        rec = dict(t=O["t"], chosen=best, action=action, table=table, situations=list(self.situations),
                   infeasible=infeasible, binding=(sols.get(best) or {}).get("binding", []),
                   explanation=self.explain(best, action, ev), status=self.status.copy())
        self.recommendation = rec
        self.decisions.append(dict(t=O["t"], plan=best, goal_score=float(top.goal_score),
                                   profit=float(ev[best]["profit"]), n_infeasible=len(infeasible),
                                   second_hubs=int(np.sum(action.get("second_hubs", 0))),
                                   room=float(np.mean(np.asarray(action.get("ds_room_mult", 1.0), float))),
                                   push=float(np.mean(np.asarray(action.get("push", 0.0), float))),
                                   divert=float(action.get("divert_share", 0.0)),
                                   situations="; ".join(s["kind"] for s in self.situations[:4])))
        if self.auto:
            self.current_action = dict(action)
        else:
            self.pending = rec
        return rec

    def approve(self, rec: dict | None = None):
        rec = rec or self.pending
        if rec is not None:
            self.current_action = dict(rec["action"])
            self.pending = None
        return self.current_action

    def explain(self, best: str, a: dict, ev: dict) -> list[str]:
        q = self.q
        out = [f"Chosen: {best}."]
        pm = np.asarray(a.get("plan_mult", np.ones(NPROD)))
        ch = [f"{PRODUCTS[p]} {pm[p] - 1:+.0%}" for p in range(NPROD) if abs(pm[p] - 1) > 0.03]
        if ch:
            out.append("Production request to S&OP vs the Monday rule: " + ", ".join(ch) + ".")
        sh = np.asarray(a.get("second_hubs", np.zeros(NHUB)))
        if sh.any():
            out.append("Second drop at " + ", ".join(HUBS[i] for i in np.where(sh > 0)[0]) +
                       " (recovered margin + goal value beats the route cost, or heat-wave outages).")
        ps = np.asarray(a.get("push", np.zeros(NHUB)))
        if (ps > 0.01).any():
            out.append("Van top-up: " + ", ".join(f"{HUBS[i]} +{ps[i]:.0%}" for i in np.where(ps > 0.01)[0]) +
                       " above shop orders (where the shops' own orders are the binding limit).")
        rm = np.asarray(a.get("ds_room_mult", 1.0), float)
        if (rm > 1.01).any():
            if rm.ndim == 2:
                cells = [f"{HUBS[h]} {PRODUCTS[p].lower()} x{rm[h, p]:.2f}" for h in range(NHUB) for p in range(NPROD)
                         if rm[h, p] > 1.01]
                out.append("Rent extra dark-store cold room: " + ", ".join(cells[:6]) +
                           (" ..." if len(cells) > 6 else "") + f" (Rs {q.ds_room_cost:.0f} per unit-day).")
            else:
                out.append(f"Rent extra dark-store cold room: x{float(rm):.2f} (Rs {q.ds_room_cost:.0f} per unit-day).")
        if a.get("divert_share", 0) > 0:
            out.append(f"Hold back {a['divert_share']:.0%} of Mumbai orders for Pune.")
        cw = a.get("chan_w")
        if cw is not None:
            low = [(c, PRODUCTS[p]) for c, row in zip(("kirana", "dark stores", "supermarkets", "Mumbai"), cw)
                   for p, v in enumerate(row) if v < 0.8]
            if low:
                out.append("If stock runs short, ration first: " + ", ".join(f"{c} {p}" for c, p in low[:5]) + ".")
        if "As is" in ev and best != "As is":
            d = []
            for g, v in ev[best]["goals"].items():
                d0 = ev["As is"]["goals"].get(g, {}).get("p", np.nan)
                if np.isfinite(d0) and abs(v["p"] - d0) >= 0.25:
                    d.append(f"{g} {d0:.0%} -> {v['p']:.0%}")
            if d:
                out.append("P(goal met) vs as-is: " + ", ".join(d[:6]) + ".")
            out.append(f"Expected profit {ev[best]['profit'] / 1e5:.1f} lakh/day vs as-is "
                       f"{ev['As is']['profit'] / 1e5:.1f} lakh/day.")
        return out


def _same(a: dict, b: dict, tol: float = 0.02) -> bool:
    keys = set(a) | set(b)
    for k in keys:
        va, vb = a.get(k), b.get(k)
        if va is None or vb is None:
            if not (va is None and vb is None):
                return False
            continue
        if not np.allclose(np.asarray(va, float), np.asarray(vb, float), atol=tol):
            return False
    return True


class LivePolicy:
    """The reality engine's policy in closed loop: it executes the supervisor's current action. The
    supervisor sees reality only through the feed (controller.py wires the two)."""
    name = "Twin (Option A)"

    def __init__(self, sup: Supervisor):
        self.sup = sup

    def monday(self, obs, e=None):
        return dict(self.sup.current_action)
