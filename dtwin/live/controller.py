"""Reality and its twin in one live session: step, inject, fork, ask, apply.

* Reality = the actor Engine with HIDDEN true parameters (it differs from what the twin assumes), real
  or synthetic Pune weather, and any events the presenter injects (the twin is not told).
* The twin = the Supervisor (Option A) or the RL agent (Option B) on top of the specialists; it sees
  reality only through feed.observe_day. Its plans reach reality only through Engine.set_action (the
  actuator) and, every Monday, through the policy hook.
"""
from __future__ import annotations

import copy

import numpy as np

from ..config import DAYS_PER_YEAR, HUBS, NHUB, real_params
from ..engine import SCENARIOS, Engine
from .feed import observe_day, truth_day
from .supervisor import LivePolicy, Supervisor

EVENT_LABELS = dict(heat="heat wave (+4 C)", flood="flood: Mumbai road closed", crunch="reefer crunch",
                    hub_failure="hub failure", promo="rival promotion", reefer_break="reefers broken",
                    demand_shift="HIDDEN local demand shift", milk_shortfall="milk collection shortfall")


class LiveTwin:
    def __init__(self, seed: int = 0, scenario: str = "Baseline", years: int = 3, hidden_truth: bool = True,
                 real_weather: bool = False, auto: bool = True, rollouts: int = 4, horizon: int = 7,
                 log_live: bool = True, agent_path: str | None = None):
        from ..experiments import real_weather_feed, reality_params, weather_years
        q = real_params()
        truth = reality_params(q) if hidden_truth else q
        agent = None
        if agent_path:                                 # B on A
            from stable_baselines3 import PPO
            agent = PPO.load(str(agent_path), device="cpu")
        self.sup = Supervisor(q, auto=auto, rollouts=rollouts, horizon=horizon, agent=agent)
        feed, cal = {}, None
        if real_weather:
            yrs = weather_years(seed)
            feed, cal = real_weather_feed(yrs), yrs + (yrs[1] + 1,)
        self.e = Engine(params=truth, scenario=SCENARIOS[scenario], policy=LivePolicy(self.sup), seed=seed,
                        years=years, weather_feed=feed, cal_years=cal, log_live=log_live)   # Live city viewer
        self.seed, self.scenario = seed, scenario
        self.log, self.series, self.recs = [], [], []
        self.diag = []                 # per day: the twin's situations and off-track goals (Live city Diagnosis pane)
        self.planning = True

    # ------------------------------------------------------------------ running
    def warm_up(self, days: int = DAYS_PER_YEAR):
        """Run the first `days` with the twin syncing every day but planning with the Heat-aware rule
        (its estimators need history before its plans are trusted)."""
        self.planning = False
        self.step(days)
        self.planning = True
        self.log.append(dict(t=self.e.t, kind="info", text=f"day {self.e.t}: warm-up done, the twin takes over"))
        return self

    def step(self, days: int = 1):
        for _ in range(int(days)):
            if self.e.t >= self.e.days:
                break
            self.e.day()
            O = observe_day(self.e)
            T = truth_day(self.e)
            self.sup.observe(O)
            self._record(O, T)
            if self.planning and self.sup.needs_plan(O):
                rec = self.sup.recommend(O)
                self.recs.append(rec)
                mid = (O["t"] + 1) % 7 != 0
                self.log.append(dict(t=O["t"], kind="plan", text=f"day {O['t']}: {'ALARM re-plan' if mid else 'weekly plan'}"
                                     f" -> {rec['chosen']}" + ("" if self.sup.auto else " (awaiting approval)")))
                if self.sup.auto and mid:
                    self.e.set_action(rec["action"], replan=True)
        return self

    def inject(self, kind: str, **kw):
        ev = self.e.inject(kind, **kw)
        self.log.append(dict(t=self.e.t, kind="event", text=f"day {self.e.t}: {EVENT_LABELS.get(kind, kind)} "
                             f"{ {k: v for k, v in kw.items()} if kw else ''}".strip()))
        return ev

    def ask(self) -> dict:
        rec = self.sup.recommend()
        self.recs.append(rec)
        self.log.append(dict(t=self.e.t, kind="plan", text=f"day {self.e.t}: manager asked the twin -> {rec['chosen']}"))
        return rec

    def apply(self, rec: dict | None = None):
        a = self.sup.approve(rec)
        self.e.set_action(a, replan=True)
        self.log.append(dict(t=self.e.t, kind="apply", text=f"day {self.e.t}: plan applied"))
        return a

    def fork(self) -> "LiveTwin":
        """An exact copy (random streams are per process and day, so both branches see the same weather,
        customers and shocks: the difference between them is the decision)."""
        return copy.deepcopy(self)

    # ------------------------------------------------------------------ the mirror
    def _record(self, O: dict, T: dict):
        s = self.sup
        h = s.sensor.hist[-1]
        row = dict(t=O["t"], tmax=O["tmax"], heat=O["heat"], fest=O["fest"], milk=O["milk"],
                   milk_ratio=s.supply.ratio, cash=O["cash"], working=O["working"],
                   est_loyal=float(s.retail.loyal.sum()), true_loyal=float(T["loyal"].sum()),
                   n_situations=len(s.situations))
        for c, dk, sk in (("kir", "kir_dem", "kir_sold"), ("ds", "ds_dem", "ds_sold"), ("mt", "mt_dem", "mt_sold"),
                          ("mum", "mum_dem", "mum_sold")):
            row[f"est_fill_{c}"] = float(h[c][0].sum() / max(1.0, h[c][1].sum()))
            row[f"true_fill_{c}"] = float(T[sk].sum() / max(1.0, T[dk].sum()))
            row[f"est_dem_{c}"] = float(h[c][1].sum())
            row[f"true_dem_{c}"] = float(T[dk].sum())
        lv = s.sensor.hub_level()
        for i in range(NHUB):
            row[f"est_level_{HUBS[i]}"] = float(lv[i])
            row[f"true_level_{HUBS[i]}"] = float(T["hub_dmult"][i] * T["loyal"][i] / max(1e-9, s.retail.loyal[i]))
        if s.status is not None:
            from .goals import goal_score
            row["goal_score"] = goal_score(s.status, s.goals)
        self.series.append(row)
        off = [] if s.status is None else [r.name for r in s.status.itertuples() if not r.met and r.group != "G3"]
        self.diag.append(dict(t=O["t"], situations=[dict(kind=x["kind"], severity=round(float(x["severity"]), 2),
                                                         hubs=list(x["hubs"]), evidence=x["evidence"])
                                                    for x in s.situations[:6]], goals_off=off[:8]))

    # ------------------------------------------------------------------ the mirror in the Live city viewer
    def mirror_payload(self, label: str = "Reality (mirror)") -> dict:
        """The Live city viewer's payload for this session's reality run, with the twin's Diagnosis pane."""
        from dashboard.live.payload import from_engine
        pl = from_engine(self.e, label=label)
        ev0 = self.e.warmup_days
        recs = sorted(self.recs, key=lambda r: r["t"])
        days, j, cur = [], 0, None
        for x in self.diag:
            if x["t"] < ev0:
                continue
            while j < len(recs) and recs[j]["t"] <= x["t"]:
                cur, j = recs[j], j + 1
            row = dict(d=int(x["t"] - ev0), situations=x["situations"], goals_off=x["goals_off"])
            if cur is not None:
                row.update(plan=cur["chosen"], plan_day=int(cur["t"] - ev0), explanation=cur["explanation"][1:6],
                           infeasible=[f"{i['name']}: best {i['best_achievable']:.1%} vs {i['target']:.0%}; "
                                       f"limits {', '.join(i['limits'][:2]) or 'n/a'}" for i in cur["infeasible"][:4]])
            days.append(row)
        pl["diagnosis"] = dict(source="Live twin diagnosis (from the daily feed only)", days=days)
        pl["meta"]["mirror_note"] = ("Live mirror: reality is the actor engine with HIDDEN true parameters (demand per "
                                     "household x1.05, more cautious shopkeepers, weaker wards; real Pune weather if "
                                     "chosen) and any events injected in the cockpit. The twin never reads it: its "
                                     "estimates come from the daily feed (dtwin/live/feed.py).")
        return pl
