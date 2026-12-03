"""Which situation are we in? ("Why the current state?", lecture 6-8.)

Sources: measured events (weather forecast, festival calendar, flood, reefer count, hub status, rival
promotion), the specialists' estimates (milk ratio, outage and late-van posteriors, order inflation),
and two-sided CUSUM tests on the demand sensor's standardised innovations per hub, which detect a
HIDDEN local demand shift that no report states. Each situation carries its evidence.
"""
from __future__ import annotations

import numpy as np

from ..config import HUBS, NHUB, PRODUCTS


class Recogniser:
    def __init__(self, k: float = 0.5, h: float = 6.0, warmup: int = 21):
        self.k, self.h, self.warmup = k, h, warmup
        self.Sp, self.Sn = np.zeros(NHUB), np.zeros(NHUB)
        self.alarm_t = {}                 # hub -> day the shift alarm fired
        self.level_at_alarm = {}
        self.n = 0
        self.log = []                     # every alarm, for the dashboard and V&V (detection delay)

    def _cusum(self, sensor, t):
        if not sensor.hist:
            return []
        z = sensor.hist[-1]["kir"][2]                                     # [5 hubs, 4 products]
        w = sensor.ref["kir"]
        zh = (z * w).sum(1) / w.sum(1) * np.sqrt(4)                       # pooled over products
        self.n += 1
        out = []
        if self.n < self.warmup:
            return out
        self.Sp = np.maximum(0, self.Sp + zh - self.k)
        self.Sn = np.maximum(0, self.Sn - zh - self.k)
        lvl = sensor.hub_level()
        for hb in range(NHUB):
            for side, S in (("drop", self.Sn), ("surge", self.Sp)):
                if S[hb] > self.h:
                    self.alarm_t[hb] = t
                    self.level_at_alarm[hb] = float(lvl[hb])
                    self.log.append(dict(t=t, hub=HUBS[hb], kind=f"demand {side}", level=float(lvl[hb])))
                    self.Sp[hb] = self.Sn[hb] = 0.0
        for hb, ta in self.alarm_t.items():
            if t - ta <= 21:
                d = self.level_at_alarm[hb] - 1
                out.append(dict(kind="Local demand shift", severity=min(1.0, abs(lvl[hb] - 1) * 8), hubs=[HUBS[hb]],
                                evidence=f"CUSUM alarm on day {ta}: {HUBS[hb]} kirana demand at {lvl[hb]:.0%} of plan "
                                         f"({d:+.0%} when detected); no report states this, it is inferred from "
                                         f"censoring-corrected sales"))
        return out

    def update(self, O: dict, sensor, supply, risk, retail, status=None, q=None) -> list:
        t = O["t"]
        S = self._cusum(sensor, t)
        hot = [x for x in O["tmax_week"] if x >= (q.hot_c if q else 38.0)]
        if O["heat"] or len(hot) >= (q.hot_days if q else 3):
            S.append(dict(kind="Heat wave", severity=min(1.0, 0.5 + 0.1 * len(hot)), hubs=list(HUBS),
                          evidence=f"forecast tmax this week {np.round(O['tmax_week'], 1).tolist()} C: {len(hot)} days "
                                   f">= {q.hot_c if q else 38} C; curd demand up, milk yield down, more feeder trips"))
        if O.get("fest_ahead"):
            S.append(dict(kind="Festival ahead", severity=0.6, hubs=list(HUBS),
                          evidence=f"{O['fest_ahead']} within 7 days (public calendar): paneer x2.2, butter x1.7"))
        if supply.ratio < 0.94:
            S.append(dict(kind="Milk supply short", severity=min(1.0, (1 - supply.ratio) * 5), hubs=[],
                          evidence=f"milk intake at {supply.ratio:.0%} of the seasonal norm (EWMA); "
                                   f"today {O['milk']:,.0f} L"))
        if O["flood"]:
            S.append(dict(kind="Flood: Mumbai road restricted", severity=0.9, hubs=[],
                          evidence=f"route capacity {O['route']:.0%}; collection retained 19 % on flood days"))
        fleet = q.reefers if q else 28
        if O["working"] < 0.85 * fleet or O["crunch"]:
            S.append(dict(kind="Reefer shortage", severity=min(1.0, 1 - O["working"] / fleet + 0.3 * O["crunch"]),
                          hubs=[], evidence=f"{O['working']:.0f} of {fleet} reefers working; learnt failure rate "
                                            f"{risk.reefer_fail():.1%}/day"))
        for hb in np.where(O["hub_failed"] > 0.5)[0]:
            S.append(dict(kind="Hub failure", severity=1.0, hubs=[HUBS[hb]],
                          evidence=f"{HUBS[hb]} dispatched nothing today (own hub status)"))
        late = risk.hub_late()
        for hb in np.where(np.asarray(O["late"]) > 0.15)[0]:
            S.append(dict(kind="Late vans", severity=0.5, hubs=[HUBS[hb]],
                          evidence=f"{O['late'][hb]:.0%} of {HUBS[hb]} shops served late today "
                                   f"(learnt rate {late[hb]:.0%})"))
        infl = retail.inflation()
        for hb in np.where(infl > 1.12)[0]:
            S.append(dict(kind="Kiranas padding orders", severity=min(1.0, infl[hb] - 1), hubs=[HUBS[hb]],
                          evidence=f"{HUBS[hb]} orders / sales at {infl[hb]:.2f}x its normal: rationing or late vans "
                                   f"are feeding the bullwhip loop"))
        if O["promo"]:
            S.append(dict(kind="Rival promotion", severity=0.5, hubs=list(HUBS),
                          evidence="market intelligence: rival promotion active; lost customers switch 2x as often"))
        if status is not None and len(status):
            bad = status[(~status.met) & status.group.isin(["G1", "G2", "G5", "G7", "G8"])]
            for r in bad.itertuples():
                S.append(dict(kind="Goal off track", severity=min(1.0, 0.4 + abs(r.gap) * 5), hubs=[],
                              evidence=f"{r.name}: {r.value:.1%} vs target {r.op} {r.target:.0%}"
                                       if r.group != "G8" else f"{r.name}: {r.value:+.2%} vs {r.op} {r.target:+.0%}"))
        S.sort(key=lambda s: -s["severity"])
        return S
