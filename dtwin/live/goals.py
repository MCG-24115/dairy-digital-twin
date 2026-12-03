"""Goals as data, evaluated every day on the twin's estimates (what the manager sees) and on the
hidden truth (V&V only). A goal = conditional expression over the twin's state over a time window."""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ..config import PRODUCTS

GOALS_FILE = Path(__file__).with_name("goals.yaml")
PIDX = {p.lower(): i for i, p in enumerate(PRODUCTS)}
PRIORITY_WEIGHT = {1: 3.0, 2: 2.0, 3: 1.0}
MIN_G6_DAYS = 90          # G6 (ward share of waste) is judged only once 90 days of waste have accumulated


@dataclass(frozen=True)
class Goal:
    id: str
    group: str
    name: str
    metric: str
    window: int
    op: str
    target: float
    floor: float
    priority: int
    channel: str = ""
    product: str = "all"

    def met(self, v: float) -> bool:
        if v is None or not np.isfinite(v):
            return False
        return {"≥": v >= self.target, ">=": v >= self.target - 1e-12, "<=": v <= self.target + 1e-12,
                ">": v > self.target}[self.op]

    def gap(self, v: float) -> float:
        """Signed distance to the target in the goal's own unit (positive = met with margin)."""
        if v is None or not np.isfinite(v):
            return -np.inf
        return v - self.target if self.op in (">=", ">") else self.target - v

    @property
    def weight(self) -> float:
        return PRIORITY_WEIGHT.get(self.priority, 1.0)


def load_goals(path: Path | str | None = None) -> list[Goal]:
    d = yaml.safe_load(Path(path or GOALS_FILE).read_text(encoding="utf-8"))
    return [Goal(**g) for g in d["goals"]]


def with_target(goals: list[Goal], gid: str, target: float) -> list[Goal]:
    return [replace(g, target=float(target)) if g.id == gid else g for g in goals]


class GoalBook:
    """Daily city-level history the goals are evaluated on: per channel the sales and demand per
    product, waste and production per product, loyal households and cash."""

    def __init__(self):
        self.rows = []

    def add(self, t: int, sales: dict, demand: dict, waste, production, loyal: float, cash: float,
            ward_waste=None):
        self.rows.append(dict(t=t, sales={c: np.asarray(v, float).reshape(-1, 4).sum(0) for c, v in sales.items()},
                              demand={c: np.asarray(v, float).reshape(-1, 4).sum(0) for c, v in demand.items()},
                              waste=np.asarray(waste, float), production=np.asarray(production, float),
                              loyal=float(loyal), cash=float(cash),
                              ward_waste=np.zeros(15) if ward_waste is None else np.asarray(ward_waste, float)))

    def value(self, g: Goal, k: int = 0) -> float:
        """The goal's metric over its window, ending k days ago."""
        n = len(self.rows) - k
        if n <= 0:
            return np.nan
        h = self.rows[max(0, n - g.window): n]
        if g.metric == "fill":
            s = sum(r["sales"][g.channel] for r in h)
            d = sum(r["demand"][g.channel] for r in h)
            if g.product != "all":
                s, d = s[PIDX[g.product]], d[PIDX[g.product]]
            else:
                s, d = s.sum(), d.sum()
            return float(s / d) if d > 0 else 1.0
        if g.metric == "waste":
            i = PIDX[g.product]
            w, p = sum(r["waste"][i] for r in h), sum(r["production"][i] for r in h)
            return float(w / p) if p > 0 else 0.0
        if g.metric == "loyal_change":
            a = self.rows[max(0, n - g.window - 1)]["loyal"]
            return float(h[-1]["loyal"] / a - 1) if a > 0 else 0.0
        if g.metric == "cash":
            return float(h[-1]["cash"])
        if g.metric == "ward_waste_share":
            if len(h) < MIN_G6_DAYS:                 # too little waste yet to judge a share (see EDA)
                return 0.0
            ww = sum(r["ward_waste"] for r in h)
            return float(ww.max() / ww.sum()) if ww.sum() > 0 else 0.0
        raise ValueError(g.metric)

    def evaluate(self, goals: list[Goal]) -> pd.DataFrame:
        rows = []
        for g in goals:
            v, v7 = self.value(g), self.value(g, 7)
            rows.append(dict(id=g.id, group=g.group, name=g.name, value=v, target=g.target, op=g.op,
                             met=g.met(v), gap=g.gap(v), trend_7d=(v - v7) if np.isfinite(v7) else np.nan,
                             priority=g.priority, floor=g.floor, window=g.window))
        return pd.DataFrame(rows)


def goal_score(status: pd.DataFrame, goals: list[Goal]) -> float:
    """Priority-weighted share of goals met (1 = all met)."""
    w = np.array([g.weight for g in goals])
    m = status.set_index("id").loc[[g.id for g in goals], "met"].astype(float).values
    return float((w * m).sum() / w.sum())
