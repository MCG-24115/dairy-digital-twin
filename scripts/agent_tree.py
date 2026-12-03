"""Distil the trained PPO agent (Option B) into small decision trees a manager can read.

Runs the agent on reality (hidden truth, real weather) for a few test seeds, records (state, strategy)
every Monday, and fits one depth-3 tree per action dimension. Writes docs/AGENT_TREE.md with each tree,
its fidelity (share of the agent's choices it reproduces) and how often each option was chosen.

    python scripts/agent_tree.py --seeds 6
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

from dtwin.live.agent import (APPETITE, BIAS, SECOND, THURSDAY, WSCALE, AgentPolicyRunner, distil,  # noqa: E402
                              feature_names)
from dtwin.live.goals import load_goals  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--agent", default="run0")
    a = ap.parse_args()
    from dtwin import schema
    path = schema.OUT / f"agent_ppo_{a.agent}.zip"
    X, A = [], []
    for s in range(a.seeds):
        AgentPolicyRunner.run(seed=s, path=path)
        x, y = AgentPolicyRunner.last_xy
        X.append(x)
        A.append(y)
    X, A = np.vstack(X), np.vstack(A)
    names = feature_names(load_goals())
    trees = distil(X, A, names)
    labels = dict(appetite=APPETITE, weight_scale=WSCALE, supply_bias=BIAS, allow_room_topup=(0, 1),
                  second_drop_mode=SECOND, thursday_rule=THURSDAY)
    L = ["# Option B, distilled", "",
         f"Agent `{a.agent}`. The PPO agent's weekly strategy on {a.seeds} seeds ({len(X)} Mondays, hidden-truth reality, real "
         f"weather), approximated by depth-3 decision trees (state -> option index). Fidelity = share of the agent's "
         f"choices the tree reproduces.", ""]
    for j, (dim, t) in enumerate(trees.items()):
        opts = labels[dim]
        freq = np.bincount(A[:, j], minlength=len(opts)) / len(A)
        L += [f"## {dim}", "", "Options: " + ", ".join(f"{i} = {v} ({freq[i]:.0%} of weeks)" for i, v in enumerate(opts)),
              "", f"Tree fidelity: {t['fidelity']:.0%}", "", "```", t["text"].strip(), "```", ""]
    (ROOT / "docs" / "AGENT_TREE.md").write_text("\n".join(L), encoding="utf-8")
    print("wrote docs/AGENT_TREE.md")


if __name__ == "__main__":
    main()
