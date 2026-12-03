"""Monday policies of the brand manager (B2) and the learner (B4).

* Habit       : last week's orders, +5 %, pro rata, no second drop, hold Mumbai.
* Heat-aware  : weather-adjusted, +8 %; in a heat wave kiranas first and all 5 hubs get a
                second drop, else pro rata and none; hold Mumbai.
* Learned     : tabular Q-learning over 144 states x 96 actions, optimistic start plus a
                count-based confidence bonus (no epsilon), alpha = max(1/N, 0.02), gamma = 0.99,
                reward = profit - sum_p lambda_p lost_p (lambda_p = gross margin). Unseen
                states fall back to Heat-aware.
                The week's reward is held until the next Monday, after that Monday's regime
                transition, so s' is the state the next action is actually chosen in. The
                task is continuing (no terminal state at year ends); the last week of a
                training episode has no successor and is not used.
* Twin-MPC    : the digital-twin planner (twin.py): syncs the stock-and-flow twin to the
                Monday reports and picks the action with the best 14-day simulated reward.

Habit and Heat-aware are inside the 96-action menu, so all policies are nested.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .config import ACTIONS, action_index

N_STATES = 2 * 2 * 2 * 3 * 3 * 2


def state_index(obs: dict) -> int:
    s = obs["heat"]
    s = s * 2 + obs["fest"]
    s = s * 2 + obs["stress"]
    s = s * 3 + obs["season"]
    s = s * 3 + obs["fill_band"]
    s = s * 2 + obs["highway_cut"]
    return int(s)


HABIT = dict(forecast=0, margin=0.05, kfirst=0, second=0, divert=0)


def heat_aware_action(obs: dict) -> dict:
    h = obs["heat"]
    return dict(forecast=1, margin=0.08, kfirst=int(h), second=5 if h else 0, divert=0)


class Habit:
    name = "Habit"

    def monday(self, obs, engine=None):
        return dict(HABIT)


class HeatAware:
    name = "Heat-aware"

    def monday(self, obs, engine=None):
        return heat_aware_action(obs)


class Fixed:
    """Holds one of the 96 actions every week (used by tests and sweeps)."""

    def __init__(self, action: dict, name: str = "Fixed"):
        self.action, self.name = dict(action), name

    def monday(self, obs, engine=None):
        return dict(self.action)


class QLearner:
    name = "Learned"

    def __init__(self, gamma=0.99, alpha_min=0.02, bonus=0.6, optimism=1.15, reward_scale=1e7, train=True):
        self.Q = None
        self.N = np.zeros((N_STATES, len(ACTIONS)))
        self.gamma, self.alpha_min, self.bonus = gamma, alpha_min, bonus
        self.optimism, self.reward_scale = optimism, reward_scale
        self.train = train
        self.prev = None                     # (state, action) awaiting its reward
        self.pending = None                  # last week's reward, applied next Monday
        self.fallback_weeks = 0
        self.decided_weeks = 0
        self.history = []

    def _init_q(self, r_scaled):
        q0 = self.optimism * r_scaled / (1 - self.gamma)
        self.Q = np.full((N_STATES, len(ACTIONS)), q0)

    def greedy(self, s):
        return int(np.argmax(self.Q[s])) if self.Q is not None else None

    def _update(self, s_next):
        """Q-update of the previous (s, a) with the held reward and the true next state."""
        s, a = self.prev
        r = self.pending / self.reward_scale
        if self.Q is None:
            self._init_q(r)
        self.N[s, a] += 1
        alpha = max(1.0 / self.N[s, a], self.alpha_min)
        target = r + self.gamma * self.Q[s_next].max()
        self.Q[s, a] += alpha * (target - self.Q[s, a])
        self.pending = None

    def monday(self, obs, engine=None):
        s = state_index(obs)
        if self.train and self.prev is not None and self.pending is not None:
            self._update(s)
        self.decided_weeks += 1
        if self.Q is None:
            a = action_index(heat_aware_action(obs))
        elif self.train:
            n_s = self.N[s].sum()
            ucb = self.Q[s] + self.bonus * abs(self.Q[s].mean()) * (1 - self.gamma) * \
                np.sqrt(np.log(n_s + 2) / (self.N[s] + 1))
            a = int(np.argmax(ucb))
        else:
            if self.N[s].sum() == 0:          # unseen state: Heat-aware fallback
                self.fallback_weeks += 1
                a = action_index(heat_aware_action(obs))
            else:
                visited = self.N[s] > 0
                q = np.where(visited, self.Q[s], -np.inf)
                a = int(np.argmax(q))
        self.prev = (s, a)
        return dict(ACTIONS[a])

    def week_end(self, reward, obs_next, engine=None):
        """Hold the reward: the next decision state is only known after next Monday's regimes."""
        if self.train and self.prev is not None:
            self.pending = reward

    def new_episode(self):
        self.prev, self.pending = None, None

    def best_actions(self):
        return np.argmax(np.where(self.N > 0, self.Q, -np.inf), 1)

    def save(self, path):
        np.savez(path, Q=self.Q, N=self.N)

    @classmethod
    def load(cls, path):
        d = np.load(path)
        q = cls(train=False)
        q.Q, q.N = d["Q"], d["N"]
        return q


def train_learner(make_engine, episodes=200, min_episodes=60, check_every=20, seed0=10_000, verbose=True,
                  log_path: Path | None = None):
    """Train on seeds 10,000+ (never the evaluation seeds). Stops when the greedy action changes
    in < 1 % of visited states between checks (PDF stopping rule, scaled to the budget)."""
    ql = QLearner(train=True)
    prev_best = None
    log = []
    t0 = time.time()
    for ep in range(episodes):
        ql.new_episode()
        e = make_engine(seed=seed0 + ep, policy=ql)
        e.run()
        wk = e.weekly_frame()
        log.append(dict(episode=ep, mean_weekly_reward=float(wk.reward.mean()), kir_fill=float(wk.kir_fill.mean()),
                        visited_states=int((ql.N.sum(1) > 0).sum()), secs=time.time() - t0))
        if (ep + 1) % check_every == 0:
            best = ql.best_actions()
            visited = ql.N.sum(1) > 0
            change = float(np.mean(best[visited] != prev_best[visited])) if prev_best is not None else 1.0
            log[-1]["policy_change"] = change
            if verbose:
                print(f"    episode {ep + 1}: reward/wk {wk.reward.mean() / 1e6:.1f} M, visited states "
                      f"{visited.sum()}, greedy change {change:.3f}")
            if prev_best is not None and change < 0.01 and ep + 1 >= min_episodes:
                break
            prev_best = best
    ql.train = False
    final = [r.get("policy_change") for r in log if r.get("policy_change") is not None]
    ql.converged = bool(final and final[-1] < 0.01)
    for r in log:
        r["converged"] = ql.converged
    ql.history = log
    if log_path:
        Path(log_path).write_text(json.dumps(log, indent=1))
    return ql
