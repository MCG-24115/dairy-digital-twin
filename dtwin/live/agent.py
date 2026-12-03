"""Option B: a goal-conditioned PPO strategy agent on top of the allocator (hierarchical control).

Course mapping (lectures 16-19):  state = the twin's current digital representation (specialist
summaries, goal gaps on the twin's OWN estimates); action = a strategy (risk appetite, goal weights,
supply bias, room / top-up allowance) that the allocator turns into quantities; transition = one week of
simulation; reward = enterprise objective (profit) minus Lagrangian goal penalties (goal -> reward
function); policy = the decision strategy. "Train in the twin, run on reality": training worlds are the
twin's own engine with randomised hidden parameters, synthetic weather and random disruptions (seeds
10,000+); tuning on 5,000+; the test is the hidden-truth reality with real weather years (seeds 0-13),
the same test as Option A.

Pitfalls handled (see the review notes): no hidden state in the observation; decision on Monday after
the week's weather, reward Monday..Sunday, next state the following Monday; the Thursday rule that
overrides the agent mid-week is in the state; year-end is truncation (bootstrapped), not termination;
penalties are dual-updated (raised while a goal group is violated, lowered when met) and every term is
normalised; the action is factorised (MultiDiscrete) so no macro-action duplicates are enumerated.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd

from .. import schema
from ..config import DAYS_PER_YEAR, NHUB, NPROD, real_params
from ..engine import SCENARIOS, Engine
from ..policies import heat_aware_action
from . import allocator
from .feed import observe_day
from .goals import load_goals
from .supervisor import LivePolicy, Supervisor

APPETITE = (-0.01, 0.0, 0.02)
WSCALE = (0.4, 1.0, 3.0)
BIAS = (0.95, 1.0, 1.08)
ALLOW = (0, 1)
SECOND = ("value rule", "none", "riskiest 2", "all 5")         # who gets a second drop this week
THURSDAY = (0, 1)                                              # Thursday rescue rule off / on
GROUPS = ("G1", "G2", "G5", "G6", "G7", "G8")
TOL = dict(G1=0.25, G2=0.05, G5=0.02, G6=0.05, G7=0.05, G8=0.10)   # tolerated violated share per group
LAMBDA0 = dict(G1=2.0, G2=1.0, G5=2.0, G6=1.0, G7=1.0, G8=1.0)
MODEL_PATH = schema.OUT / "agent_ppo.zip"
PROFIT_REF, PROFIT_SCALE = 4.2e7, 1.0e7                       # weekly profit normalisation (Rs)


def decode(a) -> dict:
    a = np.asarray(a, int)
    return dict(appetite=APPETITE[a[0]], weight_scale=WSCALE[a[1]], bias=BIAS[a[2]], allow=ALLOW[a[3]],
                second_mode=int(a[4]), thursday_rule=THURSDAY[a[5]])


def true_violations(e: Engine, goals) -> dict:
    """Share of each goal group violated at the end of the week, on the TRUE logs (training reward)."""
    lg, t = e.log, e.t
    out = {g: [] for g in GROUPS}
    w28, w7 = slice(max(0, t - 28), t), slice(max(0, t - 7), t)
    for g in goals:
        if g.group not in out:
            continue
        if g.metric == "fill":
            sl = w28 if g.window >= 28 else w7
            s, d = lg[f"{g.channel}_sold_p"][sl].sum(0), lg[f"{g.channel}_dem_p"][sl].sum(0)
            if g.product != "all":
                i = ["milk", "curd", "paneer", "butter"].index(g.product)
                s, d = s[i], d[i]
            else:
                s, d = s.sum(), d.sum()
            v = s / d if d > 0 else 1.0
        elif g.metric == "waste":
            i = ["milk", "curd", "paneer", "butter"].index(g.product)
            w = sum(lg[f"{c}_waste_p"][w28, i].sum() for c in ("kir", "ds", "mt", "mum")) + lg["plant_waste"][w28, i].sum()
            p = lg["production"][w28, i].sum()
            v = w / p if p > 0 else 0.0
        elif g.metric == "loyal_change":
            a, b = lg["h_loyal"][max(0, t - 29)].sum(), lg["h_loyal"][t - 1].sum()
            v = b / a - 1 if a > 0 else 0.0
        elif g.metric == "ward_waste_share":
            if t - e.warmup_days < 90 and t < 90:                          # not yet judgeable (as GoalBook)
                continue
            ww = lg["w_waste"][max(0, t - g.window):t].sum(0)              # year to date, as metrics.G6
            v = ww.max() / ww.sum() if ww.sum() > 0 else 0.0
        else:
            continue
        out[g.group].append(0.0 if g.met(v) else 1.0)
    return {g: float(np.mean(v)) if v else 0.0 for g, v in out.items()}


def features(sup: Supervisor, O: dict, thursday_days: int) -> np.ndarray:
    st = sup.status.set_index("id")
    f = []
    for g in sup.goals:
        if g.group in ("G1", "G2", "G6", "G7", "G8"):
            gap = st.loc[g.id, "gap"]
            f.append(float(np.clip(gap * (10 if g.group != "G8" else 30), -3, 3)) if np.isfinite(gap) else -3.0)
    q = sup.q
    hot = float(np.sum(np.asarray(O["tmax_week"]) >= q.hot_c)) / 7
    f += [hot, float(bool(O.get("fest_ahead"))), float(O["fest"]), float(np.clip((sup.supply.ratio - 1) * 5, -3, 3)),
          float(O["working"] / q.reefers), float(O["flood"]), float(np.asarray(O["hub_failed"]).max()), float(O["promo"]),
          float(np.clip((sup.retail.inflation().max() - 1) * 5, -3, 3)),
          float(np.clip(np.abs(sup.sensor.hub_level() - 1).max() * 10, 0, 3)), thursday_days / 4.0,
          np.sin(2 * np.pi * O["doy"] / DAYS_PER_YEAR), np.cos(2 * np.pi * O["doy"] / DAYS_PER_YEAR)]
    plan = np.maximum(1.0, np.asarray(O["plan"], float))
    f += list(np.clip(np.asarray(O["plant"], float) / plan, 0, 3))
    return np.asarray(f, np.float32)


def randomised_truth(q, rng):
    """Domain randomisation of the training world (hidden parameters the twin does not know)."""
    pc = tuple(np.array(q.per_capita) * rng.uniform(0.9, 1.1))
    sh = rng.uniform(-0.1, 0.12)
    return q.with_(per_capita=pc, k_base_low=q.k_base_low + sh, k_base_high=q.k_base_high + sh,
                   weakness_sigma=float(rng.uniform(0.25, 0.5)), p_cut_normal=float(q.p_cut_normal * rng.uniform(0.6, 1.6)),
                   p_cut_heat=float(rng.uniform(0.1, 0.35)),
                   hub_demand_mult=tuple(float(v) for v in rng.uniform(0.92, 1.08, NHUB)))


def random_events(rng, t0: int, t1: int) -> list:
    ev = []
    if rng.random() < 0.5:
        ev.append((int(rng.integers(t0 + 84, t0 + 170)), "heat", dict(days=int(rng.integers(5, 15)), boost_c=4.0)))
    if rng.random() < 0.3:
        ev.append((int(rng.integers(t0 + 180, t0 + 250)), "flood", dict(days=7)))
    if rng.random() < 0.3:
        ev.append((int(rng.integers(t0, t1 - 40)), "crunch", dict(days=31)))
    if rng.random() < 0.2:
        ev.append((int(rng.integers(t0, t1 - 20)), "hub_failure", dict(days=14, hub=int(rng.integers(NHUB)))))
    if rng.random() < 0.4:
        ev.append((int(rng.integers(t0, t1 - 30)), "demand_shift", dict(days=1, hub=int(rng.integers(NHUB)),
                                                                        mult=float(rng.choice([0.88, 0.92, 1.08])))))
    if rng.random() < 0.3:
        ev.append((int(rng.integers(t0, t1 - 14)), "promo", dict(days=14, weeks=2)))
    return ev


class TwinWorldEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, seed_base: int = 10_000, reality: bool = False, real_weather: bool = False,
                 warm_weeks: int = 8, weeks: int = 44, scenario: str = "Baseline", fixed_seed: int | None = None):
        super().__init__()
        self.seed_base, self.reality, self.real_weather = seed_base, reality, real_weather
        self.warm_weeks, self.weeks, self.scenario, self.fixed_seed = warm_weeks, weeks, scenario, fixed_seed
        self.goals = load_goals()
        self.action_space = gym.spaces.MultiDiscrete([len(APPETITE), len(WSCALE), len(BIAS), len(ALLOW),
                                                      len(SECOND), len(THURSDAY)])
        n = sum(1 for g in self.goals if g.group in ("G1", "G2", "G6", "G7", "G8")) + 13 + NPROD
        self.observation_space = gym.spaces.Box(-5, 5, (n,), np.float32)
        self.lam = dict(LAMBDA0)
        self.ep = 0
        self.e = self.sup = None

    def set_lambda(self, lam: dict):
        self.lam = dict(lam)

    def _day(self):
        for (t, kind, kw) in self.events:
            if t == self.e.t:
                self.e.inject(kind, **kw)
        self.e.day()
        O = observe_day(self.e)
        self.sup.observe(O)
        return O

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        from ..experiments import real_weather_feed, reality_params, weather_years
        self.ep += 1
        s = self.fixed_seed if self.fixed_seed is not None else (seed if seed is not None else self.seed_base + self.ep)
        rng = np.random.default_rng([s, 4242])
        q = real_params()
        feed, cal = {}, None
        if self.reality:
            truth = reality_params(q)
            if self.real_weather:
                yrs = weather_years(s)
                feed, cal = real_weather_feed(yrs), yrs
            self.events = []
        else:
            truth = randomised_truth(q, rng)
        self.sup = Supervisor(q, auto=True, verify=False, replan_on_alarm=False)
        years = (self.warm_weeks + self.weeks) // 52 + 2
        self.e = Engine(params=truth, scenario=SCENARIOS[self.scenario], policy=LivePolicy(self.sup), seed=s,
                        years=years, weather_feed=feed, cal_years=cal)
        if not self.reality:
            self.events = random_events(rng, self.warm_weeks * 7, (self.warm_weeks + self.weeks) * 7)
        self.sup.current_action = heat_aware_action(dict(heat=0))
        O = None
        for _ in range(self.warm_weeks * 7):
            if self.e.t % 7 == 0:
                self.sup.current_action = heat_aware_action(dict(heat=self.e.heat))
            O = self._day()
        self.week, self.thursday_days = 0, 0
        self.trace = []
        return features(self.sup, O, 0), {}

    def plan(self, a: dict) -> dict:
        return strategy_plan(self.sup, a)

    def step(self, action):
        a = decode(action)
        act = self.plan(a)
        self.sup.current_action = dict(act)                 # Monday's policy hook executes it
        t0 = self.e.t
        thu = 0
        for _ in range(7):
            O = self._day()
            thu += int(O["thursday"])
        lg = self.e.log
        profit = float((lg["revenue"][t0:self.e.t] - lg["cost"][t0:self.e.t]).sum())
        viol = true_violations(self.e, self.goals)
        r_profit = (profit - PROFIT_REF) / PROFIT_SCALE
        penalty = sum(self.lam[g] * viol[g] for g in GROUPS)
        reward = float(r_profit - penalty)
        self.week += 1
        self.thursday_days = thu
        obs = features(self.sup, O, thu)
        self.trace.append(dict(t=t0, **a, profit=profit, **{f"viol_{g}": v for g, v in viol.items()}, reward=reward,
                               thursday_days=thu))
        truncated = self.week >= self.weeks or self.e.t + 7 >= self.e.days
        info = dict(profit=profit, viol=viol, thursday=thu, **a)
        return obs, reward, False, truncated, info


def strategy_plan(sup: Supervisor, a: dict) -> dict:
    """The agent's strategy -> a concrete plan: allocator at the chosen appetite / weights / allowances, the
    supply bias on the production request, the chosen second-drop mode and the Thursday switch."""
    O = sup.last_O
    inp = sup.inputs(O)
    pm, rm = 0.15 * a["allow"], 1.0 + 0.6 * a["allow"]
    sol = allocator.solve(inp, sup.goals, sup.q, appetite=a["appetite"], weight_scale=a["weight_scale"],
                          push_max=pm, room_max=rm)
    base = heat_aware_action(dict(heat=O["heat"]))
    if not sol.get("ok"):
        act = dict(base)
        sol = {}
    else:
        act = allocator.to_action(sol, inp, sup.q, base, push_max=pm, room_max=rm)
        act["plan_mult"] = np.clip(np.asarray(act["plan_mult"]) * a["bias"], 0.7, 1.6)
    mode = a.get("second_mode", 0)
    if mode == 0:
        sh = sup.second_drops(O, sol)
    elif mode == 1:
        sh = np.zeros(NHUB)
    else:
        risk = sup.risk.hub_dead_hours(int(O["heat"])) + sup.risk.hub_late()
        sh = np.zeros(NHUB)
        sh[np.argsort(-risk)[: (2 if mode == 2 else NHUB)]] = 1.0
    sh = sh * (1 - np.asarray(O["hub_failed"]))
    act["second_hubs"], act["second"] = sh, int(sh.sum())
    act["push"] = sup.protect_g6(np.asarray(act.get("push", np.zeros(NHUB)), float))
    act["thursday_rule"] = int(a.get("thursday_rule", 1))
    return act


# ---------------------------------------------------------------------- training with a dual update
def train(total_steps: int = 60_000, n_envs: int = 14, seed: int = 0, verbose: bool = True, tag: str = "run0"):
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import SubprocVecEnv

    def make(i):
        return lambda: TwinWorldEnv(seed_base=10_000 + 1000 * i + 100_000 * seed)

    venv = SubprocVecEnv([make(i) for i in range(n_envs)])
    lam = dict(LAMBDA0)
    curve = []

    class Dual(BaseCallback):
        def __init__(self):
            super().__init__()
            self.buf = []

        def _on_step(self):
            for inf in self.locals["infos"]:
                if "viol" in inf:
                    self.buf.append(dict(profit=inf["profit"], **inf["viol"]))
            return True

        def _on_rollout_end(self):
            if not self.buf:
                return
            df = pd.DataFrame(self.buf)
            for g in GROUPS:                                  # dual ascent on the goal multipliers
                lam[g] = float(np.clip(lam[g] + 2.0 * (df[g].mean() - TOL[g]), 0.0, 20.0))
            self.training_env.env_method("set_lambda", lam)
            curve.append(dict(iteration=len(curve), steps=int(self.num_timesteps), profit_week=float(df.profit.mean()),
                              **{f"viol_{g}": float(df[g].mean()) for g in GROUPS}, **{f"lambda_{g}": lam[g] for g in GROUPS}))
            if verbose:
                c = curve[-1]
                print(f"    it {c['iteration']:3d} steps {c['steps']:6d} profit/wk {c['profit_week'] / 1e7:.2f} cr "
                      + " ".join(f"{g}:{c['viol_' + g]:.2f}/{lam[g]:.1f}" for g in GROUPS), flush=True)
            self.buf = []

    model = PPO("MlpPolicy", venv, n_steps=44, batch_size=max(22, 44 * n_envs // 4), n_epochs=8, gamma=0.99, gae_lambda=0.95, learning_rate=3e-4,
                ent_coef=0.01, clip_range=0.2, seed=seed, verbose=0, policy_kwargs=dict(net_arch=[64, 64]))
    t0 = time.time()
    model.learn(total_timesteps=total_steps, callback=Dual())
    venv.close()
    out = schema.OUT / f"agent_ppo_{tag}.zip"
    model.save(out)
    (schema.OUT / f"agent_lambda_{tag}.json").write_text(json.dumps(lam), encoding="utf-8")
    lc = pd.DataFrame(curve).assign(run=tag, secs=time.time() - t0)
    lc.to_csv(schema.OUT / f"agent_learning_{tag}.csv", index=False)          # combined by combine_runs()
    return model, lc


def combine_runs(tags) -> pd.DataFrame:
    """Learning curves of several training runs -> the agent_learning table."""
    lc = pd.concat([pd.read_csv(schema.OUT / f"agent_learning_{t}.csv") for t in tags
                    if (schema.OUT / f"agent_learning_{t}.csv").exists()], ignore_index=True)
    schema.write(lc, "agent_learning")
    return lc


class AgentPolicyRunner:
    """Run the trained agent on reality (hidden truth, real weather): year 1 warm-up under the Heat-aware
    rule with the twin syncing, year 2 the agent decides every Monday."""
    _models = {}

    @classmethod
    def model(cls, path=None):
        key = str(path or MODEL_PATH)
        if key not in cls._models:
            from stable_baselines3 import PPO
            cls._models[key] = PPO.load(key, device="cpu")
        return cls._models[key]

    @classmethod
    def run(cls, seed: int, scenario: str = "Baseline", real_weather: bool = True, path=None):
        env = TwinWorldEnv(reality=True, real_weather=real_weather and scenario == "Baseline", warm_weeks=52,
                           weeks=52, scenario=scenario, fixed_seed=seed)
        m = cls.model(path)
        obs, _ = env.reset()
        done, X, A = False, [], []
        while not done:
            act, _ = m.predict(obs, deterministic=True)
            X.append(obs)
            A.append(act)
            obs, _, term, trunc, _ = env.step(act)
            done = term or trunc
        while env.e.t < env.e.days:                           # finish the year with the last plan
            env._day()
        tr = pd.DataFrame(env.trace)
        extra = dict(thursday_override_weeks=float((tr.thursday_days > 0).mean()) if len(tr) else np.nan,
                     mean_appetite=float(tr.appetite.mean()) if len(tr) else np.nan)
        cls.last_xy = (np.array(X), np.array(A))
        return env.e, extra


def distil(X: np.ndarray, A: np.ndarray, names: list[str], depth: int = 3) -> dict:
    """A small decision tree per action dimension (state -> strategy) a manager can read."""
    from sklearn.tree import DecisionTreeClassifier, export_text
    out = {}
    for j, dim in enumerate(("appetite", "weight_scale", "supply_bias", "allow_room_topup", "second_drop_mode",
                             "thursday_rule")):
        y = A[:, j]
        if len(np.unique(y)) == 1:
            out[dim] = dict(text=f"always option {int(y[0])}", fidelity=1.0)
            continue
        t = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=5, random_state=0).fit(X, y)
        out[dim] = dict(text=export_text(t, feature_names=names), fidelity=float(t.score(X, y)))
    return out


def feature_names(goals) -> list[str]:
    n = [f"gap {g.id}" for g in goals if g.group in ("G1", "G2", "G6", "G7", "G8")]
    n += ["hot days share", "festival ahead", "festival now", "milk ratio", "reefers working", "flood", "hub failed",
          "promo", "order inflation", "max hub demand shift", "thursday days", "season sin", "season cos"]
    n += [f"plant/plan {p}" for p in ("milk", "curd", "paneer", "butter")]
    return n
