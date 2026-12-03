"""Closed-loop evaluation of the twin against the benchmarks, on the hidden-truth reality.

Every policy runs on the same seeds (common random numbers) and, for the real-weather test, the same
pair of complete Pune weather years per seed (2017-18 ... 2023-24). Year 1 is warm-up (the twin syncs
and learns but plans with the Heat-aware rule); year 2 is scored on the TRUE goals (metrics.goals),
never on the twin's own estimates. Test seeds 0-99 are used only here (the RL agent trains on 10,000+
and is tuned on 5,000+).
"""
from __future__ import annotations

import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from .. import schema
from ..config import DAYS_PER_YEAR, real_params
from ..engine import SCENARIOS, Engine
from ..metrics import bootstrap_ci, goals
from ..policies import Habit, HeatAware

OUTCOMES = ["kir_fill", "ds_fill", "mt_fill", "mum_fill", "profit_per_day", "reward_per_day", "waste_total_share",
            "n_goals_met", "G1_worst_gap", "rival_households_end"]
LOWER_BETTER = {"waste_total_share", "rival_households_end"}


def run_policy(args) -> dict:
    policy, seed, scenario, real_weather = args
    from ..experiments import real_weather_feed, reality_params, weather_years
    from ..twin import TwinMPC
    from .controller import LiveTwin
    t0 = time.time()
    q = real_params()
    truth = reality_params(q)
    yrs = weather_years(seed) if real_weather else None
    feed = real_weather_feed(yrs) if real_weather else {}
    cal = yrs if real_weather else None
    extra = {}
    run_tag = policy.split(" run")[-1] if " run" in policy else None
    path = None if run_tag is None else str(schema.OUT / f"agent_ppo_run{run_tag}.zip")
    if policy == "Twin (Option A)" or policy.startswith("Twin (B on A)"):
        L = LiveTwin(seed=seed, scenario=scenario, years=2, real_weather=real_weather, log_live=False,
                     agent_path=path or (str(schema.OUT / "agent_ppo.zip") if policy.startswith("Twin (B on A)")
                                         else None))
        L.warm_up(DAYS_PER_YEAR).step(DAYS_PER_YEAR)
        e = L.e
        dec = pd.DataFrame(L.sup.decisions)
        ov = pd.DataFrame(L.sup.overrides)
        extra = dict(alarm_replans=int(sum(1 for r in L.log if "ALARM" in r["text"])),
                     plans_infeasible=float(dec.n_infeasible.mean()) if len(dec) else np.nan,
                     override_rate=float(ov.overridden.mean()) if len(ov) else np.nan)
    elif policy.startswith("Twin (Option B)"):
        from .agent import AgentPolicyRunner
        e, extra = AgentPolicyRunner.run(seed=seed, scenario=scenario, real_weather=real_weather, path=path)
    else:
        pol = {"Habit": Habit(), "Heat-aware": HeatAware(), "Twin-MPC (v1)": TwinMPC(twin_params=q)}[policy]
        e = Engine(params=truth, scenario=SCENARIOS[scenario], policy=pol, seed=seed, years=2, weather_feed=feed,
                   cal_years=cal).run()
    g = goals(e.city_frame(), e.hub_frame(), e.ward_frame())
    row = dict(policy=policy, seed=seed, scenario=scenario, weather=f"{yrs[0]}-{yrs[1]}" if yrs else "synthetic",
               secs=round(time.time() - t0, 1), **{k: g[k] for k in OUTCOMES}, **{f"G{i}": bool(g.get(f"G{i}", False))
                                                                                   for i in range(1, 9)}, **extra)
    row["G1_worst"] = g["G1_worst"]
    return row


def add_run_means(df: pd.DataFrame) -> pd.DataFrame:
    """For agent policies trained more than once, add a '<name> [mean of N runs]' row per (scenario, seed): the
    average outcome over the training runs (RL varies by training seed; report the mean and the spread)."""
    out = [df]
    for prefix in ("Twin (Option B)", "Twin (B on A)"):
        sub = df[df.policy.str.startswith(prefix + " run")]
        n = sub.policy.nunique()
        if n >= 2:
            num = [c for c in sub.columns if c not in ("policy", "seed", "scenario", "weather", "G1_worst")
                   and pd.api.types.is_numeric_dtype(sub[c])]
            m = sub.groupby(["scenario", "seed", "weather"], as_index=False)[num].mean()
            m["policy"] = f"{prefix} [mean of {n} runs]"
            out.append(m)
    return pd.concat(out, ignore_index=True)


def paired(df: pd.DataFrame, ref: str = "Heat-aware") -> pd.DataFrame:
    rows = []
    for (sc, pol), g in df[df.policy != ref].groupby(["scenario", "policy"]):
        b = df[(df.policy == ref) & (df.scenario == sc)].set_index("seed")
        g = g.set_index("seed")
        idx = g.index.intersection(b.index)
        for m in OUTCOMES:
            d = g.loc[idx, m].astype(float) - b.loc[idx, m].astype(float)
            mean, lo, hi = bootstrap_ci(d)
            better = (d < 0) if m in LOWER_BETTER else (d > 0)
            rows.append(dict(scenario=sc, policy=pol, reference=ref, metric=m, diff=mean, lo=lo, hi=hi, n=len(d),
                             better_share=float(better.mean())))
    return pd.DataFrame(rows)


def closed_loop(policies, seeds, scenarios=("Baseline",), real_weather=True, procs=14, tag="twin_v2",
                verbose=True, merge=False) -> pd.DataFrame:
    jobs = [(p, s, sc, real_weather and sc == "Baseline") for sc in scenarios for s in seeds for p in policies]
    jobs.sort(key=lambda j: not j[0].startswith("Twin ("))
    t0 = time.time()
    if procs > 1:
        with Pool(procs) as pool:
            rows = pool.map(run_policy, jobs, chunksize=1)
    else:
        rows = [run_policy(j) for j in jobs]
    df = pd.DataFrame(rows)
    df = add_run_means(df)
    if merge:                                     # keep earlier rows of the policies not re-run now
        old = schema.read(f"{tag}_outcomes")
        if len(old):
            keep = old[~old.set_index(["scenario", "policy"]).index.isin(df.set_index(["scenario", "policy"]).index)]
            df = pd.concat([keep, df], ignore_index=True)
    pr = paired(df)
    schema.write(df, f"{tag}_outcomes")
    schema.write(pr, f"{tag}_paired")
    if verbose:
        print(f"    {len(jobs)} closed-loop runs in {time.time() - t0:.0f} s")
        print(df.groupby(["scenario", "policy"])[["kir_fill", "ds_fill", "profit_per_day", "n_goals_met",
                                                  "G1_worst_gap"]].mean().round(4).to_string())
    return df
