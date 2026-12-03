"""Write docs/RESULTS.md from the outputs (so the numbers in the report are the numbers on disk)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dtwin import schema  # noqa: E402

ORDER = ["Baseline", "S1 Flood", "S2 Hotter summer", "S3 Reefer crunch", "S4 Perfect storm", "S5 Hub failure"]
POL = ["Habit", "Heat-aware", "Learned", "Twin-MPC"]
PRODUCTS = ["milk", "curd", "paneer", "butter"]


def table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def lakh(x):
    return f"{x / 1e5:,.2f}"


def main():
    m = schema.read_manifest()
    runs = schema.read("runs")
    summ = schema.read("summary")
    paired = schema.read("paired")
    vv = schema.read("vv_checks")
    L = ["# Results - Dairy Retail Digital Twin", "",
         f"{len(runs)} runs: 6 scenarios × 4 policies × {m.get('seeds')} seeds, {m.get('years')}-year runs with "
         f"year 1 as warm-up. Every process draws from its own random stream per day, so the runs of one seed share "
         f"the exogenous shock tape (weather, milk noise, outages, late routes) across policies and scenarios; "
         f"demand and behaviour draws are paired. Intervals are 95 % bootstrap over seeds. "
         f"Worst-5 % convention: the ceil(0.05 n) worst seed-years of a cell; with {m.get('seeds')} seeds that is "
         f"{max(1, int(np.ceil(0.05 * (m.get('seeds') or 0))))} year(s) = "
         f"{max(1, int(np.ceil(0.05 * (m.get('seeds') or 1)))) / max(1, (m.get('seeds') or 1)):.0%} of the cell: "
         f"tail statements are indicative.", ""]
    piv = []
    for sc in ORDER:
        for pol in POL:
            g = summ[(summ.scenario == sc) & (summ.policy == pol)].set_index("metric")
            if g.empty:
                continue
            f = lambda k, pct=True: (f"{100 * g.loc[k, 'mean']:.2f}%" if pct else lakh(g.loc[k, 'mean']))
            piv.append(dict(scenario=sc, policy=pol, kirana_fill=f("kir_fill"), mumbai_fill=f("mum_fill"),
                            app_fill=f("ds_fill"), waste=f("waste_total_share"),
                            profit_lakh_per_day=f("profit_per_day", False),
                            reward_lakh_per_day=f("reward_per_day", False),
                            goals_met=f"{g.loc['n_goals_met', 'mean']:.1f}", bullwhip=f"{g.loc['bullwhip', 'mean']:.2f}"))
    L += ["## Scenario × policy", "", table(pd.DataFrame(piv)), "",
          "Fills are pooled over products (diagnostic). Availability goal G1 is judged per product below.", ""]
    p = paired[paired.metric == "reward_per_day"].copy()
    if len(p):
        p["diff (₹ lakh/day)"] = (p["diff"] / 1e5).round(2)
        p["95% CI"] = "[" + (p.lo / 1e5).round(2).astype(str) + ", " + (p.hi / 1e5).round(2).astype(str) + "]"
        p["seeds better"] = (100 * p.better_share).round(0).astype(int).astype(str) + "%"
        p["scenario"] = pd.Categorical(p.scenario, ORDER)
        L += ["## Paired reward difference vs Habit (same seeds)", "",
              table(p.sort_values(["scenario", "policy"])[["scenario", "policy", "diff (₹ lakh/day)", "95% CI",
                                                           "seeds better"]]), ""]
    worst = runs.groupby(["scenario", "policy"]).apply(
        lambda d: (d.sort_values("reward_per_day").reward_per_day.head(max(1, int(np.ceil(0.05 * len(d))))).mean()),
        include_groups=False).rename("worst_5pct").reset_index()
    if len(worst):
        worst["scenario"] = pd.Categorical(worst.scenario, ORDER)
        w = worst.pivot(index="scenario", columns="policy", values="worst_5pct")[POL].map(lakh).reset_index()
        L += ["## Worst 5 % of years: mean reward (₹ lakh/day)", "", table(w), ""]
    g = runs.groupby(["scenario", "policy"])[[f"G{i}" for i in range(1, 9)] + ["G1_pooled"]].mean().reset_index()
    for c in [f"G{i}" for i in range(1, 9)] + ["G1_pooled"]:
        g[c] = (100 * g[c]).round(0).astype(int).astype(str) + "%"
    g = g.rename(columns={"G1_pooled": "G1 pooled (old)"})
    L += ["## Share of seeds meeting each goal", "", table(g), "",
          "G1 = every product in every channel at its 4-week demand-weighted target (92 % kirana and app, 95 % "
          "supermarket). 'G1 pooled (old)' is the earlier definition (products pooled, unweighted weekly mean), kept "
          "for comparison. G7 is judged on the exogenous stress weeks (heat, flood, reefer crunch, hub failure), the "
          "same weeks for every policy.", ""]
    cols = [f"G1_min_{ch}_{p}" for ch in ("kir", "ds", "mt") for p in PRODUCTS]
    if all(c in runs for c in cols):
        b = runs[runs.scenario == "Baseline"].groupby("policy")[cols].mean()
        rows = []
        for ch, lab in (("kir", "kirana (92 %)"), ("ds", "dark store (92 %)"), ("mt", "supermarket (95 %)")):
            for pol in POL:
                if pol in b.index:
                    rows.append(dict(channel=lab, policy=pol, **{p: f"{100 * b.loc[pol, f'G1_min_{ch}_{p}']:.1f}%"
                                                                  for p in PRODUCTS}))
        L += ["### G1 drill-down (Baseline): worst 4-week fill by product, mean over seeds", "",
              table(pd.DataFrame(rows)), "",
              "Most common failing cell: " + ", ".join(f"{k} ({v})" for k, v in
                                                       runs.G1_worst.value_counts().head(3).items()) + ".", ""]
    # ---------------------------------------------------------------- twin
    fid = schema.read("twin_fidelity")
    if len(fid):
        f = fid[fid.t >= 364].copy()
        f["ape"] = (f.kir_sales / f.obs_kir_sales - 1).abs()
        t = f.groupby("variant").agg(mape=("ape", "mean"), forecasts=("ape", "size"), seeds=("seed", "nunique"))
        by_seed = f.groupby(["variant", "seed"]).ape.mean().groupby("variant").agg(["min", "max"])
        t = t.join(by_seed).reset_index()
        t["kirana-sales MAPE (leads 1-7)"] = (100 * t.mape).round(2).astype(str) + "%"
        t["range over seeds"] = (100 * t["min"]).round(2).astype(str) + "-" + (100 * t["max"]).round(2).astype(str) + "%"
        L += ["## Digital twin", "",
              "Reality = actor engine with hidden parameters (demand per household × 1.05, shopkeepers +0.05 caution, "
              "ward weakness σ 0.45, MSEDCL outage rate) and real Pune heat-wave weeks (a different pair of years per "
              "seed). The twin starts from nominal values and reads reality only through the observation interface.", "",
              "### Observation interface", ""]
        ob = schema.read("twin_observability")
        if len(ob):
            L += [table(ob), ""]
        L += ["### Estimators on matched trajectories", "",
              "Every variant forecasts the same reality (Heat-aware in control) from the same report sample, at the "
              "same Mondays of the evaluation year, for the same action, with regimes held at the Monday value.", "",
              table(t[["variant", "kirana-sales MAPE (leads 1-7)", "range over seeds", "forecasts", "seeds"]]), ""]
        cal = schema.read("twin_calibration")
        c = cal[cal.variant == "synced + calibrated"]
        if len(c):
            est = c.groupby("seed").demand_scale.apply(lambda s: s.tail(10).mean())
            L += [f"Calibrated demand level (last 10 weeks): mean {est.mean():.3f}, seeds {est.min():.3f}-{est.max():.3f}"
                  f" (hidden truth 1.05). Sales identify demand × the twin's own household estimate, not demand alone.",
                  ""]
    out = schema.read("twin_outcomes")
    if len(out):
        o = out.groupby("variant")[["kir_fill", "mum_fill", "profit_per_day", "reward_per_day",
                                    "waste_total_share"]].mean().reset_index()
        o["kir_fill"] = (100 * o.kir_fill).round(2)
        o["mum_fill"] = (100 * o.mum_fill).round(2)
        o["profit_per_day"] = (o.profit_per_day / 1e5).round(2)
        o["reward_per_day"] = (o.reward_per_day / 1e5).round(2)
        o["waste_total_share"] = (100 * o.waste_total_share).round(3)
        L += [f"### Closed loop in the hidden-truth reality ({out.seed.nunique()} seeds)", "",
              "Mean outcomes (fill %, ₹ lakh/day, waste %):", "", table(o), ""]
        tp = schema.read("twin_paired")
        tp = tp[tp.metric == "reward_per_day"].copy()
        if len(tp):
            tp["diff (₹/day)"] = tp["diff"].round(0).astype(int)
            tp["95% CI"] = "[" + tp.lo.round(0).astype(int).astype(str) + ", " + tp.hi.round(0).astype(int).astype(str) + "]"
            tp["seeds better"] = (100 * tp.better_share).round(0).astype(int).astype(str) + "%"
            L += ["Paired reward difference vs Heat-aware (same seeds, same weather):", "",
                  table(tp[["variant", "diff (₹/day)", "95% CI", "seeds better"]]), ""]
    # ---------------------------------------------------------------- learning
    lc = schema.read("learning_curve")
    if len(lc) and "policy_change" in lc and lc.policy_change.notna().any():
        last = float(lc.policy_change.dropna().iloc[-1])
        L += ["## Learned policy", "",
              f"{int(lc.episode.max()) + 1} training years; greedy action changed in {100 * last:.1f} % of visited states "
              f"at the last check ({'converged' if last < 0.01 else 'NOT converged: stopping rule < 1 % not met'}); "
              f"{int(lc.visited_states.iloc[-1])} of 144 states visited.", ""]
    # ---------------------------------------------------------------- V&V
    if len(vv):
        k = vv[vv.counted]
        v = k.assign(result=k.passed.map({True: "PASS", False: "FAIL"}))
        v["value"] = v.value.map(lambda x: f"{x:.4g}")
        L += [f"## Verification and validation: {int(k.passed.sum())}/{len(k)} falsifiable checks pass", "",
              table(v[["result", "check", "category", "metric", "value", "threshold"]]), ""]
        n = vv[~vv.counted].copy()
        if len(n):
            n["value"] = n.value.map(lambda x: f"{x:.4g}")
            L += ["Not counted (cannot fail by construction, or information only):", "",
                  table(n[["check", "category", "metric", "value", "detail"]]), ""]
        L += ["### Findings behind the failures", ""]
        for r in k[~k.passed].itertuples():
            L.append(f"* **{r.check}** - {r.detail or r.metric}")
    sens = schema.read("sensitivity")
    if len(sens):
        s = sens[(sens.metric == "kir_fill") & ~sens.param.str.startswith("nominal")].copy()
        s = s.reindex(s.delta_vs_nominal.abs().sort_values(ascending=False).index).head(10)
        s["Δ kirana fill (points)"] = (100 * s.delta_vs_nominal).round(3)
        L += ["", "## Sensitivity (one at a time, Heat-aware; each parameter in the scenario where it acts)", "",
              table(s[["param", "level", "value", "scenario", "Δ kirana fill (points)"]]), "",
              "This sweep does not test whether the policy ranking is robust to these parameters."]
    calf = ROOT / "outputs" / "sfd_calibration.json"
    if calf.exists():
        c = json.loads(calf.read_text())
        L += ["", f"SFD calibration: Demand spread {c['demand_spread']:.2f} makes the SFD kirana fill "
                  f"{100 * c['sfd_after']['kir_fill']:.2f}% = engine {100 * c['engine_mean']['kir_fill']:.2f}% "
                  f"(file value gave {100 * c['sfd_before']['kir_fill']:.2f}%)."]
    L += v2_sections()
    L.insert(1, f"Run `{m.get('run_id', '?')}` (config {m.get('config_hash', '?')}), generated from the outputs of that "
                f"run only; every table carries the same id in its metadata.")
    outp = ROOT / "docs" / "RESULTS.md"
    outp.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote", outp)


def v2_sections() -> list[str]:
    L = []
    o, p = schema.read("twin_v2_outcomes"), schema.read("twin_v2_paired")
    if len(o):
        L += ["", "## Live twin v2: closed loop on the hidden-truth reality", "",
              f"{o.seed.nunique()} seeds; each Baseline seed replays a different pair of complete real Pune weather years "
              f"(Open-Meteo 2017-2024). Year 1: the twin syncs and learns while the Heat-aware rule plans; year 2 is "
              f"scored on the TRUE goals (G1 per product and channel). Paired against Heat-aware with 95 % bootstrap "
              f"intervals.", ""]
        g = o.groupby(["scenario", "policy"]).agg(kirana_fill=("kir_fill", "mean"), dark_store_fill=("ds_fill", "mean"),
                                                  supermarket_fill=("mt_fill", "mean"), mumbai_fill=("mum_fill", "mean"),
                                                  goals_met=("n_goals_met", "mean"), worst_G1_gap=("G1_worst_gap", "mean"),
                                                  profit_lakh=("profit_per_day", "mean"), n=("seed", "count")).reset_index()
        for c in ("kirana_fill", "dark_store_fill", "supermarket_fill", "mumbai_fill"):
            g[c] = g[c].map(lambda x: f"{100 * x:.2f}%")
        g["worst_G1_gap"] = g.worst_G1_gap.map(lambda x: f"{100 * x:+.2f} pts")
        g["goals_met"] = g.goals_met.map(lambda x: f"{x:.2f}")
        g["profit_lakh"] = g.profit_lakh.map(lakh)
        L += [table(g), ""]
    if len(p):
        q = p[p.metric.isin(["n_goals_met", "G1_worst_gap", "profit_per_day", "kir_fill", "ds_fill",
                             "waste_total_share"])].copy()
        q["diff"] = [f"{d:,.4g}" for d in q["diff"]]
        q["95% CI"] = [f"[{a:,.4g}, {b:,.4g}]" for a, b in zip(q.lo, q.hi)]
        q["seeds better"] = q.better_share.map(lambda x: f"{x:.0%}")
        L += ["### Paired difference vs Heat-aware (same seeds, same weather years)", "",
              table(q[["scenario", "policy", "metric", "diff", "95% CI", "n", "seeds better"]]), ""]
    if len(o):
        runs_ = o[o.policy.str.contains(r" run\d", regex=True)]
        if len(runs_):
            sp = runs_.assign(family=runs_.policy.str.replace(r" run\d+", "", regex=True)).groupby(["family", "policy"])[
                ["ds_fill", "profit_per_day", "n_goals_met"]].mean().reset_index()
            sp["ds_fill"] = sp.ds_fill.map(lambda x: f"{100 * x:.2f}%")
            sp["profit_per_day"] = sp.profit_per_day.map(lakh)
            sp["n_goals_met"] = sp.n_goals_met.map(lambda x: f"{x:.2f}")
            L += ["### Spread across independent PPO training runs (same test seeds)", "",
                  "RL results vary by training seed, so each agent was trained 3 times (training seeds 0-2) and every "
                  "run is evaluated; the '[mean of N runs]' rows in the tables above average them per test seed.", "",
                  table(sp), ""]
    so, spp = schema.read("twin_v2_scen_outcomes"), schema.read("twin_v2_scen_paired")
    if len(so):
        g = so.groupby(["scenario", "policy"]).agg(kirana=("kir_fill", "mean"), dark_store=("ds_fill", "mean"),
                                                   mumbai=("mum_fill", "mean"), goals=("n_goals_met", "mean"),
                                                   profit_lakh=("profit_per_day", "mean"), n=("seed", "count")).reset_index()
        for c in ("kirana", "dark_store", "mumbai"):
            g[c] = g[c].map(lambda x: f"{100 * x:.2f}%")
        g["goals"] = g.goals.map(lambda x: f"{x:.2f}")
        g["profit_lakh"] = g.profit_lakh.map(lakh)
        L += ["## Disruption scenarios (out of distribution for the agent)", "",
              f"S1-S5 on synthetic weather, {so.seed.nunique()} seeds each, hidden-truth reality. The agent never trained "
              f"on these scripted events (its training worlds have random disruptions).", "", table(g), ""]
        if len(spp):
            q = spp[spp.metric.isin(["ds_fill", "profit_per_day", "n_goals_met"])].copy()
            q["diff"] = [f"{d:,.4g}" for d in q["diff"]]
            q["95% CI"] = [f"[{a_:,.4g}, {b_:,.4g}]" for a_, b_ in zip(q.lo, q.hi)]
            L += ["Paired vs Heat-aware:", "", table(q[["scenario", "policy", "metric", "diff", "95% CI", "n"]]), ""]
    a = schema.read("agent_learning")
    if len(a):
        last = a.sort_values("iteration").tail(5)
        L += ["## Option B: PPO strategy agent, learning and goal-satisfaction curve", "",
              f"{a.run.nunique()} training run(s), {int(a.steps.max()):,} weekly steps in randomised twin worlds "
              f"(seeds 10,000+). Last iterations (violation share per goal group and its dual multiplier):", "",
              table(last.assign(profit_week=last.profit_week.map(lambda x: f"{x / 1e7:.2f} cr")).round(3)), ""]
        tree = ROOT / "docs" / "AGENT_TREE.md"
        if tree.exists():
            L += [f"The agent's policy distilled into small decision trees: see `docs/AGENT_TREE.md`.", ""]
    return L


if __name__ == "__main__":
    main()
