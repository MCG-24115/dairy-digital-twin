"""One command for the whole digital twin pipeline (v2: the live twin).

    python run_all.py                    # full run
    python run_all.py --quick            # smoke test (2 seeds, short training)
    python run_all.py --skip-agent       # reuse the trained PPO agent (outputs/agent_ppo.zip)

Steps: real data -> EDA -> SFD reference runs -> SFD calibration -> v1 learner -> scenario x policy grid ->
v1 twin experiment -> sensitivity -> v2 live twin closed loop (Option A, Option B vs benchmarks, real
weather, hidden truth) -> V&V -> manifest -> RESULTS.md, EQUATIONS.md, EDA.md.
Every table carries the run id and config hash in its metadata; the reports are written from that run's
outputs only.  Then:  streamlit run dashboard/app.py   (the live cockpit is the "Live twin" page)
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from dtwin import calibrate, experiments, realdata, schema, vv  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--years", type=int, default=2)
    ap.add_argument("--episodes", type=int, default=120)
    ap.add_argument("--procs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--twin-seeds", type=int, default=10)
    ap.add_argument("--observer-seeds", type=int, default=6)
    ap.add_argument("--sens-seeds", type=int, default=4)
    ap.add_argument("--cl-seeds", type=int, default=14, help="closed-loop seeds of the v2 live twin")
    ap.add_argument("--cl-seed0", type=int, default=34, help="first test seed (0-33 were used while building A / B)")
    ap.add_argument("--scen-seeds", type=int, default=8, help="seeds per disruption scenario (S1-S5)")
    ap.add_argument("--scen-seed0", type=int, default=48)
    ap.add_argument("--agent-runs", type=int, default=3, help="independent PPO training runs (training seeds 0..n-1)")
    ap.add_argument("--agent-steps", type=int, default=40_000)
    ap.add_argument("--skip-agent", action="store_true")
    ap.add_argument("--skip-v1", action="store_true", help="skip the v1 grid / twin / sensitivity experiments")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--skip-fetch", action="store_true")
    a = ap.parse_args()
    if a.quick:
        a.seeds, a.episodes, a.twin_seeds, a.observer_seeds, a.sens_seeds = 2, 6, 2, 1, 2
        a.cl_seeds, a.agent_steps = 2, 2_000
    t0 = time.time()
    run_id = time.strftime("%Y%m%d-%H%M%S")
    schema.set_run(run_id, schema.config_hash())
    schema.OUT.mkdir(parents=True, exist_ok=True)
    step = lambda s: print(f"[{time.time() - t0:6.0f}s] {s}", flush=True)
    print(f"run {run_id}, config {schema.RUN['config_hash']}")

    step("1 real data (Open-Meteo, census, DataMeet, OSM, MSEDCL, prices) and EDA")
    if not a.skip_fetch:
        realdata.fetch()
    realdata.build()
    experiments.copy_real_tables()
    subprocess.run([sys.executable, "scripts/eda.py"], check=True)

    if not a.skip_v1:
        step("2 SFD reference runs (6 scenarios x 2 policies)")
        experiments.sfd_runs()
        step("3 calibrate SFD demand spread to the engine")
        calibrate.fit_demand_spread(seeds=4 if a.quick else 8)
        step(f"4 train the v1 tabular learner ({a.episodes} episodes, seeds 10,000+)")
        experiments.train(episodes=a.episodes)
        step(f"5 grid: 6 scenarios x 4 policies x {a.seeds} seeds, {a.years}-year runs (year 1 warm-up)")
        experiments.grid(seeds=a.seeds, years=a.years, procs=a.procs)
        step(f"6 v1 twin experiment (SFD estimators {a.observer_seeds} seeds, closed loop {a.twin_seeds} seeds)")
        experiments.twin_experiment(seeds=a.twin_seeds, observer_seeds=a.observer_seeds, years=a.years, procs=a.procs)
        step("7 sensitivity over the calibration register")
        experiments.sensitivity(seeds=a.sens_seeds, procs=a.procs)

    from dtwin.live.agent import combine_runs, train
    from dtwin.live.evaluate import closed_loop
    tags = [f"run{k}" for k in range(a.agent_runs)]
    if not a.skip_agent:
        for k, tag in enumerate(tags):
            step(f"8a train Option B {tag} (PPO, {a.agent_steps:,} weekly steps, randomised twin worlds, seeds 10,000+)")
            train(total_steps=a.agent_steps, n_envs=min(14, a.procs), seed=k, tag=tag)
    tags = [t for t in tags if (schema.OUT / f"agent_ppo_{t}.zip").exists()]
    if tags:
        combine_runs(tags)
    pols = ["Habit", "Heat-aware", "Twin-MPC (v1)", "Twin (Option A)"] + \
        [f"Twin (Option B) {t}" for t in tags] + [f"Twin (B on A) {t}" for t in tags]
    test = range(a.cl_seed0, a.cl_seed0 + a.cl_seeds)
    step(f"8 v2 live twin, closed loop on the hidden-truth reality, real weather, test seeds {test.start}-{test.stop - 1}:"
         f" {pols}")
    closed_loop(pols, seeds=test, procs=a.procs, tag="twin_v2")
    sc_pols = ["Heat-aware", "Twin (Option A)"] + ([f"Twin (Option B) {tags[0]}", f"Twin (B on A) {tags[0]}"] if tags else [])
    scen = ["S1 Flood", "S2 Hotter summer", "S3 Reefer crunch", "S4 Perfect storm", "S5 Hub failure"]
    step(f"8b disruption scenarios (out of distribution for the agent): {scen} x {sc_pols}, {a.scen_seeds} seeds")
    closed_loop(sc_pols, seeds=range(a.scen_seed0, a.scen_seed0 + a.scen_seeds), scenarios=scen, real_weather=False,
                procs=a.procs, tag="twin_v2_scen")
    if tags:
        subprocess.run([sys.executable, "scripts/agent_tree.py", "--seeds", "4", "--agent", tags[0]], check=False)

    step("9a Live city: rebuild + verify the 24 showcase runs' live tables, acceptance checks")
    live_build = subprocess.run([sys.executable, "scripts/build_live.py"], capture_output=True, text=True)
    live_acc = subprocess.run([sys.executable, "scripts/check_live_acceptance.py"], capture_output=True, text=True)
    print((live_build.stdout or "")[-600:], (live_acc.stdout or "")[-600:], sep="\n")
    step("9 verification and validation (v1 + live twin)")
    checks = vv.run_all()
    k = checks[checks.counted]
    ids = schema.run_ids()
    stale = sorted(n for n, i in ids.items() if i != run_id)
    schema.write_manifest(dict(run_id=run_id, config_hash=schema.RUN["config_hash"], seeds=a.seeds, years=a.years,
                               episodes=a.episodes, twin_seeds=a.twin_seeds, observer_seeds=a.observer_seeds,
                               cl_seeds=a.cl_seeds, cl_seed0=a.cl_seed0, scen_seeds=a.scen_seeds,
                               agent_runs=tags, agent_trained_here=not a.skip_agent,
                               agent_steps=a.agent_steps,
                               live_build_ok=live_build.returncode == 0, live_acceptance_ok=live_acc.returncode == 0,
                               runtime_s=round(time.time() - t0), checks_passed=int(k.passed.sum()),
                               checks_total=int(len(k)), rows_not_counted=int((~checks.counted).sum()),
                               tables_from_other_runs=stale))
    step("10 reports (written from this run's outputs only)")
    for script in ("scripts/make_report.py", "scripts/make_equation_sheet.py"):
        subprocess.run([sys.executable, script], check=True)
    step(f"done: {int(k.passed.sum())}/{len(k)} falsifiable checks pass "
         f"(+{int((~checks.counted).sum())} provenance/calibration/info rows). "
         f"{'All tables from this run.' if not stale else 'Tables from earlier runs: ' + ', '.join(stale)}  "
         f"Dashboard: streamlit run dashboard/app.py")


if __name__ == "__main__":
    main()
