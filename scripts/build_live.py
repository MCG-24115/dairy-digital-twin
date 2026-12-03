"""Build the Live city tables without rerunning the whole grid.

    python scripts/build_live.py                      # all 24 seed-0 showcase runs
    python scripts/build_live.py --only "S1 Flood|Twin-MPC" --procs 2

Each run is rerun with log_live=True and must reproduce the stored city_daily / hub_daily /
ward_daily exactly (eval days) before anything is written; then the accounting identities are
checked on the per-actor logs. A mismatch stops the build and names the differing columns.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dtwin import schema  # noqa: E402
from dtwin.engine import SCENARIOS  # noqa: E402
from dtwin.experiments import POLICIES  # noqa: E402
from dtwin.live import build_run, city_engine, city_geometry, write_masters  # noqa: E402


def build_one(args) -> dict:
    return build_run(*args)


def build(only=None, procs=1, years=2, verbose=True) -> list:
    runs = [tuple(o.split("|")[:2]) for o in only] if only else [(s, p) for s in SCENARIOS for p in POLICIES]
    jobs = sorted([(s, p, years) for s, p in runs], key=lambda j: j[1] != "Twin-MPC")
    if procs > 1 and len(jobs) > 1:
        with Pool(procs) as pool:
            res = pool.map(build_one, jobs, chunksize=1)
    else:
        res = [build_one(j) for j in jobs]
    e = city_engine()                                  # static geometry, shared by every run
    write_masters(e, city_geometry(e, refresh=True))
    if verbose:
        for r in res:
            st = "OK" if not r["diffs"] and not r["conservation"] else "FAIL"
            print(f"  [{st}] {r['run']:32s} {r['seconds']:5.1f}s  "
                  f"determinism: {'identical' if not r['diffs'] else r['diffs']}  "
                  f"conservation: {'6/6 pass' if not r['conservation'] else r['conservation']}"
                  + (f"  {r['mb']:.1f} MB" if "mb" in r else ""), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", action="append", help='"Scenario|Policy" (repeatable)')
    ap.add_argument("--procs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--years", type=int, default=2)
    a = ap.parse_args()
    t0 = time.time()
    res = build(a.only, a.procs, a.years)
    bad = [r for r in res if r["diffs"] or r["conservation"]]
    print(f"{len(res) - len(bad)}/{len(res)} runs built in {time.time() - t0:.0f} s -> {schema.LIVE}")
    if bad:
        sys.exit("live build FAILED: " + ", ".join(r["run"] for r in bad))


if __name__ == "__main__":
    main()
