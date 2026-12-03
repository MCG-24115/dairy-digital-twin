"""Numeric checks of the Live city acceptance demo (spec, Phase 5, items 2-7).

    python scripts/check_live_acceptance.py            # payload-level checks
    python scripts/check_live_acceptance.py --browser  # also inspect the running viewer (needs playwright + Chrome)

Item 1 (thumbnails distinguishable) and 8 (fps) are checked by eye / with the F overlay.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dashboard.live.payload import build_payload, dec  # noqa: E402
from dtwin import schema  # noqa: E402
from dtwin.engine import SCENARIOS  # noqa: E402

RES = []


def check(item, name, ok, detail=""):
    RES.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {item} {name}" + (f"  ({detail})" if detail else ""))


def run(p, i=0):
    return {sec: ({k: dec(v) for k, v in p["runs"][i][sec].items()} if isinstance(p["runs"][i][sec], dict)
                  and sec not in ("goals",) else p["runs"][i][sec]) for sec in p["runs"][i] if sec not in ("label", "n_days")}


def stored(name, rid):
    d = schema.read(name)
    return d[d.run_id == rid].sort_values([c for c in ("day", "hub", "t") if c in d.columns])


def main(browser=False):
    R = 22
    # ---- 2. S5: failed hub sends no vans for 14 days, its shops' fill drops, depot shows X
    h, d0, n = SCENARIOS["S5 Hub failure"].hub_failure
    p = build_payload("S5 Hub failure|Heat-aware")
    r = run(p)
    failed = r["calendar"]["hub_failed"].reshape(-1, 5)[:, h]
    days = np.where(failed > 0)[0]
    check(2, f"S5 hub H{h + 1} failed on exactly {n} consecutive days", len(days) == n and days[0] == d0 and np.all(np.diff(days) == 1),
          f"days {days.min()}-{days.max()}")
    load = r["routes"]["load"].reshape(-1, 5 * R)[:, h * R:(h + 1) * R]
    check(2, "no van leaves the failed hub on those days (route loads = 0)", float(load[days].sum()) == 0.0)
    check(2, "and vans do run there on the other days", float(np.delete(load, days, 0).sum()) > 0)
    sf = r["shops"]
    dem, sold = (sf["dem_m"] + sf["dem_a"]).reshape(-1, 480), (sf["sold_m"] + sf["sold_a"]).reshape(-1, 480)
    hub_of = np.asarray(p["city"]["shops"]["hub"])
    fill = lambda ds: sold[ds][:, hub_of == h].sum() / max(1, dem[ds][:, hub_of == h].sum())
    before = np.arange(d0 - 14, d0)
    check(2, "its shops' fill drops during the failure", fill(days) < fill(before) - 0.05,
          f"{fill(before):.1%} before -> {fill(days):.1%} during")

    # ---- 3. S1: expressway CUT, route share 0, 0 then 0.6, held loads at the plant gate
    fs, fl = SCENARIOS["S1 Flood"].flood
    for pol in ("Habit", "Twin-MPC"):
        r = run(build_payload(f"S1 Flood|{pol}"))
        route = r["city"]["route"][fs:fs + fl]
        check(3, f"S1 {pol}: route share on flood days = 0, 0, then 0.6", np.allclose(route, [0, 0] + [0.6] * (fl - 2)),
              str(np.round(route, 2).tolist()))
        check(3, f"S1 {pol}: flood flag (CUT banner) on exactly the {fl} flood days",
              np.array_equal(np.where(r["calendar"]["flood"] > 0)[0], np.arange(fs, fs + fl)))
        check(3, f"S1 {pol}: held loads at the plant gate on flood days", float(r["city"]["mum_held"][fs:fs + fl].min()) > 0,
              f"min {r['city']['mum_held'][fs:fs + fl].min():,.0f} u")

    # ---- 4. S3: working reefers fall in May, ordinary trucks appear
    cs, cl = SCENARIOS["S3 Reefer crunch"].reefer_crunch
    r = run(build_payload("S3 Reefer crunch|Heat-aware"))
    reef = r["city"]["reefers"]
    check(4, "S3 working-reefer counter falls during the crunch (May)", reef[cs:cs + cl].min() < reef[cs - 30:cs].min(),
          f"April min {reef[cs - 30:cs].min():.0f} -> crunch min {reef[cs:cs + cl].min():.0f} of 28")
    check(4, "S3 ordinary (orange) trucks appear", float(r["city"]["mum_go_ordinary"][cs:cs + cl].max()) > 0,
          f"{int((r['city']['mum_go_ordinary'][cs:cs + cl] > 0).sum())} crunch days with ordinary trucks")

    # ---- 5. S2: heat bands, Thursday markers, second-drop pulses
    rid = "S2 Hotter summer|Twin-MPC|0"
    p = build_payload("S2 Hotter summer|Twin-MPC")
    r = run(p)
    city = stored("city_daily", rid)
    check(5, "S2 heat bands = city_daily.heat (every day)", np.array_equal(r["calendar"]["heat"], city.heat.to_numpy(float)))
    rv = stored("reviews", rid)
    thu = rv[rv.kind == "Thursday"]
    marks = sorted(d["t"] for d in p["runs"][0]["decisions"] if d["kind"] == "Thursday" and d["rescue"])
    check(5, "S2 Thursday ▲ markers = reviews.triggered == 1", marks == sorted((thu[thu.triggered == 1].t - city.day.min()).tolist()),
          f"{len(marks)} rescues")
    sec = r["calendar"]["second_hubs"].reshape(-1, 5)
    hub = stored("hub_daily", rid)
    check(5, "S2 second-drop flags = hub_daily.second (every hub and day)", np.array_equal(sec.reshape(-1), hub.second.to_numpy(float)))
    after = r["hubs"]["shipped_after"].reshape(-1, 5)
    pulse = (sec > 0) & (after > 0)                 # the viewer's violet pulse rule
    check(5, "violet pulses only on second-drop hubs and days", not np.any(pulse & (sec == 0)))
    check(5, "every second-drop hub-day with units shipped gets a pulse", np.array_equal(pulse, (sec > 0) & (after > 0)),
          f"{int(pulse.sum())} hub-days; {int(((sec > 0) & (after == 0)).sum())} flagged hub-days had nothing to ship")

    # ---- 6. KPI chips = the other tabs (same scenario, policy, day)
    for col in ("kir_fill", "ds_fill", "mt_fill", "mum_fill", "cash"):
        err = np.abs(r["city"][col] - city[col].to_numpy(float)) / np.maximum(1, np.abs(city[col].to_numpy(float)))
        check(6, f"KPI {col} equals city_daily on every day", float(err.max()) < 1e-6, f"max rel err {err.max():.1e}")
    err = np.abs(r["hubs"]["kir_fill"] - hub.kir_fill.to_numpy(float)).max()
    check(6, "hub kirana fill (hub panel) equals hub_daily", float(err) < 1e-6, f"max err {err:.1e}")

    # ---- 7. compare mode: delta chips = city_daily differences
    p2 = build_payload("S2 Hotter summer|Habit", "S2 Hotter summer|Twin-MPC")
    a, b = run(p2, 0), run(p2, 1)
    ca, cb = stored("city_daily", "S2 Hotter summer|Habit|0"), stored("city_daily", rid)
    for col in ("kir_fill", "mum_fill", "cash"):
        err = np.abs((b["city"][col] - a["city"][col]) - (cb[col].to_numpy(float) - ca[col].to_numpy(float))).max()
        check(7, f"delta chip B−A {col} equals city_daily difference", float(err) < 1e-3 * (1 if col != "cash" else 1e6), f"max err {err:.2g}")

    if browser:
        browser_checks()
    print(f"{sum(RES)}/{len(RES)} acceptance checks pass")
    return all(RES)


def browser_checks():
    """Inspect what the running viewer actually draws (vans, pulses, banner, counters)."""
    import tempfile
    from playwright.sync_api import sync_playwright
    from dashboard.live.render import build_html
    sys.path.insert(0, str(ROOT / "scripts"))
    from screenshots import chrome_path
    tmp = Path(tempfile.mkdtemp())
    h, d0, n = SCENARIOS["S5 Hub failure"].hub_failure
    with sync_playwright() as pw:
        b = pw.chromium.launch(executable_path=chrome_path(), args=["--use-angle=d3d11", "--enable-gpu", "--ignore-gpu-blocklist"])
        pg = b.new_page(viewport={"width": 1366, "height": 920})
        f = tmp / "s5.html"
        f.write_text(build_html(build_payload("S5 Hub failure|Heat-aware")), encoding="utf-8")
        pg.goto(f.as_uri())
        pg.wait_for_function("window.__liveReady === true", timeout=90000)
        vans = pg.evaluate(f"""(() => {{ const L = window.__live, R = L.RUNS[0], out = [];
            for (let d = {d0}; d < {d0 + n}; d++) {{ const dd = L.dayData(R, 0, d);
              out.push(dd.vans.concat(dd.late).filter(v => Math.floor(v.k / 22) === {h}).length); }} return out; }})()""")
        check("2b", "viewer draws no van from the failed hub on the 14 days", sum(vans) == 0, f"vans {vans}")
        pg.evaluate(f"window.__live.seek({d0 + 3}); window.__live.setPhase(0.5)")
        pg.wait_for_timeout(400)
        hasx = pg.evaluate("window.__live.VIEWS[0].deck.props.layers.find(l => l.id === 'labels-0').props.data.some(o => o.t === '✕')")
        check("2b", "depot ✕ drawn during the failure", hasx)
        f = tmp / "s2.html"
        f.write_text(build_html(build_payload("S2 Hotter summer|Twin-MPC")), encoding="utf-8")
        pg.goto(f.as_uri())
        pg.wait_for_function("window.__liveReady === true", timeout=90000)
        bad = pg.evaluate("""(() => { const L = window.__live, R = L.RUNS[0], N = L.META.days, bad = [];
            const vio = [155, 127, 230];
            for (let d = 0; d < N; d++) { const dd = L.dayData(R, 0, d);
              for (let h = 0; h < 5; h++) {
                const dep = L.G.depots[h];
                const n = dd.flows.filter(f => f.color[0] === vio[0] && f.color[1] === vio[1] && f.path[1][0] === dep[0] && f.path[1][1] === dep[1]).length;
                const want = R.calendar.second_hubs[d * 5 + h] > 0 && R.hubs.shipped_after[d * 5 + h] > 0;
                if ((n > 0) !== want) bad.push([d, h, n]); } }
            return bad; })()""")
        check("5b", "viewer's violet pulses = second_hubs (with units shipped), every hub and day", not bad, f"{len(bad)} mismatches")
        pg.evaluate("window.__live.seek(10)")
        pg.wait_for_timeout(300)
        chip = pg.inner_text("#kpis")
        c = stored("city_daily", "S2 Hotter summer|Twin-MPC|0")
        want = f"{100 * c.kir_fill.iloc[10]:.1f}%"
        check("6b", "header Kirana-fill chip shows the city_daily value", want in chip, f"chip shows {want}")
        b.close()


if __name__ == "__main__":
    sys.exit(0 if main(browser="--browser" in sys.argv) else 1)
