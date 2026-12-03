"""Live city payload: one JSON document with the city geometry and 1-2 runs of the evaluation year.

    build_payload("S2 Hotter summer|Twin-MPC")                 # from stored outputs
    build_payload("S2 Hotter summer|Habit", "S2 Hotter summer|Twin-MPC")   # compare mode
    from_engine(engine)                                        # any run Engine (log_live=True): the mirror hook

Arrays are columnar, row-major [day][entity], base64 of little-endian typed arrays, zlib-deflated
when large (the viewer inflates them with DecompressionStream). Quantised where safe: ward fills
uint8 at 1/250, shop caution uint16 at 1/1000, shop units uint16 at 0.1 unit. City and hub series
are float32, so the KPI chips equal the other tabs.
"""
from __future__ import annotations

import base64
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from dtwin import schema  # noqa: E402
from dtwin.config import NHUB, NWARD, PRODUCTS  # noqa: E402
from dtwin.engine import SCENARIOS  # noqa: E402
from dtwin.experiments import base_params  # noqa: E402
from dtwin.live import city_engine, city_geometry, live_frames, read_live  # noqa: E402
from dtwin.metrics import BASE_DATE  # noqa: E402

PAYLOAD_SCHEMA = "live-1"
PL = [p.lower() for p in PRODUCTS]
CHANNEL_WASTE = ("kir_waste", "ds_waste", "mt_waste", "mum_waste", "plant_waste")

# phase of the day (fraction) -> engine tick and what the viewer animates (spec 3c)
PHASES = [(0.00, 0.05, "0-1", "Monday plan / Thursday check"), (0.05, 0.12, "2", "milk collection, powder"),
          (0.12, 0.22, "3", "production, plant dispatch, Mumbai trucks leave"),
          (0.22, 0.34, "4-5", "on-time vans"), (0.34, 0.42, "6", "morning customers"),
          (0.40, 0.48, "7", "late vans"), (0.48, 0.55, "8", "power cuts, souring"),
          (0.55, 0.63, "9", "second drop"), (0.63, 0.73, "10", "afternoon customers, spill to apps"),
          (0.73, 0.79, "11-12", "supermarkets, dark stores"), (0.79, 0.85, "13", "trucks reach Mumbai"),
          (0.85, 0.91, "14", "close: waste, caution"), (0.91, 0.96, "15-16", "evening orders"),
          (0.96, 1.00, "17-18", "households move, cash")]

GOALS = dict(kir_fill_target=0.92, ds_fill_target=0.92, mt_fill_target=0.95, fair_waste_share=0.20,
             mum_fill_target=0.95)

CITY_COLS = ["kir_fill", "ds_fill", "mt_fill", "mum_fill", "kir_dem", "kir_sold", "ds_dem", "ds_sold", "mt_dem",
             "mt_sold", "mum_dem", "mum_sold", "milk", "milk_avail", "powder", "powder_dried", "powder_used",
             "reefers", "route", "mum_held", "mum_wait_plant", "mum_loyal", "mum_rival", "mum_loose", "cash",
             "revenue", "cost", "reefer_trips", "ordinary_trips"]
LIVE_CITY = ["ds_take", "mt_take", "mum_take", "mum_go_cold", "mum_go_ordinary", "mum_held_spoil", "mum_shelf",
             "reefers_broken"]
HUB_COLS = ["kir_fill", "kir_dem", "kir_sold", "kir_waste", "kir_deliv", "kir_ordered", "kir_stock", "caution",
            "late", "cut", "cut_hours", "loyal", "migrant", "rival", "ds_dem", "ds_sold", "ds_fill", "ds_waste",
            "spill", "fill_share"]
LIVE_HUB = ["shipped_dawn", "shipped_after", "refused", "requested", "rationed"]
SHOP_U16 = ["deliv_m", "deliv_after", "refused", "dem_m", "sold_m", "dem_a", "sold_a", "spill", "sour", "waste",
            "stock_close", "order"]
DS_COLS = ["deliv_dawn", "deliv_after", "dem", "sold", "lost", "waste", "sour", "stock_close", "dead_hours", "spill_in"]


# ------------------------------------------------------------------ encoding
def enc(x, t="f32", scale=1.0) -> dict:
    """Typed array -> {t, s, n, z, b}. Value in JS = stored * s."""
    x = np.asarray(x, float).reshape(-1)
    if t == "f32":
        a = x.astype("<f4")
    else:
        q = np.round(x / scale)
        hi = 255 if t == "u8" else 65535
        if q.min() < 0 or q.max() > hi:
            raise ValueError(f"value out of range for {t} at scale {scale}: [{x.min()}, {x.max()}]")
        a = q.astype("<u1" if t == "u8" else "<u2")
    raw = a.tobytes()
    z = len(raw) >= 4096
    return dict(t=t, s=scale, n=int(a.size), z=int(z), b=base64.b64encode(zlib.compress(raw, 6) if z else raw).decode())


def dec(d) -> np.ndarray:
    """Inverse of enc (tests)."""
    raw = base64.b64decode(d["b"])
    raw = zlib.decompress(raw) if d["z"] else raw
    a = np.frombuffer(raw, {"f32": "<f4", "u8": "<u1", "u16": "<u2"}[d["t"]]).astype(float)
    return a if d["t"] == "f32" else a * d["s"]


def _fill(x):
    return enc(np.clip(np.asarray(x, float), 0, 1), "u8", 1 / 250)


# ------------------------------------------------------------------ decisions
def decision_log(rv: pd.DataFrame, ev0: int) -> list:
    out = []
    for r in rv.sort_values("t").itertuples():
        wk = int((r.t % 364) // 7)
        t = int(r.t - ev0)
        a = dict(forecast=int(r.a_forecast), margin=float(r.a_margin), kfirst=int(r.a_kfirst),
                 second=int(r.a_second), divert=int(r.a_divert))
        if r.kind == "Monday":
            parts = [f"Mon wk {wk}", f"plan {r.plan_units:,.0f} u/day", f"+{100 * a['margin']:.0f}% margin",
                     "weather-adjusted" if a["forecast"] else "last week's orders"]
            if a["kfirst"]:
                parts.append("kiranas first")
            parts.append(f"2nd drop: {a['second']} hubs" if a["second"] else "no 2nd drop")
            parts.append("Mumbai 10% → Pune" if a["divert"] else "Mumbai hold")
            out.append(dict(t=t, kind="Monday", text=" · ".join(parts), a=a, rescue=0))
        else:
            if r.triggered:
                why = (f"3-day kirana fill {100 * r.fill_recent:.1f}% < 92%" if r.fill_recent < 0.92
                       else "heat wave started")
                text = f"Thu wk {wk} · RESCUE: {why} → 2nd drop all hubs + kiranas first"
            else:
                text = f"Thu wk {wk} · check passed ({100 * r.fill_recent:.1f}%)"
            out.append(dict(t=t, kind="Thursday", text=text, a=a, rescue=int(r.triggered),
                            fill=round(float(r.fill_recent), 4)))
    return out


# ------------------------------------------------------------------ one run
def encode_run(label: str, live: dict, city: pd.DataFrame, hub: pd.DataFrame, ward: pd.DataFrame,
               reviews: pd.DataFrame, ev0: int) -> dict:
    """All inputs restricted to the evaluation days [ev0, ev0 + 364)."""
    city = city.sort_values("day").reset_index(drop=True)
    days = city.day.to_numpy()
    nd = len(days)
    hub = hub.sort_values(["day", "hub"])
    ward = ward.sort_values(["day", "ward_idx"])
    lc = live["live_city_daily"].set_index("day").loc[days]
    lh = live["live_hub_daily"].sort_values(["day", "hub_idx"])
    ls = live["live_shop_daily"].sort_values(["day", "shop_id"])
    lr = live["live_route_daily"].sort_values(["day", "hub_idx", "route"])
    ld = live["live_ds_daily"].sort_values(["day", "ds_id"])
    sum_p = lambda stem: sum(city[f"{stem}_{p}"].to_numpy(float) for p in PL)

    cal = {k: enc(city[k], "u8", 1) for k in ("heat", "festival", "flood", "stress", "promo", "crunch", "thursday",
                                              "kfirst")}
    cal["hub_failed"] = enc(hub.failed, "u8", 1)
    cal["second_hubs"] = enc(hub.second, "u8", 1)

    # city and hub series stay float32 (KPI chips must equal the other tabs); uint8 fills only for ward colours
    c = {k: enc(city[k]) for k in CITY_COLS}
    c.update({k: enc(lc[k]) for k in LIVE_CITY})
    for stem in ("production", "plan", "plant_stock", "plant_waste", "orders", "lost"):
        c[stem] = enc(sum_p(stem))
    for p in PL:
        c[f"production_{p}"] = enc(city[f"production_{p}"])
        c[f"plan_{p}"] = enc(city[f"plan_{p}"])
        c[f"fill_p_{p}"] = enc(lc[f"fill_p_{p}"])
    for stem in ("kir_deliv", "ds_deliv", "mt_deliv", "mum_arr", "spill", "mum_waste", "mt_waste", "ds_waste",
                 "kir_waste"):
        c[stem] = enc(sum_p(stem))
    waste = sum(sum_p(s) for s in CHANNEL_WASTE)
    c["waste_total"] = enc(waste)
    c["waste_share"] = enc(waste / np.maximum(1.0, sum_p("production")))

    h = {k: enc(hub[k]) for k in HUB_COLS}
    h.update({k: enc(lh[k]) for k in LIVE_HUB})

    wd = ward.assign(kir_fill=np.where(ward.kir_dem > 0, ward.kir_sold / ward.kir_dem.clip(lower=1), 1.0))
    w = {"kir_fill": _fill(wd.kir_fill), "kir_waste": enc(wd.kir_waste), "cut_hours": enc(wd.cut_hours),
         "cut": enc(wd.cut, "u8", 1), "kir_dem": enc(wd.kir_dem)}

    rt = {"late": enc(lr.late, "u8", 1), "load": enc(lr.load), "load_after": enc(lr.load_after)}

    sh = ls.assign(deliv_m=ls.deliv_dawn.astype(float) + ls.deliv_late.astype(float))
    s = {k: enc(sh[k], "u16", 0.1) for k in SHOP_U16}
    s["caution"] = enc(sh.caution, "u16", 0.001)
    s["late"] = enc(sh.late, "u8", 1)
    s["stock_open0"] = enc(sh[sh.day == days[0]].stock_open)

    d = {k: enc(ld[k]) for k in DS_COLS}

    assert len(hub) == nd * NHUB and len(ward) == nd * NWARD and len(ls) % nd == 0
    return dict(label=label, n_days=nd, calendar=cal, city=c, hubs=h, wards=w, routes=rt, shops=s, darks=d,
                decisions=decision_log(reviews, ev0), goals=GOALS)


def _meta(sc, labels, nd, ev0, p, seed=0):
    """sc: the Scenario object; p: the run's Params."""
    return dict(schema=PAYLOAD_SCHEMA, scenario=sc.name, policies=labels, days=nd, eval_day0=int(ev0),
                date0=str(pd.Timestamp(BASE_DATE).date()), scale_note="1 model unit = 10 real packs",
                synthetic_positions=True, seed=int(seed),
                phase_table=[dict(a=a, b=b, tick=t, what=w) for a, b, t, w in PHASES],
                products=PL, hubs=[f"H{i + 1}" for i in range(NHUB)],
                params=dict(battery_hours=float(p.battery_hours), ds_backup_hours=float(p.ds_backup_hours),
                            reefers=int(p.reefers), reefer_load=float(p.reefer_load),
                            ordinary_capacity=float(p.ordinary_capacity), scale=float(p.scale),
                            old_highway_share=float(p.old_highway_share), routes_per_hub=int(p.routes_per_hub)),
                events=dict(flood=list(sc.flood), heat_weeks=list(sc.heat_weeks), reefer_crunch=list(sc.reefer_crunch),
                            curd_spike_weeks=list(sc.curd_spike_weeks), hub_failure=list(sc.hub_failure)))


def _stored_run(run: str) -> tuple:
    scenario, policy = run.split("|")[:2]
    rid = f"{scenario}|{policy}|0"
    live = read_live(scenario, policy)
    if live is None:
        raise FileNotFoundError(f"live tables missing for {scenario}|{policy}: run python scripts/build_live.py")
    pick = lambda name: (lambda d: d[d.run_id == rid])(schema.read(name))
    city, hub, ward, rv = pick("city_daily"), pick("hub_daily"), pick("ward_daily"), pick("reviews")
    ev0 = int(city.day.min())
    return scenario, policy, live, city, hub, ward, rv, ev0


def build_payload(run_a: str, run_b: str | None = None) -> dict:
    """Payload from stored outputs; runs are "Scenario|Policy" (seed 0). Same scenario in compare mode."""
    e = city_engine()
    out_runs, scen = [], None
    for run in [r for r in (run_a, run_b) if r]:
        scenario, policy, live, city, hub, ward, rv, ev0 = _stored_run(run)
        if scen is not None and scenario != scen:
            raise ValueError("compare mode needs the same scenario")
        scen = scenario
        out_runs.append(encode_run(policy, live, city, hub, ward, rv, ev0))
    return dict(meta=_meta(SCENARIOS[scen], [r["label"] for r in out_runs], out_runs[0]["n_days"], ev0,
                           base_params()),
                city=city_geometry(e), runs=out_runs)


def from_engine(e, label: str | None = None) -> dict:
    """Same structure from an in-memory engine that has run with log_live=True (future live mirror)."""
    if not getattr(e, "log_live", False):
        raise ValueError("engine must be built with log_live=True")
    ev0 = e.warmup_days
    # only the days that have actually run (a live mirror stopped at "today"): live_frames stops at e.t, and the
    # engine's frames hold every allocated day, so both are cut to [warmup_days, t)
    tag = lambda df: df[(df.day >= ev0) & (df.day < e.t)]
    city, hub = tag(e.city_frame()), tag(e.hub_frame())
    ward = tag(e.ward_frame())
    rv = e.review_frame()
    rv = rv[rv.t >= ev0] if len(rv) else pd.DataFrame(columns=["t", "kind"])
    label = label or (type(e.policy).__name__ if e.policy is not None else "No policy")
    run = encode_run(label, live_frames(e), city, hub, ward, rv, ev0)
    return dict(meta=_meta(e.sc, [label], run["n_days"], ev0, e.p, e.seed), city=city_geometry(e), runs=[run])


def size_mb(payload: dict) -> float:
    return len(json.dumps(payload, separators=(",", ":"))) / 1e6


def structure(x):
    """Keys and array lengths only (for comparing from_engine with build_payload)."""
    if isinstance(x, dict):
        if set(x) == {"t", "s", "n", "z", "b"}:
            return ("arr", x["t"], x["n"])
        return {k: structure(v) for k, v in x.items()}
    if isinstance(x, list):
        return ("list", len(x))
    return type(x).__name__
