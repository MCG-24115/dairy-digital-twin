"""Data contract between the simulator (writer) and the Streamlit dashboard (reader).

The pipeline writes every table through ``write()`` and the dashboard reads every table
through ``read()``; both call ``validate()`` against the same TABLES spec, so a change on one
side that the other cannot handle fails loudly in tests instead of silently in a chart.

Checks: required columns, no NaN / duplicate keys, and value ranges where a column has a
physical range (fills and shares in [0, 1]). ``check_version()`` refuses outputs written
under a different schema major version (stale outputs).
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

SCHEMA_VERSION = "3.0"
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"

RUN_KEY = ["run_id", "scenario", "policy", "seed"]
PRODUCT_COLS = lambda stem: [f"{stem}_{p}" for p in ("milk", "curd", "paneer", "butter")]

TABLES = {
    # one row per simulated run (all seeds); the experiment table
    "runs": dict(key=["run_id"], cols=RUN_KEY + [
        "kir_fill", "ds_fill", "mt_fill", "mum_fill", "profit_per_day", "reward_per_day", "bullwhip",
        "waste_milk", "waste_curd", "waste_paneer", "waste_butter", "waste_total_share", "cash_min",
        "rival_households_end", "mumbai_rival_end", "heat_weeks", "thursday_days", "rescue_weeks",
        "G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8", "n_goals_met", "G1_worst", "G1_worst_gap", "G1_pooled",
        "stress_weeks"],
        ranges={c: (0, 1) for c in ("kir_fill", "ds_fill", "mt_fill", "mum_fill", "waste_total_share")}),
    # scenario x policy means with 95 % bootstrap intervals
    "summary": dict(key=["scenario", "policy", "metric"], cols=["scenario", "policy", "metric", "mean", "lo", "hi", "n"]),
    # paired differences against Habit on the same seeds (common random numbers)
    "paired": dict(key=["scenario", "policy", "metric"], cols=["scenario", "policy", "metric", "diff", "lo", "hi", "n",
                                                              "better_share"]),
    # daily city series of the showcase runs (seed 0 of every scenario x policy)
    "city_daily": dict(key=["run_id", "day"], cols=RUN_KEY + [
        "day", "date", "year", "week", "is_eval", "heat", "festival", "stress", "flood", "promo", "thursday",
        "kfirst", "milk", "milk_avail", "powder", "reefers", "route", "cash", "revenue", "cost", "reward",
        "kir_fill", "ds_fill", "mt_fill", "mum_fill", "kir_dem", "kir_sold", "mum_dem", "mum_sold",
        "mum_loyal", "mum_rival", "mum_loose", "mum_held"] + PRODUCT_COLS("production") + PRODUCT_COLS("plan") +
        PRODUCT_COLS("plant_stock") + PRODUCT_COLS("kir_waste") + PRODUCT_COLS("orders") +
        PRODUCT_COLS("kir_dem") + PRODUCT_COLS("kir_sold") + PRODUCT_COLS("ds_dem") + PRODUCT_COLS("ds_sold") +
        PRODUCT_COLS("mt_dem") + PRODUCT_COLS("mt_sold") + PRODUCT_COLS("spill") + PRODUCT_COLS("ds_deliv") +
        PRODUCT_COLS("mt_deliv") + PRODUCT_COLS("kir_deliv") + PRODUCT_COLS("mum_arr") + PRODUCT_COLS("ds_waste") +
        PRODUCT_COLS("mt_waste") + PRODUCT_COLS("mum_waste") + PRODUCT_COLS("plant_waste") + ["crunch", "hub_fail"],
        ranges={c: (0, 1) for c in ("kir_fill", "ds_fill", "mt_fill", "mum_fill")}),
    "hub_daily": dict(key=["run_id", "day", "hub"], cols=RUN_KEY + [
        "day", "date", "hub", "kir_dem", "kir_sold", "kir_fill", "kir_waste", "kir_deliv", "kir_ordered",
        "kir_stock", "caution", "second", "failed", "late", "cut", "cut_hours", "loyal", "migrant", "rival",
        "ds_dem", "ds_sold", "ds_fill", "ds_waste", "spill", "fill_share"],
        ranges={c: (0, 1) for c in ("kir_fill", "ds_fill", "fill_share")}),
    "ward_daily": dict(key=["run_id", "day", "ward_idx"], cols=RUN_KEY + ["day", "ward_idx", "office", "hub",
                                                                         "kir_waste", "cut_hours", "cut", "kir_dem",
                                                                         "kir_sold"]),
    # operational log: Monday plans and Thursday reviews (showcase runs)
    "reviews": dict(key=["run_id", "t", "kind"], cols=RUN_KEY + ["t", "kind", "fill_recent", "heat", "fest", "stress",
                                                                 "triggered", "plan_units", "a_forecast", "a_margin",
                                                                 "a_kfirst", "a_second", "a_divert",
                                                                 "applied_second_hubs", "applied_kfirst"]),
    "weekly": dict(key=["run_id", "t"], cols=RUN_KEY + ["t", "week", "year", "reward", "profit", "kir_fill", "mum_fill",
                                                       "a_forecast", "a_margin", "a_kfirst", "a_second", "a_divert",
                                                       "heat"]),
    "shops": dict(key=["shop_id"], cols=["shop_id", "hub", "ward_idx", "office", "lat", "lon", "demand_share",
                                         "mean_units_day", "real_packs_day", "fridge_pouches", "battery",
                                         "caution_base"]),
    "shop_daily": dict(key=["run_id", "day", "shop_id"], cols=["run_id", "day", "shop_id", "sold", "demand", "waste",
                                                               "stock", "caution", "late"]),
    "sfd_daily": dict(key=["scenario", "policy", "time"], cols=["scenario", "policy", "time", "Pune kirana fill",
                                                               "Cash", "Reward rate", "Thursday check"]),
    # counted = a falsifiable check that enters the pass count; the rest are provenance / calibration / info rows
    "vv_checks": dict(key=["check"], cols=["check", "category", "counted", "metric", "value", "threshold", "passed",
                                           "detail"]),
    "sensitivity": dict(key=["param", "level", "metric"], cols=["param", "level", "value", "scenario", "metric", "mean",
                                                                "delta_vs_nominal"]),
    # matched-trajectory estimator test: every variant forecasts the same reality, same weeks, same reports
    "twin_fidelity": dict(key=["variant", "seed", "week_start", "t"],
                          cols=["seed", "week_start", "t", "lead", "variant", "kir_sales", "obs_kir_sales", "pune_fill",
                                "obs_pune_fill", "mum_sales", "obs_mum_sales"]),
    "twin_calibration": dict(key=["variant", "seed", "t"], cols=["variant", "seed", "t", "observed", "predicted", "ratio",
                                                                 "demand_scale"]),
    "twin_decisions": dict(key=["variant", "seed", "t"], cols=["variant", "seed", "t", "second", "kfirst", "margin",
                                                               "forecast", "divert", "score"]),
    # closed-loop decision test in the hidden-truth reality, several seeds and weather years
    "twin_outcomes": dict(key=["variant", "seed"], cols=["variant", "seed", "weather_years", "kir_fill", "mum_fill",
                                                         "profit_per_day", "reward_per_day", "waste_total_share"]),
    "twin_paired": dict(key=["variant", "metric"], cols=["variant", "metric", "diff", "lo", "hi", "n", "better_share"]),
    "twin_observability": dict(key=["quantity"], cols=["quantity", "status", "source", "noise"]),
    # v2 closed-loop test of the live twin on the hidden-truth reality (true goals, paired vs Heat-aware)
    "twin_v2_outcomes": dict(key=["scenario", "policy", "seed"], cols=["policy", "seed", "scenario", "weather",
                                                                      "kir_fill", "ds_fill", "mt_fill", "mum_fill",
                                                                      "profit_per_day", "reward_per_day",
                                                                      "waste_total_share", "n_goals_met", "G1_worst_gap"],
                             ranges={c: (0, 1) for c in ("kir_fill", "ds_fill", "mt_fill", "mum_fill")}),
    "twin_v2_paired": dict(key=["scenario", "policy", "metric"], cols=["scenario", "policy", "reference", "metric",
                                                                      "diff", "lo", "hi", "n", "better_share"]),
    "agent_learning": dict(key=["run", "iteration"], cols=["run", "iteration", "steps", "profit_week", "viol_G1",
                                                           "viol_G2", "viol_G5", "viol_G6", "viol_G7", "viol_G8", "lambda_G1"]),
    "twin_v2_scen_outcomes": dict(key=["scenario", "policy", "seed"], cols=["policy", "seed", "scenario", "kir_fill",
                                                                           "ds_fill", "mt_fill", "mum_fill",
                                                                           "profit_per_day", "n_goals_met"]),
    "twin_v2_scen_paired": dict(key=["scenario", "policy", "metric"], cols=["scenario", "policy", "reference",
                                                                           "metric", "diff", "lo", "hi", "n",
                                                                           "better_share"]),
    "learning_curve": dict(key=["episode"], cols=["episode", "mean_weekly_reward", "kir_fill", "visited_states"]),
    "weather_daily": dict(key=["city", "date"], cols=["city", "date", "tmax", "tmin", "prcp"]),
    "real_heat_weeks": dict(key=["year", "week"], cols=["year", "week", "hot_days", "tmax", "heat"]),
    "wards": dict(key=["ward_idx"], cols=["ward_idx", "office", "hub", "population", "households", "pop_share",
                                          "lat", "lon"]),
    "msedcl": dict(key=["month", "area"], cols=["month", "area", "saifi", "saidi_min", "caidi_min", "source"]),
    # Live city view: one folder per seed-0 showcase run, outputs/live/<scenario>__<policy>/, eval days only
    "live_shop_daily": dict(key=["day", "shop_id"], cols=["day", "shop_id", "deliv_dawn", "deliv_late", "deliv_after",
                                                          "shipped", "refused", "dem_m", "sold_m", "dem_a", "sold_a",
                                                          "spill", "sour", "waste", "stock_open", "stock_close",
                                                          "caution", "late", "order"]),
    "live_route_daily": dict(key=["day", "hub_idx", "route"], cols=["day", "hub_idx", "route", "late", "load",
                                                                    "load_after", "n_shops"]),
    "live_ds_daily": dict(key=["day", "ds_id"], cols=["day", "ds_id", "deliv_dawn", "deliv_after", "dem", "sold", "lost",
                                                      "waste", "sour", "stock_close", "dead_hours", "spill_in"]),
    "live_hub_daily": dict(key=["day", "hub_idx"], cols=["day", "hub_idx", "shipped_dawn", "shipped_after", "refused",
                                                         "requested", "rationed"]),
    "live_city_daily": dict(key=["day"], cols=["day", "ds_take", "mt_take", "mum_take", "mum_go_cold",
                                               "mum_go_ordinary", "mum_held_spoil", "mum_shelf", "reefers_broken"] +
                            PRODUCT_COLS("fill_p"), ranges={c: (0, 1) for c in PRODUCT_COLS("fill_p")}),
    # synthetic positions (Live city geometry); ward outlines are real (DataMeet)
    "dark_stores": dict(key=["ds_id"], cols=["ds_id", "hub", "ward_idx", "office", "lat", "lon"]),
    "supermarkets": dict(key=["sm_id"], cols=["sm_id", "office", "lat", "lon"]),
}

LIVE = OUT / "live"
LIVE_TABLES = ("live_shop_daily", "live_route_daily", "live_ds_daily", "live_hub_daily", "live_city_daily")


class SchemaError(ValueError):
    pass


def validate(df: pd.DataFrame, name: str) -> pd.DataFrame:
    spec = TABLES[name]
    missing = [c for c in spec["cols"] if c not in df.columns]
    if missing:
        raise SchemaError(f"{name}: missing columns {missing[:8]}")
    if len(df) and df[spec["key"]].isna().any().any():
        raise SchemaError(f"{name}: NaN in key columns {spec['key']}")
    if len(df) and df.duplicated(spec["key"]).any():
        raise SchemaError(f"{name}: duplicate keys {spec['key']}")
    for col, (lo, hi) in spec.get("ranges", {}).items():
        if col in df and len(df):
            if not pd.api.types.is_numeric_dtype(df[col]):
                raise SchemaError(f"{name}.{col}: not numeric")
            bad = (df[col] < lo - 1e-9) | (df[col] > hi + 1e-9)
            if bad.any():
                raise SchemaError(f"{name}.{col}: {int(bad.sum())} values outside [{lo}, {hi}]")
    return df


RUN = dict(id="unstamped", config_hash="")


def set_run(run_id: str, config_hash: str):
    """Every table written from now on carries this run id in its parquet metadata (provenance)."""
    RUN.update(id=run_id, config_hash=config_hash)


def config_hash() -> str:
    """Hash of everything that defines a run: parameters, goals, the calibration register, the code version."""
    import hashlib
    import subprocess
    from .config import CALIBRATION_REGISTER, Params
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except Exception:
        head = ""
    goals = (ROOT / "dtwin" / "live" / "goals.yaml")
    blob = json.dumps(dict(p=Params().to_dict(), reg=CALIBRATION_REGISTER, head=head,
                           goals=goals.read_text(encoding="utf-8") if goals.exists() else ""), default=str, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def write(df: pd.DataFrame, name: str, out: Path = OUT):
    import pyarrow as pa
    import pyarrow.parquet as pq
    out.mkdir(parents=True, exist_ok=True)
    validate(df, name)
    tbl = pa.Table.from_pandas(df, preserve_index=False)
    md = dict(tbl.schema.metadata or {})
    md[b"dtwin_run_id"], md[b"dtwin_config_hash"] = RUN["id"].encode(), RUN["config_hash"].encode()
    pq.write_table(tbl.replace_schema_metadata(md), out / f"{name}.parquet")


def run_ids(out: Path = OUT) -> dict:
    """{table: run id} read from each parquet file's metadata ('' if written before provenance stamps)."""
    import pyarrow.parquet as pq
    ids = {}
    for name in TABLES:
        f = out / f"{name}.parquet"
        if f.exists():
            md = pq.read_schema(f).metadata or {}
            ids[name] = md.get(b"dtwin_run_id", b"").decode()
    return ids


def check_version(out: Path = OUT):
    """Outputs from another schema major version are stale: refuse them instead of mis-plotting."""
    v = read_manifest(out).get("schema_version")
    if v is not None and str(v).split(".")[0] != SCHEMA_VERSION.split(".")[0]:
        raise SchemaError(f"outputs were written with schema v{v}, this code expects v{SCHEMA_VERSION}: "
                          f"rerun run_all.py")


def stamp(out: Path = OUT) -> tuple:
    """Modification times of every output file; the dashboard keys its cache on this."""
    return tuple(sorted((p.name, p.stat().st_mtime_ns) for p in out.glob("*") if p.is_file()))


def live_dir(scenario: str, policy: str, out: Path = OUT) -> Path:
    """Folder of one showcase run's live tables."""
    return out / "live" / f"{scenario.replace(' ', '_')}__{policy.replace(' ', '_')}"


def live_stamp(scenario: str, policy: str, out: Path = OUT) -> tuple:
    d = live_dir(scenario, policy, out)
    return tuple(sorted((p.name, p.stat().st_mtime_ns) for p in d.glob("*") if p.is_file())) if d.exists() else ()


def read(name: str, out: Path = OUT) -> pd.DataFrame:
    f = out / f"{name}.parquet"
    if not f.exists():
        return pd.DataFrame(columns=TABLES[name]["cols"])
    return validate(pd.read_parquet(f), name)


def write_manifest(meta: dict, out: Path = OUT):
    meta = dict(schema_version=SCHEMA_VERSION, tables={k: v["cols"] for k, v in TABLES.items()}, **meta)
    meta.setdefault("run_id", RUN["id"])
    meta.setdefault("config_hash", RUN["config_hash"])
    (out / "manifest.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")


def read_manifest(out: Path = OUT) -> dict:
    f = out / "manifest.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
