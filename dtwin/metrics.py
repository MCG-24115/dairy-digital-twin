"""Goals G1-G8 and diagnostics of the PDF, computed on the evaluation period of one run."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DAYS_PER_YEAR, PRODUCTS

WASTE_CAP = dict(milk=0.06, curd=0.08, paneer=0.10, butter=0.03)
G1_TARGET = dict(kir=0.92, ds=0.92, mt=0.95)
BASE_DATE = pd.Timestamp("2026-01-05")   # a Monday; model day 0 of every evaluation year
# G8 window from the same calendar the dashboard labels with (day 0 = Mon 5 Jan)
MARCH_1 = (pd.Timestamp("2026-03-01") - BASE_DATE).days       # 55
JUNE_30 = (pd.Timestamp("2026-06-30") - BASE_DATE).days       # 176


def to_date(day):
    return BASE_DATE + pd.to_timedelta(np.asarray(day), unit="D")


def weekly(city: pd.DataFrame) -> pd.DataFrame:
    c = city[city.is_eval].copy()
    c["wk"] = (c.day - c.day.min()) // 7
    g = c.groupby("wk")
    w = pd.DataFrame({ch: g[f"{ch}_sold"].sum() / g[f"{ch}_dem"].sum().clip(lower=1) for ch in ("kir", "ds", "mt", "mum")})
    w["heat"] = g["heat"].max()
    w["rescue"] = g["kfirst"].max()
    return w


def product_rolling_fill(city: pd.DataFrame, weeks: int = 4) -> pd.DataFrame:
    """Demand-weighted rolling fill (sum of sales / sum of demand over ``weeks`` weeks) for every
    channel x product, on the evaluation period. Columns '<channel>_<product>'."""
    c = city[city.is_eval].copy()
    c["wk"] = (c.day - c.day.min()) // 7
    g = c.groupby("wk")
    out = {}
    for ch in G1_TARGET:
        for p in PRODUCTS:
            pl = p.lower()
            s = g[f"{ch}_sold_{pl}"].sum().rolling(weeks).sum()
            d = g[f"{ch}_dem_{pl}"].sum().rolling(weeks).sum()
            out[f"{ch}_{pl}"] = (s / d.where(d > 0)).fillna(1.0)
    return pd.DataFrame(out).iloc[weeks - 1:]


def goals(city: pd.DataFrame, hub: pd.DataFrame, ward: pd.DataFrame | None = None) -> dict:
    c = city[city.is_eval]
    w = weekly(city)
    out = {}
    # G1 availability: every product in every channel, 4-week demand-weighted fill above target
    pr = product_rolling_fill(city)
    worst_gap, worst = np.inf, ""
    ok = True
    for ch, target in G1_TARGET.items():
        cols = [f"{ch}_{p.lower()}" for p in PRODUCTS]
        out[f"G1_min_rolling_{ch}"] = float(pr[cols].min().min())
        for col in cols:
            m = float(pr[col].min())
            out[f"G1_min_{col}"] = m
            ok &= m >= target
            if m - target < worst_gap:
                worst_gap, worst = m - target, col
    out["G1"] = bool(ok)
    out["G1_worst"] = worst
    out["G1_worst_gap"] = float(worst_gap)
    # the earlier pooled definition (all products, unweighted weekly mean), kept for comparison only
    roll = w[["kir", "mt", "ds"]].rolling(4).mean().dropna()
    out["G1_pooled"] = bool((roll.kir >= 0.92).all() and (roll.mt >= 0.95).all() and (roll.ds >= 0.92).all())
    ok = True
    for p in PRODUCTS:
        pl = p.lower()
        prod = c[f"production_{pl}"].sum()
        waste = (c[f"kir_waste_{pl}"] + c[f"ds_waste_{pl}"] + c[f"mt_waste_{pl}"] + c[f"mum_waste_{pl}"] +
                 c[f"plant_waste_{pl}"]).sum()
        out[f"waste_{pl}"] = float(waste / max(1.0, prod))
        ok &= out[f"waste_{pl}"] <= WASTE_CAP[pl]
    out["G2"] = bool(ok)
    out["cash_min"] = float(c.cash.min())
    out["profit_per_day"] = float((c.revenue - c.cost).mean())
    out["reward_per_day"] = float(c.reward.mean())
    out["G3"] = bool(out["cash_min"] > 0)
    # G4 recovery: after each heat wave, weekly kirana fill back to 95 % within 2 weeks
    # a heat wave ending in the last 2 weeks of the run has no full follow-up window: censored, not judged
    rec_ok, ends, censored = True, 0, 0
    hw = w.heat.values
    for i in range(1, len(w)):
        if hw[i - 1] == 1 and hw[i] == 0:
            if i + 2 > len(w):
                censored += 1
                continue
            ends += 1
            nxt = w.kir.values[i:i + 2]
            rec_ok &= bool(nxt.max() >= 0.95)
    out["G4"] = bool(rec_ok)
    out["heat_wave_ends"] = ends
    out["heat_wave_ends_censored"] = censored
    # G5 no collapse: no channel below 85 % for more than 2 weeks in a row
    worst = 0
    for ch in ("kir", "ds", "mt", "mum"):
        run = best = 0
        for v in w[ch].values:
            run = run + 1 if v < 0.85 else 0
            best = max(best, run)
        worst = max(worst, best)
    out["G5_longest_collapse_weeks"] = worst
    out["G5"] = bool(worst <= 2)
    # G6 fair waste: no ward > 20 % of kirana waste
    if ward is not None:
        wv = ward[ward.day >= c.day.min()].groupby("ward_idx").kir_waste.sum()
        out["G6_max_ward_share"] = float(wv.max() / max(1e-9, wv.sum()))
        out["G6"] = bool(out["G6_max_ward_share"] <= 0.20)
    # G7 Mumbai protected in stress weeks. The weeks are exogenous (heat, flood, reefer crunch,
    # hub failure) and therefore the same for every policy on a seed; judging G7 on each policy's own
    # rescue weeks would test different policies on different weeks.
    resc = w[w.rescue == 1]
    out["rescue_weeks"] = int(len(resc))
    stress = w.heat.astype(bool).copy()
    for col in ("flood", "crunch", "hub_fail"):
        if col in c:
            cc = c.assign(wk=(c.day - c.day.min()) // 7).groupby("wk")[col].max().reindex(w.index).fillna(0)
            stress |= cc.astype(bool)
    out["stress_weeks"] = int(stress.sum())
    out["G7_min_mum_fill_stress"] = float(w.mum[stress].min()) if stress.any() else 1.0
    out["G7_min_mum_fill_rescue"] = float(resc.mum.min()) if len(resc) else 1.0      # diagnostic only
    out["G7"] = bool(out["G7_min_mum_fill_stress"] >= 0.90)
    # G8 loyalty: rival gains 1 Mar -> 30 Jun <= 5 % of the 1 March loyal level, every evaluation year
    y0 = c.day.min()
    hd = hub.groupby("day")[["loyal", "rival"]].sum()
    shares = []
    for y in range(int((c.day.max() - y0 + 1) // DAYS_PER_YEAR)):
        a, b = y0 + y * DAYS_PER_YEAR + MARCH_1, y0 + y * DAYS_PER_YEAR + JUNE_30
        if a in hd.index and b in hd.index:
            shares.append(float((hd.rival[b] - hd.rival[a]) / max(1.0, hd.loyal[a])))
    if shares:
        out["G8_rival_gain_share"] = max(shares)
        out["G8"] = bool(max(shares) <= 0.05)
    # diagnostics
    for ch in ("kir", "ds", "mt", "mum"):
        out[f"{ch}_fill"] = float(c[f"{ch}_sold"].sum() / max(1.0, c[f"{ch}_dem"].sum()))
    # external demand: a kirana customer who spills to the app is one customer, not two attempts
    spill = sum(c[f"spill_{p.lower()}"] for p in PRODUCTS) if "spill_milk" in c else 0.0
    dem = c.kir_dem + c.ds_dem - spill + c.mt_dem + c.mum_dem
    orders = sum(c[f"orders_{p.lower()}"] for p in PRODUCTS)
    out["bullwhip"] = float(np.var(orders) / max(1e-9, np.var(dem)))
    out["heat_weeks"] = int(w.heat.sum())
    out["thursday_days"] = int(c.thursday.sum())
    out["rival_households_end"] = float(hub[hub.day == c.day.max()].rival.sum())
    out["mumbai_rival_end"] = float(c.mum_rival.iloc[-1])
    out["mumbai_loose_end"] = float(c.mum_loose.iloc[-1])
    out["powder_expired_kg"] = float(c.powder_expired.sum())
    out["waste_total_share"] = float(sum((c[f"kir_waste_{p.lower()}"] + c[f"ds_waste_{p.lower()}"] +
                                          c[f"mt_waste_{p.lower()}"] + c[f"mum_waste_{p.lower()}"] +
                                          c[f"plant_waste_{p.lower()}"]).sum() for p in PRODUCTS) /
                                     max(1.0, sum(c[f"production_{p.lower()}"].sum() for p in PRODUCTS)))
    out["n_goals_met"] = int(sum(out.get(f"G{i}", False) for i in range(1, 9)))
    return out


def bootstrap_ci(x, n=2000, alpha=0.05, seed=0):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    m = rng.choice(x, (n, len(x))).mean(1)
    return float(x.mean()), float(np.quantile(m, alpha / 2)), float(np.quantile(m, 1 - alpha / 2))
