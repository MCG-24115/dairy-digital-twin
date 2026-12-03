"""Parameters of the actor engine, one place, with source tags.

Tags follow the actor-model PDF: [engine], [plan], [team figure], [assumed], plus
[real] for values taken from data/real (see realdata.py). Every [assumed] value is
listed in CALIBRATION_REGISTER with the range swept in the sensitivity analysis.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict, replace
from itertools import product as iproduct

import numpy as np

PRODUCTS = ["Milk", "Curd", "Paneer", "Butter"]
MILK, CURD, PANEER, BUTTER = range(4)
NPROD = 4
HUBS = ["H1", "H2", "H3", "H4", "H5"]
NHUB = 5
NWARD = 15
DAYS_PER_YEAR = 364
AGE_BINS = 16          # ages 0..15 days; butter (60-day life) keeps a 15+ tail, see engine docstring

# ------------------------------------------------------------------ Live city geometry (drawing only)
PLANT_LATLON = (18.66, 73.78)      # [schematic] NW edge, on the Mumbai side
WAREHOUSE_LATLON = (18.648, 73.797)  # [schematic] next to the plant
MUMBAI_LATLON = (19.07, 72.88)     # [schematic] Mumbai shelf (inset)
# [schematic] Pune plant -> Mumbai corridors (lat, lon waypoints)
EXPRESSWAY = [PLANT_LATLON, (18.735, 73.675), (18.750, 73.405), (18.830, 73.280), (18.990, 73.120), MUMBAI_LATLON]
OLD_HIGHWAY = [PLANT_LATLON, (18.715, 73.690), (18.762, 73.372), (18.790, 73.340), (18.975, 73.105), MUMBAI_LATLON]

# ------------------------------------------------------------------ the 96 Monday actions
FORECASTS = (0, 1)               # 0 last week's orders, 1 weather-adjusted
MARGINS = (0.0, 0.05, 0.08, 0.16)
SHORT_RULES = (0, 1)             # 0 pro rata, 1 kiranas and staples first
SECOND_DROPS = (0, 2, 5)         # number of riskiest hubs with a second drop
MUMBAI = (0, 1)                  # 0 hold, 1 divert 10% to Pune
ACTIONS = [dict(forecast=f, margin=m, kfirst=k, second=s, divert=d)
           for f, m, k, s, d in iproduct(FORECASTS, MARGINS, SHORT_RULES, SECOND_DROPS, MUMBAI)]
assert len(ACTIONS) == 96


def action_index(a: dict) -> int:
    for i, b in enumerate(ACTIONS):
        if all(abs(a[k] - b[k]) < 1e-9 for k in b):
            return i
    raise KeyError(a)


@dataclass
class Params:
    city_seed: int = 2026                                  # one fixed synthetic Pune (shops, fridges, wards)
    # --- products [engine]
    shelf_life: tuple = (3, 5, 7, 60)
    milk_per_unit: tuple = (0.5, 0.42, 1.1, 0.6)          # litres per pack
    mrp: tuple = (30.0, 35.0, 90.0, 58.0)                  # rupees per real pack
    processing: tuple = (3.0, 5.0, 12.0, 6.0)
    fridge_volume: tuple = (1.0, 0.8, 0.6, 0.25)
    per_capita: tuple = (0.75, 0.12, 0.035, 0.02)          # packs per household per day
    heat_mult: tuple = (0.95, 1.6, 0.85, 0.9)
    festival_mult: tuple = (1.08, 1.1, 2.2, 1.7)
    morning_share: tuple = (0.6, 0.35, 0.3, 0.3)
    outage_age_per_4h: tuple = (2.0, 1.5, 1.2, 0.1)        # R10 shelf-life days lost per 4 h dead
    wholesale_share: float = 0.85
    scale: float = 10.0                                    # 1 model unit = 10 real packs [plan]
    # --- city (1:10) [team figure]
    n_kirana: int = 480
    ds_per_hub: int = 6
    routes_per_hub: int = 22
    households_kirana: float = 60_000
    households_supermarket: float = 15_000
    households_app_native: float = 12_000
    hub_share: tuple = ()             # () = Census 2011 shares from data/real [real]; see __post_init__
    ward_share_in_hub: tuple = ()     # () = Census 2011 shares within each hub [real]
    # --- kirana owner [engine]
    size_sigma: float = 0.40
    fridge_cover: float = 1.3
    fridge_sigma: float = 0.25
    k_base_low: float = 1.05
    k_base_high: float = 1.35
    k_late_step: float = 0.15
    p_k_late: float = 0.60
    k_ration_step: float = 0.15
    p_k_ration: float = 0.30                               # [assumed] R11 (survey 0-0.6)
    k_waste_step: float = 0.05
    p_k_waste: float = 0.50
    heavy_waste_share: float = 0.10
    k_decay: float = 0.10
    k_min: float = 0.9
    k_max: float = 2.2
    lost_weight: float = 0.5
    memory: float = 0.8
    cover_days: tuple = (1.0, 1.0, 1.3, 3.0)
    spill_share: float = 0.30
    battery_share: float = 0.0                             # what-if B5
    battery_gain: float = 0.25
    battery_hours: float = 6.0
    returns_policy: int = 0                                # what-if B5
    returns_k_bonus: float = 0.15
    # --- hubs [engine]
    p_late_normal: float = 0.06
    p_late_heat: float = 0.10
    lateness_mult: tuple = (1.0, 1.0, 1.0, 1.0, 1.0)
    second_drop_share: float = 0.45
    # --- dark stores
    ds_room_days: float = 0.9
    ds_cover: float = 1.3
    ds_smoothing: float = 0.5
    ds_backup_hours: float = 4.0                           # [assumed] (0-8 h)
    ds_min_life_left: float = 0.30
    # --- modern trade
    mt_shelf_days: float = 1.8
    mt_release: float = 0.85
    mt_seen_lost: float = 0.8
    mt_smoothing: float = 0.3
    mt_cover: float = 1.3
    # --- grid
    weakness_sigma: float = 0.35                           # [assumed] stand-in (MSEDCL 0.2-0.5)
    p_cut_normal: float = 0.057                            # [real] MSEDCL urban SAIFI / 30.4 (was 0.04)
    p_cut_heat: float = 0.20                               # [assumed] no Apr-May MSEDCL data (was 0.35)
    cut_hours_normal: tuple = (0.25, 1.23)                 # [real] mean = MSEDCL urban CAIDI 44 min (was 1-3 h)
    cut_hours_heat: tuple = (1.0, 4.0)                     # [assumed] (was 2-8 h; MSEDCL CAIDI ~45 min)
    # --- regimes [engine]
    heat_onset_summer: float = 0.28
    heat_onset_other: float = 0.015
    heat_persist_summer: float = 0.70
    heat_persist_other: float = 0.25
    summer_weeks: tuple = (13, 25)
    stress_onset: float = 0.04
    stress_persist: float = 0.70
    festival_windows: tuple = ((42, 44), (47, 49), (2, 3))
    festival_onset: float = 0.55
    festival_persist: float = 0.65
    # --- plant
    milk_base: float = 82_400.0                            # model litres a day [team figure]
    flush_mult: float = 1.15
    lean_mult: float = 0.86
    heat_milk: float = 0.88
    stress_milk: float = 0.90
    milk_noise: float = 0.05
    capacity_mult: float = 2.0
    milk_cost: float = 40.0                                # rupees per real litre
    powder_l_per_kg: float = 10.0
    powder_capacity: float = 5000.0                        # [assumed] kg/day either way
    flood_retained: float = 0.19                           # [plan] Gokul 2019
    collection_recovery: float = 7.0
    # --- reefers and highway
    reefers: int = 28
    reefer_load: float = 2500.0
    reefer_fail: float = 0.01                              # [assumed]
    reefer_fail_crunch: float = 0.10                       # [plan] S3
    repair_days: float = 5.0                               # [assumed]
    ordinary_capacity: float = 8000.0                      # [assumed]
    old_highway_share: float = 0.60                        # [assumed]
    old_highway_cut_days: int = 2
    held_spoil: float = 0.08                               # [assumed]
    ordinary_life_loss_days: int = 1                       # [assumed] T4 shelf life lost on an ordinary truck
    # --- households
    units_per_visit: float = 1.1
    p_to_app: float = 0.004
    p_to_rival: float = 0.003
    p_app_return: float = 0.002
    p_winback: float = 0.004
    winback_mid: float = 0.97
    winback_width: float = 0.01
    p_rival_return: float = 2.5e-5                         # [assumed] daily, on a rival pool 4x the brand's
                                                           # (20 % share): balances baseline churn
    promo_start_p: float = 0.05                            # [assumed]
    promo_weeks: int = 2
    # --- Mumbai
    mumbai_households: float = 76_100
    mumbai_damping: float = 0.5                            # [assumed]
    mumbai_cover: float = 1.3
    mumbai_counts_road: int = 1
    p_mum_rival: float = 0.0045                            # [assumed]
    p_mum_loose: float = 0.001                             # [assumed]
    p_mum_return: float = 0.001                            # [assumed]
    # --- money (real rupees)
    route_trip_cost: float = 1800.0
    ds_trip_cost: float = 72000.0
    mt_trip_cost: float = 3000.0
    reefer_trip_cost: float = 15000.0
    ordinary_trip_cost: float = 10000.0
    battery_cost: float = 23.0
    real_shops: int = 4800
    holding_cost: float = 0.05
    opening_cash: float = 50_000_000.0
    # --- brand
    thursday_check: int = 1
    thursday_threshold: float = 0.92
    mumbai_divert_share: float = 0.10
    # --- v2 realism (see docs/EDA.md and notebooks/01_eda_real_data.ipynb)
    temp_model: int = 1                                   # 1 = daily tmax from the Open-Meteo climatology [real]
    temp_phi: float = 0.773                               # AR(1) of the daily tmax anomaly [real]
    temp_ref: float = 32.0                                # demand responds to tmax above this [assumed]
    # demand elasticity per degree above temp_ref, = ln(heat_mult)/7 so a 39 C day reproduces the
    # team's heat-week multipliers (curd x1.6, milk x0.95, paneer x0.85, butter x0.9)
    temp_beta: tuple = (-0.00733, 0.06714, -0.02322, -0.01505)
    hot_c: float = 38.0                                   # heat week = >= hot_days days >= hot_c [real]
    hot_days: int = 3
    heat_boost_c: float = 3.5                             # S2 'hotter summer': +3.5 C in the forced weeks
    festival_calendar: int = 1                            # 1 = dated festivals (Ganeshotsav, Diwali, ...) [real]
    # Extra shop-day demand dispersion (gamma shape; 0 = off). Off by default: at the 1:10 scale a Poisson
    # count of model units has a per-pack variance of 10x the mean, i.e. the negative binomial with shape
    # k = mu/9 (k ~ 6.7 for a 60-pack/day kirana). Adding gamma noise on top would double-count it.
    demand_shape: float = 0.0
    dow_amplitude: float = 1.0                            # 0 = no weekday pattern, 1 = nominal [assumed]
    brand_share: float = 0.20                             # brand share of kirana households [team figure]
    hub_demand_mult: tuple = (1.0, 1.0, 1.0, 1.0, 1.0)    # hidden local demand level (reality only)
    ds_room_cost: float = 25.0                            # Rs per extra model unit of dark-store room per day

    @property
    def dow_mult(self):
        """[7 days (Mon..Sun), 4 products] weekday demand pattern, mean 1 per product [assumed: weekend
        curd/paneer peaks as in grocery panels]."""
        base = np.array([[1.00, 0.95, 0.90, 0.95], [1.00, 0.95, 0.90, 0.95], [1.00, 0.97, 0.95, 1.00],
                         [1.00, 0.97, 0.95, 1.00], [1.00, 1.00, 1.00, 1.00], [1.02, 1.08, 1.15, 1.05],
                         [1.04, 1.12, 1.25, 1.10]])
        base = base / base.mean(0)
        return 1 + self.dow_amplitude * (base - 1)

    def __post_init__(self):
        # every Params() (tests, quick runs, the grid) uses the census hub and ward shares; the old
        # stand-in tuple is only a fallback when data/real has not been built
        if len(self.hub_share) == 0 or len(self.ward_share_in_hub) == 0:
            hs, ws = census_shares()
            if len(self.hub_share) == 0:
                object.__setattr__(self, "hub_share", hs)
            if len(self.ward_share_in_hub) == 0:
                object.__setattr__(self, "ward_share_in_hub", ws)

    def arr(self, name):
        return np.asarray(getattr(self, name), dtype=float)

    @property
    def wholesale(self):          # rupees per model unit
        return self.arr("mrp") * self.wholesale_share * self.scale

    @property
    def gross_margin(self):       # rupees per model unit (lambda_p)
        return (self.arr("mrp") * self.wholesale_share - self.arr("milk_per_unit") * self.milk_cost
                - self.arr("processing")) * self.scale

    def with_(self, **kw) -> "Params":
        return replace(self, **kw)

    def to_dict(self):
        return asdict(self)


HUB_SHARE_STANDIN = (0.1625, 0.16666667, 0.22916667, 0.22916667, 0.2125)   # used only without data/real


def census_shares() -> tuple[tuple, tuple]:
    """(hub shares, ward shares within hub) from the Census 2011 ward table; stand-in if absent."""
    from pathlib import Path
    f = Path(__file__).resolve().parents[1] / "data" / "real" / "pune_wards.csv"
    if not f.exists():
        return HUB_SHARE_STANDIN, ()
    import pandas as pd
    wards = pd.read_csv(f).sort_values(["hub", "ward_idx"])
    hub = wards.groupby("hub").population.sum()
    hub_share = tuple(float(x) for x in (hub / hub.sum()).reindex(HUBS).round(8))
    ward_share = tuple(float(x) for x in
                       (wards.population / wards.groupby("hub").population.transform("sum")).round(8))
    return hub_share, ward_share


def real_params(base: Params | None = None, heat_from_data: bool = False, grid_from_data: bool = False) -> Params:
    """Params with the [real] inputs from data/real applied (census hub and ward shares, which
    are also the Params() default; optionally the heat chain and outage durations from data)."""
    from .realdata import load_calibration
    p = base or Params()
    hub_share, ward_share = census_shares()
    p = p.with_(hub_share=hub_share, ward_share_in_hub=ward_share)
    cal = load_calibration()
    if heat_from_data and cal:
        hc = cal["heat_chain"]
        p = p.with_(heat_onset_summer=hc["onset_summer"], heat_persist_summer=max(hc["persist_summer"], 0.25))
    if grid_from_data and cal:
        caidi_h = cal["grid"]["caidi_min"] / 60.0
        p = p.with_(cut_hours_normal=(0.25, 2 * caidi_h - 0.25), p_cut_normal=cal["grid"]["cut_chance_per_day"])
    return p


# Every [assumed] / [team figure] number: where its real value would come from, the range swept,
# and the scenario the sweep runs under (a parameter that only acts in a flood is swept in S1).
CALIBRATION_REGISTER = [
    # name, low, high, real source still needed[, scenario]
    ("weakness_sigma", 0.20, 0.50, "MSEDCL feeder-wise outage records (D5 town reports)"),
    ("ds_backup_hours", 0.0, 8.0, "Blinkit / Zepto dark-store checks"),
    ("p_k_ration", 0.0, 0.6, "kirana owner survey (padding after rationing)"),
    ("reefer_fail", 0.005, 0.03, "cold-chain operator logs"),
    ("repair_days", 2.0, 8.0, "cold-chain operator logs", "S3 Reefer crunch"),
    ("ordinary_capacity", 4000.0, 12000.0, "transporter contracts", "S3 Reefer crunch"),
    ("old_highway_share", 0.4, 0.8, "MSRDC traffic counts in 2019/2021 floods", "S1 Flood"),
    ("held_spoil", 0.04, 0.12, "dairy QA records", "S1 Flood"),
    ("promo_start_p", 0.02, 0.10, "rival brand promotion calendar"),
    ("mumbai_damping", 0.3, 0.7, "Mumbai sales vs Santacruz tmax"),
    ("p_mum_rival", 0.002, 0.008, "Mumbai retailer survey"),
    ("powder_capacity", 2500.0, 7500.0, "plant spec sheet"),
    ("milk_base", 76_000.0, 88_000.0, "plant procurement records"),
    # added after review: every remaining [assumed] number
    ("collection_recovery", 4.0, 12.0, "milk-union collection logs after 2019/2021 floods", "S1 Flood"),
    ("old_highway_cut_days", 1, 4, "MSRDC closure records", "S1 Flood"),
    ("ordinary_life_loss_days", 0, 2, "dairy QA: shelf life after non-reefer transport", "S3 Reefer crunch"),
    ("p_app_return", 0.001, 0.004, "quick-commerce cohort data"),
    ("winback_width", 0.005, 0.02, "household panel (Kantar)"),
    ("p_mum_loose", 0.0005, 0.002, "Mumbai household panel"),
    ("p_mum_return", 0.0005, 0.002, "Mumbai household panel"),
    ("reefer_trip_cost", 10000.0, 20000.0, "transporter contracts"),
    ("ordinary_trip_cost", 7000.0, 13000.0, "transporter contracts"),
    ("routes_per_hub", 16, 28, "hub route sheets"),
    ("opening_cash", 25_000_000.0, 100_000_000.0, "dairy balance sheet"),
    # v2
    ("demand_shape", 6.0, 20.0, "retailer POS data (extra dispersion of shop-day sales)"),
    ("dow_amplitude", 0.0, 2.0, "retailer POS data (weekday pattern)"),
    ("temp_ref", 30.0, 34.0, "brand sales vs IMD tmax"),
    ("brand_share", 0.12, 0.30, "household panel (Kantar) brand share"),
    ("p_rival_return", 1e-5, 6e-5, "household panel (Kantar)"),
    ("p_cut_heat", 0.10, 0.35, "MSEDCL Apr-May feeder reports (not yet transcribed)"),
]


def register_rows():
    """CALIBRATION_REGISTER as (name, low, high, source, scenario) with Baseline as default."""
    return [tuple(r) + ("Baseline",) if len(r) == 4 else tuple(r) for r in CALIBRATION_REGISTER]
