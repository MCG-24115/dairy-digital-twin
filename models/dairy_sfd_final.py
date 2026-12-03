"""
Python model 'dairy_sfd_final.py'
Translated using PySD
"""

from pathlib import Path
import numpy as np
import xarray as xr

from pysd.py_backend.functions import if_then_else, modulo, sum
from pysd.py_backend.statefuls import DelayFixed, Integ, Smooth, SampleIfTrue
from pysd import Component

__pysd_version__ = "3.14.3"

__data = {"scope": None, "time": lambda: 0}

_root = Path(__file__).parent


_subscript_dict = {"Hub": ["H1", "H2", "H3", "H4", "H5"], "Product": ["Curd", "Other"]}

component = Component()

#######################################################################
#                          CONTROL VARIABLES                          #
#######################################################################

_control_vars = {
    "initial_time": lambda: 0,
    "final_time": lambda: 364,
    "time_step": lambda: 1,
    "saveper": lambda: time_step(),
}


def _init_outer_references(data):
    for key in data:
        __data[key] = data[key]


@component.add(name="Time")
def time():
    """
    Current time of the model.
    """
    return __data["time"]()


@component.add(
    name="FINAL TIME", units="Day", comp_type="Constant", comp_subtype="Normal"
)
def final_time():
    """
    One 364-day year, day 0 a Monday in the flush season.
    """
    return __data["time"].final_time()


@component.add(
    name="INITIAL TIME", units="Day", comp_type="Constant", comp_subtype="Normal"
)
def initial_time():
    """
    The initial time for the simulation.
    """
    return __data["time"].initial_time()


@component.add(
    name="SAVEPER",
    units="Day",
    limits=(0.0, np.nan),
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"time_step": 1},
)
def saveper():
    """
    The frequency with which output is stored.
    """
    return __data["time"].saveper()


@component.add(
    name="TIME STEP",
    units="Day",
    limits=(0.0, np.nan),
    comp_type="Constant",
    comp_subtype="Normal",
)
def time_step():
    """
    One day: the engine's daily cycle (19 ticks) is one step here.
    """
    return __data["time"].time_step()


#######################################################################
#                           MODEL VARIABLES                           #
#######################################################################


@component.add(name="One day", units="Day", comp_type="Constant", comp_subtype="Normal")
def one_day():
    """
    time unit used to turn stocks into daily flows (TIME STEP is 1 day)
    """
    return 1


@component.add(
    name="Day of week",
    units="Day",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"time": 1},
)
def day_of_week():
    """
    day 0 is a Monday; Monday = 0, Thursday = 3
    """
    return modulo(time(), 7)


@component.add(
    name="Day of year",
    units="Day",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"time": 1},
)
def day_of_year():
    """
    364-day year as in the engine
    """
    return modulo(time(), 364)


@component.add(
    name="Monday",
    units="dmnl",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"day_of_week": 1},
)
def monday():
    """
    1 on Mondays: regimes switch, the brand sets the weekly plan (B1, B2, C1-C4)
    """
    return if_then_else(day_of_week() == 0, lambda: 1, lambda: 0)


@component.add(
    name="Heat wave start", units="Day", comp_type="Constant", comp_subtype="Normal"
)
def heat_wave_start():
    """
    [assumed] baseline: one heat wave from the Monday of week 18; S2 hotter summer: 112 (week 16)
    """
    return 126


@component.add(
    name="Heat wave length", units="Day", comp_type="Constant", comp_subtype="Normal"
)
def heat_wave_length():
    """
    [assumed] baseline 2 weeks; S2: 42 (six forced weeks)
    """
    return 14


@component.add(
    name="Heat wave",
    units="dmnl",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"time": 2, "heat_wave_start": 2, "heat_wave_length": 1},
)
def heat_wave():
    """
    heat regime (C1), week-aligned like the engine's weekly chain
    """
    return if_then_else(
        np.logical_and(
            time() >= heat_wave_start(), time() < heat_wave_start() + heat_wave_length()
        ),
        lambda: 1,
        lambda: 0,
    )


@component.add(
    name="Festival start", units="Day", comp_type="Constant", comp_subtype="Normal"
)
def festival_start():
    """
    [engine] Diwali window weeks 42-44
    """
    return 294


@component.add(
    name="Festival length", units="Day", comp_type="Constant", comp_subtype="Normal"
)
def festival_length():
    """
    [engine]
    """
    return 21


@component.add(
    name="Festival",
    units="dmnl",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"time": 2, "festival_start": 2, "festival_length": 1},
)
def festival():
    """
    festival regime (C3)
    """
    return if_then_else(
        np.logical_and(
            time() >= festival_start(), time() < festival_start() + festival_length()
        ),
        lambda: 1,
        lambda: 0,
    )


@component.add(
    name="Curd spike start", units="Day", comp_type="Constant", comp_subtype="Normal"
)
def curd_spike_start():
    """
    [plan] S4: Gudi Padwa curd spike in weeks 13-14
    """
    return 91


@component.add(
    name="Curd spike length", units="Day", comp_type="Constant", comp_subtype="Normal"
)
def curd_spike_length():
    """
    0 = off; S4: 14
    """
    return 0


@component.add(
    name="Curd spike",
    units="dmnl",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"time": 2, "curd_spike_start": 2, "curd_spike_length": 1},
)
def curd_spike():
    """
    forced festival demand on curd only (S4)
    """
    return if_then_else(
        np.logical_and(
            time() >= curd_spike_start(),
            time() < curd_spike_start() + curd_spike_length(),
        ),
        lambda: 1,
        lambda: 0,
    )


@component.add(
    name="Lean season",
    units="dmnl",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"day_of_year": 2},
)
def lean_season():
    """
    [engine] weeks 13-25
    """
    return if_then_else(
        np.logical_and(day_of_year() >= 91, day_of_year() < 182), lambda: 1, lambda: 0
    )


@component.add(
    name="Flush season",
    units="dmnl",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"day_of_year": 2},
)
def flush_season():
    """
    [engine] weeks 44-52 and 0-8
    """
    return if_then_else(
        np.logical_or(day_of_year() >= 308, day_of_year() < 63), lambda: 1, lambda: 0
    )


@component.add(
    name="Supply stress start", units="Day", comp_type="Constant", comp_subtype="Normal"
)
def supply_stress_start():
    """
    [assumed] window
    """
    return 56


@component.add(
    name="Supply stress length",
    units="Day",
    comp_type="Constant",
    comp_subtype="Normal",
)
def supply_stress_length():
    """
    0 = off; the engine draws stress at random (C2)
    """
    return 0


@component.add(
    name="Supply stress",
    units="dmnl",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"time": 2, "supply_stress_start": 2, "supply_stress_length": 1},
)
def supply_stress():
    """
    supply regime (C2)
    """
    return if_then_else(
        np.logical_and(
            time() >= supply_stress_start(),
            time() < supply_stress_start() + supply_stress_length(),
        ),
        lambda: 1,
        lambda: 0,
    )


@component.add(
    name="Flood start", units="Day", comp_type="Constant", comp_subtype="Normal"
)
def flood_start():
    """
    [plan] S1 monsoon flood in July (week 28)
    """
    return 196


@component.add(
    name="Flood length", units="Day", comp_type="Constant", comp_subtype="Normal"
)
def flood_length():
    """
    0 = no flood; S1: 7 (expressway cut 7 days, W3)
    """
    return 0


@component.add(
    name="Flood",
    units="dmnl",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"time": 2, "flood_start": 2, "flood_length": 1},
)
def flood():
    """
    flood days (S1)
    """
    return if_then_else(
        np.logical_and(
            time() >= flood_start(), time() < flood_start() + flood_length()
        ),
        lambda: 1,
        lambda: 0,
    )


@component.add(
    name="Rival promotion start",
    units="Day",
    comp_type="Constant",
    comp_subtype="Normal",
)
def rival_promotion_start():
    """
    [assumed] window
    """
    return 238


@component.add(
    name="Rival promotion length",
    units="Day",
    comp_type="Constant",
    comp_subtype="Normal",
)
def rival_promotion_length():
    """
    0 = none; a promotion lasts 14 days (V2)
    """
    return 0


@component.add(
    name="Rival promotion",
    units="dmnl",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"time": 2, "rival_promotion_start": 2, "rival_promotion_length": 1},
)
def rival_promotion():
    """
    promotion on or off (V2)
    """
    return if_then_else(
        np.logical_and(
            time() >= rival_promotion_start(),
            time() < rival_promotion_start() + rival_promotion_length(),
        ),
        lambda: 1,
        lambda: 0,
    )


@component.add(
    name="Reefer crunch start", units="Day", comp_type="Constant", comp_subtype="Normal"
)
def reefer_crunch_start():
    """
    [plan] S3 in May
    """
    return 119


@component.add(
    name="Reefer crunch length",
    units="Day",
    comp_type="Constant",
    comp_subtype="Normal",
)
def reefer_crunch_length():
    """
    0 = off; S3: 31
    """
    return 0


@component.add(
    name="Normal reefer failure rate",
    units="1/Day",
    comp_type="Constant",
    comp_subtype="Normal",
)
def normal_reefer_failure_rate():
    """
    [assumed] T2, plan range 1-10% a day
    """
    return 0.01


@component.add(
    name="Crunch reefer failure rate",
    units="1/Day",
    comp_type="Constant",
    comp_subtype="Normal",
)
def crunch_reefer_failure_rate():
    """
    [plan] S3
    """
    return 0.1


@component.add(
    name="Reefer failure rate",
    units="1/Day",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "time": 2,
        "reefer_crunch_start": 2,
        "reefer_crunch_length": 1,
        "crunch_reefer_failure_rate": 1,
        "normal_reefer_failure_rate": 1,
    },
)
def reefer_failure_rate():
    """
    T2
    """
    return if_then_else(
        np.logical_and(
            time() >= reefer_crunch_start(),
            time() < reefer_crunch_start() + reefer_crunch_length(),
        ),
        lambda: crunch_reefer_failure_rate(),
        lambda: normal_reefer_failure_rate(),
    )


@component.add(
    name="Failed hub", units="dmnl", comp_type="Constant", comp_subtype="Normal"
)
def failed_hub():
    """
    0 = none; S5: hub number 1-5 whose vans stop
    """
    return 0


@component.add(
    name="Hub failure start", units="Day", comp_type="Constant", comp_subtype="Normal"
)
def hub_failure_start():
    """
    [assumed] S5 window
    """
    return 182


@component.add(
    name="Hub failure length", units="Day", comp_type="Constant", comp_subtype="Normal"
)
def hub_failure_length():
    """
    [plan] S5: 14 days
    """
    return 14


@component.add(
    name="Hub number",
    units="dmnl",
    subscripts=["Hub"],
    comp_type="Constant",
    comp_subtype="Normal",
)
def hub_number():
    """
    index of each hub
    """
    return xr.DataArray(
        [1.0, 2.0, 3.0, 4.0, 5.0], {"Hub": _subscript_dict["Hub"]}, ["Hub"]
    )


@component.add(
    name="Hub failed",
    units="dmnl",
    subscripts=["Hub"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "hub_number": 1,
        "failed_hub": 1,
        "time": 2,
        "hub_failure_start": 2,
        "hub_failure_length": 1,
    },
)
def hub_failed():
    """
    U9: no vans leave this hub
    """
    return if_then_else(
        np.logical_and(
            hub_number() == failed_hub(),
            np.logical_and(
                time() >= hub_failure_start(),
                time() < hub_failure_start() + hub_failure_length(),
            ),
        ),
        lambda: xr.DataArray(1, {"Hub": _subscript_dict["Hub"]}, ["Hub"]),
        lambda: xr.DataArray(0, {"Hub": _subscript_dict["Hub"]}, ["Hub"]),
    )


@component.add(
    name="Per household units",
    units="units/household/Day",
    subscripts=["Product"],
    comp_type="Constant",
    comp_subtype="Normal",
)
def per_household_units():
    """
    [engine] per_capita: curd 0.12; other = milk 0.75 + paneer 0.035 + butter 0.02
    """
    return xr.DataArray(
        [0.12, 0.805], {"Product": _subscript_dict["Product"]}, ["Product"]
    )


@component.add(
    name="Heat demand multiplier",
    units="dmnl",
    subscripts=["Product"],
    comp_type="Constant",
    comp_subtype="Normal",
)
def heat_demand_multiplier():
    """
    [engine] heat_mult; other is unit-weighted (0.95, 0.85, 0.9)
    """
    return xr.DataArray(
        [1.6, 0.944], {"Product": _subscript_dict["Product"]}, ["Product"]
    )


@component.add(
    name="Festival demand multiplier",
    units="dmnl",
    subscripts=["Product"],
    comp_type="Constant",
    comp_subtype="Normal",
)
def festival_demand_multiplier():
    """
    [engine] festival_mult; other unit-weighted (1.08, 2.2, 1.7)
    """
    return xr.DataArray(
        [1.1, 1.144], {"Product": _subscript_dict["Product"]}, ["Product"]
    )


@component.add(
    name="Spike applies",
    units="dmnl",
    subscripts=["Product"],
    comp_type="Constant",
    comp_subtype="Normal",
)
def spike_applies():
    """
    the S4 spike is a curd spike
    """
    return xr.DataArray(
        [1.0, 0.0], {"Product": _subscript_dict["Product"]}, ["Product"]
    )


@component.add(
    name="Demand multiplier",
    units="dmnl",
    subscripts=["Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "heat_demand_multiplier": 1,
        "heat_wave": 1,
        "festival_demand_multiplier": 1,
        "curd_spike": 1,
        "festival": 1,
        "spike_applies": 1,
    },
)
def demand_multiplier():
    """
    heat and festival multipliers on demand, shared by every Pune channel (H0)
    """
    return (1 + (heat_demand_multiplier() - 1) * heat_wave()) * (
        1
        + (festival_demand_multiplier() - 1)
        * np.maximum(festival(), curd_spike() * spike_applies())
    )


@component.add(
    name="Hub share",
    units="dmnl",
    subscripts=["Hub"],
    comp_type="Constant",
    comp_subtype="Normal",
)
def hub_share():
    """
    [assumed stand-in] hub share of Pune households and shops (OpenStreetMap shop counts to replace it)
    """
    return xr.DataArray(
        [0.1625, 0.16666667, 0.22916667, 0.22916667, 0.2125],
        {"Hub": _subscript_dict["Hub"]},
        ["Hub"],
    )


@component.add(
    name="Initial kirana households",
    units="household",
    comp_type="Constant",
    comp_subtype="Normal",
)
def initial_kirana_households():
    """
    [engine] 600,000 real at 1:10
    """
    return 60000


@component.add(
    name="Native app households total",
    units="household",
    comp_type="Constant",
    comp_subtype="Normal",
)
def native_app_households_total():
    """
    [engine] 120,000 real at 1:10
    """
    return 12000


@component.add(
    name="Supermarket households",
    units="household",
    comp_type="Constant",
    comp_subtype="Normal",
)
def supermarket_households():
    """
    [engine] 150,000 real, city-wide, fixed
    """
    return 15000


@component.add(
    name="Native app households",
    units="household",
    subscripts=["Hub"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"native_app_households_total": 1, "hub_share": 1},
)
def native_app_households():
    """
    app households that never shopped at kiranas (H4 counts only migrants above this)
    """
    return native_app_households_total() * hub_share()


@component.add(
    name="Heat aware rule", units="dmnl", comp_type="Constant", comp_subtype="Normal"
)
def heat_aware_rule():
    """
    POLICY 0 = use the five Monday levers below as set (Habit by default); 1 = Heat-aware rule (weather forecast, +8%, in a heat wave kiranas first and all 5 hubs get a second drop)
    """
    return 0


@component.add(
    name="Forecast mode", units="dmnl", comp_type="Constant", comp_subtype="Normal"
)
def forecast_mode():
    """
    MONDAY LEVER 1: 0 = last week's orders, 1 = weather-adjusted
    """
    return 0


@component.add(
    name="Volume margin", units="dmnl", comp_type="Constant", comp_subtype="Normal"
)
def volume_margin():
    """
    MONDAY LEVER 2: menu 0, 0.05, 0.08, 0.16; Habit 0.05
    """
    return 0.05


@component.add(
    name="Kiranas first lever",
    units="dmnl",
    comp_type="Constant",
    comp_subtype="Normal",
)
def kiranas_first_lever():
    """
    MONDAY LEVER 3: 0 = pro rata, 1 = kiranas and staples first
    """
    return 0


@component.add(
    name="Second drop hubs", units="dmnl", comp_type="Constant", comp_subtype="Normal"
)
def second_drop_hubs():
    """
    MONDAY LEVER 4: 0 = none, 2 = the 2 riskiest hubs, 5 = all
    """
    return 0


@component.add(
    name="Mumbai divert", units="dmnl", comp_type="Constant", comp_subtype="Normal"
)
def mumbai_divert():
    """
    MONDAY LEVER 5: 0 = hold, 1 = divert 10% of Mumbai's request to Pune
    """
    return 0


@component.add(
    name="Thursday check on", units="dmnl", comp_type="Constant", comp_subtype="Normal"
)
def thursday_check_on():
    """
    1 = the fixed Thursday rule B3 runs (every policy); 0 only for comparison
    """
    return 1


@component.add(
    name="Thursday fill threshold",
    units="dmnl",
    comp_type="Constant",
    comp_subtype="Normal",
)
def thursday_fill_threshold():
    """
    [plan] B3: 3-day Pune kirana fill below 92%
    """
    return 0.92


@component.add(
    name="Mumbai divert share",
    units="dmnl",
    comp_type="Constant",
    comp_subtype="Normal",
)
def mumbai_divert_share():
    """
    [plan] divert 10%
    """
    return 0.1


@component.add(
    name="Heat at Monday",
    units="dmnl",
    comp_type="Stateful",
    comp_subtype="SampleIfTrue",
    depends_on={"_sampleiftrue_heat_at_monday": 1},
    other_deps={
        "_sampleiftrue_heat_at_monday": {
            "initial": {},
            "step": {"monday": 1, "heat_wave": 1},
        }
    },
)
def heat_at_monday():
    """
    the weather the brand sees on Monday (B1)
    """
    return _sampleiftrue_heat_at_monday()


_sampleiftrue_heat_at_monday = SampleIfTrue(
    lambda: monday() == 1,
    lambda: heat_wave(),
    lambda: 0,
    "_sampleiftrue_heat_at_monday",
)


@component.add(
    name="Weather forecast on",
    units="dmnl",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"heat_aware_rule": 1, "forecast_mode": 1},
)
def weather_forecast_on():
    """
    B2
    """
    return if_then_else(heat_aware_rule() == 1, lambda: 1, lambda: forecast_mode())


@component.add(
    name="Margin in force",
    units="dmnl",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"heat_aware_rule": 1, "volume_margin": 1},
)
def margin_in_force():
    """
    B2
    """
    return if_then_else(heat_aware_rule() == 1, lambda: 0.08, lambda: volume_margin())


@component.add(
    name="Monday second drop hubs",
    units="dmnl",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"heat_aware_rule": 1, "heat_at_monday": 1, "second_drop_hubs": 1},
)
def monday_second_drop_hubs():
    """
    B2
    """
    return if_then_else(
        heat_aware_rule() == 1, lambda: 5 * heat_at_monday(), lambda: second_drop_hubs()
    )


@component.add(
    name="Monday kiranas first",
    units="dmnl",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"heat_aware_rule": 1, "heat_at_monday": 1, "kiranas_first_lever": 1},
)
def monday_kiranas_first():
    """
    B2
    """
    return if_then_else(
        heat_aware_rule() == 1, lambda: heat_at_monday(), lambda: kiranas_first_lever()
    )


@component.add(
    name="Pune kirana fill",
    units="dmnl",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"kirana_sales": 1, "kirana_demand": 1},
)
def pune_kirana_fill():
    """
    share of kirana demand served today, all hubs
    """
    return sum(
        kirana_sales().rename({"Hub": "Hub!", "Product": "Product!"}),
        dim=["Hub!", "Product!"],
    ) / float(
        np.maximum(
            1,
            sum(
                kirana_demand().rename({"Hub": "Hub!", "Product": "Product!"}),
                dim=["Hub!", "Product!"],
            ),
        )
    )


@component.add(
    name="Pune kirana fill 3 day",
    units="dmnl",
    comp_type="Stateful",
    comp_subtype="Smooth",
    depends_on={"_smooth_pune_kirana_fill_3_day": 1},
    other_deps={
        "_smooth_pune_kirana_fill_3_day": {
            "initial": {},
            "step": {"pune_kirana_fill": 1},
        }
    },
)
def pune_kirana_fill_3_day():
    """
    information the brand reads on Thursday (B3)
    """
    return _smooth_pune_kirana_fill_3_day()


_smooth_pune_kirana_fill_3_day = Smooth(
    lambda: pune_kirana_fill(),
    lambda: 3,
    lambda: 1,
    lambda: 1,
    "_smooth_pune_kirana_fill_3_day",
)


@component.add(
    name="Heat wave last week",
    units="dmnl",
    comp_type="Stateful",
    comp_subtype="DelayFixed",
    depends_on={"_delayfixed_heat_wave_last_week": 1},
    other_deps={
        "_delayfixed_heat_wave_last_week": {"initial": {}, "step": {"heat_wave": 1}}
    },
)
def heat_wave_last_week():
    return _delayfixed_heat_wave_last_week()


_delayfixed_heat_wave_last_week = DelayFixed(
    lambda: heat_wave(),
    lambda: 7,
    lambda: 0,
    time_step,
    "_delayfixed_heat_wave_last_week",
)


@component.add(
    name="Heat wave started this week",
    units="dmnl",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"heat_wave": 1, "heat_wave_last_week": 1},
)
def heat_wave_started_this_week():
    """
    1 when it is hot now and was not hot 7 days ago
    """
    return heat_wave() * (1 - heat_wave_last_week())


@component.add(
    name="Thursday trigger",
    units="dmnl",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "time": 1,
        "heat_wave_started_this_week": 1,
        "pune_kirana_fill_3_day": 1,
        "thursday_fill_threshold": 1,
    },
)
def thursday_trigger():
    """
    B3 condition; week 0 guarded (start-up fill is not a signal)
    """
    return if_then_else(
        np.logical_and(
            time() >= 7,
            np.logical_or(
                pune_kirana_fill_3_day() < thursday_fill_threshold(),
                heat_wave_started_this_week() == 1,
            ),
        ),
        lambda: 1,
        lambda: 0,
    )


@component.add(
    name="Thursday sample",
    units="dmnl",
    comp_type="Stateful",
    comp_subtype="SampleIfTrue",
    depends_on={"_sampleiftrue_thursday_sample": 1},
    other_deps={
        "_sampleiftrue_thursday_sample": {
            "initial": {},
            "step": {"day_of_week": 1, "thursday_trigger": 1},
        }
    },
)
def thursday_sample():
    """
    trigger as read on Thursday, held for the week
    """
    return _sampleiftrue_thursday_sample()


_sampleiftrue_thursday_sample = SampleIfTrue(
    lambda: day_of_week() == 3,
    lambda: thursday_trigger(),
    lambda: 0,
    "_sampleiftrue_thursday_sample",
)


@component.add(
    name="Thursday check",
    units="dmnl",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"thursday_check_on": 1, "day_of_week": 1, "thursday_sample": 1},
)
def thursday_check():
    """
    B3: 1 from Thursday to Sunday when the trigger fired on Thursday
    """
    return thursday_check_on() * if_then_else(
        day_of_week() >= 3, lambda: thursday_sample(), lambda: 0
    )


@component.add(
    name="Hub risk rank",
    units="dmnl",
    subscripts=["Hub"],
    comp_type="Constant",
    comp_subtype="Normal",
)
def hub_risk_rank():
    """
    [assumed stand-in] 1 = riskiest hub by its wards' outage risk
    """
    return xr.DataArray(
        [3.0, 2.0, 5.0, 1.0, 4.0], {"Hub": _subscript_dict["Hub"]}, ["Hub"]
    )


@component.add(
    name="Second drop on",
    units="dmnl",
    subscripts=["Hub"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "hub_failed": 1,
        "hub_risk_rank": 1,
        "thursday_check": 1,
        "monday_second_drop_hubs": 1,
    },
)
def second_drop_on():
    """
    U5: 55% at dawn, 45% after the cut
    """
    return (1 - hub_failed()) * np.maximum(
        thursday_check(),
        if_then_else(
            hub_risk_rank() <= monday_second_drop_hubs(),
            lambda: xr.DataArray(1, {"Hub": _subscript_dict["Hub"]}, ["Hub"]),
            lambda: xr.DataArray(0, {"Hub": _subscript_dict["Hub"]}, ["Hub"]),
        ),
    )


@component.add(
    name="Kiranas first",
    units="dmnl",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"thursday_check": 1, "monday_kiranas_first": 1},
)
def kiranas_first():
    """
    short-supply rule in force: kiranas, dark stores, supermarkets, then Mumbai; staples first in production (P2, P3)
    """
    return float(np.maximum(thursday_check(), monday_kiranas_first()))


@component.add(
    name="Mumbai request multiplier",
    units="dmnl",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"mumbai_divert_share": 1, "mumbai_divert": 1},
)
def mumbai_request_multiplier():
    """
    P3
    """
    return 1 - mumbai_divert_share() * mumbai_divert()


@component.add(
    name="Base milk collection",
    units="litre/Day",
    comp_type="Constant",
    comp_subtype="Normal",
)
def base_milk_collection():
    """
    [team figure] 8.2 lakh L a day at 1:10
    """
    return 82400


@component.add(
    name="Lean milk multiplier",
    units="dmnl",
    comp_type="Constant",
    comp_subtype="Normal",
)
def lean_milk_multiplier():
    """
    [engine]
    """
    return 0.86


@component.add(
    name="Flush milk multiplier",
    units="dmnl",
    comp_type="Constant",
    comp_subtype="Normal",
)
def flush_milk_multiplier():
    """
    [engine]
    """
    return 1.15


@component.add(
    name="Heat milk multiplier",
    units="dmnl",
    comp_type="Constant",
    comp_subtype="Normal",
)
def heat_milk_multiplier():
    """
    [engine]
    """
    return 0.88


@component.add(
    name="Stress milk multiplier",
    units="dmnl",
    comp_type="Constant",
    comp_subtype="Normal",
)
def stress_milk_multiplier():
    """
    [engine]
    """
    return 0.9


@component.add(
    name="Flood milk retained",
    units="dmnl",
    comp_type="Constant",
    comp_subtype="Normal",
)
def flood_milk_retained():
    """
    [plan] Gokul collected 2.5 of 13 lakh L on a flood day
    """
    return 0.19


@component.add(
    name="Collection recovery time",
    units="Day",
    comp_type="Constant",
    comp_subtype="Normal",
)
def collection_recovery_time():
    """
    [assumed] recovers over about 3 weeks (C5)
    """
    return 7


@component.add(
    name="Flood collection hit",
    units="1/Day",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "flood": 1,
        "flood_milk_retained": 1,
        "collection_shortfall": 1,
        "one_day": 1,
    },
)
def flood_collection_hit():
    """
    collection falls to 19% on flood days (C5)
    """
    return (
        flood()
        * float(np.maximum(0, 1 - flood_milk_retained() - collection_shortfall()))
        / one_day()
    )


@component.add(
    name="Collection recovery",
    units="1/Day",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"flood": 1, "collection_shortfall": 1, "collection_recovery_time": 1},
)
def collection_recovery():
    """
    C5
    """
    return (1 - flood()) * collection_shortfall() / collection_recovery_time()


@component.add(
    name="Collection shortfall",
    units="dmnl",
    comp_type="Stateful",
    comp_subtype="Integ",
    depends_on={"_integ_collection_shortfall": 1},
    other_deps={
        "_integ_collection_shortfall": {
            "initial": {},
            "step": {"flood_collection_hit": 1, "collection_recovery": 1},
        }
    },
)
def collection_shortfall():
    """
    share of collection lost after a flood
    """
    return _integ_collection_shortfall()


_integ_collection_shortfall = Integ(
    lambda: flood_collection_hit() - collection_recovery(),
    lambda: 0,
    "_integ_collection_shortfall",
)


@component.add(
    name="Milk collected",
    units="litre/Day",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "base_milk_collection": 1,
        "flush_milk_multiplier": 1,
        "lean_milk_multiplier": 1,
        "flush_season": 1,
        "lean_season": 1,
        "heat_milk_multiplier": 1,
        "heat_wave": 1,
        "stress_milk_multiplier": 1,
        "supply_stress": 1,
        "collection_shortfall": 1,
    },
)
def milk_collected():
    """
    P1 without the lognormal noise
    """
    return (
        base_milk_collection()
        * (
            1
            + (lean_milk_multiplier() - 1) * lean_season()
            + (flush_milk_multiplier() - 1) * flush_season()
        )
        * (1 - (1 - heat_milk_multiplier()) * heat_wave())
        * (1 - (1 - stress_milk_multiplier()) * supply_stress())
        * (1 - collection_shortfall())
    )


@component.add(
    name="Milk per unit",
    units="litre/unit",
    subscripts=["Product"],
    comp_type="Constant",
    comp_subtype="Normal",
)
def milk_per_unit():
    """
    [engine] milk_per_unit; other unit-weighted (0.5, 1.1, 0.6)
    """
    return xr.DataArray(
        [0.42, 0.5286], {"Product": _subscript_dict["Product"]}, ["Product"]
    )


@component.add(
    name="Plant capacity",
    units="units/Day",
    subscripts=["Product"],
    comp_type="Constant",
    comp_subtype="Normal",
)
def plant_capacity():
    """
    [engine] 2 x mean demand per product (Pune 87,000 + Mumbai 76,100 households)
    """
    return xr.DataArray(
        [39144.0, 262591.0], {"Product": _subscript_dict["Product"]}, ["Product"]
    )


@component.add(
    name="Production wanted",
    units="units/Day",
    subscripts=["Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"weekly_plan": 1, "one_day": 1, "plant_stock": 1, "plant_capacity": 1},
)
def production_wanted():
    """
    P2: plan minus stock on hand, within capacity
    """
    return np.maximum(
        0, np.minimum(weekly_plan() - plant_stock() / one_day(), plant_capacity())
    )


@component.add(
    name="Milk needed",
    units="litre/Day",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"production_wanted": 1, "milk_per_unit": 1},
)
def milk_needed():
    """
    required level for powder (P8)
    """
    return sum(
        production_wanted().rename({"Product": "Product!"})
        * milk_per_unit().rename({"Product": "Product!"}),
        dim=["Product!"],
    )


@component.add(
    name="Litres per kg powder",
    units="litre/kg",
    comp_type="Constant",
    comp_subtype="Normal",
)
def litres_per_kg_powder():
    """
    [assumed] P8
    """
    return 10


@component.add(
    name="Powder plant capacity",
    units="kg/Day",
    comp_type="Constant",
    comp_subtype="Normal",
)
def powder_plant_capacity():
    """
    [assumed] P8, drying and reconstitution
    """
    return 5000


@component.add(
    name="Powder dried",
    units="kg/Day",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "powder_plant_capacity": 1,
        "milk_needed": 1,
        "milk_collected": 1,
        "litres_per_kg_powder": 1,
    },
)
def powder_dried():
    """
    P8: milk above the required level is dried
    """
    return float(
        np.minimum(
            powder_plant_capacity(),
            float(np.maximum(0, milk_collected() - milk_needed()))
            / litres_per_kg_powder(),
        )
    )


@component.add(
    name="Powder reconstituted",
    units="kg/Day",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "powder_plant_capacity": 1,
        "powder_stock": 1,
        "one_day": 1,
        "milk_needed": 1,
        "milk_collected": 1,
        "litres_per_kg_powder": 1,
    },
)
def powder_reconstituted():
    """
    P8: powder made back into milk when collection is short
    """
    return float(
        np.minimum(
            float(np.minimum(powder_plant_capacity(), powder_stock() / one_day())),
            float(np.maximum(0, milk_needed() - milk_collected()))
            / litres_per_kg_powder(),
        )
    )


@component.add(
    name="Powder stock",
    units="kg",
    comp_type="Stateful",
    comp_subtype="Integ",
    depends_on={"_integ_powder_stock": 1},
    other_deps={
        "_integ_powder_stock": {
            "initial": {},
            "step": {"powder_dried": 1, "powder_reconstituted": 1},
        }
    },
)
def powder_stock():
    """
    skim milk powder; keeps a year
    """
    return _integ_powder_stock()


_integ_powder_stock = Integ(
    lambda: powder_dried() - powder_reconstituted(), lambda: 0, "_integ_powder_stock"
)


@component.add(
    name="Milk available",
    units="litre/Day",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "milk_collected": 1,
        "powder_reconstituted": 1,
        "litres_per_kg_powder": 1,
        "powder_dried": 1,
    },
)
def milk_available():
    """
    milk the plant can process today
    """
    return (
        milk_collected()
        + (powder_reconstituted() - powder_dried()) * litres_per_kg_powder()
    )


@component.add(
    name="Milk fill",
    units="dmnl",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"milk_available": 1, "milk_needed": 1},
)
def milk_fill():
    """
    pro rata scaling when milk is short (P2)
    """
    return float(np.minimum(1, milk_available() / float(np.maximum(1, milk_needed()))))


@component.add(
    name="Staples ahead",
    units="dmnl",
    subscripts=["Product"],
    comp_type="Constant",
    comp_subtype="Normal",
)
def staples_ahead():
    """
    staples first: Other (mostly pouch milk) is made before curd
    """
    return xr.DataArray(
        [1.0, 0.0], {"Product": _subscript_dict["Product"]}, ["Product"]
    )


@component.add(
    name="Milk taken by staples",
    units="litre/Day",
    subscripts=["Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "staples_ahead": 1,
        "production_wanted": 1,
        "milk_per_unit": 1,
        "milk_available": 1,
    },
)
def milk_taken_by_staples():
    """
    milk already used by products ahead in line
    """
    return staples_ahead() * float(
        np.minimum(
            milk_available(),
            float(production_wanted().loc["Other"])
            * float(milk_per_unit().loc["Other"]),
        )
    )


@component.add(
    name="Production",
    units="units/Day",
    subscripts=["Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "kiranas_first": 1,
        "production_wanted": 2,
        "milk_taken_by_staples": 1,
        "milk_per_unit": 1,
        "milk_available": 1,
        "milk_fill": 1,
    },
)
def production():
    """
    P2: staples first under the kiranas-first rule, else every product scaled down evenly
    """
    return if_then_else(
        kiranas_first() == 1,
        lambda: np.minimum(
            production_wanted(),
            np.maximum(0, milk_available() - milk_taken_by_staples()) / milk_per_unit(),
        ),
        lambda: production_wanted() * milk_fill(),
    )


@component.add(
    name="Total orders to plant",
    units="units/Day",
    subscripts=["Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "hub_orders_to_plant": 1,
        "dark_store_orders": 1,
        "modern_trade_orders": 1,
        "mumbai_orders": 1,
        "mumbai_request_multiplier": 1,
    },
)
def total_orders_to_plant():
    """
    all orders the plant sees tonight
    """
    return (
        sum(hub_orders_to_plant().rename({"Hub": "Hub!"}), dim=["Hub!"])
        + sum(dark_store_orders().rename({"Hub": "Hub!"}), dim=["Hub!"])
        + modern_trade_orders()
        + mumbai_orders() * mumbai_request_multiplier()
    )


@component.add(
    name="Initial orders",
    units="units/Day",
    subscripts=["Product"],
    comp_type="Constant",
    comp_subtype="Normal",
)
def initial_orders():
    """
    [derived] reference demand of all channels: 163,100 households x units per household
    """
    return xr.DataArray(
        [19572.0, 131296.0], {"Product": _subscript_dict["Product"]}, ["Product"]
    )


@component.add(
    name="Smoothed plant orders",
    units="units/Day",
    subscripts=["Product"],
    comp_type="Stateful",
    comp_subtype="Smooth",
    depends_on={"_smooth_smoothed_plant_orders": 1},
    other_deps={
        "_smooth_smoothed_plant_orders": {
            "initial": {"initial_orders": 1},
            "step": {"total_orders_to_plant": 1},
        }
    },
)
def smoothed_plant_orders():
    """
    7-day orders by product (B1)
    """
    return _smooth_smoothed_plant_orders()


_smooth_smoothed_plant_orders = Smooth(
    lambda: total_orders_to_plant(),
    lambda: xr.DataArray(7, {"Product": _subscript_dict["Product"]}, ["Product"]),
    lambda: initial_orders(),
    lambda: 1,
    "_smooth_smoothed_plant_orders",
)


@component.add(
    name="Demand multiplier last week",
    units="dmnl",
    subscripts=["Product"],
    comp_type="Stateful",
    comp_subtype="DelayFixed",
    depends_on={"_delayfixed_demand_multiplier_last_week": 1},
    other_deps={
        "_delayfixed_demand_multiplier_last_week": {
            "initial": {},
            "step": {"demand_multiplier": 1},
        }
    },
)
def demand_multiplier_last_week():
    """
    B1
    """
    return _delayfixed_demand_multiplier_last_week()


_delayfixed_demand_multiplier_last_week = DelayFixed(
    lambda: demand_multiplier(),
    lambda: 7,
    lambda: xr.DataArray(1, {"Product": _subscript_dict["Product"]}, ["Product"]),
    time_step,
    "_delayfixed_demand_multiplier_last_week",
)


@component.add(
    name="Plan forecast",
    units="units/Day",
    subscripts=["Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "smoothed_plant_orders": 1,
        "weather_forecast_on": 1,
        "demand_multiplier_last_week": 1,
        "demand_multiplier": 1,
    },
)
def plan_forecast():
    """
    habit or weather-adjusted forecast (B2)
    """
    return smoothed_plant_orders() * if_then_else(
        weather_forecast_on() == 1,
        lambda: demand_multiplier() / demand_multiplier_last_week(),
        lambda: xr.DataArray(1, {"Product": _subscript_dict["Product"]}, ["Product"]),
    )


@component.add(
    name="Weekly plan",
    units="units/Day",
    subscripts=["Product"],
    comp_type="Stateful",
    comp_subtype="SampleIfTrue",
    depends_on={"_sampleiftrue_weekly_plan": 1},
    other_deps={
        "_sampleiftrue_weekly_plan": {
            "initial": {"initial_orders": 1},
            "step": {"monday": 1, "margin_in_force": 1, "plan_forecast": 1},
        }
    },
)
def weekly_plan():
    """
    <plan>: set on Monday, held all week
    """
    return _sampleiftrue_weekly_plan()


_sampleiftrue_weekly_plan = SampleIfTrue(
    lambda: xr.DataArray(
        monday() == 1, {"Product": _subscript_dict["Product"]}, ["Product"]
    ),
    lambda: plan_forecast() * (1 + margin_in_force()),
    lambda: initial_orders() * 1.05,
    "_sampleiftrue_weekly_plan",
)


@component.add(
    name="Available to ship",
    units="units",
    subscripts=["Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"plant_stock": 1, "production": 1, "one_day": 1},
)
def available_to_ship():
    """
    stock on hand plus the morning's production (P3)
    """
    return plant_stock() + production() * one_day()


@component.add(
    name="Hub orders yesterday",
    units="units/Day",
    subscripts=["Hub", "Product"],
    comp_type="Stateful",
    comp_subtype="Smooth",
    depends_on={"_smooth_hub_orders_yesterday": 1},
    other_deps={
        "_smooth_hub_orders_yesterday": {
            "initial": {"reference_kirana_demand": 1},
            "step": {"hub_orders_to_plant": 1, "one_day": 1},
        }
    },
)
def hub_orders_yesterday():
    """
    last night's hub order: a one-day information delay
    """
    return _smooth_hub_orders_yesterday()


_smooth_hub_orders_yesterday = Smooth(
    lambda: hub_orders_to_plant(),
    lambda: xr.DataArray(
        one_day(),
        {"Hub": _subscript_dict["Hub"], "Product": _subscript_dict["Product"]},
        ["Hub", "Product"],
    ),
    lambda: reference_kirana_demand(),
    lambda: 1,
    "_smooth_hub_orders_yesterday",
)


@component.add(
    name="Kirana request",
    units="units/Day",
    subscripts=["Hub", "Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"hub_orders_yesterday": 1, "hub_failed": 1},
)
def kirana_request():
    """
    what the plant ships against; a failed hub ships nothing (U9)
    """
    return hub_orders_yesterday() * (1 - hub_failed())


@component.add(
    name="Dark store request",
    units="units/Day",
    subscripts=["Hub", "Product"],
    comp_type="Stateful",
    comp_subtype="Smooth",
    depends_on={"_smooth_dark_store_request": 1},
    other_deps={
        "_smooth_dark_store_request": {
            "initial": {"reference_app_demand": 1},
            "step": {"dark_store_orders": 1, "one_day": 1},
        }
    },
)
def dark_store_request():
    """
    last night's dark-store order
    """
    return _smooth_dark_store_request()


_smooth_dark_store_request = Smooth(
    lambda: dark_store_orders(),
    lambda: xr.DataArray(
        one_day(),
        {"Hub": _subscript_dict["Hub"], "Product": _subscript_dict["Product"]},
        ["Hub", "Product"],
    ),
    lambda: reference_app_demand(),
    lambda: 1,
    "_smooth_dark_store_request",
)


@component.add(
    name="Modern trade request",
    units="units/Day",
    subscripts=["Product"],
    comp_type="Stateful",
    comp_subtype="Smooth",
    depends_on={"_smooth_modern_trade_request": 1},
    other_deps={
        "_smooth_modern_trade_request": {
            "initial": {"reference_modern_trade_demand": 1},
            "step": {"modern_trade_orders": 1, "one_day": 1},
        }
    },
)
def modern_trade_request():
    """
    last night's warehouse order
    """
    return _smooth_modern_trade_request()


_smooth_modern_trade_request = Smooth(
    lambda: modern_trade_orders(),
    lambda: xr.DataArray(
        one_day(), {"Product": _subscript_dict["Product"]}, ["Product"]
    ),
    lambda: reference_modern_trade_demand(),
    lambda: 1,
    "_smooth_modern_trade_request",
)


@component.add(
    name="Mumbai request",
    units="units/Day",
    subscripts=["Product"],
    comp_type="Stateful",
    comp_subtype="Smooth",
    depends_on={"_smooth_mumbai_request": 1, "mumbai_request_multiplier": 1},
    other_deps={
        "_smooth_mumbai_request": {
            "initial": {"reference_mumbai_demand": 1},
            "step": {"mumbai_orders": 1, "one_day": 1},
        }
    },
)
def mumbai_request():
    """
    last night's Mumbai order, scaled by the plan (P3)
    """
    return _smooth_mumbai_request() * mumbai_request_multiplier()


_smooth_mumbai_request = Smooth(
    lambda: mumbai_orders(),
    lambda: xr.DataArray(
        one_day(), {"Product": _subscript_dict["Product"]}, ["Product"]
    ),
    lambda: reference_mumbai_demand(),
    lambda: 1,
    "_smooth_mumbai_request",
)


@component.add(
    name="Kirana requests total",
    units="units/Day",
    subscripts=["Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"kirana_request": 1},
)
def kirana_requests_total():
    return sum(kirana_request().rename({"Hub": "Hub!"}), dim=["Hub!"])


@component.add(
    name="Dark store requests total",
    units="units/Day",
    subscripts=["Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"dark_store_request": 1},
)
def dark_store_requests_total():
    return sum(dark_store_request().rename({"Hub": "Hub!"}), dim=["Hub!"])


@component.add(
    name="Total requests",
    units="units/Day",
    subscripts=["Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "kirana_requests_total": 1,
        "dark_store_requests_total": 1,
        "modern_trade_request": 1,
        "mumbai_request": 1,
    },
)
def total_requests():
    return (
        kirana_requests_total()
        + dark_store_requests_total()
        + modern_trade_request()
        + mumbai_request()
    )


@component.add(
    name="Pro rata fill",
    units="dmnl",
    subscripts=["Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"available_to_ship": 1, "one_day": 1, "total_requests": 1},
)
def pro_rata_fill():
    """
    P3 pro rata over every request
    """
    return np.minimum(
        1, available_to_ship() / np.maximum(1, total_requests() * one_day())
    )


@component.add(
    name="Left after kiranas",
    units="units",
    subscripts=["Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"available_to_ship": 1, "one_day": 1, "kirana_requests_total": 1},
)
def left_after_kiranas():
    """
    P3 kiranas first
    """
    return np.maximum(0, available_to_ship() - kirana_requests_total() * one_day())


@component.add(
    name="Left after dark stores",
    units="units",
    subscripts=["Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"left_after_kiranas": 1, "one_day": 1, "dark_store_requests_total": 1},
)
def left_after_dark_stores():
    return np.maximum(0, left_after_kiranas() - dark_store_requests_total() * one_day())


@component.add(
    name="Left after supermarkets",
    units="units",
    subscripts=["Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"left_after_dark_stores": 1, "one_day": 1, "modern_trade_request": 1},
)
def left_after_supermarkets():
    return np.maximum(0, left_after_dark_stores() - modern_trade_request() * one_day())


@component.add(
    name="Kirana fill rate",
    units="dmnl",
    subscripts=["Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "kiranas_first": 1,
        "one_day": 1,
        "kirana_requests_total": 1,
        "available_to_ship": 1,
        "pro_rata_fill": 1,
    },
)
def kirana_fill_rate():
    """
    share of kirana requests shipped
    """
    return if_then_else(
        kiranas_first() == 1,
        lambda: np.minimum(
            1, available_to_ship() / np.maximum(1, kirana_requests_total() * one_day())
        ),
        lambda: pro_rata_fill(),
    )


@component.add(
    name="Dark store fill rate",
    units="dmnl",
    subscripts=["Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "kiranas_first": 1,
        "one_day": 1,
        "dark_store_requests_total": 1,
        "left_after_kiranas": 1,
        "pro_rata_fill": 1,
    },
)
def dark_store_fill_rate():
    return if_then_else(
        kiranas_first() == 1,
        lambda: np.minimum(
            1,
            left_after_kiranas()
            / np.maximum(1, dark_store_requests_total() * one_day()),
        ),
        lambda: pro_rata_fill(),
    )


@component.add(
    name="Modern trade fill rate",
    units="dmnl",
    subscripts=["Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "kiranas_first": 1,
        "one_day": 1,
        "left_after_dark_stores": 1,
        "modern_trade_request": 1,
        "pro_rata_fill": 1,
    },
)
def modern_trade_fill_rate():
    return if_then_else(
        kiranas_first() == 1,
        lambda: np.minimum(
            1,
            left_after_dark_stores()
            / np.maximum(1, modern_trade_request() * one_day()),
        ),
        lambda: pro_rata_fill(),
    )


@component.add(
    name="Mumbai fill rate",
    units="dmnl",
    subscripts=["Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "kiranas_first": 1,
        "one_day": 1,
        "left_after_supermarkets": 1,
        "mumbai_request": 1,
        "pro_rata_fill": 1,
    },
)
def mumbai_fill_rate():
    """
    Mumbai is last in line under kiranas first
    """
    return if_then_else(
        kiranas_first() == 1,
        lambda: np.minimum(
            1, left_after_supermarkets() / np.maximum(1, mumbai_request() * one_day())
        ),
        lambda: pro_rata_fill(),
    )


@component.add(
    name="Kirana shipments",
    units="units/Day",
    subscripts=["Hub", "Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"kirana_request": 1, "kirana_fill_rate": 1},
)
def kirana_shipments():
    """
    <shipment> to each hub
    """
    return kirana_request() * kirana_fill_rate()


@component.add(
    name="Hub fill share",
    units="dmnl",
    subscripts=["Hub"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"kirana_shipments": 1, "hub_orders_yesterday": 1},
)
def hub_fill_share():
    """
    U8: shipped over ordered, sent to shops in the hub notice (no notice from a failed hub, U9)
    """
    return sum(
        kirana_shipments().rename({"Product": "Product!"}), dim=["Product!"]
    ) / np.maximum(
        1, sum(hub_orders_yesterday().rename({"Product": "Product!"}), dim=["Product!"])
    )


@component.add(
    name="Average production",
    units="units/Day",
    subscripts=["Product"],
    comp_type="Stateful",
    comp_subtype="Smooth",
    depends_on={"_smooth_average_production": 1},
    other_deps={
        "_smooth_average_production": {
            "initial": {"initial_orders": 1},
            "step": {"production": 1},
        }
    },
)
def average_production():
    return _smooth_average_production()


_smooth_average_production = Smooth(
    lambda: production(),
    lambda: xr.DataArray(7, {"Product": _subscript_dict["Product"]}, ["Product"]),
    lambda: initial_orders(),
    lambda: 1,
    "_smooth_average_production",
)


@component.add(
    name="Plant waste",
    units="units/Day",
    subscripts=["Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "available_to_ship": 1,
        "dark_store_deliveries": 1,
        "one_day": 2,
        "modern_trade_deliveries": 1,
        "mumbai_dispatch": 1,
        "kirana_deliveries": 1,
        "average_production": 1,
        "shelf_life": 1,
    },
)
def plant_waste():
    """
    P7: units left at the plant older than shelf life (FIFO: the stock left is the newest)
    """
    return (
        np.maximum(
            0,
            available_to_ship()
            - (
                sum(kirana_deliveries().rename({"Hub": "Hub!"}), dim=["Hub!"])
                + sum(dark_store_deliveries().rename({"Hub": "Hub!"}), dim=["Hub!"])
                + modern_trade_deliveries()
                + mumbai_dispatch()
            )
            * one_day()
            - (shelf_life() - 1) * average_production(),
        )
        / one_day()
    )


@component.add(
    name="Initial plant stock",
    units="units",
    subscripts=["Product"],
    comp_type="Constant",
    comp_subtype="Normal",
)
def initial_plant_stock():
    """
    [assumed] about 0.3 day of dispatch
    """
    return xr.DataArray(
        [5870.0, 39390.0], {"Product": _subscript_dict["Product"]}, ["Product"]
    )


@component.add(
    name="Plant stock",
    units="units",
    subscripts=["Product"],
    comp_type="Stateful",
    comp_subtype="Integ",
    depends_on={"_integ_plant_stock": 1},
    other_deps={
        "_integ_plant_stock": {
            "initial": {"initial_plant_stock": 1},
            "step": {
                "production": 1,
                "kirana_deliveries": 1,
                "dark_store_deliveries": 1,
                "modern_trade_deliveries": 1,
                "mumbai_dispatch": 1,
                "plant_waste": 1,
            },
        }
    },
)
def plant_stock():
    """
    cold store shared by both cities; refused kirana units never leave it (P5 same day)
    """
    return _integ_plant_stock()


_integ_plant_stock = Integ(
    lambda: production()
    - sum(kirana_deliveries().rename({"Hub": "Hub!"}), dim=["Hub!"])
    - sum(dark_store_deliveries().rename({"Hub": "Hub!"}), dim=["Hub!"])
    - modern_trade_deliveries()
    - mumbai_dispatch()
    - plant_waste(),
    lambda: initial_plant_stock(),
    "_integ_plant_stock",
)


@component.add(
    name="Reference kirana demand",
    units="units/Day",
    subscripts=["Hub", "Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "initial_kirana_households": 1,
        "hub_share": 1,
        "per_household_units": 1,
    },
)
def reference_kirana_demand():
    return initial_kirana_households() * hub_share() * per_household_units()


@component.add(
    name="Kiranas", units="dmnl", comp_type="Constant", comp_subtype="Normal"
)
def kiranas():
    """
    kirana actors (4,800 shops at 1:10)
    """
    return 480


@component.add(
    name="Fridge volume per unit",
    units="pouch/unit",
    subscripts=["Product"],
    comp_type="Constant",
    comp_subtype="Normal",
)
def fridge_volume_per_unit():
    """
    [engine] fridge_volume; other unit-weighted (1, 0.6, 0.25)
    """
    return xr.DataArray(
        [0.8, 0.964], {"Product": _subscript_dict["Product"]}, ["Product"]
    )


@component.add(
    name="Fridge cover", units="Day", comp_type="Constant", comp_subtype="Normal"
)
def fridge_cover():
    """
    [engine] fridge volume = 1.3 days of expected volume
    """
    return 1.3


@component.add(
    name="Battery fridge share",
    units="dmnl",
    comp_type="Constant",
    comp_subtype="Normal",
)
def battery_fridge_share():
    """
    WHAT-IF (B5): share of shops with a brand battery fridge, fixed for the run
    """
    return 0


@component.add(
    name="Battery capacity gain",
    units="dmnl",
    comp_type="Constant",
    comp_subtype="Normal",
)
def battery_capacity_gain():
    """
    [engine] a battery fridge is 1.25 x larger (R8)
    """
    return 0.25


@component.add(
    name="Fridge capacity",
    units="pouch",
    subscripts=["Hub"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "fridge_cover": 1,
        "fridge_volume_per_unit": 1,
        "reference_kirana_demand": 1,
        "battery_capacity_gain": 1,
        "battery_fridge_share": 1,
    },
)
def fridge_capacity():
    """
    fridge space in the hub's shops
    """
    return (
        fridge_cover()
        * sum(
            reference_kirana_demand().rename({"Product": "Product!"})
            * fridge_volume_per_unit().rename({"Product": "Product!"}),
            dim=["Product!"],
        )
        * (1 + battery_capacity_gain() * battery_fridge_share())
    )


@component.add(
    name="Second drop share", units="dmnl", comp_type="Constant", comp_subtype="Normal"
)
def second_drop_share():
    """
    [plan] U5
    """
    return 0.45


@component.add(
    name="Normal late share", units="dmnl", comp_type="Constant", comp_subtype="Normal"
)
def normal_late_share():
    """
    [engine] U4
    """
    return 0.06


@component.add(
    name="Heat late share", units="dmnl", comp_type="Constant", comp_subtype="Normal"
)
def heat_late_share():
    """
    [engine] U4
    """
    return 0.1


@component.add(
    name="Lateness multiplier",
    units="dmnl",
    subscripts=["Hub"],
    comp_type="Constant",
    comp_subtype="Normal",
)
def lateness_multiplier():
    """
    [assumed] per hub, 1 until route data exist
    """
    return xr.DataArray(
        [1.0, 1.0, 1.0, 1.0, 1.0], {"Hub": _subscript_dict["Hub"]}, ["Hub"]
    )


@component.add(
    name="Late deliveries",
    units="dmnl",
    subscripts=["Hub"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "normal_late_share": 2,
        "heat_wave": 1,
        "heat_late_share": 1,
        "lateness_multiplier": 1,
    },
)
def late_deliveries():
    """
    share of routes missing 6 am (U4)
    """
    return (
        normal_late_share() + (heat_late_share() - normal_late_share()) * heat_wave()
    ) * lateness_multiplier()


@component.add(
    name="Normal cut chance", units="dmnl", comp_type="Constant", comp_subtype="Normal"
)
def normal_cut_chance():
    """
    [engine] G1
    """
    return 0.04


@component.add(
    name="Heat cut chance", units="dmnl", comp_type="Constant", comp_subtype="Normal"
)
def heat_cut_chance():
    """
    [engine] G1
    """
    return 0.35


@component.add(
    name="Ward weakness",
    units="dmnl",
    subscripts=["Hub"],
    comp_type="Constant",
    comp_subtype="Normal",
)
def ward_weakness():
    """
    [assumed stand-in] mean feeder weakness of the hub's 3 wards (MSEDCL data to replace it)
    """
    return xr.DataArray(
        [1.119, 1.143, 0.581, 1.255, 0.973], {"Hub": _subscript_dict["Hub"]}, ["Hub"]
    )


@component.add(
    name="Power cut share",
    units="dmnl",
    subscripts=["Hub"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "normal_cut_chance": 2,
        "heat_cut_chance": 1,
        "heat_wave": 1,
        "ward_weakness": 1,
    },
)
def power_cut_share():
    """
    G1: share of the hub's feeders cut today, bounded below 1
    """
    return (
        1
        - (
            1
            - (
                normal_cut_chance()
                + (heat_cut_chance() - normal_cut_chance()) * heat_wave()
            )
        )
        ** ward_weakness()
    )


@component.add(
    name="Normal cut hours", units="hour", comp_type="Constant", comp_subtype="Normal"
)
def normal_cut_hours():
    """
    [engine] uniform 1-3
    """
    return 2


@component.add(
    name="Heat cut hours", units="hour", comp_type="Constant", comp_subtype="Normal"
)
def heat_cut_hours():
    """
    [engine] uniform 2-8
    """
    return 5


@component.add(
    name="Heat hours beyond battery",
    units="hour",
    comp_type="Constant",
    comp_subtype="Normal",
)
def heat_hours_beyond_battery():
    """
    [derived] mean of max(0, h - 6) for h uniform 2-8 (battery covers 6 h)
    """
    return 0.333


@component.add(
    name="Unprotected kirana hours",
    units="hour",
    subscripts=["Hub"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "power_cut_share": 1,
        "heat_cut_hours": 1,
        "battery_fridge_share": 2,
        "normal_cut_hours": 2,
        "heat_wave": 2,
        "heat_hours_beyond_battery": 1,
    },
)
def unprotected_kirana_hours():
    """
    expected hours a shop's stock sits in a dead fridge (R10)
    """
    return power_cut_share() * (
        (normal_cut_hours() + (heat_cut_hours() - normal_cut_hours()) * heat_wave())
        * (1 - battery_fridge_share())
        + battery_fridge_share() * heat_wave() * heat_hours_beyond_battery()
    )


@component.add(
    name="Spoil per 4 hours",
    units="dmnl",
    subscripts=["Product"],
    comp_type="Constant",
    comp_subtype="Normal",
)
def spoil_per_4_hours():
    """
    [derived] engine outage ageing per 4 h over shelf life (curd 1.5/5; other unit-weighted 2/3, 1.2/7, 0.1/60)
    """
    return xr.DataArray(
        [0.3, 0.629], {"Product": _subscript_dict["Product"]}, ["Product"]
    )


@component.add(
    name="Four hours", units="hour", comp_type="Constant", comp_subtype="Normal"
)
def four_hours():
    return 4


@component.add(
    name="Morning share",
    units="dmnl",
    subscripts=["Product"],
    comp_type="Constant",
    comp_subtype="Normal",
)
def morning_share():
    """
    [engine] morning_share; other unit-weighted
    """
    return xr.DataArray(
        [0.35, 0.6], {"Product": _subscript_dict["Product"]}, ["Product"]
    )


@component.add(
    name="Kirana demand",
    units="units/Day",
    subscripts=["Hub", "Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "loyal_households": 1,
        "per_household_units": 1,
        "demand_multiplier": 1,
    },
)
def kirana_demand():
    """
    H0
    """
    return loyal_households() * per_household_units() * demand_multiplier()


@component.add(
    name="Kirana shelf stock",
    units="units",
    subscripts=["Hub", "Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "kirana_stock_age_1": 1,
        "kirana_stock_age_2": 1,
        "kirana_stock_age_3": 1,
        "kirana_stock_age_4": 1,
    },
)
def kirana_shelf_stock():
    """
    stock in kirana fridges at the start of the day, sum of the ageing chain
    """
    return (
        kirana_stock_age_1()
        + kirana_stock_age_2()
        + kirana_stock_age_3()
        + kirana_stock_age_4()
    )


@component.add(
    name="Dawn load",
    units="units/Day",
    subscripts=["Hub", "Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"kirana_shipments": 1, "second_drop_share": 1, "second_drop_on": 1},
)
def dawn_load():
    """
    U5
    """
    return kirana_shipments() * (1 - second_drop_share() * second_drop_on())


@component.add(
    name="After cut load",
    units="units/Day",
    subscripts=["Hub", "Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"kirana_shipments": 1, "second_drop_share": 1, "second_drop_on": 1},
)
def after_cut_load():
    """
    U5
    """
    return kirana_shipments() * second_drop_share() * second_drop_on()


@component.add(
    name="Free fridge room",
    units="pouch",
    subscripts=["Hub"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "fridge_capacity": 1,
        "kirana_shelf_stock": 1,
        "fridge_volume_per_unit": 1,
    },
)
def free_fridge_room():
    return np.maximum(
        0,
        fridge_capacity()
        - sum(
            kirana_shelf_stock().rename({"Product": "Product!"})
            * fridge_volume_per_unit().rename({"Product": "Product!"}),
            dim=["Product!"],
        ),
    )


@component.add(
    name="Dawn fit",
    units="dmnl",
    subscripts=["Hub"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "free_fridge_room": 1,
        "one_day": 1,
        "fridge_volume_per_unit": 1,
        "dawn_load": 1,
    },
)
def dawn_fit():
    """
    R1: share of the dawn load that fits
    """
    return np.minimum(
        1,
        free_fridge_room()
        / np.maximum(
            1,
            sum(
                dawn_load().rename({"Product": "Product!"})
                * fridge_volume_per_unit().rename({"Product": "Product!"}),
                dim=["Product!"],
            )
            * one_day(),
        ),
    )


@component.add(
    name="Dawn accepted",
    units="units/Day",
    subscripts=["Hub", "Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"dawn_load": 1, "dawn_fit": 1},
)
def dawn_accepted():
    """
    R1
    """
    return dawn_load() * dawn_fit()


@component.add(
    name="Kiranas in hub",
    units="dmnl",
    subscripts=["Hub"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"kiranas": 1, "hub_share": 1},
)
def kiranas_in_hub():
    """
    kirana actors in the hub (about 96)
    """
    return kiranas() * hub_share()


@component.add(
    name="Demand spread", units="dmnl", comp_type="Constant", comp_subtype="Normal"
)
def demand_spread():
    """
    [assumed] spread of one shop's daily demand around its mean, in Poisson standard deviations; calibrated so the file's fill matches the engine's mean
    """
    return 1


@component.add(
    name="Morning stock on shelf",
    units="units",
    subscripts=["Hub", "Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "kirana_shelf_stock": 1,
        "one_day": 1,
        "dawn_accepted": 1,
        "late_deliveries": 1,
    },
)
def morning_stock_on_shelf():
    """
    R3: expected stock for morning customers; a late van's load is not yet on the shelf
    """
    return kirana_shelf_stock() + dawn_accepted() * (1 - late_deliveries()) * one_day()


@component.add(
    name="Morning demand sd",
    units="units",
    subscripts=["Hub", "Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "demand_spread": 1,
        "kiranas_in_hub": 1,
        "one_day": 1,
        "one_unit": 1,
        "morning_share": 1,
        "kirana_demand": 1,
    },
)
def morning_demand_sd():
    """
    one shop's morning demand, Poisson standard deviation
    """
    return (
        demand_spread()
        * np.sqrt(
            morning_share()
            * kirana_demand().transpose("Product", "Hub")
            * one_day()
            / kiranas_in_hub()
            * one_unit()
        )
    ).transpose("Hub", "Product")


@component.add(
    name="Morning z on time",
    units="dmnl",
    subscripts=["Hub", "Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "kirana_shelf_stock": 1,
        "one_day": 2,
        "dawn_accepted": 1,
        "morning_share": 1,
        "kirana_demand": 1,
        "kiranas_in_hub": 1,
        "morning_demand_sd": 1,
    },
)
def morning_z_on_time():
    """
    a shop's morning stock over its mean demand, in standard deviations, when its van is on time
    """
    return (
        (
            kirana_shelf_stock()
            + dawn_accepted() * one_day()
            - (
                morning_share()
                * kirana_demand().transpose("Product", "Hub")
                * one_day()
            ).transpose("Hub", "Product")
        )
        / kiranas_in_hub()
        / np.maximum(0.01, morning_demand_sd())
    )


@component.add(
    name="Morning z late",
    units="dmnl",
    subscripts=["Hub", "Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "kirana_shelf_stock": 1,
        "one_day": 1,
        "morning_share": 1,
        "kirana_demand": 1,
        "kiranas_in_hub": 1,
        "morning_demand_sd": 1,
    },
)
def morning_z_late():
    """
    the same when its van is late
    """
    return (
        (
            kirana_shelf_stock()
            - (
                morning_share()
                * kirana_demand().transpose("Product", "Hub")
                * one_day()
            ).transpose("Hub", "Product")
        )
        / kiranas_in_hub()
        / np.maximum(0.01, morning_demand_sd())
    )


@component.add(
    name="Morning shortfall",
    units="units/Day",
    subscripts=["Hub", "Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "kiranas_in_hub": 1,
        "morning_demand_sd": 1,
        "morning_z_on_time": 3,
        "morning_z_late": 3,
        "late_deliveries": 2,
        "one_day": 1,
    },
)
def morning_shortfall():
    """
    expected unmet morning demand over the hub's shops, on-time and late shops apart: normal loss function, so the file stands for 96 separate shops rather than one big one
    """
    return (
        kiranas_in_hub()
        * morning_demand_sd()
        * (
            (1 - late_deliveries())
            * (
                np.exp(-morning_z_on_time() ** 2 / 2) / 2.5066
                - morning_z_on_time() / (1 + np.exp(1.702 * morning_z_on_time()))
            )
            + late_deliveries()
            * (
                np.exp(-morning_z_late() ** 2 / 2) / 2.5066
                - morning_z_late() / (1 + np.exp(1.702 * morning_z_late()))
            )
        )
        / one_day()
    )


@component.add(
    name="Morning kirana sales",
    units="units/Day",
    subscripts=["Hub", "Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "morning_stock_on_shelf": 1,
        "one_day": 1,
        "morning_shortfall": 1,
        "morning_share": 1,
        "kirana_demand": 1,
    },
)
def morning_kirana_sales():
    """
    R3, R4: morning customers
    """
    return np.maximum(
        0,
        np.minimum(
            morning_stock_on_shelf() / one_day(),
            (
                morning_share() * kirana_demand().transpose("Product", "Hub")
                - morning_shortfall().transpose("Product", "Hub")
            ).transpose("Hub", "Product"),
        ),
    )


@component.add(
    name="Stock after morning",
    units="units",
    subscripts=["Hub", "Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "kirana_shelf_stock": 1,
        "one_day": 1,
        "morning_kirana_sales": 1,
        "dawn_accepted": 1,
    },
)
def stock_after_morning():
    return kirana_shelf_stock() + (dawn_accepted() - morning_kirana_sales()) * one_day()


@component.add(
    name="Dead fridge souring",
    units="units/Day",
    subscripts=["Hub", "Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "stock_after_morning": 1,
        "spoil_per_4_hours": 1,
        "four_hours": 1,
        "unprotected_kirana_hours": 1,
        "one_day": 1,
    },
)
def dead_fridge_souring():
    """
    R10: stock lost in dead fridges at the midday cut
    """
    return (
        stock_after_morning()
        * np.minimum(
            1, spoil_per_4_hours() * unprotected_kirana_hours() / four_hours()
        ).transpose("Hub", "Product")
        / one_day()
    )


@component.add(
    name="After cut room",
    units="pouch",
    subscripts=["Hub"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "fridge_capacity": 1,
        "one_day": 1,
        "stock_after_morning": 1,
        "fridge_volume_per_unit": 1,
        "dead_fridge_souring": 1,
    },
)
def after_cut_room():
    """
    morning sales free space for the second drop (R7)
    """
    return np.maximum(
        0,
        fridge_capacity()
        - sum(
            (
                stock_after_morning().rename({"Product": "Product!"})
                - dead_fridge_souring().rename({"Product": "Product!"}) * one_day()
            )
            * fridge_volume_per_unit().rename({"Product": "Product!"}),
            dim=["Product!"],
        ),
    )


@component.add(
    name="After cut fit",
    units="dmnl",
    subscripts=["Hub"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "after_cut_room": 1,
        "one_day": 1,
        "after_cut_load": 1,
        "fridge_volume_per_unit": 1,
    },
)
def after_cut_fit():
    return np.minimum(
        1,
        after_cut_room()
        / np.maximum(
            1,
            sum(
                after_cut_load().rename({"Product": "Product!"})
                * fridge_volume_per_unit().rename({"Product": "Product!"}),
                dim=["Product!"],
            )
            * one_day(),
        ),
    )


@component.add(
    name="Kirana deliveries",
    units="units/Day",
    subscripts=["Hub", "Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"dawn_accepted": 1, "after_cut_load": 1, "after_cut_fit": 1},
)
def kirana_deliveries():
    """
    units taken into the shops (R1)
    """
    return dawn_accepted() + after_cut_load() * after_cut_fit()


@component.add(
    name="Refused deliveries",
    units="units/Day",
    subscripts=["Hub", "Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"kirana_shipments": 1, "kirana_deliveries": 1},
)
def refused_deliveries():
    """
    R1, U6, P5: refused units go back into plant stock the same day, so they never leave it here
    """
    return kirana_shipments() - kirana_deliveries()


@component.add(
    name="Afternoon stock on shelf",
    units="units",
    subscripts=["Hub", "Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "stock_after_morning": 1,
        "one_day": 1,
        "kirana_deliveries": 1,
        "dawn_accepted": 1,
        "dead_fridge_souring": 1,
    },
)
def afternoon_stock_on_shelf():
    """
    after the cut and the second drop
    """
    return np.maximum(
        0,
        stock_after_morning()
        + (kirana_deliveries() - dawn_accepted() - dead_fridge_souring()) * one_day(),
    )


@component.add(
    name="Afternoon demand sd",
    units="units",
    subscripts=["Hub", "Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "demand_spread": 1,
        "kiranas_in_hub": 1,
        "one_day": 1,
        "one_unit": 1,
        "morning_share": 1,
        "kirana_demand": 1,
    },
)
def afternoon_demand_sd():
    return (
        demand_spread()
        * np.sqrt(
            (1 - morning_share())
            * kirana_demand().transpose("Product", "Hub")
            * one_day()
            / kiranas_in_hub()
            * one_unit()
        )
    ).transpose("Hub", "Product")


@component.add(
    name="Afternoon z",
    units="dmnl",
    subscripts=["Hub", "Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "afternoon_stock_on_shelf": 1,
        "one_day": 1,
        "morning_share": 1,
        "kirana_demand": 1,
        "kiranas_in_hub": 1,
        "afternoon_demand_sd": 1,
    },
)
def afternoon_z():
    return (
        (
            afternoon_stock_on_shelf()
            - (
                (1 - morning_share())
                * kirana_demand().transpose("Product", "Hub")
                * one_day()
            ).transpose("Hub", "Product")
        )
        / kiranas_in_hub()
        / np.maximum(0.01, afternoon_demand_sd())
    )


@component.add(
    name="Afternoon shortfall",
    units="units/Day",
    subscripts=["Hub", "Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "kiranas_in_hub": 1,
        "afternoon_demand_sd": 1,
        "afternoon_z": 3,
        "one_day": 1,
    },
)
def afternoon_shortfall():
    return (
        kiranas_in_hub()
        * afternoon_demand_sd()
        * (
            np.exp(-afternoon_z() ** 2 / 2) / 2.5066
            - afternoon_z() / (1 + np.exp(1.702 * afternoon_z()))
        )
        / one_day()
    )


@component.add(
    name="Afternoon kirana sales",
    units="units/Day",
    subscripts=["Hub", "Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "afternoon_stock_on_shelf": 1,
        "one_day": 1,
        "afternoon_shortfall": 1,
        "morning_share": 1,
        "kirana_demand": 1,
    },
)
def afternoon_kirana_sales():
    return np.maximum(
        0,
        np.minimum(
            afternoon_stock_on_shelf() / one_day(),
            (
                (1 - morning_share()) * kirana_demand().transpose("Product", "Hub")
                - afternoon_shortfall().transpose("Product", "Hub")
            ).transpose("Hub", "Product"),
        ),
    )


@component.add(
    name="Kirana sales",
    units="units/Day",
    subscripts=["Hub", "Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"morning_kirana_sales": 1, "afternoon_kirana_sales": 1},
)
def kirana_sales():
    """
    R3
    """
    return morning_kirana_sales() + afternoon_kirana_sales()


@component.add(
    name="Kirana lost sales",
    units="units/Day",
    subscripts=["Hub", "Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"kirana_demand": 1, "kirana_sales": 1},
)
def kirana_lost_sales():
    """
    R4: counted once, here
    """
    return kirana_demand() - kirana_sales()


@component.add(
    name="Continues past age 2",
    units="dmnl",
    subscripts=["Product"],
    comp_type="Constant",
    comp_subtype="Normal",
)
def continues_past_age_2():
    """
    [engine] shelf life 5 for curd, 3 for pouch milk (other is milk-led)
    """
    return xr.DataArray(
        [1.0, 0.0], {"Product": _subscript_dict["Product"]}, ["Product"]
    )


@component.add(
    name="Shelf life",
    units="Day",
    subscripts=["Product"],
    comp_type="Constant",
    comp_subtype="Normal",
)
def shelf_life():
    """
    [engine] days from production
    """
    return xr.DataArray(
        [5.0, 3.0], {"Product": _subscript_dict["Product"]}, ["Product"]
    )


@component.add(
    name="Kirana sales age 4",
    units="units/Day",
    subscripts=["Hub", "Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"kirana_sales": 1, "one_day": 1, "kirana_stock_age_4": 1},
)
def kirana_sales_age_4():
    """
    oldest first
    """
    return np.minimum(kirana_sales(), kirana_stock_age_4() / one_day())


@component.add(
    name="Kirana sales age 3",
    units="units/Day",
    subscripts=["Hub", "Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "kirana_sales": 1,
        "kirana_sales_age_4": 1,
        "one_day": 1,
        "kirana_stock_age_3": 1,
    },
)
def kirana_sales_age_3():
    return np.minimum(
        kirana_sales() - kirana_sales_age_4(), kirana_stock_age_3() / one_day()
    )


@component.add(
    name="Kirana sales age 2",
    units="units/Day",
    subscripts=["Hub", "Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "kirana_sales": 1,
        "kirana_sales_age_4": 1,
        "kirana_sales_age_3": 1,
        "one_day": 1,
        "kirana_stock_age_2": 1,
    },
)
def kirana_sales_age_2():
    return np.minimum(
        kirana_sales() - kirana_sales_age_4() - kirana_sales_age_3(),
        kirana_stock_age_2() / one_day(),
    )


@component.add(
    name="Sales from age 1",
    units="units/Day",
    subscripts=["Hub", "Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "kirana_sales": 1,
        "kirana_sales_age_4": 1,
        "kirana_sales_age_3": 1,
        "kirana_sales_age_2": 1,
        "one_day": 1,
        "kirana_stock_age_1": 1,
    },
)
def sales_from_age_1():
    return np.minimum(
        kirana_sales()
        - kirana_sales_age_4()
        - kirana_sales_age_3()
        - kirana_sales_age_2(),
        kirana_stock_age_1() / one_day(),
    )


@component.add(
    name="Kirana sales age 1",
    units="units/Day",
    subscripts=["Hub", "Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "kirana_sales": 1,
        "kirana_sales_age_4": 1,
        "kirana_sales_age_3": 1,
        "kirana_sales_age_2": 1,
    },
)
def kirana_sales_age_1():
    """
    sales from yesterday's stock and today's delivery
    """
    return (
        kirana_sales()
        - kirana_sales_age_4()
        - kirana_sales_age_3()
        - kirana_sales_age_2()
    )


@component.add(
    name="Left new",
    units="units",
    subscripts=["Hub", "Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "kirana_deliveries": 1,
        "kirana_sales_age_1": 1,
        "sales_from_age_1": 1,
        "one_day": 1,
    },
)
def left_new():
    """
    today's delivery left at close
    """
    return (kirana_deliveries() - kirana_sales_age_1() + sales_from_age_1()) * one_day()


@component.add(
    name="Left age 1",
    units="units",
    subscripts=["Hub", "Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"kirana_stock_age_1": 1, "one_day": 1, "sales_from_age_1": 1},
)
def left_age_1():
    return kirana_stock_age_1() - sales_from_age_1() * one_day()


@component.add(
    name="Left age 2",
    units="units",
    subscripts=["Hub", "Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"kirana_stock_age_2": 1, "one_day": 1, "kirana_sales_age_2": 1},
)
def left_age_2():
    return kirana_stock_age_2() - kirana_sales_age_2() * one_day()


@component.add(
    name="Left age 3",
    units="units",
    subscripts=["Hub", "Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"kirana_stock_age_3": 1, "kirana_sales_age_3": 1, "one_day": 1},
)
def left_age_3():
    return kirana_stock_age_3() - kirana_sales_age_3() * one_day()


@component.add(
    name="Left age 4",
    units="units",
    subscripts=["Hub", "Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"kirana_stock_age_4": 1, "one_day": 1, "kirana_sales_age_4": 1},
)
def left_age_4():
    return kirana_stock_age_4() - kirana_sales_age_4() * one_day()


@component.add(
    name="Souring share",
    units="dmnl",
    subscripts=["Hub", "Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "dead_fridge_souring": 1,
        "one_day": 1,
        "left_new": 1,
        "left_age_3": 1,
        "left_age_1": 1,
        "left_age_4": 1,
        "left_age_2": 1,
    },
)
def souring_share():
    """
    souring spread over every age in proportion
    """
    return np.minimum(
        1,
        dead_fridge_souring()
        * one_day()
        / np.maximum(
            1, left_new() + left_age_1() + left_age_2() + left_age_3() + left_age_4()
        ),
    )


@component.add(
    name="Kirana waste age 1",
    units="units/Day",
    subscripts=["Hub", "Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"left_new": 1, "left_age_1": 1, "souring_share": 1, "one_day": 1},
)
def kirana_waste_age_1():
    return (left_new() + left_age_1()) * souring_share() / one_day()


@component.add(
    name="Kirana waste age 2",
    units="units/Day",
    subscripts=["Hub", "Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "left_age_2": 1,
        "continues_past_age_2": 1,
        "souring_share": 2,
        "one_day": 1,
    },
)
def kirana_waste_age_2():
    """
    soured, plus pouch milk expiring at close (R5)
    """
    return (
        left_age_2()
        * (souring_share() + (1 - souring_share()) * (1 - continues_past_age_2()))
        / one_day()
    )


@component.add(
    name="Kirana waste age 3",
    units="units/Day",
    subscripts=["Hub", "Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"left_age_3": 1, "souring_share": 1, "one_day": 1},
)
def kirana_waste_age_3():
    return left_age_3() * souring_share() / one_day()


@component.add(
    name="Kirana waste age 4",
    units="units/Day",
    subscripts=["Hub", "Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"left_age_4": 1, "one_day": 1},
)
def kirana_waste_age_4():
    """
    soured or expired at close (curd)
    """
    return left_age_4() / one_day()


@component.add(
    name="Ageing 1 to 2",
    units="units/Day",
    subscripts=["Hub", "Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"left_age_1": 1, "souring_share": 1, "one_day": 1},
)
def ageing_1_to_2():
    return left_age_1() * (1 - souring_share()) / one_day()


@component.add(
    name="Ageing 2 to 3",
    units="units/Day",
    subscripts=["Hub", "Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "left_age_2": 1,
        "souring_share": 1,
        "continues_past_age_2": 1,
        "one_day": 1,
    },
)
def ageing_2_to_3():
    return left_age_2() * (1 - souring_share()) * continues_past_age_2() / one_day()


@component.add(
    name="Ageing 3 to 4",
    units="units/Day",
    subscripts=["Hub", "Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"left_age_3": 1, "souring_share": 1, "one_day": 1},
)
def ageing_3_to_4():
    return left_age_3() * (1 - souring_share()) / one_day()


@component.add(
    name="Initial age 1 stock",
    units="units",
    subscripts=["Product"],
    comp_type="Constant",
    comp_subtype="Normal",
)
def initial_age_1_stock():
    """
    [assumed] near the steady state, split by hub share
    """
    return xr.DataArray(
        [1800.0, 12000.0], {"Product": _subscript_dict["Product"]}, ["Product"]
    )


@component.add(
    name="Kirana stock age 1",
    units="units",
    subscripts=["Hub", "Product"],
    comp_type="Stateful",
    comp_subtype="Integ",
    depends_on={"_integ_kirana_stock_age_1": 1},
    other_deps={
        "_integ_kirana_stock_age_1": {
            "initial": {"initial_age_1_stock": 1, "hub_share": 1},
            "step": {
                "kirana_deliveries": 1,
                "kirana_sales_age_1": 1,
                "kirana_waste_age_1": 1,
                "ageing_1_to_2": 1,
            },
        }
    },
)
def kirana_stock_age_1():
    """
    units delivered yesterday (ageing chain stage 1)
    """
    return _integ_kirana_stock_age_1()


_integ_kirana_stock_age_1 = Integ(
    lambda: kirana_deliveries()
    - kirana_sales_age_1()
    - kirana_waste_age_1()
    - ageing_1_to_2(),
    lambda: (initial_age_1_stock() * hub_share()).transpose("Hub", "Product"),
    "_integ_kirana_stock_age_1",
)


@component.add(
    name="Kirana stock age 2",
    units="units",
    subscripts=["Hub", "Product"],
    comp_type="Stateful",
    comp_subtype="Integ",
    depends_on={"_integ_kirana_stock_age_2": 1},
    other_deps={
        "_integ_kirana_stock_age_2": {
            "initial": {},
            "step": {
                "ageing_1_to_2": 1,
                "kirana_sales_age_2": 1,
                "kirana_waste_age_2": 1,
                "ageing_2_to_3": 1,
            },
        }
    },
)
def kirana_stock_age_2():
    """
    stage 2 (last selling day for pouch milk)
    """
    return _integ_kirana_stock_age_2()


_integ_kirana_stock_age_2 = Integ(
    lambda: ageing_1_to_2()
    - kirana_sales_age_2()
    - kirana_waste_age_2()
    - ageing_2_to_3(),
    lambda: xr.DataArray(
        0,
        {"Hub": _subscript_dict["Hub"], "Product": _subscript_dict["Product"]},
        ["Hub", "Product"],
    ),
    "_integ_kirana_stock_age_2",
)


@component.add(
    name="Kirana stock age 3",
    units="units",
    subscripts=["Hub", "Product"],
    comp_type="Stateful",
    comp_subtype="Integ",
    depends_on={"_integ_kirana_stock_age_3": 1},
    other_deps={
        "_integ_kirana_stock_age_3": {
            "initial": {},
            "step": {
                "ageing_2_to_3": 1,
                "kirana_sales_age_3": 1,
                "kirana_waste_age_3": 1,
                "ageing_3_to_4": 1,
            },
        }
    },
)
def kirana_stock_age_3():
    """
    stage 3 (curd only)
    """
    return _integ_kirana_stock_age_3()


_integ_kirana_stock_age_3 = Integ(
    lambda: ageing_2_to_3()
    - kirana_sales_age_3()
    - kirana_waste_age_3()
    - ageing_3_to_4(),
    lambda: xr.DataArray(
        0,
        {"Hub": _subscript_dict["Hub"], "Product": _subscript_dict["Product"]},
        ["Hub", "Product"],
    ),
    "_integ_kirana_stock_age_3",
)


@component.add(
    name="Kirana stock age 4",
    units="units",
    subscripts=["Hub", "Product"],
    comp_type="Stateful",
    comp_subtype="Integ",
    depends_on={"_integ_kirana_stock_age_4": 1},
    other_deps={
        "_integ_kirana_stock_age_4": {
            "initial": {},
            "step": {
                "ageing_3_to_4": 1,
                "kirana_sales_age_4": 1,
                "kirana_waste_age_4": 1,
            },
        }
    },
)
def kirana_stock_age_4():
    """
    stage 4, last selling day for curd
    """
    return _integ_kirana_stock_age_4()


_integ_kirana_stock_age_4 = Integ(
    lambda: ageing_3_to_4() - kirana_sales_age_4() - kirana_waste_age_4(),
    lambda: xr.DataArray(
        0,
        {"Hub": _subscript_dict["Hub"], "Product": _subscript_dict["Product"]},
        ["Hub", "Product"],
    ),
    "_integ_kirana_stock_age_4",
)


@component.add(
    name="Kirana waste",
    units="units/Day",
    subscripts=["Hub", "Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "kirana_waste_age_1": 1,
        "kirana_waste_age_2": 1,
        "kirana_waste_age_3": 1,
        "kirana_waste_age_4": 1,
    },
)
def kirana_waste():
    """
    soured plus expired
    """
    return (
        kirana_waste_age_1()
        + kirana_waste_age_2()
        + kirana_waste_age_3()
        + kirana_waste_age_4()
    )


@component.add(
    name="Kirana expired",
    units="units/Day",
    subscripts=["Hub", "Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "left_age_2": 1,
        "souring_share": 2,
        "continues_past_age_2": 1,
        "one_day": 2,
        "left_age_4": 1,
    },
)
def kirana_expired():
    """
    expired at close; returned to the brand when the returns policy is on (R9)
    """
    return (
        left_age_2() * (1 - souring_share()) * (1 - continues_past_age_2()) / one_day()
        + left_age_4() * (1 - souring_share()) / one_day()
    )


@component.add(
    name="Kirana stock at close",
    units="units",
    subscripts=["Hub", "Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "left_new": 1,
        "left_age_1": 1,
        "continues_past_age_2": 1,
        "left_age_2": 1,
        "left_age_3": 1,
        "souring_share": 1,
    },
)
def kirana_stock_at_close():
    """
    stock on hand when orders are set (R7); a delivery lands before the next order, so this is the inventory position
    """
    return (
        left_new() + left_age_1() + left_age_2() * continues_past_age_2() + left_age_3()
    ) * (1 - souring_share())


@component.add(
    name="Lost weight", units="dmnl", comp_type="Constant", comp_subtype="Normal"
)
def lost_weight():
    """
    [engine] seen = sales + 0.5 x lost
    """
    return 0.5


@component.add(
    name="Memory time", units="Day", comp_type="Constant", comp_subtype="Normal"
)
def memory_time():
    """
    [engine] memory weight 0.8 a day
    """
    return 5


@component.add(
    name="Cover days",
    units="Day",
    subscripts=["Product"],
    comp_type="Constant",
    comp_subtype="Normal",
)
def cover_days():
    """
    [engine] cover_days; other unit-weighted (1, 1.3, 3)
    """
    return xr.DataArray(
        [1.0, 1.063], {"Product": _subscript_dict["Product"]}, ["Product"]
    )


@component.add(
    name="Buffer sd", units="dmnl", comp_type="Constant", comp_subtype="Normal"
)
def buffer_sd():
    """
    [engine] safety term sqrt(f x cover) per shop
    """
    return 1


@component.add(
    name="One unit", units="units", comp_type="Constant", comp_subtype="Normal"
)
def one_unit():
    """
    makes the square-root buffer dimensionally consistent
    """
    return 1


@component.add(
    name="Kirana seen demand",
    units="units/Day",
    subscripts=["Hub", "Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"kirana_sales": 1, "kirana_lost_sales": 1, "lost_weight": 1},
)
def kirana_seen_demand():
    """
    R7
    """
    return kirana_sales() + lost_weight() * kirana_lost_sales()


@component.add(
    name="Kirana sales memory",
    units="units/Day",
    subscripts=["Hub", "Product"],
    comp_type="Stateful",
    comp_subtype="Smooth",
    depends_on={"_smooth_kirana_sales_memory": 1},
    other_deps={
        "_smooth_kirana_sales_memory": {
            "initial": {"reference_kirana_demand": 1},
            "step": {"kirana_seen_demand": 1, "memory_time": 1},
        }
    },
)
def kirana_sales_memory():
    """
    R7
    """
    return _smooth_kirana_sales_memory()


_smooth_kirana_sales_memory = Smooth(
    lambda: kirana_seen_demand(),
    lambda: xr.DataArray(
        memory_time(),
        {"Hub": _subscript_dict["Hub"], "Product": _subscript_dict["Product"]},
        ["Hub", "Product"],
    ),
    lambda: reference_kirana_demand(),
    lambda: 1,
    "_smooth_kirana_sales_memory",
)


@component.add(
    name="Kirana forecast",
    units="units/Day",
    subscripts=["Hub", "Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"kirana_seen_demand": 1, "kirana_sales_memory": 1},
)
def kirana_forecast():
    """
    R7: f = 0.5 seen + 0.5 memory
    """
    return 0.5 * kirana_seen_demand() + 0.5 * kirana_sales_memory()


@component.add(
    name="Kirana target stock",
    units="units",
    subscripts=["Hub", "Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "caution": 1,
        "kirana_forecast": 2,
        "cover_days": 2,
        "kiranas": 1,
        "buffer_sd": 1,
        "one_unit": 1,
        "hub_share": 1,
    },
)
def kirana_target_stock():
    """
    R7 summed over the hub's shops
    """
    return caution() * kirana_forecast() * cover_days() + buffer_sd() * np.sqrt(
        kiranas() * hub_share() * kirana_forecast() * cover_days() * one_unit()
    )


@component.add(
    name="Kirana order wanted",
    units="units/Day",
    subscripts=["Hub", "Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"kirana_target_stock": 1, "kirana_stock_at_close": 1, "one_day": 1},
)
def kirana_order_wanted():
    return np.maximum(0, kirana_target_stock() - kirana_stock_at_close()) / one_day()


@component.add(
    name="Free room for orders",
    units="pouch",
    subscripts=["Hub"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "fridge_capacity": 1,
        "fridge_volume_per_unit": 2,
        "kirana_stock_at_close": 1,
        "one_day": 1,
        "morning_kirana_sales": 1,
        "second_drop_on": 1,
    },
)
def free_room_for_orders():
    """
    R7: morning sales count as freed space when a second drop is due
    """
    return (
        np.maximum(
            0,
            fridge_capacity()
            - sum(
                kirana_stock_at_close().rename({"Product": "Product!"})
                * fridge_volume_per_unit().rename({"Product": "Product!"}),
                dim=["Product!"],
            ),
        )
        + second_drop_on()
        * sum(
            morning_kirana_sales().rename({"Product": "Product!"})
            * fridge_volume_per_unit().rename({"Product": "Product!"}),
            dim=["Product!"],
        )
        * one_day()
    )


@component.add(
    name="Order volume wanted",
    units="pouch",
    subscripts=["Hub"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"kirana_order_wanted": 1, "fridge_volume_per_unit": 1, "one_day": 1},
)
def order_volume_wanted():
    return (
        sum(
            kirana_order_wanted().rename({"Product": "Product!"})
            * fridge_volume_per_unit().rename({"Product": "Product!"}),
            dim=["Product!"],
        )
        * one_day()
    )


@component.add(
    name="Fridge cap sharpness",
    units="dmnl",
    comp_type="Constant",
    comp_subtype="Normal",
)
def fridge_cap_sharpness():
    """
    [assumed] smooth minimum for the spread of shop fridge sizes (lognormal 0.25)
    """
    return 8


@component.add(
    name="Fridge order cap",
    units="dmnl",
    subscripts=["Hub"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "order_volume_wanted": 1,
        "free_room_for_orders": 1,
        "fridge_cap_sharpness": 2,
    },
)
def fridge_order_cap():
    """
    orders capped by free fridge volume
    """
    return 1 / (
        1
        + (order_volume_wanted() / np.maximum(1, free_room_for_orders()))
        ** fridge_cap_sharpness()
    ) ** (1 / fridge_cap_sharpness())


@component.add(
    name="Kirana orders",
    units="units/Day",
    subscripts=["Hub", "Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"kirana_order_wanted": 1, "fridge_order_cap": 1},
)
def kirana_orders():
    """
    R7
    """
    return kirana_order_wanted() * fridge_order_cap()


@component.add(
    name="Hub orders to plant",
    units="units/Day",
    subscripts=["Hub", "Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"kirana_orders": 1},
)
def hub_orders_to_plant():
    """
    U1: the hub sums its shops' orders
    """
    return kirana_orders()


@component.add(
    name="Base caution", units="dmnl", comp_type="Constant", comp_subtype="Normal"
)
def base_caution():
    """
    [plan] c0 = 1.2 (engine 1.05-1.35 per shop)
    """
    return 1.2


@component.add(
    name="Returns policy", units="dmnl", comp_type="Constant", comp_subtype="Normal"
)
def returns_policy():
    """
    WHAT-IF (B5): 1 = brand takes back expired kirana stock
    """
    return 0


@component.add(
    name="Returns caution bonus",
    units="dmnl",
    comp_type="Constant",
    comp_subtype="Normal",
)
def returns_caution_bonus():
    """
    [engine]
    """
    return 0.15


@component.add(
    name="Late raise", units="dmnl", comp_type="Constant", comp_subtype="Normal"
)
def late_raise():
    """
    [engine] R2: +0.15 @0.6
    """
    return 0.09


@component.add(
    name="Rationing raise", units="dmnl", comp_type="Constant", comp_subtype="Normal"
)
def rationing_raise():
    """
    [assumed] R11: +0.15 @0.3
    """
    return 0.045


@component.add(
    name="Waste cut", units="dmnl", comp_type="Constant", comp_subtype="Normal"
)
def waste_cut():
    """
    [engine] R6: -0.05 @0.5
    """
    return 0.025


@component.add(
    name="Heavy waste share", units="dmnl", comp_type="Constant", comp_subtype="Normal"
)
def heavy_waste_share():
    """
    [engine] R6
    """
    return 0.1


@component.add(
    name="Caution decay", units="1/Day", comp_type="Constant", comp_subtype="Normal"
)
def caution_decay():
    """
    [engine] R5: k = base + 0.9 (k - base)
    """
    return 0.1


@component.add(
    name="Hub waste share",
    units="dmnl",
    subscripts=["Hub"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "kirana_waste": 1,
        "one_day": 1,
        "kirana_shelf_stock": 1,
        "kirana_deliveries": 1,
    },
)
def hub_waste_share():
    """
    waste over units held
    """
    return sum(
        kirana_waste().rename({"Product": "Product!"}), dim=["Product!"]
    ) / np.maximum(
        1,
        sum(
            kirana_shelf_stock().rename({"Product": "Product!"}) / one_day()
            + kirana_deliveries().rename({"Product": "Product!"}),
            dim=["Product!"],
        ),
    )


@component.add(
    name="Caution raise",
    units="1/Day",
    subscripts=["Hub"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "late_deliveries": 1,
        "late_raise": 1,
        "hub_failed": 1,
        "rationing_raise": 1,
        "hub_fill_share": 1,
        "one_day": 1,
    },
)
def caution_raise():
    """
    R2 late vans and R11 padding after rationing (expected values)
    """
    return (
        late_deliveries() * late_raise()
        + rationing_raise()
        * if_then_else(
            hub_fill_share() < 0.999,
            lambda: xr.DataArray(1, {"Hub": _subscript_dict["Hub"]}, ["Hub"]),
            lambda: xr.DataArray(0, {"Hub": _subscript_dict["Hub"]}, ["Hub"]),
        )
        * (1 - hub_failed())
    ) / one_day()


@component.add(
    name="Caution cut",
    units="1/Day",
    subscripts=["Hub"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "waste_cut": 1,
        "hub_waste_share": 1,
        "heavy_waste_share": 1,
        "one_day": 1,
    },
)
def caution_cut():
    """
    R6
    """
    return (
        waste_cut() * np.minimum(1, hub_waste_share() / heavy_waste_share()) / one_day()
    )


@component.add(
    name="Caution drift",
    units="1/Day",
    subscripts=["Hub"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "caution": 1,
        "base_caution": 1,
        "returns_caution_bonus": 1,
        "returns_policy": 1,
        "caution_decay": 1,
    },
)
def caution_drift():
    """
    R5
    """
    return (
        caution() - base_caution() - returns_caution_bonus() * returns_policy()
    ) * caution_decay()


@component.add(
    name="Caution",
    units="dmnl",
    subscripts=["Hub"],
    comp_type="Stateful",
    comp_subtype="Integ",
    depends_on={"_integ_caution": 1},
    other_deps={
        "_integ_caution": {
            "initial": {"base_caution": 1},
            "step": {"caution_raise": 1, "caution_cut": 1, "caution_drift": 1},
        }
    },
)
def caution():
    """
    shopkeeper over-order factor k
    """
    return _integ_caution()


_integ_caution = Integ(
    lambda: caution_raise() - caution_cut() - caution_drift(),
    lambda: xr.DataArray(base_caution(), {"Hub": _subscript_dict["Hub"]}, ["Hub"]),
    "_integ_caution",
)


@component.add(
    name="Hub kirana fill",
    units="dmnl",
    subscripts=["Hub"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"kirana_sales": 1, "kirana_demand": 1},
)
def hub_kirana_fill():
    """
    H4
    """
    return sum(
        kirana_sales().rename({"Product": "Product!"}), dim=["Product!"]
    ) / np.maximum(
        1, sum(kirana_demand().rename({"Product": "Product!"}), dim=["Product!"])
    )


@component.add(
    name="Reference app demand",
    units="units/Day",
    subscripts=["Hub", "Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"native_app_households": 1, "per_household_units": 1},
)
def reference_app_demand():
    return native_app_households() * per_household_units()


@component.add(
    name="Spill share", units="dmnl", comp_type="Constant", comp_subtype="Normal"
)
def spill_share():
    """
    [plan] R4: a kirana customer who finds nothing tries the app @0.3
    """
    return 0.3


@component.add(
    name="Dark store room", units="Day", comp_type="Constant", comp_subtype="Normal"
)
def dark_store_room():
    """
    [engine] store room 0.9 day
    """
    return 0.9


@component.add(
    name="Dark store cover", units="Day", comp_type="Constant", comp_subtype="Normal"
)
def dark_store_cover():
    """
    [engine] Q4
    """
    return 1.3


@component.add(
    name="Dark store smoothing time",
    units="Day",
    comp_type="Constant",
    comp_subtype="Normal",
)
def dark_store_smoothing_time():
    """
    [engine] weight 0.5
    """
    return 2


@component.add(
    name="Heat hours beyond backup",
    units="hour",
    comp_type="Constant",
    comp_subtype="Normal",
)
def heat_hours_beyond_backup():
    """
    [derived] mean of max(0, h - 4) for h uniform 2-8 (4 h backup, Q5)
    """
    return 1.333


@component.add(
    name="App demand",
    units="units/Day",
    subscripts=["Hub", "Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"app_households": 1, "per_household_units": 1, "demand_multiplier": 1},
)
def app_demand():
    """
    H0
    """
    return app_households() * per_household_units() * demand_multiplier()


@component.add(
    name="Dark store demand",
    units="units/Day",
    subscripts=["Hub", "Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"app_demand": 1, "kirana_lost_sales": 1, "spill_share": 1},
)
def dark_store_demand():
    """
    Q2: app customers plus kirana spill in the same hub
    """
    return app_demand() + spill_share() * kirana_lost_sales()


@component.add(
    name="Dark store drop room",
    units="units/Day",
    subscripts=["Hub", "Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "dark_store_room": 2,
        "reference_app_demand": 2,
        "dark_store_stock": 1,
        "one_day": 2,
        "morning_share": 1,
        "dark_store_demand": 1,
    },
)
def dark_store_drop_room():
    """
    P4: dawn and after-cut drops sized to free space
    """
    return (
        np.maximum(0, dark_store_room() * reference_app_demand() - dark_store_stock())
        + np.minimum(
            dark_store_room() * reference_app_demand(),
            (
                morning_share()
                * dark_store_demand().transpose("Product", "Hub")
                * one_day()
            ).transpose("Hub", "Product"),
        )
    ) / one_day()


@component.add(
    name="Dark store deliveries",
    units="units/Day",
    subscripts=["Hub", "Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "dark_store_request": 1,
        "dark_store_fill_rate": 1,
        "dark_store_drop_room": 1,
    },
)
def dark_store_deliveries():
    """
    Q1: what does not fit never leaves the plant
    """
    return np.minimum(
        dark_store_request() * dark_store_fill_rate(), dark_store_drop_room()
    )


@component.add(
    name="Dark store sales",
    units="units/Day",
    subscripts=["Hub", "Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "dark_store_demand": 1,
        "one_day": 2,
        "dark_store_stock": 1,
        "dark_store_deliveries": 1,
    },
)
def dark_store_sales():
    """
    Q2
    """
    return np.minimum(
        dark_store_demand(),
        (dark_store_stock() + dark_store_deliveries() * one_day()) / one_day(),
    )


@component.add(
    name="Dark store lost sales",
    units="units/Day",
    subscripts=["Hub", "Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"dark_store_demand": 1, "dark_store_sales": 1},
)
def dark_store_lost_sales():
    return dark_store_demand() - dark_store_sales()


@component.add(
    name="Dark store left",
    units="units",
    subscripts=["Hub", "Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "dark_store_stock": 1,
        "one_day": 1,
        "dark_store_sales": 1,
        "dark_store_deliveries": 1,
    },
)
def dark_store_left():
    return (
        dark_store_stock() + (dark_store_deliveries() - dark_store_sales()) * one_day()
    )


@component.add(
    name="Expiry exponent", units="dmnl", comp_type="Constant", comp_subtype="Normal"
)
def expiry_exponent():
    """
    [assumed] fitted form of expiry for aggregate stocks without an ageing chain
    """
    return 3


@component.add(
    name="Dark store waste",
    units="units/Day",
    subscripts=["Hub", "Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "dark_store_left": 2,
        "heat_wave": 1,
        "one_day": 3,
        "spoil_per_4_hours": 1,
        "heat_hours_beyond_backup": 1,
        "expiry_exponent": 1,
        "reference_app_demand": 1,
        "four_hours": 1,
        "power_cut_share": 1,
        "shelf_life": 2,
    },
)
def dark_store_waste():
    """
    Q3 expiry plus Q5 cuts beyond the 4 h backup
    """
    return (
        dark_store_left()
        * np.minimum(
            1,
            spoil_per_4_hours()
            * power_cut_share()
            * heat_wave()
            * heat_hours_beyond_backup()
            / four_hours()
            + (
                np.minimum(
                    1,
                    (
                        dark_store_left()
                        / (
                            shelf_life()
                            * reference_app_demand().transpose("Product", "Hub")
                            * one_day()
                        ).transpose("Hub", "Product")
                    )
                    ** expiry_exponent(),
                )
                / shelf_life()
                * one_day()
            ).transpose("Product", "Hub"),
        ).transpose("Hub", "Product")
        / one_day()
    )


@component.add(
    name="Dark store stock",
    units="units",
    subscripts=["Hub", "Product"],
    comp_type="Stateful",
    comp_subtype="Integ",
    depends_on={"_integ_dark_store_stock": 1},
    other_deps={
        "_integ_dark_store_stock": {
            "initial": {"reference_app_demand": 1, "one_day": 1},
            "step": {
                "dark_store_deliveries": 1,
                "dark_store_sales": 1,
                "dark_store_waste": 1,
            },
        }
    },
)
def dark_store_stock():
    """
    6 dark-store actors per hub
    """
    return _integ_dark_store_stock()


_integ_dark_store_stock = Integ(
    lambda: dark_store_deliveries() - dark_store_sales() - dark_store_waste(),
    lambda: 0.5 * reference_app_demand() * one_day(),
    "_integ_dark_store_stock",
)


@component.add(
    name="Dark store smoothed demand",
    units="units/Day",
    subscripts=["Hub", "Product"],
    comp_type="Stateful",
    comp_subtype="Smooth",
    depends_on={"_smooth_dark_store_smoothed_demand": 1},
    other_deps={
        "_smooth_dark_store_smoothed_demand": {
            "initial": {"reference_app_demand": 1},
            "step": {"dark_store_demand": 1, "dark_store_smoothing_time": 1},
        }
    },
)
def dark_store_smoothed_demand():
    """
    Q4 sees true demand
    """
    return _smooth_dark_store_smoothed_demand()


_smooth_dark_store_smoothed_demand = Smooth(
    lambda: dark_store_demand(),
    lambda: xr.DataArray(
        dark_store_smoothing_time(),
        {"Hub": _subscript_dict["Hub"], "Product": _subscript_dict["Product"]},
        ["Hub", "Product"],
    ),
    lambda: reference_app_demand(),
    lambda: 1,
    "_smooth_dark_store_smoothed_demand",
)


@component.add(
    name="Dark store orders",
    units="units/Day",
    subscripts=["Hub", "Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "dark_store_cover": 1,
        "dark_store_smoothed_demand": 1,
        "one_day": 2,
        "dark_store_left": 1,
        "dark_store_waste": 1,
    },
)
def dark_store_orders():
    """
    Q4
    """
    return (
        np.maximum(
            0,
            dark_store_cover() * dark_store_smoothed_demand()
            - (dark_store_left() - dark_store_waste() * one_day()),
        )
        / one_day()
    )


@component.add(
    name="Reference modern trade demand",
    units="units/Day",
    subscripts=["Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"supermarket_households": 1, "per_household_units": 1},
)
def reference_modern_trade_demand():
    return supermarket_households() * per_household_units()


@component.add(
    name="Modern trade demand",
    units="units/Day",
    subscripts=["Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"reference_modern_trade_demand": 1, "demand_multiplier": 1},
)
def modern_trade_demand():
    """
    H0
    """
    return reference_modern_trade_demand() * demand_multiplier()


@component.add(
    name="Modern trade deliveries",
    units="units/Day",
    subscripts=["Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"modern_trade_request": 1, "modern_trade_fill_rate": 1},
)
def modern_trade_deliveries():
    """
    M1
    """
    return modern_trade_request() * modern_trade_fill_rate()


@component.add(
    name="Shelf release", units="dmnl", comp_type="Constant", comp_subtype="Normal"
)
def shelf_release():
    """
    [engine] M2: share of warehouse stock moved to shelves each day
    """
    return 0.85


@component.add(
    name="Modern trade sales",
    units="units/Day",
    subscripts=["Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "modern_trade_demand": 1,
        "one_day": 2,
        "modern_trade_stock": 1,
        "modern_trade_deliveries": 1,
        "shelf_release": 1,
    },
)
def modern_trade_sales():
    """
    M3
    """
    return np.minimum(
        modern_trade_demand(),
        (modern_trade_stock() + modern_trade_deliveries() * one_day())
        * shelf_release()
        / one_day(),
    )


@component.add(
    name="Modern trade lost sales",
    units="units/Day",
    subscripts=["Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"modern_trade_demand": 1, "modern_trade_sales": 1},
)
def modern_trade_lost_sales():
    return modern_trade_demand() - modern_trade_sales()


@component.add(
    name="Modern trade left",
    units="units",
    subscripts=["Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "modern_trade_stock": 1,
        "one_day": 1,
        "modern_trade_deliveries": 1,
        "modern_trade_sales": 1,
    },
)
def modern_trade_left():
    return (
        modern_trade_stock()
        + (modern_trade_deliveries() - modern_trade_sales()) * one_day()
    )


@component.add(
    name="Modern trade waste",
    units="units/Day",
    subscripts=["Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "modern_trade_left": 2,
        "one_day": 1,
        "reference_modern_trade_demand": 1,
        "shelf_life": 2,
        "expiry_exponent": 1,
    },
)
def modern_trade_waste():
    """
    M4: returned to the brand and credited
    """
    return (
        modern_trade_left()
        * np.minimum(
            1,
            (
                modern_trade_left()
                / (shelf_life() * reference_modern_trade_demand() * one_day())
            )
            ** expiry_exponent(),
        )
        / shelf_life()
    )


@component.add(
    name="Modern trade stock",
    units="units",
    subscripts=["Product"],
    comp_type="Stateful",
    comp_subtype="Integ",
    depends_on={"_integ_modern_trade_stock": 1},
    other_deps={
        "_integ_modern_trade_stock": {
            "initial": {"reference_modern_trade_demand": 1, "one_day": 1},
            "step": {
                "modern_trade_deliveries": 1,
                "modern_trade_sales": 1,
                "modern_trade_waste": 1,
            },
        }
    },
)
def modern_trade_stock():
    """
    warehouse plus 4 supermarket actors
    """
    return _integ_modern_trade_stock()


_integ_modern_trade_stock = Integ(
    lambda: modern_trade_deliveries() - modern_trade_sales() - modern_trade_waste(),
    lambda: reference_modern_trade_demand() * one_day(),
    "_integ_modern_trade_stock",
)


@component.add(
    name="Modern trade smoothing time",
    units="Day",
    comp_type="Constant",
    comp_subtype="Normal",
)
def modern_trade_smoothing_time():
    """
    [engine] weight 0.3
    """
    return 3.33


@component.add(
    name="Modern trade cover", units="Day", comp_type="Constant", comp_subtype="Normal"
)
def modern_trade_cover():
    """
    [engine] M5
    """
    return 1.3


@component.add(
    name="Modern trade smoothed sales",
    units="units/Day",
    subscripts=["Product"],
    comp_type="Stateful",
    comp_subtype="Smooth",
    depends_on={"_smooth_modern_trade_smoothed_sales": 1},
    other_deps={
        "_smooth_modern_trade_smoothed_sales": {
            "initial": {"reference_modern_trade_demand": 1},
            "step": {
                "modern_trade_sales": 1,
                "modern_trade_lost_sales": 1,
                "modern_trade_smoothing_time": 1,
            },
        }
    },
)
def modern_trade_smoothed_sales():
    """
    M5 sees sales and 80% of lost
    """
    return _smooth_modern_trade_smoothed_sales()


_smooth_modern_trade_smoothed_sales = Smooth(
    lambda: modern_trade_sales() + 0.8 * modern_trade_lost_sales(),
    lambda: xr.DataArray(
        modern_trade_smoothing_time(),
        {"Product": _subscript_dict["Product"]},
        ["Product"],
    ),
    lambda: reference_modern_trade_demand(),
    lambda: 1,
    "_smooth_modern_trade_smoothed_sales",
)


@component.add(
    name="Modern trade orders",
    units="units/Day",
    subscripts=["Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "modern_trade_cover": 1,
        "modern_trade_smoothed_sales": 1,
        "one_day": 2,
        "modern_trade_waste": 1,
        "modern_trade_left": 1,
    },
)
def modern_trade_orders():
    """
    M5
    """
    return (
        np.maximum(
            0,
            modern_trade_cover() * modern_trade_smoothed_sales()
            - (modern_trade_left() - modern_trade_waste() * one_day()),
        )
        / one_day()
    )


@component.add(
    name="Units per visit",
    units="units/household",
    comp_type="Constant",
    comp_subtype="Normal",
)
def units_per_visit():
    """
    [plan] H1: a disappointed visit is 1.1 units
    """
    return 1.1


@component.add(
    name="To app chance", units="dmnl", comp_type="Constant", comp_subtype="Normal"
)
def to_app_chance():
    """
    [engine] H2
    """
    return 0.004


@component.add(
    name="To rival chance", units="dmnl", comp_type="Constant", comp_subtype="Normal"
)
def to_rival_chance():
    """
    [plan] H2
    """
    return 0.003


@component.add(
    name="App return chance", units="dmnl", comp_type="Constant", comp_subtype="Normal"
)
def app_return_chance():
    """
    [assumed] H3: leaving is faster than coming back
    """
    return 0.002


@component.add(
    name="Winback rate", units="1/Day", comp_type="Constant", comp_subtype="Normal"
)
def winback_rate():
    """
    [engine] H4
    """
    return 0.004


@component.add(
    name="Winback fill", units="dmnl", comp_type="Constant", comp_subtype="Normal"
)
def winback_fill():
    """
    [engine] H4 midpoint
    """
    return 0.97


@component.add(
    name="Winback width", units="dmnl", comp_type="Constant", comp_subtype="Normal"
)
def winback_width():
    """
    [assumed] H4 smooth step
    """
    return 0.01


@component.add(
    name="Rival return rate", units="1/Day", comp_type="Constant", comp_subtype="Normal"
)
def rival_return_rate():
    """
    [assumed] H5
    """
    return 0.001


@component.add(
    name="Kirana disappointed visits",
    units="household/Day",
    subscripts=["Hub"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"kirana_lost_sales": 1, "units_per_visit": 1},
)
def kirana_disappointed_visits():
    """
    H1
    """
    return (
        sum(kirana_lost_sales().rename({"Product": "Product!"}), dim=["Product!"])
        / units_per_visit()
    )


@component.add(
    name="App disappointed visits",
    units="household/Day",
    subscripts=["Hub"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "dark_store_lost_sales": 1,
        "app_demand": 1,
        "dark_store_demand": 1,
        "units_per_visit": 1,
    },
)
def app_disappointed_visits():
    """
    H1: only app households' own lost visits (spill is already lost at the kirana)
    """
    return (
        sum(
            dark_store_lost_sales().rename({"Product": "Product!"})
            * app_demand().rename({"Product": "Product!"})
            / np.maximum(1, dark_store_demand().rename({"Product": "Product!"})),
            dim=["Product!"],
        )
        / units_per_visit()
    )


@component.add(
    name="Shift to apps",
    units="household/Day",
    subscripts=["Hub"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"kirana_disappointed_visits": 1, "to_app_chance": 1},
)
def shift_to_apps():
    """
    H2
    """
    return kirana_disappointed_visits() * to_app_chance()


@component.add(
    name="Switching to rival",
    units="household/Day",
    subscripts=["Hub"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "kirana_disappointed_visits": 1,
        "to_rival_chance": 1,
        "rival_promotion": 1,
    },
)
def switching_to_rival():
    """
    H2
    """
    return kirana_disappointed_visits() * to_rival_chance() * (1 + rival_promotion())


@component.add(
    name="Winback strength",
    units="dmnl",
    subscripts=["Hub"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"hub_kirana_fill": 1, "winback_fill": 1, "winback_width": 1},
)
def winback_strength():
    """
    H4: half-strength at 97% fill
    """
    return 1 / (1 + np.exp(-(hub_kirana_fill() - winback_fill()) / winback_width()))


@component.add(
    name="Drift back to kiranas",
    units="household/Day",
    subscripts=["Hub"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "app_disappointed_visits": 1,
        "app_return_chance": 1,
        "native_app_households": 1,
        "winback_rate": 1,
        "app_households": 1,
        "winback_strength": 1,
    },
)
def drift_back_to_kiranas():
    """
    H3 and H4
    """
    return (
        app_disappointed_visits() * app_return_chance()
        + np.maximum(0, app_households() - native_app_households())
        * winback_rate()
        * winback_strength()
    )


@component.add(
    name="Rival return",
    units="household/Day",
    subscripts=["Hub"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"rival_households": 1, "rival_return_rate": 1},
)
def rival_return():
    """
    H5
    """
    return rival_households() * rival_return_rate()


@component.add(
    name="Loyal households",
    units="household",
    subscripts=["Hub"],
    comp_type="Stateful",
    comp_subtype="Integ",
    depends_on={"_integ_loyal_households": 1},
    other_deps={
        "_integ_loyal_households": {
            "initial": {"initial_kirana_households": 1, "hub_share": 1},
            "step": {
                "drift_back_to_kiranas": 1,
                "rival_return": 1,
                "shift_to_apps": 1,
                "switching_to_rival": 1,
            },
        }
    },
)
def loyal_households():
    """
    kirana households by hub
    """
    return _integ_loyal_households()


_integ_loyal_households = Integ(
    lambda: drift_back_to_kiranas()
    + rival_return()
    - shift_to_apps()
    - switching_to_rival(),
    lambda: initial_kirana_households() * hub_share(),
    "_integ_loyal_households",
)


@component.add(
    name="App households",
    units="household",
    subscripts=["Hub"],
    comp_type="Stateful",
    comp_subtype="Integ",
    depends_on={"_integ_app_households": 1},
    other_deps={
        "_integ_app_households": {
            "initial": {"native_app_households": 1},
            "step": {"shift_to_apps": 1, "drift_back_to_kiranas": 1},
        }
    },
)
def app_households():
    """
    app households by hub
    """
    return _integ_app_households()


_integ_app_households = Integ(
    lambda: shift_to_apps() - drift_back_to_kiranas(),
    lambda: native_app_households(),
    "_integ_app_households",
)


@component.add(
    name="Rival households",
    units="household",
    subscripts=["Hub"],
    comp_type="Stateful",
    comp_subtype="Integ",
    depends_on={"_integ_rival_households": 1},
    other_deps={
        "_integ_rival_households": {
            "initial": {},
            "step": {"switching_to_rival": 1, "rival_return": 1},
        }
    },
)
def rival_households():
    """
    households lost to the rival by hub
    """
    return _integ_rival_households()


_integ_rival_households = Integ(
    lambda: switching_to_rival() - rival_return(),
    lambda: xr.DataArray(0, {"Hub": _subscript_dict["Hub"]}, ["Hub"]),
    "_integ_rival_households",
)


@component.add(
    name="Reefer fleet", units="truck", comp_type="Constant", comp_subtype="Normal"
)
def reefer_fleet():
    """
    [team figure] T1
    """
    return 28


@component.add(
    name="Reefer load",
    units="units/truck/Day",
    comp_type="Constant",
    comp_subtype="Normal",
)
def reefer_load():
    """
    [plan] one trip a day, 2,500 model units a load
    """
    return 2500


@component.add(
    name="Ordinary truck capacity",
    units="units/Day",
    comp_type="Constant",
    comp_subtype="Normal",
)
def ordinary_truck_capacity():
    """
    [assumed] T4
    """
    return 8000


@component.add(
    name="Repair time", units="Day", comp_type="Constant", comp_subtype="Normal"
)
def repair_time():
    """
    [assumed] T3
    """
    return 5


@component.add(
    name="Reefer failures",
    units="truck/Day",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"working_reefers": 1, "reefer_failure_rate": 1},
)
def reefer_failures():
    """
    T2
    """
    return working_reefers() * reefer_failure_rate()


@component.add(
    name="Reefer repairs",
    units="truck/Day",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"broken_reefers": 1, "repair_time": 1},
)
def reefer_repairs():
    """
    T3
    """
    return broken_reefers() / repair_time()


@component.add(
    name="Working reefers",
    units="truck",
    comp_type="Stateful",
    comp_subtype="Integ",
    depends_on={"_integ_working_reefers": 1},
    other_deps={
        "_integ_working_reefers": {
            "initial": {"reefer_fleet": 1},
            "step": {"reefer_repairs": 1, "reefer_failures": 1},
        }
    },
)
def working_reefers():
    return _integ_working_reefers()


_integ_working_reefers = Integ(
    lambda: reefer_repairs() - reefer_failures(),
    lambda: reefer_fleet(),
    "_integ_working_reefers",
)


@component.add(
    name="Broken reefers",
    units="truck",
    comp_type="Stateful",
    comp_subtype="Integ",
    depends_on={"_integ_broken_reefers": 1},
    other_deps={
        "_integ_broken_reefers": {
            "initial": {},
            "step": {"reefer_failures": 1, "reefer_repairs": 1},
        }
    },
)
def broken_reefers():
    return _integ_broken_reefers()


_integ_broken_reefers = Integ(
    lambda: reefer_failures() - reefer_repairs(), lambda: 0, "_integ_broken_reefers"
)


@component.add(
    name="Mumbai allocated",
    units="units/Day",
    subscripts=["Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"mumbai_request": 1, "mumbai_fill_rate": 1},
)
def mumbai_allocated():
    """
    P3
    """
    return mumbai_request() * mumbai_fill_rate()


@component.add(
    name="Truck capacity",
    units="units/Day",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"working_reefers": 1, "reefer_load": 1, "ordinary_truck_capacity": 1},
)
def truck_capacity():
    """
    T1, T4: beyond this, loads wait at the plant
    """
    return working_reefers() * reefer_load() + ordinary_truck_capacity()


@component.add(
    name="Truck share",
    units="dmnl",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"truck_capacity": 1, "mumbai_allocated": 1},
)
def truck_share():
    return float(
        np.minimum(
            1,
            truck_capacity()
            / float(
                np.maximum(
                    1,
                    sum(
                        mumbai_allocated().rename({"Product": "Product!"}),
                        dim=["Product!"],
                    ),
                )
            ),
        )
    )


@component.add(
    name="Mumbai dispatch",
    units="units/Day",
    subscripts=["Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"mumbai_allocated": 1, "truck_share": 1},
)
def mumbai_dispatch():
    """
    <Mumbai load> leaving the plant
    """
    return mumbai_allocated() * truck_share()


@component.add(
    name="Refrigerated share",
    units="dmnl",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"working_reefers": 1, "reefer_load": 1, "mumbai_dispatch": 1},
)
def refrigerated_share():
    """
    T4: the rest rides in ordinary trucks
    """
    return float(
        np.minimum(
            1,
            working_reefers()
            * reefer_load()
            / float(
                np.maximum(
                    1,
                    sum(
                        mumbai_dispatch().rename({"Product": "Product!"}),
                        dim=["Product!"],
                    ),
                )
            ),
        )
    )


@component.add(
    name="Old highway cut days",
    units="Day",
    comp_type="Constant",
    comp_subtype="Normal",
)
def old_highway_cut_days():
    """
    [assumed] W3
    """
    return 2


@component.add(
    name="Old highway share", units="dmnl", comp_type="Constant", comp_subtype="Normal"
)
def old_highway_share():
    """
    [assumed] W1: share of loads the old highway can take
    """
    return 0.6


@component.add(
    name="Route capacity share",
    units="dmnl",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "flood": 1,
        "old_highway_cut_days": 1,
        "time": 1,
        "old_highway_share": 1,
        "flood_start": 1,
    },
)
def route_capacity_share():
    """
    W1, W3: expressway, else old highway at 60%, else nothing moves
    """
    return if_then_else(
        flood() == 0,
        lambda: 1,
        lambda: if_then_else(
            time() < flood_start() + old_highway_cut_days(),
            lambda: 0,
            lambda: old_highway_share(),
        ),
    )


@component.add(
    name="Held load spoilage rate",
    units="1/Day",
    comp_type="Constant",
    comp_subtype="Normal",
)
def held_load_spoilage_rate():
    """
    [assumed] W1
    """
    return 0.08


@component.add(
    name="Mumbai arrivals",
    units="units/Day",
    subscripts=["Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"in_transit_to_mumbai": 1, "route_capacity_share": 1, "one_day": 1},
)
def mumbai_arrivals():
    """
    W2: shelved the next morning
    """
    return in_transit_to_mumbai() * route_capacity_share() / one_day()


@component.add(
    name="Held load spoilage",
    units="units/Day",
    subscripts=["Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "in_transit_to_mumbai": 1,
        "route_capacity_share": 1,
        "held_load_spoilage_rate": 1,
    },
)
def held_load_spoilage():
    """
    W1: loads waiting for the road
    """
    return (
        in_transit_to_mumbai()
        * (1 - route_capacity_share())
        * held_load_spoilage_rate()
    )


@component.add(
    name="Reference Mumbai demand",
    units="units/Day",
    subscripts=["Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"initial_mumbai_households": 1, "per_household_units": 1},
)
def reference_mumbai_demand():
    return initial_mumbai_households() * per_household_units()


@component.add(
    name="In transit to Mumbai",
    units="units",
    subscripts=["Product"],
    comp_type="Stateful",
    comp_subtype="Integ",
    depends_on={"_integ_in_transit_to_mumbai": 1},
    other_deps={
        "_integ_in_transit_to_mumbai": {
            "initial": {"reference_mumbai_demand": 1, "one_day": 1},
            "step": {
                "mumbai_dispatch": 1,
                "mumbai_arrivals": 1,
                "held_load_spoilage": 1,
            },
        }
    },
)
def in_transit_to_mumbai():
    """
    loaded trucks on the road or held at the plant
    """
    return _integ_in_transit_to_mumbai()


_integ_in_transit_to_mumbai = Integ(
    lambda: mumbai_dispatch() - mumbai_arrivals() - held_load_spoilage(),
    lambda: reference_mumbai_demand() * one_day(),
    "_integ_in_transit_to_mumbai",
)


@component.add(
    name="Drive time",
    units="Day",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"flood": 1},
)
def drive_time():
    """
    [plan] expressway 3-4 h, old highway 5-6 h
    """
    return if_then_else(flood() == 0, lambda: 0.15, lambda: 0.25)


@component.add(
    name="Days held",
    units="Day",
    subscripts=["Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"in_transit_to_mumbai": 1, "one_day": 2, "mumbai_arrivals": 1},
)
def days_held():
    """
    average wait of a load held by a flood
    """
    return (
        np.minimum(
            7,
            np.maximum(
                0,
                in_transit_to_mumbai() / np.maximum(1, mumbai_arrivals() * one_day())
                - 1,
            ),
        )
        * one_day()
    )


@component.add(
    name="Age at dispatch", units="Day", comp_type="Constant", comp_subtype="Normal"
)
def age_at_dispatch():
    """
    [plan] W2: made the day before
    """
    return 1


@component.add(
    name="Unrefrigerated life loss",
    units="Day",
    comp_type="Constant",
    comp_subtype="Normal",
)
def unrefrigerated_life_loss():
    """
    [assumed] T4
    """
    return 1


@component.add(
    name="Age on arrival",
    units="Day",
    subscripts=["Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "age_at_dispatch": 1,
        "drive_time": 1,
        "days_held": 1,
        "refrigerated_share": 1,
        "unrefrigerated_life_loss": 1,
    },
)
def age_on_arrival():
    """
    W2
    """
    return (
        age_at_dispatch()
        + drive_time()
        + days_held()
        + unrefrigerated_life_loss() * (1 - refrigerated_share())
    )


@component.add(
    name="Mumbai shelf life left",
    units="Day",
    subscripts=["Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"shelf_life": 1, "age_on_arrival": 1},
)
def mumbai_shelf_life_left():
    return np.maximum(0.5, shelf_life() - age_on_arrival())


@component.add(
    name="Initial Mumbai households",
    units="household",
    comp_type="Constant",
    comp_subtype="Normal",
)
def initial_mumbai_households():
    """
    [team figure] 761,000 real from 3.5 lakh L a day
    """
    return 76100


@component.add(
    name="Mumbai heat damping",
    units="dmnl",
    comp_type="Constant",
    comp_subtype="Normal",
)
def mumbai_heat_damping():
    """
    [assumed] X2: half of Pune's heat and festival swing
    """
    return 0.5


@component.add(
    name="Mumbai demand",
    units="units/Day",
    subscripts=["Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "mumbai_loyal_households": 1,
        "per_household_units": 1,
        "mumbai_heat_damping": 1,
        "demand_multiplier": 1,
    },
)
def mumbai_demand():
    """
    X2
    """
    return (
        mumbai_loyal_households()
        * per_household_units()
        * (1 + mumbai_heat_damping() * (demand_multiplier() - 1))
    )


@component.add(
    name="Mumbai sales",
    units="units/Day",
    subscripts=["Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "mumbai_demand": 1,
        "mumbai_shelf": 1,
        "one_day": 2,
        "mumbai_arrivals": 1,
    },
)
def mumbai_sales():
    """
    X2
    """
    return np.minimum(
        mumbai_demand(), (mumbai_shelf() + mumbai_arrivals() * one_day()) / one_day()
    )


@component.add(
    name="Mumbai lost sales",
    units="units/Day",
    subscripts=["Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"mumbai_demand": 1, "mumbai_sales": 1},
)
def mumbai_lost_sales():
    """
    X2
    """
    return mumbai_demand() - mumbai_sales()


@component.add(
    name="Mumbai left",
    units="units",
    subscripts=["Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "mumbai_shelf": 1,
        "one_day": 1,
        "mumbai_sales": 1,
        "mumbai_arrivals": 1,
    },
)
def mumbai_left():
    return mumbai_shelf() + (mumbai_arrivals() - mumbai_sales()) * one_day()


@component.add(
    name="Mumbai waste",
    units="units/Day",
    subscripts=["Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "mumbai_left": 2,
        "mumbai_shelf_life_left": 2,
        "one_day": 1,
        "reference_mumbai_demand": 1,
        "expiry_exponent": 1,
    },
)
def mumbai_waste():
    """
    X3: older arrivals expire sooner
    """
    return (
        mumbai_left()
        * np.minimum(
            1,
            (
                mumbai_left()
                / (mumbai_shelf_life_left() * reference_mumbai_demand() * one_day())
            )
            ** expiry_exponent(),
        )
        / mumbai_shelf_life_left()
    )


@component.add(
    name="Mumbai shelf",
    units="units",
    subscripts=["Product"],
    comp_type="Stateful",
    comp_subtype="Integ",
    depends_on={"_integ_mumbai_shelf": 1},
    other_deps={
        "_integ_mumbai_shelf": {
            "initial": {"reference_mumbai_demand": 1, "one_day": 1},
            "step": {"mumbai_arrivals": 1, "mumbai_sales": 1, "mumbai_waste": 1},
        }
    },
)
def mumbai_shelf():
    """
    Mumbai retail stock, one aggregate
    """
    return _integ_mumbai_shelf()


_integ_mumbai_shelf = Integ(
    lambda: mumbai_arrivals() - mumbai_sales() - mumbai_waste(),
    lambda: 0.3 * reference_mumbai_demand() * one_day(),
    "_integ_mumbai_shelf",
)


@component.add(
    name="Mumbai cover", units="Day", comp_type="Constant", comp_subtype="Normal"
)
def mumbai_cover():
    """
    [plan] X4
    """
    return 1.3


@component.add(
    name="Mumbai road days", units="Day", comp_type="Constant", comp_subtype="Normal"
)
def mumbai_road_days():
    """
    a load ordered tonight is on the road a day before it is shelved
    """
    return 1


@component.add(
    name="Mumbai counts road stock",
    units="dmnl",
    comp_type="Constant",
    comp_subtype="Normal",
)
def mumbai_counts_road_stock():
    """
    1 = Mumbai's order counts loads already on the road (final rule); 0 = the shelf-only rule, kept to show its oscillation
    """
    return 1


@component.add(
    name="Mumbai smoothed demand",
    units="units/Day",
    subscripts=["Product"],
    comp_type="Stateful",
    comp_subtype="Smooth",
    depends_on={"_smooth_mumbai_smoothed_demand": 1},
    other_deps={
        "_smooth_mumbai_smoothed_demand": {
            "initial": {"reference_mumbai_demand": 1},
            "step": {"mumbai_demand": 1},
        }
    },
)
def mumbai_smoothed_demand():
    """
    X4
    """
    return _smooth_mumbai_smoothed_demand()


_smooth_mumbai_smoothed_demand = Smooth(
    lambda: mumbai_demand(),
    lambda: xr.DataArray(2, {"Product": _subscript_dict["Product"]}, ["Product"]),
    lambda: reference_mumbai_demand(),
    lambda: 1,
    "_smooth_mumbai_smoothed_demand",
)


@component.add(
    name="Mumbai orders",
    units="units/Day",
    subscripts=["Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "mumbai_cover": 1,
        "mumbai_road_days": 1,
        "mumbai_counts_road_stock": 2,
        "mumbai_smoothed_demand": 1,
        "one_day": 3,
        "mumbai_left": 1,
        "mumbai_waste": 1,
        "mumbai_dispatch": 1,
        "in_transit_to_mumbai": 1,
        "mumbai_arrivals": 1,
        "held_load_spoilage": 1,
    },
)
def mumbai_orders():
    """
    X4: cover 1.3 days on the shelf plus the day on the road, net of shelf and road stock
    """
    return (
        np.maximum(
            0,
            (mumbai_cover() + mumbai_road_days() * mumbai_counts_road_stock())
            * mumbai_smoothed_demand()
            - (mumbai_left() - mumbai_waste() * one_day())
            - mumbai_counts_road_stock()
            * (
                in_transit_to_mumbai()
                + (mumbai_dispatch() - mumbai_arrivals() - held_load_spoilage())
                * one_day()
            ),
        )
        / one_day()
    )


@component.add(
    name="To rival chance Mumbai",
    units="dmnl",
    comp_type="Constant",
    comp_subtype="Normal",
)
def to_rival_chance_mumbai():
    """
    [assumed] X3, faster than Pune
    """
    return 0.0045


@component.add(
    name="To loose milk chance",
    units="dmnl",
    comp_type="Constant",
    comp_subtype="Normal",
)
def to_loose_milk_chance():
    """
    [assumed] X3
    """
    return 0.001


@component.add(
    name="Loose milk return rate",
    units="1/Day",
    comp_type="Constant",
    comp_subtype="Normal",
)
def loose_milk_return_rate():
    """
    [assumed] X3
    """
    return 0.001


@component.add(
    name="Mumbai disappointed visits",
    units="household/Day",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"mumbai_lost_sales": 1, "units_per_visit": 1},
)
def mumbai_disappointed_visits():
    """
    X3
    """
    return (
        sum(mumbai_lost_sales().rename({"Product": "Product!"}), dim=["Product!"])
        / units_per_visit()
    )


@component.add(
    name="Mumbai switching to rival",
    units="household/Day",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "mumbai_disappointed_visits": 1,
        "to_rival_chance_mumbai": 1,
        "rival_promotion": 1,
    },
)
def mumbai_switching_to_rival():
    """
    X3
    """
    return (
        mumbai_disappointed_visits()
        * to_rival_chance_mumbai()
        * (1 + rival_promotion())
    )


@component.add(
    name="Mumbai switching to loose milk",
    units="household/Day",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"mumbai_disappointed_visits": 1, "to_loose_milk_chance": 1},
)
def mumbai_switching_to_loose_milk():
    """
    X3
    """
    return mumbai_disappointed_visits() * to_loose_milk_chance()


@component.add(
    name="Mumbai rival return",
    units="household/Day",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"mumbai_rival_households": 1, "rival_return_rate": 1},
)
def mumbai_rival_return():
    """
    X3
    """
    return mumbai_rival_households() * rival_return_rate()


@component.add(
    name="Loose milk return",
    units="household/Day",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"mumbai_loose_milk_households": 1, "loose_milk_return_rate": 1},
)
def loose_milk_return():
    """
    X3
    """
    return mumbai_loose_milk_households() * loose_milk_return_rate()


@component.add(
    name="Mumbai loyal households",
    units="household",
    comp_type="Stateful",
    comp_subtype="Integ",
    depends_on={"_integ_mumbai_loyal_households": 1},
    other_deps={
        "_integ_mumbai_loyal_households": {
            "initial": {"initial_mumbai_households": 1},
            "step": {
                "mumbai_rival_return": 1,
                "loose_milk_return": 1,
                "mumbai_switching_to_rival": 1,
                "mumbai_switching_to_loose_milk": 1,
            },
        }
    },
)
def mumbai_loyal_households():
    return _integ_mumbai_loyal_households()


_integ_mumbai_loyal_households = Integ(
    lambda: mumbai_rival_return()
    + loose_milk_return()
    - mumbai_switching_to_rival()
    - mumbai_switching_to_loose_milk(),
    lambda: initial_mumbai_households(),
    "_integ_mumbai_loyal_households",
)


@component.add(
    name="Mumbai rival households",
    units="household",
    comp_type="Stateful",
    comp_subtype="Integ",
    depends_on={"_integ_mumbai_rival_households": 1},
    other_deps={
        "_integ_mumbai_rival_households": {
            "initial": {},
            "step": {"mumbai_switching_to_rival": 1, "mumbai_rival_return": 1},
        }
    },
)
def mumbai_rival_households():
    return _integ_mumbai_rival_households()


_integ_mumbai_rival_households = Integ(
    lambda: mumbai_switching_to_rival() - mumbai_rival_return(),
    lambda: 0,
    "_integ_mumbai_rival_households",
)


@component.add(
    name="Mumbai loose milk households",
    units="household",
    comp_type="Stateful",
    comp_subtype="Integ",
    depends_on={"_integ_mumbai_loose_milk_households": 1},
    other_deps={
        "_integ_mumbai_loose_milk_households": {
            "initial": {},
            "step": {"mumbai_switching_to_loose_milk": 1, "loose_milk_return": 1},
        }
    },
)
def mumbai_loose_milk_households():
    """
    our households lost to loose milk
    """
    return _integ_mumbai_loose_milk_households()


_integ_mumbai_loose_milk_households = Integ(
    lambda: mumbai_switching_to_loose_milk() - loose_milk_return(),
    lambda: 0,
    "_integ_mumbai_loose_milk_households",
)


@component.add(
    name="Wholesale price",
    units="rupees/units",
    subscripts=["Product"],
    comp_type="Constant",
    comp_subtype="Normal",
)
def wholesale_price():
    """
    [engine] 85% of MRP x 10 packs (curd 35; other unit-weighted 30, 90, 58)
    """
    return xr.DataArray(
        [297.5, 283.1], {"Product": _subscript_dict["Product"]}, ["Product"]
    )


@component.add(
    name="Processing cost",
    units="rupees/units",
    subscripts=["Product"],
    comp_type="Constant",
    comp_subtype="Normal",
)
def processing_cost():
    """
    [engine] x 10 packs
    """
    return xr.DataArray(
        [50.0, 34.66], {"Product": _subscript_dict["Product"]}, ["Product"]
    )


@component.add(
    name="Milk cost", units="rupees/litre", comp_type="Constant", comp_subtype="Normal"
)
def milk_cost():
    """
    [engine] 40 a real litre; one model litre is 10 real litres
    """
    return 400


@component.add(
    name="Kirana routes per hub",
    units="dmnl",
    comp_type="Constant",
    comp_subtype="Normal",
)
def kirana_routes_per_hub():
    """
    [assumed] 110 routes, 5,000 packs a van
    """
    return 22


@component.add(
    name="Route trip cost",
    units="rupees/Day",
    comp_type="Constant",
    comp_subtype="Normal",
)
def route_trip_cost():
    """
    [engine] a route a drop
    """
    return 1800


@component.add(
    name="Dark store trip cost",
    units="rupees/Day",
    comp_type="Constant",
    comp_subtype="Normal",
)
def dark_store_trip_cost():
    """
    [engine] 30 van runs x 2 drops x 1,200
    """
    return 72000


@component.add(
    name="Modern trade trip cost",
    units="rupees/Day",
    comp_type="Constant",
    comp_subtype="Normal",
)
def modern_trade_trip_cost():
    """
    [engine]
    """
    return 3000


@component.add(
    name="Reefer trip cost",
    units="rupees/truck",
    comp_type="Constant",
    comp_subtype="Normal",
)
def reefer_trip_cost():
    """
    [assumed] a trip
    """
    return 15000


@component.add(
    name="Ordinary trip cost",
    units="rupees/truck",
    comp_type="Constant",
    comp_subtype="Normal",
)
def ordinary_trip_cost():
    """
    [assumed] a trip
    """
    return 10000


@component.add(
    name="Battery fridge cost",
    units="rupees/Day",
    comp_type="Constant",
    comp_subtype="Normal",
)
def battery_fridge_cost():
    """
    [engine] a shop a day
    """
    return 23


@component.add(
    name="Real shops", units="dmnl", comp_type="Constant", comp_subtype="Normal"
)
def real_shops():
    return 4800


@component.add(
    name="Holding cost",
    units="rupees/units/Day",
    comp_type="Constant",
    comp_subtype="Normal",
)
def holding_cost():
    """
    [engine] 0.05 a pack x 10
    """
    return 0.5


@component.add(
    name="Opening cash", units="rupees", comp_type="Constant", comp_subtype="Normal"
)
def opening_cash():
    """
    [assumed]
    """
    return 50000000


@component.add(
    name="Kirana expired total",
    units="units/Day",
    subscripts=["Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"kirana_expired": 1},
)
def kirana_expired_total():
    return sum(kirana_expired().rename({"Hub": "Hub!"}), dim=["Hub!"])


@component.add(
    name="Pune deliveries total",
    units="units/Day",
    subscripts=["Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "kirana_deliveries": 1,
        "dark_store_deliveries": 1,
        "modern_trade_deliveries": 1,
    },
)
def pune_deliveries_total():
    return (
        sum(kirana_deliveries().rename({"Hub": "Hub!"}), dim=["Hub!"])
        + sum(dark_store_deliveries().rename({"Hub": "Hub!"}), dim=["Hub!"])
        + modern_trade_deliveries()
    )


@component.add(
    name="Returns credit",
    units="rupees/Day",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "wholesale_price": 1,
        "modern_trade_waste": 1,
        "kirana_expired_total": 1,
        "returns_policy": 1,
    },
)
def returns_credit():
    """
    P6
    """
    return sum(
        wholesale_price().rename({"Product": "Product!"})
        * (
            returns_policy() * kirana_expired_total().rename({"Product": "Product!"})
            + modern_trade_waste().rename({"Product": "Product!"})
        ),
        dim=["Product!"],
    )


@component.add(
    name="Revenue",
    units="rupees/Day",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "wholesale_price": 1,
        "mumbai_arrivals": 1,
        "pune_deliveries_total": 1,
        "returns_credit": 1,
    },
)
def revenue():
    """
    P7: wholesale sales booked on delivery
    """
    return (
        sum(
            wholesale_price().rename({"Product": "Product!"})
            * (
                pune_deliveries_total().rename({"Product": "Product!"})
                + mumbai_arrivals().rename({"Product": "Product!"})
            ),
            dim=["Product!"],
        )
        - returns_credit()
    )


@component.add(
    name="Reefer trips",
    units="truck/Day",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"mumbai_dispatch": 1, "reefer_load": 2, "working_reefers": 1},
)
def reefer_trips():
    return (
        float(
            np.minimum(
                sum(
                    mumbai_dispatch().rename({"Product": "Product!"}), dim=["Product!"]
                ),
                working_reefers() * reefer_load(),
            )
        )
        / reefer_load()
    )


@component.add(
    name="Ordinary trips",
    units="truck/Day",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"mumbai_dispatch": 1, "reefer_load": 2, "working_reefers": 1},
)
def ordinary_trips():
    return (
        float(
            np.maximum(
                0,
                sum(mumbai_dispatch().rename({"Product": "Product!"}), dim=["Product!"])
                - working_reefers() * reefer_load(),
            )
        )
        / reefer_load()
    )


@component.add(
    name="Operating cost",
    units="rupees/Day",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "production": 1,
        "processing_cost": 1,
        "milk_per_unit": 1,
        "milk_cost": 1,
        "hub_failed": 1,
        "route_trip_cost": 1,
        "kirana_routes_per_hub": 1,
        "second_drop_on": 1,
        "dark_store_trip_cost": 1,
        "modern_trade_trip_cost": 1,
        "reefer_trips": 1,
        "reefer_trip_cost": 1,
        "ordinary_trip_cost": 1,
        "ordinary_trips": 1,
        "battery_fridge_cost": 1,
        "battery_fridge_share": 1,
        "real_shops": 1,
        "holding_cost": 1,
        "plant_stock": 1,
    },
)
def operating_cost():
    """
    P7
    """
    return (
        sum(
            production().rename({"Product": "Product!"})
            * (
                milk_per_unit().rename({"Product": "Product!"}) * milk_cost()
                + processing_cost().rename({"Product": "Product!"})
            ),
            dim=["Product!"],
        )
        + kirana_routes_per_hub()
        * route_trip_cost()
        * sum(
            (1 + second_drop_on().rename({"Hub": "Hub!"}))
            * (1 - hub_failed().rename({"Hub": "Hub!"})),
            dim=["Hub!"],
        )
        + dark_store_trip_cost()
        + modern_trade_trip_cost()
        + reefer_trips() * reefer_trip_cost()
        + ordinary_trips() * ordinary_trip_cost()
        + battery_fridge_share() * real_shops() * battery_fridge_cost()
        + holding_cost()
        * sum(plant_stock().rename({"Product": "Product!"}), dim=["Product!"])
    )


@component.add(
    name="Cash",
    units="rupees",
    comp_type="Stateful",
    comp_subtype="Integ",
    depends_on={"_integ_cash": 1},
    other_deps={
        "_integ_cash": {
            "initial": {"opening_cash": 1},
            "step": {"revenue": 1, "operating_cost": 1},
        }
    },
)
def cash():
    """
    money on hand (real rupees)
    """
    return _integ_cash()


_integ_cash = Integ(
    lambda: revenue() - operating_cost(), lambda: opening_cash(), "_integ_cash"
)


@component.add(
    name="Gross margin",
    units="rupees/units",
    subscripts=["Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "wholesale_price": 1,
        "milk_per_unit": 1,
        "milk_cost": 1,
        "processing_cost": 1,
    },
)
def gross_margin():
    """
    lambda_p in the reward
    """
    return wholesale_price() - milk_per_unit() * milk_cost() - processing_cost()


@component.add(
    name="All lost sales",
    units="units/Day",
    subscripts=["Product"],
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "spill_share": 1,
        "kirana_lost_sales": 1,
        "dark_store_lost_sales": 1,
        "modern_trade_lost_sales": 1,
        "mumbai_lost_sales": 1,
    },
)
def all_lost_sales():
    return (
        (1 - spill_share())
        * sum(kirana_lost_sales().rename({"Hub": "Hub!"}), dim=["Hub!"])
        + sum(dark_store_lost_sales().rename({"Hub": "Hub!"}), dim=["Hub!"])
        + modern_trade_lost_sales()
        + mumbai_lost_sales()
    )


@component.add(
    name="Reward rate",
    units="rupees/Day",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "revenue": 1,
        "operating_cost": 1,
        "gross_margin": 1,
        "all_lost_sales": 1,
    },
)
def reward_rate():
    """
    the learner's reward per day: profit minus lambda_p x lost units
    """
    return (
        revenue()
        - operating_cost()
        - sum(
            gross_margin().rename({"Product": "Product!"})
            * all_lost_sales().rename({"Product": "Product!"}),
            dim=["Product!"],
        )
    )
