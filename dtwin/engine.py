"""Actor engine: the final actor model (PDF, 28 Nov 2026) as a vectorised daily simulation.

One call of ``Engine.day()`` runs the 19 ticks of the PDF in order. Actors are rows of
numpy arrays (480 kiranas, 30 dark stores, 5 hubs, 15 ward feeders, 28 reefers ...), and
every message of the PDF is an explicit hand-off between arrays inside a tick.

Units: model units (1 unit = 10 real packs), model households (1 = 10 real), model litres
(1 = 10 real litres); money in real rupees (prices x 10 per model unit).

Ages: a unit has age 0 on the day it is made and can be sold while age < shelf life.
Stocks are kept by age 0..15. Butter (60-day life) keeps a 15+ tail bin that expires at
1/45 a day, so its mean life stays 60 days (documented simplification; butter cover is
3 days, so the tail is almost always empty outside the plant).

Random numbers: every stochastic process (regimes, milk noise, reefers, late routes,
outages, souring, demand per channel, each behaviour rule) draws from its own generator,
re-seeded every day from (seed, process, day). Two runs on the same seed therefore share
the exogenous shock tape (weather, milk noise, outage draws, late-route draws) day by day,
whatever the policy or scenario does to the other processes. Demand and behaviour draws
are coupled the same way, but their *outcomes* depend on endogenous rates (households,
lost sales), so they are paired, not identical, across policies.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .config import (ACTIONS, AGE_BINS, BUTTER, CURD, DAYS_PER_YEAR, HUBS, MILK, NHUB, NPROD, NWARD,
                     PRODUCTS, Params)

A = AGE_BINS
_REAL = Path(__file__).resolve().parents[1] / "data" / "real"
FEST_YEARS = list(range(2017, 2027))


@lru_cache(None)
def climatology() -> tuple:
    """Day-of-year mean and sd of Pune tmax (Open-Meteo 2017-2024, model calendar); smooth fallback."""
    f = _REAL / "pune_tmax_climatology.csv"
    if f.exists():
        c = pd.read_csv(f).sort_values("mdoy")
        return c.tmax_mean.values.astype(float), c.tmax_sd.values.astype(float)
    d = np.arange(DAYS_PER_YEAR)
    return 30 + 6 * np.exp(-((d - 105) / 35.0) ** 2) - 3 * np.exp(-((d - 200) / 45.0) ** 2), np.full(DAYS_PER_YEAR, 1.8)


@lru_cache(None)
def festival_weeks() -> dict:
    """{calendar year: model weeks that contain a festival day} from data/real/festival_calendar.csv."""
    f = _REAL / "festival_calendar.csv"
    if not f.exists():
        return {}
    c = pd.read_csv(f)
    return {int(y): frozenset(int(w) for w in g.week) for y, g in c.groupby("year")}


def waterfill(req: np.ndarray, avail: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted rationing per column: give = min(req, lam * w * req) with sum(give) = min(avail, sum(req)).
    w = 1 everywhere is pro rata; a larger weight protects that row (channel or hub)."""
    req = np.asarray(req, float)
    w = np.maximum(np.asarray(w, float), 1e-6) * np.ones_like(req)
    tot = req.sum(0)
    target = np.minimum(np.asarray(avail, float), tot)
    lo = np.zeros(req.shape[1])
    hi = 1.0 / w.min(0)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        g = np.minimum(req, mid[None, :] * w * req).sum(0)
        lo = np.where(g <= target, mid, lo)
        hi = np.where(g <= target, hi, mid)
    give = np.minimum(req, lo[None, :] * w * req)
    return np.where((target >= tot - 1e-9)[None, :], req, give)


# ------------------------------------------------------------------ helpers
def take_oldest(S: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Amount taken from each age bin when q units are taken oldest first (last axis = age)."""
    rev = S[..., ::-1]
    prev = np.cumsum(rev, -1) - rev
    return np.clip(np.asarray(q)[..., None] - prev, 0.0, rev)[..., ::-1]


def take_youngest(S: np.ndarray, q: np.ndarray) -> np.ndarray:
    prev = np.cumsum(S, -1) - S
    return np.clip(np.asarray(q)[..., None] - prev, 0.0, S)


def shift_ages(S: np.ndarray, k: np.ndarray, keep_tail: np.ndarray | None = None) -> np.ndarray:
    """Age every (..., product) slice by k[...] whole days. Units pushed past the last bin
    vanish, except for products flagged in ``keep_tail`` (shape [product]; butter's 15+ tail),
    which stay in the last bin: array truncation must not be mistaken for expiry."""
    k = np.asarray(k)
    idx = np.arange(A) - k[..., None]
    out = np.take_along_axis(S, np.clip(idx, 0, A - 1), axis=-1)
    out = np.where(idx >= 0, out, 0.0)
    if keep_tail is not None:
        over = (np.arange(A) + k[..., None]) > (A - 1)          # source bins that overflow
        out[..., A - 1] += (S * over).sum(-1) * np.asarray(keep_tail, float)
    return out


def kirana_order(k, f, cover, stock):
    """R7: order = max(0, ceil(k * f * cover + sqrt(f * cover)) - stock)."""
    fc = np.asarray(f, float) * cover
    return np.maximum(0.0, np.ceil(k * fc + np.sqrt(fc)) - stock)


def cut_chance(p_day, weakness):
    """G1: chance a ward of weakness w is cut today, 1 - (1 - p)^w."""
    return 1 - (1 - p_day) ** np.asarray(weakness, float)


# one id per stochastic process (see module docstring)
STREAMS = dict(regime=1, milk=2, reefer=3, late=4, cut=5, sour_k=6, sour_ds=7, promo=8, temp=9,
               dem_k=10, dem_mt=11, dem_mum=12, dem_ds=13, g_k=14, g_ds=15,
               beh_late=20, beh_spill=21, beh_waste=22, beh_mum=23, beh_ration=24, beh_hh=25)


# Live city logs (log_live=True): per shop and per dark store, one value a day
LIVE_SHOP = ("deliv_dawn", "deliv_late", "deliv_after", "shipped", "refused", "dem_m", "sold_m", "dem_a", "sold_a",
             "spill", "sour", "waste", "stock_open", "stock_close", "caution", "late", "order")
LIVE_DS = ("deliv_dawn", "deliv_after", "dem", "sold", "lost", "waste", "sour", "stock_close", "dead_hours", "spill_in")


def demand_multiplier(p, tmax, fest, dow, spike=0) -> np.ndarray:
    """Per-product demand multiplier from (tmax, festival flag, weekday) under parameters p: the same
    formula as Engine.mult, usable by the twin with its OWN parameters and the public forecast."""
    if p.temp_model:
        tm = np.exp(np.asarray(p.temp_beta, float) * max(0.0, float(tmax) - p.temp_ref))
    else:
        tm = np.ones(NPROD)
    m = tm * (1 + (p.arr("festival_mult") - 1) * fest) * p.dow_mult[int(dow) % 7]
    if spike:
        m = np.array(m, float)
        m[CURD] *= p.festival_mult[CURD]
    return m


def scalar_action(a: dict) -> dict:
    """The scalar knobs of an action as a_<knob> columns (vector levers are logged by the live layer)."""
    return {f"a_{k}": float(v) for k, v in a.items() if np.isscalar(v) and not isinstance(v, str)}


def vol(S: np.ndarray, fv: np.ndarray) -> np.ndarray:
    """Fridge volume of a [..., product, age] stock."""
    return (S.sum(-1) * fv).sum(-1)


@dataclass
class Scenario:
    """Forced events; they apply in every year after the warm-up (day-of-year based)."""
    name: str = "Baseline"
    heat_weeks: tuple = ()                 # forced heat-wave weeks (S2)
    curd_spike_weeks: tuple = ()           # Gudi Padwa curd spike (S4)
    reefer_crunch: tuple = ()              # (start doy, length) at 10 % failures (S3)
    flood: tuple = ()                      # (start doy, length) (S1)
    hub_failure: tuple = ()                # (hub index 0..4, start doy, length) (S5)
    calendar: bool = False                 # deterministic SFD calendar: heat 126-139, festival 294-314
    params: dict = field(default_factory=dict)

    def label(self):
        return self.name


SCENARIOS = {
    "Baseline": Scenario("Baseline"),
    "S1 Flood": Scenario("S1 Flood", flood=(196, 7)),
    "S2 Hotter summer": Scenario("S2 Hotter summer", heat_weeks=tuple(range(16, 22))),
    "S3 Reefer crunch": Scenario("S3 Reefer crunch", reefer_crunch=(119, 31)),
    "S4 Perfect storm": Scenario("S4 Perfect storm", heat_weeks=tuple(range(16, 22)), reefer_crunch=(119, 31),
                                 curd_spike_weeks=(13, 14)),
    "S5 Hub failure": Scenario("S5 Hub failure", hub_failure=(3, 182, 14)),
}


class Engine:
    def __init__(self, params: Params | None = None, scenario: Scenario | None = None, policy=None,
                 seed: int = 0, years: int = 2, warmup_years: int = 1, log_shops: bool = False,
                 weather_feed: dict | None = None, cal_years: tuple | None = None, log_live: bool = False):
        self.p = p = params or Params()
        self.sc = scenario or SCENARIOS["Baseline"]
        if self.sc.params:
            self.p = p = p.with_(**self.sc.params)
        self.policy = policy
        self.seed = seed
        self.days = years * DAYS_PER_YEAR
        self.warmup_days = warmup_years * DAYS_PER_YEAR
        self.log_shops = log_shops
        self.log_live = log_live           # per-actor logs for the Live city view (no RNG use)
        self.weather_feed = weather_feed or {}     # {day: tmax C} real-weather replay (complete years only)
        self.cal_years = cal_years                 # calendar year of each model year (festival dates)
        city = np.random.default_rng([p.city_seed, 0])   # the city itself: same for every seed and policy
        self._build_city(city)
        self._init_state()
        self._alloc_logs()

    def rng(self, process: str) -> np.random.Generator:
        """Generator for one process on the current day (independent of every other draw)."""
        return np.random.default_rng([self.seed, STREAMS[process], self.t])

    # ================================================================ city and state
    def _build_city(self, rng):
        p = self.p
        self.SL = p.arr("shelf_life")
        self.fv = p.arr("fridge_volume")
        self.pc = p.arr("per_capita")
        self.mpu = p.arr("milk_per_unit")
        self.ms = p.arr("morning_share")
        self.cover = p.arr("cover_days")
        self.rate4h = p.arr("outage_age_per_4h")
        hub_share = p.arr("hub_share")
        hub_share = hub_share / hub_share.sum()
        n_hub = np.floor(hub_share * p.n_kirana).astype(int)
        n_hub[np.argsort(-(hub_share * p.n_kirana - n_hub))[: p.n_kirana - n_hub.sum()]] += 1
        self.n_shops_hub = n_hub
        self.shop_hub = np.repeat(np.arange(NHUB), n_hub)
        # wards: 3 per hub; ward index = hub*3 + j
        ws = np.asarray(p.ward_share_in_hub, float) if len(p.ward_share_in_hub) == NWARD else np.full(NWARD, 1 / 3)
        self.ward_share = ws
        ward = np.empty(p.n_kirana, int)
        for h in range(NHUB):
            idx = np.where(self.shop_hub == h)[0]
            share = ws[h * 3:(h + 1) * 3] / ws[h * 3:(h + 1) * 3].sum()
            cnt = np.floor(share * len(idx)).astype(int)
            cnt[np.argsort(-(share * len(idx) - cnt))[: len(idx) - cnt.sum()]] += 1
            ward[idx] = h * 3 + np.repeat(np.arange(3), cnt)
        self.shop_ward = ward
        self.shop_route = np.array([rng.integers(p.routes_per_hub) for _ in range(p.n_kirana)])
        size = rng.lognormal(0.0, p.size_sigma, p.n_kirana)
        self.share = size / np.bincount(self.shop_hub, weights=size)[self.shop_hub]   # sums to 1 per hub
        self.hh0 = p.households_kirana * hub_share
        ref = self.hh0[self.shop_hub, None] * self.share[:, None] * self.pc[None, :]
        self.ref_kir = ref                                                          # [480, 4]
        self.battery = rng.random(p.n_kirana) < p.battery_share
        self.fridge = p.fridge_cover * (ref * self.fv).sum(1) * rng.lognormal(0.0, p.fridge_sigma, p.n_kirana) * \
            np.where(self.battery, 1 + p.battery_gain, 1.0)
        self.k_base = rng.uniform(p.k_base_low, p.k_base_high, p.n_kirana) + p.returns_k_bonus * p.returns_policy
        # wards: weakness w (lognormal, mean 1) fixed for the city and the same for every policy
        w = rng.lognormal(-p.weakness_sigma ** 2 / 2, p.weakness_sigma, NWARD)
        self.weakness = w
        hub_w = np.array([w[h * 3:(h + 1) * 3].mean() for h in range(NHUB)])
        self.hub_risk_rank = np.argsort(np.argsort(-hub_w)) + 1        # 1 = riskiest
        # dark stores: 6 per hub, 2 per ward
        nds = p.ds_per_hub * NHUB
        self.ds_hub = np.repeat(np.arange(NHUB), p.ds_per_hub)
        self.ds_ward = self.ds_hub * 3 + np.tile(np.repeat(np.arange(3), p.ds_per_hub // 3), NHUB)
        self.app_native = p.households_app_native * hub_share
        self.ref_ds = (self.app_native[self.ds_hub] / p.ds_per_hub)[:, None] * self.pc[None, :]   # [30, 4]
        self.ref_mt = p.households_supermarket * self.pc
        self.ref_mum = p.mumbai_households * self.pc
        tot_hh = p.households_kirana + p.households_app_native + p.households_supermarket + p.mumbai_households
        self.capacity = p.capacity_mult * tot_hh * self.pc
        self.ds_life_ok = (np.arange(A)[None, :] <= (1 - p.ds_min_life_left) * self.SL[:, None])   # [4, A]
        self.nds = nds
        # expiry masks: a unit of age a expires at close when a >= SL - 1 (age SL never sold)
        self.exp_mask = (np.arange(A)[None, :] >= (self.SL[:, None] - 1)) & (self.SL[:, None] <= A - 1)
        self.tail_rate = np.where(self.SL > A - 1, 1.0 / np.maximum(1, self.SL - (A - 1)), 0.0)
        self.long_life = self.SL > A - 1                                   # butter: 15+ tail bin
        # a unit of age >= shelf life can never be sold (used for arrivals after transport)
        self.unsellable = (np.arange(A)[None, :] >= self.SL[:, None]) & (self.SL[:, None] <= A - 1)
        # v2: weather, weekday pattern, festival calendar, hidden local demand level
        self.clim_mean, self.clim_sd = climatology()
        self.dow = p.dow_mult
        self.temp_beta = p.arr("temp_beta")
        self.fest_weeks = festival_weeks()
        self.hub_dmult = p.arr("hub_demand_mult").copy()
        self.M_k = (self.shop_hub[None, :] == np.arange(NHUB)[:, None]).astype(float)     # [5, 480]
        self.M_ds = (self.ds_hub[None, :] == np.arange(NHUB)[:, None]).astype(float)      # [5, 30]

    def _init_state(self):
        p = self.p
        z = lambda *s: np.zeros(s)
        self.kst = z(p.n_kirana, NPROD, A)
        self.kst[:, :, 0] = 0.6 * self.ref_kir
        self.k = self.k_base.copy()
        self.memory = self.ref_kir.copy()
        self.korder = np.ceil(self.ref_kir)                    # last night's orders
        self.dsst = z(self.nds, NPROD, A)
        self.dsst[:, :, 0] = 0.5 * self.ref_ds
        self.ds_smooth = self.ref_ds.copy()
        self.dsorder = np.ceil(self.ref_ds)
        self.mt_w = z(NPROD, A)
        self.mt_w[:, 0] = self.ref_mt
        self.mt_s = z(NPROD, A)
        self.mt_s[:, 0] = 0.5 * self.ref_mt
        self.mt_smooth = self.ref_mt.copy()
        self.mtorder = np.ceil(self.ref_mt)
        self.plant = z(NPROD, A)
        self.plant[:, 0] = 0.3 * (self.ref_kir.sum(0) + self.ref_ds.sum(0) + self.ref_mt + self.ref_mum)
        self.powder = 0.0
        self.powder_batches = []
        self.shortfall = 0.0
        self.working = p.reefers
        self.broken = 0
        self.held = z(NPROD, A)            # Mumbai loads waiting at the plant (flood)
        self.arriving = z(NPROD, A)        # trucks that reached Mumbai yesterday evening
        self.arriving[:, 1] = self.ref_mum
        self.mum = z(NPROD, A)
        self.mum[:, 1] = 0.3 * self.ref_mum
        self.mum_smooth = self.ref_mum.copy()
        self.mumorder = self.ref_mum.copy()
        self.mum_loyal, self.mum_rival, self.mum_loose = p.mumbai_households, 0.0, 0.0
        self.loyal = self.hh0.copy()
        self.migrant = np.zeros(NHUB)
        # the rest of the kirana market (other brands, loose milk): the brand starts at brand_share
        self.rival = self.hh0 * (1 - p.brand_share) / p.brand_share
        self.cash = p.opening_cash
        self.temp_z = 0.0
        self.week_tmax = self.clim_mean[:7].copy()
        self.tmax_today = float(self.week_tmax[0])
        self.events = []                   # injected live events (Engine.inject)
        # regimes
        self.heat = self.fest = self.stress = 0
        self.heat_prev_week = 0
        self.promo_left = 0
        self.promo = 0
        self.hub_failed = np.zeros(NHUB)
        self.flood_today = 0
        # brand state
        self.action = dict(ACTIONS[0])
        self.action.update(forecast=0, margin=0.05, kfirst=0, second=0, divert=0)
        self.plan = 1.05 * (self.ref_kir.sum(0) + self.ref_ds.sum(0) + self.ref_mt + self.ref_mum)
        self.week_orders = []              # daily total orders, last 7 days
        self.mult_last_week = np.ones(NPROD)
        self.thursday = 0
        self.fill_hist = []                # Pune kirana fill by day
        self.week_acc = self._new_week_acc()
        self.t = 0
        self.max_residual = 0.0
        self.hub_fill_share = np.ones(NHUB)
        self.mumbai_short_weeks = 0
        self.weekly_rows = []
        self.reviews = []                  # Monday plans and Thursday reviews (operational log)
        self.min_stock = 0.0

    def _new_week_acc(self):
        return dict(revenue=0.0, cost=0.0, lost=np.zeros(NPROD), kir_dem=0.0, kir_sales=0.0, ds_dem=0.0,
                    ds_sales=0.0, mt_dem=0.0, mt_sales=0.0, mum_dem=0.0, mum_sales=0.0, waste=np.zeros(NPROD),
                    deliv=np.zeros(NPROD), rescue=0)

    # ================================================================ calendar helpers
    def doy(self, t=None):
        return (self.t if t is None else t) % DAYS_PER_YEAR

    def week(self, t=None):
        return self.doy(t) // 7

    def in_eval(self):
        return self.t >= self.warmup_days

    def season(self):
        d = self.doy()
        if d >= 308 or d < 63:
            return 0                       # flush
        if 91 <= d < 182:
            return 1                       # lean
        return 2

    def cal_year(self, t=None) -> int:
        y = (self.t if t is None else t) // DAYS_PER_YEAR
        if self.cal_years:
            return int(self.cal_years[min(y, len(self.cal_years) - 1)])
        return FEST_YEARS[(self.seed + y) % len(FEST_YEARS)]

    def temp_mult(self, tmax):
        """Demand multiplier per product from tmax: exp(beta_p * max(0, tmax - temp_ref))."""
        x = np.maximum(0.0, np.asarray(tmax, float) - self.p.temp_ref)
        return np.exp(np.multiply.outer(x, self.temp_beta))

    def mult(self, heat=None, fest=None, spike=0, tmax=None, dow=None):
        """Demand multiplier per product. Without tmax: the week's mean (what the Monday plan uses)."""
        p = self.p
        fest = self.fest if fest is None else fest
        if p.temp_model:
            tm = self.temp_mult(self.week_tmax if tmax is None else tmax)
            tm = tm.mean(0) if tm.ndim == 2 else tm
        else:
            heat = self.heat if heat is None else heat
            tm = 1 + (p.arr("heat_mult") - 1) * heat
        m = tm * (1 + (p.arr("festival_mult") - 1) * fest)
        if dow is not None:
            m = m * self.dow[dow]
        if spike:
            m = np.array(m, float)
            m[CURD] *= p.festival_mult[CURD]
        return m

    def _week_weather(self):
        """Monday: the week's daily tmax. Synthetic = climatology + AR(1) anomaly (phi from data);
        replaced by real weather when the feed covers the week; injected heat adds boost_c.
        Heat week = at least hot_days days >= hot_c (the definition used on the Open-Meteo data)."""
        p = self.p
        eps = self.rng("temp").standard_normal(7)          # always drawn: keeps the tape fixed
        z, zz = np.empty(7), self.temp_z
        for i in range(7):
            zz = p.temp_phi * zz + np.sqrt(1 - p.temp_phi ** 2) * eps[i]
            z[i] = zz
        self.temp_z = zz
        days = (self.doy() + np.arange(7)) % DAYS_PER_YEAR
        tm = self.clim_mean[days] + self.clim_sd[days] * z
        feed = [self.weather_feed.get(self.t + i) for i in range(7)]
        if all(f is not None for f in feed):
            tm = np.array(feed, float)
        if self.sc.calendar:
            tm = np.where((days >= 126) & (days < 140), np.maximum(self.clim_mean[days], 40.0), self.clim_mean[days])
        forced = bool(self.in_eval() and self.week() in self.sc.heat_weeks)
        if forced:
            tm = tm + p.heat_boost_c
        for i in range(7):
            for e in self._active_events("heat", self.t + i):
                tm[i] += e.get("boost_c", 4.0)
        self.week_tmax = tm
        self.heat = int(int((tm >= p.hot_c).sum()) >= p.hot_days or forced)

    # ================================================================ tick 0: regimes and rival
    def _regimes(self):
        p, wk = self.p, self.week()
        u = self.rng("regime").random(4)
        self.heat_prev_week = self.heat
        if p.temp_model:
            self._week_weather()
        else:
            summer = p.summer_weeks[0] <= wk <= p.summer_weeks[1]
            if self.heat:
                self.heat = int(u[0] < (p.heat_persist_summer if summer else p.heat_persist_other))
            else:
                self.heat = int(u[0] < (p.heat_onset_summer if summer else p.heat_onset_other))
        self.stress = int(u[1] < (p.stress_persist if self.stress else p.stress_onset))
        if p.festival_calendar and self.fest_weeks:
            self.fest = int(wk in self.fest_weeks.get(self.cal_year(), frozenset()))
        else:
            in_win = any(a <= wk <= b for a, b in p.festival_windows)
            self.fest = int(in_win and u[2] < (p.festival_persist if self.fest else p.festival_onset))
        if self.sc.calendar:
            d = self.doy()
            self.heat = int(126 <= d < 140)
            self.fest = int(294 <= d < 315)
            self.stress = 0
        if self.in_eval() and wk in self.sc.heat_weeks:
            self.heat = 1
        if self.promo_left > 0:
            self.promo_left -= 1
        elif u[3] < p.promo_start_p and not self.sc.calendar:
            self.promo_left = p.promo_weeks
        self.promo = int(self.promo_left > 0)

    # ================================================================ tick 1: brand manager
    def observe(self) -> dict:
        fill7 = np.mean(self.fill_hist[-7:]) if self.fill_hist else 1.0
        band = 0 if fill7 < 0.92 else (1 if fill7 < 0.97 else 2)
        return dict(heat=self.heat, fest=self.fest, stress=self.stress, season=self.season(), fill_band=band,
                    highway_cut=int(self.flood_today), fill7=fill7, week=self.week(), t=self.t,
                    plant_stock=self.plant.sum(-1).copy(), cash=self.cash, loyal=self.loyal.sum(),
                    tmax_week=np.array(self.week_tmax, float), thursday=int(self.thursday),
                    orders7=np.mean(self.week_orders[-7:], 0) if self.week_orders else self.plan / 1.05)

    def _monday(self):
        obs = self.observe()
        if self.policy is not None:
            a = self.policy.monday(obs, self)
        else:
            a = dict(forecast=0, margin=0.05, kfirst=0, second=0, divert=0)
        self.action = a
        fc = obs["orders7"].copy()
        m_now = self.mult()
        if a["forecast"] == 1:
            fc = fc * m_now / self.mult_last_week
        self.mult_last_week = m_now
        self.plan = fc * (1 + a["margin"]) * np.asarray(a.get("plan_mult", np.ones(NPROD)), float)
        self.thursday = 0
        self.week_state = obs
        self.reviews.append(dict(t=self.t, kind="Monday", fill_recent=float(obs["fill7"]), heat=self.heat,
                                 fest=self.fest, stress=self.stress, triggered=0, plan_units=float(self.plan.sum()),
                                 **scalar_action(a), applied_second_hubs=float(self.second_drop_hubs().sum()),
                                 applied_kfirst=float(a["kfirst"])))

    def _thursday(self):
        p = self.p
        fill3 = np.mean(self.fill_hist[-3:]) if self.fill_hist else 1.0
        started = self.heat and not self.heat_prev_week
        # guard week 0: the 3-day fill of the start-up days is not a signal (same guard as the .mdl)
        on = p.thursday_check and self.action.get("thursday_rule", 1)        # v2: the agent may switch it off
        self.thursday = int(on and self.t >= 7 and (fill3 < p.thursday_threshold or started))
        self.reviews.append(dict(t=self.t, kind="Thursday", fill_recent=float(fill3), heat=self.heat, fest=self.fest,
                                 stress=self.stress, triggered=self.thursday, plan_units=float(self.plan.sum()),
                                 **scalar_action(self.action),
                                 applied_second_hubs=float(self.second_drop_hubs().sum()),
                                 applied_kfirst=float(self.thursday or self.action["kfirst"])))

    def second_drop_hubs(self):
        if self.thursday:
            s = np.ones(NHUB)
        elif self.action.get("second_hubs") is not None:
            s = np.asarray(self.action["second_hubs"], float)
        else:
            s = (self.hub_risk_rank <= self.action["second"]).astype(float)
        return s * (1 - self.hub_failed)

    def divert_share(self) -> float:
        a = self.action
        return float(a["divert_share"]) if a.get("divert_share") is not None else \
            self.p.mumbai_divert_share * float(a.get("divert", 0))

    # ================================================================ live mode: actuator and events
    def set_action(self, a: dict, replan: bool = True):
        """Actuator: an (approved) plan takes effect from today, mid-week included."""
        new = dict(self.action)
        new.update(a)
        self.action = new
        if replan:
            obs = self.observe()
            fc = obs["orders7"].copy()
            if new.get("forecast", 0) == 1:
                fc = fc * self.mult() / self.mult_last_week
            self.plan = fc * (1 + new.get("margin", 0.05)) * np.asarray(new.get("plan_mult", np.ones(NPROD)), float)

    def inject(self, kind: str, days: int = 7, **kw) -> dict:
        """Start an event now. kinds: heat (boost_c), flood, crunch, hub_failure (hub), promo (weeks),
        reefer_break (n), demand_shift (hub, mult; a hidden change the twin must detect), milk_shortfall
        (share). Returns the event record (the live log shows it)."""
        t = self.t
        ev = dict(kind=kind, start=t, end=t + int(days), **kw)
        if kind == "heat":
            ev.setdefault("boost_c", 4.0)
            dow = t % 7
            self.week_tmax = np.array(self.week_tmax, float)
            self.week_tmax[dow:] += ev["boost_c"]
            self.heat = 1
        elif kind == "promo":
            self.promo_left = max(self.promo_left, int(kw.get("weeks", 2)))
            self.promo = 1
        elif kind == "reefer_break":
            n = min(int(kw.get("n", 10)), int(self.working))
            self.working -= n
            self.broken += n
        elif kind == "demand_shift":
            self.hub_dmult[int(kw["hub"])] *= float(kw.get("mult", 0.9))
        elif kind == "milk_shortfall":
            self.shortfall = min(0.95, self.shortfall + float(kw.get("share", 0.2)))
        elif kind not in ("flood", "crunch", "hub_failure"):
            raise ValueError(kind)
        self.events.append(ev)
        return ev

    def _active_events(self, kind, t=None):
        t = self.t if t is None else t
        return [e for e in self.events if e["kind"] == kind and e["start"] <= t < e["end"]]

    def _gamma(self, stream, shape):
        """Shop-day demand multiplier (gamma, mean 1): Poisson x gamma = negative binomial demand."""
        k = self.p.demand_shape
        if not np.isfinite(k) or k <= 0:
            return np.ones(shape)
        return self.rng(stream).gamma(k, 1.0 / k, shape)

    def _hub(self, x, ds=False):
        """Sum shop (or dark-store) rows into hubs: one matrix product (np.add.at is ~50x slower)."""
        return np.tensordot(self.M_ds if ds else self.M_k, np.asarray(x, float), axes=(1, 0))

    def kiranas_first(self):
        return int(self.thursday or self.action["kfirst"])

    # ================================================================ one day
    def day(self):
        p = self.p
        t = self.t
        dow = t % 7
        d = self.doy()
        ev = self.in_eval()
        if dow == 0:
            self._regimes()
        spike = int(ev and self.week() in self.sc.curd_spike_weeks)
        hf = self.sc.hub_failure
        self.hub_failed = np.zeros(NHUB)
        if ev and hf and hf[1] <= d < hf[1] + hf[2]:
            self.hub_failed[hf[0]] = 1.0
        for e_ in self._active_events("hub_failure"):
            self.hub_failed[int(e_["hub"])] = 1.0
        fl = self.sc.flood
        self.flood_today = int(ev and bool(fl) and fl[0] <= d < fl[0] + fl[1])
        self.flood_day_in = d - fl[0] if self.flood_today else 0
        for e_ in self._active_events("flood"):
            self.flood_today, self.flood_day_in = 1, t - e_["start"]
        rc = self.sc.reefer_crunch
        crunch = int(ev and bool(rc) and rc[0] <= d < rc[0] + rc[1]) or int(bool(self._active_events("crunch")))
        if dow == 0:
            self._monday()
        elif dow == 3:
            self._thursday()
        kfirst = self.kiranas_first()
        second = self.second_drop_hubs()
        self.tmax_today = float(self.week_tmax[dow])
        mult = self.mult(spike=spike, tmax=self.tmax_today, dow=dow)
        L = {}
        stock0 = self.system_stock()
        live = self.log_live
        if live:
            k_open = self.kst.sum((1, 2))
            ref_shop = np.zeros(p.n_kirana)

        # ---------------- tick 2: milk (P1, C5) and Mumbai shelves yesterday's trucks (X1)
        flush, lean = d >= 308 or d < 63, 91 <= d < 182
        season = p.flush_mult if flush else (p.lean_mult if lean else 1.0)
        noise = self.rng("milk").lognormal(-p.milk_noise ** 2 / 2, p.milk_noise)
        milk = p.milk_base * season * (p.heat_milk if self.heat else 1) * (p.stress_milk if self.stress else 1) * \
            noise * (1 - self.shortfall)
        hit = self.flood_today * max(0.0, 1 - p.flood_retained - self.shortfall)
        self.shortfall += hit - (1 - self.flood_today) * self.shortfall / p.collection_recovery
        # arrivals past their shelf life (ordinary trucks, held flood loads) are discarded, not sold
        arr = self.arriving
        transit_exp = arr * self.unsellable
        mum_transit_waste = transit_exp.sum(-1)
        arr = arr - transit_exp
        mum_arrived = arr.sum(-1)                         # P7: Mumbai sales are booked on arrival
        self.mum += arr
        self.arriving = np.zeros((NPROD, A))

        # ---------------- tick 3: plant (P2, P3, P4, P8), Mumbai loads (T1-T4, W1)
        want = np.maximum(0, np.minimum(self.plan - self.plant.sum(-1), self.capacity))
        need = float((want * self.mpu).sum())
        dried = min(p.powder_capacity, max(0.0, milk - need) / p.powder_l_per_kg)
        recon = min(p.powder_capacity, self.powder, max(0.0, need - milk) / p.powder_l_per_kg)
        self.powder_batches.append([t, dried])            # powder keeps a year (P8)
        need_kg = recon
        while need_kg > 1e-12 and self.powder_batches:
            use = min(need_kg, self.powder_batches[0][1])
            self.powder_batches[0][1] -= use
            need_kg -= use
            if self.powder_batches[0][1] <= 1e-12:
                self.powder_batches.pop(0)
        powder_expired = 0.0
        while self.powder_batches and self.powder_batches[0][0] <= t - DAYS_PER_YEAR:
            powder_expired += self.powder_batches.pop(0)[1]
        self.powder = sum(b[1] for b in self.powder_batches)
        avail_milk = milk + (recon - dried) * p.powder_l_per_kg
        if kfirst:          # staples first: milk, then curd, paneer, butter
            prod = np.zeros(NPROD)
            left = avail_milk
            for i in range(NPROD):
                prod[i] = min(want[i], left / self.mpu[i])
                left -= prod[i] * self.mpu[i]
        else:
            prod = want * min(1.0, avail_milk / max(1.0, need))
        self.plant[:, 0] += prod
        # requests (last night's orders)
        kreq = self.korder * (1 - self.hub_failed[self.shop_hub])[:, None]
        dsreq = self.dsorder
        mumreq = self.mumorder * (1 - self.divert_share())
        req = np.stack([kreq.sum(0), dsreq.sum(0), self.mtorder, mumreq])          # [4 channels, 4 products]
        avail = self.plant.sum(-1)
        cw = self.action.get("chan_w")
        if kfirst:
            give = np.zeros_like(req)
            left = avail.copy()
            for c in range(4):
                give[c] = np.minimum(req[c], left)
                left -= give[c]
        elif cw is not None:                   # v2 lever: channel priority weights per product
            give = waterfill(req, avail, np.asarray(cw, float))
        else:
            f = np.minimum(1.0, avail / np.maximum(1e-9, req.sum(0)))
            give = req * f
        # age picking: Mumbai youngest, dark stores fresh batches, kiranas and MT oldest
        mum_take = take_youngest(self.plant, give[3])
        self.plant -= mum_take
        eligible = self.plant * self.ds_life_ok
        ds_take = take_oldest(eligible, give[1])
        self.plant -= ds_take
        give[1] = ds_take.sum(-1)
        k_take = take_oldest(self.plant, give[0])
        self.plant -= k_take
        mt_take = take_oldest(self.plant, give[2])
        self.plant -= mt_take
        # Mumbai: reefers (T1-T4) and highway (W1, W3)
        fail_p = p.reefer_fail_crunch if crunch else p.reefer_fail
        r_ = self.rng("reefer")
        fails = r_.binomial(self.working, fail_p)
        reps = r_.binomial(self.broken, 1.0 / p.repair_days)
        self.working += reps - fails
        self.broken += fails - reps
        load = mum_take + self.held
        self.held = np.zeros((NPROD, A))
        tot = load.sum()
        cold_cap = self.working * p.reefer_load
        if self.flood_today:
            day_in = self.flood_day_in
            route = 0.0 if day_in < p.old_highway_cut_days else p.old_highway_share
        else:
            route = 1.0
        can_go = min(tot, (cold_cap + p.ordinary_capacity) * route)
        go_share = can_go / tot if tot > 0 else 0.0
        go = load * go_share
        wait_plant = 0.0
        if route == 1.0:                       # not a flood: excess beyond trucks waits at the plant
            back = load - go
            self.plant += back
            wait_plant = back.sum()
        else:
            self.held = load - go                # flood: loads held for the road, spoil 8 %/day
        cold = min(go.sum(), cold_cap)
        ordinary = go.sum() - cold
        if ordinary > 0:                       # ordinary trucks lose 1 day of shelf life (T4)
            o = go * (ordinary / go.sum())
            go = go - o + shift_ages(o, np.full(NPROD, p.ordinary_life_loss_days, int), self.long_life)
        held_spoil = self.held * p.held_spoil
        self.held -= held_spoil
        self.mum_dispatch = go
        reefer_trips = cold / p.reefer_load
        ordinary_trips = ordinary / p.reefer_load

        # ---------------- tick 4: hubs ration, split drops, draw late routes (U2-U5, U9)
        hub_req = np.zeros((NHUB, NPROD))
        np.add.at(hub_req, self.shop_hub, kreq)
        fill_p = np.where(req[0] > 0, give[0] / np.maximum(1e-9, req[0]), 1.0)     # same rule for all hubs
        short = fill_p < 1 - 1e-9
        hw = self.action.get("hub_w")
        if hw is not None and short.any():   # v2 lever: hub priority weights per product
            alloc_h = waterfill(hub_req, give[0], np.asarray(hw, float))
            fill_hp = np.where(hub_req > 0, alloc_h / np.maximum(1e-9, hub_req), 1.0)
            qty = np.where(short[None, :], np.floor(kreq * fill_hp[self.shop_hub]), kreq)
        else:
            qty = np.where(short[None, :], np.floor(kreq * fill_p[None, :]), kreq)
        tot_q = qty.sum(0)
        k_take_tot = k_take.sum(-1)
        # whole units; leftover from flooring returns to plant stock
        scale = np.where(k_take_tot > 0, np.minimum(1.0, tot_q / np.maximum(1e-9, k_take_tot)), 0.0)
        k_ages = k_take / np.maximum(1e-9, k_take_tot)[:, None]                      # age mix per product
        leftover = k_take * (1 - scale)[:, None]
        self.plant += leftover
        ship = qty[:, :, None] * k_ages[None, :, :]                                   # [480, 4, A]
        push = self.action.get("push")
        if push is not None and np.any(np.asarray(push, float) > 0):   # v2 lever: van top-up per hub
            ex = np.floor(kreq * np.asarray(push, float)[self.shop_hub][:, None]) * (~short)[None, :]
            et = ex.sum(0)
            sc_ = np.where(et > 0, np.minimum(1.0, self.plant.sum(-1) / np.maximum(1e-9, et)), 0.0)
            ex = np.floor(ex * sc_[None, :])
            x_take = take_oldest(self.plant, ex.sum(0))
            self.plant -= x_take
            xa = x_take / np.maximum(1e-9, x_take.sum(-1))[:, None]
            ship = ship + ex[:, :, None] * xa[None, :, :]
            qty = qty + ex
        sd = second[self.shop_hub]
        dawn = ship * (1 - p.second_drop_share * sd)[:, None, None]
        after = ship - dawn
        p_late = (p.p_late_heat if self.heat else p.p_late_normal) * p.arr("lateness_mult")
        late_routes = self.rng("late").random((NHUB, p.routes_per_hub)) < p_late[:, None]
        late = late_routes[self.shop_hub, self.shop_route] & (ship.sum((1, 2)) > 0)

        # ---------------- tick 5: on-time vans (R1)
        refused = np.zeros((NPROD, A))
        delivered = np.zeros((p.n_kirana, NPROD))

        def accept(load_):
            nonlocal refused
            free = np.maximum(0.0, self.fridge - vol(self.kst, self.fv))
            lv = vol(load_, self.fv)
            fit = np.where(lv > 0, np.minimum(1.0, free / np.maximum(1e-9, lv)), 1.0)
            acc = load_ * fit[:, None, None]
            refused += (load_ - acc).sum(0)
            if live:
                ref_shop[:] += (load_ - acc).sum((1, 2))
            self.kst += acc
            return acc.sum(-1)

        on_time_load = dawn * (~late)[:, None, None]
        acc_dawn = accept(on_time_load)
        delivered += acc_dawn

        # ---------------- tick 6: morning customers (R3, R4); morning spill to the app (Q2)
        dk = self.rng("dem_k")
        hh = self.loyal[self.shop_hub] * self.share
        lam = hh[:, None] * self.pc[None, :] * mult[None, :] * self.hub_dmult[self.shop_hub][:, None] * \
            self._gamma("g_k", (p.n_kirana, NPROD))
        demand_m = dk.poisson(lam * self.ms[None, :]).astype(float)
        sold_m = np.minimum(demand_m, self.kst.sum(-1))
        self.kst -= take_oldest(self.kst, sold_m)
        lost_m = demand_m - sold_m
        bs = self.rng("beh_spill")
        spill_m = np.minimum(lost_m, bs.binomial(np.round(lost_m).astype(int), p.spill_share).astype(float))

        # ---------------- tick 7: late vans (R1, R2)
        acc_late = accept(dawn * late[:, None, None])
        delivered += acc_late
        raise_k = late & (self.rng("beh_late").random(p.n_kirana) < p.p_k_late)
        self.k += p.k_late_step * raise_k

        # ---------------- tick 7b: dark stores, dawn drop and morning orders (Q1, Q2), before any outage
        dd = self.rng("dem_ds")
        app_hh = self.app_native + self.migrant
        lam_ds = (app_hh[self.ds_hub] / p.ds_per_hub)[:, None] * self.pc[None, :] * mult[None, :] * \
            self.hub_dmult[self.ds_hub][:, None] * self._gamma("g_ds", (self.nds, NPROD))
        spill_hub_m = np.zeros((NHUB, NPROD))
        np.add.at(spill_hub_m, self.shop_hub, spill_m)
        app_m = dd.poisson(lam_ds * self.ms[None, :]).astype(float)
        sp_m = spill_hub_m[self.ds_hub] / p.ds_per_hub
        ds_share = np.where(dsreq.sum(0) > 0, dsreq / np.maximum(1e-9, dsreq.sum(0)), 1.0 / self.nds)
        van = ds_share[:, :, None] * ds_take[None, :, :]                             # [30, 4, A]
        # v2 lever: extra cold room rented at the apps; scalar, or per hub x product [5, 4]
        room_mult = np.asarray(self.action.get("ds_room_mult", 1.0), float)
        room_mult = room_mult[self.ds_hub] if room_mult.ndim == 2 else room_mult
        room_ds = p.ds_room_days * self.ref_ds * room_mult
        free = np.maximum(0.0, room_ds - self.dsst.sum(-1))
        dawn_q = np.minimum(van.sum(-1), free)
        dawn_part = van * np.where(van.sum(-1) > 0, dawn_q / np.maximum(1e-9, van.sum(-1)), 0)[:, :, None]
        self.dsst += dawn_part
        van -= dawn_part
        dm = app_m + sp_m
        ds_sold_m = np.minimum(dm, self.dsst.sum(-1))
        self.dsst -= take_oldest(self.dsst, ds_sold_m)

        # ---------------- tick 8: power cuts, dead-fridge ageing (G1, G2, R10, Q5)
        pc_ = p.p_cut_heat if self.heat else p.p_cut_normal
        rc_ = self.rng("cut")
        cut = rc_.random(NWARD) < cut_chance(pc_, self.weakness)
        lo, hi = p.cut_hours_heat if self.heat else p.cut_hours_normal
        hours = np.where(cut, rc_.uniform(lo, hi, NWARD), 0.0)
        h_shop = hours[self.shop_ward]
        dead = np.where(self.battery, np.maximum(0.0, h_shop - p.battery_hours), h_shop)
        sour_k = self._dead_fridge("kst", dead, self.rng("sour_k"))
        dead_ds = np.maximum(0.0, hours[self.ds_ward] - p.ds_backup_hours)
        sour_ds = self._dead_fridge("dsst", dead_ds, self.rng("sour_ds"))

        # ---------------- tick 9: second drop (R1)
        acc_after = accept(after)
        delivered += acc_after

        # ---------------- tick 10: afternoon customers, spill (R3, R4)
        demand_a = dk.poisson(lam * (1 - self.ms)[None, :]).astype(float)
        sold_a = np.minimum(demand_a, self.kst.sum(-1))
        self.kst -= take_oldest(self.kst, sold_a)
        lost_a = demand_a - sold_a
        k_dem = demand_m + demand_a
        k_sold = sold_m + sold_a
        k_lost = lost_m + lost_a
        spill_a = np.minimum(lost_a, bs.binomial(np.round(lost_a).astype(int), p.spill_share).astype(float))
        self.plant += refused                                                       # P5 same day

        # ---------------- tick 11: modern trade (M1-M3) and Mumbai sales (X2)
        self.mt_w += mt_take
        room = np.maximum(0.0, p.mt_shelf_days * self.ref_mt - self.mt_s.sum(-1))
        move = take_oldest(self.mt_w, np.minimum(p.mt_release * self.mt_w.sum(-1), room))
        self.mt_w -= move
        self.mt_s += move
        mt_dem = self.rng("dem_mt").poisson(self.ref_mt * mult).astype(float)
        mt_sold = np.minimum(mt_dem, self.mt_s.sum(-1))
        self.mt_s -= take_oldest(self.mt_s, mt_sold)
        mt_lost = mt_dem - mt_sold
        mmult = 1 + p.mumbai_damping * (mult - 1)
        mum_dem = self.rng("dem_mum").poisson(self.mum_loyal * self.pc * mmult).astype(float)
        mum_sold = np.minimum(mum_dem, self.mum.sum(-1))
        self.mum -= take_oldest(self.mum, mum_sold)
        mum_lost = mum_dem - mum_sold

        # ---------------- tick 12: dark stores, afternoon drop (after the outage) and afternoon orders (Q1, Q2)
        spill_hub_a = np.zeros((NHUB, NPROD))
        np.add.at(spill_hub_a, self.shop_hub, spill_a)
        app_a = dd.poisson(lam_ds * (1 - self.ms)[None, :]).astype(float)
        sp_a = spill_hub_a[self.ds_hub] / p.ds_per_hub
        free = np.maximum(0.0, room_ds - self.dsst.sum(-1))
        ac_q = np.minimum(van.sum(-1), free)
        ac_part = van * np.where(van.sum(-1) > 0, ac_q / np.maximum(1e-9, van.sum(-1)), 0)[:, :, None]
        self.dsst += ac_part
        van -= ac_part
        self.plant += van.sum(0)                                                    # unsent batches stay home
        ds_deliv = dawn_part.sum(-1) + ac_part.sum(-1)
        da = app_a + sp_a
        ds_sold_a = np.minimum(da, self.dsst.sum(-1))
        self.dsst -= take_oldest(self.dsst, ds_sold_a)
        ds_dem = dm + da
        ds_sold = ds_sold_m + ds_sold_a
        ds_lost = ds_dem - ds_sold
        app_own = app_m + app_a
        app_lost = ds_lost * np.where(ds_dem > 0, app_own / np.maximum(1e-9, ds_dem), 0)
        spill_p = spill_m.sum(0) + spill_a.sum(0)          # kirana lost units re-tried at the app

        # ---------------- tick 13: trucks reach Mumbai (W2); shelved tomorrow at tick 2
        self.arriving = go

        # ---------------- tick 14: close (R5, R6, R9, R12, U7, Q3, M4, P6, P7, X3)
        k_exp = self._expire("kst")
        ds_exp = self._expire("dsst")
        mt_exp = self._expire("mt_s") + self._expire("mt_w")
        mum_exp = self._expire("mum")
        plant_exp = self._expire("plant")
        held_exp = self._expire("held")
        k_waste = k_exp + sour_k                          # [480, 4]
        ds_waste = ds_exp + sour_ds                       # [30, 4]
        held0 = self.kst.sum(-1) + k_sold + k_waste       # stock that was on hand during the day
        waste_share = k_waste.sum(1) / np.maximum(1.0, held0.sum(1))
        heavy = (waste_share > p.heavy_waste_share) & (self.rng("beh_waste").random(p.n_kirana) < p.p_k_waste)
        self.k -= p.k_waste_step * heavy
        self.k = self.k_base + (1 - p.k_decay) * (self.k - self.k_base)
        self.k = np.clip(self.k, p.k_min, p.k_max)
        returned_units = k_exp * p.returns_policy
        mum_vis = mum_lost.sum() / p.units_per_visit
        nv = int(round(mum_vis))
        bm = self.rng("beh_mum")
        to_r = bm.binomial(nv, min(1.0, p.p_mum_rival * (1 + self.promo)))
        to_l = bm.binomial(max(0, nv - to_r), p.p_mum_loose)
        back_r = bm.binomial(int(round(self.mum_rival)), p.p_mum_return)
        back_l = bm.binomial(int(round(self.mum_loose)), p.p_mum_return)
        to_r, to_l = min(to_r, self.mum_loyal), min(to_l, self.mum_loyal - to_r)
        self.mum_loyal += back_r + back_l - to_r - to_l
        self.mum_rival += to_r - back_r
        self.mum_loose += to_l - back_l

        # ---------------- tick 15: hub notices (U8) and R11
        # U8 is shipped / ordered: units the shop's own full fridge refused are not rationing, and a
        # failed hub (U9) sends no rationing notice at all.
        hub_ord = np.zeros(NHUB)
        hub_ship = np.zeros(NHUB)
        np.add.at(hub_ord, self.shop_hub, self.korder.sum(1))
        np.add.at(hub_ship, self.shop_hub, qty.sum(1))
        self.hub_fill_share = np.where(hub_ord > 0, np.minimum(1.0, hub_ship / np.maximum(1e-9, hub_ord)), 1.0)
        notice = (self.hub_fill_share < 0.999) & (self.hub_failed == 0)
        rationed = notice[self.shop_hub] & (self.rng("beh_ration").random(p.n_kirana) < p.p_k_ration)
        self.k = np.clip(self.k + p.k_ration_step * rationed, p.k_min, p.k_max)

        # ---------------- tick 16: orders (R7, U1, Q4, M5, X4)
        seen = k_sold + p.lost_weight * k_lost
        self.memory = p.memory * self.memory + (1 - p.memory) * seen
        f = 0.5 * seen + 0.5 * self.memory
        fc = f * self.cover[None, :]
        stock_now = self.kst.sum(-1)
        want_o = kirana_order(self.k[:, None], f, self.cover[None, :], stock_now)
        # tomorrow's drops: Monday resets them (the new plan is not known yet); on Wednesday night
        # the Thursday check is anticipated, since its inputs (3-day fill incl. today) are known now
        if (t + 1) % 7 == 0:
            second_tomorrow = np.zeros(NHUB)
        elif (t + 1) % 7 == 3:
            pf = k_sold.sum() / max(1.0, k_dem.sum())
            f3 = np.mean(self.fill_hist[-2:] + [pf])
            started = self.heat and not self.heat_prev_week
            fire = p.thursday_check and self.action.get("thursday_rule", 1) and t + 1 >= 7 and \
                (f3 < p.thursday_threshold or started)
            second_tomorrow = (np.ones(NHUB) if fire else second) * (1 - self.hub_failed)
        else:
            second_tomorrow = second
        free_v = np.maximum(0.0, self.fridge - vol(self.kst, self.fv)) + \
            second_tomorrow[self.shop_hub] * (sold_m * self.fv).sum(1)
        wv = (want_o * self.fv).sum(1)
        capf = np.where(wv > free_v, free_v / np.maximum(1e-9, wv), 1.0)
        self.korder = np.floor(want_o * capf[:, None])
        self.ds_smooth = p.ds_smoothing * ds_dem + (1 - p.ds_smoothing) * self.ds_smooth
        self.dsorder = np.maximum(0.0, np.ceil(p.ds_cover * self.ds_smooth - self.dsst.sum(-1)))
        mt_seen = mt_sold + p.mt_seen_lost * mt_lost
        self.mt_smooth = p.mt_smoothing * mt_seen + (1 - p.mt_smoothing) * self.mt_smooth
        self.mtorder = np.maximum(0.0, np.ceil(p.mt_cover * self.mt_smooth - (self.mt_w.sum(-1) + self.mt_s.sum(-1))))
        self.mum_smooth = 0.5 * mum_dem + 0.5 * self.mum_smooth
        road = self.arriving.sum(-1) + self.held.sum(-1)
        self.mumorder = np.maximum(0.0, (p.mumbai_cover + p.mumbai_counts_road) * self.mum_smooth -
                                   self.mum.sum(-1) - p.mumbai_counts_road * road)
        tot_orders = self.korder.sum(0) + self.dsorder.sum(0) + self.mtorder + \
            self.mumorder * (1 - self.divert_share())
        self.week_orders = (self.week_orders + [tot_orders])[-7:]

        # ---------------- tick 17: households (H1-H5)
        hub_klost = np.zeros(NHUB)
        np.add.at(hub_klost, self.shop_hub, k_lost.sum(1))
        hub_kdem = np.zeros(NHUB)
        hub_ksold = np.zeros(NHUB)
        np.add.at(hub_kdem, self.shop_hub, k_dem.sum(1))
        np.add.at(hub_ksold, self.shop_hub, k_sold.sum(1))
        hub_fill = np.where(hub_kdem > 0, hub_ksold / np.maximum(1e-9, hub_kdem), 1.0)
        hub_applost = np.zeros(NHUB)
        np.add.at(hub_applost, self.ds_hub, app_lost.sum(1))
        kv = np.round(hub_klost / p.units_per_visit).astype(int)
        av = np.round(hub_applost / p.units_per_visit).astype(int)
        bh = self.rng("beh_hh")
        to_app = bh.binomial(kv, p.p_to_app)
        to_riv = bh.binomial(kv - to_app, min(1.0, p.p_to_rival * (1 + self.promo)))
        s = 1 / (1 + np.exp(-(hub_fill - p.winback_mid) / p.winback_width))
        app_back = np.minimum(bh.binomial(av, p.p_app_return), self.migrant)
        win = bh.binomial(np.round(self.migrant - app_back).astype(int).clip(0), p.p_winback * s)
        riv_back = bh.binomial(np.round(self.rival).astype(int), p.p_rival_return)
        to_app = np.minimum(to_app, self.loyal)
        to_riv = np.minimum(to_riv, self.loyal - to_app)
        self.loyal += app_back + win + riv_back - to_app - to_riv
        self.migrant += to_app - app_back - win
        self.rival += to_riv - riv_back

        # ---------------- tick 18: cash (P6, P7)
        wp = p.wholesale
        accepted = delivered.sum(0)
        mum_arr = mum_arrived
        revenue = float((wp * (accepted + ds_deliv.sum(0) + mt_take.sum(-1) + mum_arr)).sum())
        credit = float((wp * (mt_exp + returned_units.sum(0))).sum())
        revenue -= credit
        sc_ = p.scale
        cost_milk = float((prod * self.mpu).sum() * p.milk_cost * sc_)
        cost_proc = float((prod * p.arr("processing")).sum() * sc_)
        trips = p.routes_per_hub * p.route_trip_cost * float(((1 + second) * (1 - self.hub_failed)).sum())
        cost = cost_milk + cost_proc + trips + p.ds_trip_cost + p.mt_trip_cost + \
            reefer_trips * p.reefer_trip_cost + ordinary_trips * p.ordinary_trip_cost + \
            p.battery_share * p.real_shops * p.battery_cost + p.holding_cost * sc_ * float(self.plant.sum()) + \
            p.ds_room_cost * float((np.maximum(0.0, room_mult - 1.0) * p.ds_room_days * self.ref_ds).sum())
        self.cash += revenue - cost
        # each lost customer counted once: a kirana customer who spills to the app is counted at the
        # dark store (lost there only if the app is out too), not also at the kirana
        lost_all = (k_lost.sum(0) - spill_p) + ds_lost.sum(0) + mt_lost + mum_lost

        # ---------------- end of day: age everything one day
        for name in ("kst", "dsst", "mt_w", "mt_s", "mum", "plant", "held", "arriving"):
            self._age(name)

        # ---------------- checks: units in = units out + waste (whole system)
        stock1 = self.system_stock()
        sold_all = k_sold.sum(0) + ds_sold.sum(0) + mt_sold + mum_sold
        waste_all = k_waste.sum(0) + ds_waste.sum(0) + mt_exp + mum_exp + plant_exp + held_exp + \
            held_spoil.sum(-1) + mum_transit_waste
        resid = stock0["total"] + prod - sold_all - waste_all - stock1["total"]
        self.max_residual = max(self.max_residual, float(np.abs(resid).max()))
        self.min_stock = min(self.min_stock, *(float(getattr(self, n).min()) for n in
                                               ("kst", "dsst", "mt_w", "mt_s", "mum", "plant", "held", "arriving")))

        # ---------------- logs
        pune_fill = k_sold.sum() / max(1.0, k_dem.sum())
        self.fill_hist = (self.fill_hist + [pune_fill])[-14:]
        hub_waste = np.zeros(NHUB)
        np.add.at(hub_waste, self.shop_hub, k_waste.sum(1))
        ward_waste = np.bincount(self.shop_ward, weights=k_waste.sum(1), minlength=NWARD)
        lg = self.log
        i = t
        lg["heat"][i], lg["festival"][i], lg["stress"][i], lg["flood"][i] = self.heat, self.fest, self.stress, \
            self.flood_today
        lg["promo"][i], lg["season"][i], lg["thursday"][i], lg["kfirst"][i] = self.promo, self.season(), \
            self.thursday, kfirst
        lg["milk"][i], lg["milk_avail"][i], lg["powder"][i] = milk, avail_milk, self.powder
        lg["powder_dried"][i], lg["powder_used"][i], lg["powder_expired"][i] = dried, recon, powder_expired
        lg["production"][i] = prod
        lg["plan"][i] = self.plan
        lg["plant_stock"][i] = self.plant.sum(-1)
        lg["plant_waste"][i] = plant_exp
        lg["kir_dem_p"][i], lg["kir_sold_p"][i], lg["kir_waste_p"][i] = k_dem.sum(0), k_sold.sum(0), k_waste.sum(0)
        lg["ds_dem_p"][i], lg["ds_sold_p"][i], lg["ds_waste_p"][i] = ds_dem.sum(0), ds_sold.sum(0), \
            ds_waste.sum(0)
        lg["mt_dem_p"][i], lg["mt_sold_p"][i], lg["mt_waste_p"][i] = mt_dem, mt_sold, mt_exp
        lg["mum_dem_p"][i], lg["mum_sold_p"][i], lg["mum_waste_p"][i] = mum_dem, mum_sold, mum_exp + held_exp + \
            held_spoil.sum(-1) + mum_transit_waste
        lg["mum_transit_waste_p"][i] = mum_transit_waste
        lg["mum_shelf_waste_p"][i] = mum_exp
        lg["spill_p"][i] = spill_p
        lg["kir_sour_p"][i], lg["ds_sour_p"][i] = sour_k.sum(0), sour_ds.sum(0)
        lg["milk_noise"][i], lg["crunch"][i], lg["hub_fail"][i] = noise, crunch, float(self.hub_failed.any())
        lg["kir_deliv_p"][i], lg["ds_deliv_p"][i], lg["mt_deliv_p"][i], lg["mum_arr_p"][i] = accepted, \
            ds_deliv.sum(0), mt_take.sum(-1), mum_arr
        lg["refused_p"][i] = refused.sum(-1)
        lg["orders_p"][i] = tot_orders
        lg["mum_wait_plant"][i] = wait_plant
        lg["mum_held"][i] = self.held.sum()
        lg["reefers"][i], lg["route"][i] = self.working, route
        lg["reefer_trips"][i], lg["ordinary_trips"][i] = reefer_trips, ordinary_trips
        lg["mum_loyal"][i], lg["mum_rival"][i], lg["mum_loose"][i] = self.mum_loyal, self.mum_rival, self.mum_loose
        lg["revenue"][i], lg["cost"][i], lg["cash"][i] = revenue, cost, self.cash
        lg["lost_p"][i] = lost_all
        lg["reward"][i] = revenue - cost - float((p.gross_margin * lost_all).sum())
        lg["h_kir_dem"][i] = hub_kdem
        lg["h_kir_sold"][i] = hub_ksold
        lg["h_kir_waste"][i] = hub_waste
        h = lambda x: np.bincount(self.shop_hub, weights=x, minlength=NHUB)
        lg["h_kir_deliv"][i] = h(delivered.sum(1))
        lg["h_kir_ordered"][i] = hub_ord
        lg["h_kir_stock"][i] = h(self.kst.sum((1, 2)))
        lg["h_kir_dem_curd"][i] = h(k_dem[:, CURD])
        lg["h_kir_sold_curd"][i] = h(k_sold[:, CURD])
        lg["h_caution"][i] = h(self.k) / self.n_shops_hub
        lg["h_second"][i] = second
        lg["h_failed"][i] = self.hub_failed
        lg["h_late"][i] = h(late.astype(float)) / self.n_shops_hub
        lg["h_cut"][i] = np.array([cut[j * 3:(j + 1) * 3].mean() for j in range(NHUB)])
        lg["h_cut_hours"][i] = np.array([hours[j * 3:(j + 1) * 3].mean() for j in range(NHUB)])
        lg["h_loyal"][i], lg["h_migrant"][i], lg["h_rival"][i] = self.loyal, self.migrant, self.rival
        hd = lambda x: np.bincount(self.ds_hub, weights=x, minlength=NHUB)
        lg["h_ds_dem"][i], lg["h_ds_sold"][i] = hd(ds_dem.sum(1)), hd(ds_sold.sum(1))
        lg["h_ds_waste"][i] = hd(ds_waste.sum(1))
        lg["h_spill"][i] = spill_hub_m.sum(1) + spill_hub_a.sum(1)
        lg["h_fill_share"][i] = self.hub_fill_share
        lg["w_waste"][i] = ward_waste
        lg["w_dem"][i] = np.bincount(self.shop_ward, weights=k_dem.sum(1), minlength=NWARD)
        lg["w_sold"][i] = np.bincount(self.shop_ward, weights=k_sold.sum(1), minlength=NWARD)
        lg["w_cut"][i] = cut
        lg["w_cut_hours"][i] = hours
        lg["tmax"][i] = self.tmax_today
        H = self._hub
        lg["hp_kir_sold"][i], lg["hp_kir_dem"][i], lg["hp_kir_lost"][i] = H(k_sold), H(k_dem), H(k_lost)
        lg["hp_kir_deliv"][i], lg["hp_kir_req"][i], lg["hp_kir_order"][i] = H(delivered), H(kreq), H(self.korder)
        lg["hp_kir_so"][i] = H((k_lost > 0).astype(float)) / self.n_shops_hub[:, None]
        lg["hp_kir_waste"][i], lg["hp_kir_stock"][i] = H(k_waste), H(self.kst.sum(-1))
        lg["hp_ds_sold"][i], lg["hp_ds_dem"][i], lg["hp_ds_lost"][i] = H(ds_sold, 1), H(ds_dem, 1), H(ds_lost, 1)
        lg["hp_ds_deliv"][i], lg["hp_ds_order"][i] = H(ds_deliv, 1), H(self.dsorder, 1)
        lg["hp_ds_so"][i] = H((ds_lost > 0).astype(float), 1) / p.ds_per_hub
        lg["hp_ds_waste"][i], lg["hp_ds_stock"][i] = H(ds_waste, 1), H(self.dsst.sum(-1), 1)
        if self.log_shops:
            self.shop_log["sold"][i] = k_sold.sum(1)
            self.shop_log["demand"][i] = k_dem.sum(1)
            self.shop_log["waste"][i] = k_waste.sum(1)
            self.shop_log["stock"][i] = self.kst.sum((1, 2))
            self.shop_log["caution"][i] = self.k
            self.shop_log["late"][i] = late
        if live:                                    # values already computed above; no RNG draws
            lv = self.live
            shipped = ship.sum((1, 2))
            for k, v in (("deliv_dawn", acc_dawn.sum(1)), ("deliv_late", acc_late.sum(1)),
                         ("deliv_after", acc_after.sum(1)), ("shipped", shipped), ("refused", ref_shop),
                         ("dem_m", demand_m.sum(1)), ("sold_m", sold_m.sum(1)), ("dem_a", demand_a.sum(1)),
                         ("sold_a", sold_a.sum(1)), ("spill", spill_m.sum(1) + spill_a.sum(1)),
                         ("sour", sour_k.sum(1)), ("waste", k_waste.sum(1)), ("stock_open", k_open),
                         ("stock_close", self.kst.sum((1, 2))), ("caution", self.k), ("late", late),
                         ("order", self.korder.sum(1))):
                lv["shop"][k][i] = v
            rix = self.shop_hub * p.routes_per_hub + self.shop_route
            nr = NHUB * p.routes_per_hub
            lv["route"]["late"][i] = late_routes.reshape(-1)
            lv["route"]["load"][i] = np.bincount(rix, weights=shipped, minlength=nr)
            lv["route"]["load_after"][i] = np.bincount(rix, weights=after.sum((1, 2)), minlength=nr)
            for k, v in (("deliv_dawn", dawn_part.sum((1, 2))), ("deliv_after", ac_part.sum((1, 2))),
                         ("dem", ds_dem.sum(1)), ("sold", ds_sold.sum(1)), ("lost", ds_lost.sum(1)),
                         ("waste", ds_waste.sum(1)), ("sour", sour_ds.sum(1)), ("stock_close", self.dsst.sum((1, 2))),
                         ("dead_hours", dead_ds), ("spill_in", (sp_m + sp_a).sum(1))):
                lv["ds"][k][i] = v
            for k, v in (("shipped_dawn", h(dawn.sum((1, 2)))), ("shipped_after", h(after.sum((1, 2)))),
                         ("refused", h(ref_shop)), ("requested", hub_req.sum(1)), ("rationed", notice)):
                lv["hub"][k][i] = v
            for k, v in (("ds_take", ds_take.sum()), ("mt_take", mt_take.sum()), ("mum_take", mum_take.sum()),
                         ("mum_go_cold", cold), ("mum_go_ordinary", ordinary), ("mum_held_spoil", held_spoil.sum()),
                         ("mum_shelf", self.mum.sum()), ("reefers_broken", self.broken)):
                lv["city"][k][i] = v
            lv["city"]["fill_p"][i] = fill_p
        # weekly accumulation for the learner
        wa = self.week_acc
        wa["revenue"] += revenue
        wa["cost"] += cost
        wa["lost"] += lost_all
        wa["kir_dem"] += k_dem.sum()
        wa["kir_sales"] += k_sold.sum()
        wa["mum_dem"] += mum_dem.sum()
        wa["mum_sales"] += mum_sold.sum()
        wa["rescue"] = max(wa["rescue"], kfirst)
        if dow == 6:
            r = wa["revenue"] - wa["cost"] - float((p.gross_margin * wa["lost"]).sum())
            obs_next = self.observe()
            self.weekly_rows.append(dict(t=t, week=self.week(), year=t // DAYS_PER_YEAR, reward=r,
                                         profit=wa["revenue"] - wa["cost"],
                                         kir_fill=wa["kir_sales"] / max(1, wa["kir_dem"]),
                                         mum_fill=wa["mum_sales"] / max(1, wa["mum_dem"]),
                                         rescue=wa["rescue"], **scalar_action(self.action),
                                         heat=self.heat, fest=self.fest, stress=self.stress))
            if self.policy is not None and hasattr(self.policy, "week_end"):
                self.policy.week_end(r, obs_next, self)
            self.week_acc = self._new_week_acc()
        self.t += 1

    # the dead-fridge rule shared by kiranas (R10) and dark stores (Q5)
    def _dead_fridge(self, name, dead_hours, rng):
        S = getattr(self, name)
        u = rng.random((S.shape[0], NPROD))            # always drawn: keeps the souring tape fixed
        if not np.any(dead_hours > 0):
            return np.zeros(S.shape[:2])
        e = self.rate4h[None, :] * dead_hours[:, None] / 4.0                 # shelf-life days lost
        k = np.floor(e).astype(int) + (u < (e - np.floor(e)))
        before = S.sum(2)
        S2 = shift_ages(S, k, self.long_life)
        sour_mask = np.arange(A)[None, None, :] >= (self.SL[None, :, None])
        sour_mask &= (self.SL[None, :, None] <= A - 1)
        S2 = np.where(sour_mask, 0.0, S2)
        setattr(self, name, S2)
        return before - S2.sum(2)                                            # per row [N, 4]

    def _expire(self, name):
        S = getattr(self, name)
        e = S * self.exp_mask
        tail = S[..., A - 1] * self.tail_rate
        S -= e
        S[..., A - 1] -= tail
        return e.sum(-1) + tail                     # [N, 4] for actor arrays, [4] for aggregates

    def _age(self, name):
        S = getattr(self, name)
        last = S[..., A - 1].copy()
        S[..., 1:] = S[..., :-1].copy()
        S[..., 0] = 0.0
        S[..., A - 1] += last * (self.SL > A - 1)          # only the butter tail stays in the last bin

    def system_stock(self):
        tot = self.kst.sum((0, 2)) + self.dsst.sum((0, 2)) + self.mt_w.sum(-1) + self.mt_s.sum(-1) + \
            self.mum.sum(-1) + self.plant.sum(-1) + self.held.sum(-1) + self.arriving.sum(-1)
        return dict(total=tot, kst=self.kst.sum((0, 2)))

    # ================================================================ logs and run
    def _alloc_logs(self):
        T = self.days
        sc = ["heat", "festival", "stress", "flood", "promo", "season", "thursday", "kfirst", "milk", "milk_avail",
              "powder", "powder_dried", "powder_used", "powder_expired", "mum_wait_plant", "mum_held", "reefers", "route", "reefer_trips", "ordinary_trips",
              "mum_loyal", "mum_rival", "mum_loose", "revenue", "cost", "cash", "reward", "milk_noise", "crunch",
              "hub_fail"]
        pr = ["production", "plan", "plant_stock", "plant_waste", "kir_dem_p", "kir_sold_p", "kir_waste_p",
              "ds_dem_p", "ds_sold_p", "ds_waste_p", "mt_dem_p", "mt_sold_p", "mt_waste_p", "mum_dem_p",
              "mum_sold_p", "mum_waste_p", "kir_deliv_p", "ds_deliv_p", "mt_deliv_p", "mum_arr_p", "refused_p",
              "orders_p", "lost_p", "mum_transit_waste_p", "spill_p", "kir_sour_p", "ds_sour_p", "mum_shelf_waste_p"]
        hb = ["h_kir_dem", "h_kir_sold", "h_kir_waste", "h_kir_deliv", "h_kir_ordered", "h_kir_stock",
              "h_kir_dem_curd", "h_kir_sold_curd", "h_caution", "h_second", "h_failed", "h_late", "h_cut",
              "h_cut_hours", "h_loyal", "h_migrant", "h_rival", "h_ds_dem", "h_ds_sold", "h_ds_waste", "h_spill",
              "h_fill_share"]
        self.log = {k: np.zeros(T) for k in sc}
        self.log.update({k: np.zeros((T, NPROD)) for k in pr})
        self.log.update({k: np.zeros((T, NHUB)) for k in hb})
        self.log["w_waste"] = np.zeros((T, NWARD))
        self.log["w_cut_hours"] = np.zeros((T, NWARD))
        for k in ("w_dem", "w_sold", "w_cut"):
            self.log[k] = np.zeros((T, NWARD))
        self.log["tmax"] = np.zeros(T)
        for k in ("hp_kir_sold", "hp_kir_dem", "hp_kir_lost", "hp_kir_deliv", "hp_kir_req", "hp_kir_order",
                  "hp_kir_so", "hp_kir_waste", "hp_kir_stock", "hp_ds_sold", "hp_ds_dem", "hp_ds_lost",
                  "hp_ds_deliv", "hp_ds_order", "hp_ds_so", "hp_ds_waste", "hp_ds_stock"):
            self.log[k] = np.zeros((T, NHUB, NPROD))
        if self.log_shops:
            self.shop_log = {k: np.zeros((T, self.p.n_kirana)) for k in
                             ("sold", "demand", "waste", "stock", "caution", "late")}
        if self.log_live:
            n, nr, nds = self.p.n_kirana, NHUB * self.p.routes_per_hub, self.nds
            z = lambda keys, *shape: {k: np.zeros((T,) + shape) for k in keys}
            self.live = dict(
                shop=z(LIVE_SHOP, n), route=z(("late", "load", "load_after"), nr), ds=z(LIVE_DS, nds),
                hub=z(("shipped_dawn", "shipped_after", "refused", "requested", "rationed"), NHUB),
                city={**z(("ds_take", "mt_take", "mum_take", "mum_go_cold", "mum_go_ordinary", "mum_held_spoil",
                           "mum_shelf", "reefers_broken")), "fill_p": np.zeros((T, NPROD))})

    def run(self):
        for _ in range(self.days - self.t):
            self.day()
        return self

    # ---------------------------------------------------------------- result frames
    def city_frame(self) -> pd.DataFrame:
        lg = self.log
        T = self.days
        day = np.arange(T)
        cols = {"day": day, "year": day // DAYS_PER_YEAR, "week": (day % DAYS_PER_YEAR) // 7,
                "is_eval": day >= self.warmup_days}
        for k, v in lg.items():
            if k.startswith(("h_", "w_", "hp_")):
                continue
            if v.ndim == 1:
                cols[k] = v
            else:
                base = k[:-2] if k.endswith("_p") else k
                for j, pn in enumerate(PRODUCTS):
                    cols[f"{base}_{pn.lower()}"] = v[:, j]
        for ch in ("kir", "ds", "mt", "mum"):
            dem = sum(cols[f"{ch}_dem_{p.lower()}"] for p in PRODUCTS)
            sold = sum(cols[f"{ch}_sold_{p.lower()}"] for p in PRODUCTS)
            cols[f"{ch}_dem"], cols[f"{ch}_sold"] = dem, sold
            cols[f"{ch}_fill"] = np.where(dem > 0, sold / np.maximum(1, dem), 1.0)
        return pd.DataFrame(cols)

    def hub_frame(self) -> pd.DataFrame:
        lg = self.log
        T = self.days
        rows = []
        for j, hname in enumerate(HUBS):
            d = pd.DataFrame({"day": np.arange(T), "hub": hname})
            for k, v in lg.items():
                if k.startswith("h_"):
                    d[k[2:]] = v[:, j]
            rows.append(d)
        df = pd.concat(rows, ignore_index=True)
        df["kir_fill"] = np.where(df.kir_dem > 0, df.kir_sold / np.maximum(1, df.kir_dem), 1.0)
        df["ds_fill"] = np.where(df.ds_dem > 0, df.ds_sold / np.maximum(1, df.ds_dem), 1.0)
        df["is_eval"] = df.day >= self.warmup_days
        return df

    def ward_frame(self) -> pd.DataFrame:
        T = self.days
        rows = []
        for w in range(NWARD):
            rows.append(pd.DataFrame({"day": np.arange(T), "ward_idx": w, "kir_waste": self.log["w_waste"][:, w],
                                      "cut_hours": self.log["w_cut_hours"][:, w], "cut": self.log["w_cut"][:, w],
                                      "kir_dem": self.log["w_dem"][:, w], "kir_sold": self.log["w_sold"][:, w]}))
        return pd.concat(rows, ignore_index=True)

    def shop_master(self) -> pd.DataFrame:
        return pd.DataFrame(dict(shop_id=np.arange(self.p.n_kirana), hub=[HUBS[h] for h in self.shop_hub],
                                 ward_idx=self.shop_ward, route=self.shop_route, demand_share=self.share,
                                 mean_units_day=self.ref_kir.sum(1), real_packs_day=self.ref_kir.sum(1) * self.p.scale,
                                 fridge_pouches=self.fridge, battery=self.battery, caution_base=self.k_base))

    def weekly_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.weekly_rows)

    def review_frame(self) -> pd.DataFrame:
        """Operational log: every Monday plan and every Thursday review, with the action applied."""
        return pd.DataFrame(self.reviews)
