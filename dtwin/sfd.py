"""Stock-and-flow backbone: a line-by-line numpy port of models/dairy_sfd_final.mdl.

Every quantity keeps its Vensim name (``P["Flood length"]`` etc.), so one dict of
overrides drives this port, PySD running the .mdl, and the dashboard alike.

Integration is Euler with dt = 1 day, exactly as the .mdl's control section.
Vensim built-ins used by the file map to three small helpers:

* ``SMOOTHI(x, T, x0)``  -> a stock S with dS/dt = (x - S)/T, initial x0
* ``DELAY FIXED(x, 7, x0)`` -> a 7-slot pipeline
* ``SAMPLE IF TRUE(c, x, x0)`` -> hold x when c is true, else keep the old value

Shapes: Hub = 5 (H1..H5), Product = 2 (Curd, Other). ``tests/test_sfd_vs_pysd.py``
compares this port with PySD on the same file and fails above 0.5 % deviation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HUBS = ["H1", "H2", "H3", "H4", "H5"]
PRODUCTS2 = ["Curd", "Other"]
NH, NP = 5, 2


def default_params() -> dict:
    """All constants of the .mdl, with the file's values and source tags in comments."""
    A = np.array
    return {
        # --- regimes and scenarios (calendar windows; 0 length = off)
        "Heat wave start": 126.0, "Heat wave length": 14.0,          # [assumed]
        "Festival start": 294.0, "Festival length": 21.0,            # [engine]
        "Curd spike start": 91.0, "Curd spike length": 0.0,          # [plan] S4
        "Supply stress start": 56.0, "Supply stress length": 0.0,
        "Flood start": 196.0, "Flood length": 0.0,                   # [plan] S1
        "Rival promotion start": 238.0, "Rival promotion length": 0.0,
        "Reefer crunch start": 119.0, "Reefer crunch length": 0.0,   # [plan] S3
        "Normal reefer failure rate": 0.01, "Crunch reefer failure rate": 0.1,
        "Failed hub": 0.0, "Hub failure start": 182.0, "Hub failure length": 14.0,
        # --- demand
        "Per household units": A([0.12, 0.805]),
        "Heat demand multiplier": A([1.6, 0.944]),
        "Festival demand multiplier": A([1.1, 1.144]),
        "Spike applies": A([1.0, 0.0]),
        "Hub share": A([0.1625, 0.16666667, 0.22916667, 0.22916667, 0.2125]),
        "Initial kirana households": 60000.0,
        "Native app households total": 12000.0,
        "Supermarket households": 15000.0,
        # --- policy levers (Monday) and the Thursday rule
        "Heat aware rule": 0.0, "Forecast mode": 0.0, "Volume margin": 0.05,
        "Kiranas first lever": 0.0, "Second drop hubs": 0.0, "Mumbai divert": 0.0,
        "Thursday check on": 1.0, "Thursday fill threshold": 0.92,
        "Mumbai divert share": 0.1,
        "Hub risk rank": A([3.0, 2.0, 5.0, 1.0, 4.0]),
        # --- milk shed and plant
        "Base milk collection": 82400.0, "Lean milk multiplier": 0.86,
        "Flush milk multiplier": 1.15, "Heat milk multiplier": 0.88,
        "Stress milk multiplier": 0.9, "Flood milk retained": 0.19,
        "Collection recovery time": 7.0,
        "Milk per unit": A([0.42, 0.5286]),
        "Plant capacity": A([39144.0, 262591.0]),
        "Litres per kg powder": 10.0, "Powder plant capacity": 5000.0,
        "Staples ahead": A([1.0, 0.0]),
        "Initial orders": A([19572.0, 131296.0]),
        "Initial plant stock": A([5870.0, 39390.0]),
        "Shelf life": A([5.0, 3.0]), "Continues past age 2": A([1.0, 0.0]),
        # --- kiranas
        "Kiranas": 480.0, "Fridge volume per unit": A([0.8, 0.964]), "Fridge cover": 1.3,
        "Battery fridge share": 0.0, "Battery capacity gain": 0.25,
        "Second drop share": 0.45, "Normal late share": 0.06, "Heat late share": 0.1,
        "Lateness multiplier": A([1.0, 1.0, 1.0, 1.0, 1.0]),
        "Normal cut chance": 0.04, "Heat cut chance": 0.35,
        "Ward weakness": A([1.119, 1.143, 0.581, 1.255, 0.973]),
        "Normal cut hours": 2.0, "Heat cut hours": 5.0, "Heat hours beyond battery": 0.333,
        "Spoil per 4 hours": A([0.3, 0.629]), "Four hours": 4.0,
        "Morning share": A([0.35, 0.6]), "Demand spread": 1.0,
        "Initial age 1 stock": A([1800.0, 12000.0]),
        "Lost weight": 0.5, "Memory time": 5.0, "Cover days": A([1.0, 1.063]),
        "Buffer sd": 1.0, "Fridge cap sharpness": 8.0,
        "Base caution": 1.2, "Returns policy": 0.0, "Returns caution bonus": 0.15,
        "Late raise": 0.09, "Rationing raise": 0.045, "Waste cut": 0.025,
        "Heavy waste share": 0.1, "Caution decay": 0.1,
        # --- dark stores and modern trade
        "Spill share": 0.3, "Dark store room": 0.9, "Dark store cover": 1.3,
        "Dark store smoothing time": 2.0, "Heat hours beyond backup": 1.333,
        "Expiry exponent": 3.0, "Shelf release": 0.85, "Modern trade smoothing time": 3.33,
        "Modern trade cover": 1.3,
        # --- households
        "Units per visit": 1.1, "To app chance": 0.004, "To rival chance": 0.003,
        "App return chance": 0.002, "Winback rate": 0.004, "Winback fill": 0.97,
        "Winback width": 0.01, "Rival return rate": 0.001,
        # --- reefers, highway, Mumbai
        "Reefer fleet": 28.0, "Reefer load": 2500.0, "Ordinary truck capacity": 8000.0,
        "Repair time": 5.0, "Old highway cut days": 2.0, "Old highway share": 0.6,
        "Held load spoilage rate": 0.08, "Age at dispatch": 1.0, "Unrefrigerated life loss": 1.0,
        "Initial Mumbai households": 76100.0, "Mumbai heat damping": 0.5,
        "Mumbai cover": 1.3, "Mumbai road days": 1.0, "Mumbai counts road stock": 1.0,
        "To rival chance Mumbai": 0.0045, "To loose milk chance": 0.001,
        "Loose milk return rate": 0.001,
        # --- money (real rupees; per model unit = x10 packs)
        "Wholesale price": A([297.5, 283.1]), "Processing cost": A([50.0, 34.66]),
        "Milk cost": 400.0, "Kirana routes per hub": 22.0, "Route trip cost": 1800.0,
        "Dark store trip cost": 72000.0, "Modern trade trip cost": 3000.0,
        "Reefer trip cost": 15000.0, "Ordinary trip cost": 10000.0,
        "Battery fridge cost": 23.0, "Real shops": 4800.0, "Holding cost": 0.5,
        "Opening cash": 50000000.0,
        "FINAL TIME": 364.0,
    }


# Scenario overrides exactly as named in the .mdl comments (S1-S5)
SFD_SCENARIOS = {
    "Baseline": {},
    "S1 Flood": {"Flood length": 7.0},
    "S2 Hotter summer": {"Heat wave start": 112.0, "Heat wave length": 42.0},
    "S3 Reefer crunch": {"Reefer crunch length": 31.0},
    "S4 Perfect storm": {"Heat wave start": 112.0, "Heat wave length": 42.0,
                         "Reefer crunch length": 31.0, "Curd spike length": 14.0},
    "S5 Hub failure": {"Failed hub": 4.0},
}

# The three Monday policies expressed as lever settings of the .mdl
SFD_POLICIES = {
    "Habit": {"Heat aware rule": 0.0, "Forecast mode": 0.0, "Volume margin": 0.05,
              "Kiranas first lever": 0.0, "Second drop hubs": 0.0, "Mumbai divert": 0.0},
    "Heat-aware": {"Heat aware rule": 1.0},
}

# Variables written to the output frame (scalar or arrays are flattened as name[idx])
REPORT = [
    "Pune kirana fill", "Pune kirana fill 3 day", "Thursday check", "Kiranas first",
    "Milk collected", "Milk available", "Powder stock", "Cash", "Revenue", "Operating cost",
    "Reward rate", "Working reefers", "Route capacity share", "Heat wave", "Festival", "Flood",
    "Mumbai loyal households", "Mumbai rival households", "Mumbai loose milk households",
    "Plant stock", "Production", "Weekly plan", "Mumbai sales", "Mumbai demand", "Mumbai waste",
    "Mumbai lost sales", "Mumbai dispatch", "Mumbai arrivals", "In transit to Mumbai",
    "Modern trade sales", "Modern trade demand", "Modern trade waste", "Plant waste",
    "Hub kirana fill", "Caution", "Loyal households", "App households", "Rival households",
    "Second drop on", "Hub failed", "Power cut share", "Kirana sales", "Kirana demand",
    "Kirana lost sales", "Kirana waste", "Kirana deliveries", "Kirana shipments",
    "Refused deliveries", "Dark store sales", "Dark store demand", "Dark store waste",
    "Dark store lost sales", "Kirana shelf stock", "Total orders to plant",
]


def _win(t, start, length):
    return 1.0 if (t >= start and t < start + length) else 0.0


def _nloss(z):
    """Normal loss function approximation used in the .mdl."""
    return np.exp(-z * z / 2.0) / 2.5066 - z / (1.0 + np.exp(np.clip(1.702 * z, -60, 60)))


class SFD:
    """One deterministic run of the stock-and-flow file."""

    def __init__(self, params: dict | None = None, overrides: dict | None = None,
                 pysd_init_quirk: bool = False):
        # PySD 3.14 evaluates the 3-day fill smooth's first derivative with a zero input
        # (an initialisation-order artefact: fill 3 day = 0.667 on day 1). Vensim does not.
        # The flag reproduces it so the regression test can compare like with like.
        self.pysd_init_quirk = pysd_init_quirk
        P = default_params()
        if params:
            P.update(params)
        if overrides:
            P.update(overrides)
        self.P = {k: (np.asarray(v, float) if isinstance(v, (list, tuple, np.ndarray)) else float(v))
                  for k, v in P.items()}
        self._init_state()

    # ------------------------------------------------------------------ state
    def _init_state(self):
        P = self.P
        hs = P["Hub share"]
        phu = P["Per household units"]
        ref_kir = P["Initial kirana households"] * hs[:, None] * phu[None, :]
        native = P["Native app households total"] * hs
        ref_app = native[:, None] * phu[None, :]
        ref_mt = P["Supermarket households"] * phu
        ref_mum = P["Initial Mumbai households"] * phu
        self.ref = dict(kir=ref_kir, app=ref_app, mt=ref_mt, mum=ref_mum, native=native)
        S = {}
        S["Collection shortfall"] = 0.0
        S["Powder stock"] = 0.0
        S["Working reefers"] = P["Reefer fleet"]
        S["Broken reefers"] = 0.0
        S["In transit to Mumbai"] = ref_mum * 1.0
        S["Mumbai shelf"] = 0.3 * ref_mum
        S["Mumbai loyal households"] = P["Initial Mumbai households"]
        S["Mumbai rival households"] = 0.0
        S["Mumbai loose milk households"] = 0.0
        S["Plant stock"] = P["Initial plant stock"].copy()
        S["Kirana stock age 1"] = P["Initial age 1 stock"][None, :] * hs[:, None]
        for a in (2, 3, 4):
            S[f"Kirana stock age {a}"] = np.zeros((NH, NP))
        S["Loyal households"] = P["Initial kirana households"] * hs
        S["App households"] = native.copy()
        S["Rival households"] = np.zeros(NH)
        S["Dark store stock"] = 0.5 * ref_app
        S["Modern trade stock"] = ref_mt.copy()
        S["Caution"] = np.full(NH, P["Base caution"])
        S["Cash"] = P["Opening cash"]
        # SMOOTHI stocks
        S["Pune kirana fill 3 day"] = 1.0
        S["Smoothed plant orders"] = P["Initial orders"].copy()
        S["Hub orders yesterday"] = ref_kir.copy()
        S["Dark store request"] = ref_app.copy()
        S["Modern trade request"] = ref_mt.copy()
        S["Mumbai request smooth"] = ref_mum.copy()
        S["Average production"] = P["Initial orders"].copy()
        S["Kirana sales memory"] = ref_kir.copy()
        S["Dark store smoothed demand"] = ref_app.copy()
        S["Modern trade smoothed sales"] = ref_mt.copy()
        S["Mumbai smoothed demand"] = ref_mum.copy()
        # SAMPLE IF TRUE holders
        S["Heat at Monday"] = 0.0
        S["Thursday sample"] = 0.0
        S["Weekly plan"] = P["Initial orders"] * 1.05
        # DELAY FIXED pipelines (7 slots)
        S["pipe heat"] = [0.0] * 7
        S["pipe dm"] = [np.ones(NP) for _ in range(7)]
        self.S = S
        self.t = 0

    # ------------------------------------------------------------------ step
    def step(self, exo: dict | None = None) -> dict:
        """Advance one day. ``exo`` may override exogenous drivers for this day
        (used by the twin when real weather or observed events are fed in):
        keys 'Heat wave', 'Festival', 'Flood', 'Supply stress', 'Milk collected factor'."""
        P, S, t = self.P, self.S, float(self.t)
        r, exo = self.ref, (exo or {})
        V = {}
        dow = t % 7
        doy = t % 364
        monday = 1.0 if dow == 0 else 0.0
        heat = exo.get("Heat wave", _win(t, P["Heat wave start"], P["Heat wave length"]))
        fest = exo.get("Festival", _win(t, P["Festival start"], P["Festival length"]))
        spike = _win(t, P["Curd spike start"], P["Curd spike length"])
        lean = 1.0 if (91 <= doy < 182) else 0.0
        flush = 1.0 if (doy >= 308 or doy < 63) else 0.0
        stress = exo.get("Supply stress", _win(t, P["Supply stress start"], P["Supply stress length"]))
        flood = exo.get("Flood", _win(t, P["Flood start"], P["Flood length"]))
        promo = _win(t, P["Rival promotion start"], P["Rival promotion length"])
        crunch = _win(t, P["Reefer crunch start"], P["Reefer crunch length"])
        rfr = P["Crunch reefer failure rate"] if crunch else P["Normal reefer failure rate"]
        hub_no = np.arange(1, NH + 1)
        hub_failed = ((hub_no == P["Failed hub"]) & (t >= P["Hub failure start"]) &
                      (t < P["Hub failure start"] + P["Hub failure length"])).astype(float)
        V.update({"Heat wave": heat, "Festival": fest, "Flood": flood, "Hub failed": hub_failed})

        phu = P["Per household units"]
        dmult = (1 + (P["Heat demand multiplier"] - 1) * heat) * \
                (1 + (P["Festival demand multiplier"] - 1) * np.maximum(fest, spike * P["Spike applies"]))
        if "Demand multiplier" in exo:          # v2: the day's multiplier from forecast tmax, festival, weekday
            dmult = np.asarray(exo["Demand multiplier"], float)

        # --- policy (B1-B3)
        if monday:
            S["Heat at Monday"] = heat
        heat_mon = S["Heat at Monday"]
        war = P["Heat aware rule"]
        wfc_on = 1.0 if war == 1 else P["Forecast mode"]
        margin = 0.08 if war == 1 else P["Volume margin"]
        mon_2nd = 5 * heat_mon if war == 1 else P["Second drop hubs"]
        mon_kf = heat_mon if war == 1 else P["Kiranas first lever"]
        heat_last = S["pipe heat"][0]
        heat_started = heat * (1 - heat_last)
        trig = 1.0 if (t >= 7 and (S["Pune kirana fill 3 day"] < P["Thursday fill threshold"] or
                                   heat_started == 1)) else 0.0
        if dow == 3:
            S["Thursday sample"] = trig
        thu = P["Thursday check on"] * (S["Thursday sample"] if dow >= 3 else 0.0)
        second = (1 - hub_failed) * np.maximum(thu, (P["Hub risk rank"] <= mon_2nd).astype(float))
        kfirst = max(thu, mon_kf)
        mum_mult = 1 - P["Mumbai divert share"] * P["Mumbai divert"]
        if monday:  # Weekly plan = SAMPLE IF TRUE(Monday = 1, Plan forecast x (1 + margin))
            dm_last = S["pipe dm"][0]
            fc = S["Smoothed plant orders"] * (dmult / dm_last if wfc_on == 1 else 1.0)
            S["Weekly plan"] = fc * (1 + margin)
        V.update({"Thursday check": thu, "Kiranas first": kfirst, "Second drop on": second})

        # --- milk shed (P1, C5, P8)
        short = S["Collection shortfall"]
        flood_hit = flood * max(0.0, 1 - P["Flood milk retained"] - short)
        recovery = (1 - flood) * short / P["Collection recovery time"]
        milk = P["Base milk collection"] * (1 + (P["Lean milk multiplier"] - 1) * lean +
                                            (P["Flush milk multiplier"] - 1) * flush) * \
            (1 - (1 - P["Heat milk multiplier"]) * heat) * (1 - (1 - P["Stress milk multiplier"]) * stress) * \
            (1 - short) * exo.get("Milk collected factor", 1.0)
        mpu = P["Milk per unit"]
        prod_wanted = np.maximum(0, np.minimum(S["Weekly plan"] - S["Plant stock"], P["Plant capacity"]))
        milk_needed = float(np.sum(prod_wanted * mpu))
        lpk = P["Litres per kg powder"]
        dried = min(P["Powder plant capacity"], max(0.0, milk - milk_needed) / lpk)
        recon = min(min(P["Powder plant capacity"], S["Powder stock"]), max(0.0, milk_needed - milk) / lpk)
        milk_av = milk + (recon - dried) * lpk
        milk_fill = min(1.0, milk_av / max(1.0, milk_needed))
        taken = P["Staples ahead"] * min(milk_av, prod_wanted[1] * mpu[1])
        if kfirst == 1:
            production = np.minimum(prod_wanted, np.maximum(0, milk_av - taken) / mpu)
        else:
            production = prod_wanted * milk_fill
        V.update({"Milk collected": milk, "Milk available": milk_av, "Production": production})

        # --- requests and allocation (P3)
        avail = S["Plant stock"] + production
        kir_req = S["Hub orders yesterday"] * (1 - hub_failed)[:, None]
        ds_req = S["Dark store request"]
        mt_req = S["Modern trade request"]
        mum_req = S["Mumbai request smooth"] * mum_mult
        kir_tot = kir_req.sum(0)
        ds_tot = ds_req.sum(0)
        tot_req = kir_tot + ds_tot + mt_req + mum_req
        prorata = np.minimum(1, avail / np.maximum(1, tot_req))
        left_k = np.maximum(0, avail - kir_tot)
        left_d = np.maximum(0, left_k - ds_tot)
        left_m = np.maximum(0, left_d - mt_req)
        if kfirst == 1:
            kfr = np.minimum(1, avail / np.maximum(1, kir_tot))
            dfr = np.minimum(1, left_k / np.maximum(1, ds_tot))
            mfr = np.minimum(1, left_d / np.maximum(1, mt_req))
            mufr = np.minimum(1, left_m / np.maximum(1, mum_req))
        else:
            kfr = dfr = mfr = mufr = prorata
        kir_ship = kir_req * kfr[None, :]
        hub_fill_share = kir_ship.sum(1) / np.maximum(1, S["Hub orders yesterday"].sum(1))
        V["Kirana shipments"] = kir_ship

        # --- kiranas: power, deliveries, sales (R1-R4, R10, U4-U5)
        fvu = P["Fridge volume per unit"]
        fridge_cap = P["Fridge cover"] * (r["kir"] * fvu[None, :]).sum(1) * \
            (1 + P["Battery capacity gain"] * P["Battery fridge share"])
        late = (P["Normal late share"] + (P["Heat late share"] - P["Normal late share"]) * heat) * \
            P["Lateness multiplier"]
        pcut = 1 - (1 - (P["Normal cut chance"] + (P["Heat cut chance"] - P["Normal cut chance"]) * heat)) \
            ** P["Ward weakness"]
        bfs = P["Battery fridge share"]
        unprot = pcut * ((P["Normal cut hours"] + (P["Heat cut hours"] - P["Normal cut hours"]) * heat) *
                         (1 - bfs) + bfs * heat * P["Heat hours beyond battery"])
        ms = P["Morning share"]
        kdem = S["Loyal households"][:, None] * phu[None, :] * dmult[None, :]
        ages = [S[f"Kirana stock age {a}"] for a in (1, 2, 3, 4)]
        shelf = ages[0] + ages[1] + ages[2] + ages[3]
        dawn_load = kir_ship * (1 - P["Second drop share"] * second)[:, None]
        after_load = kir_ship * (P["Second drop share"] * second)[:, None]
        free_room = np.maximum(0, fridge_cap - (shelf * fvu).sum(1))
        dawn_fit = np.minimum(1, free_room / np.maximum(1, (dawn_load * fvu).sum(1)))
        dawn_acc = dawn_load * dawn_fit[:, None]
        nk = P["Kiranas"] * P["Hub share"]
        sd_m = P["Demand spread"] * np.sqrt(ms[None, :] * kdem / nk[:, None])
        z_on = (shelf + dawn_acc - ms[None, :] * kdem) / nk[:, None] / np.maximum(0.01, sd_m)
        z_late = (shelf - ms[None, :] * kdem) / nk[:, None] / np.maximum(0.01, sd_m)
        lt = late[:, None]
        m_short = nk[:, None] * sd_m * ((1 - lt) * _nloss(z_on) + lt * _nloss(z_late))
        m_stock = shelf + dawn_acc * (1 - lt)
        m_sales = np.maximum(0, np.minimum(m_stock, ms[None, :] * kdem - m_short))
        after_m = shelf + dawn_acc - m_sales
        sour = after_m * np.minimum(1, P["Spoil per 4 hours"][None, :] * unprot[:, None] / P["Four hours"])
        ac_room = np.maximum(0, fridge_cap - ((after_m - sour) * fvu).sum(1))
        ac_fit = np.minimum(1, ac_room / np.maximum(1, (after_load * fvu).sum(1)))
        kdel = dawn_acc + after_load * ac_fit[:, None]
        refused = kir_ship - kdel
        aft_stock = np.maximum(0, after_m + (kdel - dawn_acc - sour))
        sd_a = P["Demand spread"] * np.sqrt((1 - ms)[None, :] * kdem / nk[:, None])
        z_a = (aft_stock - (1 - ms)[None, :] * kdem) / nk[:, None] / np.maximum(0.01, sd_a)
        a_short = nk[:, None] * sd_a * _nloss(z_a)
        a_sales = np.maximum(0, np.minimum(aft_stock, (1 - ms)[None, :] * kdem - a_short))
        ksales = m_sales + a_sales
        klost = kdem - ksales
        # FIFO ageing chain (R3, R5)
        s4 = np.minimum(ksales, ages[3])
        s3 = np.minimum(ksales - s4, ages[2])
        s2 = np.minimum(ksales - s4 - s3, ages[1])
        sf1 = np.minimum(ksales - s4 - s3 - s2, ages[0])
        s1 = ksales - s4 - s3 - s2
        left_new = kdel - s1 + sf1
        l1, l2, l3, l4 = ages[0] - sf1, ages[1] - s2, ages[2] - s3, ages[3] - s4
        cp2 = P["Continues past age 2"][None, :]
        sshare = np.minimum(1, sour / np.maximum(1, left_new + l1 + l2 + l3 + l4))
        w1 = (left_new + l1) * sshare
        w2 = l2 * (sshare + (1 - sshare) * (1 - cp2))
        w3 = l3 * sshare
        w4 = l4
        g12 = l1 * (1 - sshare)
        g23 = l2 * (1 - sshare) * cp2
        g34 = l3 * (1 - sshare)
        kwaste = w1 + w2 + w3 + w4
        kexp = l2 * (1 - sshare) * (1 - cp2) + l4 * (1 - sshare)
        close = (left_new + l1 + l2 * cp2 + l3) * (1 - sshare)
        # ordering (R7, U1)
        seen = ksales + P["Lost weight"] * klost
        fcast = 0.5 * seen + 0.5 * S["Kirana sales memory"]
        cov = P["Cover days"][None, :]
        target = S["Caution"][:, None] * fcast * cov + P["Buffer sd"] * np.sqrt(nk[:, None] * fcast * cov)
        want = np.maximum(0, target - close)
        room_o = np.maximum(0, fridge_cap - (close * fvu).sum(1)) + second * (m_sales * fvu).sum(1)
        vol_w = (want * fvu).sum(1)
        sharp = P["Fridge cap sharpness"]
        cap = 1 / (1 + (vol_w / np.maximum(1, room_o)) ** sharp) ** (1 / sharp)
        korders = want * cap[:, None]
        # caution (R2, R5, R6, R11)
        hub_waste_share = kwaste.sum(1) / np.maximum(1, (shelf + kdel).sum(1))
        c_raise = late * P["Late raise"] + P["Rationing raise"] * (hub_fill_share < 0.999) * (1 - hub_failed)
        c_cut = P["Waste cut"] * np.minimum(1, hub_waste_share / P["Heavy waste share"])
        c_drift = (S["Caution"] - P["Base caution"] - P["Returns caution bonus"] * P["Returns policy"]) * \
            P["Caution decay"]
        hub_fill = ksales.sum(1) / np.maximum(1, kdem.sum(1))
        pune_fill = ksales.sum() / max(1.0, kdem.sum())
        V.update({"Kirana demand": kdem, "Kirana sales": ksales, "Kirana lost sales": klost,
                  "Kirana waste": kwaste, "Kirana deliveries": kdel, "Refused deliveries": refused,
                  "Kirana shelf stock": shelf, "Power cut share": pcut, "Hub kirana fill": hub_fill,
                  "Pune kirana fill": pune_fill, "Caution": S["Caution"].copy()})

        # --- dark stores (Q1-Q5)
        app_dem = S["App households"][:, None] * phu[None, :] * dmult[None, :]
        ds_dem = app_dem + P["Spill share"] * klost
        rooms = P["Dark store room"] * r["app"]
        drop_room = np.maximum(0, rooms - S["Dark store stock"]) + np.minimum(rooms, ms[None, :] * ds_dem)
        ds_del = np.minimum(ds_req * dfr[None, :], drop_room)
        ds_sales = np.minimum(ds_dem, S["Dark store stock"] + ds_del)
        ds_lost = ds_dem - ds_sales
        ds_left = S["Dark store stock"] + ds_del - ds_sales
        sl = P["Shelf life"][None, :]
        ds_waste = ds_left * np.minimum(1, P["Spoil per 4 hours"][None, :] * pcut[:, None] * heat *
                                        P["Heat hours beyond backup"] / P["Four hours"] +
                                        np.minimum(1, (ds_left / (sl * r["app"])) ** P["Expiry exponent"]) / sl)
        ds_orders = np.maximum(0, P["Dark store cover"] * S["Dark store smoothed demand"] - (ds_left - ds_waste))
        V.update({"Dark store demand": ds_dem, "Dark store sales": ds_sales, "Dark store lost sales": ds_lost,
                  "Dark store waste": ds_waste})

        # --- modern trade (M1-M5)
        mt_dem = r["mt"] * dmult
        mt_del = mt_req * mfr
        mt_sales = np.minimum(mt_dem, (S["Modern trade stock"] + mt_del) * P["Shelf release"])
        mt_lost = mt_dem - mt_sales
        mt_left = S["Modern trade stock"] + mt_del - mt_sales
        mt_waste = mt_left * np.minimum(1, (mt_left / (P["Shelf life"] * r["mt"])) ** P["Expiry exponent"]) / \
            P["Shelf life"]
        mt_orders = np.maximum(0, P["Modern trade cover"] * S["Modern trade smoothed sales"] - (mt_left - mt_waste))
        V.update({"Modern trade demand": mt_dem, "Modern trade sales": mt_sales, "Modern trade waste": mt_waste})

        # --- reefers, highway, Mumbai (T1-T4, W1-W3, X1-X4)
        mum_alloc = mum_req * mufr
        truck_cap = S["Working reefers"] * P["Reefer load"] + P["Ordinary truck capacity"]
        truck_share = min(1.0, truck_cap / max(1.0, mum_alloc.sum()))
        mum_disp = mum_alloc * truck_share
        refr_share = min(1.0, S["Working reefers"] * P["Reefer load"] / max(1.0, mum_disp.sum()))
        fs = P["Flood start"]
        route = 1.0 if flood == 0 else (0.0 if t < fs + P["Old highway cut days"] else P["Old highway share"])
        if exo.get("Flood") is not None and flood == 1 and "Route capacity share" in exo:
            route = exo["Route capacity share"]
        transit = S["In transit to Mumbai"]
        arrivals = transit * route
        held_sp = transit * (1 - route) * P["Held load spoilage rate"]
        drive = 0.15 if flood == 0 else 0.25
        days_held = np.minimum(7, np.maximum(0, transit / np.maximum(1, arrivals) - 1))
        age_arr = P["Age at dispatch"] + drive + days_held + P["Unrefrigerated life loss"] * (1 - refr_share)
        life_left = np.maximum(0.5, P["Shelf life"] - age_arr)
        mum_dem = S["Mumbai loyal households"] * phu * (1 + P["Mumbai heat damping"] * (dmult - 1))
        mum_sales = np.minimum(mum_dem, S["Mumbai shelf"] + arrivals)
        mum_lost = mum_dem - mum_sales
        mum_left = S["Mumbai shelf"] + arrivals - mum_sales
        mum_waste = mum_left * np.minimum(1, (mum_left / (life_left * r["mum"])) ** P["Expiry exponent"]) / life_left
        crs = P["Mumbai counts road stock"]
        mum_orders = np.maximum(0, (P["Mumbai cover"] + P["Mumbai road days"] * crs) * S["Mumbai smoothed demand"] -
                                (mum_left - mum_waste) - crs * (transit + (mum_disp - arrivals - held_sp)))
        V.update({"Mumbai demand": mum_dem, "Mumbai sales": mum_sales, "Mumbai lost sales": mum_lost,
                  "Mumbai waste": mum_waste, "Mumbai dispatch": mum_disp, "Mumbai arrivals": arrivals,
                  "In transit to Mumbai": transit.copy(), "Working reefers": S["Working reefers"],
                  "Route capacity share": route})

        # --- plant waste (P7) and totals
        avg_prod = S["Average production"]
        plant_waste = np.maximum(0, avail - (kdel.sum(0) + ds_del.sum(0) + mt_del + mum_disp) -
                                 (P["Shelf life"] - 1) * avg_prod)
        tot_orders = korders.sum(0) + ds_orders.sum(0) + mt_orders + mum_orders * mum_mult
        V.update({"Plant stock": S["Plant stock"].copy(), "Plant waste": plant_waste,
                  "Total orders to plant": tot_orders, "Weekly plan": S["Weekly plan"].copy(),
                  "Powder stock": S["Powder stock"]})

        # --- households (H1-H5, X3)
        kvis = klost.sum(1) / P["Units per visit"]
        avis = (ds_lost * app_dem / np.maximum(1, ds_dem)).sum(1) / P["Units per visit"]
        to_app = kvis * P["To app chance"]
        to_rival = kvis * P["To rival chance"] * (1 + promo)
        wb = 1 / (1 + np.exp(-(hub_fill - P["Winback fill"]) / P["Winback width"]))
        back = avis * P["App return chance"] + np.maximum(0, S["App households"] - r["native"]) * \
            P["Winback rate"] * wb
        rival_ret = S["Rival households"] * P["Rival return rate"]
        mvis = mum_lost.sum() / P["Units per visit"]
        m_to_r = mvis * P["To rival chance Mumbai"] * (1 + promo)
        m_to_l = mvis * P["To loose milk chance"]
        m_r_back = S["Mumbai rival households"] * P["Rival return rate"]
        m_l_back = S["Mumbai loose milk households"] * P["Loose milk return rate"]
        V.update({"Loyal households": S["Loyal households"].copy(), "App households": S["App households"].copy(),
                  "Rival households": S["Rival households"].copy(),
                  "Mumbai loyal households": S["Mumbai loyal households"],
                  "Mumbai rival households": S["Mumbai rival households"],
                  "Mumbai loose milk households": S["Mumbai loose milk households"]})

        # --- money (P6, P7)
        wp = P["Wholesale price"]
        kexp_tot = kexp.sum(0)
        pune_del = kdel.sum(0) + ds_del.sum(0) + mt_del
        ret_credit = float(np.sum(wp * (P["Returns policy"] * kexp_tot + mt_waste)))
        revenue = float(np.sum(wp * (pune_del + arrivals))) - ret_credit
        reefer_trips = min(mum_disp.sum(), S["Working reefers"] * P["Reefer load"]) / P["Reefer load"]
        ord_trips = max(0.0, mum_disp.sum() - S["Working reefers"] * P["Reefer load"]) / P["Reefer load"]
        opcost = float(np.sum(production * (mpu * P["Milk cost"] + P["Processing cost"]))) + \
            P["Kirana routes per hub"] * P["Route trip cost"] * float(np.sum((1 + second) * (1 - hub_failed))) + \
            P["Dark store trip cost"] + P["Modern trade trip cost"] + reefer_trips * P["Reefer trip cost"] + \
            ord_trips * P["Ordinary trip cost"] + bfs * P["Real shops"] * P["Battery fridge cost"] + \
            P["Holding cost"] * float(np.sum(S["Plant stock"]))
        gm = wp - mpu * P["Milk cost"] - P["Processing cost"]
        # spilled kirana customers are counted once, at the dark store (Dark store demand includes them)
        all_lost = (1 - P["Spill share"]) * klost.sum(0) + ds_lost.sum(0) + mt_lost + mum_lost
        reward = revenue - opcost - float(np.sum(gm * all_lost))
        V.update({"Revenue": revenue, "Operating cost": opcost, "Reward rate": reward, "Cash": S["Cash"]})

        # ================================================ integrate (Euler, dt=1)
        S["Collection shortfall"] = short + flood_hit - recovery
        S["Powder stock"] = S["Powder stock"] + dried - recon
        fails = S["Working reefers"] * rfr
        reps = S["Broken reefers"] / P["Repair time"]
        S["Working reefers"] += reps - fails
        S["Broken reefers"] += fails - reps
        S["In transit to Mumbai"] = transit + mum_disp - arrivals - held_sp
        S["Mumbai shelf"] = S["Mumbai shelf"] + arrivals - mum_sales - mum_waste
        S["Mumbai loyal households"] += m_r_back + m_l_back - m_to_r - m_to_l
        S["Mumbai rival households"] += m_to_r - m_r_back
        S["Mumbai loose milk households"] += m_to_l - m_l_back
        S["Plant stock"] = S["Plant stock"] + production - kdel.sum(0) - ds_del.sum(0) - mt_del - mum_disp - \
            plant_waste
        S["Kirana stock age 1"] = ages[0] + kdel - s1 - w1 - g12
        S["Kirana stock age 2"] = ages[1] + g12 - s2 - w2 - g23
        S["Kirana stock age 3"] = ages[2] + g23 - s3 - w3 - g34
        S["Kirana stock age 4"] = ages[3] + g34 - s4 - w4
        S["Loyal households"] = S["Loyal households"] + back + rival_ret - to_app - to_rival
        S["App households"] = S["App households"] + to_app - back
        S["Rival households"] = S["Rival households"] + to_rival - rival_ret
        S["Dark store stock"] = S["Dark store stock"] + ds_del - ds_sales - ds_waste
        S["Modern trade stock"] = S["Modern trade stock"] + mt_del - mt_sales - mt_waste
        S["Caution"] = S["Caution"] + c_raise - c_cut - c_drift
        S["Cash"] = S["Cash"] + revenue - opcost

        def sm(key, x, T):
            S[key] = S[key] + (x - S[key]) / T
        sm("Pune kirana fill 3 day", 0.0 if (self.pysd_init_quirk and t == 0) else pune_fill, 3.0)
        sm("Smoothed plant orders", tot_orders, 7.0)
        sm("Hub orders yesterday", korders, 1.0)
        sm("Dark store request", ds_orders, 1.0)
        sm("Modern trade request", mt_orders, 1.0)
        sm("Mumbai request smooth", mum_orders, 1.0)
        sm("Average production", production, 7.0)
        sm("Kirana sales memory", seen, P["Memory time"])
        sm("Dark store smoothed demand", ds_dem, P["Dark store smoothing time"])
        sm("Modern trade smoothed sales", mt_sales + 0.8 * mt_lost, P["Modern trade smoothing time"])
        sm("Mumbai smoothed demand", mum_dem, 2.0)
        # weekly plan is sampled from today's forecast (uses this step's smooth input state)
        S["pipe heat"] = S["pipe heat"][1:] + [heat]
        S["pipe dm"] = S["pipe dm"][1:] + [dmult]
        self.t += 1
        return V

    def run(self, days: int | None = None, exo_series: list | None = None) -> pd.DataFrame:
        days = int(days if days is not None else self.P["FINAL TIME"] + 1)
        rows = []
        for d in range(days):
            V = self.step(exo_series[d] if exo_series else None)
            rows.append(flatten(V, d))
        return pd.DataFrame(rows).set_index("time")

def flatten(V: dict, t: int) -> dict:
    out = {"time": t}
    for k in REPORT:
        if k not in V:
            continue
        v = V[k]
        if np.ndim(v) == 0:
            out[k] = float(v)
        elif np.ndim(v) == 1:
            labels = HUBS if len(v) == NH else PRODUCTS2
            for i, lab in enumerate(labels):
                out[f"{k}[{lab}]"] = float(v[i])
        else:
            for i, h in enumerate(HUBS):
                for j, p in enumerate(PRODUCTS2):
                    out[f"{k}[{h},{p}]"] = float(v[i, j])
    return out


def run_sfd(overrides: dict | None = None, days: int | None = None, pysd_init_quirk: bool = False) -> pd.DataFrame:
    return SFD(overrides=overrides, pysd_init_quirk=pysd_init_quirk).run(days)
