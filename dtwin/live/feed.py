"""Observation feed: everything the Pune brand manager's systems can see at the end of a day.

The twin reads reality ONLY through ``observe_day``. Each field has one status (OBSERVABILITY):

* measured  - the brand's own systems, exact: plant stock by age, powder, cash, fleet, loads on the
              road, orders received, dispatches and accepted deliveries per hub x product, production,
              milk intake, its own plan / action / Thursday flag, late vans (route sheets), hub status,
              flood closures and the reefer-crunch notice (announced), weather (IMD / Open-Meteo forecast),
              festival calendar, rival promotion (market intelligence).
* reported  - partner and shop reports with noise and gaps: kirana sales / stock / stock-outs per hub x
              product from the 65-85 % of shops that report each day (R12 -> U7), returns and waste
              complaints (10 % noise), dark-store and Mumbai partner data (1-2 % noise), modern-trade EDI
              (exact), MSEDCL outage notifications (10 % of ward-days missing).
* hidden    - never in the feed: true demand and lost sales, households by pool, each shop's caution and
              memory, the hidden hub demand level, the true parameters.

``truth_day`` returns the hidden quantities for verification only (V&V, goal truth); the twin never
calls it.
"""
from __future__ import annotations

import numpy as np

from ..config import NHUB, NPROD, NWARD

OBSERVABILITY = [
    ("Plant stock by age, powder, cash, reefers, loads on the road", "measured", "brand ERP / fleet", "none"),
    ("Orders received, dispatches, accepted deliveries (hub x product)", "measured", "order book / van returns",
     "none"),
    ("Production, milk intake, plan, action, Thursday flag", "measured", "plant / brand", "none"),
    ("Late vans per hub", "measured", "route sheets", "none"),
    ("Weather today and 7-day forecast; festival calendar", "measured", "IMD / Open-Meteo, calendar", "none"),
    ("Flood closure, reefer-crunch notice, hub failure, rival promotion", "measured",
     "own events / transporter / market intelligence", "announced length only"),
    ("Kirana sales, stock by age, stock-out share (hub x product)", "reported", "shop reports R12 -> U7",
     "65-85 % of shops report; 3 % noise"),
    ("Kirana waste (hub x product, and by ward)", "reported", "returns and complaints", "10 % noise"),
    ("Dark-store sales, stock, stock-outs", "reported", "app partner feed", "1 % noise"),
    ("Modern-trade sales and stock", "reported", "EDI", "exact"),
    ("Mumbai sales and stock", "reported", "Mumbai distributor", "2 % noise"),
    ("Outages per ward (start, hours)", "reported", "MSEDCL notifications", "10 % of ward-days missing"),
    ("True demand, lost sales, households, caution, hidden demand level", "hidden", "-", "-"),
]


def _nz(rng, shape, sd):
    return rng.lognormal(-sd ** 2 / 2, sd, shape) if sd > 0 else np.ones(shape)


def observe_day(e, rng: np.random.Generator | None = None, noise: float = 1.0) -> dict:
    """The day just simulated (e.t - 1), as the brand sees it. ``noise`` scales every report error
    (0 = perfect reports, for tests)."""
    d = e.t - 1
    rng = rng or np.random.default_rng([e.seed, 91, d])
    lg = e.log
    n = lambda shape, sd: _nz(rng, shape, sd * noise)
    O = dict(t=d, dow=d % 7, doy=d % 364, cal_year=int(e.cal_year(d)))       # today's date is public
    # ---------------- measured
    O.update(tmax=float(lg["tmax"][d]), tmax_week=np.array(e.week_tmax, float), fest=int(lg["festival"][d]),
             promo=int(lg["promo"][d]), heat=int(lg["heat"][d]), flood=int(lg["flood"][d]), route=float(lg["route"][d]),
             crunch=int(lg["crunch"][d]), hub_failed=np.array(lg["h_failed"][d], float), thursday=int(lg["thursday"][d]),
             milk=float(lg["milk"][d]), milk_avail=float(lg["milk_avail"][d]), production=lg["production"][d].copy(),
             plant=e.plant.sum(-1).copy(), plant_age=e.plant.copy(), powder=float(e.powder), cash=float(e.cash),
             working=float(e.working), broken=float(e.broken), held=e.held.sum(-1).copy(),
             arriving=e.arriving.sum(-1).copy(), arriving_age=e.arriving.copy(), held_age=e.held.copy(),
             kir_req=lg["hp_kir_req"][d].copy(), kir_order=lg["hp_kir_order"][d].copy(),
             kir_deliv=lg["hp_kir_deliv"][d].copy(), ds_deliv=lg["hp_ds_deliv"][d].copy(),
             ds_order=lg["hp_ds_order"][d].copy(), mt_deliv=lg["mt_deliv_p"][d].copy(),
             mum_arr=lg["mum_arr_p"][d].copy(), mum_order=e.mumorder.copy(), mt_order=e.mtorder.copy(),
             late=np.array(lg["h_late"][d], float), revenue=float(lg["revenue"][d]), cost=float(lg["cost"][d]),
             plan=lg["plan"][d].copy(), plant_waste=lg["plant_waste"][d].copy(),
             week_orders=np.array(e.week_orders, float) if e.week_orders else np.zeros((0, NPROD)),
             action={k: (np.array(v, float) if np.ndim(v) else v) for k, v in e.action.items()},
             mum_transit_waste=lg["mum_transit_waste_p"][d].copy())
    # ---------------- reported (noisy, partial)
    cover = rng.uniform(0.65, 0.85, NHUB)                                     # share of shops reporting
    sd_cov = 0.03 / np.sqrt(cover)                                            # scaling-up error
    s_ = sd_cov[:, None] * noise
    O["kir_sales"] = lg["hp_kir_sold"][d] * (rng.lognormal(-s_ ** 2 / 2, s_, (NHUB, NPROD)) if noise > 0 else 1.0)
    nrep = np.maximum(1, np.round(cover * e.n_shops_hub)).astype(int)
    so_true = np.clip(lg["hp_kir_so"][d], 0, 1)
    O["kir_so"] = (rng.binomial(nrep[:, None], so_true) / nrep[:, None]) if noise > 0 else so_true.copy()
    O["kir_stock"] = lg["hp_kir_stock"][d] * n((NHUB, NPROD), 0.03)
    O["kir_stock_age"] = e._hub(e.kst) * n((NHUB, 1, 1), 0.03)
    O["kir_waste"] = lg["hp_kir_waste"][d] * n((NHUB, NPROD), 0.10)
    O["kir_waste_ward"] = np.asarray(lg["w_waste"][d], float) * n(NWARD, 0.10)     # by ward office
    O["ds_sales"] = lg["hp_ds_sold"][d] * n((NHUB, NPROD), 0.01)
    O["ds_so"] = np.clip(lg["hp_ds_so"][d], 0, 1).copy()
    O["ds_stock"] = lg["hp_ds_stock"][d] * n((NHUB, NPROD), 0.01)
    O["ds_stock_age"] = e._hub(e.dsst, ds=True) * n((NHUB, 1, 1), 0.01)
    O["ds_waste"] = lg["hp_ds_waste"][d] * n((NHUB, NPROD), 0.05)
    O["mt_sales"] = lg["mt_sold_p"][d].copy()
    O["mt_stock_age"] = (e.mt_w + e.mt_s).copy()
    O["mt_w_age"], O["mt_s_age"] = e.mt_w.copy(), e.mt_s.copy()
    O["mt_so"] = (e.mt_s.sum(-1) < 1.0).astype(float)
    O["mt_waste"] = lg["mt_waste_p"][d].copy()
    O["mum_sales"] = lg["mum_sold_p"][d] * n(NPROD, 0.02)
    O["mum_stock_age"] = e.mum.copy() * n((1, 1), 0.02)
    O["mum_so"] = (e.mum.sum(-1) < 1.0).astype(float)
    O["mum_waste"] = lg["mum_waste_p"][d] * n(NPROD, 0.05)
    cut = np.array(lg["w_cut"][d], float)
    hours = np.array(lg["w_cut_hours"][d], float)
    miss = rng.random(NWARD) < 0.10 * min(1.0, noise) if noise > 0 else np.zeros(NWARD, bool)
    O["cut"] = np.where(miss, np.nan, cut)
    O["cut_hours"] = np.where(miss, np.nan, hours)
    return O


def truth_day(e) -> dict:
    """HIDDEN quantities of the day just simulated: for V&V and the dashboard's 'reality' panel only."""
    d = e.t - 1
    lg = e.log
    return dict(t=d, kir_dem=lg["hp_kir_dem"][d].copy(), kir_lost=lg["hp_kir_lost"][d].copy(),
                ds_dem=lg["hp_ds_dem"][d].copy(), ds_lost=lg["hp_ds_lost"][d].copy(),
                mt_dem=lg["mt_dem_p"][d].copy(), mum_dem=lg["mum_dem_p"][d].copy(),
                kir_sold=lg["hp_kir_sold"][d].copy(), ds_sold=lg["hp_ds_sold"][d].copy(),
                mt_sold=lg["mt_sold_p"][d].copy(), mum_sold=lg["mum_sold_p"][d].copy(),
                loyal=e.loyal.copy(), migrant=e.migrant.copy(), rival=e.rival.copy(),
                caution=e._hub(e.k) / e.n_shops_hub, hub_dmult=e.hub_dmult.copy(),
                waste=(lg["kir_waste_p"][d] + lg["ds_waste_p"][d] + lg["mt_waste_p"][d] + lg["mum_waste_p"][d] +
                       lg["plant_waste"][d]).copy(), production=lg["production"][d].copy())
