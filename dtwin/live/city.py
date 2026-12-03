"""Live city view (moved unchanged from dtwin/live.py: dtwin/live/ is the v2 package; dtwin.live re-exports every name, so `from dtwin.live import ...` works as before): per-actor daily tables from an engine run (log_live=True), the checks that tie them
to the stored showcase tables, and the static city geometry the viewer draws.

Every number here is an engine value; positions (shops, dark stores, depots, plant) are synthetic."""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from .. import schema
from ..config import EXPRESSWAY, HUBS, MUMBAI_LATLON, NHUB, OLD_HIGHWAY, PLANT_LATLON, PRODUCTS, WAREHOUSE_LATLON
from ..engine import LIVE_DS, LIVE_SHOP

U8 = ("late", "rationed")                      # 0/1 flags


def _f32(df: pd.DataFrame, skip=(), on=True) -> pd.DataFrame:
    for c in df.columns if on else ():
        if c in skip:
            continue
        df[c] = df[c].astype("uint8") if c in U8 else df[c].astype("float32")
    return df


def live_frames(e, eval_only: bool = True, f32: bool = True) -> dict:
    """Tidy daily tables from ``e.live`` ([day][entity] arrays). Units float32, flags uint8 (f32=False keeps
    float64, for the 1e-6 conservation checks)."""
    lv = e.live
    d0 = e.warmup_days if eval_only else 0
    days = np.arange(d0, e.t)
    nd = len(days)

    def tidy(block, keys, n, id_cols):
        df = pd.DataFrame({"day": np.repeat(days, n).astype("int16"), **id_cols})
        for k in keys:
            df[k] = block[k][d0:e.t].reshape(-1)
        return _f32(df, skip=("day", *id_cols), on=f32)

    n = e.p.n_kirana
    shop = tidy(lv["shop"], LIVE_SHOP, n, {"shop_id": np.tile(np.arange(n, dtype="uint16"), nd)})
    R = e.p.routes_per_hub
    nr = NHUB * R
    route = tidy(lv["route"], ("late", "load", "load_after"), nr,
                 {"hub_idx": np.tile(np.repeat(np.arange(NHUB, dtype="uint8"), R), nd),
                  "route": np.tile(np.tile(np.arange(R, dtype="uint8"), NHUB), nd)})
    route["n_shops"] = np.tile(np.bincount(e.shop_hub * R + e.shop_route, minlength=nr), nd).astype("uint16")
    ds = tidy(lv["ds"], LIVE_DS, e.nds, {"ds_id": np.tile(np.arange(e.nds, dtype="uint8"), nd)})
    hub = tidy(lv["hub"], ("shipped_dawn", "shipped_after", "refused", "requested", "rationed"), NHUB,
               {"hub_idx": np.tile(np.arange(NHUB, dtype="uint8"), nd)})
    c = lv["city"]
    city = pd.DataFrame({"day": days.astype("int16"), **{k: v[d0:e.t] for k, v in c.items() if v.ndim == 1}})
    for j, pn in enumerate(PRODUCTS):
        city[f"fill_p_{pn.lower()}"] = c["fill_p"][d0:e.t, j]
    city = _f32(city, skip=("day",), on=f32)
    return dict(live_shop_daily=shop, live_route_daily=route, live_ds_daily=ds, live_hub_daily=hub,
                live_city_daily=city)


def write_live(frames: dict, scenario: str, policy: str, out=schema.OUT):
    d = schema.live_dir(scenario, policy, out)
    for name, df in frames.items():
        schema.write(df, name, out=d)
    return d


def read_live(scenario: str, policy: str, out=schema.OUT) -> dict | None:
    d = schema.live_dir(scenario, policy, out)
    if not all((d / f"{t}.parquet").exists() for t in schema.LIVE_TABLES):
        return None
    return {t: schema.read(t, out=d) for t in schema.LIVE_TABLES}


LIVE_KEYS = dict(city_daily=["day"], hub_daily=["day", "hub"], ward_daily=["day", "ward_idx"])


def build_run(scenario: str, policy: str, years: int = 2) -> dict:
    """Rerun one seed-0 showcase run with log_live=True; write its live tables only if it reproduces the
    stored city/hub/ward tables (eval days) and passes the accounting identities."""
    import time
    from ..experiments import make_engine
    t0 = time.time()
    rid = f"{scenario}|{policy}|0"
    e = make_engine(scenario, policy, 0, years, log_live=True).run()
    fresh = dict(city_daily=e.city_frame(), hub_daily=e.hub_frame(), ward_daily=e.ward_frame())
    diffs, stored = {}, {}
    for name, key in LIVE_KEYS.items():
        old = schema.read(name)
        old = old[old.run_id == rid]
        stored[name] = old
        if old.empty:
            diffs[name] = ["no stored rows for this run"]
            continue
        d = frame_diff(fresh[name][fresh[name].day >= e.warmup_days], old, key)
        if d:
            diffs[name] = d
    out = dict(run=rid, seconds=time.time() - t0, diffs=diffs, conservation=[])
    if diffs:
        return out
    out["conservation"] = conservation(e, live_frames(e, f32=False), stored["hub_daily"], stored["city_daily"])
    if not out["conservation"]:
        d = write_live(live_frames(e), scenario, policy)
        out["mb"] = sum(f.stat().st_size for f in d.glob("*.parquet")) / 1e6
        if not (schema.LIVE / "geometry.json").exists() or not (schema.OUT / "dark_stores.parquet").exists():
            c = city_engine()
            write_masters(c, city_geometry(c, refresh=True))
    out["seconds"] = time.time() - t0
    return out


# ------------------------------------------------------------------ checks
def conservation(e, frames: dict, hub: pd.DataFrame, city: pd.DataFrame, tol: float = 1e-6) -> list:
    """The six accounting identities of the spec on one run. ``hub`` / ``city`` are that run's
    hub_daily / city_daily rows (eval days). Returns a list of failures (empty = pass)."""
    bad = []
    s = frames["live_shop_daily"].astype({c: "float64" for c in LIVE_SHOP})
    hub_of = np.asarray(e.shop_hub)[s.shop_id.to_numpy()]
    s = s.assign(hub=np.asarray(HUBS)[hub_of])
    g = s.assign(sold=s.sold_m + s.sold_a, deliv=s.deliv_dawn + s.deliv_late + s.deliv_after) \
        .groupby(["day", "hub"])[["sold", "deliv"]].sum()
    h = hub.set_index(["day", "hub"]).loc[g.index]

    def chk(name, a, b, t=tol):
        err = float(np.max(np.abs(np.asarray(a, float) - np.asarray(b, float)) / np.maximum(1.0, np.abs(b))))
        if not err <= t:
            bad.append(f"{name}: max rel err {err:.3g}")

    chk("hub kir_sold = sum shop sold", g.sold, h.kir_sold)
    chk("hub kir_deliv = sum shop deliv", g.deliv, h.kir_deliv)
    # sold + lost = demand: lost is demand - sold by construction, so check sold <= demand and lost >= 0
    lost = (s.dem_m + s.dem_a) - (s.sold_m + s.sold_a)
    if (lost < -tol).any() or (s.sold_m > s.dem_m + tol).any() or (s.sold_a > s.dem_a + tol).any():
        bad.append("shop sold > demand on some day")
    chk("shop stock_close = open + deliv - sold - waste",
        s.stock_open + s.deliv_dawn + s.deliv_late + s.deliv_after - s.sold_m - s.sold_a - s.waste, s.stock_close)
    chk("shop shipped - accepted = refused", s.shipped - s.deliv_dawn - s.deliv_late - s.deliv_after, s.refused)
    R = e.p.routes_per_hub
    rl = s.assign(rix=hub_of * R + np.asarray(e.shop_route)[s.shop_id.to_numpy()]).groupby(["day", "rix"]).shipped.sum()
    r = frames["live_route_daily"]
    r = r.assign(rix=r.hub_idx.astype(int) * R + r.route.astype(int)).set_index(["day", "rix"]).load
    chk("route load = sum shipped", r.reindex(rl.index), rl)
    if (r.drop(rl.index, errors="ignore") != 0).any():
        bad.append("load on a route with no shops")
    ds = frames["live_ds_daily"].astype({c: "float64" for c in LIVE_DS}).groupby("day").sold.sum()
    chk("city ds_sold = sum dark-store sold", ds, city.set_index("day").loc[ds.index, "ds_sold"])
    return bad


# ------------------------------------------------------------------ city geometry (synthetic positions)
KM_X = 111.32 * np.cos(np.radians(18.52))      # km per degree of longitude at Pune
KM_Y = 110.57


def _km(lonlat):
    a = np.asarray(lonlat, float)
    return np.c_[a[..., 0] * KM_X, a[..., 1] * KM_Y] if a.ndim == 2 else np.array([a[0] * KM_X, a[1] * KM_Y])


def _ward_rings() -> dict:
    gj = json.loads((schema.OUT / "pune_wards.geojson").read_text())
    out = {}
    for ft in gj["features"]:
        g = ft["geometry"]
        polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
        out.setdefault(ft["properties"]["office"], []).extend(np.asarray(p[0], float)[:, :2] for p in polys)
    return out


def _centroid(ring):
    x, y = ring[:, 0], ring[:, 1]
    c = x * np.roll(y, -1) - np.roll(x, -1) * y
    a = c.sum() / 2
    return np.array([((x + np.roll(x, -1)) * c).sum() / (6 * a), ((y + np.roll(y, -1)) * c).sum() / (6 * a)])


def _inside(pt, rings) -> bool:
    from ..experiments import _in_rings
    return bool(_in_rings(np.array([pt[0]]), np.array([pt[1]]), rings)[0])


def _outline(rings) -> list:
    """Outer boundary of a group of wards: edges used by exactly one ring, chained into paths."""
    key = lambda p: (round(p[0], 6), round(p[1], 6))
    cnt = {}
    for r in rings:
        for a, b in zip(r[:-1], r[1:]):
            e = tuple(sorted((key(a), key(b))))
            cnt[e] = cnt.get(e, 0) + 1
    edges = [e for e, c in cnt.items() if c == 1]
    adj = {}
    for a, b in edges:
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    seen, paths = set(), []
    for a, b in edges:
        if (a, b) in seen:
            continue
        path, cur, prev = [a], b, a
        seen.add((a, b))
        while True:
            path.append(cur)
            nxt = [n for n in adj[cur] if n != prev and tuple(sorted((cur, n))) not in seen]
            if not nxt:
                break
            seen.add(tuple(sorted((cur, nxt[0]))))
            prev, cur = cur, nxt[0]
        paths.append(path)
    return paths


def _tour(depot_km, pts_km, max_passes=50) -> list:
    """Open route from the depot: nearest neighbour, then 2-opt (at most max_passes passes)."""
    n = len(pts_km)
    left, cur, order = list(range(n)), depot_km, []
    while left:
        j = min(left, key=lambda k: np.hypot(*(pts_km[k] - cur)))
        order.append(j)
        left.remove(j)
        cur = pts_km[j]
    P = lambda o: np.vstack([depot_km, pts_km[o]])
    d = lambda a, b: float(np.hypot(*(a - b)))
    for _ in range(max_passes):
        better = False
        path = P(order)
        for i in range(1, n):
            for k in range(i + 1, n + 1):
                old = d(path[i - 1], path[i]) + (d(path[k], path[k + 1]) if k < n else 0.0)
                new = d(path[i - 1], path[k]) + (d(path[i], path[k + 1]) if k < n else 0.0)
                if new < old - 1e-9:
                    order[i - 1:k] = order[i - 1:k][::-1]
                    path = P(order)
                    better = True
        if not better:
            break
    return order


def _catmull(pts, per_seg=4):
    """Catmull-Rom through pts (lon, lat), per_seg samples per segment; returns (path, vertex index of each pt)."""
    pts = np.asarray(pts, float)
    if len(pts) < 2:
        return pts, list(range(len(pts)))
    ext = np.vstack([2 * pts[0] - pts[1], pts, 2 * pts[-1] - pts[-2]])
    out, idx = [], []
    for i in range(len(pts) - 1):
        p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
        idx.append(len(out))
        for t in np.arange(per_seg) / per_seg:
            out.append(0.5 * (2 * p1 + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t +
                              (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    idx.append(len(out))
    out.append(pts[-1])
    return np.asarray(out), idx


def positions(e) -> dict:
    """Synthetic positions of every actor (the one place to swap in real OSM locations later)."""
    from ..experiments import shop_points
    wards = pd.read_parquet(schema.OUT / "wards.parquet").sort_values("ward_idx")
    office = wards.office.to_numpy()
    s_lon, s_lat = shop_points(office[e.shop_ward], seed=7)          # same call as grid() -> shops.parquet
    d_lon, d_lat = shop_points(office[e.ds_ward], seed=11)
    top4 = wards.sort_values("population", ascending=False).office.to_numpy()[:4]
    m_lon, m_lat = shop_points(top4, seed=13)
    rings = _ward_rings()
    depots = []
    for h in range(NHUB):
        w = wards[wards.hub == HUBS[h]]
        pt = np.array([np.average(w.lon, weights=w.population), np.average(w.lat, weights=w.population)])
        hr = [r for o in w.office for r in rings[o]]
        target = _centroid(max(rings[w.sort_values("population").office.iloc[-1]], key=len))
        for _ in range(40):                       # move toward the most populous ward until inside the hub
            if _inside(pt, hr):
                break
            pt = pt + 0.05 * (target - pt)
        depots.append(pt)
    return dict(shops=np.c_[s_lon, s_lat], darks=np.c_[d_lon, d_lat], supermarkets=np.c_[m_lon, m_lat],
                supermarket_office=list(top4), depots=np.asarray(depots),
                plant=np.array(PLANT_LATLON[::-1]), warehouse=np.array(WAREHOUSE_LATLON[::-1]))


def _fingerprint(e) -> str:
    h = hashlib.sha1()
    for a in (e.shop_hub, e.shop_ward, e.shop_route, e.ds_ward, np.round(e.ref_kir, 6)):
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:16]


def city_geometry(e, cache: bool = True, refresh: bool = False) -> dict:
    """Static geometry shared by every run of this city: wards (real), actors (synthetic), routes, corridors.
    Coordinates are [lon, lat]. Cached in outputs/live/geometry.json, keyed on the city's fingerprint; another
    city (e.g. a mirror engine with other parameters) is computed but never overwrites the cache unless refresh."""
    fp = _fingerprint(e)
    f = schema.LIVE / "geometry.json"
    old_fp = None
    if cache and f.exists():
        g = json.loads(f.read_text())
        old_fp = g.get("fingerprint")
        if old_fp == fp and not refresh:
            return g
    pos = positions(e)
    wards = pd.read_parquet(schema.OUT / "wards.parquet").sort_values("ward_idx")
    rings = _ward_rings()
    r5 = lambda a: np.round(np.asarray(a, float), 5).tolist()
    ward_list = []
    for _, w in wards.iterrows():
        rs = rings[w.office]
        ward_list.append(dict(idx=int(w.ward_idx), office=w.office, hub=w.hub, hub_idx=HUBS.index(w.hub),
                              population=int(w.population), households=int(w.households),
                              rings=[r5(r) for r in rs], centroid=r5(_centroid(max(rs, key=len))),
                              office_pt=r5([w.lon, w.lat])))
    hub_outlines = []
    for h in range(NHUB):
        hr = [r for o in wards[wards.hub == HUBS[h]].office for r in rings[o]]
        hub_outlines.append([r5(p) for p in _outline(hr)])
    # van routes: (hub, route) -> [depot, shops in tour order], curved
    R = e.p.routes_per_hub
    s_km, routes = _km(pos["shops"]), []
    shop_frac = np.zeros(e.p.n_kirana)
    for h in range(NHUB):
        dep = pos["depots"][h]
        for r in range(R):
            ids = np.where((e.shop_hub == h) & (e.shop_route == r))[0]
            if len(ids) == 0:
                routes.append(dict(hub=h, route=r, shops=[], path=[r5(dep)], cum=[0.0]))
                continue
            order = ids[_tour(_km(dep), s_km[ids])]
            path, vix = _catmull(np.vstack([dep, pos["shops"][order]]))
            seg = np.hypot(*((_km(path[1:]) - _km(path[:-1])).T))
            cum = np.r_[0.0, np.cumsum(seg)]
            tot = max(cum[-1], 1e-9)
            shop_frac[order] = cum[vix[1:]] / tot
            routes.append(dict(hub=h, route=r, shops=order.tolist(), path=r5(path),
                               cum=np.round(cum / tot, 4).tolist(), km=round(float(tot), 2)))
    mu = e.ref_kir.sum(1)
    shops = dict(lonlat=r5(pos["shops"]), hub=e.shop_hub.tolist(), ward=e.shop_ward.tolist(),
                 route=e.shop_route.tolist(), frac=np.round(shop_frac, 4).tolist(), mean_units=np.round(mu, 2).tolist(),
                 fridge=np.round(e.fridge, 1).tolist(), battery=e.battery.astype(int).tolist(),
                 k_base=np.round(e.k_base, 3).tolist())
    corridor = lambda pts: r5(_catmull(np.asarray(pts, float)[:, ::-1], 6)[0])
    g = dict(fingerprint=fp, scale=float(e.p.scale), hubs=HUBS, routes_per_hub=R,
             wards=ward_list, hub_outlines=hub_outlines,
             depots=r5(pos["depots"]), plant=r5(pos["plant"]), warehouse=r5(pos["warehouse"]),
             supermarkets=dict(lonlat=r5(pos["supermarkets"]), office=pos["supermarket_office"]),
             darks=dict(lonlat=r5(pos["darks"]), hub=e.ds_hub.tolist(), ward=e.ds_ward.tolist()),
             shops=shops, routes=routes,
             mumbai=dict(point=r5(MUMBAI_LATLON[::-1]), expressway=corridor(EXPRESSWAY),
                         old_highway=corridor(OLD_HIGHWAY)),
             tags=dict(wards="real (DataMeet PMC wards)", shops="synthetic", darks="synthetic", depots="synthetic",
                       supermarkets="synthetic", plant="schematic", warehouse="schematic", corridors="schematic"))
    if cache and (refresh or old_fp is None or old_fp == fp):
        schema.LIVE.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(g, separators=(",", ":")))
    return g


def city_engine():
    """An un-run engine with the grid's parameters: the city (shops, routes, wards) of every showcase run."""
    from ..engine import Engine
    from ..experiments import base_params
    return Engine(params=base_params())


def write_masters(e, g: dict):
    """dark_stores and supermarkets tables (synthetic positions) through the data contract."""
    wards = pd.read_parquet(schema.OUT / "wards.parquet").set_index("ward_idx")
    ll = np.asarray(g["darks"]["lonlat"])
    schema.write(pd.DataFrame(dict(ds_id=np.arange(e.nds), hub=[HUBS[h] for h in e.ds_hub], ward_idx=e.ds_ward,
                                   office=wards.office.reindex(e.ds_ward).to_numpy(), lat=ll[:, 1], lon=ll[:, 0])),
                 "dark_stores")
    sm = np.asarray(g["supermarkets"]["lonlat"])
    schema.write(pd.DataFrame(dict(sm_id=np.arange(len(sm)), office=g["supermarkets"]["office"], lat=sm[:, 1],
                                   lon=sm[:, 0])), "supermarkets")


def frame_diff(new: pd.DataFrame, old: pd.DataFrame, key: list) -> list:
    """Columns that differ between a fresh frame and the stored table (exact, else rtol 1e-12)."""
    new = new.sort_values(key).reset_index(drop=True)
    old = old.sort_values(key).reset_index(drop=True)
    if len(new) != len(old):
        return [f"row count {len(new)} vs {len(old)}"]
    bad = []
    for c in old.columns:
        if c not in new.columns:
            continue
        a, b = new[c].to_numpy(), old[c].to_numpy()
        if a.dtype.kind in "fcbiu" and b.dtype.kind in "fcbiu":
            a, b = a.astype(float), b.astype(float)
            if not (np.array_equal(a, b) or np.allclose(a, b, rtol=1e-12, atol=0)):
                bad.append(f"{c} (max abs diff {np.nanmax(np.abs(a - b)):.3g})")
        elif not np.array_equal(a.astype(str), b.astype(str)):
            bad.append(c)
    return bad
