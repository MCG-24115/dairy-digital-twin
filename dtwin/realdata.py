"""Real data: download, cache, clean, and turn into model inputs and validation anchors.

Every file is fetched from a public URL, cached under ``data/raw_sources`` with its
SHA-256, and processed into tidy CSVs under ``data/real``. If the network is not
reachable the cached copies are used, so runs are reproducible offline.

Small official tables that are only published as PDFs (MSEDCL reliability reports,
Department of Consumer Affairs prices) are transcribed below with their source URL;
``data/real/SOURCES.md`` lists everything.
"""
from __future__ import annotations

import hashlib
import io
import json
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw_sources"
REAL = ROOT / "data" / "real"

SOURCES = {
    "pune_weather_hourly": dict(
        url="https://raw.githubusercontent.com/AmeyaPardhi/Weather-Prediction-for-Pune-Region/main/DataSet/raw/pune.csv",
        file="pune_weather_hourly_2017_2022.csv", licence="Unlicense (public domain)",
        note="Hourly Pune observations 2017-01-01..2022-03-11 (World Weather Online grid). Used for tmax; "
             "rainfall in this grid cell is ghat-influenced (1,600-2,800 mm/yr vs ~720 mm in the city), so it is "
             "not used for city rain."),
    "mumbai_weather_daily": dict(
        url="https://raw.githubusercontent.com/Saatvik2006/Climate_Analysis/main/data/Mumbai_1990_2022_Santacruz.csv",
        file="mumbai_santacruz_1990_2022.csv", licence="Meteostat-derived, CC BY-NC 4.0",
        note="Daily IMD Santacruz station 1990-2022 (tavg, tmin, tmax, prcp); ~39% of rain days missing."),
    "pune_ward_census": dict(
        url="https://raw.githubusercontent.com/OmuNaman/pune-sim/master/data/anchors/pmc_wardwise_census2011.csv",
        file="pmc_wardwise_census2011.csv", licence="Public domain (PMC open data via OpenCity)",
        note="Census 2011 by census ward with the PMC ward office (Ward Name) each belongs to."),
    "pune_admin_wards": dict(
        url="https://raw.githubusercontent.com/OmuNaman/pune-sim/master/data/anchors/datameet_pune_wards.zip",
        file="datameet_pune_wards.zip", licence="ODbL (DataMeet)",
        note="15 PMC administrative ward office boundaries (GeoJSON) and office coordinates; DataMeet Pune_wards repo, vendored copy (github.com/datameet/Pune_wards)."),
    # v2: complete, gap-free daily weather (replaces the WWO grid, which stops on 2022-03-11)
    "pune_weather_openmeteo": dict(
        url="https://archive-api.open-meteo.com/v1/archive?latitude=18.52&longitude=73.86&start_date=2017-01-01"
            "&end_date=2025-12-31&daily=temperature_2m_max,temperature_2m_min,precipitation_sum&timezone=Asia%2FKolkata",
        file="pune_openmeteo_2017_2025.json", licence="CC BY 4.0 (Open-Meteo, ERA5 reanalysis)",
        note="Daily Pune (Shivajinagar, 18.52N 73.86E) tmax/tmin/precipitation 2017-2025, complete. Reanalysis runs "
             "about 0.7 C cooler than the WWO grid in Apr-May, so the hot-day threshold is 38 C (see EDA)."),
    "mumbai_weather_openmeteo": dict(
        url="https://archive-api.open-meteo.com/v1/archive?latitude=19.08&longitude=72.88&start_date=2017-01-01"
            "&end_date=2025-12-31&daily=temperature_2m_max,temperature_2m_min,precipitation_sum&timezone=Asia%2FKolkata",
        file="mumbai_openmeteo_2017_2025.json", licence="CC BY 4.0 (Open-Meteo, ERA5 reanalysis)",
        note="Daily Mumbai (Santacruz area) tmax/tmin/precipitation 2017-2025, complete."),
    "pune_osm_shops": dict(
        url="https://overpass-api.de/api/interpreter?data=" +
            "%5Bout%3Ajson%5D%5Btimeout%3A90%5D%3B%28node%5B%22shop%22~%22%5E%28convenience%7Csupermarket%7Cdairy%7C"
            "general%7Cgrocery%7Ckiosk%29%24%22%5D%2818.42%2C73.74%2C18.66%2C74.00%29%3Bway%5B%22shop%22~%22%5E%28"
            "convenience%7Csupermarket%7Cdairy%7Cgeneral%7Cgrocery%29%24%22%5D%2818.42%2C73.74%2C18.66%2C74.00%29%3B"
            "%29%3Bout%20center%20tags%3B",
        file="pune_osm_shops.json", licence="ODbL (OpenStreetMap contributors)",
        note="Food-retail points in the Pune bbox (convenience, supermarket, dairy, general, grocery, kiosk). OSM maps "
             "only a few hundred of Pune's kiranas, so it is used for relative density and supermarket locations, "
             "never for shop counts."),
}

# Festival dates (lunar calendar, they move every year). Transcribed from the public Hindu calendar;
# Sankranti is fixed on 14 Jan. Ganeshotsav = Chaturthi + 10 days; Diwali = Lakshmi Puja -2 .. +2 days.
FESTIVAL_DATES = pd.DataFrame([
    # year, gudi_padwa, ganesh_chaturthi, diwali (Lakshmi Puja)
    (2017, "2017-03-28", "2017-08-25", "2017-10-19"), (2018, "2018-03-18", "2018-09-13", "2018-11-07"),
    (2019, "2019-04-06", "2019-09-02", "2019-10-27"), (2020, "2020-03-25", "2020-08-22", "2020-11-14"),
    (2021, "2021-04-13", "2021-09-10", "2021-11-04"), (2022, "2022-04-02", "2022-08-31", "2022-10-24"),
    (2023, "2023-03-22", "2023-09-19", "2023-11-12"), (2024, "2024-04-09", "2024-09-07", "2024-11-01"),
    (2025, "2025-03-30", "2025-08-27", "2025-10-21"), (2026, "2026-03-19", "2026-09-14", "2026-11-08"),
], columns=["year", "gudi_padwa", "ganesh_chaturthi", "diwali"])
HOT_C, HOT_DAYS = 38.0, 3          # heat week = >= 3 days with reanalysis tmax >= 38 C (~39-40 C at the station)
WEEK0 = (1, 5)                     # model day 0 of a year = 5 January (a Monday in 2026; metrics.BASE_DATE)

# ---------------------------------------------------------------- transcribed official tables
# MSEDCL circle/zone reliability indices excluding AG feeders (monthly; SAIFI = interruptions per
# consumer, SAIDI = minutes per consumer, CAIDI = minutes per interruption).
MSEDCL = pd.DataFrame([
    # month, area, SAIFI, SAIDI, CAIDI, source
    ("2018-09", "Pune zone", 1.38, 62.10, 44.96, "https://www.mahadiscom.in/wp-content/uploads/2019/03/Sept-18_RI-17.12.18.pdf"),
    ("2018-09", "Rastapeth (urban) circle", 1.55, 49.55, 31.92, "https://www.mahadiscom.in/wp-content/uploads/2019/03/Sept-18_RI-17.12.18.pdf"),
    ("2018-09", "Pune rural circle", 1.24, 76.95, 61.96, "https://www.mahadiscom.in/wp-content/uploads/2019/03/Sept-18_RI-17.12.18.pdf"),
    ("2025-02", "Pune zone", 2.36, 125.97, 53.35, "https://www.mahadiscom.in/wp-content/uploads/2026/02/Feb-25-RI-aw.pdf"),
    ("2025-02", "Rastapeth (urban) circle", 1.92, 74.92, 38.98, "https://www.mahadiscom.in/wp-content/uploads/2026/02/Feb-25-RI-aw.pdf"),
    ("2025-02", "Pune rural circle", 4.09, 172.46, 42.21, "https://www.mahadiscom.in/wp-content/uploads/2026/02/Feb-25-RI-aw.pdf"),
    ("2025-12", "Pune zone", 1.42, 75.09, 52.81, "https://www.mahadiscom.in/wp-content/uploads/2026/02/RI-DEC25-wp.pdf"),
    ("2025-12", "MSEDCL state", 2.57, 138.47, 53.79, "https://www.mahadiscom.in/wp-content/uploads/2026/02/RI-DEC25-wp.pdf"),
], columns=["month", "area", "saifi", "saidi_min", "caidi_min", "source"])

# Retail milk price, rupees per litre (Department of Consumer Affairs Price Monitoring via CEIC / DoAC).
PRICES = pd.DataFrame([
    ("2023-03", "Pune", 55.0, "DoAC retail cow/buffalo milk, monthly", "https://www.ceicdata.com/en/india/retail-price-department-of-agriculture-and-cooperation-food-by-cities-milk-cow-buffalo"),
    ("2023-03", "Mumbai", 64.0, "DoAC retail cow/buffalo milk, monthly", "https://www.ceicdata.com/en/india/retail-price-department-of-agriculture-and-cooperation-food-by-cities-milk-cow-buffalo"),
    ("2024-04", "All-India average", 59.14, "DCA daily retail milk", "https://www.ceicdata.com/en/india/retail-price-department-of-consumer-affairs-agriculture-commodities-daily-by-cities-milk"),
], columns=["month", "city", "rs_per_litre", "series", "source"])

# Volume anchors used by the 1:10 scale (team research; see project report)
ANCHORS = pd.DataFrame([
    ("Pune city milk demand", 1.8e6, 2.0e6, "litre/day", "team research (report: Pune 18-20 lakh L/day)"),
    ("Mumbai city milk demand", 4.5e6, 6.0e6, "litre/day", "team research (report: Mumbai 45-60 lakh L/day)"),
    ("Flood-day collection retained", 2.5 / 13, 2.5 / 13, "share", "Gokul 2019 Kolhapur flood: 2.5 of 13 lakh L"),
    ("Pune dark stores (all apps)", 293, 293, "stores", "team research (report)"),
    ("PMC population 2011", 3124458, 3124458, "people", "Census 2011 PMC total"),
], columns=["anchor", "low", "high", "unit", "source"])

# The 15 PMC ward offices grouped into the twin's 5 hubs (3 contiguous wards each)
HUB_OF_OFFICE = {
    "Aundh": "H1", "Kothrud": "H1", "Warje-Karvenagar": "H1",
    "Ghole Road": "H2", "Kasba-Vishrambaug": "H2", "Bhavani Peth": "H2",
    "Dhole Patil Road": "H3", "Sangamwadi-Yerawada": "H3", "Nagar Road": "H3",
    "Hadapsar": "H4", "Kondhwa-Wanawadi": "H4", "Bibwewadi": "H4",
    "Tilak Road": "H5", "Sahakarnagar": "H5", "Dhankawadi": "H5",
}
CENSUS_NAME = {  # census "Ward Name" -> office name used here
    "Aundh": "Aundh", "Kothrud": "Kothrud", "Warje": "Warje-Karvenagar", "Ghole Road": "Ghole Road",
    "Kasbavish-Rambaug": "Kasba-Vishrambaug", "Bhavani Peth": "Bhavani Peth",
    "Dholepatil Road": "Dhole Patil Road", "Sangamwadi (Yerawada)": "Sangamwadi-Yerawada",
    "Nagar Road": "Nagar Road", "Hadapsar": "Hadapsar", "Yewalewadi": "Kondhwa-Wanawadi",
    "Bibvewadi": "Bibwewadi", "Tilak Road": "Tilak Road", "Sahakarnagar": "Sahakarnagar",
    "Dhankawadi": "Dhankawadi",
}
GEO_NAME = {  # datameet admin ward feature name fragment -> office
    "Aundh": "Aundh", "Ghole": "Ghole Road", "Kothrud": "Kothrud", "Warje": "Warje-Karvenagar",
    "Dhole": "Dhole Patil Road", "Sangamwadi": "Sangamwadi-Yerawada", "Yerawada": "Sangamwadi-Yerawada",
    "Nagar": "Nagar Road", "Kasba": "Kasba-Vishrambaug", "Tilak": "Tilak Road", "Sahakar": "Sahakarnagar",
    "Bibwewadi": "Bibwewadi", "Bibvewadi": "Bibwewadi", "Bhavani": "Bhavani Peth", "Hadapsar": "Hadapsar",
    "Dhankawadi": "Dhankawadi", "Dhankavadi": "Dhankawadi", "Kondhwa": "Kondhwa-Wanawadi",
}


def _match(s: str):
    """Office whose key is the longest fragment found in s (avoids 'Nagar' in 'Sahakarnagar')."""
    hits = [k for k in GEO_NAME if k.lower() in s.lower()]
    return GEO_NAME[max(hits, key=len)] if hits else None


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def fetch(verbose: bool = True) -> dict:
    """Download every source into data/raw_sources (keep the cache if offline)."""
    RAW.mkdir(parents=True, exist_ok=True)
    log = {}
    for key, s in SOURCES.items():
        dst = RAW / s["file"]
        status = "cached"
        try:
            req = urllib.request.Request(s["url"], headers={"User-Agent": "dairy-twin-course-project"})
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            if len(data) < 200 and dst.exists():
                raise ValueError("empty response")
            dst.write_bytes(data)
            status = "downloaded"
        except Exception as e:  # offline: keep cache
            if not dst.exists():
                status = f"MISSING ({type(e).__name__})"
        log[key] = dict(status=status, sha256=_sha(dst.read_bytes()) if dst.exists() else None, **s)
        if verbose:
            print(f"  {key:22s} {status}")
    (RAW / "fetch_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    return log


# ---------------------------------------------------------------- processing
def _openmeteo(key: str, city: str) -> pd.DataFrame:
    d = json.loads((RAW / SOURCES[key]["file"]).read_text(encoding="utf-8"))["daily"]
    return pd.DataFrame(dict(city=city, date=pd.to_datetime(d["time"]), tmax=d["temperature_2m_max"],
                             tmin=d["temperature_2m_min"], prcp=d["precipitation_sum"]))


def model_calendar(date: pd.Series) -> pd.DataFrame:
    """(model year, model week, model day-of-year) of real dates. Model year y starts on 5 Jan and has
    364 days, so weeks line up with the engine (week w = days 7w .. 7w+6). 1-4 Jan belong to the
    previous model year's last days (dropped if beyond day 363)."""
    date = pd.to_datetime(date)
    y = date.dt.year - ((date.dt.month == 1) & (date.dt.day < WEEK0[1])).astype(int)
    start = pd.to_datetime(y.astype(str) + f"-{WEEK0[0]:02d}-{WEEK0[1]:02d}")
    doy = (date - start).dt.days
    return pd.DataFrame(dict(myear=y, mdoy=doy, mweek=doy // 7))


def weather_daily() -> pd.DataFrame:
    """Daily weather. 'Pune' and 'Mumbai' are the complete Open-Meteo series (2017-2025) used by the
    model; the WWO grid ('Pune (WWO grid)') and the Santacruz station ('Mumbai (Santacruz)') are kept for
    the EDA comparison and the extreme-rain frequency (station rain)."""
    parts = [_openmeteo("pune_weather_openmeteo", "Pune"), _openmeteo("mumbai_weather_openmeteo", "Mumbai")]
    f = RAW / SOURCES["pune_weather_hourly"]["file"]
    if f.exists():
        p = pd.read_csv(f, usecols=["date_time", "maxtempC", "mintempC", "precipMM"])
        p["date"] = pd.to_datetime(p["date_time"]).dt.normalize()
        p = p.groupby("date").agg(tmax=("maxtempC", "max"), tmin=("mintempC", "min"),
                                  prcp=("precipMM", "sum")).reset_index()
        p["city"] = "Pune (WWO grid)"
        parts.append(p)
    f = RAW / SOURCES["mumbai_weather_daily"]["file"]
    if f.exists():
        m = pd.read_csv(f)
        m["date"] = pd.to_datetime(m["time"], format="%d-%m-%Y")
        m = m[["date", "tmax", "tmin", "prcp"]].copy()
        m["city"] = "Mumbai (Santacruz)"
        parts.append(m)
    w = pd.concat(parts, ignore_index=True)
    w["year"] = w.date.dt.year
    w["week"] = ((w.date.dt.dayofyear - 1) // 7).clip(upper=51)
    return w[["city", "date", "year", "week", "tmax", "tmin", "prcp"]]


def heat_regime_from_weather(w: pd.DataFrame, hot_c: float = HOT_C, min_days: int = HOT_DAYS,
                             city: str = "Pune") -> pd.DataFrame:
    """Weekly heat regime on the MODEL calendar (weeks from 5 Jan): a week is 'heat' if >= min_days days
    reach hot_c. Only complete model years (52 full weeks) are kept: incomplete years are never imputed."""
    p = w[w.city == city].copy()
    p = pd.concat([p.reset_index(drop=True), model_calendar(p.date).reset_index(drop=True)], axis=1)
    p = p[(p.mdoy >= 0) & (p.mdoy < 364)]
    p["hot"] = (p.tmax >= hot_c).astype(int)
    wk = p.groupby(["myear", "mweek"]).agg(hot_days=("hot", "sum"), tmax=("tmax", "max"),
                                           n=("hot", "size")).reset_index()
    full = wk.groupby("myear").filter(lambda g: len(g) == 52 and (g.n == 7).all())
    full = full.rename(columns={"myear": "year", "mweek": "week"})
    full["heat"] = (full.hot_days >= min_days).astype(int)
    return full[["year", "week", "hot_days", "tmax", "heat"]].reset_index(drop=True)


def model_year_daily(w: pd.DataFrame, city: str = "Pune") -> pd.DataFrame:
    """Daily tmax on the model calendar for complete model years: columns year, mdoy (0..363), tmax."""
    p = w[w.city == city].drop(columns=["year", "week"]).copy()
    p = pd.concat([p.reset_index(drop=True), model_calendar(p.date).reset_index(drop=True)], axis=1)
    p = p[(p.mdoy >= 0) & (p.mdoy < 364)]
    full = p.groupby("myear").filter(lambda g: len(g) == 364)
    return full.rename(columns={"myear": "year"})[["year", "mdoy", "date", "tmax", "tmin", "prcp"]]


def tmax_climatology(daily: pd.DataFrame, window: int = 15) -> tuple[pd.DataFrame, float]:
    """Day-of-year mean and sd of tmax (circular moving window) and the AR(1) coefficient of the
    standardised daily anomaly: the engine's synthetic temperature generator."""
    piv = daily.pivot(index="mdoy", columns="year", values="tmax")
    ext = pd.concat([piv.iloc[-window:], piv, piv.iloc[:window]])
    mean = ext.mean(1).rolling(2 * window + 1, center=True).mean().iloc[window:-window]
    sd = ext.std(1).rolling(2 * window + 1, center=True).mean().iloc[window:-window]
    z = (piv.sub(mean, axis=0)).div(sd, axis=0)
    a, b = z.iloc[:-1].values.ravel(), z.iloc[1:].values.ravel()
    phi = float(np.corrcoef(a, b)[0, 1])
    clim = pd.DataFrame(dict(mdoy=np.arange(364), tmax_mean=mean.values, tmax_sd=sd.values))
    return clim, phi


def festival_calendar() -> pd.DataFrame:
    """Festival days on the model calendar: one row per (year, mdoy) inside a festival window."""
    rows = []
    for r in FESTIVAL_DATES.itertuples():
        spans = [("Sankranti", pd.Timestamp(f"{r.year}-01-13"), 3), ("Gudi Padwa", pd.Timestamp(r.gudi_padwa) -
                 pd.Timedelta(days=1), 3), ("Ganeshotsav", pd.Timestamp(r.ganesh_chaturthi), 11),
                 ("Diwali", pd.Timestamp(r.diwali) - pd.Timedelta(days=4), 7)]
        for name, start, n in spans:
            for k in range(n):
                d = start + pd.Timedelta(days=k)
                mc = model_calendar(pd.Series([d])).iloc[0]
                if 0 <= mc.mdoy < 364:
                    rows.append(dict(year=int(mc.myear), mdoy=int(mc.mdoy), week=int(mc.mweek), festival=name,
                                     date=d))
    return pd.DataFrame(rows)


def osm_shops() -> pd.DataFrame:
    f = RAW / SOURCES["pune_osm_shops"]["file"]
    if not f.exists():
        return pd.DataFrame(columns=["lat", "lon", "shop", "name"])
    els = json.loads(f.read_text(encoding="utf-8")).get("elements", [])
    return pd.DataFrame([dict(lat=e.get("lat", e.get("center", {}).get("lat")),
                              lon=e.get("lon", e.get("center", {}).get("lon")),
                              shop=e.get("tags", {}).get("shop"), name=e.get("tags", {}).get("name", ""))
                         for e in els]).dropna(subset=["lat", "lon"])


def forecast(days: int = 16, cache_hours: float = 3.0) -> pd.DataFrame:
    """Live Pune forecast (Open-Meteo, free, no key): today + `days`. Cached for a few hours; falls back
    to the last cached copy when offline. This is the twin's live weather sensor."""
    import time
    f = RAW / "pune_forecast_latest.json"
    url = ("https://api.open-meteo.com/v1/forecast?latitude=18.52&longitude=73.86&daily=temperature_2m_max,"
           f"temperature_2m_min,precipitation_sum&forecast_days={days}&timezone=Asia%2FKolkata")
    if not f.exists() or time.time() - f.stat().st_mtime > cache_hours * 3600:
        try:
            with urllib.request.urlopen(url, timeout=20) as r:
                f.write_bytes(r.read())
        except Exception:
            pass
    if not f.exists():
        return pd.DataFrame(columns=["date", "tmax", "tmin", "prcp"])
    d = json.loads(f.read_text(encoding="utf-8"))["daily"]
    return pd.DataFrame(dict(date=pd.to_datetime(d["time"]), tmax=d["temperature_2m_max"],
                             tmin=d["temperature_2m_min"], prcp=d["precipitation_sum"]))


def estimate_heat_chain(wk: pd.DataFrame, summer=(13, 25)) -> dict:
    """Maximum-likelihood onset/persistence of the weekly heat chain (C1) from real weeks."""
    out = {}
    wk = wk.sort_values(["year", "week"])
    rows = []
    for _, g in wk.groupby("year"):
        g = g.set_index("week")["heat"]
        for k in g.index:
            if k + 1 in g.index:
                rows.append((k + 1, g[k], g[k + 1]))
    t = pd.DataFrame(rows, columns=["week", "prev", "now"])
    t["summer"] = t.week.between(*summer)
    for name, sub in (("summer", t[t.summer]), ("other", t[~t.summer])):
        on = sub[sub.prev == 0]
        st = sub[sub.prev == 1]
        out[f"onset_{name}"] = float(on.now.mean()) if len(on) else float("nan")
        out[f"persist_{name}"] = float(st.now.mean()) if len(st) else float("nan")
        out[f"n_{name}"] = int(len(sub))
    out["heat_weeks_per_year"] = float(wk.groupby("year").heat.sum().mean())
    return out


def ward_population() -> pd.DataFrame:
    c = pd.read_csv(RAW / SOURCES["pune_ward_census"]["file"], encoding="utf-8-sig")
    c = c.dropna(subset=["Census Ward Number"])
    c = c[~c["Census Ward Number"].astype(str).str.contains("Total")]  # drop the per-office subtotal rows
    g = c.groupby("Ward Name").agg(households=("No of House Holds", "sum"), population=("TOT_P", "sum"),
                                   census_wards=("Census Ward Number", "nunique")).reset_index()
    g["office"] = g["Ward Name"].map(CENSUS_NAME)
    g = g.dropna(subset=["office"])
    g["hub"] = g.office.map(HUB_OF_OFFICE)
    # coordinates of the ward offices (datameet)
    z = zipfile.ZipFile(RAW / SOURCES["pune_admin_wards"]["file"])
    name = [n for n in z.namelist() if n.endswith("pune-admin-ward-offices.csv")][0]
    off = pd.read_csv(io.BytesIO(z.read(name)))
    off["office"] = off.name.apply(_match)
    off = off.dropna(subset=["office"]).drop_duplicates("office")
    # Sahakarnagar and Bibwewadi share one office building; place Sahakarnagar at its locality centre
    if "Sahakarnagar" not in set(off.office):
        off = pd.concat([off, pd.DataFrame([{"name": "10 Sahakarnagar (locality centre)", "office": "Sahakarnagar",
                                             "lat": 18.4867, "lon": 73.8468}])], ignore_index=True)
    g = g.merge(off[["office", "lat", "lon"]], on="office", how="left")
    g["pop_share"] = g.population / g.population.sum()
    g = g.sort_values(["hub", "office"]).reset_index(drop=True)
    g["ward_idx"] = np.arange(len(g))
    return g[["ward_idx", "office", "hub", "households", "population", "pop_share", "census_wards", "lat", "lon",
              "Ward Name"]].rename(columns={"Ward Name": "census_ward_office"})


def _rewind(ring, clockwise=True):
    """d3-geo (Plotly's offline maps) wants exterior rings clockwise."""
    area = sum(x0 * y1 - x1 * y0 for (x0, y0, *_), (x1, y1, *_) in zip(ring, ring[1:] + ring[:1]))
    return ring if (area < 0) == clockwise else ring[::-1]


def ward_geojson() -> dict:
    z = zipfile.ZipFile(RAW / SOURCES["pune_admin_wards"]["file"])
    name = [n for n in z.namelist() if n.endswith("pune-admin-wards.geojson")][0]
    gj = json.loads(z.read(name))
    for f in gj["features"]:
        nm = f["properties"]["name"]
        f["properties"]["office"] = _match(nm) or nm
        f["properties"]["hub"] = HUB_OF_OFFICE.get(f["properties"]["office"], "")
        f["id"] = f["properties"]["office"]
        g = f["geometry"]
        if g["type"] == "Polygon":
            g["coordinates"] = [_rewind(r, i == 0) for i, r in enumerate(g["coordinates"])]
        elif g["type"] == "MultiPolygon":
            g["coordinates"] = [[_rewind(r, i == 0) for i, r in enumerate(poly)] for poly in g["coordinates"]]
    return gj


def grid_calibration(msedcl: pd.DataFrame = MSEDCL) -> dict:
    """What the MSEDCL indices imply for the grid actor (G1, G2)."""
    urban = msedcl[msedcl.area.str.contains("urban|zone", case=False)]
    return dict(
        saifi_per_month=float(urban.saifi.mean()),
        saidi_min_per_month=float(urban.saidi_min.mean()),
        caidi_min=float(urban.caidi_min.mean()),
        cut_chance_per_day=float(urban.saifi.mean() / 30.4),
        rural_to_urban_saifi=float(msedcl[msedcl.area.str.contains("rural")].saifi.mean() /
                                   msedcl[msedcl.area.str.contains("urban")].saifi.mean()),
    )


def build(verbose: bool = True) -> dict:
    """Process everything into data/real and return the derived calibration values."""
    REAL.mkdir(parents=True, exist_ok=True)
    w = weather_daily()
    w.to_csv(REAL / "weather_daily.csv", index=False)
    wk = heat_regime_from_weather(w)
    wk.to_csv(REAL / "pune_heat_weeks.csv", index=False)
    chain = estimate_heat_chain(wk)
    daily = model_year_daily(w)
    daily.to_csv(REAL / "pune_daily_model.csv", index=False)
    clim, phi = tmax_climatology(daily)
    clim.to_csv(REAL / "pune_tmax_climatology.csv", index=False)
    fest = festival_calendar()
    fest.to_csv(REAL / "festival_calendar.csv", index=False)
    osm = osm_shops()
    osm.to_csv(REAL / "osm_shops.csv", index=False)
    coverage = dict(complete_model_years=sorted(int(y) for y in daily.year.unique()),
                    weather_source="Open-Meteo archive (ERA5)", hot_c=HOT_C, hot_days=HOT_DAYS)
    wards = ward_population()
    wards.to_csv(REAL / "pune_wards.csv", index=False)
    (REAL / "pune_wards.geojson").write_text(json.dumps(ward_geojson()), encoding="utf-8")
    hubs = wards.groupby("hub").agg(population=("population", "sum"), households=("households", "sum"),
                                    offices=("office", lambda s: ", ".join(s))).reset_index()
    hubs["hub_share"] = hubs.population / hubs.population.sum()
    hubs.to_csv(REAL / "pune_hubs.csv", index=False)
    MSEDCL.to_csv(REAL / "msedcl_reliability.csv", index=False)
    PRICES.to_csv(REAL / "milk_prices.csv", index=False)
    ANCHORS.to_csv(REAL / "anchors.csv", index=False)
    mum = w[w.city == "Mumbai (Santacruz)"]          # station rain for the extreme-rain frequency
    rain = mum.dropna(subset=["prcp"])
    flood = dict(extreme_rain_days=int((rain.prcp >= 204.5).sum()),
                 years=int(rain.year.nunique()),
                 extreme_rain_days_per_year=float((rain.prcp >= 204.5).sum() / rain.year.nunique()),
                 share_in_june_sept=float(rain[rain.prcp >= 204.5].date.dt.month.between(6, 9).mean()),
                 rain_missing_share=float(mum.prcp.isna().mean()))
    calib = dict(heat_chain=chain, grid=grid_calibration(), flood=flood, coverage=coverage,
                 temperature=dict(ar1_phi=phi, mean_annual_tmax=float(clim.tmax_mean.mean()),
                                  heat_weeks_per_year=float(wk.groupby("year").heat.sum().mean()),
                                  heat_weeks_by_year={int(k): int(v) for k, v in wk.groupby("year").heat.sum().items()}),
                 festival_weeks_per_year=float(fest.groupby("year").week.nunique().mean()),
                 osm=dict(points=int(len(osm)), supermarkets=int((osm.shop == "supermarket").sum())),
                 hub_share=dict(zip(hubs.hub, hubs.hub_share.round(6))),
                 ward_pop_share=dict(zip(wards.office, wards.pop_share.round(6))),
                 price_rs_per_litre={r.city: r.rs_per_litre for r in PRICES.itertuples()})
    (REAL / "calibration_from_real_data.json").write_text(json.dumps(calib, indent=2), encoding="utf-8")
    lines = ["# Real data sources", "", "| Key | URL | Licence | Notes |", "|---|---|---|---|"]
    for k, s in SOURCES.items():
        lines.append(f"| {k} | {s['url']} | {s['licence']} | {s['note']} |")
    lines += ["", "Transcribed tables: MSEDCL reliability indices (msedcl_reliability.csv), DCA/DoAC milk "
              "prices (milk_prices.csv), volume anchors (anchors.csv); each row carries its source URL.",
              "", "Hub grouping: the 15 PMC ward offices are grouped into 5 hubs of 3 contiguous wards "
              "(realdata.HUB_OF_OFFICE). Kondhwa-Wanawadi was carved out after 2011, so its Census-2011 "
              "population is the Yewalewadi added area only; the rest sits under Hadapsar and Bibwewadi."]
    (REAL / "SOURCES.md").write_text("\n".join(lines), encoding="utf-8")
    if verbose:
        print("  heat chain from Pune data:", {k: round(v, 3) for k, v in chain.items()})
        print("  hub shares (census):", calib["hub_share"])
        print("  grid:", {k: round(v, 3) for k, v in calib["grid"].items()})
    return calib


def load_calibration() -> dict:
    f = REAL / "calibration_from_real_data.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


if __name__ == "__main__":
    fetch()
    build()
