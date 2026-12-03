"""Live city: payload contract, conservation on the stored live tables, geometry, offline HTML, mirror hook."""
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dtwin import schema  # noqa: E402
from dtwin.config import NHUB, NWARD  # noqa: E402
from dtwin.engine import SCENARIOS, Engine  # noqa: E402
from dtwin.experiments import POLICIES, _in_rings  # noqa: E402

RUNS = [(s, p) for s in SCENARIOS for p in POLICIES]
built = all(schema.live_dir(s, p).exists() for s, p in RUNS) and (schema.OUT / "city_daily.parquet").exists()
pytestmark = pytest.mark.skipif(not built, reason="live outputs not built (python scripts/build_live.py)")

if built:
    from dashboard.live import payload as P
    from dashboard.live.render import build_html
    from dtwin.live import _ward_rings, city_engine, city_geometry, conservation, read_live


@pytest.fixture(scope="module")
def city():
    e = city_engine()
    return e, city_geometry(e)


@pytest.mark.parametrize("scenario,policy", RUNS)
def test_payload_keys_and_lengths(scenario, policy, city):
    e, _ = city
    p = P.build_payload(f"{scenario}|{policy}")
    assert set(p) == {"meta", "city", "runs"} and p["meta"]["schema"] == P.PAYLOAD_SCHEMA
    nd = p["meta"]["days"]
    assert nd == 364
    r = p["runs"][0]
    n = {"calendar": nd, "city": nd, "hubs": nd * NHUB, "wards": nd * NWARD, "routes": nd * NHUB * e.p.routes_per_hub,
         "shops": nd * e.p.n_kirana, "darks": nd * e.nds}
    for sec, want in n.items():
        for k, v in r[sec].items():
            if sec == "calendar" and k in ("hub_failed", "second_hubs"):
                assert v["n"] == nd * NHUB, (sec, k)
            elif sec == "shops" and k == "stock_open0":
                assert v["n"] == e.p.n_kirana
            else:
                assert v["n"] == want, (sec, k, v["n"], want)
    assert r["decisions"] and all({"t", "kind", "text"} <= set(d) for d in r["decisions"])
    assert P.size_mb(p) <= 6.0


def test_every_shop_on_one_route_of_its_hub(city):
    e, g = city
    count = np.zeros(e.p.n_kirana, int)
    for r in g["routes"]:
        for s in r["shops"]:
            count[s] += 1
            assert g["shops"]["hub"][s] == r["hub"] and g["shops"]["route"][s] == r["route"]
    assert (count == 1).all()
    assert all(0.0 <= f <= 1.0 for f in g["shops"]["frac"])


def test_shops_and_dark_stores_inside_their_ward(city):
    _, g = city
    rings = _ward_rings()
    office = {w["idx"]: w["office"] for w in g["wards"]}
    for key in ("shops", "darks"):
        ll = np.asarray(g[key]["lonlat"])
        for (x, y), w in zip(ll, g[key]["ward"]):
            assert _in_rings(np.array([x]), np.array([y]), rings[office[w]])[0], (key, w)
    for h, (x, y) in enumerate(g["depots"]):          # depots inside their hub
        hr = [r for w in g["wards"] if w["hub_idx"] == h for r in rings[w["office"]]]
        assert _in_rings(np.array([x]), np.array([y]), hr)[0]


def test_shop_positions_match_shops_table(city):
    _, g = city
    shops = schema.read("shops")
    ll = np.asarray(g["shops"]["lonlat"])
    assert np.allclose(ll[:, 0], shops.lon, atol=1e-5) and np.allclose(ll[:, 1], shops.lat, atol=1e-5)


@pytest.mark.parametrize("scenario,policy", RUNS)
def test_conservation_on_stored_live_tables(scenario, policy, city):
    e, _ = city
    live = read_live(scenario, policy)
    rid = f"{scenario}|{policy}|0"
    hub, cty = schema.read("hub_daily"), schema.read("city_daily")
    # stored tables are float32: identities hold to float32 rounding (the 1e-6 check runs in build_live)
    bad = conservation(e, live, hub[hub.run_id == rid], cty[cty.run_id == rid], tol=1e-3)
    assert not bad, bad


@pytest.mark.parametrize("scenario", list(SCENARIOS))
def test_compare_payload_size(scenario):
    p = P.build_payload(f"{scenario}|Habit", f"{scenario}|Twin-MPC")
    assert len(p["runs"]) == 2
    assert P.size_mb(p) <= 15.0


def test_rendered_html_has_no_network_urls():
    html = build_html(P.build_payload("S1 Flood|Twin-MPC"))
    # vendored libraries are checked as files (they carry inert namespace / lazy-loader strings, never fetched)
    own = re.sub(r'<script id="vendor-\d+"[^>]*>.*?</script>', "", html, flags=re.S)
    own = re.sub(r'<style id="vendor-css">.*?</style>', "", own, flags=re.S)
    urls = set(re.findall(r'https?://[^\s"\'<>)`]+', own))
    allowed = {"https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",   # optional street-tile toggle
               "http://www.w3.org/2000/svg"}                                         # SVG namespace identifier
    assert urls <= allowed, urls - allowed
    assert "TILE_STYLE" in own and own.count("basemaps.cartocdn.com") == 1


def test_from_engine_matches_build_payload_structure():
    e = Engine(seed=0, years=2, log_live=True).run()
    a = P.from_engine(e)
    b = P.build_payload("Baseline|Habit")
    assert P.structure(a["runs"]) == P.structure(b["runs"])
    assert set(a["city"]) == set(b["city"]) and set(a["meta"]) == set(b["meta"])
    # a different city (default Params) must not overwrite the cached geometry of the stored runs
    assert city_geometry(city_engine())["fingerprint"] == b["city"]["fingerprint"]


def test_log_live_changes_nothing():
    a = Engine(seed=4, years=1, warmup_years=0).run()
    b = Engine(seed=4, years=1, warmup_years=0, log_live=True).run()
    assert a.city_frame().equals(b.city_frame()) and a.hub_frame().equals(b.hub_frame())
    assert a.ward_frame().equals(b.ward_frame())
