# Dairy Retail Digital Twin: Pune + Mumbai

A working digital twin of one dairy's retail chain: a western Maharashtra milk shed feeding Pune
(modelled actor by actor) and Mumbai (modelled as a stock-and-flow city), at a 1:10 scale. It is built
from the team's final CLD, stock-and-flow file and actor-model PDF, with real data wherever a
public source exists.

## v2: the live twin for the Pune brand manager

**Read `docs/TWIN_V2.md` first.** v2 turns the offline model into a live, goal-driven twin:

```
 REALITY (actor engine, hidden true parameters,          DIGITAL TWIN (sees only the feed)
 real Pune weather, events you inject)                   ┌──────────────────────────────────────────────┐
 ┌──────────────────────────────┐  daily feed            │ M1 demand sensor   M2 supply   M3 risk         │
 │ 480 kiranas · 30 dark stores │  measured / reported   │ M4 retail + loyalty  -> goals (goals.yaml)     │
 │ supermarkets · plant · reefers│ ─────────────────────▶ │ -> situation recogniser (CUSUM, evidence)      │
 │ Mumbai · households · rival  │  (hidden never sent)   │ -> M5 allocator LP (redistribution, duals)     │
 │                              │ ◀───────────────────── │ -> verify in the twin's own engine (MC)        │
 └──────────────────────────────┘  approved plan         │ -> Option A supervisor / Option B PPO agent    │
                                   (actuator)            └──────────────────────────────────────────────┘
                                                            Live cockpit: dashboard/pages/1_Live_twin.py
```

* `python run_all.py` runs everything and stamps every table and document with one run id.
* `streamlit run dashboard/app.py`, then **Live twin** in the sidebar: step, play, inject events (heat, flood,
  reefers, hub failure, promotion, a *secret* demand shift), ask the twin, approve, fork.
* `docs/EDA.md` (data checks and the decisions they drive), `docs/RESULTS.md` (all numbers, generated),
  `docs/AGENT_TREE.md` (Option B distilled into decision trees), `docs/REVIEW_RESPONSE.md` (audit items).

The rest of this README describes the v1 components, which v2 keeps (the engine is reality and the twin's
verifier; the SFD is the v1 twin and a co-simulated model).

```
            REAL DATA (Census 2011 wards, DataMeet ward maps, Pune & Mumbai weather,
                       MSEDCL outage indices, DCA milk prices, Gokul flood anchor)
                                        │ calibrate / validate
 ┌──────────────── PHYSICAL SIDE ───────▼──────────┐      hub reports (R12 → U7)      ┌──────── DIGITAL SIDE ─────────┐
 │ actor engine (dtwin/engine.py)                   │ ───────────────────────────────▶ │ stock-and-flow twin           │
 │ 480 kiranas · 5 hubs · 15 ward feeders · 30 dark │      + 2 % report noise          │ (dtwin/sfd.py = the .mdl,     │
 │ stores · warehouse + 4 supermarkets · plant +    │                                  │  equal to PySD to 1e-12)      │
 │ powder · 28 reefers · 2 highways · Mumbai ·      │ ◀─────────────────────────────── │ sync → calibrate → predict    │
 │ households · rival · 19 ticks a day              │      Monday plan (96 actions)    │ → choose (Twin-MPC)           │
 └──────────────────────────────────────────────────┘                                  └───────────────────────────────┘
                                        │ every table through dtwin/schema.py (one data contract)
                                        ▼
                          Streamlit + Plotly dashboard (dashboard/app.py)
```

## Run it

```bash
pip install -r requirements.txt
python run_all.py            # full pipeline, about 25-30 min on 2 cores (20 seeds)
python run_all.py --quick    # 2-minute smoke test
streamlit run dashboard/app.py
pytest -q                    # unit + contract tests
python scripts/make_equation_sheet.py   # docs/EQUATIONS.md from the .mdl + actor rules
python scripts/make_report.py           # docs/RESULTS.md from the outputs
```

## Live city

The dashboard's second tab plays the evaluation year back as a city-level animation (deck.gl + MapLibre,
embedded in Streamlit, fully offline). It shows vans on their routes, plant dispatch, power cuts, spill to
the apps, the Mumbai corridor, the Monday plans and Thursday rescues, and two synced maps in compare mode.
The v2 live twin uses the same viewer for its own reality run (the mirror) with a Diagnosis pane.

```bash
python scripts/build_live.py            # per-actor logs for the 24 seed-0 runs (~1 min on 8 cores)
streamlit run dashboard/app.py          # then open the "Live city" tab
```

`build_live.py` reruns each showcase run with `log_live=True`. Before it writes anything, it checks that the
run reproduces the stored `city_daily` / `hub_daily` / `ward_daily` exactly, and it checks the accounting
identities (shop sales sum to the hub sales, stock balances per shop, route loads, dark-store sales).
`run_all.py` writes the same tables as part of the grid.

* **Exact:** every number shown is an engine value for that day: shop, route, dark-store, hub, plant and
  Mumbai quantities, power cuts, and the brand's decisions (seed 0).
* **Schematic:** the timing inside a tick (where a van is at 06:12), the curved van routes and the corridor
  geometry.
* **Synthetic positions:** shops, dark stores, supermarkets, hub depots, the warehouse and the plant.
  Ward outlines are real (DataMeet).

Keys: Space play/pause · ← → one day · Shift+← → one week · Home/End · 1–5 fly to a hub · 0 whole city ·
F frame stats.

![Live city](docs/screenshots/Live_city.png)

`run_all.py` runs these steps:

1. **Real data.** It downloads the sources, caches them with SHA-256 hashes, and builds the tidy tables in `data/real/`.
2. **SFD reference runs.** It runs 6 scenarios × 2 policies of `dairy_sfd_final.mdl` through the Python port.
3. **Calibrate the SFD to the engine.** It fits the SFD's `Demand spread` so the SFD matches the engine's mean.
4. **Train Learned.** Q-learning runs over 144 states × 96 actions on seeds 10,000+.
5. **Grid.** It runs 6 scenarios × 4 policies × 20 seeds with common random numbers, 2-year runs, and discards year 1 as warm-up.
6. **Digital-twin loop.** Reality has hidden parameters and real Pune heat-wave weeks. The twin syncs, calibrates, predicts and decides.
7. **Sensitivity.** It sweeps every `[assumed]` number in the calibration register, plus two data-calibrated variants.
8. **V&V.** It runs 39 checks: verification, validation against real data, SFD ↔ engine consistency, and twin fidelity.

## Layout

| Path | What it is |
|---|---|
| `models/` | the team's final `dairy_sfd_final.mdl`, `dairy_cld_final.mdl`, actor-model PDF |
| `dtwin/sfd.py` | line-by-line port of the .mdl (all 358 equations), 400× faster than PySD |
| `dtwin/engine.py` | the actor engine: every rule of the PDF, tick by tick |
| `dtwin/config.py` | every parameter with its source tag; the 96 actions; the calibration register |
| `dtwin/realdata.py` | fetch → clean → calibration values and validation anchors |
| `dtwin/twin.py` | state sync from reports, in-loop calibration, prediction, Twin-MPC |
| `dtwin/policies.py` | Habit, Heat-aware, Learned (Q-learning), fixed actions |
| `dtwin/calibrate.py` | fits the SFD to the engine (C1 consistency) |
| `dtwin/metrics.py` | goals G1-G8, bullwhip, bootstrap intervals |
| `dtwin/experiments.py` | grid, learner, twin experiment, sensitivity |
| `dtwin/vv.py` | the V&V suite |
| `dtwin/schema.py` | the data contract shared by the writer and the dashboard |
| `dashboard/app.py` | Streamlit + Plotly dashboard (12 tabs, Live city, animated ward map and hub race, Twin v2 results) |
| `dtwin/live/city.py` | Live city: per-actor live tables, determinism and conservation checks, city geometry (shipped as `dtwin/live.py`; re-exported by `dtwin.live`) |
| `dashboard/live/` | Live city viewer: payload builder, HTML/JS/CSS, vendored deck.gl 9.1 and MapLibre 4.7 |
| `scripts/build_live.py` | builds `outputs/live/` for the 24 showcase runs without rerunning the grid |
| `docs/EQUATIONS.md` | every SFD equation (from the .mdl) and every actor rule |
| `docs/RESULTS.md` | the result tables and V&V table, generated from `outputs/` |
| `data/real/`, `data/raw_sources/` | processed real data and the cached raw downloads |
| `outputs/` | everything the dashboard reads (parquet), `manifest.json` |
| `outputs/live/` | one folder per showcase run (`<scenario>__<policy>/live_*.parquet`) plus `geometry.json` (not in git; rebuilt by `run_all.py` / `build_live.py`) |

## Real data used

| Data | Source | Used for |
|---|---|---|
| Census 2011 population and households by census ward, with the PMC ward office each belongs to | PMC open data via OpenCity (vendored copy in OmuNaman/pune-sim) | hub and ward shares (households per hub and ward, kiranas per ward) |
| 15 PMC administrative ward boundaries and office locations | DataMeet `Pune_wards` | ward map, shop locations, hub grouping |
| Pune hourly weather 2017-2022 | World Weather Online grid (AmeyaPardhi repo) | heat-wave weeks (≥ 2 days ≥ 40 °C) → heat-chain check; real-weather replay |
| Mumbai Santacruz daily weather 1990-2022 | IMD via Meteostat (Saatvik2006 repo) | monsoon extreme-rain frequency (flood plausibility) |
| MSEDCL reliability indices (SAIFI, SAIDI, CAIDI), Pune zone and circles | MSEDCL monthly reports (transcribed with URLs) | outage frequency and duration checks; data-calibrated grid |
| Retail milk price Pune ₹55, Mumbai ₹64 per litre | Dept. of Consumer Affairs / DoAC (via CEIC) | price validation |
| Flood-day collection 2.5 of 13 lakh L (Gokul 2019) | team research | C5 flood factor |

What is synthetic, and why: the dairy's own daily operations (shop sales, orders, stock by age, waste,
trucks and fridges) are not published anywhere. They are generated by the actor engine, which runs on the
real inputs above, and are then checked against the real anchors (`vv_checks`).

## What the V&V says

* **Verification.** The SFD port equals the Vensim file under PySD, with a maximum relative error of 5e-13 over 208 series. Units are conserved every day to about 1e-10, and households are conserved. Runs are deterministic, and the random streams are shared across policies. The extreme-condition tests and the PDF's worked examples all pass.
* **Validation that passes:**
  * Pune and Mumbai volumes match the PDF's 4.0 and 3.5 lakh L scale.
  * The market share is plausible.
  * The outage frequency matches MSEDCL SAIFI.
  * The price matches DCA.
  * The flood factor matches the Gokul anchor.
  * Bullwhip is above 1.
  * A hub failure stays local.
  * The twin predicts a week ahead with about 2% error and recovers the hidden demand level.
* **Findings (the checks that fail on purpose):**
  * The PDF's outages last about 3× longer than MSEDCL's CAIDI.
  * The engine's summer has about 2.5× more heat-wave weeks than recent Pune records.
  * The SFD's dark-store fill is 1.1 points above the engine.

  Each one is in the dashboard with a data-calibrated variant in the sensitivity tab.

## Known limitations (kept on purpose)

* Regimes switch on Mondays. The Thursday check is the mid-week response.
* The SFD is deterministic with two product groups. All risk numbers come from the engine.
* Butter's 60-day life uses a 15+ day tail bin that expires at 1/45 a day.
* The engine stores four supermarkets as one aggregate shelf, because their rules are identical.
* The rival never runs out and has no strategy.
* Learned's 144 states leave out plant stock, caution and the pipeline, so it is a heuristic search. With the training budget used here it has not converged, and the dashboard shows its learning curve.
* The Kondhwa-Wanawadi ward office was created after 2011. Its Census population only covers the Yewalewadi added area.
