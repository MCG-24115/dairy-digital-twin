# Live City view: spec for Claude Code

Put this file at `dt/docs/LIVE_CITY_SPEC.md` and implement it phase by phase. The phases build on each other, so finish and check each one before you start the next.

---

## 0. Goal and ground rules

Add a **"Live city"** tab to the existing Streamlit dashboard (`dashboard/app.py`). The tab shows the twin's evaluation year as a smooth, city-level animation:

- Streamlit keeps the levers and the engine.
- A self-contained deck.gl + MapLibre page is embedded with `streamlit.components.v1.html(...)`. It receives the whole year's data as one JSON payload and plays it back in the browser.
- There is no second server, no API and no websocket.

Ground rules (non-negotiable):

1. **Animate only what the model already produces.** Do not change model behaviour. Engine changes are limited to *extra logging* that consumes no random numbers. After your changes, every existing output (`runs`, `city_daily`, `hub_daily`, the V&V counts) must be bit-identical for the same seed. Check this explicitly (see Phase 1).
2. **Every number shown is a real engine value for that day.** Daily and per-tick quantities come from logs. Only the *timing within a tick* (where a van is along its path at 06:12) is schematic. The view has an "About this view" note that says exactly this.
3. **Positions are synthetic, so say so.** Shop, dark-store, supermarket, hub-depot and plant positions are synthetic. Ward outlines are real (DataMeet). Label the synthetic positions in the About note and in the legend.
4. **Works offline.** Vendor the JS and CSS libraries and inline them. The default basemap is drawn from the ward GeoJSON, with no tiles. Online street tiles are an optional toggle only.
5. **Keep the existing tabs, data contract and tests working.** Add tables through `dtwin/schema.py`. Bump `SCHEMA_VERSION` to `"2.1"` (the minor version only, so `check_version` still accepts old outputs).
6. **Design for the later "live mirror".** The payload builder must accept any `Engine` object, not only stored runs. Later we will run a fresh engine with hand-entered parameters and feed it to the same viewer. Do not build the mirror now.

---

## 1. What already exists (verified in the repo)

Use these facts. Re-check them with your own reading before relying on them.

- **Showcase runs.** These are seed 0 of every scenario × policy: 6 scenarios × 4 policies (Habit, Heat-aware, Learned, Twin-MPC) = 24 runs. Each is logged for the evaluation year, days 364–727.
  - Tables: `city_daily`, `hub_daily`, `ward_daily`, `weekly`, `reviews` (Monday plans and Thursday reviews).
- **Per-shop data covers one run only.** `shop_daily` exists only for `Baseline|Heat-aware|0`. Its fields are `sold`, `demand`, `waste`, `stock`, `caution` and `late`. The cause is the `showcase == "shops"` switch in `dtwin/experiments.py::grid`. **The animation needs shop data for every showcase run.**
- **Shops.** `shops` has 480 kiranas with `hub`, `ward_idx`, `route` (0–21), `lat`/`lon` (random points inside the ward polygon, `shop_points(..., seed=7)`), `mean_units_day`, `fridge_pouches`, `battery` and `caution_base`.
- **Wards.** `wards` has the 15 PMC ward offices with `lat`/`lon` and `hub`. `outputs/pune_wards.geojson` has the 15 ward polygons, with properties `office` and `hub`.
- **Engine scale** (`dtwin/config.py`):
  - 480 kiranas, 5 hubs × 22 routes, 30 dark stores (6 per hub, 2 per ward), 4 supermarkets plus a warehouse (stored as one aggregate shelf), 28 reefers at 2,500 units a load, and an ordinary-truck cap of 8,000 units a day.
- **One engine run is fast.** A 2-year run with `log_shops=True` takes about 5 s. Twin-MPC runs are slower.
- **Tick order.** `Engine.day()` follows the actor model's 19-tick day:
  - Tick 3: plant ships. Mumbai loads leave, with reefers and ordinary trucks; floods hold loads.
  - Tick 4: hubs ration and split the dawn and after-cut loads; late routes are drawn per `(hub, route)`.
  - Tick 5: on-time vans arrive. Tick 6: morning sales and spill. Tick 7: late vans arrive.
  - Tick 7b: dark-store dawn drop. Tick 8: ward power cuts and dead-fridge souring.
  - Tick 9: after-cut second drop. Tick 10: afternoon sales and spill.
  - Ticks 11–12: supermarkets and the dark-store afternoon. Tick 14 onwards: close, waste, caution, orders and household moves.
  - These intermediate arrays (`on_time_load`, `late`, `after`, `sold_m`/`sold_a`, `spill_m`/`spill_a`, `refused`, `ds_take`, `dawn_part`, `cold`/`ordinary`, `held`, `hours`, and so on) are all present inside `day()`. Log them; do not reconstruct them.
- **The dashboard is offline today.** It draws ward polygons with Plotly, with no tiles. Sidebar selectors are `scenario` and `policy`. Tables are read through `schema.read()` with a cache keyed on `schema.stamp()`.

---

## 2. Architecture and files

```
dtwin/engine.py            + optional `log_live=True`: per-tick, per-actor logs (no RNG use)
dtwin/live.py              NEW  live_frames(engine) -> dict of DataFrames; city geometry builder
dtwin/schema.py            + tables: live_shop_daily, live_route_daily, live_ds_daily, live_hub_tick,
                                 live_city_tick, dark_stores, supermarkets, live_geometry (or JSON)
dtwin/experiments.py       grid(): seed-0 showcase runs also write live tables (all 24 runs)
scripts/build_live.py      NEW  re-run only the 24 seed-0 runs with log_live (parallel, --procs,
                                 --only "Scenario|Policy"), write outputs/live/*.parquet, verify
                                 determinism against city_daily / hub_daily
dashboard/live/
  payload.py               NEW  build_payload(run_a, run_b=None) -> dict ; from_engine(engine) -> dict
  template.html            NEW  the viewer (HTML + CSS + JS), placeholders for payload and vendor code
  viewer.js / viewer.css   NEW  (optional: keep the template small; inline at render time)
  vendor/                  NEW  pinned deck.gl 9.x dist.min.js, maplibre-gl 4.x js+css, LICENSE files
  render.py                NEW  render_live(payload, height) -> calls components.html with inlined HTML
dashboard/app.py           + "Live city" tab (2nd tab), uses sidebar scenario/policy, compare toggle
tests/test_live.py         NEW  payload contract + conservation + geometry tests
scripts/screenshots.py     + "Live city" tab (WebGL flags for headless Chrome)
```

Store the live tables **one file per run**, as `outputs/live/<scenario>__<policy>.parquet` (or a small set of files per run). The dashboard then loads only the run it needs. Use float32, and uint8 or uint16 where the range allows.

---

## Phase 1: richer logging (engine, additive only)

Add `log_live: bool = False` to `Engine.__init__`. When it is true, allocate and fill these logs inside `day()`. Read the values from the arrays already computed there, and never call `self.rng(...)` for logging.

**Per shop per day, 480 shops** (extends the current `shop_log`):

| field | meaning |
|---|---|
| `deliv_dawn` | accepted at tick 5 (on-time vans) |
| `deliv_late` | accepted at tick 7 (late vans) |
| `deliv_after` | accepted at tick 9 (second drop) |
| `shipped` | units on the shop's van(s) before fridge refusal |
| `refused` | shipped minus accepted |
| `dem_m`, `sold_m` | morning demand and sales (tick 6) |
| `dem_a`, `sold_a` | afternoon demand and sales (tick 10) |
| `spill` | morning + afternoon spill to the app |
| `sour` | units soured in a dead fridge (tick 8) |
| `waste` | soured + expired |
| `stock_open`, `stock_close` | stock at the start of the day and at close |
| `caution` | k after close |
| `late` | 0/1 |
| `order` | order placed in the evening (tick 16) |

**Per route per day, 5 × 22:** `late` (0/1), `load` (units shipped on the route), `n_shops`.

**Per dark store per day, 30:** `deliv_dawn`, `deliv_after`, `dem`, `sold`, `lost`, `waste`, `sour`, `stock_close`, `dead_hours`.

**Per hub per day, 5** (beyond `hub_daily`): `shipped_dawn`, `shipped_after`, `refused`, `requested`, `rationed` (0/1, U2 pro rata), and `fill_p` per product.

**City per day:**
- `ds_take` (plant → dark stores), `mt_take` (plant → warehouse).
- `mum_go_cold`, `mum_go_ordinary`, `mum_wait_plant`, `mum_held`, `mum_held_spoil`, `mum_shelf`.
- `reefers_working`, `reefers_broken`, `route_share`, `kfirst`, `thursday`, `second_hubs` (the vector of 5 flags).
- `powder_dried`, `powder_used`, `milk`, `milk_avail`.
- `promo`, `flood`, `crunch`, `hub_failed` (the vector of 5).

Some of these already exist in `city_daily`. Do not duplicate them; the payload builder joins them.

**Determinism check.** `scripts/build_live.py` reruns the 24 seed-0 runs with `log_live=True` and asserts, for every run:
- `city_frame()`, `hub_frame()` and `ward_frame()` equal the stored `city_daily`, `hub_daily` and `ward_daily` exactly (or `np.allclose(atol=0, rtol=1e-12)` on floats).
- The stored values are compared on the evaluation days only.

If a run does not match, stop and report which columns differ. Do not paper over it.

**Conservation checks** (also in `build_live.py`; fail loudly):
- For each hub and day: Σ shop `sold_m + sold_a` = `hub_daily.kir_sold`.
- For each hub and day: Σ shop `deliv_*` = `hub_daily.kir_deliv`.
- For each shop and day: `sold + lost = demand`.
- For each shop and day: `stock_close = stock_open + Σ deliv − sold − waste`, within 1e-6.
- For each route and day: `load` = Σ `shipped` over the route's shops.
- City level: Σ dark-store `sold` = `city_daily.ds_sold`.

Also make `grid()` write the live tables for all seed-0 showcase runs going forward. Replace the single `"shops"` showcase with live logging on every seed-0 run. Keep writing `shop_daily` for backward compatibility.

---

## Phase 2: city geometry and payload

### 2a. Static city geometry (`dtwin/live.py::city_geometry()`)

Build this once, deterministically, and cache it as `outputs/live/geometry.json`.

- **Wards:** the 15 polygons from `pune_wards.geojson`, with office, hub and centroid.
- **Hub depots:** the population-weighted mean of the hub's 3 ward-office points, moved inside the hub's union polygon if it falls outside. Tag them `synthetic`.
- **Plant:** one point, a constant in `config.py`: `PLANT_LATLON = (18.66, 73.78)  # [schematic] NW edge, on the Mumbai side`.
- **Warehouse:** a point near the plant. **Supermarkets:** 4 points, one each in the 4 most populous wards (tag them synthetic). The engine stores them as one aggregate, so all 4 icons show the same aggregate values; say so in the tooltip.
- **Dark stores:** 30 points, 2 per ward, matching `engine.ds_ward`. Draw them inside the ward polygon with the same point-in-polygon helper as shops (`shop_points`), using a different seed.
- **Van routes:** for each `(hub, route)`, order that route's shops with a nearest-neighbour tour starting at the hub depot, then 2-opt for at most 50 passes.
  - Store the polyline `[depot, shop1, …, shopN]` with cumulative distance per vertex, so each shop has an arrival fraction along the route.
  - Gently curve the straight segments (Catmull-Rom with 4 points per segment) so they read as roads, not spider legs.
- **Plant → hub arcs:** great-circle-free 2D arcs (deck `ArcLayer` heights). Also draw plant → dark-store paths (one fan per hub) and plant → warehouse.
- **Mumbai corridor** (for the inset):
  - Two schematic polylines, Pune plant → Mumbai (19.07, 72.88). The first is the **expressway**, with waypoints near Talegaon, Lonavala, Khalapur and Panvel. The second is the **old highway**, a slightly different line through Khandala.
  - Tag both `schematic`.

### 2b. Payload (`dashboard/live/payload.py`)

`build_payload(run_a: str, run_b: str | None = None) -> dict` is cached with `st.cache_data`, keyed on `(run_a, run_b, schema.stamp())`. `from_engine(engine)` returns the same structure from an in-memory engine; this is the hook for the future mirror.

Payload structure:

```jsonc
{
  "meta": {"schema": "live-1", "scenario": "...", "policies": ["Habit","Twin-MPC"], "days": 364,
           "date0": "2026-01-05", "scale_note": "1 model unit = 10 real packs",
           "synthetic_positions": true, "phase_table": [...]},
  "city": { /* geometry from 2a, shared by both maps */ },
  "runs": [ {                     // 1 or 2 runs (compare mode)
      "label": "Twin-MPC",
      "calendar": {"heat":b64u8,"festival":b64u8,"flood":b64u8,"stress":b64u8,"promo":b64u8,
                   "crunch":b64u8,"hub_failed":b64u8[364*5],"thursday":b64u8,"kfirst":b64u8},
      "city":  { "<field>": b64f32[364], ... },          // every city-level series used by the UI
      "hubs":  { "<field>": b64f32[364*5], ... },
      "wards": { "<field>": b64f32[364*15], ... },
      "routes":{ "late": b64u8[364*110], "load": b64f32[364*110] },
      "shops": { "<field>": b64f32-or-u16[364*480], ... },
      "darks": { "<field>": b64f32[364*30], ... },
      "decisions": [ {"t":0,"kind":"Monday","text":"...","a":{...}}, ... ],   // from reviews
      "goals": {"kir_fill_target":0.92, ...}
  } ]
}
```

- **Columnar, typed and base64.** Use row-major `[day][entity]` and decode to typed arrays in JS. Quantize where it is safe: fills to uint8 at 1/250, caution to uint16 at 1/1000, stock and units to float32.
- **Size budget:** at most 6 MB per run after base64, and at most 12 MB in compare mode. Print the size in the build log, and fail the test above 15 MB.
- **Decision log text.** Generate it from `reviews`:
  - Monday example: `"Mon wk 18 · plan 152,300 u/day · +8% margin · weather-adjusted · kiranas first · 2nd drop: 5 hubs · Mumbai hold"`.
  - Thursday example: `"Thu wk 18 · RESCUE: 3-day kirana fill 90.8% < 92% → 2nd drop all hubs + kiranas first"`, or `"Thu · check passed (95.1%)"`.

---

## Phase 3: the viewer (`dashboard/live/template.html`)

A single HTML document with the payload and the vendored libraries inlined. It uses no network unless the user turns on street tiles.

### 3a. Layout: dark control room, 16:9, about 920 px tall

```
┌──────────────────────────────────────────────────────────────────────────────────────────┐
│ HEADER  ◉ LIVE CITY · S2 Hotter summer · Twin-MPC   Tue 12 May (wk 18) · 06:40 dawn vans   │
│ KPI chips: Kirana fill 93.1% (7d 94.0) │ Dark stores 97% │ Supermkts 96% │ Mumbai 98% │     │
│            Waste today 1.2% │ Cash ₹ 4.81 cr │ [HEAT] [THU RESCUE] [KIRANAS FIRST] [PROMO]│
├───────────────────────────────────────────────────────────────┬──────────────────────────┤
│                                                               │ SIDE PANEL (tabs)         │
│                    MAIN MAP (deck.gl over MapLibre)           │  • Decision log (ticker)  │
│                                                               │  • Selection details      │
│   (compare mode: two maps side by side, synced camera+clock)  │    (shop / hub / ward /   │
│                                                    ┌────────┐ │     dark store / plant /  │
│                                                    │MUMBAI  │ │     Mumbai)               │
│   legend (collapsible, bottom-left)                │corridor│ │  • Layers & legend        │
│                                                    │ inset  │ │                           │
│                                                    └────────┘ │                           │
├───────────────────────────────────────────────────────────────┴──────────────────────────┤
│ MILK RIBBON: collected → powder ± → production → kiranas | dark stores | supermkts | Mumbai│
│              → sold / wasted / held   (today's values, flowing stripes)                    │
├──────────────────────────────────────────────────────────────────────────────────────────┤
│ TIMELINE ▶ ❚❚ ⏮ ⏭  speed 0.5× 1× 2× 4× 8×   [====|=========heat====festival=====flood==]   │
│   bands: heat · festival · flood · stress · promo · reefer crunch · hub failure            │
│   ticks: ▲ Thursday rescue  ◆ Monday plan change ; kirana-fill sparkline under the bands   │
└──────────────────────────────────────────────────────────────────────────────────────────┘
```

- **Typography:** one condensed sans for UI, and tabular numerals for every number (`font-variant-numeric: tabular-nums`). Use system fonts, or vendor one woff2 font as base64.
- **Colour base:** `#0b0f14` page, `#111823` panels, `#1c2633` borders, `#cfd8e3` text and `#7d8a99` muted text.
- **Accent and status colours:** a colour-blind-safe set (teal, amber, vermilion, sky, violet, gold). Never encode meaning by colour alone: shape, dash and icon must also carry it.
- **Every panel and the header** stays readable at a 1366 px wide laptop screen.

### 3b. The clock

- One `requestAnimationFrame` loop drives `t = day + phase`, where phase is in [0, 1).
- At 1×, one simulated day takes **4 s**. Speeds are 0.5× to 8×. At 4× and faster, collapse the intra-day choreography to "dawn wave, midday cut, afternoon, close" so the view stays legible.
- **Keyboard:** Space plays or pauses. ← and → step one day; Shift+← and Shift+→ step one week. Home and End jump to the start and end. Number keys 1–5 fly the camera to that hub; 0 shows the whole city.
- Scrubbing the timeline sets `t`. The map, KPI chips, decision log, milk ribbon and any open selection chart all update from the same `t`.

### 3c. Intra-day phase table (driven by real per-tick logs)

| phase (fraction of day) | engine tick | what animates | data |
|---|---|---|---|
| 0.00–0.05 | 0–1 | Monday banner (new plan card slides in) or Thursday banner (check passed / RESCUE) | `decisions` |
| 0.05–0.12 | 2 | milk-shed particles stream into the plant from 3 off-map directions; density ∝ milk collected; powder silo gauge fills (dried) or drains (reconstituted) | `milk`, `powder_*` |
| 0.12–0.22 | 3 | production ring fills to today's production vs plan; plant → hub arcs carry particles (count and size ∝ dawn shipment); plant → dark-store fans; plant → warehouse; Mumbai trucks leave (inset) | `production_*`, `plan_*`, `shipped_dawn`, `ds_take`, `mt_take`, `mum_go_*` |
| 0.22–0.34 | 4–5 | on-time vans run their routes (TripsLayer); each shop flashes white as its van passes its arrival fraction; refused units shown as a small red return tick on the van trail | `routes.late == 0`, `deliv_dawn`, `refused` |
| 0.34–0.42 | 6 | morning customers: each shop's halo pulses with sales; stockouts blink vermilion | `sold_m`, `dem_m` |
| 0.40–0.48 | 7 | late vans (amber, dashed trail) run the late routes | `routes.late == 1`, `deliv_late` |
| 0.48–0.55 | 8 | power cut: cut wards dim (darkness ∝ cut hours) with a brief flicker; unprotected shops go hollow; battery shops keep a small bolt glyph lit; souring shown as a faint green-grey haze on affected shops | `wards.cut_hours`, `sour` |
| 0.55–0.63 | 9 | second drop: a violet particle pulse on plant → hub arcs for hubs with a second drop, then violet vans on their routes | `second_hubs`, `shipped_after`, `deliv_after` |
| 0.63–0.73 | 10 | afternoon customers; spill arcs (thin pink) from stocked-out shops to the dark stores of the same hub, count ∝ spill | `sold_a`, `dem_a`, `spill` |
| 0.73–0.79 | 11–12 | supermarket icons fill or drain; dark-store tiles show the dawn and after-cut drop, sales and lost | `mt_*`, `darks.*` |
| 0.79–0.85 | 13 | inset: trucks reach Mumbai, the shelf gauge updates, held loads stack at the plant gate during floods | `mum_*` |
| 0.85–0.91 | 14 | close: waste puffs rise from shops and stores (size ∝ waste); caution rings tighten or loosen | `waste`, `caution` |
| 0.91–0.96 | 15–16 | evening orders: faint dotted information lines shop → hub → plant (toggle; off by default at speeds ≥ 2×) | `order`, `hub_orders` |
| 0.96–1.00 | 17–18 | household chips flow between the Loyal, Apps and Rival bars per hub; cash ticker updates | `loyal`, `migrant`, `rival`, `cash` |

### 3d. Layers and symbols (custom SVG icons; build an icon atlas at load time)

| entity | symbol | encoding |
|---|---|---|
| Plant | large hexagon with a factory notch; outer ring = production / plan; side silo = powder stock | pulses on ship |
| Warehouse | rounded square with a pallet glyph | fill = aggregate warehouse + shelf stock |
| Hub depots (5) | diamond with the hub number; ring = today's kirana fill (gauge); "2" badge when a second drop is on; red ✕ and a slow red pulse when failed (S5) | colour = hub colour |
| Kiranas (480) | small circles, radius ∝ √mean units; fill colour = today's shop fill (green → amber → vermilion); outline thickness = caution; hollow when its fridge is dead during a cut; bolt glyph if battery | tooltip: id, ward, route, stock, sold/demand, waste, caution |
| Dark stores (30) | small rounded squares with an app-bag glyph, cyan | fill = dark-store fill; lost sales = vermilion corner tick |
| Supermarkets (4) | square with a cart glyph | aggregate values |
| Wards (15) | polygons, low-alpha fill by the chosen layer (kirana fill / waste / outage hours / households lost), border in the hub colour, office labels at zoom ≥ 11 | |
| Vans | TripsLayer heads with a short trail: teal on-time, amber dashed late, violet second drop; width ∝ route load | |
| Plant → hub flows | ArcLayer (thin, hub colour) plus moving particles (ScatterplotLayer); particle count ∝ shipment, capped at 120 per arc | |
| Spill | thin pink arcs, kirana → dark store | |
| Mumbai inset | corridor lines (expressway / old highway); reefers = white-blue capsules, ordinary trucks = orange capsules; expressway shown as a red dashed **CUT** during a flood; working reefers counter "23/28"; Mumbai shelf gauge and fill | |

Use deck's `updateTriggers` or a single time uniform. Precompute every path and position once, and never rebuild data arrays each frame. Drive moving things with `TripsLayer.currentTime`, or with `DataFilterExtension` and a filter range on time. Target 60 fps at 1× on a laptop with about 5k moving objects at most.

### 3e. Scenario backdrops: distinguishable at a glance

Each scenario has its own **theme**: a background colour, a ward-fill tint, a grain or overlay effect, and a title badge. Daily regime overlays sit on top of the theme.

| scenario | theme | signature overlay |
|---|---|---|
| Baseline | deep navy `#0b1220`, cool steel ward lines | none; calm |
| S1 Flood | blue-slate `#0a1620`, water-blue ward lines | on flood days: animated rain streaks (canvas), ripples at the plant gate, expressway **CUT** banner, held-load stack |
| S2 Hotter summer | charcoal-ember `#160f0b`, amber ward lines | on heat days: warm vignette plus a subtle heat-shimmer shader on the basemap; temperature chip in the header |
| S3 Reefer crunch | ice-cyan on black `#071417` | on crunch days: broken-truck icons parked in the inset, frost edge on the inset frame, reefer counter turns red below 20 |
| S4 Perfect storm | crimson-graphite `#170b0f` | combines the heat, crunch and curd-spike glyphs (curd icon badge on the plant during the spike) |
| S5 Hub failure | desaturated graphite `#101114` | the failed hub's wards are hatched with diagonal red stripes and its depot pulses red during the 14-day window; no vans leave it |

Daily regime overlays apply in every scenario: heat (warm tint), festival (gold sparkle on shops and a gold frame on the timeline), stress (milk-shed particles thin out), and promo (rival badge plus a pink glow on the Rival bars).

**Basemap:**
- **Offline default:** a MapLibre style JSON generated from the theme and the ward GeoJSON. It has a background layer, a ward fill layer, ward lines, hub union outlines and office labels. Pass it inline as a `style` object, so no glyph or sprite server is needed: render labels with deck's `TextLayer`, not MapLibre symbols.
- **Optional toggle "street tiles (online)":** CARTO dark-matter GL style, with its attribution. If the fetch fails, fall back silently to the offline style.

### 3f. Panels and interactions

- **Click a shop:** the drawer shows facts (hub, ward, route, fridge pouches, battery, base caution, mean units/day and the ×10 real packs). It also shows SVG sparklines for the whole year with a playhead:
  - stock open and close, sold vs demand, waste and sour, caution k (with the clip band), and late-van day ticks.
  - It also highlights the shop's route on the map.
- **Click a hub:** the hub report (U7) for today and the last 14 days:
  - stock, sales, lost, waste, late routes, fill share (U8 notice), caution mean, second drop, failed, and cut hours in its wards.
  - Households: loyal, apps and rival bars, and dark-store fill.
  - "Today's brand decision affecting this hub" (second drop yes or no and why: Monday plan or Thursday rescue).
- **Click a ward:** outage hours, cut today, kirana fill, and waste share of the city (G6 fairness: flag above 20%).
- **Click a dark store:** stock, sold, lost, waste and dead hours, with sparklines.
- **Click the plant:** milk collected and available, powder stock, production vs plan by product (4 mini bars), plant stock and plant waste.
- **Click the inset:** Mumbai shelf, fill, loyal, rival and loose-milk households, working and broken reefers, held and waiting loads, and route share.
- **Decision log:** a vertical ticker of `decisions`. The current week is highlighted and auto-scrolls; clicking an entry jumps the clock there.
- **Layers panel:** toggles for each layer, the ward colour metric, information lines, labels, street tiles and a reduced-motion mode.
- **Legend:** symbols, colour ramps, line styles, and the "positions are synthetic" note.
- **About this view:** what is exact (daily and per-tick values from the engine), what is schematic (timing within a tick, positions, corridor geometry), the seed (0), and the evaluation-year dates.

### 3g. Compare mode (two synced maps)

- Shown when the payload has 2 runs. Two maps sit side by side with a shared camera (sync `viewState` both ways) and a shared clock and timeline. The timeline bands are drawn once, because the scenario is the same; decision ticks are shown per run in two rows.
- The header shows per-map KPI chips plus **delta chips** (B − A) for kirana fill, Mumbai fill, waste today, cumulative lost units and cash. Green or vermilion is shown by sign and also with an arrow.
- Selection is shared: clicking a shop on one map opens a drawer with both runs' sparklines overlaid.
- Default comparison: **Habit vs Twin-MPC**.

### 3h. Robustness

- Streamlit renders hidden tabs at zero width. Add a `ResizeObserver` on the container, and call `map.resize()` and `deck.setProps({width, height})` when it becomes visible. Do not start the clock until the container is wider than 0.
- If WebGL is unavailable, show a clear message in place of the map and keep the panels working.
- Use no `localStorage`, because it is unreliable in the srcdoc iframe. Hold state in JS variables only.
- Respect `prefers-reduced-motion`: no shimmer or rain, and particles become static flow widths.

---

## Phase 4: Streamlit integration

In `dashboard/app.py`:

- Insert the **"Live city"** tab right after "Overview".
- The tab uses the sidebar `scenario` and `policy`.
- It has a toggle "Compare with…" plus a policy select, default Twin-MPC vs Habit, under the same scenario.
- It has a height slider (720–1100 px, default 920).
- Render with `dashboard/live/render.py::render_live(payload, height)`. That function reads `template.html`, inlines the vendored JS and CSS (cached with `st.cache_resource`) and the payload (as `<script type="application/json" id="payload">`), then calls `streamlit.components.v1.html(html, height=height, scrolling=False)`.
- If `outputs/live/` is missing for the selected run, show:
  - `st.info("Live data not built yet: run python scripts/build_live.py (about 2–5 min)")`
  - and a button that runs `build_live` for just that run in-process, with a spinner.
- Remove nothing from the existing tabs. The old Plotly "City map" tab stays.

Update `README.md`: a short "Live city" section with the run steps, a screenshot, and the exact-vs-schematic note. Add `outputs/live/` to the README's layout table.

---

## Phase 5: tests, checks, acceptance

`tests/test_live.py` must check:
- Payload keys and array lengths (364 × entity counts) for every showcase run.
- Every shop is on exactly one route, and its route is its hub's.
- Every shop and dark store lies inside its ward polygon.
- The conservation checks from Phase 1 on the stored live tables.
- Payload size is at most 15 MB in compare mode.
- The rendered HTML contains no `http://` or `https://` URLs except the optional tile-style URL inside the toggle code.
- `from_engine(Engine(seed=0, years=2, log_live=True).run())` produces the same structure as `build_payload`.

Run the existing `pytest -q`. It must stay green, and the V&V pass count must be unchanged.

Extend `scripts/screenshots.py` with the "Live city" tab. Launch headless Chrome with `--use-gl=angle --use-angle=swiftshader --enable-unsafe-swiftshader`, wait for `window.__liveReady === true` (set it in the viewer after the first frame), and capture 3 frames per scenario on key days:
- S1: a flood day.
- S2: a heat day with a Thursday rescue.
- S5: a day inside the failure window.

**Acceptance demo (check each by eye and by number):**
1. All 6 scenario thumbnails are distinguishable without reading the badge.
2. **S5:** the failed hub sends no vans for 14 days, its shops' fill drops, and its depot shows ✕.
3. **S1:** the expressway shows CUT. The route share is 0 for the first 2 flood days and then 0.6. Held loads appear at the plant gate.
4. **S3:** the working-reefer counter falls in May and orange ordinary trucks appear.
5. **S2:** heat bands on the timeline match `city_daily.heat`. Thursday ▲ markers match `reviews.triggered == 1`. Violet second-drop pulses appear on exactly the hubs and days in `second_hubs`.
6. For any day, the KPI chips equal the values in the existing Overview, Supply-chain and Hubs tabs for the same scenario, policy and day.
7. Compare mode keeps the two maps in lockstep while scrubbing, and the delta chips match `city_daily` differences.
8. Steady 60 fps at 1× (or at least 30 fps on integrated graphics), measured with the deck stats overlay (toggle with the `F` key).

---

## Out of scope now (leave hooks)

- The live mirror (hand-entered parameters → fresh engine → animation → healing report). Keep `from_engine()` and a hidden "Diagnosis" panel slot in the side panel for it.
- Real shop and depot locations (OpenStreetMap). Positions come from one function, so they can be swapped later.

## Working style

- Before writing code, read `dtwin/engine.py::day()`, `dtwin/experiments.py::run_one`/`grid`, `dashboard/app.py` and `dtwin/schema.py`. Then show me a short plan.
- After each phase, run the checks for that phase and tell me the results: determinism, conservation, payload size and fps.
- Keep comments short and factual, and match the repo's existing style.
