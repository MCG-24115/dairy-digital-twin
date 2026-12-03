# Response to the code review and the implementation audit

Two reviews of the submitted version: `CODE_REVIEW.md` (items 1-16 and E) and
`dairy_implementation_audit.md` (findings 1-13). Below is each item and what changed. The submitted
version is commit `31c854e` in the local git history, so every change can be diffed. All outputs in
`outputs/` and both generated documents (`docs/RESULTS.md`, `docs/EQUATIONS.md`) come from a full rerun
after the changes. Headline numbers are in the section at the end.

Legend: **Fixed** = code changed and rerun; **Relabelled** = reported differently, no model change;
**Documented** = a limitation stated, not changed; **Open** = not done.

## Bugs that changed results

| Item | Status | Change |
|---|---|---|
| CR 1 / Audit 4: Q-learning bootstraps from the wrong next state | Fixed | `QLearner.week_end` only holds the reward. The update runs next Monday, after that Monday's regime draw, with the state the next action is chosen in (`policies.py`). Retrained. Test: `test_q_learning_bootstraps_from_true_next_state`. |
| CR 2 / Audit 6: the twin reads states no report contains | Fixed | New observation interface `observe_reports()` and a twin-owned state `TwinState` (`twin.py`). Measured and reported stocks are re-synced. Households, caution, memory, partners' smoothing and the 3-day fill are the twin's own estimates, propagated by its SFD. Calibration uses observed **sales** against the twin's predicted sales, not true demand. The old full-state copy is kept as the labelled "oracle" benchmark. Observability table: `outputs/twin_observability`, dashboard Digital twin tab. Test: `test_twin_reads_no_hidden_state`. |
| CR 3: spill double-counted in the reward | Fixed | Engine: `lost = kirana lost − spilled + dark-store lost + ...`. `.mdl` and port: `All lost sales = (1 − Spill share) × kirana lost + ...`. Bullwhip now uses external demand on the same basis (audit 13). |
| CR 4: SFD Thursday check fires in week 0 | Fixed | `.mdl`: `Thursday trigger = IF THEN ELSE(Time >= 7 :AND: (...), 1, 0)`. Same guard in the port and the engine. PySD reference regenerated. V1 still 6e-13. V1b is now a real check: the PySD start-up artefact changes **no** reported series. |
| CR 5: R11 "rationed" triggered by the shop's own fridge and by hub failure | Fixed | U8 = shipped ÷ ordered (`qty` before acceptance). A failed hub sends no notice (engine, `.mdl` `Caution raise × (1 − Hub failed)`, port). Check V12, test `test_failed_hub_sends_no_rationing_notice`. |
| Audit 1: G1 passes despite product-level failures | Fixed | G1 is per product and channel, with a 4-week demand-weighted fill (Σ sales ÷ Σ demand). The worst cell and its gap are recorded (`G1_worst`, `G1_min_<channel>_<product>`). The old definition is kept as `G1_pooled` for comparison. Dashboard: G1 drill-down heat map. Test: `test_g1_is_product_level`. |
| Audit 2: expired arrivals sold in Mumbai | Fixed | At shelving (tick 2), arrivals with age ≥ shelf life are discarded as transit waste (`mum_transit_waste_*`, included in Mumbai waste and in the mass balance). Check V9, test `test_mumbai_expired_arrivals_not_sold`. |
| Audit 3: dark-store morning after the outage | Fixed | New tick 7b: the dawn drop and morning orders come before the outage. The afternoon drop and orders come after it (tick 12). Check V10, test `test_dark_store_dawn_stock_sees_the_outage`. |
| Audit 13: butter tail lost in a long outage | Fixed | `shift_ages(..., keep_tail)` keeps butter's 15+ tail in its bin. Truncation is no longer counted as souring. Check V11, test `test_butter_tail_survives_long_outage`. |
| CR 8: Mumbai revenue at dispatch | Fixed | The engine books Mumbai revenue on arrival (P7), as the SFD does. |
| CR 9: Thursday second drop not anticipated | Fixed | On Wednesday night the order cap anticipates the Thursday check from the 3-day fill including today, which is known at that point. |
| Audit 7: common random numbers not robust across scenarios | Fixed | One generator per process per day, seeded from (seed, process, day) (`Engine.rng`). Baseline and S2 share the milk-noise tape exactly (V6c, `test_same_shock_tape_across_scenarios`). The docs now say demand and behaviour draws are *paired*, not identical, across policies. |

## Experiment design

| Item | Status | Change |
|---|---|---|
| CR 6 / Audit 5: twin experiment on one seed; comparisons not isolated | Fixed | (1) **Matched trajectories** (`ObserverPolicy`). On each seed, one reality is run with Heat-aware in control. Every estimator (open loop, synced, synced + calibrated, oracle) forecasts it from the same report sample, at the same Mondays, for the same action, with the same exogenous information (regimes held at the Monday value), over the same leads 1-7. (2) **Closed loop.** Habit, Heat-aware and three Twin-MPC variants run in the hidden-truth reality over 20 seeds, each with a different pair of real Pune weather years. Results are paired against Heat-aware with bootstrap intervals (`twin_outcomes`, `twin_paired`). |
| CR 7: Twin-MPC has perfect knowledge in the grid | Fixed | The grid's Twin-MPC gets the nominal `base_params()` and the observable-only twin. It no longer sees ward weakness or hidden states. |
| CR 10: G7 judged on different weeks per policy | Fixed | G7 uses exogenous stress weeks (heat, flood, reefer crunch, hub failure), which are the same for every policy on a seed. Rescue-week Mumbai fill is kept as a diagnostic. |
| Audit 13: G8 calendar offsets and only year 1 | Fixed | 1 March and 30 June are computed from the 5 January origin (days 55 and 176). G8 is checked in every evaluation year. |
| Audit 13: `better_share` wrong for lower-is-better metrics | Fixed | `LOWER_IS_BETTER` (waste, bullwhip, rival households) counts negative differences as better. |
| Audit 13: 20 seeds is a pilot | Fixed (partly) | The grid now uses 50 seeds per cell (300 per policy). RESULTS.md says how many years the worst 5 % holds, and that tail statements are indicative. |
| CR 13: `held_spoil` sensitivity 0 | Fixed | Every register entry has a scenario where it acts. Flood parameters are swept in S1 and transport parameters in S3, each against the nominal run of that same scenario. |
| CR 12: `[assumed]` values missing from the register | Fixed | Added: `collection_recovery`, `old_highway_cut_days`, `ordinary_life_loss_days` (new parameter, formerly a hard-coded 1), `p_app_return`, `winback_width`, `p_mum_loose`, `p_mum_return`, `reefer_trip_cost`, `ordinary_trip_cost`, `routes_per_hub`, `opening_cash`. |
| Audit 13: sensitivity only for Heat-aware / Baseline | Documented | It is still one-at-a-time with Heat-aware. RESULTS.md and the dashboard say it does not test whether the policy ranking is robust. |
| Audit 13: MPC objective | Documented | Dashboard and docs state that MPC maximises a deterministic 2-product reward, does not enforce G1-G8 as constraints, does not model forecast uncertainty, and that the 0.3 % threshold is not a robustness guarantee. |

## V&V (CR section B, Audit 11)

| Check | Before | Now |
|---|---|---|
| D3 market share | constant 4/19 | model Pune litres/day from simulated demand ÷ 19 lakh L |
| D4 outage frequency | hard-coded 6/52 heat share | share of simulated ward-days with a cut (the model's own heat weeks); unit stated, order of magnitude |
| D5 outage duration | time-share average | mean over simulated interruptions, so hot days weigh by their frequency |
| D6 heat weeks | analytic stationary value | simulated heat weeks per evaluation year (Baseline runs) |
| D7 price | counted | input provenance, not counted |
| D8 flood | compared the input with its source | simulated collection on flood days 2-7 ÷ the same seed without flood |
| D9 hub shares | counted | input provenance, not counted |
| C1 kirana fill | counted | calibration (fitted), not counted; ds, mt and Mumbai remain checks |
| V1b | `passed=True` | the PySD artefact changes no reported series (falsifiable) |
| V4b | end-of-run only | minimum over every day and every stock array |
| V5c | `passed=True` | souring = 0 when there are no outages |
| V8a-c | arithmetic | the engine's own `kirana_order`, `cut_chance` and `Params().gross_margin` |
| V8d | counted | unit test, not counted |
| new | - | V6c same shock tape across scenarios; V9-V12 regressions for the bugs above; T5 closed-loop result as information |

Dashboard, README, manifest and RESULTS.md report "X of Y falsifiable checks", with the uncounted rows listed
separately. The statement "failures are findings, not bugs" is gone. The fixed bugs are listed above and
kept as checks.

## Documents and presentation

| Item | Status | Change |
|---|---|---|
| CR 11: X4 in the actor-model PDF | Documented | The PDF is not editable here. EQUATIONS.md carries an erratum on X4. **Please update the PDF's X4 line** to: order = max(0, (1.3 + 1) × smoothed − shelf − road). |
| CR 14: stale "Dairy twin SFD equations" Claude Doc | Open | It is outside this folder. Regenerate it from `docs/EQUATIONS.md` (rebuilt from the edited `.mdl`) or delete it. |
| CR 15: CLD ↔ SFD consistency check | Open | `build_cld.py`, `derive.py`, `cld_nodes.py` and `cld_links.py` are not in this folder. Once they are dropped into `scripts/`, a pytest can assert the derived links equal the CLD's. |
| CR 16: "36/39" wording | Fixed | See V&V above. |
| CR E: `hub_share` stand-in in `Params()` | Fixed | `Params()` now loads the Census 2011 hub and ward shares. The stand-in is only a fallback when `data/real` is missing. |
| CR E: `highway_cut` only visible on Monday | Documented | Regimes switch on Mondays, and a flood that starts mid-week is visible from the next Monday. The Twin-MPC planner reads today's flood flag. |
| CR E: `arriving` counted in Mumbai shelf | Documented | One-line comment in `twin.py`. |
| CR E / Audit: learner not converged | Fixed (reported) | `learning_curve.converged` is recorded. The Learning tab and RESULTS.md state the last greedy-change share and that the learner has not converged. |
| Audit 8: hub values painted on wards | Fixed | Ward map coloured from ward-level sales, demand, waste and outage hours (new `ward_daily` columns). Shop points are drawn uniformly inside each ward polygon and labelled synthetic. |
| Audit 9: no Thursday review object | Fixed (partly) | `Engine.reviews` logs every Monday plan and Thursday review (observed fill, regimes, trigger, action applied). These go to table `reviews` and to the Supply chain tab. No HTML/PDF operational report is generated. |
| Audit 9: mid-week weather ignored | Documented | This is the weekly-regime design: `weather_feed` acts on Mondays. |
| Audit 10: scale and dispersion | Documented | EQUATIONS.md describes a representative stochastic network (one model shop = 10 real shops; Poisson in model units has 10× the real-equivalent variance). Powder is labelled model kg. No actor-count sensitivity run. |
| Audit 12: schema checks | Fixed (partly) | Value ranges for fills and shares, schema major-version check (stale outputs are refused), and the dashboard cache keyed on file modification times. `shop_daily` has `run_id`. No foreign-key or unit checks. |
| Audit 12: Sankey residual | Fixed | Actual flows: production → channel deliveries → sold / wasted, plant waste, and an explicit stock-change reconciliation. |
| Audit 12: moving trucks, customers, PixiJS viewer, event exports | Open | Not implemented. |
| `make_equation_sheet.py` mangled names | Fixed | `lstrip("{UTF-8}")` stripped leading T/F/U/8 from names ("hursday trigger"); now `removeprefix`. |

---

# Response to the second implementation audit (v2, branch `twin-v2`)

Legend as above. Commits: `5e95ed6` (data, engine), `096e526` (live twin) and later; diff against `0140713`.

| § | Finding | Status | Change |
|---|---|---|---|
| 2 | 2022 weather 70 days, imputed as "no heat" | **Fixed** | Open-Meteo 2017-2025 replaces the WWO grid. `heat_regime_from_weather` keeps only complete model years; `real_weather_feed` raises on an incomplete year; seeds cycle over 7 complete consecutive pairs (2017-18 ... 2023-24). Test `test_weather_years_are_complete`. Weather years are recorded per run (`weather` column of `twin_v2_outcomes`). |
| 3 | RESULTS.md / README stale vs outputs | **Fixed** | `run_all.py` regenerates RESULTS.md, EQUATIONS.md and EDA.md at the end. Every parquet table carries the run id and config hash in its metadata (`schema.set_run`, `schema.run_ids`); check **P1** fails if any table comes from another run; the manifest lists `tables_from_other_runs`. |
| 4 | G1 fails everywhere; planner misaligned with product goals | **Fixed (planner), Open (goal)** | The new allocator plans per hub x channel x product with every G1 cell as a soft constraint and reports, from its duals, which limit blocks each goal (dark-store room, partners' own orders, milk, plant stock). The supervisor reports infeasible goals with the best achievable value and a downgrade proposal (the course's "downgrade the goal" step). G1 is still not met; the reason is now stated per cell. |
| 5 | Estimators start from different states | **Fixed** | `ObserverPolicy` runs one shared warm-up estimator and copies it into every variant at the start of evaluation; T2 now compares open loop vs sync-only (both uncalibrated), T3 sync-only vs sync + calibration. |
| 6 | Observable twin reads engine internals | **Fixed** | v1 twin: nominal rates (`tp`) replace `e.p.reefer_fail`; flood length is the announced one. v2 twin: reads reality only through `feed.observe_day`; frozen-report test (`test_feed_never_reads_hidden_state`, check L2) changes caution, households, demand level and the reefer rate and asserts the twin's inputs do not move. |
| 7 | Sankey drops negative stock changes | **Fixed** | Opening (from shelf stock) and closing (to shelf stock) nodes per channel; Mumbai road and held losses separated from shelf waste (new log `mum_shelf_waste_p`); node balance shown on the chart. |
| 8 | MPC does not beat Heat-aware; Learned unfinished | **Addressed** | v2 Option A (allocator + verification) and Option B (PPO strategy agent with dual-updated penalties) are evaluated on the true goals vs Heat-aware, paired, 14 seeds x real weather (RESULTS.md, "Live twin v2"). |
| 8 | Outage duration, heat frequency, DS fill mismatches | **Fixed (2 of 3)** | Normal-day outages from MSEDCL; heat weeks from the data climatology (check L7). Heat-day outages remain [assumed] (no Apr-May MSEDCL data). |
| 9 | applied_second_hubs ignores failed hubs | **Fixed** | logs the effective drop vector sum. |
| 9 | worst-5 % rounding | **Fixed** | ceil(0.05 n), fraction stated. |
| 9 | G4 censored recovery windows | **Fixed** | censored, counted separately (`heat_wave_ends_censored`). |
| 9 | pandas include_groups | **Fixed** | requirements pinned (pandas >= 2.2, pyarrow 17 for NumPy 1.x). |
| 9 | Scale vs dispersion | **Fixed (analysed)** | at 1:10 a Poisson count of units implies a pack-level negative binomial with shape mu/9; documented in EDA section 9; extra dispersion swept. |
| 9 | Operational Monday / Thursday report, event exports, animation | **Partly** | The live cockpit shows the Monday plan with candidates, P(goal met), explanation and infeasibility; the event and decision log is visible. No PDF export or PixiJS replay. |
