# Results - Dairy Retail Digital Twin
Run `20261130-062619` (config e3d7a1d77f5b61cf), generated from the outputs of that run only; every table carries the same id in its metadata.

480 runs: 6 scenarios × 4 policies × 20 seeds, 2-year runs with year 1 as warm-up. Every process draws from its own random stream per day, so the runs of one seed share the exogenous shock tape (weather, milk noise, outages, late routes) across policies and scenarios; demand and behaviour draws are paired. Intervals are 95 % bootstrap over seeds. Worst-5 % convention: the ceil(0.05 n) worst seed-years of a cell; with 20 seeds that is 1 year(s) = 5% of the cell: tail statements are indicative.

## Scenario × policy

| scenario | policy | kirana_fill | mumbai_fill | app_fill | waste | profit_lakh_per_day | reward_lakh_per_day | goals_met | bullwhip |
|---|---|---|---|---|---|---|---|---|---|
| Baseline | Habit | 95.52% | 99.45% | 97.04% | 0.05% | 56.86 | 54.70 | 6.8 | 3.63 |
| Baseline | Heat-aware | 95.73% | 99.84% | 97.45% | 0.03% | 57.94 | 56.63 | 6.5 | 2.79 |
| Baseline | Learned | 96.51% | 99.38% | 98.06% | 0.03% | 56.83 | 55.23 | 6.6 | 3.26 |
| Baseline | Twin-MPC | 95.61% | 99.79% | 97.32% | 0.04% | 57.74 | 56.30 | 6.7 | 2.05 |
| S1 Flood | Habit | 95.45% | 98.34% | 96.99% | 0.39% | 55.19 | 52.71 | 5.8 | 3.49 |
| S1 Flood | Heat-aware | 95.69% | 98.72% | 97.41% | 0.37% | 56.23 | 54.60 | 5.5 | 2.49 |
| S1 Flood | Learned | 96.49% | 98.18% | 98.05% | 0.36% | 55.08 | 53.12 | 5.8 | 3.36 |
| S1 Flood | Twin-MPC | 95.65% | 98.66% | 97.33% | 0.36% | 56.10 | 54.34 | 5.7 | 2.13 |
| S2 Hotter summer | Habit | 95.40% | 99.43% | 96.62% | 0.10% | 57.06 | 54.79 | 6.8 | 3.58 |
| S2 Hotter summer | Heat-aware | 95.80% | 99.82% | 97.22% | 0.04% | 58.07 | 56.72 | 6.8 | 2.73 |
| S2 Hotter summer | Learned | 96.23% | 99.38% | 97.62% | 0.07% | 57.15 | 55.42 | 6.8 | 3.17 |
| S2 Hotter summer | Twin-MPC | 95.55% | 99.77% | 96.95% | 0.09% | 57.96 | 56.44 | 6.9 | 2.00 |
| S3 Reefer crunch | Habit | 95.48% | 97.96% | 97.02% | 0.07% | 56.10 | 53.49 | 5.2 | 5.49 |
| S3 Reefer crunch | Heat-aware | 95.72% | 98.25% | 97.44% | 0.05% | 57.12 | 55.33 | 5.1 | 4.55 |
| S3 Reefer crunch | Learned | 96.49% | 97.87% | 98.04% | 0.04% | 56.06 | 54.01 | 5.2 | 4.92 |
| S3 Reefer crunch | Twin-MPC | 95.64% | 98.26% | 97.33% | 0.04% | 56.96 | 55.07 | 5.1 | 2.97 |
| S4 Perfect storm | Habit | 95.29% | 97.84% | 96.53% | 0.16% | 56.28 | 53.52 | 5.5 | 5.79 |
| S4 Perfect storm | Heat-aware | 95.79% | 98.16% | 97.16% | 0.07% | 57.26 | 55.40 | 5.2 | 4.72 |
| S4 Perfect storm | Learned | 96.16% | 97.76% | 97.56% | 0.11% | 56.36 | 54.14 | 5.3 | 5.15 |
| S4 Perfect storm | Twin-MPC | 95.55% | 98.16% | 96.92% | 0.09% | 57.17 | 55.15 | 5.3 | 3.25 |
| S5 Hub failure | Habit | 94.96% | 99.47% | 96.46% | 0.07% | 56.61 | 54.33 | 6.8 | 3.53 |
| S5 Hub failure | Heat-aware | 95.18% | 99.84% | 96.87% | 0.05% | 57.67 | 56.23 | 6.5 | 2.77 |
| S5 Hub failure | Learned | 95.99% | 99.39% | 97.51% | 0.04% | 56.57 | 54.85 | 6.7 | 3.19 |
| S5 Hub failure | Twin-MPC | 95.08% | 99.79% | 96.76% | 0.05% | 57.49 | 55.92 | 6.7 | 2.00 |

Fills are pooled over products (diagnostic). Availability goal G1 is judged per product below.

## Paired reward difference vs Habit (same seeds)

| scenario | policy | diff (₹ lakh/day) | 95% CI | seeds better |
|---|---|---|---|---|
| Baseline | Heat-aware | 1.94 | [1.85, 2.02] | 100% |
| Baseline | Learned | 0.53 | [0.32, 0.74] | 85% |
| Baseline | Twin-MPC | 1.6 | [1.52, 1.68] | 100% |
| S1 Flood | Heat-aware | 1.89 | [1.81, 1.97] | 100% |
| S1 Flood | Learned | 0.41 | [0.21, 0.62] | 85% |
| S1 Flood | Twin-MPC | 1.63 | [1.55, 1.72] | 100% |
| S2 Hotter summer | Heat-aware | 1.93 | [1.84, 2.02] | 100% |
| S2 Hotter summer | Learned | 0.63 | [0.43, 0.84] | 90% |
| S2 Hotter summer | Twin-MPC | 1.65 | [1.57, 1.74] | 100% |
| S3 Reefer crunch | Heat-aware | 1.84 | [1.76, 1.92] | 100% |
| S3 Reefer crunch | Learned | 0.52 | [0.33, 0.71] | 85% |
| S3 Reefer crunch | Twin-MPC | 1.58 | [1.51, 1.65] | 100% |
| S4 Perfect storm | Heat-aware | 1.89 | [1.82, 1.96] | 100% |
| S4 Perfect storm | Learned | 0.62 | [0.44, 0.81] | 95% |
| S4 Perfect storm | Twin-MPC | 1.64 | [1.57, 1.71] | 100% |
| S5 Hub failure | Heat-aware | 1.9 | [1.82, 1.98] | 100% |
| S5 Hub failure | Learned | 0.52 | [0.32, 0.73] | 85% |
| S5 Hub failure | Twin-MPC | 1.6 | [1.52, 1.67] | 100% |

## Worst 5 % of years: mean reward (₹ lakh/day)

| scenario | Habit | Heat-aware | Learned | Twin-MPC |
|---|---|---|---|---|
| Baseline | 54.33 | 56.28 | 54.19 | 55.86 |
| S1 Flood | 52.12 | 54.10 | 52.14 | 53.92 |
| S2 Hotter summer | 54.42 | 56.38 | 54.53 | 55.95 |
| S3 Reefer crunch | 53.00 | 54.73 | 52.99 | 54.38 |
| S4 Perfect storm | 52.95 | 54.80 | 53.05 | 54.50 |
| S5 Hub failure | 53.93 | 55.88 | 53.91 | 55.50 |

## Share of seeds meeting each goal

| scenario | policy | G1 | G2 | G3 | G4 | G5 | G6 | G7 | G8 | G1 pooled (old) |
|---|---|---|---|---|---|---|---|---|---|---|
| Baseline | Habit | 0% | 100% | 100% | 95% | 100% | 85% | 95% | 100% | 95% |
| Baseline | Heat-aware | 0% | 100% | 100% | 90% | 100% | 65% | 100% | 100% | 100% |
| Baseline | Learned | 0% | 100% | 100% | 100% | 100% | 70% | 90% | 100% | 100% |
| Baseline | Twin-MPC | 0% | 100% | 100% | 95% | 100% | 70% | 100% | 100% | 100% |
| S1 Flood | Habit | 0% | 100% | 100% | 95% | 100% | 85% | 0% | 100% | 95% |
| S1 Flood | Heat-aware | 0% | 100% | 100% | 90% | 100% | 55% | 0% | 100% | 100% |
| S1 Flood | Learned | 0% | 100% | 100% | 100% | 100% | 75% | 0% | 100% | 100% |
| S1 Flood | Twin-MPC | 0% | 100% | 100% | 95% | 100% | 70% | 0% | 100% | 100% |
| S2 Hotter summer | Habit | 0% | 100% | 100% | 95% | 100% | 95% | 95% | 100% | 60% |
| S2 Hotter summer | Heat-aware | 0% | 100% | 100% | 90% | 100% | 95% | 100% | 100% | 95% |
| S2 Hotter summer | Learned | 0% | 100% | 100% | 100% | 100% | 90% | 90% | 100% | 90% |
| S2 Hotter summer | Twin-MPC | 0% | 100% | 100% | 95% | 100% | 95% | 100% | 100% | 70% |
| S3 Reefer crunch | Habit | 0% | 100% | 100% | 90% | 60% | 75% | 0% | 100% | 95% |
| S3 Reefer crunch | Heat-aware | 0% | 100% | 100% | 90% | 55% | 65% | 0% | 100% | 100% |
| S3 Reefer crunch | Learned | 0% | 100% | 100% | 100% | 50% | 65% | 0% | 100% | 100% |
| S3 Reefer crunch | Twin-MPC | 0% | 100% | 100% | 95% | 50% | 65% | 0% | 100% | 100% |
| S4 Perfect storm | Habit | 0% | 100% | 100% | 95% | 50% | 100% | 0% | 100% | 55% |
| S4 Perfect storm | Heat-aware | 0% | 100% | 100% | 90% | 45% | 90% | 0% | 100% | 95% |
| S4 Perfect storm | Learned | 0% | 100% | 100% | 100% | 50% | 85% | 0% | 100% | 80% |
| S4 Perfect storm | Twin-MPC | 0% | 100% | 100% | 95% | 45% | 95% | 0% | 100% | 70% |
| S5 Hub failure | Habit | 0% | 100% | 100% | 95% | 100% | 85% | 95% | 100% | 0% |
| S5 Hub failure | Heat-aware | 0% | 100% | 100% | 90% | 100% | 65% | 100% | 100% | 0% |
| S5 Hub failure | Learned | 0% | 100% | 100% | 100% | 100% | 75% | 90% | 100% | 0% |
| S5 Hub failure | Twin-MPC | 0% | 100% | 100% | 95% | 100% | 70% | 100% | 100% | 0% |

G1 = every product in every channel at its 4-week demand-weighted target (92 % kirana and app, 95 % supermarket). 'G1 pooled (old)' is the earlier definition (products pooled, unweighted weekly mean), kept for comparison. G7 is judged on the exogenous stress weeks (heat, flood, reefer crunch, hub failure), the same weeks for every policy.

### G1 drill-down (Baseline): worst 4-week fill by product, mean over seeds

| channel | policy | milk | curd | paneer | butter |
|---|---|---|---|---|---|
| kirana (92 %) | Habit | 94.3% | 91.4% | 78.9% | 99.5% |
| kirana (92 %) | Heat-aware | 94.1% | 93.9% | 96.0% | 100.0% |
| kirana (92 %) | Learned | 94.5% | 94.0% | 91.0% | 99.9% |
| kirana (92 %) | Twin-MPC | 94.1% | 92.9% | 95.6% | 100.0% |
| dark store (92 %) | Habit | 98.9% | 77.6% | 56.1% | 68.4% |
| dark store (92 %) | Heat-aware | 98.9% | 79.3% | 64.3% | 73.9% |
| dark store (92 %) | Learned | 99.7% | 82.0% | 63.7% | 72.6% |
| dark store (92 %) | Twin-MPC | 98.8% | 78.7% | 63.9% | 73.1% |
| supermarket (95 %) | Habit | 99.8% | 93.1% | 65.5% | 74.1% |
| supermarket (95 %) | Heat-aware | 100.0% | 96.5% | 83.0% | 95.0% |
| supermarket (95 %) | Learned | 99.5% | 95.6% | 68.1% | 81.2% |
| supermarket (95 %) | Twin-MPC | 99.8% | 95.1% | 82.6% | 92.2% |

Most common failing cell: ds_paneer (426), mt_paneer (52), ds_curd (2).

## Digital twin

Reality = actor engine with hidden parameters (demand per household × 1.05, shopkeepers +0.05 caution, ward weakness σ 0.45, MSEDCL outage rate) and real Pune heat-wave weeks (a different pair of years per seed). The twin starts from nominal values and reads reality only through the observation interface.

### Observation interface

| quantity | status | source | noise |
|---|---|---|---|
| Plant stock, powder, cash, reefers, loads on the road | measured | brand ERP / fleet | none |
| Orders received from kiranas (per hub), dark stores, warehouse, Mumbai | measured | order book | none |
| Production, Monday plan, Thursday flag, action applied | measured | brand | none |
| Heat wave, festival, supply stress, flood / route, hub failure, rival promotion | measured | IMD, calendar, own events | none |
| Kirana stock by age per hub | reported | shop stock reports R12 -> hub reports U7 | 2 % lognormal per hub |
| Kirana sales per hub (daily) | reported | hub reports U7 | 2 % lognormal per hub-week |
| Dark-store, warehouse + supermarket shelf, Mumbai shelf stock | reported | partner reports | 2 % lognormal |
| Loyal / app / rival households, Mumbai pools | estimated | twin's own SFD stocks | - |
| Shopkeeper caution, shop sales memory, partners' smoothed demand | estimated | twin's own SFD stocks | - |
| 3-day kirana fill, collection shortfall | estimated | twin's own SFD stocks | - |
| Demand level (per-household demand) | estimated | calibrated on observed sales | - |
| True demand incl. lost sales, each shop's caution and memory, ward weakness | hidden | - | - |

### Estimators on matched trajectories

Every variant forecasts the same reality (Heat-aware in control) from the same report sample, at the same Mondays of the evaluation year, for the same action, with regimes held at the Monday value.

| variant | kirana-sales MAPE (leads 1-7) | range over seeds | forecasts | seeds |
|---|---|---|---|---|
| open loop (synced once) | 6.91% | 6.51-7.49% | 2184 | 6 |
| oracle full-state sync | 3.65% | 3.52-3.76% | 2184 | 6 |
| synced + calibrated | 1.21% | 1.08-1.3% | 2184 | 6 |
| synced, not calibrated | 6.23% | 5.69-6.79% | 2184 | 6 |

Calibrated demand level (last 10 weeks): mean 1.102, seeds 1.096-1.107 (hidden truth 1.05). Sales identify demand × the twin's own household estimate, not demand alone.

### Closed loop in the hidden-truth reality (10 seeds)

Mean outcomes (fill %, ₹ lakh/day, waste %):

| variant | kir_fill | mum_fill | profit_per_day | reward_per_day | waste_total_share |
|---|---|---|---|---|---|
| Habit | 95.73 | 99.28 | 59.34 | 57.07 | 0.065 |
| Heat-aware | 95.97 | 99.43 | 59.93 | 58.35 | 0.038 |
| Twin-MPC (observable, calibrated) | 96.07 | 99.26 | 59.88 | 58.2 | 0.044 |
| Twin-MPC (observable, not calibrated) | 95.73 | 99.44 | 60.05 | 58.37 | 0.05 |
| Twin-MPC (oracle state) | 96.04 | 99.43 | 60.01 | 58.4 | 0.046 |

Paired reward difference vs Heat-aware (same seeds, same weather):

| variant | diff (₹/day) | 95% CI | seeds better |
|---|---|---|---|
| Habit | -128860 | [-165130, -69572] | 10% |
| Twin-MPC (observable, calibrated) | -15956 | [-36871, 20118] | 10% |
| Twin-MPC (observable, not calibrated) | 1554 | [-19328, 36728] | 10% |
| Twin-MPC (oracle state) | 4389 | [-15357, 36164] | 20% |

## Learned policy

120 training years; greedy action changed in 22.0 % of visited states at the last check (NOT converged: stopping rule < 1 % not met); 50 of 144 states visited.

## Verification and validation: 46/49 falsifiable checks pass

| result | check | category | metric | value | threshold |
|---|---|---|---|---|---|
| PASS | V1 SFD port = Vensim file (PySD) | verification | max relative error over all series | 6.397e-13 | < 1e-6 |
| PASS | V1b PySD start-up artefact changes no reported series | verification | max difference over all series, with vs without the artefact | 0 | = 0 |
| PASS | V2 Units in = units out + waste | verification | max daily residual (model units), all runs | 8.731e-11 | < 1e-6 |
| PASS | V3 Households conserved | verification | max deviation of loyal+migrant+rival from the kirana market (300,000) | 0 | < 1e-6 |
| PASS | V4 Sold <= demand, lost >= 0 | verification | max(sold - demand) | 0 | <= 0 |
| PASS | V4b No negative stocks | verification | min stock over every day and every stock array | 0 | >= -1e-9 |
| PASS | V7 Shop reports add up to hub and city totals | verification | max |sum hubs - city| | 2.91e-11 | < 1e-6 |
| PASS | V6 Deterministic given the seed | verification | max difference between two identical runs | 0 | = 0 |
| PASS | V6b Common random numbers across policies | verification | heat and milk-noise difference, Habit vs Heat-aware | 0 | = 0 |
| PASS | V6c Same shock tape across scenarios | verification | milk-noise difference, Baseline vs S2 (seed 0, 2 years) | 0 | = 0 |
| PASS | V5a Extreme: no milk -> no production after stocks run out | verification | units produced after day 30 (powder empty) | 0 | = 0 |
| PASS | V5b Extreme: no milk -> shelves empty | verification | kirana fill after day 30 | 0 | < 0.05 |
| PASS | V5c Extreme: no outages -> no souring | verification | units soured in dead fridges (kiranas + dark stores) | 0 | = 0 |
| PASS | V5d Extreme: failed hub receives nothing (U9) | verification | units delivered to H2 while failed | 0 | = 0 |
| PASS | V5e Extreme: no households -> no sales | verification | kirana units sold | 0 | = 0 |
| PASS | V8a PDF worked example R7 (engine function) | verification | kirana_order(k=1.2, f=100, cover=1, stock=20) | 110 | = 110 |
| PASS | V8b PDF worked example G1 (engine function) | verification | cut_chance(p=0.35, w=3) | 0.7254 | = 0.725 |
| PASS | V8c PDF worked example milk margin (Params) | verification | Params().gross_margin per milk pack (Rs) | 2.5 | = 2.5 |
| PASS | V9 Mumbai never sells expired arrivals | verification | milk units sold from 100 expired arrivals | 0 | = 0 (all 100 counted as transit waste) |
| PASS | V10 Dark-store dawn stock is exposed to the outage | verification | units soured at empty-at-dawn dark stores after an 8 h outage, no backup | 988.2 | > 0 |
| PASS | V11 Long-life tail not lost to array truncation | verification | butter units left after 5 days of forced ageing in the 15+ bin | 100 | = 100 |
| PASS | V12 No rationing notice from a failed hub (U9) | verification | H2 mean caution at the end of a 14-day failure minus the same day without failure | -0.2458 | <= 0.02 |
| PASS | D1 Pune volume (1:10) | validation | model units/day vs 80,475 (4.0 lakh L real) | 8.158e+04 | within 5 % |
| PASS | D2 Mumbai volume (1:10) | validation | model units/day vs 70,400 (3.5 lakh L real) | 7.043e+04 | within 5 % |
| PASS | D3 Market share plausibility | validation | model Pune litres/day / city demand (19 lakh L) | 0.2217 | 0.10-0.35 |
| PASS | D4 Outage frequency vs MSEDCL SAIFI | validation | share of ward-days with a cut (= chance a consumer is interrupted on a day) | 0.05806 | within x2 of 0.057 |
| PASS | D5 Outage duration vs MSEDCL CAIDI | validation | model mean hours per interruption | 0.851 | within x2 of 0.74 h |
| PASS | D6 Heat-wave weeks per year vs Pune data | validation | simulated heat weeks per evaluation year | 3.5 | within x2 of 4.2 |
| PASS | D8 Flood-day collection (simulated) | validation | collection on flood days 2-7 / same days without flood | 0.19 | = 2.5/13 lakh L (Gokul 2019) +/- 0.02 |
| PASS | D8b Monsoon extreme-rain frequency (Mumbai) | validation | days >= 204.5 mm per year at Santacruz | 0.9394 | > 0.5 (S1 is a plausible yearly risk) |
| PASS | D10 Bullwhip ratio > 1 (stylised fact) | validation | Var(plant orders) / Var(external demand) | 3.633 | > 1 |
| PASS | D11 Hotter summer hurts availability | validation | kirana fill S2 - Baseline (Habit) | -0.001246 | < 0 |
| PASS | D12 Hub failure is local | validation | H4 fill minus other hubs during the failure | -0.9483 | < -0.2 |
| FAIL | C1 SFD vs engine mean (ds_fill) | consistency | SFD - engine mean (calendar run) | 0.01951 | within +/- 1 point |
| PASS | C1 SFD vs engine mean (mt_fill) | consistency | SFD - engine mean (calendar run) | 0.001398 | within +/- 1 point |
| PASS | C1 SFD vs engine mean (mum_fill) | consistency | SFD - engine mean (calendar run) | 0.001302 | within +/- 1 point |
| PASS | T1 Twin one-week-ahead accuracy | twin | MAPE of daily kirana sales, leads 1-7 | 0.01207 | < 0.05 |
| PASS | T2 Re-sync beats an open-loop model | twin | open-loop MAPE minus sync-only MAPE (same weeks, leads 1-7) | 0.006753 | > 0 |
| PASS | T3 In-loop calibration improves the twin | twin | MAPE not calibrated minus calibrated | 0.05025 | > 0 |
| FAIL | T4 Calibration recovers the hidden demand level | twin | estimated demand scale (last 10 weeks, mean of seeds) | 1.102 | within 3 % of the hidden 1.05 |
| PASS | L1 Feed carries no hidden quantity | live | hidden-looking fields in the daily feed | 0 | = 0 |
| PASS | L2 Frozen reports: hidden internals do not move the twin | live | max change of the twin's demand forecast after changing caution, households, demand level, reefer rate | 0 | = 0 |
| PASS | L3 Mass balance with every v2 lever active | live | max daily residual (model units) | 5.821e-11 | < 1e-6 |
| PASS | L4 Weighted rationing is exact | live | |sum - supply| + |pro-rata error| | 0 | < 1e-6 |
| PASS | L5 Demand sensor: weekly hub demand vs hidden truth | live | MAPE of censoring-corrected weekly kirana demand per hub | 0.01058 | < 0.03 |
| PASS | L6 Hidden local demand shift detected | live | worst detection delay over 4 shifts of +-12 % (days) | 9 | <= 14 |
| PASS | L6b CUSUM false alarms before any shift | live | alarms in 4 x 140 days without an injected shift | 0 | <= 4 |
| PASS | L7 Heat weeks per year vs Open-Meteo Pune (2017-2024) | live | mean simulated heat weeks / year (10 seeds) | 2.9 | within +-50 % of 4.25 |
| FAIL | P1 All output tables come from this run | verification | tables whose run id differs from this run's | 2 | = 0 |

Not counted (cannot fail by construction, or information only):

| check | category | metric | value | detail |
|---|---|---|---|---|
| V8d Decision space | unit test | actions x states | 1.382e+04 | true by definition |
| D7 Milk price vs Dept of Consumer Affairs | input provenance | model MRP Rs/litre | 60 | MRP is an input |
| D9 Hub shares from Census 2011 | input provenance | max |model - census| hub share | 4.385e-09 | 15 PMC ward offices -> 5 hubs; an input, not validation |
| C1 SFD vs engine mean (kir_fill) | calibration (fitted) | SFD - engine mean (calendar run) | -5.958e-08 | Demand spread fitted to 3.21 to make this zero (file value 1.0 gave 0.9796): a calibration result, not a check |
| T5 Closed loop: Twin-MPC vs Heat-aware (reward) | information | paired reward difference, Rs/day | -1.596e+04 | 95 % CI [-36,871, 20,118], 10 seeds and real weather years |
| L8 Closed loop: Option A vs Heat-aware (n_goals_met) | information | paired difference vs Heat-aware, true goals, real weather | 0 | 14 seeds; better in 7% |
| L8 Closed loop: Option A vs Heat-aware (profit_per_day) | information | paired difference vs Heat-aware, true goals, real weather | 8064 | 14 seeds; better in 86% |
| L8 Closed loop: Option A vs Heat-aware (G1_worst_gap) | information | paired difference vs Heat-aware, true goals, real weather | 0.1218 | 14 seeds; better in 93% |
| L9 Closed loop: Option B vs Heat-aware (n_goals_met) | information | paired difference vs Heat-aware, true goals, real weather | 0.2143 | 14 seeds; better in 29% |
| L9 Closed loop: Option B vs Heat-aware (profit_per_day) | information | paired difference vs Heat-aware, true goals, real weather | 1.907e+04 | 14 seeds; better in 64% |
| L9 Closed loop: Option B vs Heat-aware (G1_worst_gap) | information | paired difference vs Heat-aware, true goals, real weather | 0.02228 | 14 seeds; better in 86% |
| L10 Closed loop: B on A vs Heat-aware (n_goals_met) | information | paired difference vs Heat-aware, true goals, real weather | 0.04762 | 14 seeds; better in 21% |
| L10 Closed loop: B on A vs Heat-aware (profit_per_day) | information | paired difference vs Heat-aware, true goals, real weather | 7811 | 14 seeds; better in 71% |
| L10 Closed loop: B on A vs Heat-aware (G1_worst_gap) | information | paired difference vs Heat-aware, true goals, real weather | 0.07051 | 14 seeds; better in 86% |

### Findings behind the failures

* **C1 SFD vs engine mean (ds_fill)** - not fitted, a pure check
* **T4 Calibration recovers the hidden demand level** - calibrated on observed sales only; the level is confounded with the twin's own household and caution estimates, so it need not equal the hidden value exactly
* **P1 All output tables come from this run** - from other runs: dark_stores, supermarkets

## Sensitivity (one at a time, Heat-aware; each parameter in the scenario where it acts)

| param | level | value | scenario | Δ kirana fill (points) |
|---|---|---|---|---|
| demand_shape | low | 6.0 | Baseline | -5.313 |
| demand_shape | high | 20.0 | Baseline | -1.559 |
| p_rival_return | high | 6e-05 | Baseline | -0.915 |
| brand_share | low | 0.12 | Baseline | -0.567 |
| p_rival_return | low | 1e-05 | Baseline | 0.379 |
| milk_base | low | 76000.0 | Baseline | 0.323 |
| brand_share | high | 0.3 | Baseline | 0.266 |
| p_k_ration | low | 0.0 | Baseline | -0.198 |
| dow_amplitude | high | 2.0 | Baseline | -0.124 |
| p_k_ration | high | 0.6 | Baseline | 0.087 |

This sweep does not test whether the policy ranking is robust to these parameters.

SFD calibration: Demand spread 3.21 makes the SFD kirana fill 95.69% = engine 95.69% (file value gave 97.96%).

## Live twin v2: closed loop on the hidden-truth reality

14 seeds; each Baseline seed replays a different pair of complete real Pune weather years (Open-Meteo 2017-2024). Year 1: the twin syncs and learns while the Heat-aware rule plans; year 2 is scored on the TRUE goals (G1 per product and channel). Paired against Heat-aware with 95 % bootstrap intervals.

| scenario | policy | kirana_fill | dark_store_fill | supermarket_fill | mumbai_fill | goals_met | worst_G1_gap | profit_lakh | n |
|---|---|---|---|---|---|---|---|---|---|
| Baseline | Habit | 95.65% | 96.78% | 98.85% | 99.15% | 6.64 | -38.18 pts | 59.12 | 14 |
| Baseline | Heat-aware | 95.93% | 97.11% | 99.25% | 99.30% | 6.50 | -32.43 pts | 59.75 | 14 |
| Baseline | Twin (B on A) [mean of 3 runs] | 96.20% | 98.42% | 99.08% | 99.23% | 6.55 | -25.38 pts | 59.83 | 14 |
| Baseline | Twin (B on A) run0 | 96.58% | 98.35% | 99.11% | 99.23% | 6.71 | -28.84 pts | 59.61 | 14 |
| Baseline | Twin (B on A) run1 | 95.99% | 98.44% | 99.11% | 99.19% | 6.43 | -24.16 pts | 59.98 | 14 |
| Baseline | Twin (B on A) run2 | 96.02% | 98.48% | 99.01% | 99.26% | 6.50 | -23.14 pts | 59.90 | 14 |
| Baseline | Twin (Option A) | 96.11% | 98.65% | 99.19% | 99.25% | 6.50 | -20.24 pts | 59.83 | 14 |
| Baseline | Twin (Option B) [mean of 3 runs] | 96.43% | 97.62% | 99.12% | 99.44% | 6.71 | -30.20 pts | 59.94 | 14 |
| Baseline | Twin (Option B) run0 | 97.33% | 97.83% | 98.90% | 99.40% | 6.64 | -32.56 pts | 59.65 | 14 |
| Baseline | Twin (Option B) run1 | 96.00% | 98.01% | 99.25% | 99.45% | 6.79 | -25.65 pts | 60.14 | 14 |
| Baseline | Twin (Option B) run2 | 95.96% | 97.03% | 99.20% | 99.47% | 6.71 | -32.40 pts | 60.04 | 14 |
| Baseline | Twin-MPC (v1) | 95.99% | 97.21% | 99.21% | 99.11% | 6.64 | -32.06 pts | 59.69 | 14 |

### Paired difference vs Heat-aware (same seeds, same weather years)

| scenario | policy | metric | diff | 95% CI | n | seeds better |
|---|---|---|---|---|---|---|
| Baseline | Habit | kir_fill | -0.002725 | [-0.003395, -0.001991] | 14 | 7% |
| Baseline | Habit | ds_fill | -0.003352 | [-0.004555, -0.00152] | 14 | 7% |
| Baseline | Habit | profit_per_day | -6.343e+04 | [-7.909e+04, -4.017e+04] | 14 | 7% |
| Baseline | Habit | waste_total_share | 0.0002911 | [0.0001743, 0.0004208] | 14 | 7% |
| Baseline | Habit | n_goals_met | 0.1429 | [-0.1429, 0.4286] | 14 | 21% |
| Baseline | Habit | G1_worst_gap | -0.05752 | [-0.07914, -0.02893] | 14 | 14% |
| Baseline | Twin (B on A) [mean of 3 runs] | kir_fill | 0.002709 | [0.001956, 0.003496] | 14 | 100% |
| Baseline | Twin (B on A) [mean of 3 runs] | ds_fill | 0.01309 | [0.01236, 0.01406] | 14 | 100% |
| Baseline | Twin (B on A) [mean of 3 runs] | profit_per_day | 7,811 | [3,362, 1.316e+04] | 14 | 71% |
| Baseline | Twin (B on A) [mean of 3 runs] | waste_total_share | 2.095e-05 | [-3.024e-05, 7.806e-05] | 14 | 43% |
| Baseline | Twin (B on A) [mean of 3 runs] | n_goals_met | 0.04762 | [-0.1905, 0.2619] | 14 | 21% |
| Baseline | Twin (B on A) [mean of 3 runs] | G1_worst_gap | 0.07051 | [0.02329, 0.1034] | 14 | 86% |
| Baseline | Twin (B on A) run0 | kir_fill | 0.006575 | [0.004979, 0.008297] | 14 | 100% |
| Baseline | Twin (B on A) run0 | ds_fill | 0.01237 | [0.0118, 0.01293] | 14 | 100% |
| Baseline | Twin (B on A) run0 | profit_per_day | -1.43e+04 | [-2.426e+04, -5,543] | 14 | 21% |
| Baseline | Twin (B on A) run0 | waste_total_share | 1.142e-05 | [-4.9e-05, 7.272e-05] | 14 | 50% |
| Baseline | Twin (B on A) run0 | n_goals_met | 0.2143 | [-0.07321, 0.5714] | 14 | 21% |
| Baseline | Twin (B on A) run0 | G1_worst_gap | 0.03593 | [-0.01264, 0.07179] | 14 | 93% |
| Baseline | Twin (B on A) run1 | kir_fill | 0.0006363 | [-0.0002163, 0.001842] | 14 | 64% |
| Baseline | Twin (B on A) run1 | ds_fill | 0.01328 | [0.0117, 0.01543] | 14 | 100% |
| Baseline | Twin (B on A) run1 | profit_per_day | 2.277e+04 | [1.359e+04, 3.54e+04] | 14 | 100% |
| Baseline | Twin (B on A) run1 | waste_total_share | 2.913e-05 | [-2.706e-05, 9.44e-05] | 14 | 43% |
| Baseline | Twin (B on A) run1 | n_goals_met | -0.07143 | [-0.3571, 0.1429] | 14 | 7% |
| Baseline | Twin (B on A) run1 | G1_worst_gap | 0.08272 | [0.03629, 0.1221] | 14 | 86% |
| Baseline | Twin (B on A) run2 | kir_fill | 0.0009168 | [0.0005321, 0.001285] | 14 | 86% |
| Baseline | Twin (B on A) run2 | ds_fill | 0.01363 | [0.01294, 0.0144] | 14 | 100% |
| Baseline | Twin (B on A) run2 | profit_per_day | 1.496e+04 | [9,889, 2.091e+04] | 14 | 93% |
| Baseline | Twin (B on A) run2 | waste_total_share | 2.232e-05 | [-2.664e-05, 7.904e-05] | 14 | 57% |
| Baseline | Twin (B on A) run2 | n_goals_met | 0 | [-0.2143, 0.2143] | 14 | 7% |
| Baseline | Twin (B on A) run2 | G1_worst_gap | 0.09286 | [0.03987, 0.1308] | 14 | 93% |
| Baseline | Twin (Option A) | kir_fill | 0.001826 | [0.001524, 0.002115] | 14 | 100% |
| Baseline | Twin (Option A) | ds_fill | 0.01533 | [0.01471, 0.01596] | 14 | 100% |
| Baseline | Twin (Option A) | profit_per_day | 8,064 | [3,232, 1.209e+04] | 14 | 86% |
| Baseline | Twin (Option A) | waste_total_share | 4.396e-05 | [-1.613e-06, 9.702e-05] | 14 | 43% |
| Baseline | Twin (Option A) | n_goals_met | 0 | [-0.2143, 0.2143] | 14 | 7% |
| Baseline | Twin (Option A) | G1_worst_gap | 0.1218 | [0.08795, 0.1488] | 14 | 93% |
| Baseline | Twin (Option B) [mean of 3 runs] | kir_fill | 0.005008 | [0.002852, 0.007477] | 14 | 93% |
| Baseline | Twin (Option B) [mean of 3 runs] | ds_fill | 0.005062 | [0.002148, 0.009364] | 14 | 100% |
| Baseline | Twin (Option B) [mean of 3 runs] | profit_per_day | 1.907e+04 | [-969.5, 4.895e+04] | 14 | 64% |
| Baseline | Twin (Option B) [mean of 3 runs] | waste_total_share | 0.000179 | [0.0001487, 0.0002092] | 14 | 0% |
| Baseline | Twin (Option B) [mean of 3 runs] | n_goals_met | 0.2143 | [6.344e-17, 0.4524] | 14 | 29% |
| Baseline | Twin (Option B) [mean of 3 runs] | G1_worst_gap | 0.02228 | [0.006082, 0.03585] | 14 | 86% |
| Baseline | Twin (Option B) run0 | kir_fill | 0.01398 | [0.00898, 0.01878] | 14 | 100% |
| Baseline | Twin (Option B) run0 | ds_fill | 0.007125 | [0.003325, 0.01193] | 14 | 86% |
| Baseline | Twin (Option B) run0 | profit_per_day | -1.028e+04 | [-3.448e+04, 2.071e+04] | 14 | 21% |
| Baseline | Twin (Option B) run0 | waste_total_share | 5.354e-05 | [-3.511e-06, 0.0001194] | 14 | 36% |
| Baseline | Twin (Option B) run0 | n_goals_met | 0.1429 | [-0.1429, 0.4286] | 14 | 21% |
| Baseline | Twin (Option B) run0 | G1_worst_gap | -0.00128 | [-0.0492, 0.03229] | 14 | 50% |
| Baseline | Twin (Option B) run1 | kir_fill | 0.000753 | [-0.000572, 0.002697] | 14 | 43% |
| Baseline | Twin (Option B) run1 | ds_fill | 0.008939 | [0.005919, 0.01346] | 14 | 100% |
| Baseline | Twin (Option B) run1 | profit_per_day | 3.894e+04 | [1.926e+04, 6.802e+04] | 14 | 93% |
| Baseline | Twin (Option B) run1 | waste_total_share | 0.0002091 | [0.0001587, 0.0002578] | 14 | 0% |
| Baseline | Twin (Option B) run1 | n_goals_met | 0.2857 | [0, 0.5714] | 14 | 21% |
| Baseline | Twin (Option B) run1 | G1_worst_gap | 0.0678 | [0.05286, 0.08347] | 14 | 100% |
| Baseline | Twin (Option B) run2 | kir_fill | 0.0002872 | [-0.0009317, 0.00216] | 14 | 21% |
| Baseline | Twin (Option B) run2 | ds_fill | -0.0008775 | [-0.003688, 0.003157] | 14 | 14% |
| Baseline | Twin (Option B) run2 | profit_per_day | 2.857e+04 | [8,343, 5.895e+04] | 14 | 79% |
| Baseline | Twin (Option B) run2 | waste_total_share | 0.0002743 | [0.000223, 0.0003278] | 14 | 0% |
| Baseline | Twin (Option B) run2 | n_goals_met | 0.2143 | [0, 0.4286] | 14 | 21% |
| Baseline | Twin (Option B) run2 | G1_worst_gap | 0.0003315 | [-0.01631, 0.02361] | 14 | 14% |
| Baseline | Twin-MPC (v1) | kir_fill | 0.0006569 | [-0.0004724, 0.002183] | 14 | 57% |
| Baseline | Twin-MPC (v1) | ds_fill | 0.0009273 | [-0.000626, 0.00355] | 14 | 29% |
| Baseline | Twin-MPC (v1) | profit_per_day | -6,523 | [-1.885e+04, 1.39e+04] | 14 | 14% |
| Baseline | Twin-MPC (v1) | waste_total_share | 8.908e-05 | [-2.22e-06, 0.0001852] | 14 | 43% |
| Baseline | Twin-MPC (v1) | n_goals_met | 0.1429 | [-0.1429, 0.4286] | 14 | 21% |
| Baseline | Twin-MPC (v1) | G1_worst_gap | 0.003656 | [-0.002643, 0.01168] | 14 | 57% |

### Spread across independent PPO training runs (same test seeds)

RL results vary by training seed, so each agent was trained 3 times (training seeds 0-2) and every run is evaluated; the '[mean of N runs]' rows in the tables above average them per test seed.

| family | policy | ds_fill | profit_per_day | n_goals_met |
|---|---|---|---|---|
| Twin (B on A) | Twin (B on A) run0 | 98.35% | 59.61 | 6.71 |
| Twin (B on A) | Twin (B on A) run1 | 98.44% | 59.98 | 6.43 |
| Twin (B on A) | Twin (B on A) run2 | 98.48% | 59.90 | 6.50 |
| Twin (Option B) | Twin (Option B) run0 | 97.83% | 59.65 | 6.64 |
| Twin (Option B) | Twin (Option B) run1 | 98.01% | 60.14 | 6.79 |
| Twin (Option B) | Twin (Option B) run2 | 97.03% | 60.04 | 6.71 |

## Option B: PPO strategy agent, learning and goal-satisfaction curve

3 training run(s), 40,040 weekly steps in randomised twin worlds (seeds 10,000+). Last iterations (violation share per goal group and its dual multiplier):

| iteration | steps | profit_week | viol_G1 | viol_G2 | viol_G5 | viol_G6 | viol_G7 | viol_G8 | lambda_G1 | lambda_G2 | lambda_G5 | lambda_G6 | lambda_G7 | lambda_G8 | run | secs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 180 | 39820 | 3.93 cr | 0.323 | 0.0 | 0.084 | 0.218 | 0.1 | 0.164 | 0.147 | 0.0 | 7.233 | 20.0 | 10.691 | 0.145 | run0 | 9050.99 |
| 180 | 39820 | 4.09 cr | 0.259 | 0.0 | 0.064 | 0.359 | 0.091 | 0.105 | 0.017 | 0.0 | 7.087 | 20.0 | 10.927 | 0.009 | run1 | 9057.807 |
| 181 | 40040 | 3.92 cr | 0.161 | 0.003 | 0.007 | 0.591 | 0.036 | 0.041 | 0.0 | 0.0 | 7.061 | 20.0 | 10.9 | 0.0 | run1 | 9057.807 |
| 181 | 40040 | 3.88 cr | 0.175 | 0.0 | 0.009 | 0.223 | 0.059 | 0.023 | 0.0 | 0.0 | 7.211 | 20.0 | 10.709 | 0.0 | run0 | 9050.99 |
| 181 | 40040 | 4.00 cr | 0.23 | 0.0 | 0.032 | 0.109 | 0.086 | 0.1 | 0.0 | 0.0 | 7.352 | 20.0 | 10.245 | 0.0 | run2 | 9047.287 |

The agent's policy distilled into small decision trees: see `docs/AGENT_TREE.md`.

