# Dairy digital twin v2: a live twin for the Pune brand manager

v1 was an offline model with a prescriptive experiment attached: a batch pipeline wrote parquet files and
a dashboard replayed them. v2 is a twin in the course's sense (lectures 6-8, 16-19): **a purposive,
right-fidelity representation of the system, synced from data on a need basis, that answers "why is
the system in this state?", "how do I nudge it back to my goals?" and "is a better state possible?",
and sends its decisions back to the system.**

All numbers in this document are in `docs/RESULTS.md`, generated from the outputs of one stamped run.

## 1. Course concepts and where they live in the code

| Course concept | v2 implementation | File |
|---|---|---|
| Purposive: one stakeholder, numeric goals | Pune brand manager; 21 goals as data (G1 per product x channel, G2 waste caps, G3 cash, G5 no collapse, G7 Mumbai, G8 loyalty), editable live | `dtwin/live/goals.yaml`, `goals.py` |
| Goal = conditional expression over twin state (snapshot / window) | each goal is evaluated over a rolling window on the twin's **own estimates** every day (and on the hidden truth for V&V) | `goals.py` |
| Sensor (data in) | the daily feed: measured / reported (noise, 65-85 % shop coverage, gaps) / hidden (never sent) | `dtwin/live/feed.py` |
| Digital model -> shadow -> twin | the twin re-syncs every day from the feed; it acts through the actuator (`Engine.set_action`); events in reality reach it only through data | `controller.py` |
| Need-based sync | daily, plus an immediate re-plan when a severe new situation is recognised (alarm) | `supervisor.needs_plan` |
| "Why the current state?" | situation recogniser: measured events + specialist signals + CUSUM on demand innovations (finds hidden local shifts) | `recognise.py` |
| Goal tree -> measures -> levers | levers per hub x channel x product: production request (S&OP), channel and hub priority when short, second drop per hub, van top-up, rented dark-store room per hub x product, Mumbai diversion | `engine.py` (levers), `allocator.py` |
| Decision-space exploration loop (find short measures, candidate levers, simulate, repeat, downgrade) | Option A: LP candidates at three risk appetites + as-is + the rule, each checked by Monte Carlo in the twin's own engine; infeasible goals get the best achievable value, the binding limits (LP duals) and a downgrade proposal | `supervisor.py`, `verify.py` |
| MDP <-> twin (state, action, transition, reward, policy) | Option B: PPO; state = specialist summaries + goal gaps; action = strategy; transition = a week of twin simulation; reward = profit - dual-updated goal penalties | `agent.py` |
| "Train in the twin, run on reality" | the agent trains in randomised twin worlds (seeds 10,000+), is tested on the hidden-truth reality with real weather (seeds 0-13) | `agent.py`, `evaluate.py` |
| Multi-modelling, twin of twins (lectures 27-29) | five small specialists, each owning one question, plus the actor engine and the SFD as co-simulated models | `specialists.py`, `allocator.py`, `verify.py`, `sfd.py` |
| Capability ladder | informative (mirror), predictive (forecasts with bands), prescriptive (ranked plans with P(goal met)), human in control (advise mode) | cockpit |

## 2. The manager's loop (what happens every day)

```
06:00  feed arrives (yesterday's sales, stock by age, stock-outs, orders, deliveries, milk, fleet, outages, forecast)
       -> M1 demand sensor (censoring-corrected, per hub x channel x product)   M2 supply   M3 risk   M4 retail + loyalty
       -> goals evaluated on the twin's estimates (numeric, with 7-day trend)
       -> situations recognised (with evidence)
Sunday night, or at once on a severe new situation:
       -> M5 allocator: redistribution LP (goals as soft constraints, duals = binding limits)
       -> candidates checked in the twin's own engine (4 rollouts x 7 days, common random numbers)
       -> recommendation: chosen plan, P(goal met) per goal, expected profit, explanation, infeasible goals + downgrade
       -> advise mode: the manager approves; auto mode: sent to the actuator
```

## 3. The specialists (small, fast, each answering one question)

| Model | Question | Method | Learns from |
|---|---|---|---|
| M1 DemandSensor | what is true demand, per hub x channel x product, and next week's band? | local-level Kalman filter on log(sales / (1 - kappa x stock-out share) / known drivers); kappa = 0.22 kirana, 0.20 dark store, fitted on simulated truth | shop reports, partner feeds, weather, calendar |
| M2 SupplyModel | how much milk this week? | EWMA of intake vs the seasonal x heat norm, recovering with the collection time | plant intake |
| M3 RiskModel | which wards cut power, which hubs run late, how fast reefers fail? | Beta posteriors per ward and regime (learns ward weakness), late-van and failure rates | MSEDCL notifications, route sheets, fleet |
| M4 RetailModel | are shopkeepers padding orders? how many loyal households are left? | order/sales inflation index; expected household flows on estimated lost sales | orders, sales |
| M5 Allocator | what redistribution meets the goals at least cost, and what blocks it? | stochastic LP (newsvendor tangents), HiGHS, about 10 ms | M1-M4 |

The verifier is the twin's own actor engine with nominal parameters, rebuilt every plan from the feed
and the specialists' estimates (never from reality's hidden state; test `test_feed_never_reads_hidden_state`
and V&V check L2).

## 4. Realism changes in v2 (from the EDA, `docs/EDA.md`)

* Weather: Open-Meteo 2017-2025 (complete) replaces the WWO grid (ended 11 Mar 2022; v1 replayed the missing 2022
  summer as "no heat"). Only complete years are replayed.
* Temperature: daily tmax from the data climatology with the data's AR(1) persistence (0.77); demand responds
  continuously (curd x1.6 at 39 C); a heat week (>= 3 days >= 38 C) drives logistics stress only.
* Festivals: dated (Sankranti, Gudi Padwa, Ganeshotsav, Diwali; they move every year) and public.
* Market: the brand starts with 20 % of kirana households (the rest is rivals and loose milk), consistent with
  its ~21 % volume share of Pune's 18-20 lakh L/day.
* Outages: normal-day frequency and duration from MSEDCL (0.057/day, ~44 min); heat-day outages stay [assumed].
* Weekday demand pattern; the 1:10 scale's Poisson already implies negative-binomial shop-day dispersion
  (shape about 6.7 for a 60-pack/day kirana), so no extra noise is added (swept in the sensitivity).

## 5. How to run

```bash
pip install -r requirements.txt
python run_all.py                  # everything, stamped with one run id; reports regenerated at the end
streamlit run dashboard/app.py     # then "Live twin" in the sidebar
pytest -q
```

The 5-minute demo: Start (seed 3, real weather) -> Step 1 week -> "Shift H4 demand -10 % (secret)" -> Step 1
week (the twin's H4 demand level falls and the CUSUM alarm fires; no report states the shift) -> Fork ->
"Ask the twin now" -> Approve -> Step 2 weeks and compare the branches -> "Heat wave now" and watch the
situation list, the second-drop and room decisions, and the goals.

## 6. Honest limits

* There is no real POS or ERP data from a Pune dairy. Reality is the team's actor engine with hidden parameters and
  a structural difference the twin does not have (weekday pattern, hidden hub demand levels); the twin is not an
  identical copy, but it is not tested against real operations either.
* Summer outages, switching rates, rented-room costs and several logistics numbers remain [assumed]; all are in
  the calibration register and swept.
* Census 2011 is old and its ward sum is 5.2 % above the PMC total (not reconciled); PCMC is out of scope.
* G1 (every product in every channel) is still not met in any run: the binding limits the allocator reports are
  dark-store cold room and the partners' own orders (supermarkets and dark stores order for themselves). The twin
  reports this as infeasible within a week and proposes a temporary target; it does not hide it.
* Option B was trained three times (training seeds 0, 1, 2; 40,040 weekly steps each, run in parallel). The runs
  differ a lot on the test (profit vs Heat-aware: run0 -Rs 10,284/day, run1 +Rs 38,938, run2 +Rs 28,565), so the
  table reports the mean of the three runs; its profit interval includes zero. RL results depend on the training seed.
* G6 (no ward carries more than 20 % of kirana waste, year to date, judged after 90 days) is in `goals.yaml` and the
  feed. It is structurally tight: Bibwewadi alone sits near 20 % because of the 2011 census household split. During
  training its Lagrange multiplier stayed at the cap (20); on the test, however, the agent met G6 in 98 % of seeds,
  Option A in 71 % (same as Heat-aware).
* B on A: the verifier overrode the agent's plan in 59 % of weeks (run1 26 %, run0 77 %, run2 74 %). The combination
  is safer on availability than B alone but gives up most of B's extra profit; it does not beat A.
* Test hygiene: Option A was revised three times after closed-loop results on seeds 0-13, and its final form was
  checked on seeds 20-33. The headline numbers come from fresh seeds 34-47 that played no part in building A or
  training B.
* Run note: `run_all.py --skip-agent` (run 20261130-062619) ran steps 1-8; its process was killed during the scenario
  step by a session teardown. The remaining steps (Live city rebuild, V&V, reports) were finished with the same run id
  and config hash, so the provenance check still holds. The disruption scenarios (S1-S5) were not rerun with the
  final three agents for lack of time; `run_all.py` still contains that step.
* V&V: 46 of 49 counted checks pass. Misses: C1 (SFD vs engine dark-store fill differs by 1.95 points, limit 1),
  T4 (calibration recovers a demand level of 1.102 against the hidden 1.05, limit 3 %), and P1 (two static map
  tables, dark-store and supermarket locations, carry the Live city build's run id instead of the main run's).
  Live city: 24/24 runs rebuild identically with conservation checks passing, and 26/26 acceptance checks pass.

## 7. Headline result (fresh test seeds 34-47, hidden-truth reality, real weather, paired vs Heat-aware)

Differences vs Heat-aware, 95 % paired interval in brackets, then the share of the 14 seeds where the planner beat it.
B and B on A are the mean over the three training runs.

| | Option A (supervisor) | Option B (PPO, 3 runs) | B on A (3 runs) | Twin-MPC v1 |
|---|---|---|---|---|
| Dark-store fill | **+1.53 pts** [1.47, 1.60], 100 % | +0.51 pts [0.21, 0.94], 100 % | +1.31 pts [1.24, 1.41], 100 % | +0.09 pts |
| Kirana fill | +0.18 pts [0.15, 0.21], 100 % | **+0.50 pts** [0.29, 0.75], 93 % | +0.27 pts [0.20, 0.35], 100 % | +0.07 pts |
| Worst G1 cell (gap to target) | **+12.2 pts** [8.8, 14.9], 93 % | +2.2 pts [0.6, 3.6], 86 % | +7.1 pts [2.3, 10.3], 86 % | +0.4 pts |
| Profit per day | +Rs 8,064 [3,232, 12,089], 86 % | **+Rs 19,073** [-969, 48,954], 64 % | +Rs 7,811 [3,362, 13,157], 71 % | -Rs 6,523 |
| Goals met (of 8) | 0.00 | **+0.21** [0.00, 0.45] | +0.05 | +0.14 |
| G6 fair waste met | 71 % of seeds | **98 %** | 76 % | 86 % |
| Verifier overrides | - | - | 59 % of weeks | - |

Habit (the brand's current practice) is worse than Heat-aware on every measure (-Rs 63,432/day).

* **Option A** is the availability planner: the largest gain in dark-store fill and in the worst G1 cell, with a
  positive profit gain on 12 of 14 seeds. It repeats the earlier fresh-seed test (seeds 20-33: +1.52 pts,
  +Rs 7,365/day), so the result is stable across test sets.
* **Option B** is the profit and goal-count planner: the best kirana fill, the most goals met and G6 nearly always
  met, but its profit gain depends on the training run (one of three runs loses money).
* **B on A** sits between them: the verifier blocks most of the agent's plans, so it is close to A on availability
  and profit. Keeping the agent under the verifier costs B's upside; that is the price of the safety gate.
* **v1's Twin-MPC** still loses money against the simple rule, so the gain comes from the v2 design, not the seeds.
* G1 (every product in every channel at target) is still met in no run: the worst cells are dark-store and
  supermarket paneer, limited by partner cold room and the partners' own orders, which the twin reports as binding
  limits.

Disruption scenarios (S1-S5) with the final agents: not run in this submission (time); the step is in `run_all.py`
(`8b`) and writes `twin_v2_scen_outcomes` / `twin_v2_scen_paired`.
