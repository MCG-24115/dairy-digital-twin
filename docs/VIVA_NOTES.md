# Viva notes: course concept -> where it is in this project

One line per concept, with the file to open and the sentence to say.

| Course concept (lecture) | Where | Say this |
|---|---|---|
| Purposive hi-fidelity representation, bi-directional, need-based (6-8) | `dtwin/live/` | "It is built for one stakeholder, the Pune brand manager; it reads reality only through a daily feed and acts only through an approved plan; it re-plans every Sunday and at once when a severe situation appears." |
| Digital model / shadow / twin (6-8) | `controller.py` | "v1 was a model with a shadow-style weekly sync; v2 closes the loop: data in every day, decisions out through `Engine.set_action`." |
| Capability ladder (6-8) | cockpit | "Informative: the mirror; predictive: forecasts with bands; prescriptive: ranked plans with P(goal met); autonomous is a switch we keep off (human in control)." |
| Why the current state? (6-8) | `recognise.py` | "Every situation carries its evidence; a hidden local demand shift is found by CUSUM on the demand sensor's innovations, with no report stating it (check L6: detected within 14 days, no false alarms)." |
| Goal tree -> measures -> levers (16-19) | `goals.yaml`, `allocator.py`, engine levers | "22 goals as data; measures are the twin's own estimates; levers are per hub x channel x product: production request, rationing priority, second drop, van top-up, rented cold room, Mumbai diversion, Thursday rescue." |
| Goal = conditional expression over the twin's state, snapshot or window (16-19) | `goals.py` | "Each goal is evaluated over its window (7, 28 or 364 days) on the twin's estimates, and on the truth for V&V." |
| Decision-space exploration loop, downgrade if unmet (16-19) | `supervisor.py`, `verify.py` | "Find short measures, generate candidate plans, simulate each in the twin's own engine, choose by priority-weighted P(goals), then profit; if no plan reaches a goal, report the best achievable value, the binding limits from the LP duals, and a temporary target." |
| MDP <-> twin (16-19) | `agent.py` | "State = the twin's representation (specialist summaries, goal gaps); action = a strategy; transition = a week of twin simulation; reward = profit minus goal penalties; policy = the agent." |
| Goal -> reward function (18-19) | `agent.py` (dual update) | "Each goal group has a Lagrange multiplier that rises while the group is violated beyond its tolerance and falls when met, so the agent learns the goals, not only profit." |
| RL reduces cognitive burden; BO reduces computational burden (18-19) | `agent.py`, `allocator.py` | "The agent picks the strategy; the LP turns it into quantities in milliseconds; the verifier checks it. We did not use BO: the LP plus a handful of verified candidates is cheaper here." |
| "During training: simulation using DT; after training: actual system" (18-19) | `TwinWorldEnv` | "The agent trains in randomised twin worlds (seeds 10,000+) and is tested on the hidden-truth reality with real weather (seeds 34-47), never seen in training or tuning." |
| Multi-modelling, twin of twins (27-29) | `specialists.py` + engine + SFD | "Five small specialists, each owning one question, plus the actor engine as the verifier and the SFD as the v1 twin." |
| Stock-and-flow vs actor model, coarse vs fine (16-17) | `sfd.py`, `engine.py` | "The SFD is the city-level twin; the actor engine resolves shops; the SFD's two-product grouping is why v1 could not see paneer." |
| V&V (all) | `vv.py`, `vv_live.py` | "Counted checks only where they can fail; provenance, calibration and information rows are listed but not counted; P1 checks every table comes from one run." |

## Likely questions

* **Is the reality just your own model?** Yes, with hidden parameters and a structural difference (weekday pattern,
  hidden hub demand levels, real weather); there is no real POS data. The twin is tested on it, not fitted to it.
* **Why does G1 still fail?** The worst cells (dark-store and supermarket paneer) are limited by the partners' cold
  room and their own orders. The twin reports these limits from the LP duals and proposes a temporary target.
* **Does the agent learn the safety layer instead of the task?** We log how often the verifier overrides it (B on A,
  override rate in RESULTS.md and the cockpit).
* **Why not train on the SFD (6x cheaper)?** The SFD groups milk, paneer and butter; the levers we need are per
  product. The agent trains in the twin's own actor engine with randomised hidden parameters instead.
* **How do you know the twin is not cheating?** `feed.observe_day` is the only input; checks L1 (no hidden field) and
  L2 (changing hidden internals does not move the twin's inputs) are counted.
* **Which planner would you deploy?** Option A, with B on A as the next step. On fresh seeds 34-47 A gives the largest
  availability gain (dark-store fill +1.53 pts on all 14 seeds, worst G1 cell +12.2 pts) and +Rs 8,064/day. B alone
  earns more on average (+Rs 19,073/day) and meets the most goals, but one of its three training runs loses money,
  so we would not run it without the verifier.
* **Does the agent learn the safety layer instead of the task?** The verifier overrode it in 59 % of weeks (26 % to
  77 % depending on the training run); B on A ends up close to A. The agent's useful signal is in kirana fill and G6.
* **Is the result stable?** Option A on seeds 20-33 gave +1.52 pts / +Rs 7,365; on new seeds 34-47 +1.53 pts /
  +Rs 8,064. The v1 Twin-MPC loses money on both test sets.
* **The G6 penalty sat at its cap in training; did that break the agent?** No: on the test the agent met G6 in 98 % of
  seeds versus 71 % for A and Heat-aware. The cap shows G6 is hard in some randomised worlds (Bibwewadi's census share).
