# 5-minute demo script

Prepare: `streamlit run dashboard/app.py`, open **Live twin** in the sidebar. Seed **3**, scenario Baseline, real
weather on, auto-apply **off**. Press **Start / reset** once before the audience arrives (warm-up is cached).

1. **The mirror (30 s).** Step 1 week. Point at the four charts: grey = reality, teal = the twin's estimate from the
   feed. "The twin never reads reality's internals; it estimates demand, households and caution from reports."
2. **Goals as numbers (30 s).** The goals table: value, target, status, 7-day trend, P(met next week). "Dark-store
   paneer is off track; the twin says why on the right."
3. **The secret event (90 s).** Open *Change the world*, pick H4, shift -10 %, press the secret button. Step 1 week.
   The H4 demand line falls and a *Local demand shift* situation appears with its evidence (CUSUM alarm day).
   "No report said this; the twin inferred it from censoring-corrected sales."
4. **The plan (60 s).** Press *Fork*, then *Ask the twin now*. Read the explanation: production request, second drops,
   room, top-ups; open *All candidate plans* (P(goal met) per plan). Point at *Not reachable this week*: best achievable
   value, binding limits, proposed temporary target. Press *Approve*.
5. **With vs without (45 s).** Step 2 weeks. The fork chart shows true kirana fill with the twin vs as-is, and the
   profit difference.
6. **The city (30 s).** Open *City view of reality*, render, press Space: vans, cuts, spill, Mumbai corridor; open the
   **Diagnosis** tab in the viewer's side panel: the twin's situation and plan for the day on the clock.
7. **B on A (30 s, optional).** Planner = *B on A*, pick an agent run, Start. After the next plan, the panel shows the
   agent's strategy, the supervisor's best alternative, the verdict and the override rate.

Close: "Live is one seed; the rigorous comparison is in RESULTS.md: 14 fresh test seeds on real weather."

Fallbacks: *Start / reset* restores the cached warm-up; the Live city tab works on the stored runs without the cockpit.
