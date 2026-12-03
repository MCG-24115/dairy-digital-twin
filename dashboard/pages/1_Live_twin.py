"""Live digital twin cockpit for the Pune brand manager.

Reality (hidden truth) runs on the left of every chart; the twin's mirror is drawn over it. The twin
reads only the daily reports, recognises the situation, checks candidate redistributions in its own
engine and recommends the plan with the best chance of meeting the goals. Inject events to see it
notice and react; fork to see the plan against doing nothing.

    streamlit run dashboard/app.py      (then open "Live twin" in the sidebar)
"""
from __future__ import annotations

import copy
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from dtwin.config import HUBS, PRODUCTS  # noqa: E402
from dtwin.live.controller import LiveTwin  # noqa: E402
from dtwin.metrics import BASE_DATE  # noqa: E402
from dtwin.realdata import forecast  # noqa: E402

st.set_page_config(page_title="Live digital twin", layout="wide", page_icon="🥛")
TRUE_C, EST_C = "#8c8c8c", "#2a9d8f"


@st.cache_resource(show_spinner="Warming up reality and the twin (one simulated year)...")
def warmed(seed: int, scenario: str, real_weather: bool, agent_path: str | None) -> LiveTwin:
    return LiveTwin(seed=seed, scenario=scenario, years=3, real_weather=real_weather, auto=False,
                    agent_path=agent_path).warm_up()


@st.cache_resource(show_spinner=False)
def _vendor():
    from dashboard.live.render import vendor_bundle
    return vendor_bundle()


def agent_files() -> dict:
    from dtwin import schema
    fs = sorted(schema.OUT.glob("agent_ppo_run*.zip"))
    return {f.stem.replace("agent_ppo_", "Agent "): str(f) for f in fs}


def day_label(t: int) -> str:
    return (BASE_DATE + pd.Timedelta(days=int(t) % 364)).strftime("%a %d %b") + f" (day {t})"


# ------------------------------------------------------------------ session
with st.sidebar:
    st.header("Session")
    seed = st.number_input("Seed (rehearse with a fixed one)", 0, 99, 3)
    scenario = st.selectbox("Scenario preset", ["Baseline", "S1 Flood", "S2 Hotter summer", "S3 Reefer crunch",
                                                "S4 Perfect storm", "S5 Hub failure"])
    real_weather = st.toggle("Real Pune weather (complete years)", value=True, disabled=scenario != "Baseline")
    auto = st.toggle("Auto-apply the twin's plans", value=False,
                     help="Off = the twin advises and you approve (human in control)")
    ags = agent_files()
    planner = st.radio("Planner", ["Option A: supervisor"] + (["B on A: agent proposes, verifier decides"] if ags else []),
                       help="B on A: the trained RL agent proposes a strategy; the supervisor's verifier checks it "
                            "with its own candidates and keeps it only if it is at least as good on the goals "
                            "(and within 2 % on profit)")
    agent_path = None
    if planner.startswith("B on A"):
        agent_path = ags[st.selectbox("Trained agent", list(ags))]
    if st.button("Start / reset", type="primary") or "L" not in st.session_state or             st.session_state.get("agent_path") != agent_path:
        st.session_state.L = copy.deepcopy(warmed(int(seed), scenario, bool(real_weather and scenario == "Baseline"),
                                                  agent_path))
        st.session_state.agent_path = agent_path
        st.session_state.fork = None
        st.session_state.playing = False
    L: LiveTwin = st.session_state.L
    L.sup.auto = auto
    st.caption(f"Reality: hidden parameters (demand +5 %, cautious shopkeepers, weaker wards). The twin knows "
               f"only the nominal values and the reports.")
    st.divider()
    st.subheader("Live weather sensor")
    fc = forecast()
    if len(fc):
        st.caption(f"Open-Meteo forecast for Pune, next {len(fc)} days (max {fc.tmax.max():.1f} C). In the "
                   f"simulation the twin uses the simulated week's forecast; this is the real feed it would read.")
        st.line_chart(fc.set_index("date")[["tmax", "tmin"]], height=140)

st.title("Live digital twin: Pune brand manager's cockpit")
st.caption(f"{day_label(L.e.t)} · mode: {'auto' if L.sup.auto else 'advise (you approve)'} · scenario {L.scenario} · "
           f"seed {L.seed}")

# ------------------------------------------------------------------ controls
c1, c2, c3, c4, c5, c6 = st.columns(6)
if c1.button("Step 1 day"):
    L.step(1)
if c2.button("Step 1 week"):
    L.step(7)
if c3.button("▶ Play / ⏸ Pause"):
    st.session_state.playing = not st.session_state.get("playing", False)
if c4.button("Ask the twin now"):
    with st.spinner("Checking candidate plans in the twin's engine..."):
        L.ask()
if c5.button("Fork (compare with doing nothing)"):
    st.session_state.fork = L.fork()
    st.session_state.fork.sup.auto = False
    st.session_state.fork.planning = False
    st.session_state.fork.log.append(dict(t=L.e.t, kind="info", text=f"day {L.e.t}: fork keeps the current plan"))
if c6.button("Drop fork"):
    st.session_state.fork = None

with st.expander("Change the world (the twin is NOT told)", expanded=False):
    e1, e2, e3, e4 = st.columns(4)
    if e1.button("Heat wave now (+4 C, 10 days)"):
        L.inject("heat", days=10, boost_c=4.0)
    if e1.button("Rival promotion (2 weeks)"):
        L.inject("promo", days=14, weeks=2)
    if e2.button("Flood: Mumbai road (7 days)"):
        L.inject("flood", days=7)
    if e2.button("Break 10 reefers"):
        L.inject("reefer_break", n=10)
    hub = e3.selectbox("Hub", HUBS, index=3)
    if e3.button("Fail this hub (14 days)"):
        L.inject("hub_failure", days=14, hub=HUBS.index(hub))
    shift = e4.select_slider("Hidden demand shift", options=[-15, -10, -5, 5, 10, 15], value=-10)
    if e4.button(f"Shift {hub} demand {shift:+d} % (secret)"):
        L.inject("demand_shift", days=1, hub=HUBS.index(hub), mult=1 + shift / 100)
    if e4.button("Milk collection -20 %"):
        L.inject("milk_shortfall", share=0.2)
    if st.session_state.fork is not None:
        st.caption("Events are injected into the main branch only; inject before forking to give both branches the "
                   "same world.")

fork = st.session_state.fork
if fork is not None and fork.e.t < L.e.t:
    fork.step(L.e.t - fork.e.t)

S = pd.DataFrame(L.series)
S = S[S.t >= 330] if len(S) else S
sup = L.sup

# ------------------------------------------------------------------ goals + situation + recommendation
g1, g2 = st.columns([1.15, 1])
with g1:
    st.subheader("Goals (numeric, on the twin's estimates)")
    stt = sup.status.copy()
    rec = sup.pending if sup.pending is not None else sup.recommendation
    if rec is not None and "table" in rec:
        best = rec["table"].set_index("plan").loc[rec["chosen"]]
        stt["P(met next week | plan)"] = [best.get(f"P[{g}]", np.nan) for g in stt.id]

    def fmt(r):
        if r.group == "G3":
            return f"Rs {r.value / 1e7:,.1f} cr"
        if r.group == "G8":
            return f"{r.value:+.2%}"
        return f"{r.value:.1%}"
    show = pd.DataFrame(dict(goal=stt.name, now=[fmt(r) for r in stt.itertuples()],
                             target=[f"{r.op} {r.target:+.0%}" if r.group == "G8" else
                                     (f"{r.op} {r.target:.0%}" if r.group != "G3" else "> 0") for r in stt.itertuples()],
                             status=np.where(stt.met, "✅", "❌"),
                             trend_7d=[("" if not np.isfinite(r.trend_7d) or r.group == "G3" else f"{r.trend_7d:+.1%}")
                                       for r in stt.itertuples()]))
    if "P(met next week | plan)" in stt:
        show["P(met next week)"] = [f"{v:.0%}" if np.isfinite(v) else "" for v in stt["P(met next week | plan)"]]
    st.dataframe(show, hide_index=True, width="stretch", height=420)
    with st.expander("Edit goal targets"):
        gid = st.selectbox("Goal", [g.id for g in sup.goals])
        g = next(x for x in sup.goals if x.id == gid)
        nt = st.number_input("Target", value=float(g.target), step=0.005, format="%.3f")
        if st.button("Set target"):
            from dtwin.live.goals import with_target
            sup.goals = with_target(sup.goals, gid, nt)
            sup.status = sup.book.evaluate(sup.goals)
            st.rerun()
with g2:
    st.subheader("Situation (why the current state?)")
    if not sup.situations:
        st.success("Nothing unusual: all signals within their normal range.")
    for s in sup.situations[:7]:
        icon = "🔴" if s["severity"] >= 0.8 else ("🟠" if s["severity"] >= 0.5 else "🟡")
        st.markdown(f"{icon} **{s['kind']}** {('· ' + ', '.join(s['hubs'])) if s['hubs'] and len(s['hubs']) < 5 else ''}"
                    f"  \n<small>{s['evidence']}</small>", unsafe_allow_html=True)
    st.subheader("Recommendation (how to get the goals back?)")
    if rec is None:
        st.info("No plan yet this session: step to Sunday night or press 'Ask the twin now'.")
    else:
        st.markdown(f"**{day_label(rec['t'])}** · " + " ".join(rec["explanation"][:1]))
        for line in rec["explanation"][1:]:
            st.markdown(f"- {line}")
        if rec["infeasible"]:
            st.warning("Not reachable within a week under any candidate plan:\n\n" + "\n".join(
                f"- **{i['name']}**: best achievable {i['best_achievable']:.1%} vs {i['target']:.0%}. "
                f"Limits: {', '.join(i['limits'][:3]) or 'n/a'}. "
                + (f"Proposed temporary target {i['proposed_target']:.1%}." if not i['escalate'] else
                   "Below the floor: escalate (supply or partner capacity needed).") for i in rec["infeasible"]))
        if sup.pending is not None and st.button("✅ Approve and apply this plan", type="primary"):
            L.apply()
            st.rerun()
        with st.expander("All candidate plans (checked in the twin's engine)"):
            tb = rec["table"].copy()
            cols = ["plan", "goal_score", "profit_per_day"] + [c for c in tb.columns if c.startswith("P[")]
            st.dataframe(tb[cols].style.format({c: "{:.0%}" for c in cols if c.startswith("P[") or c == "goal_score"}
                                               | {"profit_per_day": "{:,.0f}"}), hide_index=True)

# ------------------------------------------------------------------ B on A: agent vs supervisor
if sup.agent is not None:
    st.subheader("B on A: the agent's proposal vs the supervisor")
    ov = pd.DataFrame(sup.overrides)
    if not len(ov):
        st.info("The agent proposes at the next weekly plan (or press 'Ask the twin now').")
    else:
        last = ov.iloc[-1]
        a1, a2, a3, a4 = st.columns(4)
        a1.metric("Verdict on the last proposal", "overridden" if last.overridden else "agent's plan kept")
        a2.metric("Agent: P(goals) score / profit", f"{last.agent_score:.0%}", f"Rs {last.agent_profit / 1e5:,.1f} lakh/day")
        a3.metric(f"Supervisor's best ({last.best_other})", f"{last.other_score:.0%}",
                  f"Rs {last.other_profit / 1e5:,.1f} lakh/day")
        a4.metric("Override rate (this session)", f"{ov.overridden.mean():.0%}", f"{len(ov)} proposals",
                  delta_color="off")
        st.caption(f"Agent's strategy: {last.strategy}. If the supervisor overrides often, the agent is learning the "
                   f"safety layer rather than the task (see docs/TWIN_V2.md).")

# ------------------------------------------------------------------ the city view of reality (Live city viewer)
with st.expander("City view of reality, with the twin's diagnosis (Live city viewer)", expanded=False):
    st.caption("The same deck.gl viewer as the Live city tab, fed from this session's reality run; the Diagnosis "
               "pane in its side panel shows what the twin saw and planned each day. Rendering takes a few seconds.")
    if st.button("Render the city view up to today"):
        from dashboard.live.render import render_live
        with st.spinner("Encoding the run for the viewer..."):
            st.session_state.city_pl = L.mirror_payload()
    if st.session_state.get("city_pl") is not None:
        from dashboard.live.render import render_live
        render_live(st.session_state.city_pl, height=860, vendor=_vendor())

# ------------------------------------------------------------------ the mirror
st.subheader("Mirror: reality (grey) and the twin's estimate (teal)")
if len(S):
    fig = make_subplots(rows=2, cols=2, subplot_titles=("Kirana fill (daily)", "Dark-store fill (daily)",
                                                        "Kirana demand level per hub (vs plan)",
                                                        "Loyal kirana households"), vertical_spacing=0.14)
    for c, (r, k) in (("kir", (1, 1)), ("ds", (1, 2))):
        fig.add_trace(go.Scatter(x=S.t, y=S[f"true_fill_{c}"], name="reality", line=dict(color=TRUE_C),
                                 showlegend=c == "kir"), row=r, col=k)
        fig.add_trace(go.Scatter(x=S.t, y=S[f"est_fill_{c}"], name="twin", line=dict(color=EST_C, dash="dot"),
                                 showlegend=c == "kir"), row=r, col=k)
    for i, hname in enumerate(HUBS):
        col = ["#4c78a8", "#f58518", "#54a24b", "#e45756", "#72b7b2"][i]
        fig.add_trace(go.Scatter(x=S.t, y=S[f"est_level_{hname}"], name=hname, line=dict(color=col),
                                 legendgroup=hname), row=2, col=1)
    fig.add_trace(go.Scatter(x=S.t, y=S.true_loyal, name="reality", line=dict(color=TRUE_C), showlegend=False),
                  row=2, col=2)
    fig.add_trace(go.Scatter(x=S.t, y=S.est_loyal, name="twin", line=dict(color=EST_C, dash="dot"), showlegend=False),
                  row=2, col=2)
    for r in L.log:
        if r["kind"] == "event" and r["t"] >= S.t.min():
            for rr, cc in ((1, 1), (1, 2), (2, 1), (2, 2)):
                fig.add_vline(x=r["t"], line=dict(color="#e4572e", dash="dash", width=1), row=rr, col=cc)
    heat = S[S.heat == 1]
    if len(heat):
        fig.add_trace(go.Scatter(x=heat.t, y=[1.0] * len(heat), mode="markers", marker=dict(color="#e4572e", size=4),
                                 name="heat day"), row=1, col=1)
    fig.update_layout(height=560, margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.08))
    st.plotly_chart(fig, width="stretch")
    st.caption("Red dashed lines: injected events. The hub demand level is inferred from censoring-corrected sales "
               "(no report states it); after a hidden shift watch the line move and the CUSUM alarm fire.")

if fork is not None:
    st.subheader("Fork: the twin's plans vs keeping the plan from the fork point")
    F = pd.DataFrame(fork.series)
    M = pd.DataFrame(L.series)
    common = M.merge(F, on="t", suffixes=("", "_fork"))
    common = common[common.t >= [r for r in fork.log if r["kind"] == "info"][-1]["t"]]
    if len(common):
        f2 = go.Figure()
        f2.add_trace(go.Scatter(x=common.t, y=common.true_fill_kir.rolling(7, 1).mean(), name="with the twin"))
        f2.add_trace(go.Scatter(x=common.t, y=common.true_fill_kir_fork.rolling(7, 1).mean(), name="fork (as is)"))
        f2.update_layout(height=280, title="True kirana fill, 7-day mean", margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(f2, width="stretch")
        prof = (L.e.log["revenue"] - L.e.log["cost"])[common.t.min():L.e.t].sum() - \
            (fork.e.log["revenue"] - fork.e.log["cost"])[common.t.min():fork.e.t].sum()
        st.metric("Profit difference since the fork (twin - as is)", f"Rs {prof / 1e5:,.1f} lakh")

with st.expander("Event and decision log", expanded=True):
    for r in reversed(L.log[-25:]):
        st.markdown(f"- {r['text']}")

# ------------------------------------------------------------------ play loop
if st.session_state.get("playing"):
    @st.fragment(run_every=1.2)
    def _tick():
        st.session_state.L.step(1)
        st.rerun()
    _tick()
