"""Tests of the v2 live twin: data, levers, feed boundary, specialists, allocator, goals, recogniser."""
import numpy as np
import pandas as pd
import pytest

from dtwin.config import Params, real_params
from dtwin.engine import Engine, waterfill
from dtwin.live import allocator
from dtwin.live.feed import observe_day
from dtwin.live.goals import GoalBook, load_goals
from dtwin.live.supervisor import Supervisor
from dtwin.policies import Fixed, HeatAware


def test_weather_years_are_complete():
    from dtwin.experiments import complete_weather_years, real_weather_feed, weather_years
    ys = complete_weather_years()
    assert len(ys) >= 6 and 2022 in ys                       # 2022 was the 70-day year in the old source
    for s in range(10):
        a, b = weather_years(s)
        assert b == a + 1 and a in ys and b in ys
        assert len(real_weather_feed((a, b))) == 2 * 364
    with pytest.raises(ValueError):
        real_weather_feed((2025, 2026))                       # incomplete model year: refused, never imputed


def test_waterfill_pro_rata_and_priority():
    req = np.array([[100.0, 10], [100.0, 10], [50.0, 10]])
    g = waterfill(req, np.array([150.0, 40.0]), np.ones_like(req))
    assert np.allclose(g.sum(0), [150, 30]) and np.allclose(g[:, 0], [60, 60, 30], atol=1e-6)
    g2 = waterfill(req, np.array([150.0, 40.0]), np.array([[3.0, 1], [1, 1], [1, 1]]))
    assert g2[0, 0] > g[0, 0] and np.isclose(g2[:, 0].sum(), 150)


def test_levers_keep_mass_balance_and_act():
    p = real_params().with_(milk_base=60_000.0)
    lev = dict(forecast=1, margin=0.08, kfirst=0, second=0, divert=1, plan_mult=np.array([1.1, 1.2, 1.3, 0.9]),
               chan_w=np.array([[1.0] * 4, [1, 0.5, 1, 1], [0.6] * 4, [0.3] * 4]), hub_w=np.ones((5, 4)),
               push=np.full(5, 0.1), second_hubs=np.array([1, 0, 1, 0, 1.0]), divert_share=0.15, ds_room_mult=1.5)
    e = Engine(params=p, seed=2, years=1, warmup_years=0, policy=Fixed(lev))
    for _ in range(40):
        e.day()
    assert e.max_residual < 1e-6 and e.min_stock >= -1e-9
    assert np.allclose(e.second_drop_hubs(), [1, 0, 1, 0, 1]) or e.thursday


def test_inject_events():
    e = Engine(seed=0, years=1, warmup_years=0)
    for _ in range(10):
        e.day()
    tm = np.array(e.week_tmax)
    e.inject("heat", days=10, boost_c=4.0)
    assert e.heat == 1 and e.week_tmax[e.t % 7] == pytest.approx(tm[e.t % 7] + 4)
    e.inject("demand_shift", hub=2, mult=0.9)
    assert e.hub_dmult[2] == pytest.approx(0.9)
    w = e.working
    e.inject("reefer_break", n=5)
    assert e.working == w - 5
    e.inject("hub_failure", days=3, hub=1)
    e.day()
    assert e.hub_failed[1] == 1.0


def test_feed_never_reads_hidden_state():
    p = real_params()
    sup = Supervisor(p, verify=False)
    e = Engine(params=p, seed=1, years=1, warmup_years=0, policy=HeatAware())
    for _ in range(35):
        e.day()
        sup.observe(observe_day(e))
    O = sup.last_O
    for k in O:
        assert not any(w in k for w in ("dem", "lost", "loyal", "caution", "dmult")), k
    a = sup.inputs(O)
    e.k[:] = 2.2
    e.loyal[:] *= 0.3
    e.hub_dmult[:] = 1.4
    b = sup.inputs(O)
    for c in a["mu"]:
        assert np.array_equal(a["mu"][c], b["mu"][c])


def test_allocator_respects_supply_and_reports_limits():
    p = real_params()
    sup = Supervisor(p, verify=False)
    e = Engine(params=p, seed=3, years=1, warmup_years=0, policy=HeatAware())
    for _ in range(35):
        e.day()
        sup.observe(observe_day(e))
    inp = sup.inputs(sup.last_O)
    inp["milk"] *= 0.6                                         # a milk shortage ...
    inp["powder_l"] = 0.0                                      # ... with the powder stock used up
    sol = allocator.solve(inp, sup.goals, p)
    assert sol["ok"]
    mpu = p.arr("milk_per_unit")
    assert (sol["y"] * mpu).sum() <= inp["milk"] + inp["powder_l"] + 1e-6
    for k in range(4):
        idx = [i for i, c in enumerate(allocator.CELLS) if c[2] == k]
        assert sol["x"][idx].sum() <= sol["y"][k] + inp["plant"][k] / 7 + 1e-6
    assert any(b["limit"] == "milk" for b in sol["binding"])   # it says milk is the binding limit
    a = allocator.to_action(sol, inp, p)
    assert a["chan_w"].shape == (4, 4) and a["hub_w"].shape == (5, 4)


def test_goals_load_and_evaluate():
    goals = load_goals()
    assert {g.group for g in goals} >= {"G1", "G2", "G3", "G5", "G7", "G8"}
    b = GoalBook()
    for t in range(30):
        z = np.ones(4)
        b.add(t, dict(kir=z * 90, ds=z * 80, mt=z * 99, mum=z * 95), dict(kir=z * 100, ds=z * 100, mt=z * 100, mum=z * 100),
              waste=z, production=z * 100, loyal=1000 - t, cash=1.0)
    st = b.evaluate(goals).set_index("id")
    assert st.loc["G1-kir-milk", "value"] == pytest.approx(0.9) and not st.loc["G1-kir-milk", "met"]
    assert st.loc["G1-mt-milk", "met"] and st.loc["G7", "met"]


def test_supervisor_recommends_and_explains():
    from dtwin.live.controller import LiveTwin
    L = LiveTwin(seed=5, years=1, auto=False, rollouts=2)
    L.planning = False
    L.step(55)
    L.planning = True
    rec = L.ask()
    assert rec["chosen"] in rec["table"].plan.values and len(rec["explanation"]) >= 1
    assert L.sup.pending is not None
    L.apply()
    assert L.sup.pending is None and "plan_mult" in L.e.action


def test_live_city_viewer_from_a_partial_mirror_run():
    """The Live city hook on a run stopped at 'today' (the live mirror case), with v2 levers and events."""
    from dashboard.live.payload import from_engine
    from dashboard.live.render import build_html
    e = Engine(seed=3, years=2, log_live=True)
    for _ in range(364 + 20):
        e.day()
    e.inject("heat", days=5)
    for _ in range(5):
        e.day()
    pl = from_engine(e, label="Mirror")
    assert pl["meta"]["days"] == 25 and pl["runs"][0]["n_days"] == 25


def test_log_live_changes_nothing_with_v2_levers():
    """Rule 1 of the Live city handoff on the v2 engine: recording never changes the model."""
    lev = dict(forecast=1, margin=0.08, kfirst=0, second=0, divert=1, plan_mult=np.array([1.1, 1.2, 1.3, 0.9]),
               chan_w=np.ones((4, 4)), hub_w=np.ones((5, 4)), push=np.full(5, 0.1),
               second_hubs=np.array([1, 0, 1, 0, 1.0]), divert_share=0.15, ds_room_mult=np.full((5, 4), 1.3))
    a = Engine(seed=4, years=1, warmup_years=0, policy=Fixed(lev)).run()
    b = Engine(seed=4, years=1, warmup_years=0, policy=Fixed(lev), log_live=True).run()
    assert a.city_frame().equals(b.city_frame()) and a.hub_frame().equals(b.hub_frame())


def test_b_on_a_gate_logs_and_keeps_a_safe_plan(tmp_path):
    """B on A: the agent's plan is verified with A's candidates and overridden when it is worse."""
    from stable_baselines3 import PPO
    from dtwin.live.agent import TwinWorldEnv
    from dtwin.live.controller import LiveTwin
    path = tmp_path / "agent.zip"
    PPO("MlpPolicy", TwinWorldEnv(), n_steps=44, device="cpu").save(str(path))
    L = LiveTwin(seed=5, years=1, auto=True, rollouts=2, agent_path=str(path), log_live=False)
    L.planning = False
    L.step(55)
    L.planning = True
    rec = L.ask()
    assert "Agent (B) plan" in set(rec["table"].plan)
    ov = L.sup.overrides[-1]
    t = rec["table"].set_index("plan")
    if ov["overridden"]:
        assert rec["chosen"] != "Agent (B) plan"
    else:
        assert rec["chosen"] == "Agent (B) plan"
