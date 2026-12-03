"""pytest -q   (about a minute)"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dtwin import schema  # noqa: E402
from dtwin.config import ACTIONS, Params  # noqa: E402
from dtwin.engine import Engine, Scenario, take_oldest, take_youngest  # noqa: E402
from dtwin.policies import N_STATES, HeatAware, state_index  # noqa: E402
from dtwin.sfd import run_sfd  # noqa: E402
from dtwin.twin import simulate_action, sync_sfd  # noqa: E402


@pytest.fixture(scope="module")
def year_run():
    return Engine(seed=11, years=1, warmup_years=0).run()


def test_sfd_port_matches_pysd():
    ref = schema.OUT / "pysd_baseline.csv"
    if not ref.exists():
        pytest.skip("run run_all.py once (needs PySD) to create outputs/pysd_baseline.csv")
    r = pd.read_csv(ref, index_col=0)
    d = run_sfd(pysd_init_quirk=True)
    for c in d.columns:
        b = r[c].values.astype(float)
        assert np.abs(d[c].values - b).max() <= 1e-6 * max(1.0, np.abs(b).max()), c


def test_fifo_helpers():
    S = np.array([[5.0, 3.0, 2.0]])
    assert np.allclose(take_oldest(S, np.array([4.0])), [[0, 2, 2]])
    assert np.allclose(take_youngest(S, np.array([6.0])), [[5, 1, 0]])


def test_conservation_households_sales(year_run):
    e = year_run
    assert e.max_residual < 1e-6
    h = e.hub_frame()
    tot = (h.loyal + h.migrant + h.rival).groupby(h.day).sum()
    assert np.allclose(tot, e.p.households_kirana / e.p.brand_share)
    c = e.city_frame()
    for ch in ("kir", "ds", "mt", "mum"):
        assert (c[f"{ch}_sold"] <= c[f"{ch}_dem"] + 1e-9).all()
    assert e.kst.min() >= -1e-9 and e.plant.min() >= -1e-9


def test_scale_matches_pdf(year_run):
    c = year_run.city_frame()
    assert abs((c.kir_dem + c.ds_dem + c.mt_dem).mean() / 80475 - 1) < 0.05
    assert abs(c.mum_dem.mean() / 70400 - 1) < 0.05


def test_hub_failure_delivers_nothing():
    e = Engine(scenario=Scenario("x", hub_failure=(2, 20, 10)), seed=0, years=1, warmup_years=0).run()
    h = e.hub_frame()
    assert h[(h.hub == "H3") & h.day.between(21, 29)].kir_deliv.sum() == 0
    assert h[(h.hub != "H3") & h.day.between(21, 29)].kir_deliv.sum() > 0


def test_common_random_numbers():
    a = Engine(seed=5, years=1, warmup_years=0).run().city_frame()
    b = Engine(seed=5, years=1, warmup_years=0, policy=HeatAware()).run().city_frame()
    assert (a.heat.values == b.heat.values).all() and np.allclose(a.milk, b.milk)


def test_decision_space_and_examples():
    assert len(ACTIONS) == 96 and N_STATES == 144
    assert max(0, math.ceil(1.2 * 100 * 1 + math.sqrt(100)) - 20) == 110
    assert abs(1 - (1 - 0.35) ** 3 - 0.725) < 1e-3
    obs = dict(heat=1, fest=1, stress=1, season=2, fill_band=2, highway_cut=1)
    assert state_index(obs) == N_STATES - 1


def test_twin_sync_predicts_next_week():
    e = Engine(seed=2, years=1, warmup_years=0)
    for _ in range(14 * 7):
        e.day()
    _, pred = simulate_action(e, dict(forecast=0, margin=0.05, kfirst=0, second=0, divert=0), horizon=7)
    for _ in range(7):
        e.day()
    obs = e.city_frame().kir_sold.values[98:105]
    assert np.mean(np.abs(pred.kir_sales.values / obs - 1)) < 0.08


# ------------------------------------------------------------------ regressions from the code review / audit
def test_mumbai_expired_arrivals_not_sold():
    from dtwin.config import MILK
    e = Engine(seed=0, years=1, warmup_years=0)
    for _ in range(10):
        e.day()
    e.mum[:] = 0.0
    e.arriving[:] = 0.0
    e.arriving[MILK, int(e.SL[MILK])] = 100.0          # 100 milk units already past shelf life
    t = e.t
    e.day()
    assert e.log["mum_sold_p"][t, MILK] == 0
    assert abs(e.log["mum_transit_waste_p"][t, MILK] - 100) < 1e-9
    assert e.max_residual < 1e-6


def test_dark_store_dawn_stock_sees_the_outage():
    p = Params().with_(p_cut_normal=1.0, p_cut_heat=1.0, cut_hours_normal=(8.0, 8.0), cut_hours_heat=(8.0, 8.0),
                       ds_backup_hours=0.0)
    e = Engine(params=p, seed=0, years=1, warmup_years=0)
    for _ in range(10):
        e.day()
    e.dsst[:] = 0.0
    t = e.t
    e.day()
    assert e.log["ds_sour_p"][t].sum() > 0


def test_butter_tail_survives_long_outage():
    from dtwin.engine import shift_ages
    S = np.zeros((1, 4, 16))
    S[0, 3, 15] = 100.0
    out = shift_ages(S, np.array([[0, 0, 0, 10]]), np.array([False, False, False, True]))
    assert abs(out[0, 3].sum() - 100) < 1e-9
    S[0, 0, 15] = 5.0                                   # a short-life product past the last bin does vanish
    assert shift_ages(S, np.array([[1, 0, 0, 0]]), np.array([False, False, False, True]))[0, 0].sum() == 0


def test_q_learning_bootstraps_from_true_next_state():
    from dtwin.policies import QLearner

    class Rec(QLearner):
        def __init__(self):
            super().__init__(train=True)
            self.mondays, self.targets = [], []

        def monday(self, obs, engine=None):
            self.mondays.append(state_index(obs))
            return super().monday(obs, engine)

        def _update(self, s_next):
            self.targets.append(s_next)
            super()._update(s_next)

    q = Rec()
    e = Engine(seed=5, years=1, warmup_years=0, policy=q)
    for _ in range(7 * 30):
        e.day()
    # the k-th update happens on Monday k+1 and must use exactly that Monday's state
    assert len(q.targets) == len(q.mondays) - 1
    assert q.targets == q.mondays[1:]


def test_same_shock_tape_across_scenarios():
    from dtwin.engine import SCENARIOS
    a = Engine(scenario=SCENARIOS["Baseline"], seed=0, years=2).run()
    b = Engine(scenario=SCENARIOS["S2 Hotter summer"], seed=0, years=2).run()
    assert np.array_equal(a.log["milk_noise"], b.log["milk_noise"])


def test_failed_hub_sends_no_rationing_notice():
    sc = Scenario("x", hub_failure=(1, 30, 14))
    a = Engine(scenario=sc, seed=0, years=1, warmup_years=0).run().hub_frame()
    b = Engine(seed=0, years=1, warmup_years=0).run().hub_frame()
    ka = a[(a.hub == "H2") & (a.day == 43)].caution.iloc[0]
    kb = b[(b.hub == "H2") & (b.day == 43)].caution.iloc[0]
    assert ka - kb <= 0.02


def test_g1_is_product_level(year_run):
    from dtwin.metrics import G1_TARGET, goals, product_rolling_fill
    e = year_run
    c = e.city_frame()
    c["is_eval"] = True
    g = goals(c, e.hub_frame(), e.ward_frame())
    pr = product_rolling_fill(c)
    expect = all(pr[[f"{ch}_{p.lower()}" for p in ("Milk", "Curd", "Paneer", "Butter")]].min().min() >= t
                 for ch, t in G1_TARGET.items())
    assert g["G1"] == expect
    assert g["G1_worst"] in pr.columns


def test_twin_reads_no_hidden_state():
    """The observable twin keeps its own caution and household stocks; it does not copy the engine's."""
    from dtwin.twin import TwinState, by_hub
    e = Engine(params=Params().with_(k_base_low=1.4, k_base_high=1.6), seed=2, years=1, warmup_years=0)
    st = TwinState(tp=Params(), mode="synced")
    for _ in range(4):
        st.update(e)
        for _ in range(7):
            e.day()
    st.update(e)
    true_k = by_hub(e, e.k) / e.n_shops_hub
    assert np.abs(st.m.S["Caution"] - true_k).max() > 0.05
    assert not np.allclose(st.m.S["Loyal households"], e.loyal)


def test_schema_rejects_out_of_range(tmp_path):
    df = pd.DataFrame({c: [1] for c in schema.TABLES["runs"]["cols"]}).assign(run_id="a", kir_fill=1.5)
    with pytest.raises(schema.SchemaError):
        schema.write(df, "runs", tmp_path)


def test_schema_roundtrip(tmp_path):
    df = pd.DataFrame({c: [1] for c in schema.TABLES["vv_checks"]["cols"]})
    schema.write(df, "vv_checks", tmp_path)
    assert len(schema.read("vv_checks", tmp_path)) == 1
    with pytest.raises(schema.SchemaError):
        schema.write(df.drop(columns=["passed"]), "vv_checks", tmp_path)


@pytest.mark.parametrize("name", [n for n in schema.TABLES])
def test_outputs_follow_contract(name):
    # live tables are stored one folder per showcase run (outputs/live/<scenario>__<policy>/)
    files = sorted(schema.LIVE.glob(f"*/{name}.parquet")) if name in schema.LIVE_TABLES else \
        [f for f in [schema.OUT / f"{name}.parquet"] if f.exists()]
    if not files:
        pytest.skip("outputs not built yet")
    for f in files:
        schema.validate(pd.read_parquet(f), name)
