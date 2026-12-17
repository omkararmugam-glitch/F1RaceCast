"""Simulator and explanation tests against real F1DB data (skipped until a model is trained)."""
import pytest

from f1predict.train import PROD

pytestmark = pytest.mark.skipif(not (PROD / "model.joblib").exists(), reason="no trained model yet")


@pytest.fixture(scope="module")
def p():
    from f1predict.service import Predictor
    return Predictor()


def test_simulation_probabilities_are_consistent(p):
    s = p.simulate(2025, 12, 500)
    probs = [d["p_champion"] for d in s["drivers"]]
    assert abs(sum(probs) - 1) < 1e-6 and s["rounds_left"] > 0
    assert all(d["expected_points"] >= d["points_now"] for d in s["drivers"])
    assert s["actual_final"] and s["actual_final"][0]["position"] == 1


def test_simulation_does_not_use_future_results(p):
    """Changing nothing but the seed keeps odds close; and the snapshot ignores later standings."""
    a, b = p.simulate(2025, 12, 2000), p.simulate(2025, 12, 2000)
    assert a["drivers"][0]["driverId"] == b["drivers"][0]["driverId"]
    now = {d["driverId"]: d["points_now"] for d in a["drivers"]}
    st = p.d.standings
    real = st[(st.year == 2025) & (st["round"] == 12)].set_index("driverId").points
    assert all(now[k] == real.get(k, 0) for k in now)


def test_last_round_has_nothing_to_simulate(p):
    last = len(p.races(2025))
    s = p.simulate(2025, last, 200)
    assert s["rounds_left"] == 0 and max(d["p_champion"] for d in s["drivers"]) == 1


def test_explanations_attached_and_signed(p):
    res = p.predict_race(2026, 23)["results"]
    assert all("factors" in r for r in res)
    some = [f for r in res for f in r["factors"]]
    assert some and all(set(f) == {"feature", "label", "effect"} for f in some)
    assert any(f["effect"] > 0 for f in some) and any(f["effect"] < 0 for f in some)
