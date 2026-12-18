"""Live track record: forecasts saved before a race are scored only against that race's real result."""
import pandas as pd
import pytest

from f1predict.train import PROD

pytestmark = pytest.mark.skipif(not (PROD / "model.joblib").exists(), reason="no trained model yet")


@pytest.fixture(scope="module")
def p():
    from f1predict.service import Predictor
    return Predictor()


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    from f1predict import ledger as L
    monkeypatch.setattr(L, "LEDGER", tmp_path / "ledger.csv")
    return L


def _fake_forecast(p, year, rnd, made_at, reverse=False):
    """A forecast for a finished race, as if saved on `made_at`: the real grid order (or reversed)."""
    race = p.feat[(p.feat.year == year) & (p.feat["round"] == rnd)].sort_values("grid")
    order = list(range(len(race), 0, -1)) if reverse else list(range(1, len(race) + 1))
    return pd.DataFrame({"made_at": made_at, "year": year, "round": rnd, "race_date": str(race.date.iloc[0])[:10],
                         "race": "test", "circuitId": race.circuitId.iloc[0], "model_run_id": "x", "data_cutoff": "x",
                         "driverId": race.driverId.values, "constructorId": race.constructorId.values,
                         "grid": race.grid.astype(int).values, "predicted_position": order,
                         "predicted_points": 0, "retire_risk": 0.1})


def test_snapshot_is_prospective_and_idempotent(p, ledger):
    n = ledger.snapshot(p)
    led = ledger.load()
    assert n == led.groupby(["year", "round"]).ngroups > 0
    assert (led.race_date > led.made_at).all()                   # only races that have not happened
    assert ledger.snapshot(p) == 0                               # same day: nothing new
    assert ledger.score(p)["pending"] == n                       # nothing scored before results exist


def test_scoring_uses_latest_forecast_made_before_the_race(p, ledger):
    good = _fake_forecast(p, 2026, 23, "2026-11-30")
    late = _fake_forecast(p, 2026, 23, "2026-12-07", reverse=True)        # made after the race: ignored
    pd.concat([good, late]).to_csv(ledger.LEDGER, index=False)
    rec = ledger.score(p)
    assert len(rec["races"]) == 1 and rec["races"][0]["forecast_made"] == "2026-11-30"
    m, b = rec["pre_qualifying"]["model"], rec["pre_qualifying"]["baseline"]
    assert m["position_mae"] == pytest.approx(b["position_mae"])          # forecast = grid order here
    # the race-day score may only use a model trained before the race
    if rec["race_day"] is not None:
        assert rec["races"][0]["race_day_model"]


def test_forecast_for_a_moved_race_is_not_scored(p, ledger):
    f = _fake_forecast(p, 2026, 23, "2026-11-30").assign(circuitId="monza")
    f.to_csv(ledger.LEDGER, index=False)
    assert ledger.score(p)["races"] == []
