"""Retirement-risk model, next-season predictions, weather fallback and model rollback."""
import json

import pandas as pd
import pytest

from f1predict.train import PROD

pytestmark = pytest.mark.skipif(not (PROD / "model.joblib").exists(), reason="no trained model yet")


@pytest.fixture(scope="module")
def p():
    from f1predict.service import Predictor
    return Predictor()


def test_retirement_model_is_calibrated_and_beats_base_rate(p):
    c = p.meta["candidate"]
    assert c["dnf_brier"] < c["dnf_brier_base_rate"] and c["dnf_auc"] > 0.55
    assert abs(c["dnf_pred_mean"] - c["dnf_rate"]) < 0.05          # predicted average close to the real rate
    risks = [r["retire_risk"] for r in p.predict_race(2026, 23)["results"]]
    assert all(0 < x < 0.6 for x in risks)


def test_next_season_calendar_and_prediction(p):
    up = p.upcoming()
    assert up and all(r["date"] > str(p.d.history[p.d.history.finish.notna()].date.max())[:10] for r in up)
    res = p.predict_upcoming(up[0]["raceId"])
    assert sorted(r["predicted_position"] for r in res["results"]) == list(range(1, len(res["results"]) + 1))
    assert res["grid_source"].startswith("projected")


def test_preseason_simulation(p):
    year = max(r["year"] for r in p.upcoming())
    s = p.simulate(year, 0, 300)
    assert all(d["points_now"] == 0 for d in s["drivers"])
    assert abs(sum(d["p_champion"] for d in s["drivers"]) - 1) < 1e-3 and s["rounds_left"] >= 20   # each odd is rounded


def test_weather_failure_keeps_cache(monkeypatch, tmp_path):
    from f1predict import config, weather
    monkeypatch.setattr(config, "WEATHER_CACHE", tmp_path / "w.csv")

    def boom(*a, **k):
        raise OSError("host blocked")
    monkeypatch.setattr(weather.urllib.request, "urlopen", boom)
    races = pd.DataFrame([{"raceId": 1, "year": 2024, "round": 1, "date": "2024-03-02", "time": "15:00", "circuitId": "bahrain"}])
    circuits = pd.DataFrame([{"id": "bahrain", "latitude": 26.0, "longitude": 50.5}])
    out = weather.update_cache(races, circuits)
    assert out.empty and not (tmp_path / "w.csv").exists()


def test_weather_parses_race_window(monkeypatch):
    from f1predict import weather
    hours = [f"2024-03-02T{h:02d}:00" for h in range(24)]
    body = {"hourly": {"time": hours, "precipitation": [0.0] * 15 + [1.0, 2.0] + [0.0] * 7, "temperature_2m": [20.0] * 24}}

    class R:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return json.dumps(body).encode()
    monkeypatch.setattr(weather.urllib.request, "urlopen", lambda *a, **k: R())
    race = pd.Series({"raceId": 7, "date": "2024-03-02", "time": "15:00"})
    assert weather.fetch_one(race, 26.0, 50.5) == {"raceId": 7, "rain": 3.0, "air_temp": 20.0, "source": "archive"}


def test_rollback_roundtrip(tmp_path, monkeypatch):
    """Promote a copy of the champion as a challenger, then roll back: files and events stay consistent."""
    import shutil
    from f1predict import config, registry, train
    models = tmp_path / "models"
    shutil.copytree(PROD, models / "production")
    shutil.copytree(PROD, models / "candidates" / "challenger1")
    meta = json.loads((models / "candidates" / "challenger1" / "metadata.json").read_text())
    meta.update(run_id="challenger1", model_version=None)
    (models / "candidates" / "challenger1" / "metadata.json").write_text(json.dumps(meta))
    for mod in (train, registry):
        monkeypatch.setattr(mod, "PROD", models / "production")
        monkeypatch.setattr(mod, "ARCHIVE", models / "archive")
        monkeypatch.setattr(mod, "CANDIDATES", models / "candidates")
    monkeypatch.setattr(config, "REPORT_DIR", tmp_path / "reports")
    champ = registry.versions()[0]["run_id"]
    assert {v["status"] for v in registry.versions()} == {"champion", "challenger"}
    registry.promote("challenger1")
    assert registry.versions()[0]["run_id"] == "challenger1"
    registry.promote(champ)
    assert registry.versions()[0]["run_id"] == champ
    assert [e["action"] for e in registry.events()] == ["rollback", "promote"]
    with pytest.raises(registry.RegistryError):
        registry.promote(champ)


def test_sprint_points_are_simulated(p):
    s = p.simulate(2027, 0, 300)
    assert s["sprints_left"] == 10                     # announced 2027 sprint weekends
    total = sum(d["expected_points"] for d in s["drivers"])
    assert total == pytest.approx(24 * 101 + 10 * 36, rel=0.01)   # every GP and sprint hands out all points


def test_lineup_file_overrides_last_race(p, tmp_path, monkeypatch):
    from f1predict import config, data
    (tmp_path / "lineups.csv").write_text("year,driverId,constructorId\n" +
                                          "".join(f"2027,{d},williams\n" for d in p.d.history.driverId.unique()[:12]))
    monkeypatch.setattr(config, "WEATHER_CACHE", tmp_path / "weather.csv")
    lu, src = data.lineup(p.d, 2027)
    assert src == "your line-up file" and len(lu) == 12 and set(lu.constructorId) == {"williams"}
