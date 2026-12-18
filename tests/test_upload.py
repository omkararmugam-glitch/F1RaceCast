"""Dataset upload tests against real F1DB data. Skipped until `make train` has produced a model."""
import pytest

from f1predict.train import PROD

pytestmark = pytest.mark.skipif(not (PROD / "model.joblib").exists(), reason="no trained model yet")


@pytest.fixture(scope="module")
def ctx():
    from f1predict import data, upload
    from f1predict.train import current_champion
    d = data.load()
    return d, upload.Resolver.build(d), current_champion()[0], upload


def test_sample_round_trips_and_scores(ctx):
    d, res, model, upload = ctx
    out = upload.evaluate(upload.sample_csv(d).encode(), d, res, model)
    assert out["has_actual"] and out["n_races"] == 4 and out["warnings"] == []
    assert 0 <= out["model"]["position_mae"] < 10 and len(out["per_race"]) == 4


def test_loose_columns_codes_and_dnf(ctx):
    d, res, model, upload = ctx
    csv = "Race Name,Track,Driver Code,Constructor,Starting Position,Result\n" \
          "T,Monza,VER,Red Bull Racing,1,1\nT,Monza,NOR,McLaren F1 Team,2,Ret\nT,Monza,LEC,Scuderia Ferrari,3,2\n"
    out = upload.evaluate(csv.encode(), d, res, model)
    ids = {p["driver_id"]: p for p in out["predictions"]}
    assert set(ids) == {"max-verstappen", "lando-norris", "charles-leclerc"}
    assert ids["lando-norris"]["dnf"] == 1 and ids["lando-norris"]["actual_position"] == 3
    assert ids["lando-norris"]["team_id"] == "mclaren"


def test_predictions_only_without_finish(ctx):
    d, res, model, upload = ctx
    out = upload.evaluate(b"driver,grid\nMax Verstappen,2\nLando Norris,1\n", d, res, model)
    assert not out["has_actual"] and "model" not in out
    assert sorted(p["predicted_position"] for p in out["predictions"]) == [1, 2]


def test_uploaded_past_race_does_not_see_its_own_result(ctx):
    """Re-uploading a real F1DB race must give the same features whatever its finish column says."""
    d, res, model, upload = ctx
    import pandas as pd
    sample = pd.read_csv(__import__("io").StringIO(upload.sample_csv(d, n_races=1)))
    a = upload.evaluate(sample.to_csv(index=False).encode(), d, res, model)
    sample["finish"] = list(reversed(range(1, len(sample) + 1)))
    b = upload.evaluate(sample.to_csv(index=False).encode(), d, res, model)
    pa = {p["driver_id"]: p["expected_finish"] for p in a["predictions"]}
    pb = {p["driver_id"]: p["expected_finish"] for p in b["predictions"]}
    assert pa == pb


@pytest.mark.parametrize("raw,msg", [(b"", "empty"), (b"foo,bar\n1,2\n", "missing required")])
def test_bad_files(ctx, raw, msg):
    d, res, model, upload = ctx
    with pytest.raises(upload.UploadError, match=msg):
        upload.evaluate(raw, d, res, model)


def test_history_grid_slots_are_unique_and_gapless(ctx):
    """Pit-lane starters and non-starters used to leave duplicate / missing grid slots."""
    d = ctx[0]
    g = d.history.groupby("raceId").grid
    assert not g.apply(lambda s: s.duplicated().any()).any()
    assert (g.max() == g.size()).all()


def test_exported_file_keeps_retirements_and_scores_finishers_separately(ctx):
    """Re-uploading the app's own export (retired cars have a position number AND dnf=1) must not
    count retirements as finishers; finishers-only scores leave them out."""
    import pandas as pd
    d, res, model, upload = ctx
    first = upload.evaluate(upload.sample_csv(d, n_races=3).encode(), d, res, model)
    again = upload.evaluate(first["csv"].encode(), d, res, model)
    assert again["retirements"]["n"] == first["retirements"]["n"] > 0
    assert not any("team column" in w for w in again["warnings"])
    fin = again["finishers"]["model"]
    assert fin["dnf_rate"] == 0 and fin["position_mae"] < again["model"]["position_mae"]
    pred = pd.DataFrame(again["predictions"])
    assert ((pred.likely_from <= pred.predicted_position) & (pred.predicted_position <= pred.likely_to)).all()
    assert pred.retire_risk.between(0, 1).all()


def test_status_column_marks_retirements(ctx):
    upload = ctx[3]
    csv = "race,year,round,driver,grid,finish,status\nX,2026,23,VER,1,1,Finished\nX,2026,23,NOR,2,2,+1 Lap\nX,2026,23,LEC,3,3,Engine\n"
    df = upload.read_csv(csv.encode())
    assert list(df.finish) == ["1", "2", "DNF"]
