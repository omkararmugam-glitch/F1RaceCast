"""Unit tests on a tiny synthetic season: no data download needed."""
import numpy as np
import pandas as pd
import pytest

from f1predict import data, features, metrics


def synthetic(n_races=6, drivers=("a", "b", "c", "d")):
    rows = []
    for r in range(1, n_races + 1):
        for i, drv in enumerate(drivers):
            finish = (i + r) % len(drivers) + 1
            rows.append({"raceId": r, "year": 2020, "round": r, "date": f"2020-03-{r:02d}", "circuitId": f"c{r % 2}",
                         "circuitType": "RACE", "driverId": drv, "constructorId": f"t{i // 2}",
                         "gridPositionNumber": i + 1, "positionDisplayOrder": finish,
                         "positionNumber": np.nan if (drv == "d" and r == 2) else finish})
    hist = data.clean(pd.DataFrame(rows))
    standings = pd.DataFrame({"year": 2020, "round": 1, "driverId": list(drivers), "positionNumber": range(1, len(drivers) + 1)})
    return hist, standings, pd.Series(dtype=float)


def test_clean_derives_points_and_dnf():
    hist, _, _ = synthetic()
    assert set(hist.pts.unique()) <= {25, 18, 15, 12}
    assert hist.loc[(hist.driverId == "d") & (hist.raceId == 2), "dnf"].item() == 1


def test_features_use_only_past_races():
    hist, st, prior = synthetic()
    f = features.build(hist, st, prior)
    first = f[f.raceId == 1]
    assert (first.drv_form5 == features.FILL["drv_form5"]).all(), "first race must not see its own result"
    r3 = f[(f.raceId == 3) & (f.driverId == "a")].drv_form5.item()
    expected = hist[(hist.driverId == "a") & (hist.raceId < 3)].finish.mean()
    assert r3 == pytest.approx(expected)


def test_changing_a_result_does_not_change_its_own_features():
    hist, st, prior = synthetic()
    before = features.build(hist, st, prior)
    hist2 = hist.copy()
    hist2.loc[hist2.raceId == 4, "finish"] = hist2.loc[hist2.raceId == 4, "finish"].values[::-1]
    after = features.build(hist2, st, prior)
    cols = ["drv_form5", "team_form5", "drv_circuit"]
    pd.testing.assert_frame_equal(before[before.raceId <= 4][cols], after[after.raceId <= 4][cols])


def test_future_race_rows_get_features():
    hist, st, prior = synthetic()
    future = data.clean(pd.DataFrame([{"raceId": -1, "year": 2020, "round": 7, "date": "2020-04-01", "circuitId": "c0",
                                       "circuitType": "RACE", "driverId": d, "constructorId": "t0", "gridPositionNumber": g}
                                      for g, d in enumerate("ab", start=1)]))
    f = features.build(pd.concat([hist, future]), st, prior)
    fut = f[f.raceId == -1]
    assert len(fut) == 2 and fut.finish.isna().all() and fut[["drv_form5", "team_form5"]].notna().all().all()


def test_metrics_perfect_ranking():
    hist, _, _ = synthetic()
    ranked = metrics.rank_within_race(hist, hist.finish)
    s = metrics.summarize(ranked)
    assert s["position_mae"] == 0 and s["winner_hit"] == 1 and s["spearman"] == pytest.approx(1)


def test_long_run_pace_uses_longest_clean_stint():
    import pandas as pd
    from f1predict.longrun import stint_pace
    rows = []
    for i in range(8):                                        # driver 1: 8-lap stint around 90 s, one slow lap
        rows.append({"DriverNumber": "1", "Stint": 2, "LapTime": pd.Timedelta(seconds=99 if i == 3 else 90 + i * 0.1),
                     "PitInTime": pd.NaT, "PitOutTime": pd.NaT, "IsAccurate": True, "Deleted": False, "TrackStatus": "1", "Compound": "MEDIUM"})
    for i in range(3):                                        # driver 1: short push stint, ignored
        rows.append({"DriverNumber": "1", "Stint": 1, "LapTime": pd.Timedelta(seconds=85), "PitInTime": pd.NaT, "PitOutTime": pd.NaT,
                     "IsAccurate": True, "Deleted": False, "TrackStatus": "1", "Compound": "SOFT"})
    for i in range(6):                                        # driver 2: yellow flags, not usable
        rows.append({"DriverNumber": "2", "Stint": 1, "LapTime": pd.Timedelta(seconds=91), "PitInTime": pd.NaT, "PitOutTime": pd.NaT,
                     "IsAccurate": True, "Deleted": False, "TrackStatus": "4", "Compound": "HARD"})
    out = stint_pace(pd.DataFrame(rows))
    assert list(out.driverNumber) == ["1"]
    r = out.iloc[0]
    assert r.n == 7 and r.compound == "MEDIUM" and 90_000 < r.pace < 91_000
