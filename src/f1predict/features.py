"""Feature engineering. Every feature for a race uses only races strictly before it.

The same function builds training features and features for a race that has not happened
yet (rows with NaN finish appended to history), so training and serving cannot drift apart.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

FILL = {"drv_form5": 15, "drv_pts5": 0, "drv_dnf10": 0.15, "team_form5": 15, "team_pts5": 0, "team_dnf10": 0.15,
        "drv_circuit": 15, "champ_pos": 20, "teammate_gap": 0, "drv_gain10": 0,
        "circuit_stops": 2.0, "team_pit5": 1.0, "circuit_dnf": 0.15}


# Teams that were renamed keep their form across the rename (same factory, same people).
LINEAGE = {"toro-rosso": "faenza", "alphatauri": "faenza", "rb": "faenza", "racing-bulls": "faenza",
           "force-india": "silverstone", "racing-point": "silverstone", "aston-martin": "silverstone",
           "sauber": "hinwil", "alfa-romeo": "hinwil", "kick-sauber": "hinwil", "audi": "hinwil",
           "lotus-f1": "enstone", "renault": "enstone", "alpine": "enstone", "marussia": "banbury", "manor": "banbury"}


def _lagged_roll(s: pd.Series, w: int) -> pd.Series:
    return s.shift(1).rolling(w, min_periods=1).mean()


def build(history: pd.DataFrame, standings: pd.DataFrame, prior_starts: pd.Series) -> pd.DataFrame:
    df = history.sort_values(["date", "grid"]).reset_index(drop=True).copy()
    # finishing places put on a 20-car scale before averaging over past races, then rescaled to this
    # race's field, so form stays comparable when the grid grows (22 cars from 2026)
    df["finish_n"] = (df.finish - 1) * 19 / (df.n_cars - 1).clip(lower=1) + 1
    to_field = lambda v: (v - 1) * (df.n_cars - 1) / 19 + 1  # noqa: E731
    d = df.groupby("driverId", group_keys=False)
    df["drv_form5"] = to_field(d.finish_n.apply(lambda s: _lagged_roll(s, 5)))
    df["drv_pts5"] = d.pts.apply(lambda s: _lagged_roll(s, 5))
    df["drv_dnf10"] = d.dnf.apply(lambda s: _lagged_roll(s, 10))
    df["experience"] = d.cumcount() + prior_starts.reindex(df.driverId).fillna(0).values
    df["gained"] = df.grid - df.finish
    df["drv_gain10"] = d.gained.apply(lambda s: _lagged_roll(s, 10))

    df["team_key"] = df.constructorId.map(LINEAGE).fillna(df.constructorId)
    t = (df.groupby(["team_key", "raceId", "date"], as_index=False)
           .agg(tf=("finish_n", "mean"), tp=("pts", "mean"), td=("dnf", "mean")).sort_values("date"))
    tg = t.groupby("team_key", group_keys=False)
    t["team_form5"] = tg.tf.apply(lambda s: _lagged_roll(s, 5))
    t["team_pts5"] = tg.tp.apply(lambda s: _lagged_roll(s, 5))
    t["team_dnf10"] = tg.td.apply(lambda s: _lagged_roll(s, 10))
    df = df.merge(t[["team_key", "raceId", "team_form5", "team_pts5", "team_dnf10"]], on=["team_key", "raceId"], how="left")
    df["team_form5"] = (df.team_form5 - 1) * (df.n_cars - 1) / 19 + 1

    # race-level history: tyre wear (pit stops per car) and retirements at this circuit, team pit-crew speed
    r = (df.groupby(["raceId", "date", "circuitId"], as_index=False)
           .agg(stops=("n_stops", "mean"), dnf_rate=("dnf", "mean")).sort_values("date"))
    rc = r.groupby("circuitId", group_keys=False)
    r["circuit_stops"] = rc.stops.apply(lambda s: s.shift(1).expanding().mean())
    r["circuit_dnf"] = rc.dnf_rate.apply(lambda s: s.shift(1).expanding().mean())
    df = df.merge(r[["raceId", "circuit_stops", "circuit_dnf"]], on="raceId", how="left")
    rel = (df.pit_ms / df.groupby("raceId").pit_ms.transform("median")).clip(0.8, 1.5)
    tp = df.assign(rel=rel).groupby(["team_key", "raceId", "date"], as_index=False).rel.median().sort_values("date")
    tp["team_pit5"] = tp.groupby("team_key", group_keys=False).rel.apply(
        lambda s: s.shift(1).rolling(5, min_periods=1).mean())
    df = df.merge(tp[["team_key", "raceId", "team_pit5"]], on=["team_key", "raceId"], how="left")
    # wet-weather skill: places gained in earlier wet races (NaN until weather is known)
    wet = df.rain > config.WET_RACE_MM
    df["drv_wet_gain"] = (df.assign(gw=df.gained.where(wet)).sort_values("date").groupby("driverId", group_keys=False)
                            .gw.apply(lambda s: s.shift(1).expanding().mean()))
    df.loc[df.rain.isna(), "drv_wet_gain"] = np.nan

    df = df.sort_values("date")
    df["drv_circuit"] = df.groupby(["driverId", "circuitId"]).finish_n.transform(lambda s: s.shift(1).expanding().mean())
    df["drv_circuit"] = (df.drv_circuit - 1) * (df.n_cars - 1) / 19 + 1

    st = standings[["year", "round", "driverId", "positionNumber"]].rename(columns={"positionNumber": "champ_pos"})
    df = df.merge(st.assign(round=st["round"] + 1), on=["year", "round", "driverId"], how="left")
    last_round = st.groupby("year")["round"].transform("max") == st["round"]
    final = st.loc[last_round, ["year", "driverId", "champ_pos"]].rename(columns={"champ_pos": "prev_pos"})
    df = df.merge(final.assign(year=final.year + 1), on=["year", "driverId"], how="left")
    df["champ_pos"] = df.champ_pos.where(df["round"] > 1, df.prev_pos)
    # a future race later in a season: fall back to the latest known standing
    latest = st.sort_values(["year", "round"]).groupby("driverId").champ_pos.last()
    df["champ_pos"] = df.champ_pos.fillna(df.driverId.map(latest))

    pair = df.groupby(["raceId", "constructorId"]).grid
    df["teammate_gap"] = np.where(pair.transform("size") == 2, 2 * df.grid - pair.transform("sum"), np.nan)
    df["street"] = (df.circuitType == "STREET").astype(int)
    # qualifying pace: % slower than the fastest qualifier (NaN when unknown, e.g. a custom grid)
    best = df.groupby("raceId").quali_ms.transform("min")
    df["quali_gap"] = (df.quali_ms / best - 1).clip(upper=0.1) * 100
    tm = df.groupby(["raceId", "constructorId"]).quali_ms
    df["teammate_quali_gap"] = np.where(tm.transform("size") == 2, (df.quali_ms / tm.transform("min") - 1).clip(upper=0.05) * 100, np.nan)
    # practice pace: best practice lap, % slower than the fastest car in practice
    df["fp_gap"] = (df.fp_ms / df.groupby("raceId").fp_ms.transform("min") - 1).clip(upper=0.1) * 100
    tf = df.groupby(["raceId", "constructorId"]).fp_ms
    df["teammate_fp_gap"] = np.where(tf.transform("size") == 2, (df.fp_ms / tf.transform("min") - 1).clip(upper=0.05) * 100, np.nan)
    df["fp_vs_quali"] = df.fp_gap - df.quali_gap
    # long-run (race-simulation) pace in practice: % slower than the best long run of the weekend
    df["longrun_gap"] = (df.longrun_ms / df.groupby("raceId").longrun_ms.transform("min") - 1).clip(upper=0.06) * 100
    tl = df.groupby(["raceId", "constructorId"]).longrun_ms
    df["teammate_longrun_gap"] = np.where(tl.transform("count") == 2, (df.longrun_ms / tl.transform("min") - 1).clip(upper=0.04) * 100, np.nan)        # positive = qualified better than practice suggested
    # grid penalty: started further back than qualified (positive = penalty)
    df["grid_penalty"] = df.grid - df.quali_pos
    df = df.fillna(FILL)
    # how this driver and team rank against *this* field (form is relative, grids differ in size)
    df["team_rank"] = df.groupby("raceId").team_pts5.rank(ascending=False, method="average")
    df["drv_rank"] = df.groupby("raceId").drv_pts5.rank(ascending=False, method="average")
    df["grid_frac"] = (df.grid - 1) / (df.n_cars - 1).clip(lower=1)
    return df.drop(columns=["prev_pos"]).sort_values(["date", "grid"]).reset_index(drop=True)


def split(feat: pd.DataFrame, with_results_only: bool = True):
    """Season-based split: train | validation | test (most recent seasons)."""
    if with_results_only:
        feat = feat[feat.finish.notna()]
    last = int(feat.year.max())
    test_start = last - config.TEST_YEARS + 1
    val_start = test_start - config.VAL_YEARS
    return (feat[feat.year < val_start], feat[(feat.year >= val_start) & (feat.year < test_start)],
            feat[feat.year >= test_start])
