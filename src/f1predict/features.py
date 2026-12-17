"""Feature engineering. Every feature for a race uses only races strictly before it.

The same function builds training features and features for a race that has not happened
yet (rows with NaN finish appended to history), so training and serving cannot drift apart.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

FILL = {"drv_form5": 15, "drv_pts5": 0, "drv_dnf10": 0.15, "team_form5": 15, "team_pts5": 0,
        "drv_circuit": 15, "champ_pos": 20, "teammate_gap": 0}


def _lagged_roll(s: pd.Series, w: int) -> pd.Series:
    return s.shift(1).rolling(w, min_periods=1).mean()


def build(history: pd.DataFrame, standings: pd.DataFrame, prior_starts: pd.Series) -> pd.DataFrame:
    df = history.sort_values(["date", "grid"]).reset_index(drop=True).copy()
    d = df.groupby("driverId", group_keys=False)
    df["drv_form5"] = d.finish.apply(lambda s: _lagged_roll(s, 5))
    df["drv_pts5"] = d.pts.apply(lambda s: _lagged_roll(s, 5))
    df["drv_dnf10"] = d.dnf.apply(lambda s: _lagged_roll(s, 10))
    df["experience"] = d.cumcount() + prior_starts.reindex(df.driverId).fillna(0).values

    t = (df.groupby(["constructorId", "raceId", "date"], as_index=False)
           .agg(tf=("finish", "mean"), tp=("pts", "mean")).sort_values("date"))
    tg = t.groupby("constructorId", group_keys=False)
    t["team_form5"] = tg.tf.apply(lambda s: _lagged_roll(s, 5))
    t["team_pts5"] = tg.tp.apply(lambda s: _lagged_roll(s, 5))
    df = df.merge(t[["constructorId", "raceId", "team_form5", "team_pts5"]], on=["constructorId", "raceId"], how="left")

    df = df.sort_values("date")
    df["drv_circuit"] = df.groupby(["driverId", "circuitId"]).finish.transform(lambda s: s.shift(1).expanding().mean())

    st = standings.rename(columns={"positionNumber": "champ_pos"})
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
    df = df.fillna(FILL)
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
