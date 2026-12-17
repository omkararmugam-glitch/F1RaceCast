"""The model: gradient boosting that predicts positions gained/lost versus the starting grid."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from . import config


class GridDeltaModel:
    """Predicts finish = grid + f(features). Lower score = better expected finish.

    Two estimators: `est` uses qualifying pace; `est_noquali` is used for rows where qualifying
    times are unknown (custom grids, uploaded datasets without timing), so those rows are not
    pushed down a tree branch the main model rarely saw in training.
    """

    def __init__(self, learning_rate: float = 0.05, max_depth: int = 3, max_iter: int = 400, random_state: int = 0):
        self.params = dict(learning_rate=learning_rate, max_depth=max_depth, max_iter=max_iter,
                           l2_regularization=1.0, loss="absolute_error", random_state=random_state)
        self.features = list(config.FEATURES)
        self.features_noquali = [f for f in self.features if f not in config.QUALI_FEATURES]
        self.est = HistGradientBoostingRegressor(**self.params)
        self.est_noquali = HistGradientBoostingRegressor(**self.params)

    def fit(self, frame: pd.DataFrame) -> "GridDeltaModel":
        y = frame.finish - frame.grid
        self.est.fit(frame[self.features], y)
        self.est_noquali.fit(frame[self.features_noquali], y)
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        delta = self.est.predict(frame[self.features])
        missing = frame["quali_gap"].isna().values if "quali_gap" in frame else np.ones(len(frame), bool)
        if missing.any():
            delta[missing] = self.est_noquali.predict(frame.loc[missing, self.features_noquali])
        return frame.grid.values + delta
