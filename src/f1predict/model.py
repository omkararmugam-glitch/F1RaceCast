"""The model: gradient boosting that predicts positions gained/lost versus the starting grid."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from . import config


class GridDeltaModel:
    """Predicts finish = grid + f(features). Lower score = better expected finish."""

    def __init__(self, learning_rate: float = 0.05, max_depth: int = 3, max_iter: int = 400, random_state: int = 0):
        self.params = dict(learning_rate=learning_rate, max_depth=max_depth, max_iter=max_iter,
                           l2_regularization=1.0, loss="absolute_error", random_state=random_state)
        self.features = list(config.FEATURES)
        self.est = HistGradientBoostingRegressor(**self.params)

    def fit(self, frame: pd.DataFrame) -> "GridDeltaModel":
        self.est.fit(frame[self.features], frame.finish - frame.grid)
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return frame.grid.values + self.est.predict(frame[self.features])
