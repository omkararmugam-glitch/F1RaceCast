"""The model: gradient boosting that predicts positions gained/lost versus the starting grid."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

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
        # retirement-risk model: probability a car does not finish (classified)
        self.dnf_features = list(config.DNF_FEATURES)
        self.dnf_est = make_pipeline(StandardScaler(), LogisticRegression(alpha=1 / 0.3, max_iter=1000))

    def fit(self, frame: pd.DataFrame) -> "GridDeltaModel":
        y = frame.finish - frame.grid
        self.est.fit(frame[self.features], y)
        self.est_noquali.fit(frame[self.features_noquali], y)
        known = frame.dnf.notna()
        self.dnf_est.fit(self._dnf_x(frame.loc[known]), frame.loc[known, "dnf"].astype(int))
        return self

    def predict_dnf(self, frame: pd.DataFrame) -> np.ndarray:
        """Probability of retiring (not being classified) for each row."""
        return self.dnf_est.predict_proba(self._dnf_x(frame))[:, 1]

    def _dnf_x(self, frame: pd.DataFrame) -> pd.DataFrame:
        # rain unknown -> 0 mm (dry is by far the most common case); other inputs are always filled
        return frame[self.dnf_features].fillna({"rain": 0.0}).fillna(frame[self.dnf_features].median()).fillna(0)

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        delta = self.est.predict(frame[self.features])
        missing = frame["quali_gap"].isna().values if "quali_gap" in frame else np.ones(len(frame), bool)
        if missing.any():
            delta[missing] = self.est_noquali.predict(frame.loc[missing, self.features_noquali])
        return frame.grid.values + delta
