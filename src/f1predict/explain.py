"""Per-driver "why" explanations.

For each feature we ask: how would this driver's predicted finish change if that one feature were
typical for this race (the race median) instead of their own value? The difference is that factor's
effect in places. It is an occlusion attribution: easy to read, honest about the model, not additive.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def factors(model, frame: pd.DataFrame, top: int = 4) -> list[list[dict]]:
    """For each row of `frame` (one race or several), the `top` factors by size.
    effect > 0 means the factor moves the driver UP (towards a better finish)."""
    base = model.predict(frame)
    cols = [f for f in config.FEATURES if f not in config.NOT_EXPLAINED and f in frame]
    effects = np.zeros((len(frame), len(cols)))
    for j, f in enumerate(cols):
        typical = frame.groupby("raceId")[f].transform("median")
        if typical.isna().all():
            continue
        alt = frame.copy()
        alt[f] = typical.where(frame[f].notna(), np.nan)
        effects[:, j] = model.predict(alt) - base          # positive = own value is better than typical
    out = []
    for i in range(len(frame)):
        order = np.argsort(-np.abs(effects[i]))[:top]
        out.append([{"feature": cols[j], "label": config.FEATURE_LABELS.get(cols[j], cols[j]),
                     "effect": round(float(effects[i, j]), 2)} for j in order if abs(effects[i, j]) >= 0.05])
    return out
