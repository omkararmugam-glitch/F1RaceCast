"""Race-level evaluation: turn per-driver scores into an order inside each race, then score it."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from . import config


def rank_within_race(frame: pd.DataFrame, score) -> pd.DataFrame:
    f = frame.assign(score=np.asarray(score, dtype=float))
    f["pred_pos"] = f.groupby("raceId").score.rank(method="first").astype(int)
    f["pred_pts"] = f.pred_pos.map(config.POINTS).fillna(0)
    return f


def _head_to_head(g: pd.DataFrame) -> float:
    """Share of driver pairs in a race whose order the prediction gets right."""
    p, a = g.pred_pos.values, g.finish.values
    i, j = np.triu_indices(len(g), 1)
    return float(((p[i] < p[j]) == (a[i] < a[j])).mean()) if len(i) else float("nan")


def _overlap(g: pd.DataFrame, k: int) -> float:
    return len(set(g.nsmallest(k, "pred_pos").driverId) & set(g[g.finish <= k].driverId)) / k


def race_metrics(f: pd.DataFrame) -> pd.DataFrame:
    """One row of metrics per race (used for monitoring over time)."""
    rows = []
    for rid, g in f.groupby("raceId", sort=False):
        rows.append({"raceId": rid, "year": int(g.year.iloc[0]), "round": int(g["round"].iloc[0]),
                     "position_mae": float((g.pred_pos - g.finish).abs().mean()),
                     "points_mae": float((g.pred_pts - g.pts).abs().mean()),
                     "spearman": float(spearmanr(g.pred_pos, g.finish)[0]),
                     "top10_hit": _overlap(g, 10), "podium_hit": _overlap(g, 3),
                     "winner_hit": float(g.loc[g.pred_pos.idxmin(), "finish"] == 1)})
    return pd.DataFrame(rows)


def accuracy(f: pd.DataFrame) -> dict:
    """Accuracy-style views of the same predictions (each is a % of correct calls)."""
    h2h = [_head_to_head(g) for _, g in f.groupby("raceId")]
    h2h_fin = [_head_to_head(g) for _, g in f[f.dnf == 0].groupby("raceId")]
    return {"points_finish_acc": round(float(((f.pred_pos <= 10) == (f.finish <= 10)).mean()), 4),
            "podium_acc": round(float(((f.pred_pos <= 3) == (f.finish <= 3)).mean()), 4),
            "head_to_head_acc": round(float(np.nanmean(h2h)), 4),
            "head_to_head_finishers_acc": round(float(np.nanmean(h2h_fin)), 4),
            "within3_acc": round(float(((f.pred_pos - f.finish).abs() <= 3).mean()), 4),
            "exact_acc": round(float((f.pred_pos == f.finish).mean()), 4),
            "dnf_rate": round(float(f.dnf.mean()), 4)}


def summarize(f: pd.DataFrame) -> dict:
    r = race_metrics(f)
    return {"position_mae": round(float((f.pred_pos - f.finish).abs().mean()), 4),
            "points_mae": round(float((f.pred_pts - f.pts).abs().mean()), 4),
            "spearman": round(float(r.spearman.mean()), 4),
            "top10_hit": round(float(r.top10_hit.mean()), 4),
            "podium_hit": round(float(r.podium_hit.mean()), 4),
            "winner_hit": round(float(r.winner_hit.mean()), 4),
            "n_races": int(len(r)),
            **accuracy(f)}


def finishers_only(f: pd.DataFrame) -> pd.DataFrame:
    """Drop retirements and re-rank the rest within each race, for both the prediction and the result."""
    g = f[f.dnf == 0].copy()
    g["pred_pos"] = g.groupby("raceId").score.rank(method="first").astype(int)
    g["finish"] = g.groupby("raceId").finish.rank(method="first")
    g["pred_pts"] = g.pred_pos.map(config.POINTS).fillna(0)
    g["pts"] = g.finish.map(config.POINTS).fillna(0)
    return g


def baseline_score(frame: pd.DataFrame) -> np.ndarray:
    """'Everyone finishes where they started'."""
    return frame.grid.values + np.arange(len(frame)) * 1e-9


def dnf_metrics(p: np.ndarray, y: np.ndarray, base_rate: float) -> dict:
    """Retirement-risk model quality vs a constant 'historical retirement rate' guess."""
    from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
    p, y = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4), np.asarray(y, int)
    base = np.full(len(y), base_rate)
    top = np.argsort(-p)[: max(1, int(round(y.mean() * len(y))))]
    return {"dnf_brier": round(float(brier_score_loss(y, p)), 4),
            "dnf_brier_base_rate": round(float(brier_score_loss(y, base)), 4),
            "dnf_log_loss": round(float(log_loss(y, p, labels=[0, 1])), 4),
            "dnf_log_loss_base_rate": round(float(log_loss(y, base, labels=[0, 1])), 4),
            "dnf_auc": round(float(roc_auc_score(y, p)), 4) if 0 < y.mean() < 1 else float("nan"),
            # of the cars the model rates riskiest (as many as actually retired), how many did retire
            "dnf_precision_at_k": round(float(y[top].mean()), 4),
            "dnf_rate": round(float(y.mean()), 4), "dnf_pred_mean": round(float(p.mean()), 4)}
