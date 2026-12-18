"""Held-out results for the README: `python -m f1predict.results` (or `make results`).

Re-fits the served model's recipe on 2014-2024 only, scores the 2025-2026 races it never saw, and writes
reports/results.json plus the charts in docs/results-*.png. Needs matplotlib (requirements-dev.txt).
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import config, data, features, metrics
from .model import GridDeltaModel
from .upload import likely_range

MODEL = "#257de0"  # categorical slot 1 (blue)
GRID = "#9c9c9c"   # neutral: the grid-only baseline
INK, INK2, RULE = "#191919", "#666666", "#e5e5e5"


def _params() -> dict:
    meta = config.MODEL_DIR / "production" / "metadata.json"
    p = json.loads(meta.read_text())["params"] if meta.exists() else {}
    return p or {"learning_rate": 0.03, "max_depth": 3}


def _bootstrap_gain(m: pd.DataFrame, b: pd.DataFrame, n: int = 2000, seed: int = 0) -> list[float]:
    """95% interval of (grid error - model error), resampling whole races."""
    rng = np.random.default_rng(seed)
    gm = (m.pred_pos - m.finish).abs().groupby(m.raceId).sum()
    gb = (b.pred_pos - b.finish).abs().groupby(b.raceId).sum()
    cnt = m.groupby("raceId").size()
    ids = gm.index.values
    gains = []
    for _ in range(n):
        s = rng.choice(ids, len(ids))
        gains.append((gb[s].sum() - gm[s].sum()) / cnt[s].sum())
    return [round(float(x), 3) for x in np.percentile(gains, [2.5, 97.5])]


def compute() -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    d = data.load()
    feat = features.build(d.history, d.standings, d.prior_starts)
    train, val, test = features.split(feat)
    params = _params()
    model = GridDeltaModel(**params).fit(pd.concat([train, val]))
    ranked = metrics.rank_within_race(test, model.predict(test))
    base = metrics.rank_within_race(test, metrics.baseline_score(test))
    ranked["retire_risk"] = model.predict_dnf(test)
    lo, hi = likely_range(ranked)
    ranked["range_lo"], ranked["range_hi"] = lo, hi

    fin = ranked[ranked.dnf == 0]
    by_season = {}
    for y in sorted(test.year.unique()):
        mm, bb = ranked[ranked.year == y], base[base.year == y]
        by_season[int(y)] = {"races": int(mm.raceId.nunique()),
                             "model": metrics.summarize(metrics.finishers_only(mm)),
                             "grid": metrics.summarize(metrics.finishers_only(bb))}
    dnf = ranked.dnf.astype(int).values
    k = int(dnf.sum())
    top = np.argsort(-ranked.retire_risk.values)[:k]
    deciles = pd.qcut(ranked.retire_risk.rank(method="first"), 5, labels=False)
    calib = ranked.groupby(deciles).agg(predicted=("retire_risk", "mean"), actual=("dnf", "mean")).round(3)
    res = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "train_seasons": [int(train.year.min()), int(val.year.max())],
        "test_seasons": [int(test.year.min()), int(test.year.max())],
        "test_races": int(test.raceId.nunique()), "test_rows": int(len(test)), "params": params,
        "everyone": {"model": metrics.summarize(ranked), "grid": metrics.summarize(base)},
        "finishers": {"model": metrics.summarize(metrics.finishers_only(ranked)),
                      "grid": metrics.summarize(metrics.finishers_only(base))},
        "gain_places_per_driver": round(float((base.pred_pos - base.finish).abs().mean()
                                              - (ranked.pred_pos - ranked.finish).abs().mean()), 3),
        "gain_95ci": _bootstrap_gain(ranked, base),
        "by_season_finishers": by_season,
        "retirements": {"n": k, "rate": round(float(dnf.mean()), 4),
                        "avg_risk_retired": round(float(ranked.retire_risk[dnf == 1].mean()), 4),
                        "avg_risk_finished": round(float(ranked.retire_risk[dnf == 0].mean()), 4),
                        "riskiest_share_retired": round(float(dnf[top].mean()), 4),
                        **metrics.dnf_metrics(ranked.retire_risk.values, dnf, float(pd.concat([train, val]).dnf.mean())),
                        "by_risk_fifth": calib.to_dict("records")},
        "likely_range": {"coverage_finishers": round(float(((fin.finish >= fin.range_lo) & (fin.finish <= fin.range_hi)).mean()), 4),
                         "avg_width": round(float((ranked.range_hi - ranked.range_lo + 1).mean()), 2)},
    }
    return res, ranked, base


def plot(res: dict, ranked: pd.DataFrame, base: pd.DataFrame) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 11, "axes.edgecolor": RULE, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False})
    out = config.ROOT / "docs"
    out.mkdir(exist_ok=True)
    files = []

    # 1) headline comparison on finishers, model vs grid
    fm, fg = res["finishers"]["model"], res["finishers"]["grid"]
    rows = [("Head-to-head order", "head_to_head_acc"), ("Points finish yes/no", "points_finish_acc"),
            ("Within 3 places", "within3_acc"), ("Podium yes/no", "podium_acc")]
    fig, ax = plt.subplots(figsize=(8.5, 3.6), dpi=150)
    y = np.arange(len(rows))
    h = 0.36
    ax.barh(y - h / 2 - 0.01, [fm[k] * 100 for _, k in rows], h, color=MODEL, label="Model")
    ax.barh(y + h / 2 + 0.01, [fg[k] * 100 for _, k in rows], h, color=GRID, label="Starting grid only")
    for i, (_, k) in enumerate(rows):
        ax.text(fm[k] * 100 + 0.6, i - h / 2, f"{fm[k]*100:.0f}%", va="center", fontsize=10, color=INK)
        ax.text(fg[k] * 100 + 0.6, i + h / 2, f"{fg[k]*100:.0f}%", va="center", fontsize=10, color=INK2)
    ax.set_yticks(y, [r for r, _ in rows]); ax.invert_yaxis()
    ax.set_xlim(50, 102); ax.set_xlabel("% correct, cars that finished")
    ax.grid(axis="x", color=RULE, lw=0.8); ax.set_axisbelow(True)
    ax.legend(loc="lower left", bbox_to_anchor=(0.62, 1.0), ncol=2, frameon=False, fontsize=10)
    ax.set_title(f"Held-out {res['test_seasons'][0]}–{res['test_seasons'][1]}: {res['test_races']} races", loc="left", fontsize=12)
    fig.tight_layout(); p = out / "results-accuracy.png"; fig.savefig(p); plt.close(fig); files.append(p)

    # 2) per-race position error among finishers, model minus grid
    fmr = metrics.race_metrics(metrics.finishers_only(ranked))
    fbr = metrics.race_metrics(metrics.finishers_only(base))
    diff = (fbr.set_index("raceId").position_mae - fmr.set_index("raceId").position_mae).reindex(fmr.raceId)
    fig, ax = plt.subplots(figsize=(8, 3.2), dpi=150)
    x = np.arange(len(diff))
    ax.bar(x, diff.values, 0.7, color=[MODEL if v >= 0 else GRID for v in diff.values])
    ax.axhline(0, color=INK2, lw=0.8)
    s25 = int((fmr.year == res["test_seasons"][0]).sum())
    ax.axvline(s25 - 0.5, color=RULE, lw=1)
    ax.text(s25 / 2, ax.get_ylim()[1], str(res["test_seasons"][0]), ha="center", va="top", color=INK2)
    ax.text(s25 + (len(x) - s25) / 2, ax.get_ylim()[1], str(res["test_seasons"][1]), ha="center", va="top", color=INK2)
    ax.set_xticks([]); ax.set_ylabel("places better than grid")
    won = int((diff > 0).sum()); tied = int((diff == 0).sum())
    ax.set_title(f"Per race (finishers): model closer than the grid in {won} of {len(diff)} races, level in {tied}",
                 loc="left", fontsize=12)
    ax.grid(axis="y", color=RULE, lw=0.8); ax.set_axisbelow(True)
    fig.tight_layout(); p = out / "results-per-race.png"; fig.savefig(p); plt.close(fig); files.append(p)
    res["per_race_finishers"] = {"model_better": won, "level": tied, "grid_better": int((diff < 0).sum())}

    # 3) retirement risk: predicted vs actual rate, by fifth of predicted risk
    cal = pd.DataFrame(res["retirements"]["by_risk_fifth"])
    fig, ax = plt.subplots(figsize=(8, 3.2), dpi=150)
    x = np.arange(len(cal))
    ax.bar(x - 0.19, cal.predicted * 100, 0.36, color=GRID, label="Predicted risk")
    ax.bar(x + 0.19, cal.actual * 100, 0.36, color=MODEL, label="Actually retired")
    for i, v in enumerate(cal.actual):
        ax.text(i + 0.19, v * 100 + 0.5, f"{v*100:.0f}%", ha="center", fontsize=10)
    ax.set_xticks(x, ["Lowest risk", "2nd", "3rd", "4th", "Highest risk"])
    ax.set_xlabel("Cars grouped into fifths by predicted retirement risk"); ax.set_ylabel("%")
    ax.legend(frameon=False, fontsize=10, loc="upper left")
    ax.set_title("Retirement risk: higher-rated cars do retire more, but no group is safe", loc="left", fontsize=12)
    ax.grid(axis="y", color=RULE, lw=0.8); ax.set_axisbelow(True)
    fig.tight_layout(); p = out / "results-retirements.png"; fig.savefig(p); plt.close(fig); files.append(p)
    return [str(f) for f in files]


def main():
    res, ranked, base = compute()
    files = plot(res, ranked, base)
    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (config.REPORT_DIR / "results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("finishers", "everyone", "gain_places_per_driver", "gain_95ci",
                                          "retirements", "likely_range", "per_race_finishers")}, indent=1))
    print("charts:", *files)


if __name__ == "__main__":
    main()
