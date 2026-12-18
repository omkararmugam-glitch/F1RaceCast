"""Production monitoring: feature drift (PSI) and live accuracy on races the champion has not seen.

    python -m f1predict.monitor [--refresh-data] [--fail-on-alert]
"""
from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import config, data, features, metrics
from .train import PROD, current_champion

log = logging.getLogger("f1predict.monitor")


def psi(ref: pd.Series, cur: pd.Series, bins: int = 10) -> float:
    """Population Stability Index between a reference and a current sample."""
    ref, cur = pd.Series(ref).dropna(), pd.Series(cur).dropna()
    if len(ref) < 10 or len(cur) < 5:
        return 0.0
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        edges = np.unique(np.concatenate([[ref.min()], [ref.median()], [ref.max()]]))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / max(len(cur), 1)
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


def run(window_races: int = 10, refresh: bool = False) -> dict:
    model, meta = current_champion()
    if model is None:
        raise SystemExit("no production model - run `python -m f1predict.train` first")
    data.download(force=refresh)
    d = data.load()
    feat = features.build(d.history, d.standings, d.prior_starts)
    done = feat[feat.finish.notna()]
    recent_ids = done.drop_duplicates("raceId").raceId.tail(window_races)
    current = done[done.raceId.isin(recent_ids)]
    reference = pd.read_csv(PROD / "reference_features.csv")

    drift = []
    for f in [f for f in config.FEATURES if f not in config.DRIFT_EXCLUDE]:
        if f not in reference or reference[f].notna().sum() == 0 or current[f].notna().sum() == 0:
            continue            # feature not available yet (e.g. weather before the cache is filled)
        v = psi(reference[f], current[f])
        drift.append({"feature": f, "psi": round(v, 4), "ref_mean": round(float(reference[f].mean()), 3),
                      "cur_mean": round(float(current[f].mean()), 3),
                      "status": "alert" if v >= config.PSI_ALERT else "warn" if v >= config.PSI_WARN else "ok"})

    # live performance: races newer than the data the champion was trained on
    cut = meta["data"]
    live = done[(done.year > cut["latest_year"]) | ((done.year == cut["latest_year"]) & (done["round"] > cut["latest_round"]))]
    live_m = metrics.summarize(metrics.rank_within_race(live, model.predict(live))) if len(live) else None
    test_m = meta["candidate"]
    perf_alert = bool(live_m and live_m["position_mae"] > test_m["position_mae"] + config.PERF_ALERT_MAE_DELTA)

    n_alert = sum(x["status"] == "alert" for x in drift)
    if perf_alert:
        status, action = "alert", "retrain: live accuracy is worse than the evaluation promised"
    elif n_alert >= config.DRIFT_ALERT_FEATURES:
        status, action = "warn", "investigate: recent races look different from the training data"
    elif n_alert or any(x["status"] == "warn" for x in drift):
        status, action = "warn", "watch: mild drift in some features"
    else:
        status, action = "ok", "none"
    report = {"created_at": datetime.now(timezone.utc).isoformat(), "status": status, "recommendation": action,
              "window": {"races": int(current.raceId.nunique()),
                         "from": f"{int(current.year.min())} R{int(current['round'].min())}"},
              "model_run_id": meta["run_id"], "model_trained_through": cut,
              "drift": sorted(drift, key=lambda x: -x["psi"]),
              "live_performance": {"races": int(live.raceId.nunique()), "metrics": live_m,
                                   "expected_position_mae": test_m["position_mae"], "alert": perf_alert}}
    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (config.REPORT_DIR / "monitoring.json").write_text(json.dumps(report, indent=2))
    return report


def main():
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--refresh-data", action="store_true")
    p.add_argument("--window", type=int, default=10)
    p.add_argument("--fail-on-alert", action="store_true")
    a = p.parse_args()
    r = run(a.window, a.refresh_data)
    print(json.dumps({k: r[k] for k in ("status", "recommendation", "window", "live_performance")}, indent=2))
    if a.fail_on_alert and r["status"] == "alert":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
