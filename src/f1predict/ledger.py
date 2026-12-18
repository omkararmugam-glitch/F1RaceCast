"""Live track record: predictions saved *before* each race, scored once the real result arrives.

    python -m f1predict.ledger            # score finished races, then snapshot the next races
    python -m f1predict.ledger snapshot   # only save predictions for upcoming races
    python -m f1predict.ledger score      # only print the track record

The ledger (reports/forecasts/ledger.csv) is append-only and committed by the weekly workflow, so git
history proves every prediction existed before its race. Two scores per race:

* **pre-qualifying**: the saved forecast exactly as it was made (projected grid, then-current model),
  compared with "everyone finishes in their projected-grid order".
* **race-day**: the real starting grid fed to the newest stored model whose training data ends
  before the race, compared with "everyone finishes where they started".

Only drivers that appear in both the forecast and the result are scored (line-ups change between seasons).
"""
from __future__ import annotations

import argparse
import json
import logging
from datetime import date, datetime, timezone

import joblib
import pandas as pd

from . import config, metrics

log = logging.getLogger("f1predict.ledger")
LEDGER = config.REPORT_DIR / "forecasts" / "ledger.csv"
SNAPSHOT_NEXT = 3          # races snapshotted on each run (plus any upcoming race with no snapshot yet)


def load() -> pd.DataFrame:
    return pd.read_csv(LEDGER) if LEDGER.exists() else pd.DataFrame()


def snapshot(p, today: date | None = None, next_n: int = SNAPSHOT_NEXT) -> int:
    """Save the current prediction for upcoming races. Returns the number of races saved."""
    today = today or date.today()
    led = load()
    done_before = set(zip(led.year, led["round"])) if len(led) else set()
    made = today.isoformat()
    upcoming = [r for r in p.upcoming() if r["date"] > made]
    rows = []
    for i, race in enumerate(upcoming):
        key = (race["year"], race["round"])
        if i >= next_n and key in done_before:
            continue
        if len(led) and ((led.year == key[0]) & (led["round"] == key[1]) & (led.made_at == made)).any():
            continue                      # already saved today
        res = p.predict_upcoming(race["raceId"])
        for r in res["results"]:
            rows.append({"made_at": made, "year": race["year"], "round": race["round"], "race_date": race["date"],
                         "race": race["name"], "circuitId": race["circuitId"], "model_run_id": p.meta["run_id"],
                         "data_cutoff": f"{p.meta['data']['latest_year']}-R{p.meta['data']['latest_round']}",
                         "driverId": r["driverId"], "constructorId": r["constructorId"], "grid": r["grid"],
                         "predicted_position": r["predicted_position"], "predicted_points": r["predicted_points"],
                         "retire_risk": r["retire_risk"]})
    if rows:
        LEDGER.parent.mkdir(parents=True, exist_ok=True)
        out = pd.concat([led, pd.DataFrame(rows)], ignore_index=True) if len(led) else pd.DataFrame(rows)
        out.to_csv(LEDGER, index=False)
    return len({(r["year"], r["round"]) for r in rows})


def _models_before(year: int, rnd: int):
    """Newest stored model whose training data ends before (year, round) - it cannot have seen the race."""
    from .train import ARCHIVE, CANDIDATES, PROD, is_compatible
    best = None
    for path in [PROD] + [d for root in (ARCHIVE, CANDIDATES) if root.exists() for d in root.iterdir()]:
        mp = path / "metadata.json"
        if not mp.exists():
            continue
        meta = json.loads(mp.read_text())
        cut = (meta.get("data") or {})
        cut = (int(cut.get("latest_year", 9999)), int(cut.get("latest_round", 99)))
        if cut >= (year, rnd) or (best and cut <= best[0]):
            continue
        try:
            model = joblib.load(path / "model.joblib")
        except Exception:
            continue
        if is_compatible(model, meta):
            best = (cut, model, meta.get("run_id", path.name))
    return best


def _frame(df: pd.DataFrame, pred_col: str) -> pd.DataFrame:
    f = df.copy()
    f["pred_pos"] = f.groupby("raceId")[pred_col].rank(method="first").astype(int)
    f["pred_pts"] = f.pred_pos.map(config.POINTS).fillna(0)
    return f


def score(p) -> dict:
    """Score every ledger race that now has a result."""
    led = load()
    out = {"races": [], "pre_qualifying": None, "race_day": None, "pending": 0, "snapshots": 0,
           "first_snapshot": None, "updated_at": datetime.now(timezone.utc).isoformat()}
    if led.empty:
        return out
    out["snapshots"] = int(led.groupby(["year", "round", "made_at"]).ngroups)
    out["first_snapshot"] = str(led.made_at.min())
    done = p.feat[p.feat.finish.notna()]
    pre_frames, day_frames = [], []
    for (year, rnd), g in led.groupby(["year", "round"]):
        actual = done[(done.year == year) & (done["round"] == rnd)]
        if actual.empty:
            out["pending"] += 1
            continue
        race_date = str(actual.date.iloc[0])[:10]
        g = g[g.made_at < race_date]
        if g.empty or actual.circuitId.iloc[0] != g.circuitId.iloc[0]:
            continue                       # no forecast made in time, or the calendar changed
        g = g[g.made_at == g.made_at.max()]
        m = g.merge(actual[["driverId", "raceId", "year", "round", "finish", "pts", "dnf", "grid"]],
                    on="driverId", suffixes=("_pred", ""))
        if len(m) < 5:
            continue
        pre = _frame(m, "predicted_position")
        pre_base = _frame(m, "grid_pred")
        row = {"year": int(year), "round": int(rnd), "race": g.race.iloc[0], "date": race_date,
               "forecast_made": g.made_at.iloc[0], "drivers_scored": int(len(m)), "drivers_in_race": int(len(actual)),
               "pre_qualifying": metrics.summarize(pre), "pre_qualifying_baseline": metrics.summarize(pre_base),
               "predicted_winner": g.loc[g.predicted_position.idxmin(), "driverId"],
               "actual_winner": actual.loc[actual.finish.idxmin(), "driverId"]}
        pre_frames.append((pre, pre_base))
        found = _models_before(int(year), int(rnd))
        if found:
            _, model, run_id = found
            day = metrics.rank_within_race(actual, model.predict(actual))
            base = metrics.rank_within_race(actual, metrics.baseline_score(actual))
            row.update(race_day=metrics.summarize(day), race_day_baseline=metrics.summarize(base), race_day_model=run_id)
            day_frames.append((day, base))
        out["races"].append(row)
    if pre_frames:
        out["pre_qualifying"] = {"model": metrics.summarize(pd.concat([a for a, _ in pre_frames])),
                                 "baseline": metrics.summarize(pd.concat([b for _, b in pre_frames])),
                                 "baseline_name": "projected-grid order"}
    if day_frames:
        out["race_day"] = {"model": metrics.summarize(pd.concat([a for a, _ in day_frames])),
                           "baseline": metrics.summarize(pd.concat([b for _, b in day_frames])),
                           "baseline_name": "finish = starting grid"}
    out["races"].sort(key=lambda r: (r["year"], r["round"]), reverse=True)
    return out


def main():
    logging.basicConfig(level=logging.INFO)
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("action", nargs="?", default="all", choices=["all", "snapshot", "score"])
    args = a.parse_args()
    from .service import Predictor
    p = Predictor()
    if args.action in ("all", "score"):
        rec = score(p)
        (config.REPORT_DIR / "forecasts").mkdir(parents=True, exist_ok=True)
        (config.REPORT_DIR / "forecasts" / "live_record.json").write_text(json.dumps(rec, indent=2, default=str))
        print(f"scored {len(rec['races'])} race(s), {rec['pending']} waiting for results")
    if args.action in ("all", "snapshot"):
        print(f"saved forecasts for {snapshot(p)} race(s) in {LEDGER}")


if __name__ == "__main__":
    main()
