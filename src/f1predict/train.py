"""Training pipeline with MLflow tracking, an evaluation gate and model promotion.

    python -m f1predict.train            # train, evaluate, promote if the gate passes
    python -m f1predict.train --dry-run  # train and evaluate only
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import joblib
import mlflow
import pandas as pd
from sklearn.inspection import permutation_importance

from . import config, data, features, metrics
from .model import GridDeltaModel

log = logging.getLogger("f1predict.train")
PROD = config.MODEL_DIR / "production"
ARCHIVE = config.MODEL_DIR / "archive"          # earlier champions (for comparison and rollback)
CANDIDATES = config.MODEL_DIR / "candidates"    # challengers that were trained but not promoted


def current_champion():
    meta = PROD / "metadata.json"
    if not meta.exists():
        return None, None
    return joblib.load(PROD / "model.joblib"), json.loads(meta.read_text())


def champion_is_stale() -> bool:
    """True when the saved model was trained by older code (different features or model layout),
    e.g. on a long-running Streamlit Cloud container after a git push."""
    model, meta = current_champion()
    if model is None:
        return True
    try:
        return not is_compatible(model, meta)
    except Exception:
        return True


def is_compatible(model, meta: dict) -> bool:
    """Can this saved model be served by the current code (same features, same model layout)?"""
    try:
        return list(model.features) == list(config.FEATURES) and hasattr(model, "est_noquali") \
            and list(getattr(model, "dnf_features", [])) == list(config.DNF_FEATURES) \
            and "head_to_head_finishers_acc" in meta.get("candidate", {})
    except Exception:
        return False


def evaluation_gate(candidate: dict, baseline: dict, champion: dict | None) -> dict:
    checks = {
        "beats_grid_baseline": candidate["position_mae"] < baseline["position_mae"] - config.GATE["max_position_mae_vs_baseline"],
        "min_rank_correlation": candidate["spearman"] >= config.GATE["min_spearman"],
        "beats_grid_head_to_head": candidate.get("head_to_head_finishers_acc", 1) > baseline.get("head_to_head_finishers_acc", 0),
        # retirement-risk model must be better calibrated than always guessing the historical retirement rate
        "retirement_model_beats_base_rate": candidate.get("dnf_brier", 0) < candidate.get("dnf_brier_base_rate", 1),
    }
    if champion is not None:
        checks["no_regression_vs_champion"] = candidate["position_mae"] <= champion["position_mae"] + config.GATE["max_regression_vs_champion"]
    return {"passed": all(checks.values()), "checks": checks}


def run(dry_run: bool = False, force_download: bool = False, params: dict | None = None,
        promote: str = "gate") -> dict:
    """promote: "gate" = become champion if the gate passes, "never" = keep as a challenger in
    models/candidates/ for side-by-side comparison (it can be promoted later with one click)."""
    manifest = data.download(force=force_download)
    d = data.load()
    feat = features.build(d.history, d.standings, d.prior_starts)
    train, val, test = features.split(feat)
    reference = pd.concat([train, val])

    mlflow.set_tracking_uri(config.MLFLOW_URI)
    mlflow.set_experiment(config.EXPERIMENT)
    with mlflow.start_run(run_name=datetime.now(timezone.utc).strftime("train-%Y%m%d-%H%M%S")) as run:
        mlflow.set_tags({"data_latest": f"{manifest['latest_year']}-R{manifest['latest_round']}",
                         "model_type": "GridDeltaModel/HistGradientBoosting"})
        mlflow.log_params({"start_year": config.START_YEAR, "train_races": train.raceId.nunique(),
                           "val_races": val.raceId.nunique(), "test_races": test.raceId.nunique(),
                           "test_seasons": f"{int(test.year.min())}-{int(test.year.max())}",
                           "features": ",".join(config.FEATURES)})

        # 1) hyper-parameter search on the validation season (nested runs), unless params were given
        best = (None, params) if params else None
        for trial in ([] if params else config.PARAM_GRID):
            with mlflow.start_run(run_name=f"lr{trial['learning_rate']}-d{trial['max_depth']}", nested=True):
                m = GridDeltaModel(**trial).fit(train)
                s = metrics.summarize(metrics.rank_within_race(val, m.predict(val)))
                mlflow.log_params(trial); mlflow.log_metrics({f"val_{k}": v for k, v in s.items()})
                if best is None or s["position_mae"] < best[0]:
                    best = (s["position_mae"], trial)
        params = best[1]
        mlflow.log_params({f"best_{k}": v for k, v in params.items()})

        # 2) fit on train+val, evaluate on held-out test seasons vs baseline and current champion
        cand = GridDeltaModel(**params).fit(reference)
        cand_ranked = metrics.rank_within_race(test, cand.predict(test))
        cand_m = metrics.summarize(cand_ranked)
        cand_m.update(metrics.dnf_metrics(cand.predict_dnf(test), test.dnf.values, float(reference.dnf.mean())))
        cand_m["rain_coverage"] = round(float(feat.loc[feat.finish.notna(), "rain"].notna().mean()), 3)
        base_m = metrics.summarize(metrics.rank_within_race(test, metrics.baseline_score(test)))
        # The served champion was refit on all seasons (test included), so scoring it on the test
        # seasons would be leaked. Instead re-fit the champion's recipe on exactly the same split.
        _, champ_meta = current_champion()
        champ_m = None
        if champ_meta is not None and champ_meta.get("params"):
            champ = GridDeltaModel(**champ_meta["params"]).fit(reference)
            champ_m = metrics.summarize(metrics.rank_within_race(test, champ.predict(test)))
        gate = evaluation_gate(cand_m, base_m, champ_m)
        mlflow.log_metrics({f"test_{k}": v for k, v in cand_m.items()})
        mlflow.log_metrics({f"baseline_{k}": v for k, v in base_m.items()})
        if champ_m:
            mlflow.log_metrics({f"champion_{k}": v for k, v in champ_m.items()})
        mlflow.log_metric("gate_passed", int(gate["passed"]))

        pi = permutation_importance(cand.est, test[config.FEATURES], test.finish - test.grid, n_repeats=5,
                                    random_state=0, scoring="neg_mean_absolute_error")
        importance = dict(sorted(zip(config.FEATURES, map(float, pi.importances_mean)), key=lambda kv: -kv[1]))

        report = {"run_id": run.info.run_id, "created_at": datetime.now(timezone.utc).isoformat(),
                  "data": manifest, "params": params, "features": list(config.FEATURES), "test_seasons": [int(test.year.min()), int(test.year.max())],
                  "candidate": cand_m, "baseline": base_m, "champion": champ_m, "gate": gate,
                  "feature_importance": importance}
        config.REPORT_DIR.mkdir(parents=True, exist_ok=True)
        (config.REPORT_DIR / "evaluation.json").write_text(json.dumps(report, indent=2))
        per_race = metrics.race_metrics(cand_ranked)
        base_race = metrics.race_metrics(metrics.rank_within_race(test, metrics.baseline_score(test)))
        per_race["baseline_position_mae"] = base_race.position_mae.values
        per_race.to_csv(config.REPORT_DIR / "test_race_metrics.csv", index=False)
        mlflow.log_artifacts(str(config.REPORT_DIR), artifact_path="reports")
        mlflow.log_dict(importance, "feature_importance.json")

        # 3) promote: refit on ALL seasons with results, register in MLflow, export for serving
        report["promoted"] = False
        keep = promote == "never"
        if not dry_run and (gate["passed"] or keep):
            final = GridDeltaModel(**params).fit(feat[feat.finish.notna()])
            info = mlflow.sklearn.log_model(final.est, name="model", input_example=test[config.FEATURES].head(3).astype(float),
                                            registered_model_name=config.REGISTERED_MODEL,
                                            # we trained this model in this run, so its tree type is trusted
                                            skops_trusted_types=["sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"])
            report["model_version"] = int(info.registered_model_version)
            tmp = Path(tempfile.mkdtemp())
            joblib.dump(final, tmp / "model.joblib")
            # reference feature distribution for drift monitoring = exactly what the served model was trained on
            feat.loc[feat.finish.notna(), config.FEATURES].to_csv(tmp / "reference_features.csv", index=False)
            if keep:
                report["status"] = "candidate"
                (tmp / "metadata.json").write_text(json.dumps({**report, "position_mae": cand_m["position_mae"]}, indent=2))
                CANDIDATES.mkdir(parents=True, exist_ok=True)
                shutil.move(str(tmp), CANDIDATES / run.info.run_id)
            else:
                mlflow.MlflowClient().set_registered_model_alias(config.REGISTERED_MODEL, "champion", report["model_version"])
                report.update(promoted=True)
                (tmp / "metadata.json").write_text(json.dumps({**report, "position_mae": cand_m["position_mae"]}, indent=2))
                install(tmp)
        (config.REPORT_DIR / "evaluation.json").write_text(json.dumps(report, indent=2))
    log.info("gate %s | candidate %s | baseline %s", "PASSED" if gate["passed"] else "FAILED", cand_m, base_m)
    return report


def install(src: Path) -> None:
    """Make the model in `src` the served champion; the current champion moves to the archive."""
    if PROD.exists():
        old = json.loads((PROD / "metadata.json").read_text()).get("run_id", "unknown") if (PROD / "metadata.json").exists() else "unknown"
        target = ARCHIVE / old
        ARCHIVE.mkdir(parents=True, exist_ok=True)
        shutil.rmtree(target, ignore_errors=True)
        shutil.move(str(PROD), target)
    PROD.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), PROD)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run", action="store_true", help="evaluate only, do not promote")
    p.add_argument("--refresh-data", action="store_true", help="re-download the latest F1DB release")
    p.add_argument("--challenger", action="store_true", help="keep as a challenger instead of promoting")
    p.add_argument("--fail-on-gate", action="store_true", help="exit 1 if the evaluation gate fails (CI)")
    a = p.parse_args()
    report = run(dry_run=a.dry_run, force_download=a.refresh_data, promote="never" if a.challenger else "gate")
    print(json.dumps({k: report[k] for k in ("candidate", "baseline", "champion", "gate", "promoted")}, indent=2))
    if a.fail_on_gate and not report["gate"]["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
