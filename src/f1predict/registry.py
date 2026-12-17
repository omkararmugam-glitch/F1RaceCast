"""Model comparison and one-click rollback.

Every model that was ever served (models/production + models/archive) or trained as a challenger
(models/candidates) keeps its evaluation report. `versions()` lines them up side by side;
`promote(run_id)` makes any compatible one the served champion (the old champion is archived, so
the step can always be undone the same way). Each change is logged to reports/model_events.jsonl.
"""
from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import joblib

from . import config
from .train import ARCHIVE, CANDIDATES, PROD, install, is_compatible

METRICS = ["head_to_head_finishers_acc", "head_to_head_acc", "position_mae", "points_finish_acc", "podium_acc",
           "winner_hit", "spearman", "dnf_brier", "dnf_auc"]


class RegistryError(ValueError):
    pass


def _dirs() -> list[tuple[str, Path]]:
    out = [("champion", PROD)] if (PROD / "metadata.json").exists() else []
    for status, root in (("challenger", CANDIDATES), ("archived", ARCHIVE)):
        if root.exists():
            out += [(status, p) for p in sorted(root.iterdir()) if (p / "metadata.json").exists()]
    return out


def _compatible(path: Path, meta: dict) -> bool:
    if meta.get("features") is not None and list(meta["features"]) != list(config.FEATURES):
        return False
    try:
        return is_compatible(joblib.load(path / "model.joblib"), meta)
    except Exception:
        return False


def versions() -> list[dict]:
    rows = []
    for status, path in _dirs():
        meta = json.loads((path / "metadata.json").read_text())
        cand = meta.get("candidate", {})
        rows.append({"run_id": meta.get("run_id", path.name), "status": status,
                     "model_version": meta.get("model_version"), "created_at": meta.get("created_at"),
                     "params": meta.get("params"), "gate_passed": (meta.get("gate") or {}).get("passed"),
                     "test_seasons": meta.get("test_seasons"),
                     "metrics": {k: cand.get(k) for k in METRICS},
                     "baseline": {k: (meta.get("baseline") or {}).get(k) for k in METRICS},
                     "compatible": _compatible(path, meta)})
    order = {"champion": 0, "challenger": 1, "archived": 2}
    rows.sort(key=lambda r: (order[r["status"]], -(datetime.fromisoformat(r["created_at"]).timestamp() if r["created_at"] else 0)))
    return rows


def promote(run_id: str, reason: str = "manual") -> dict:
    """Serve the model `run_id` (rollback to an archived champion, or promote a challenger)."""
    found = {p.name: (s, p) for s, p in _dirs() if s != "champion"}
    champ = next((v for v in versions() if v["status"] == "champion"), None)
    if champ and champ["run_id"] == run_id:
        raise RegistryError("that model is already the champion")
    if run_id not in found:
        raise RegistryError(f"unknown model {run_id}")
    status, path = found[run_id]
    meta = json.loads((path / "metadata.json").read_text())
    if not _compatible(path, meta):
        raise RegistryError("this model was trained by older code (different features) and cannot be served")
    tmp = path.parent / f".promoting-{run_id}"
    shutil.move(str(path), tmp)
    meta.update(promoted=True, status="champion", promoted_at=datetime.now(timezone.utc).isoformat())
    (tmp / "metadata.json").write_text(json.dumps(meta, indent=2))
    install(tmp)
    if meta.get("model_version"):
        try:
            import mlflow
            mlflow.set_tracking_uri(config.MLFLOW_URI)
            mlflow.MlflowClient().set_registered_model_alias(config.REGISTERED_MODEL, "champion", meta["model_version"])
        except Exception:
            pass        # the files are what gets served; the registry alias is bookkeeping
    event = {"at": datetime.now(timezone.utc).isoformat(), "action": "rollback" if status == "archived" else "promote",
             "run_id": run_id, "previous": champ["run_id"] if champ else None, "reason": reason}
    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.REPORT_DIR / "model_events.jsonl", "a") as f:
        f.write(json.dumps(event) + "\n")
    return event


def events(limit: int = 20) -> list[dict]:
    p = config.REPORT_DIR / "model_events.jsonl"
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text().splitlines()[-limit:]][::-1]
