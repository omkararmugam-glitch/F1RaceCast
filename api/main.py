"""FastAPI backend: serves predictions, the model card, MLOps reports, and the frontend.

    uvicorn api.main:app --reload
"""
from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import f1predict
from f1predict import config
from f1predict.service import Predictor, read_report
from f1predict.upload import MAX_BYTES, UploadError

log = logging.getLogger("f1api")
app = FastAPI(title="F1 Race Predictor", version=f1predict.__version__)
FRONTEND = Path(__file__).resolve().parents[1] / "frontend"
PRED_LOG = config.REPORT_DIR / "prediction_log.jsonl"
STATE: dict = {}


def predictor() -> Predictor:
    if "p" not in STATE:
        try:
            STATE["p"] = Predictor()
        except RuntimeError as exc:
            raise HTTPException(503, str(exc)) from exc
    return STATE["p"]


@app.middleware("http")
async def timing(request: Request, call_next):
    t0 = time.perf_counter()
    resp = await call_next(request)
    resp.headers["X-Response-Time-ms"] = f"{(time.perf_counter() - t0) * 1000:.1f}"
    return resp


def log_prediction(kind: str, payload: dict, result: dict):
    PRED_LOG.parent.mkdir(parents=True, exist_ok=True)
    with PRED_LOG.open("a") as fh:
        fh.write(json.dumps({"ts": datetime.now(timezone.utc).isoformat(), "kind": kind,
                             "model_run_id": predictor().meta["run_id"], "request": payload,
                             "top3": [r["driverId"] for r in result["results"][:3]]}) + "\n")


# ---------------- schemas ----------------
class Entry(BaseModel):
    driverId: str
    constructorId: str
    grid: int = Field(ge=1, le=30)


class CustomRace(BaseModel):
    circuitId: str
    entries: list[Entry] = Field(min_length=2, max_length=30)


class UpcomingRace(BaseModel):
    entries: list[Entry] | None = Field(default=None, min_length=2, max_length=30)


class Challenger(BaseModel):
    learning_rate: float = Field(0.05, gt=0, le=0.5)
    max_depth: int = Field(3, ge=2, le=8)


def check_admin(token: str | None):
    if config.ADMIN_TOKEN and token != config.ADMIN_TOKEN:
        raise HTTPException(403, "admin token required (X-Admin-Token header)")


# ---------------- endpoints ----------------
@app.get("/api/health")
def health():
    p = STATE.get("p")
    return {"status": "ok", "model_loaded": p is not None, "model_run_id": p.meta["run_id"] if p else None}


@app.get("/api/model")
def model_card():
    return predictor().model_card()


@app.get("/api/seasons")
def seasons():
    return predictor().seasons()


@app.get("/api/seasons/{year}/races")
def races(year: int):
    return predictor().races(year)


@app.get("/api/races/{year}/{rnd}/prediction")
def race_prediction(year: int, rnd: int):
    try:
        res = predictor().predict_race(year, rnd)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    log_prediction("race", {"year": year, "round": rnd}, res)
    return res


@app.get("/api/entry-list")
def entry_list():
    return predictor().entry_list()


@app.post("/api/predict")
def predict(body: CustomRace):
    grids = [e.grid for e in body.entries]
    if len(set(grids)) != len(grids):
        raise HTTPException(422, "each grid position can only be used once")
    if len({e.driverId for e in body.entries}) != len(body.entries):
        raise HTTPException(422, "each driver can only appear once")
    res = predictor().predict_custom(body.circuitId, [e.model_dump() for e in body.entries])
    log_prediction("custom", body.model_dump(), res)
    return res


@app.post("/api/evaluate")
async def evaluate_dataset(request: Request):
    """Score the model on an uploaded CSV (send the file as the raw request body).
    With a finish column you get accuracy vs. the grid-only baseline; without it, predictions only."""
    raw = await request.body()
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, f"file is larger than {MAX_BYTES // 1_000_000} MB")
    try:
        res = predictor().evaluate_upload(raw)
    except UploadError as exc:
        raise HTTPException(422, str(exc)) from exc
    PRED_LOG.parent.mkdir(parents=True, exist_ok=True)
    with PRED_LOG.open("a") as fh:
        fh.write(json.dumps({"ts": datetime.now(timezone.utc).isoformat(), "kind": "dataset", "model_run_id": predictor().meta["run_id"],
                             "request": {"races": res["n_races"], "rows": res["n_rows"]},
                             "top3": [], "position_mae": res.get("model", {}).get("position_mae")}) + "\n")
    return res


@app.get("/api/sample-dataset", response_class=PlainTextResponse)
def sample_dataset():
    return PlainTextResponse(predictor().sample_dataset(), media_type="text/csv",
                             headers={"Content-Disposition": "attachment; filename=f1_sample_dataset.csv"})


@app.get("/api/simulate")
def simulate_season(year: int, after_round: int, n: int = 2000):
    """Championship odds: play the rest of `year` after `after_round` n times."""
    from f1predict.simulate import SimError
    try:
        return predictor().simulate(year, after_round, n)
    except SimError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/api/upcoming")
def upcoming():
    """Races without results yet, including next season from the announced calendar."""
    p = predictor()
    up = p.upcoming()
    return {"races": up, "projected_grid": p.projected_grid(up[0]["year"] if up else None)}


@app.post("/api/upcoming/{race_id}/prediction")
def upcoming_prediction(race_id: int, body: UpcomingRace | None = None):
    entries = [e.model_dump() for e in body.entries] if body and body.entries else None
    try:
        res = predictor().predict_upcoming(race_id, entries)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    log_prediction("upcoming", {"raceId": race_id}, res)
    return res


@app.get("/api/live-record")
def live_record():
    """Track record on real races: predictions saved before each race, scored after it."""
    return predictor().live_record()


@app.get("/api/models")
def models():
    """Every served or challenger model with its held-out test metrics, for side-by-side comparison."""
    return predictor().models()


@app.post("/api/models/{run_id}/promote")
def promote_model(run_id: str, x_admin_token: str | None = Header(default=None)):
    """One-click rollback / promotion: serve this model. The previous champion is archived."""
    check_admin(x_admin_token)
    from f1predict.registry import RegistryError
    try:
        return predictor().promote(run_id)
    except RegistryError as exc:
        raise HTTPException(409, str(exc)) from exc


@app.post("/api/models/challenger")
def train_challenger(body: Challenger, x_admin_token: str | None = Header(default=None)):
    """Train a challenger with the given settings and keep it for comparison (not promoted)."""
    check_admin(x_admin_token)
    from f1predict import train
    r = train.run(params=body.model_dump(), promote="never")
    return {"run_id": r["run_id"], "candidate": r["candidate"], "gate": r["gate"]}


@app.get("/api/mlops/evaluation")
def evaluation():
    return read_report("evaluation.json") or {}


@app.get("/api/mlops/monitoring")
def monitoring():
    return read_report("monitoring.json") or {}


@app.get("/api/mlops/test-races")
def test_races():
    p = config.REPORT_DIR / "test_race_metrics.csv"
    return pd.read_csv(p).round(3).to_dict("records") if p.exists() else []


@app.get("/api/mlops/runs")
def runs(limit: int = 20):
    """Training runs from the MLflow tracking server (top-level runs only)."""
    import mlflow
    mlflow.set_tracking_uri(config.MLFLOW_URI)
    exp = mlflow.get_experiment_by_name(config.EXPERIMENT)
    if exp is None:
        return []
    df = mlflow.search_runs([exp.experiment_id], filter_string="tags.model_type != ''", max_results=limit,
                            order_by=["start_time DESC"])
    cols = {"run_id": "run_id", "start_time": "start_time", "tags.data_latest": "data_latest",
            "metrics.test_position_mae": "position_mae", "metrics.baseline_position_mae": "baseline_mae",
            "metrics.test_spearman": "spearman", "metrics.test_top10_hit": "top10_hit", "metrics.gate_passed": "gate_passed"}
    df = df[[c for c in cols if c in df]].rename(columns=cols)
    df["start_time"] = df.start_time.astype(str)
    return json.loads(df.to_json(orient="records"))


@app.get("/api/mlops/prediction-log")
def prediction_log(limit: int = 20):
    if not PRED_LOG.exists():
        return {"total": 0, "recent": []}
    lines = PRED_LOG.read_text().splitlines()
    return {"total": len(lines), "recent": [json.loads(x) for x in lines[-limit:]][::-1]}


@app.post("/api/admin/reload")
def reload_model():
    """Hot-reload the champion model after `f1predict.train` promoted a new one."""
    STATE.pop("p", None)
    return {"reloaded": True, "model_run_id": predictor().meta["run_id"]}


app.mount("/static", StaticFiles(directory=FRONTEND), name="static")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(FRONTEND / "index.html")
