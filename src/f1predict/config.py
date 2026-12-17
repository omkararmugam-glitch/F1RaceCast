"""Central configuration. Override paths with environment variables in Docker / CI."""
import os
from pathlib import Path


ROOT = Path(os.environ.get("F1_ROOT", Path(__file__).resolve().parents[2]))
DATA_DIR = Path(os.environ.get("F1_DATA_DIR", ROOT / "data"))
MODEL_DIR = Path(os.environ.get("F1_MODEL_DIR", ROOT / "models"))
REPORT_DIR = Path(os.environ.get("F1_REPORT_DIR", ROOT / "reports"))
MLFLOW_URI = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}")
EXPERIMENT = "f1-race-predictor"
REGISTERED_MODEL = "f1-race-predictor"

F1DB_URL = "https://github.com/f1db/f1db/releases/latest/download/f1db-csv.zip"

START_YEAR = 2014            # hybrid era
VAL_YEARS = 1                # season(s) before the test window, used for tuning
TEST_YEARS = 2               # most recent seasons held out for the evaluation gate

# Points for a race finish (no sprint races, no fastest-lap bonus)
POINTS = {1: 25, 2: 18, 3: 15, 4: 12, 5: 10, 6: 8, 7: 6, 8: 4, 9: 2, 10: 1}

FEATURES = ["grid", "grid_frac", "n_cars", "drv_form5", "drv_pts5", "drv_dnf10", "drv_gain10", "drv_rank",
            "team_form5", "team_pts5", "team_dnf10", "team_rank", "drv_circuit", "champ_pos", "experience",
            "teammate_gap", "round", "street", "quali_gap", "teammate_quali_gap", "grid_penalty"]
# only known when real qualifying times exist; a second estimator covers rows without them
QUALI_FEATURES = ["quali_gap", "teammate_quali_gap", "grid_penalty"]

PARAM_GRID = [{"learning_rate": lr, "max_depth": d} for lr in (0.03, 0.05) for d in (3, 4)]

# Evaluation gate: a candidate is promoted only if all of these hold on the held-out test seasons
GATE = {
    "max_position_mae_vs_baseline": 0.0,   # must beat "finish = grid" by > 0 places
    "max_regression_vs_champion": 0.05,    # may not be worse than the current champion by more than this
    "min_spearman": 0.6,
}

# Monitoring thresholds
PSI_WARN, PSI_ALERT = 0.1, 0.25
PERF_ALERT_MAE_DELTA = 0.5          # live MAE worse than test MAE by this much => retrain
DRIFT_ALERT_FEATURES = 3            # this many features in PSI alert => investigate
DRIFT_EXCLUDE = ["round", "n_cars"]  # calendar position / field size shift by design, not data problems
