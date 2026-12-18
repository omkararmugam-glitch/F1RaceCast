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
            "teammate_gap", "round", "street", "quali_gap", "teammate_quali_gap", "grid_penalty",
            "fp_gap", "teammate_fp_gap", "fp_vs_quali",
            # strategy / tyre wear (from pit-stop history) and weather (Open-Meteo, NaN when unknown)
            "circuit_stops", "team_pit5", "circuit_dnf", "rain", "air_temp", "drv_wet_gain",
            # long-run race pace from practice (FastF1, NaN when not cached)
            "longrun_gap", "teammate_longrun_gap"]
# Weekend-session features (qualifying and practice times). Only known when real timing exists;
# a second estimator covers rows without them (custom grids, uploads).
QUALI_FEATURES = ["quali_gap", "teammate_quali_gap", "grid_penalty", "fp_gap", "teammate_fp_gap", "fp_vs_quali",
                  "longrun_gap", "teammate_longrun_gap"]

FEATURE_LABELS = {
    "grid": "Grid slot", "grid_frac": "Grid slot (share of field)", "n_cars": "Field size", "drv_form5": "Driver finishes (last 5)",
    "drv_pts5": "Driver points (last 5)", "drv_dnf10": "Driver retirement rate", "drv_gain10": "Places gained (last 10)",
    "drv_rank": "Driver form vs field", "team_form5": "Team finishes (last 5)", "team_pts5": "Team points (last 5)",
    "team_dnf10": "Team retirement rate", "team_rank": "Team form vs field", "drv_circuit": "History at this circuit",
    "champ_pos": "Championship position", "experience": "Experience", "teammate_gap": "Grid vs team-mate", "round": "Round",
    "street": "Street circuit", "quali_gap": "Qualifying gap to pole", "teammate_quali_gap": "Qualifying gap to team-mate",
    "grid_penalty": "Grid penalty", "fp_gap": "Practice pace", "teammate_fp_gap": "Practice gap to team-mate",
    "fp_vs_quali": "Practice vs qualifying pace", "circuit_stops": "Tyre wear at this circuit (pit stops)",
    "team_pit5": "Team pit-stop speed", "circuit_dnf": "Retirements at this circuit", "rain": "Rain",
    "air_temp": "Air temperature", "drv_wet_gain": "Driver in wet races", "longrun_gap": "Long-run race pace (practice)",
    "teammate_longrun_gap": "Long-run pace vs team-mate"}

# Retirement-risk model (classifier for "does not finish")
# Logistic regression: retirements are mostly random, so a simple, well-calibrated model beats boosting here
DNF_FEATURES = ["grid", "grid_frac", "n_cars", "drv_dnf10", "team_dnf10", "circuit_dnf", "street", "experience",
                "team_rank", "drv_rank", "rain"]
# grid-position features are the starting point of every prediction, not a reason to move from it
NOT_EXPLAINED = ["grid", "grid_frac", "n_cars", "round"]

# Weather (Open-Meteo). The fetched history is cached in the package so every deploy trains on the same data.
WEATHER_CACHE = Path(__file__).resolve().parent / "assets" / "weather.csv"
WEATHER_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
WEATHER_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
WET_RACE_MM = 0.5            # rain over the race window above this = wet race

PARAM_GRID = [{"learning_rate": lr, "max_depth": d} for lr in (0.03, 0.05) for d in (3, 4)]

# Evaluation gate: a candidate is promoted only if all of these hold on the held-out test seasons
GATE = {
    "max_position_mae_vs_baseline": 0.0,   # must beat "finish = grid" by > 0 places
    "max_regression_vs_champion": 0.05,    # may not be worse than the current champion by more than this
    "min_spearman": 0.6,
}
ADMIN_TOKEN = os.environ.get("F1_ADMIN_TOKEN")   # if set, model promotion/rollback via the API needs it

# Monitoring thresholds
PSI_WARN, PSI_ALERT = 0.1, 0.25
PERF_ALERT_MAE_DELTA = 0.5          # live MAE worse than test MAE by this much => retrain
DRIFT_ALERT_FEATURES = 3            # this many features in PSI alert => investigate
DRIFT_EXCLUDE = ["round", "n_cars"]  # calendar position / field size shift by design, not data problems
