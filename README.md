# 🏁 F1RaceCast

**Predicts every driver's finishing position and points for a Formula 1 race, explains each call, and runs
the model like a production service:** experiment tracking, a model registry, an evaluation gate, drift
monitoring, one-click rollback and weekly retraining.

**Live demo:** _Streamlit link coming soon_ · **Stack:** Python, scikit-learn, FastAPI, Streamlit, MLflow, Docker, GitHub Actions

![Race predictions](docs/screenshot-race.png)

## Highlights

- **83% head-to-head accuracy.** Pick any two drivers who both finish: the model calls who finishes ahead
  83% of the time, against 81% for the starting grid. Measured on all 47 races of 2025–2026, which the
  model never trained on.
- **2.16 places average error for finishers** (grid alone: 2.44), and closer than the grid in 32 of 47 races.
- **Retirements handled honestly.** Crashes and failures are scored separately, every car gets a retirement
  risk, and every prediction comes with a likely finishing range.
- **Explains itself.** Each prediction lists the factors that move a driver up ▲ or down ▼, such as
  qualifying gap, recent form or team reliability.
- **Looks ahead.** Forecasts all 24 races of 2027, simulates title odds (sprint points included) and keeps a
  public, append-only record of forecasts made before each race.
- **Honest MLOps.** A new model only goes live if it beats the grid and the current model on held-out races.
  Every version can be compared side by side and rolled back with one click.

## What's in the app

| Page | What it does |
|---|---|
| **Race** | Predicted vs actual podium, biggest surprises, grid → predicted → actual chart, full classification with retirement risk and the main "why" factors |
| **Next races** | Pre-qualifying forecast for every upcoming race, including all 24 rounds of 2027, with weather forecast when in range, plus the live track record on real races |
| **Grid builder** | Drag drivers into any starting order on any circuit; the prediction updates live |
| **Season simulator** | Replays the rest of a season thousands of times for title odds, expected points and wins (also pre-season 2027) |
| **Test a dataset** | Upload a CSV of races and score the model against the grid-only baseline |
| **Model & MLOps** | Test scores, accuracy views, promotion gate, feature importance, drift monitor, model comparison and rollback, MLflow runs, prediction log |

| Next races (2027) | Season simulator |
|---|---|
| ![Next races](docs/screenshot-next-races.png) | ![Season simulator](docs/screenshot-simulator.png) |
| **Grid builder** | **Model & MLOps** |
| ![Grid builder](docs/screenshot-grid.png) | ![Model & MLOps](docs/screenshot-mlops.png) |

Both a web app (FastAPI + plain JS, dark and light themes) and a Streamlit app ship with the same features.

## Results

**Setup.** Train on 2014–2023, tune on 2024, **test on 2025–2026: 47 races (973 driver results) the model
never saw.** The baseline is "everyone finishes where they started". All numbers below are from
`reports/results.json`, produced by `make results` (which also draws the charts).

![Accuracy on held-out races](docs/results-accuracy.png)

### Racing accuracy (cars that finished)

About 14% of cars retire, and no pre-race model can know which car will crash or break down. So the main
scores leave retired cars out and re-rank the rest. This is what the model is actually judged on.

| Held-out 2025–2026, finishers | Model | Grid only |
|---|---|---|
| **Head-to-head order** (headline metric) | **83.4%** | 80.7% |
| Average position error | **2.16 places** | 2.44 |
| Points finish called right (top 10 yes/no) | **82.6%** | 79.8% |
| Within 3 places | **79.5%** | 75.1% |
| Exact position | **23.2%** | 21.3% |
| Rank correlation (Spearman) | **0.80** | 0.75 |
| Podium called right (yes/no) | 89.8% | 90.5% |
| Winner correct | 70% | 70% |

By season: 2025 head-to-head 82.2% vs 79.6% (error 2.22 vs 2.46); 2026, with the new 22-car grid,
84.8% vs 81.8% (error 2.10 vs 2.42).

![Per-race gain over the grid](docs/results-per-race.png)

### Everyone, retirements included

| Held-out 2025–2026, all cars | Model | Grid only |
|---|---|---|
| Head-to-head order | **78.9%** | 76.5% |
| Average position error | **3.12 places** | 3.34 |
| Points finish called right | **79.5%** | 78.2% |
| Podium called right | 90.5% | 90.5% |
| Winner correct | 66% | 66% |

The model gains **0.22 places per driver** over the grid (95% bootstrap interval 0.10–0.34, resampling
whole races). Small, but real.

### Retirements

| Retirement-risk model (logistic regression) | Result |
|---|---|
| Retirements in the test races | 133 of 973 (13.7%) |
| Average risk given to cars that retired / finished | 17.4% / 14.3% |
| Of the 133 cars rated riskiest, share that retired | **34.6%** (2.5× the average) |
| Brier score (lower is better) | 0.113 vs 0.118 for "everyone has the average risk" |
| AUC | 0.66 |

![Retirement risk vs actual retirements](docs/results-retirements.png)

The risk score ranks cars usefully, but most retirements still come from cars it rated low risk. The biggest
misses in the test races (Norris in Las Vegas 2025, Russell in Canada and Belgium 2026) had only an 8–11%
risk. That is why retirements are scored separately instead of being hidden.

**Likely finishing range.** Each prediction also gives a range (10th–90th percentile if the car finishes),
on average about 9 places wide. It contained the real result for 88% of finishers, so it is slightly
cautious.

### Season simulator

Back-tested on every season since 2014 from a third, half and two thirds of the way through: the
simulator's favourite became champion 72% of the time.

### Live track record on real races

Back-tests can flatter a model, so F1RaceCast also keeps score in public. Every week it saves its forecast
for the next races to `reports/forecasts/ledger.csv` **before they happen**. The file is append-only and
committed, so git history proves when each forecast was made. Once a result is in F1DB, the race is
scored twice:

- **Pre-qualifying forecast:** the saved prediction exactly as made, vs "finish in projected-grid order".
- **Race-day:** the real grid fed to the newest stored model trained before the race, vs "finish = grid".

All 24 forecasts for 2027 were saved on 2026-12-18. The first will be scored after the Bahrain Grand Prix
(14 March 2027). For reference, a back-test on 2025–26 gives about 77% head-to-head accuracy (finishers) for
pre-qualifying forecasts and 83% on race day. See the **Next races** page, `GET /api/live-record`, or
`python -m f1predict.ledger score`.

### Why not 95%?

The starting grid already explains most of a race result. Crashes, safety cars, strategy calls and
mechanical failures are unknown before the start, and 14% of cars don't finish at all. The honest ceiling
with public data is a little above the grid, and every number here comes from races the model did not
train on.

## How it works

```
F1DB open data ─► features ─► train + tune ─► evaluate on held-out seasons ─► gate ─► promote ─► API + UI
 (GitHub release)  (past races   (MLflow runs)   (vs grid-only baseline        │          (registry
                    only)                         and current champion)       ✗ keep     alias "champion")
                                                                                old model
       weekly: refresh data + weather ─► monitor drift + live accuracy ─► retrain ─► gate ─► promote
```

- **Data:** [F1DB](https://github.com/f1db/f1db), every F1 race, refreshed after each Grand Prix. Hybrid era (2014+).
  Weather from [Open-Meteo](https://open-meteo.com) (cached in `src/f1predict/assets/weather.csv`).
- **Target:** places gained or lost versus the grid. Drivers are ranked by grid + predicted change, and
  points follow from that order (25-18-15-12-10-8-6-4-2-1). The season simulator adds sprint points (8-7-6-5-4-3-2-1).
- **Features** (only from earlier races, plus this weekend's practice and qualifying): practice and
  qualifying pace vs pole and team-mate, grid penalty, recent driver and team form, reliability, history
  at the circuit, championship position, experience, tyre wear at the circuit (pit stops), team pit-stop
  speed, rain and temperature, wet-weather record, long-run race pace in practice (FastF1). Past finishing
  places are put on a common scale before averaging, so form stays comparable as the grid grows (22 cars from 2026).
- **Model:** scikit-learn `HistGradientBoostingRegressor` (absolute-error loss), plus a second model for
  grids without timing data and a logistic regression for retirement risk.
- **Explanations:** for each feature, how many places the prediction changes if that one value were typical
  for the race (occlusion).
- **No leakage:** features use only earlier races, tests check it, and uploaded races only see history from before them.

## MLOps

| Piece | Where |
|---|---|
| Experiment tracking: parameters and metrics for each tuning trial, reports, feature importance | MLflow (`mlflow.db`, `mlruns/`) |
| Model registry: each model is a version of `f1-race-predictor`; the served one has alias `champion` | MLflow registry |
| Evaluation gate: beat the grid on position error and head-to-head accuracy, rank correlation ≥ 0.6, retirement model beats the average rate, no worse than the current champion's recipe on the same split | `src/f1predict/train.py`, `config.GATE` |
| Model comparison and one-click rollback; challengers trained with chosen settings; switches logged | `src/f1predict/registry.py`, Model & MLOps page, `reports/model_events.jsonl` |
| Drift monitoring: PSI per feature for the last 10 races; live accuracy on races newer than the model | `src/f1predict/monitor.py` → `reports/monitoring.json` |
| Prediction log with the model run id | `reports/prediction_log.jsonl` |
| CI: unit tests, train with `--fail-on-gate`, API tests | `.github/workflows/ci.yml` |
| Weekly retraining: refresh data, weather and FastF1 long-run pace → monitor → retrain → gate → score saved forecasts → save new forecasts → commit (run it any time from the Actions tab) | `.github/workflows/retrain.yml` |
| Live track record: append-only forecast ledger scored on real results | `src/f1predict/ledger.py` → `reports/forecasts/` |

Set `F1_ADMIN_TOKEN` to require an `X-Admin-Token` header for promote, rollback and challenger training.

## Run it

**Docker** (tested: builds, trains on first start, serves):

```bash
docker compose up --build
# app + API docs: http://localhost:8000  (API docs at /docs)
# MLflow:         http://localhost:5000
```

The first start downloads the data and trains a model (about a minute).

**Local Python** (3.11+):

```bash
python -m venv .venv && source .venv/bin/activate
make install        # dependencies
make train          # download data, train, evaluate, promote  (~20 s)
make monitor        # drift / live-accuracy report
make serve          # http://localhost:8000
make mlflow         # http://localhost:5000
make ledger         # score saved forecasts, save the next ones
make results        # held-out results + charts
make test           # leakage, gate, upload, simulator and API tests
```

**Streamlit:** `streamlit run streamlit_app.py`. To publish it for free, go to
[share.streamlit.io](https://share.streamlit.io), choose this repository, branch `main` and file
`streamlit_app.py`, then deploy. It trains on its first start.

## Test the model on your own data

Upload a CSV with one row per driver per race. Required: `driver` (name, F1DB id or code) and `grid`.
Optional: `finish` (DNF / Ret allowed; needed for scoring), `team`, `race`, `year`, `round`, `date`,
`circuit`, and a retirement flag (`dnf`, or a `status` text such as "Finished", "+1 Lap", "Engine").
Column names and driver or team names are matched loosely. `GET /api/sample-dataset` returns an example.

Retirements are scored separately: no pre-race model can know which car will crash or break down, so the
"finishers" scores drop retired cars and re-rank the rest, and a retirements panel shows how the
retirement-risk model rated the cars that retired. Every prediction also gets a retire risk and a likely
finishing range (10th–90th percentile if the car finishes). The app's own predictions export can be
re-uploaded as is: its `dnf` column keeps retired cars from being counted as finishers.

| Upload results | Retirements, scored separately |
|---|---|
| ![Test a dataset](docs/screenshot-upload.png) | ![Retirements panel](docs/screenshot-upload-retirements.png) |

Try it with `GET /api/sample-dataset` (the last few races). Uploaded races that the served model was trained
on are flagged, because its scores on them are optimistic: for an honest test use races after its data
cut-off, or the held-out numbers in Results.

## API

| Method | Path | |
|---|---|---|
| GET | `/api/seasons`, `/api/seasons/{year}/races` | race calendar |
| GET | `/api/races/{year}/{round}/prediction` | predicted vs actual order for a past race |
| GET | `/api/upcoming` | races without results (incl. next season) and the projected grid |
| POST | `/api/upcoming/{raceId}/prediction` | pre-qualifying prediction (optional `entries` for your own grid) |
| GET | `/api/entry-list` | latest drivers, teams, circuits |
| POST | `/api/predict` | custom grid: `{"circuitId": "monza", "entries": [{"driverId", "constructorId", "grid"}]}` |
| GET | `/api/simulate?year=&after_round=&n=` | championship odds (`after_round=0` = pre-season) |
| POST | `/api/evaluate` | score the model on an uploaded CSV (raw body) |
| GET | `/api/sample-dataset` | example CSV |
| GET | `/api/model` | model card |
| GET | `/api/live-record` | saved pre-race forecasts scored against real results |
| GET | `/api/models` | all model versions with test metrics |
| POST | `/api/models/{run_id}/promote` | serve that model (rollback or promote) |
| POST | `/api/models/challenger` | train a challenger: `{"learning_rate": 0.05, "max_depth": 4}` |
| GET | `/api/mlops/evaluation`, `/monitoring`, `/runs`, `/test-races`, `/prediction-log` | MLOps reports |

## Project layout

```
src/f1predict/   data, features, model, metrics, train, registry, monitor, ledger, simulate, explain,
                 weather, longrun, upload, results, service; assets/ (2027 calendar, weather cache)
api/main.py      FastAPI app (also serves the web frontend)
frontend/        plain HTML/CSS/JS, no build step
streamlit_app.py Streamlit version
tests/           leakage, gate, monitor, upload, simulator, rollback and API tests
notebooks/       the original exploration notebook
```

## Limits and next ideas

- Long-run pace and tyre compounds (`src/f1predict/longrun.py`) come from FastF1, whose lap data now needs an F1 account login. Add `F1_USERNAME` and `F1_PASSWORD` as repository secrets (Settings → Secrets and variables → Actions) and the weekly job fills the history, about 40 races per run. Without them the step is skipped and those features stay empty.
- 2027 line-ups come from `src/f1predict/assets/lineups.csv` if you fill it in, else F1DB's entry list once published, else the last 2026 race.
- Weather comes from Open-Meteo and currently covers about half of past races; the weekly job adds more each
  run. Until it is complete the drift monitor flags the weather features, and rain shows little effect.
- Sprint results are simulated with the Grand Prix model, not a dedicated sprint model; fastest-lap bonuses are not modelled.

Data: [F1DB](https://github.com/f1db/f1db) (CC BY 4.0). Not affiliated with Formula 1.
