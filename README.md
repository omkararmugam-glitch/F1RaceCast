# F1 Race Predictor

Predicts every driver's **finishing position** and **championship points** for a Formula 1 race once the
starting grid is known, and wraps the model in a small production setup: a FastAPI backend, a web
frontend, and an MLOps loop with experiment tracking, a model registry, an evaluation gate and drift monitoring.

```
F1DB open data ─► features ─► train + tune ─► evaluate on held-out seasons ─► gate ─► promote ─► API + UI
 (GitHub release)  (past races   (MLflow runs)   (vs grid-only baseline        │          (registry
                    only)                         and current champion)       ✗ keep     alias "champion")
                                                                                old model
       weekly: refresh data ─► monitor drift + live accuracy ─► retrain ─► gate ─► promote
```

![Race predictions](docs/screenshot-race.png)
![Grid builder](docs/screenshot-grid.png)
![Model & MLOps](docs/screenshot-mlops.png)

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
make install        # dependencies
make train          # downloads data, trains, evaluates, promotes  (~20 s)
make monitor        # drift / live-accuracy report
make serve          # http://localhost:8000   (frontend + API docs at /docs)
make mlflow         # http://localhost:5000   (experiment tracking + model registry)
make test
```

With Docker: `docker compose up --build` (the image trains a model on build if none exists),
then open http://localhost:8000 and http://localhost:5000.

## Season simulator

Pick a season and a round: the simulator takes the real standings after that round and plays the rest of
the calendar thousands of times (model's expected finish + race-day randomness + retirement risk from
driver and team reliability + season-long form swings for drivers and teams). It reports title odds,
top-3 odds, expected points with a 10th–90th percentile range, and expected wins. Only data up to the
chosen round is used, so for past seasons you see what the model would have said at the time.
Back-tested on every season since 2014 (from one third, half and two thirds of the way through), the
simulator's favourite became champion 72% of the time. API: `GET /api/simulate?year=2025&after_round=12&n=2000`.

![Season simulator](docs/screenshot-simulator.png)

## Next races (including 2027)

The **Next races** tab predicts every race that has no result yet: remaining F1DB races, plus next
season from the announced calendar bundled in `src/f1predict/assets/calendar.csv` (the 2027 calendar,
24 rounds, as published by F1). Before qualifying the grid is projected from each driver's last 5
starting slots; the line-up is the latest race's drivers and teams (edit it in the grid builder for driver
moves). Races within 16 days get an Open-Meteo weather forecast. When F1DB publishes qualifying and
results, the race moves to the Race tab and is scored. The season simulator also offers pre-season odds
(round 0) for next season. API: `GET /api/upcoming`, `POST /api/upcoming/{raceId}/prediction`.

## Retirement-risk model

A separate logistic regression predicts each car's chance of not finishing from driver and team
reliability, retirements at the circuit, grid slot, experience and rain. On the 2025–26 test races:
Brier 0.113 vs 0.118 for the average rate, AUC 0.66; of the cars it rates riskiest, 35% retired (average
14%). Retirements are mostly unforeseeable crashes and failures, so this is a modest but real edge. It
feeds the retire-risk column and the season simulator, and the gate checks it beats the average rate.

## Weather and tyre data

- **Tyres / strategy:** F1DB has every pit stop since 2014. Features: average stops per car at the circuit
  (tyre wear) and each team's recent pit-stop speed. Tyre compounds per stint are not in F1DB (they need
  FastF1/OpenF1). No measurable accuracy gain on the test seasons (within noise).
- **Weather:** `python -m f1predict.weather` fetches rain and air temperature for each race window from
  Open-Meteo and caches it in `src/f1predict/assets/weather.csv` (committed, so every deploy trains on the
  same data). Features: rain, air temperature, and each driver's places gained in earlier wet races.
  Without the cache, these are empty and the model ignores them.

## Why explanations

Every prediction comes with its main factors: for each feature, how many places the driver's predicted
finish would change if that one value were typical for the race (the race median). Shown as ▲/▼ chips in
the web app and as a bar chart per driver in Streamlit. Grid slot itself is the starting point, so it is
not listed as a reason.

## Test the model on your own dataset

Both apps have a **Test a dataset** page (API: `POST /api/evaluate` with the CSV as the request body).
Upload one row per driver per race; column names are matched loosely:

| Column | |
|---|---|
| `driver` (required) | name, F1DB id or code: *Max Verstappen*, *max-verstappen*, *VER* |
| `grid` (required) | starting position |
| `finish` | actual finishing position; DNF / Ret / R = did not finish. Needed for scoring |
| `team` | team name, e.g. *Red Bull Racing* (else the driver's latest team) |
| `race` | any label that groups rows into races |
| `year`, `round`, `date` | place the race in time so only earlier history is used |
| `circuit` | track or Grand Prix name, e.g. *Monza* |

With a `finish` column you get the model's scores against the grid-only baseline, overall and per race.
Without it you get predictions only. Either way you can download the predictions as CSV.
Each uploaded race is predicted using only history from before it (a re-uploaded past race cannot see
its own result). The app warns when uploaded races are part of the live model's training data,
since scores on those are optimistic. `GET /api/sample-dataset` returns a ready-made example.

![Test a dataset](docs/screenshot-upload.png)

## Streamlit app

`streamlit run streamlit_app.py` opens a Streamlit version of the same three views (it uses the
`f1predict` package directly, no API needed, and trains a model on first start if none exists).

**Get a public link (free, Streamlit Community Cloud):**
1. Push this folder to a GitHub repository.
2. Go to https://share.streamlit.io, sign in with GitHub, click **Create app**.
3. Pick the repository and branch, set the main file to `streamlit_app.py`, click **Deploy**.
4. The first start takes about a minute while it downloads the data and trains. You then get a link like `https://<your-app>.streamlit.app`.

## Frontend

Plain HTML/CSS/JS served by the API (no build step), dark and light themes, works on mobile.

* **Race:** pick any season and round. Shows the predicted vs. actual podium, the biggest surprises, a grid → predicted → actual chart in team colours (hover to follow one driver), and the full classification.
* **Grid builder:** drag drivers (or use the arrows) to set a grid, pick a circuit, and the prediction updates live.
* **Model & MLOps:** pipeline status, test scores against the grid-only baseline, error on each held-out race, the promotion gate, feature importance, drift monitor, MLflow runs and the prediction log.

## The model

* **Data:** [F1DB](https://github.com/f1db/f1db), an open dataset of every F1 race, refreshed after each Grand Prix. Hybrid era only (2014+).
* **Target:** positions gained or lost versus the starting grid. Predicted finish = grid + predicted change.
  The drivers in a race are then ranked by predicted finish, and points follow from that order (25-18-15-12-10-8-6-4-2-1; sprints and bonus points are not included).
* **Features** (from earlier races, plus this weekend's practice and qualifying times): practice pace (best lap gap to the fastest car, gap to team-mate), qualifying gap to pole and team-mate, grid penalty, grid, driver's last-5 average finish and points,
  driver's last-10 retirement rate, team's last-5 form, driver's history at this circuit, championship position,
  experience, gap to team-mate on the grid, round, street circuit.
* **Algorithm:** scikit-learn `HistGradientBoostingRegressor` (absolute-error loss), tuned on the validation season.

## Evaluation (latest run)

Train 2014–2023, tune on 2024, test on **2025–2026 (47 races never seen in training)**.

**Headline: 83% head-to-head accuracy among finishers.** Take any two drivers who both finish a race:
the model correctly says which one finishes ahead 83% of the time (the starting grid alone: 81%).

| | Head-to-head (finishers) | Head-to-head (all) | Position error | Points yes/no | Podium yes/no | Winner correct |
|---|---|---|---|---|---|---|
| Grid-only baseline | 81% | 77% | 3.34 | 78% | 91% | 66% |
| **Model** | **83%** | **78%** | **3.21** | **79%** | 90% | 66% |

Why not higher: about 14% of drivers retire, and crashes, safety cars and strategy are unknown before the
start. The starting grid already explains most of the result; the model's gain over it (0.13 places per
driver, 95% bootstrap interval 0.02–0.26) is small but real. Podium yes/no looks high only because 17 of 20
drivers are "not on the podium"; it is not a good headline. Every number here is measured on races the
model did not train on.

## MLOps

| Piece | Where |
|---|---|
| Experiment tracking: parameters, metrics for each tuning trial (nested runs), reports, feature importance | MLflow (`mlflow.db`, `mlruns/`) |
| Model registry: every promoted model is a new version of `f1-race-predictor`, alias `champion` | MLflow registry |
| Evaluation gate: must beat the grid-only baseline on position error and on head-to-head accuracy, keep rank correlation ≥ 0.6, and not be worse than the current champion's recipe on the same split | `src/f1predict/train.py`, `config.GATE` |
| Served artifact + metadata + reference feature sample; previous champion archived | `models/production/`, `models/archive/` |
| Drift monitoring: PSI per feature for the last 10 races vs. training data; live accuracy on races newer than the model | `src/f1predict/monitor.py` → `reports/monitoring.json` |
| Prediction log: every served prediction with model run id | `reports/prediction_log.jsonl` |
| CI: unit tests, train with `--fail-on-gate`, API tests | `.github/workflows/ci.yml` |
| Scheduled retraining: weekly refresh → monitor → retrain → gate → commit | `.github/workflows/retrain.yml` |
| Hot reload of a newly promoted model | `POST /api/admin/reload` |
| Model comparison and one-click rollback: every champion, archived champion and challenger side by side on the same test races; promote or roll back with one click (old champion is archived, so it can be undone) | `src/f1predict/registry.py`, Model & MLOps tab, `GET /api/models`, `POST /api/models/{run_id}/promote` |
| Challengers: train with chosen settings without promoting | `python -m f1predict.train --challenger`, `POST /api/models/challenger` |
| Model switches are logged | `reports/model_events.jsonl` |

Set `F1_ADMIN_TOKEN` to require an `X-Admin-Token` header for promote, rollback and challenger training.

## API

| Method | Path | |
|---|---|---|
| GET | `/api/seasons`, `/api/seasons/{year}/races` | race calendar |
| GET | `/api/races/{year}/{round}/prediction` | predicted vs actual order for a past race |
| GET | `/api/entry-list` | latest drivers, teams, circuits |
| POST | `/api/predict` | custom grid: `{"circuitId": "monza", "entries": [{"driverId", "constructorId", "grid"}]}` |
| POST | `/api/evaluate` | score the model on an uploaded CSV (raw body) |
| GET | `/api/sample-dataset` | example CSV in the upload format |
| GET | `/api/simulate?year=&after_round=&n=` | championship odds from any point in a season (`after_round=0` = pre-season) |
| GET | `/api/upcoming` | races without results, incl. next season, and the projected grid |
| POST | `/api/upcoming/{raceId}/prediction` | pre-qualifying prediction (optional `entries` to set your own grid) |
| GET | `/api/models` | all model versions with test metrics |
| POST | `/api/models/{run_id}/promote` | serve that model (rollback or promote) |
| POST | `/api/models/challenger` | train a challenger: `{"learning_rate": 0.05, "max_depth": 4}` |
| GET | `/api/model` | model card: params, test metrics, gate, feature importance |
| GET | `/api/mlops/evaluation`, `/monitoring`, `/runs`, `/test-races`, `/prediction-log` | MLOps reports |

## Layout

```
src/f1predict/   config, data, features, model, metrics, train, monitor, service,
                 registry (compare/rollback), simulate, explain, weather, upload, assets/ (calendar, weather cache)
api/main.py      FastAPI app (also serves the frontend)
frontend/        plain HTML/CSS/JS, no build step
tests/           feature leakage tests, gate + PSI tests, API tests
notebooks/       the original exploration notebook
```

## Next ideas

Sprint races and fastest-lap points; tyre compounds and long-run pace via FastF1/OpenF1 (not reachable from
the build sandbox); normalising form features by field size (the 2026 grid grew to 22 cars, which the drift
monitor flags).
