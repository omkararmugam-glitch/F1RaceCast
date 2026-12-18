"""Season simulator: championship odds from any point in a season.

Take the standings after a given round, then play the rest of that season's calendar thousands of
times. Each remaining race: the model's expected finish for every driver (grid = their recent
average grid, form frozen at the snapshot) + random race-day noise + a chance of retiring based on
driver and team reliability. Points use 25-18-15-12-10-8-6-4-2-1, plus 8-7-6-5-4-3-2-1 on sprint weekends (no fastest-lap bonus).
Only data up to the chosen round is used, so you can ask "what would the model have said then?".
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config, data, features

SIM_NOISE = 3.2          # race-day spread in places (std of finisher residuals on held-out races)
DRIVER_SHOCK = 1.5       # season-long form change per driver (places), drawn once per simulated season
TEAM_SHOCK = 2.0         # season-long car development swing per team (places), shared by team-mates
DNF_MIN, DNF_MAX = 0.03, 0.40
POINTS = np.array([config.POINTS.get(i, 0) for i in range(1, 41)], dtype=float)
SPRINT_POINTS = np.array([8, 7, 6, 5, 4, 3, 2, 1] + [0] * 32, dtype=float)


class SimError(ValueError):
    pass


def season(model, d: data.F1Data, year: int, after_round: int, n_sims: int = 2000, seed: int = 0) -> dict:
    n_sims = int(np.clip(n_sims, 100, 20000))
    cal = d.races[d.races.year == year].sort_values("round")
    if cal.empty:
        raise SimError(f"no calendar for {year}")
    last_round = int(cal["round"].max())
    if not 0 <= after_round <= last_round:
        raise SimError(f"round must be between 0 (before the season) and {last_round}")
    hist = d.history[(d.history.year < year) | ((d.history.year == year) & (d.history["round"] <= after_round))]
    hist = hist[hist.finish.notna()]
    snap_st = d.standings[(d.standings.year < year) | ((d.standings.year == year) & (d.standings["round"] <= after_round))]
    if after_round == 0:            # pre-season: last season's final race gives the entry list, nobody has points
        if hist.empty:
            raise SimError("no earlier race to take the entry list from")
        snap_race = hist[hist.raceId == hist.sort_values("date").raceId.iloc[-1]]
    else:
        snap_race = hist[(hist.year == year) & (hist["round"] == after_round)]
    if snap_race.empty:
        raise SimError(f"{year} round {after_round} has no results")
    now = snap_st[(snap_st.year == year) & (snap_st["round"] == after_round)].set_index("driverId")

    if after_round == 0:            # pre-season: the season's line-up (your file or F1DB), else last race
        entrants, _ = data.lineup(d, year)
    else:
        entrants = snap_race[["driverId", "constructorId"]].drop_duplicates("driverId")
    recent_grid = hist[hist.driverId.isin(entrants.driverId)].sort_values("date").groupby("driverId").grid.apply(lambda s: s.tail(5).mean())
    entrants = entrants.assign(avg_grid=entrants.driverId.map(recent_grid)).sort_values("avg_grid", na_position="last")
    remaining = cal[cal["round"] > after_round]

    rows, sprint, n_sprints = [], {}, 0
    for k, race in enumerate(remaining.itertuples()):
        sprint[-(k + 1)] = pd.notna(getattr(race, "sprintRaceDate", None))
        for g, e in enumerate(entrants.itertuples(), start=1):
            rows.append({"raceId": -(k + 1), "year": year, "round": int(race.round), "date": race.date,
                         "circuitId": race.circuitId, "circuitType": race.circuitType, "driverId": e.driverId,
                         "constructorId": e.constructorId, "gridPositionNumber": float(g)})
    drivers = entrants.driverId.tolist()
    n = len(drivers)
    start_pts = now.points.reindex(drivers).fillna(0).values.astype(float)
    total = np.tile(start_pts, (n_sims, 1))
    rng = np.random.default_rng(seed)
    wins = np.zeros((n_sims, n))
    # form is not frozen in reality: each simulated season gets its own driver and team swings
    teams = entrants.constructorId.values
    team_ids = {t: j for j, t in enumerate(dict.fromkeys(teams))}
    team_idx = np.array([team_ids[t] for t in teams])
    shock = rng.normal(0, DRIVER_SHOCK, (n_sims, n)) + rng.normal(0, TEAM_SHOCK, (n_sims, len(team_ids)))[:, team_idx]
    if rows:
        fut = data.clean(pd.DataFrame(rows))
        feat = features.build(pd.concat([hist, fut], ignore_index=True), snap_st, d.prior_starts)
        feat = feat[feat.raceId < 0]
        feat = feat.assign(expected=model.predict(feat))
        for rid, g in feat.groupby("raceId", sort=False):
            g = g.set_index("driverId").reindex(drivers)
            exp = g.expected.values
            if hasattr(model, "predict_dnf"):        # retirement-risk model
                p_dnf = np.clip(model.predict_dnf(g), DNF_MIN, DNF_MAX)
            else:
                p_dnf = np.clip(0.5 * g.drv_dnf10.values + 0.5 * g.team_dnf10.values, DNF_MIN, DNF_MAX)
            score = exp + shock + rng.normal(0, SIM_NOISE, (n_sims, n)) + (rng.random((n_sims, n)) < p_dnf) * 100
            pos = score.argsort(1).argsort(1)                 # 0-based finishing position
            total += POINTS[pos]
            wins += pos == 0
            if sprint.get(rid, False):      # sprint: a third of the distance, fewer retirements, 8-7-...-1
                s_score = exp + shock + rng.normal(0, SIM_NOISE, (n_sims, n)) + (rng.random((n_sims, n)) < p_dnf / 3) * 100
                total += SPRINT_POINTS[s_score.argsort(1).argsort(1)]
                n_sprints += 1
    champ_rank = (-total).argsort(1).argsort(1)
    out = []
    for i, drv in enumerate(drivers):
        out.append({"driverId": drv, "driver": d.names["drivers"].get(drv, drv),
                    "code": d.names["abbr"].get(drv) or drv[:3].upper(),
                    "constructorId": entrants.set_index("driverId").constructorId[drv],
                    "team": d.names["constructors"].get(entrants.set_index("driverId").constructorId[drv], ""),
                    "points_now": float(start_pts[i]), "expected_points": round(float(total[:, i].mean()), 1),
                    "points_p10": float(np.percentile(total[:, i], 10)), "points_p90": float(np.percentile(total[:, i], 90)),
                    "p_champion": round(float((champ_rank[:, i] == 0).mean()), 4),
                    "p_top3": round(float((champ_rank[:, i] < 3).mean()), 4),
                    "expected_wins": round(float(wins[:, i].mean()), 2)})
    out.sort(key=lambda r: (-r["p_champion"], -r["expected_points"]))
    actual = None
    final = d.standings[(d.standings.year == year) & (d.standings["round"] == last_round)]
    done = d.history[(d.history.year == year) & d.history.finish.notna()]
    if len(final) and len(done) and int(done["round"].max()) == last_round:
        f = final.sort_values("positionNumber")
        actual = [{"driverId": r.driverId, "driver": d.names["drivers"].get(r.driverId, r.driverId), "position": int(r.positionNumber),
                   "points": float(r.points)} for r in f.head(10).itertuples()]
    return {"year": year, "after_round": after_round, "rounds_left": int(len(remaining)), "last_round": last_round,
            "n_sims": n_sims, "drivers": out, "actual_final": actual,
            "sprints_left": n_sprints,
            "note": "Grand Prix and sprint points are simulated (no fastest-lap bonus); current points include everything."}
