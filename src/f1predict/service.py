"""Prediction service used by the API: loads the champion model and builds features on demand."""
from __future__ import annotations

import json
from datetime import timedelta

import pandas as pd

from . import config, data, explain, features, ledger, metrics, registry, simulate, upload, weather
from .train import current_champion


class Predictor:
    def __init__(self):
        from .train import champion_is_stale
        data.download(max_age_hours=24)      # pick up new race results (keeps the old copy if offline)
        if champion_is_stale():
            from . import train
            train.run()          # saved model is from older code: retrain so features match
        self.model, self.meta = current_champion()
        if self.model is None:
            raise RuntimeError("No production model found. Run `python -m f1predict.train` first.")
        self.d = data.load()
        self.feat = features.build(self.d.history, self.d.standings, self.d.prior_starts)

    # ---------- lookups ----------
    def name(self, kind: str, key: str) -> str:
        return self.d.names[kind].get(key, key)

    def seasons(self) -> list[int]:
        return sorted(self.feat.year.unique().tolist(), reverse=True)

    def races(self, year: int) -> list[dict]:
        r = self.feat[self.feat.year == year].drop_duplicates("raceId")
        cal = self.d.races.set_index("raceId")
        return [{"raceId": int(x.raceId), "round": int(x.round), "name": cal.loc[x.raceId, "gpName"],
                 "date": x.date.date().isoformat(), "circuit": self.name("circuits", x.circuitId)}
                for x in r.itertuples()]

    def entry_list(self) -> dict:
        """Drivers and teams from the most recent race, a sensible default for a custom grid."""
        last = self.feat[self.feat.raceId == self.feat.raceId.iloc[-1]].sort_values("grid")
        return {"drivers": [{"driverId": x.driverId, "name": self.name("drivers", x.driverId), "constructorId": x.constructorId,
                             "code": self.d.names["abbr"].get(x.driverId) or x.driverId[:3].upper(),
                             "team": self.name("constructors", x.constructorId)} for x in last.itertuples()],
                "circuits": sorted([{"circuitId": c, "name": self.name("circuits", c)} for c in self.feat.circuitId.unique()],
                                   key=lambda c: c["name"]),
                "constructors": sorted({x.constructorId: self.name("constructors", x.constructorId) for x in last.itertuples()}.items())}

    # ---------- predictions ----------
    def _format(self, f: pd.DataFrame) -> list[dict]:
        out = []
        f = f.assign(why=explain.factors(self.model, f), risk=self.model.predict_dnf(f))
        for x in f.sort_values("pred_pos").itertuples():
            row = {"driverId": x.driverId, "driver": self.name("drivers", x.driverId),
                   "code": self.d.names["abbr"].get(x.driverId) or x.driverId[:3].upper(),
                   "constructorId": x.constructorId,
                   "team": self.name("constructors", x.constructorId), "grid": int(x.grid),
                   "predicted_position": int(x.pred_pos), "predicted_points": int(x.pred_pts),
                   "expected_finish": round(float(x.score), 2), "factors": x.why,
                   "retire_risk": round(float(x.risk), 3)}
            if pd.notna(x.finish):
                row.update(actual_position=int(x.finish), actual_points=int(x.pts), dnf=bool(x.dnf))
            out.append(row)
        return out

    def predict_race(self, year: int, rnd: int) -> dict:
        f = self.feat[(self.feat.year == year) & (self.feat["round"] == rnd)]
        if f.empty:
            raise KeyError(f"no race {year} round {rnd}")
        ranked = metrics.rank_within_race(f, self.model.predict(f))
        cal = self.d.races.set_index("raceId").loc[f.raceId.iloc[0]]
        res = {"year": year, "round": rnd, "name": cal.gpName, "circuit": self.name("circuits", f.circuitId.iloc[0]),
               "official_name": cal.officialName, "date": str(cal.date)[:10], "laps": int(cal.laps) if pd.notna(cal.laps) else None,
               "circuit_type": str(cal.circuitType).title(),
               "results": self._format(ranked),
               # the served champion is refit on every race with a result, so past races are in its training data
               "in_training_data": bool(f.finish.notna().all())}
        if ranked.finish.notna().all():
            res["metrics"] = metrics.summarize(ranked)
        return res

    def predict_custom(self, circuit_id: str, entries: list[dict], year: int | None = None, rnd: int | None = None,
                       date=None, wx: dict | None = None) -> dict:
        """entries: [{driverId, constructorId, grid}]. Builds features as if the race happens next."""
        last = self.d.history.iloc[-1]
        year = year or int(last.year)
        rnd = rnd or int(last["round"]) + 1
        ctype = self.d.races.loc[self.d.races.circuitId == circuit_id, "circuitType"]
        wx = wx or {}
        rows = pd.DataFrame([{"raceId": -1, "year": year, "round": rnd, "date": pd.Timestamp(date) if date is not None else last.date + timedelta(days=7),
                              "circuitId": circuit_id, "circuitType": ctype.iloc[-1] if len(ctype) else "RACE",
                              "driverId": e["driverId"], "constructorId": e["constructorId"],
                              "gridPositionNumber": float(e["grid"]),
                              "rain": wx.get("rain"), "air_temp": wx.get("air_temp")} for e in entries])
        rows[["rain", "air_temp"]] = rows[["rain", "air_temp"]].astype(float)
        rows = data.clean(rows)
        hist = pd.concat([self.d.history, rows], ignore_index=True)
        f = features.build(hist, self.d.standings, self.d.prior_starts)
        f = f[f.raceId == -1]
        ranked = metrics.rank_within_race(f, self.model.predict(f))
        return {"circuit": self.name("circuits", circuit_id), "year": year, "round": rnd, "results": self._format(ranked)}

    # ---------- upcoming races (next season included, from the announced calendar) ----------
    def upcoming(self) -> list[dict]:
        done = self.d.history[self.d.history.finish.notna()]
        last_date = done.date.max()
        cal = self.d.races[(pd.to_datetime(self.d.races.date) > last_date) & ~self.d.races.raceId.isin(done.raceId)]
        cal = cal.sort_values(["year", "round"])
        return [{"raceId": int(r.raceId), "year": int(r.year), "round": int(r.round), "name": r.gpName,
                 "date": str(r.date)[:10], "circuitId": r.circuitId, "circuit": self.name("circuits", r.circuitId),
                 "source": "announced calendar" if getattr(r, "bundled", False) is True else "F1DB"}
                for r in cal.itertuples()]

    def projected_grid(self, year: int | None = None, n_recent: int = 5) -> list[dict]:
        """The season's line-up ordered by each driver's average starting slot over recent races
        (a stand-in for qualifying until real qualifying results exist). Rookies start at the back."""
        done = self.d.history[self.d.history.finish.notna()]
        year = year or int(done.year.max())
        entry, self._lineup_source = data.lineup(self.d, year)
        recent = done[done.driverId.isin(entry.driverId)].sort_values("date").groupby("driverId").grid.apply(lambda s: s.tail(n_recent).mean())
        order = entry.assign(avg=entry.driverId.map(recent)).sort_values("avg", na_position="last")
        return [{"driverId": x.driverId, "constructorId": x.constructorId, "grid": i,
                 "avg_grid": None if pd.isna(x.avg) else round(float(x.avg), 1)} for i, x in enumerate(order.itertuples(), start=1)]

    def predict_upcoming(self, race_id: int, entries: list[dict] | None = None) -> dict:
        race = next((r for r in self.upcoming() if r["raceId"] == race_id), None)
        if race is None:
            raise KeyError(f"race {race_id} is not an upcoming race")
        row = self.d.races.set_index("raceId").loc[race_id]
        lat, lon = self.d.names["circuit_latlon"].get(race["circuitId"], (None, None))
        wx = weather.forecast(pd.Series({"raceId": race_id, "date": race["date"], "time": row.get("time")}), lat, lon) \
            if lat is not None else None
        custom = bool(entries)
        entries = entries or self.projected_grid(race["year"])
        source = "your grid" if custom else self._lineup_source
        res = self.predict_custom(race["circuitId"], entries, year=race["year"], rnd=race["round"], date=race["date"], wx=wx)
        res.update(name=race["name"], date=race["date"], raceId=race_id, source=race["source"],
                   grid_source="your grid" if custom else "projected from recent qualifying",
                   weather=wx, lineup_source=source,
                   lineup_note=f"Line-up from: {source}." + (" Driver moves for this season are not in the data yet: add them in "
                               "src/f1predict/assets/lineups.csv." if source == "most recent race" else "")
                               + " Once results are published in F1DB, the race appears under Race predictions.")
        return res

    def live_record(self) -> dict:
        """Saved pre-race forecasts scored against real results (see ledger.py)."""
        return ledger.score(self)

    def models(self) -> dict:
        return {"versions": registry.versions(), "events": registry.events()}

    def promote(self, run_id: str) -> dict:
        ev = registry.promote(run_id)
        self.model, self.meta = current_champion()
        return ev

    # ---------- uploaded datasets ----------
    def evaluate_upload(self, raw: bytes) -> dict:
        if not hasattr(self, "_resolver"):
            self._resolver = upload.Resolver.build(self.d)
        return upload.evaluate(raw, self.d, self._resolver, self.model)

    def sample_dataset(self) -> str:
        return upload.sample_csv(self.d)

    def simulate(self, year: int, after_round: int, n_sims: int = 2000) -> dict:
        return simulate.season(self.model, self.d, year, after_round, n_sims)

    def model_card(self) -> dict:
        m = {k: self.meta[k] for k in ("run_id", "created_at", "params", "test_seasons", "candidate", "baseline",
                                       "champion", "gate", "feature_importance", "data", "model_version") if k in self.meta}
        m["features"] = config.FEATURES
        return m


def read_report(name: str) -> dict | None:
    p = config.REPORT_DIR / name
    return json.loads(p.read_text()) if p.exists() else None
