"""Prediction service used by the API: loads the champion model and builds features on demand."""
from __future__ import annotations

import json
from datetime import timedelta

import pandas as pd

from . import config, data, explain, features, metrics, simulate, upload
from .train import current_champion


class Predictor:
    def __init__(self):
        from .train import champion_is_stale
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
        f = f.assign(why=explain.factors(self.model, f))
        for x in f.sort_values("pred_pos").itertuples():
            row = {"driverId": x.driverId, "driver": self.name("drivers", x.driverId),
                   "code": self.d.names["abbr"].get(x.driverId) or x.driverId[:3].upper(),
                   "constructorId": x.constructorId,
                   "team": self.name("constructors", x.constructorId), "grid": int(x.grid),
                   "predicted_position": int(x.pred_pos), "predicted_points": int(x.pred_pts),
                   "expected_finish": round(float(x.score), 2), "factors": x.why}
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

    def predict_custom(self, circuit_id: str, entries: list[dict], year: int | None = None, rnd: int | None = None) -> dict:
        """entries: [{driverId, constructorId, grid}]. Builds features as if the race happens next."""
        last = self.d.history.iloc[-1]
        year = year or int(last.year)
        rnd = rnd or int(last["round"]) + 1
        ctype = self.d.races.loc[self.d.races.circuitId == circuit_id, "circuitType"]
        rows = pd.DataFrame([{"raceId": -1, "year": year, "round": rnd, "date": last.date + timedelta(days=7),
                              "circuitId": circuit_id, "circuitType": ctype.iloc[-1] if len(ctype) else "RACE",
                              "driverId": e["driverId"], "constructorId": e["constructorId"],
                              "gridPositionNumber": float(e["grid"])} for e in entries])
        rows = data.clean(rows)
        hist = pd.concat([self.d.history, rows], ignore_index=True)
        f = features.build(hist, self.d.standings, self.d.prior_starts)
        f = f[f.raceId == -1]
        ranked = metrics.rank_within_race(f, self.model.predict(f))
        return {"circuit": self.name("circuits", circuit_id), "year": year, "round": rnd, "results": self._format(ranked)}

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
