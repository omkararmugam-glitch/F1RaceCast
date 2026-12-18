"""Score the model on a user-supplied dataset of races.

The CSV needs one row per driver per race. Column names are matched loosely (case and
spacing ignored); only `driver` and `grid` are required:

    race      any label that groups rows into races (else year+round, else the whole file is one race)
    year, round, date, circuit     optional; used to place the race in time and on a track
    driver    F1DB id (max-verstappen), full name (Max Verstappen) or code (VER)
    team      F1DB id or name (Red Bull, Red Bull Racing)
    grid      starting position
    finish    actual finishing position (optional). Non-numbers such as DNF / R / Ret = did not finish.

Features for each uploaded race use only F1DB history from *before* that race, plus earlier
uploaded races, so a race that already exists in F1DB is not leaked into its own features.
"""
from __future__ import annotations

import difflib
import io
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import data, features, metrics

MAX_BYTES = 5_000_000
MAX_ROWS = 10_000

ALIASES = {
    "race": ["race", "raceid", "race_id", "event", "gp", "grandprix", "grand_prix", "racename", "race_name"],
    "year": ["year", "season"],
    "round": ["round", "rnd", "race_round"],
    "date": ["date", "race_date"],
    "circuit": ["circuit", "circuitid", "circuit_id", "track", "venue", "circuit_name"],
    "driver": ["driver", "driverid", "driver_id", "drivername", "driver_name", "name", "code", "driver_code"],
    "team": ["team", "constructor", "constructorid", "constructor_id", "team_name", "constructor_name", "team_id", "teamid"],
    "grid": ["grid", "grid_position", "gridposition", "start", "starting_position", "startingposition", "start_position", "quali", "qualifying"],
    "finish": ["finish", "position", "finish_position", "finishposition", "result", "final_position", "actual_position",
               "positionorder", "position_order", "pos", "finishing_position"],
    # retirement flag (1/true/yes/DNF) or a status text such as "Finished", "+1 Lap", "Accident"
    "dnf": ["dnf", "retired", "did_not_finish", "didnotfinish", "retirement", "status", "finish_status"],
}
FINISHED_STATUS = re.compile(r"^(finished|classified|\+\s*\d+\s*laps?|lapped|0|false|no|n|)$", re.I)


def _norm(s) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


class UploadError(ValueError):
    pass


@dataclass
class Resolver:
    """Maps free-text driver / team / circuit names to F1DB ids."""
    drivers: dict = field(default_factory=dict)
    teams: dict = field(default_factory=dict)
    circuits: dict = field(default_factory=dict)

    @classmethod
    def build(cls, d: data.F1Data) -> "Resolver":
        r = cls()
        dr = data._read("drivers")
        # most recent driver wins a shared 3-letter code
        last_seen = d.history.groupby("driverId").date.max()
        dr["last"] = dr.id.map(last_seen).fillna(pd.Timestamp("1900-01-01"))
        for x in dr.sort_values("last").itertuples():
            for key in (x.id, x.name, x.fullName, x.abbreviation, str(x.name).split()[-1] if isinstance(x.name, str) else None):
                if isinstance(key, str) and key:
                    r.drivers[_norm(key)] = x.id
        for x in data._read("constructors").itertuples():
            for key in (x.id, x.name, x.fullName):
                if isinstance(key, str):
                    r.teams[_norm(key)] = x.id
        extra = {"redbullracing": "red-bull", "visacashapprb": "racing-bulls", "rbf1team": "rb", "sauber": "kick-sauber",
                 "stake": "kick-sauber", "stakef1team": "kick-sauber", "astonmartinaramco": "aston-martin", "moneygramhaas": "haas",
                 "bwtalpine": "alpine", "scuderiaferrari": "ferrari", "mercedesamg": "mercedes", "audif1team": "audi", "cadillacf1team": "cadillac"}
        r.teams.update(extra)
        for x in data._read("circuits").itertuples():
            for key in (x.id, x.name, x.fullName, x.placeName):
                if isinstance(key, str):
                    r.circuits[_norm(key)] = x.id
        gp = data._read("grands-prix")
        latest_circuit = d.races.sort_values("date").groupby("grandPrixId").circuitId.last()
        for x in gp.itertuples():
            if x.id in latest_circuit:
                for key in (x.id, x.name, x.fullName, x.shortName):
                    if isinstance(key, str):
                        r.circuits.setdefault(_norm(key), latest_circuit[x.id])
        return r

    @staticmethod
    def _lookup(table: dict, value) -> str | None:
        k = _norm(value)
        if not k:
            return None
        if k in table:
            return table[k]
        stripped = re.sub(r"(formula1team|f1team|racingteam|racing|team|f1|scuderia|gp)", "", k)
        if stripped and stripped in table:
            return table[stripped]
        close = difflib.get_close_matches(k, table.keys(), n=1, cutoff=0.82)
        return table[close[0]] if close else None

    def driver(self, v):
        return self._lookup(self.drivers, v)

    def team(self, v):
        return self._lookup(self.teams, v)

    def circuit(self, v):
        return self._lookup(self.circuits, v)


def read_csv(raw: bytes) -> pd.DataFrame:
    if not raw.strip():
        raise UploadError("the file is empty")
    if len(raw) > MAX_BYTES:
        raise UploadError(f"file is larger than {MAX_BYTES // 1_000_000} MB")
    try:
        df = pd.read_csv(io.BytesIO(raw), sep=None, engine="python", dtype=str)
    except Exception as exc:
        raise UploadError(f"could not read the file as CSV: {exc}") from exc
    original = list(df.columns)
    if df.empty:
        raise UploadError("the file has no data rows")
    if len(df) > MAX_ROWS:
        raise UploadError(f"too many rows ({len(df)}); the limit is {MAX_ROWS}")
    lookup = {_norm(c): c for c in df.columns}
    rename = {}
    for std, names in ALIASES.items():
        for n in names:
            if _norm(n) in lookup and lookup[_norm(n)] not in rename:
                rename[lookup[_norm(n)]] = std
                break
    df = df.rename(columns=rename)
    if "dnf" in df and "finish" in df:
        # an explicit retirement flag wins over a number in the finish column (exported files list
        # retired cars at the back with a position number)
        retired = ~df.dnf.fillna("").astype(str).str.strip().str.match(FINISHED_STATUS)
        df.loc[retired, "finish"] = "DNF"
    missing = [c for c in ("driver", "grid") if c not in df]
    if missing:
        raise UploadError(f"missing required column(s): {', '.join(missing)}. Columns in your file: {', '.join(map(str, original))}")
    return df[[c for c in ALIASES if c in df and c != "dnf"]].copy()


def prepare(df: pd.DataFrame, d: data.F1Data, res: Resolver) -> tuple[pd.DataFrame, list[str]]:
    """Turn the uploaded table into history-shaped rows. Returns (rows, warnings)."""
    warns: list[str] = []
    df = df.dropna(subset=["driver"]).copy()
    df["grid"] = pd.to_numeric(df.grid, errors="coerce")
    if df.grid.isna().any():
        warns.append(f"{int(df.grid.isna().sum())} row(s) had no numeric grid and were placed at the back of their grid")

    # ---- race grouping ----
    if "race" in df:
        key = df.race.astype(str)
    elif {"year", "round"} <= set(df):
        key = df.year.astype(str) + " R" + df["round"].astype(str)
    else:
        key = pd.Series("Uploaded race", index=df.index)
        if len(df) > 30:
            warns.append("no race / year+round column, so the whole file was treated as one race")
    df["race_label"] = key.values
    labels = list(dict.fromkeys(df.race_label))
    df["raceId"] = df.race_label.map({k: -(i + 1) for i, k in enumerate(labels)})

    # ---- resolve ids ----
    df["driverId"] = [res.driver(v) or f"unknown-{_norm(v)}" for v in df.driver]
    unknown_d = sorted({v for v, i in zip(df.driver, df.driverId) if i.startswith("unknown-")})
    if unknown_d:
        warns.append(f"unrecognised driver(s), treated as debutants: {', '.join(map(str, unknown_d[:8]))}{' …' if len(unknown_d) > 8 else ''}")
    if "team" in df:
        df["constructorId"] = [res.team(v) or f"unknown-{_norm(v)}" for v in df.team]
        unknown_t = sorted({v for v, i in zip(df.team, df.constructorId) if i.startswith("unknown-")})
        if unknown_t:
            warns.append(f"unrecognised team(s), treated as new teams: {', '.join(map(str, unknown_t[:8]))}")
    else:
        latest_team = d.history.sort_values("date").groupby("driverId").constructorId.last()
        df["constructorId"] = df.driverId.map(latest_team).fillna("unknown-team")
        warns.append("no team column: each driver's most recent F1DB team was used")

    # ---- place each race in time and on a circuit ----
    last_date = d.history.date.max()
    meta = []
    for i, lab in enumerate(labels):
        g = df[df.race_label == lab]
        year = pd.to_numeric(g.year, errors="coerce").dropna().iloc[0] if "year" in g and pd.to_numeric(g.year, errors="coerce").notna().any() else None
        rnd = pd.to_numeric(g["round"], errors="coerce").dropna().iloc[0] if "round" in g and pd.to_numeric(g["round"], errors="coerce").notna().any() else None
        date = pd.to_datetime(g.date, errors="coerce").dropna().iloc[0] if "date" in g and pd.to_datetime(g.date, errors="coerce").notna().any() else None
        circuit = res.circuit(g.circuit.dropna().iloc[0]) if "circuit" in g and g.circuit.notna().any() else None
        known = None
        hit = d.races[(d.races.year == year) & (d.races["round"] == rnd)] if year is not None and rnd is not None else d.races.iloc[:0]
        if len(hit):
            known = hit.iloc[0]
        elif date is not None:
            same = d.races[pd.to_datetime(d.races.date) == date]
            known = same.iloc[0] if len(same) else None
        if known is not None:
            date = date if date is not None else pd.to_datetime(known.date)
            circuit = circuit or known.circuitId
            year, rnd = int(known.year), int(known["round"])
        if date is None:
            date = last_date + pd.Timedelta(days=7 * (i + 1))
        if year is None:
            year = date.year
        if rnd is None:
            prev = d.history[(d.history.year == year) & (d.history.date < date)]["round"].max()
            rnd = (0 if pd.isna(prev) else int(prev)) + 1
        if circuit is None:
            circuit = "unknown-circuit"
            warns.append(f"{lab}: no recognisable circuit; circuit history was ignored")
        ctype = d.races.loc[d.races.circuitId == circuit, "circuitType"]
        meta.append({"race_label": lab, "year": int(year), "round": int(rnd), "date": date, "circuitId": circuit,
                     "circuitType": ctype.iloc[-1] if len(ctype) else "RACE", "in_f1db": known is not None,
                     "after_model_data": bool(date > last_date)})
    meta = pd.DataFrame(meta)
    df = df.drop(columns=[c for c in ("year", "round", "date", "circuit") if c in df]).merge(meta, on="race_label")

    # ---- results ----
    has_finish = "finish" in df and df.finish.notna().any()
    df["gridPositionNumber"] = df.grid
    if has_finish:
        num = pd.to_numeric(df.finish, errors="coerce")
        df["positionNumber"] = num
        # classified finishers first, then non-finishers in file order
        df["_order"] = num.fillna(1000) + np.arange(len(df)) * 1e-6
        df["positionDisplayOrder"] = df.groupby("raceId")._order.rank(method="first")
        df = df.drop(columns="_order")
    return df, warns


def evaluate(raw: bytes, d: data.F1Data, res: Resolver, model) -> dict:
    up, warns = prepare(read_csv(raw), d, res)
    rows = data.clean(up.drop(columns=[c for c in ("driver", "team", "grid", "finish") if c in up]))
    # history strictly before the earliest uploaded race, plus later F1DB races that are not re-uploaded
    upload_dates = set(rows.date)
    hist = d.history[~d.history.date.isin(upload_dates)]
    feat = features.build(pd.concat([hist, rows], ignore_index=True), d.standings, d.prior_starts)
    f = feat[feat.raceId < 0].merge(up[["raceId", "driverId", "driver"]].drop_duplicates(["raceId", "driverId"]),
                                    on=["raceId", "driverId"], how="left")
    f["in_f1db"] = f.in_f1db.astype(bool); f["after_model_data"] = f.after_model_data.astype(bool)
    ranked = metrics.rank_within_race(f, model.predict(f))
    ranked["retire_risk"] = model.predict_dnf(ranked) if hasattr(model, "predict_dnf") else 0.15
    lo, hi = likely_range(ranked)
    ranked["range_lo"], ranked["range_hi"] = lo, hi
    has_actual = ranked.finish.notna().all()

    out = {"warnings": warns, "has_actual": bool(has_actual), "n_races": int(ranked.raceId.nunique()),
           "n_rows": int(len(ranked)),
           "races_in_model_training": int(ranked[ranked.in_f1db & ~ranked.after_model_data].raceId.nunique())}
    if has_actual:
        base = metrics.rank_within_race(f, metrics.baseline_score(f))
        out["model"] = metrics.summarize(ranked)
        out["baseline"] = metrics.summarize(base)
        pr = metrics.race_metrics(ranked).merge(
            metrics.race_metrics(base)[["raceId", "position_mae"]].rename(columns={"position_mae": "baseline_position_mae"}), on="raceId")
        labels = ranked.drop_duplicates("raceId").set_index("raceId").race_label
        pr["race"] = pr.raceId.map(labels)
        out["per_race"] = pr.drop(columns="raceId").round(3).to_dict("records")
        # racing accuracy: the same predictions scored only on cars that finished (retirements removed and
        # everyone re-ranked), so a crash or failure no pre-race model can foresee does not count as a miss
        out["finishers"] = {"model": metrics.summarize(metrics.finishers_only(ranked)),
                            "baseline": metrics.summarize(metrics.finishers_only(base))}
        out["retirements"] = retirement_report(ranked)
    pred = ranked.sort_values(["date", "raceId", "pred_pos"], ascending=[True, False, True])
    pred = pred.assign(circuit_name=pred.circuitId.map(lambda c: d.names["circuits"].get(c, c)))
    cols = {"race_label": "race", "year": "year", "round": "round", "circuit_name": "circuit", "driver": "driver", "driverId": "driver_id", "constructorId": "team_id", "grid": "grid",
            "pred_pos": "predicted_position", "range_lo": "likely_from", "range_hi": "likely_to",
            "retire_risk": "retire_risk", "pred_pts": "predicted_points", "score": "expected_finish"}
    if has_actual:
        cols.update({"finish": "actual_position", "pts": "actual_points", "dnf": "dnf"})
    table = pred[list(cols)].rename(columns=cols)
    table["expected_finish"] = table.expected_finish.round(2)
    table["retire_risk"] = table.retire_risk.round(3)
    for c in ("year", "round", "grid", "predicted_position", "likely_from", "likely_to", "predicted_points", "actual_position", "actual_points", "dnf"):
        if c in table:
            table[c] = table[c].astype(int)
    out["predictions"] = table.to_dict("records")
    out["csv"] = table.to_csv(index=False)
    return out


def likely_range(ranked: pd.DataFrame, n_sims: int = 2000, noise: float = 3.2, seed: int = 0):
    """10th-90th percentile finishing position per driver if they finish: the model's expected finish plus
    race-day randomness (the spread of finishers' errors on held-out races), simulated within each race."""
    rng = np.random.default_rng(seed)
    lo = np.zeros(len(ranked), int); hi = np.zeros(len(ranked), int)
    pos_in = {ix: i for i, ix in enumerate(ranked.index)}
    for _, g in ranked.groupby("raceId"):
        exp = g.score.values
        sims = exp + rng.normal(0, noise, (n_sims, len(g)))
        places = sims.argsort(1).argsort(1) + 1
        idx = [pos_in[i] for i in g.index]
        lo[idx] = np.percentile(places, 10, axis=0).round().astype(int)
        hi[idx] = np.percentile(places, 90, axis=0).round().astype(int)
    return lo, hi


def retirement_report(ranked: pd.DataFrame) -> dict:
    """How the retirement-risk model did on the uploaded races, and which retirements caused the big misses."""
    r = ranked.dropna(subset=["dnf"])
    dnf = r[r.dnf == 1]
    if r.empty:
        return {"n": 0}
    k = max(len(dnf), 1)
    flagged = set(r.sort_values("retire_risk", ascending=False).head(k).index)
    return {"n": int(len(dnf)), "rate": round(float(r.dnf.mean()), 4),
            "avg_risk_retired": round(float(dnf.retire_risk.mean()), 4) if len(dnf) else None,
            "avg_risk_finished": round(float(r[r.dnf == 0].retire_risk.mean()), 4),
            # of the cars the model rated riskiest (as many as actually retired), share that did retire
            "caught_by_risk_model": round(len(flagged & set(dnf.index)) / k, 4) if len(dnf) else None,
            "list": [{"race": x.race_label, "driver": x.driver, "grid": int(x.grid), "predicted_position": int(x.pred_pos),
                      "retire_risk": round(float(x.retire_risk), 3)}
                     for x in dnf.sort_values("pred_pos").itertuples()]}


def sample_csv(d: data.F1Data, n_races: int = 4) -> str:
    """A ready-to-upload example: the last few F1DB races in the upload format, with names instead of ids."""
    h = d.history[d.history.raceId.isin(d.history.raceId.drop_duplicates().tail(n_races))]
    gp = d.races.set_index("raceId").gpName
    out = pd.DataFrame({"race": h.year.astype(str) + " " + h.raceId.map(gp) + " GP", "year": h.year, "round": h["round"],
                        "circuit": h.circuitId.map(d.names["circuits"]), "driver": h.driverId.map(d.names["drivers"]),
                        "team": h.constructorId.map(d.names["constructors"]), "grid": h.grid.astype(int),
                        "finish": np.where(h.dnf == 1, "DNF", h.finish.astype(int).astype(str))})
    return out.to_csv(index=False)
