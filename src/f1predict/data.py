"""Download and clean the F1DB open dataset (https://github.com/f1db/f1db)."""
from __future__ import annotations

import io
import json
import logging
import urllib.request
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone

import pandas as pd

from . import config, weather

log = logging.getLogger(__name__)
NON_STARTERS = ["DNS", "DNQ", "DNPQ", "DNP", "EX"]


def download(force: bool = False, max_age_hours: float | None = None) -> dict:
    """Fetch the latest F1DB CSV release into DATA_DIR. Returns the data manifest.
    With max_age_hours, a copy older than that is refreshed (new race results); if the refresh
    fails, the existing copy is kept."""
    target = config.DATA_DIR / "f1db"
    manifest_path = config.DATA_DIR / "manifest.json"
    if target.exists() and manifest_path.exists() and not force:
        manifest = json.loads(manifest_path.read_text())
        age = datetime.now(timezone.utc) - datetime.fromisoformat(manifest["downloaded_at"])
        if max_age_hours is None or age.total_seconds() < max_age_hours * 3600:
            return manifest
        try:
            return download(force=True)
        except Exception as exc:          # offline or rate-limited: keep serving the copy we have
            log.warning("data refresh failed (%s); using the copy from %s", exc, manifest["downloaded_at"])
            return manifest
    log.info("downloading %s", config.F1DB_URL)
    with urllib.request.urlopen(config.F1DB_URL, timeout=120) as resp:
        payload = resp.read()
    target.mkdir(parents=True, exist_ok=True)
    zipfile.ZipFile(io.BytesIO(payload)).extractall(target)
    results = pd.read_csv(target / "f1db-races-race-results.csv", usecols=["year", "round"])
    last = results.sort_values(["year", "round"]).iloc[-1]
    manifest = {"source": config.F1DB_URL, "downloaded_at": datetime.now(timezone.utc).isoformat(),
                "bytes": len(payload), "latest_year": int(last.year), "latest_round": int(last["round"])}
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return manifest


def _read(name: str) -> pd.DataFrame:
    return pd.read_csv(config.DATA_DIR / "f1db" / f"f1db-{name}.csv", low_memory=False)


@dataclass
class F1Data:
    history: pd.DataFrame        # one row per starter per race, START_YEAR onward
    standings: pd.DataFrame      # driver standings after each round
    prior_starts: pd.Series      # starts before START_YEAR, per driver
    races: pd.DataFrame          # race calendar incl. future races without results
    names: dict                  # id -> display name for drivers, constructors, circuits
    entrants: pd.DataFrame | None = None   # season entry lists from F1DB (year, driverId, constructorId)


def load() -> F1Data:
    results = _read("races-race-results")
    races = _read("races").rename(columns={"id": "raceId"})
    gps = _read("grands-prix")[["id", "name"]].rename(columns={"id": "grandPrixId", "name": "gpName"})
    races = races.merge(gps, on="grandPrixId", how="left")

    df = results[(results.year >= config.START_YEAR) & ~results.positionText.isin(NON_STARTERS)].copy()
    races = add_bundled_calendar(races, _read("circuits"))
    df = df.merge(races[["raceId", "date", "circuitId", "circuitType"]], on="raceId")
    q = _read("races-qualifying-results")
    q["quali_ms"] = q[["q1Millis", "q2Millis", "q3Millis", "timeMillis"]].min(axis=1)
    df = df.merge(q.groupby(["raceId", "driverId"], as_index=False).quali_ms.min(), on=["raceId", "driverId"], how="left")
    # best lap across free-practice sessions (known before the race)
    fp = pd.concat([_read(f"races-free-practice-{n}-results")[["raceId", "driverId", "timeMillis"]] for n in (1, 2, 3)])
    df = df.merge(fp.groupby(["raceId", "driverId"], as_index=False).timeMillis.min().rename(columns={"timeMillis": "fp_ms"}),
                  on=["raceId", "driverId"], how="left")
    # pit stops (a tyre-wear / strategy signal) - only ever used lagged, they are race outcomes
    ps = _read("races-pit-stops")
    ps = ps[ps.year >= config.START_YEAR]
    stops = ps.groupby(["raceId", "driverId"]).agg(n_stops=("stop", "max"), pit_ms=("timeMillis", "median")).reset_index()
    df = df.merge(stops, on=["raceId", "driverId"], how="left")
    df = df.merge(weather.load_cache()[["raceId", "rain", "air_temp"]], on="raceId", how="left")
    lr = pd.read_csv(config.WEATHER_CACHE.parent / "longrun.csv") if (config.WEATHER_CACHE.parent / "longrun.csv").exists() else None
    if lr is not None and len(lr):
        df = df.merge(lr.dropna(subset=["driverId"])[["raceId", "driverId", "longrun_ms"]], on=["raceId", "driverId"], how="left")
    df = clean(df)

    standings = _read("races-driver-standings")[["year", "round", "driverId", "positionNumber", "points"]]
    prior = results[(results.year < config.START_YEAR) & ~results.positionText.isin(NON_STARTERS)].groupby("driverId").size()
    drivers = _read("drivers").set_index("id")
    names = {
        "drivers": drivers["name"].to_dict(),
        "abbr": drivers["abbreviation"].fillna("").to_dict(),
        "constructors": _read("constructors").set_index("id")["name"].to_dict(),
        "circuits": _read("circuits").set_index("id")["name"].to_dict(),
    }
    circuits = _read("circuits").set_index("id")
    names["circuit_latlon"] = circuits[["latitude", "longitude"]].apply(tuple, axis=1).to_dict()
    ent = _read("seasons-entrants-drivers")
    ent = ent[ent.year >= config.START_YEAR]
    ent = ent[~ent.testDriver.astype(str).str.lower().eq("true")][["year", "driverId", "constructorId"]]
    return F1Data(df, standings, prior, races, names, ent)


def lineup(d: F1Data, year: int) -> tuple[pd.DataFrame, str]:
    """Drivers and teams for `year`: your own file (assets/lineups.csv), else the F1DB entry list,
    else the most recent race. Returns (driverId, constructorId) rows and where they came from."""
    path = config.WEATHER_CACHE.parent / "lineups.csv"
    if path.exists():
        own = pd.read_csv(path, comment="#")
        own = own[own.year == year]
        if len(own) >= 10:
            return own[["driverId", "constructorId"]].drop_duplicates("driverId"), "your line-up file"
    if d.entrants is not None:
        ent = d.entrants[d.entrants.year == year]
        if len(ent) >= 10:
            # a driver who switched team mid-season is listed twice: keep the latest team
            return ent.drop_duplicates("driverId", keep="last")[["driverId", "constructorId"]], "F1DB entry list"
    done = d.history[d.history.finish.notna()]
    last = done[done.raceId == done.sort_values("date").raceId.iloc[-1]]
    return last[["driverId", "constructorId"]].drop_duplicates("driverId"), "most recent race"


def add_bundled_calendar(races: pd.DataFrame, circuits: pd.DataFrame) -> pd.DataFrame:
    """Add announced future races (assets/calendar.csv) for seasons F1DB does not list yet."""
    path = config.WEATHER_CACHE.parent / "calendar.csv"
    if not path.exists():
        return races
    cal = pd.read_csv(path)
    cal = cal[~cal.year.isin(races.year.unique())]
    if cal.empty:
        return races
    ctype = circuits.set_index("id")["type"]
    cal = cal.assign(raceId=900_000 + cal.year * 100 + cal["round"], circuitType=cal.circuitId.map(ctype).fillna("RACE"),
                     officialName=cal.gpName + " Grand Prix", time=None, laps=float("nan"), bundled=True,
                     sprintRaceDate=(pd.to_datetime(cal.date) - pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d").where(cal.sprint == 1))
    return pd.concat([races, cal.drop(columns=["sprint"])], ignore_index=True)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Derive grid, finishing order, DNF flag and points. Works on rows with or without results."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["n_cars"] = df.groupby("raceId").driverId.transform("size")
    # Starting slot 1..n among the cars that actually started: closes gaps left by non-starters and puts
    # pit-lane starters (no grid number) at the back in qualifying order, so no two cars share a slot.
    qual = pd.to_numeric(df.get("qualificationPositionNumber"), errors="coerce") if "qualificationPositionNumber" in df else None
    key = pd.to_numeric(df.gridPositionNumber, errors="coerce").fillna(1000) + (qual.fillna(99) / 1000 if qual is not None else 0)
    df["grid"] = key.groupby(df.raceId).rank(method="first").astype(float)
    df["quali_pos"] = qual.groupby(df.raceId).rank(method="first") if qual is not None else float("nan")
    for col in ("quali_ms", "fp_ms", "n_stops", "pit_ms", "rain", "air_temp", "longrun_ms"):
        if col not in df:
            df[col] = float("nan")
    if "positionDisplayOrder" in df:
        df["finish"] = df.groupby("raceId").positionDisplayOrder.rank(method="first")
        df["dnf"] = df.positionNumber.isna().astype(float)
        df.loc[df.positionDisplayOrder.isna(), ["finish", "dnf"]] = float("nan")
    else:
        df["finish"] = df["dnf"] = float("nan")
    df["pts"] = df.finish.map(config.POINTS).where(df.finish.notna()).fillna(0).where(df.finish.notna())
    return df.sort_values(["date", "finish"]).reset_index(drop=True)
