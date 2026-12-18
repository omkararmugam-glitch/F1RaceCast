"""Long-run race pace and tyre compounds from practice (FastF1 lap timing, 2018 onward).

    pip install fastf1
    python -m f1predict.longrun --max-races 60     # fetch races missing from the cache

For each race weekend it loads the last full practice session before qualifying (FP2, or FP1 on
sprint weekends) and keeps, per driver, the median lap time of their longest clean stint of at least
5 laps on one set of tyres (no pit in/out laps, no deleted or inaccurate laps, green flag only).
That approximates race pace on heavy fuel, which one-lap qualifying times miss.

The cache (src/f1predict/assets/longrun.csv) is committed by the weekly GitHub job, so training and
the Streamlit app never need FastF1 or its servers. Races missing from it get NaN features.
"""
from __future__ import annotations

import argparse
import logging
import time

import pandas as pd

from . import config

log = logging.getLogger("f1predict.longrun")
CACHE = config.WEATHER_CACHE.parent / "longrun.csv"
COLUMNS = ["raceId", "driverId", "longrun_ms", "longrun_laps", "longrun_compound", "session"]
FIRST_YEAR = 2018          # FastF1 lap timing coverage
MIN_STINT = 5


def load_cache() -> pd.DataFrame:
    return pd.read_csv(CACHE) if CACHE.exists() else pd.DataFrame(columns=COLUMNS)


def stint_pace(laps: pd.DataFrame) -> pd.DataFrame:
    """Per driver: median lap of the longest clean stint (>= MIN_STINT laps). Input = FastF1 laps."""
    lp = laps.copy()
    lp["ms"] = lp.LapTime.dt.total_seconds() * 1000
    ok = lp.ms.notna() & lp.PitInTime.isna() & lp.PitOutTime.isna()
    if "IsAccurate" in lp:
        ok &= lp.IsAccurate.fillna(False).astype(bool)
    if "Deleted" in lp:
        ok &= ~lp.Deleted.fillna(False).astype(bool)
    if "TrackStatus" in lp:
        ok &= lp.TrackStatus.astype(str).eq("1")
    lp = lp[ok]
    # drop push laps and cool-downs inside the stint: keep laps within 4% of the stint median
    med = lp.groupby(["DriverNumber", "Stint"]).ms.transform("median")
    lp = lp[(lp.ms / med).between(0.96, 1.04)]
    g = lp.groupby(["DriverNumber", "Stint"]).agg(n=("ms", "size"), pace=("ms", "median"),
                                                  compound=("Compound", "first")).reset_index()
    g = g[g.n >= MIN_STINT].sort_values(["DriverNumber", "n"], ascending=[True, False])
    return g.drop_duplicates("DriverNumber").rename(columns={"DriverNumber": "driverNumber"})


def _session_for(event) -> str | None:
    fmt = str(event.get("EventFormat", "conventional")).lower()
    return "Practice 1" if "sprint" in fmt else "Practice 2"


def update_cache(max_races: int = 60, pause: float = 2.0, budget_s: float = 1800) -> pd.DataFrame:
    import fastf1                        # optional dependency, only needed to refresh the cache
    from . import data
    fastf1.set_log_level("WARNING")
    data.download()
    races = data._read("races").rename(columns={"id": "raceId"})
    res = data._read("races-race-results")[["raceId", "driverNumber", "driverId"]]
    races = races[(races.year >= FIRST_YEAR) & (races.date < pd.Timestamp.today().strftime("%Y-%m-%d"))]
    races = races[races.raceId.isin(res.raceId)]
    cache = load_cache()
    tried = set(cache.raceId)
    todo = races[~races.raceId.isin(tried)].sort_values("date", ascending=False).head(max_races)
    new, t0, fails = [], time.monotonic(), 0
    for year, group in todo.groupby("year"):
        if time.monotonic() - t0 > budget_s:
            break
        schedule = fastf1.get_event_schedule(int(year), include_testing=False)
        for race in group.itertuples():
            if time.monotonic() - t0 > budget_s:      # keep the job short; the rest comes next run
                break
            ev = schedule[schedule.EventDate.dt.strftime("%Y-%m-%d") == race.date]
            if ev.empty:                 # race day differs from the schedule's event date: match on round
                ev = schedule[schedule.RoundNumber == race.round]
            if ev.empty:
                continue
            ev = ev.iloc[0]
            name = _session_for(ev)
            try:
                s = fastf1.get_session(int(year), int(ev.RoundNumber), name)
                s.load(laps=True, telemetry=False, weather=False, messages=False)
                pace = stint_pace(s.laps)
            except Exception as exc:     # session missing or API limit: record nothing, retry next run
                log.warning("%s %s %s: %s", year, race.round, name, exc)
                fails += 1
                if fails >= 5:
                    log.warning("5 sessions in a row failed; stopping (F1 live timing needs F1_USERNAME/F1_PASSWORD)")
                    budget_s = -1
                    break
                time.sleep(pause)
                continue
            if pace.empty:
                fails += 1
            else:
                fails = 0
            pace["driverNumber"] = pd.to_numeric(pace.driverNumber, errors="coerce")
            m = pace.merge(res[res.raceId == race.raceId].assign(driverNumber=lambda x: pd.to_numeric(x.driverNumber, errors="coerce")),
                           on="driverNumber")
            # a weekend with no usable long runs is cached as tried (one empty row) so it is not refetched
            rows = [{"raceId": race.raceId, "driverId": r.driverId, "longrun_ms": round(float(r.pace), 1),
                     "longrun_laps": int(r.n), "longrun_compound": r.compound, "session": name} for r in m.itertuples()]
            new += rows or [{"raceId": race.raceId, "driverId": None, "longrun_ms": None, "longrun_laps": 0,
                             "longrun_compound": None, "session": name}]
            log.info("%s R%s %s: %d drivers", year, race.round, name, len(rows))
            time.sleep(pause)
    if new:
        cache = pd.concat([cache, pd.DataFrame(new)], ignore_index=True)
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        cache.sort_values(["raceId", "driverId"]).to_csv(CACHE, index=False)
    log.info("long-run pace: %d new rows, %d races cached", len(new), cache.raceId.nunique())
    return cache


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--max-races", type=int, default=60)
    args = a.parse_args()
    import fastf1
    cache_dir = config.DATA_DIR / "fastf1_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.configure(cache_dir=str(cache_dir))
    update_cache(args.max_races)


if __name__ == "__main__":
    main()
