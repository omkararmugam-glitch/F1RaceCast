"""Race-day weather from Open-Meteo (free, no key).

Past races use the historical archive (ERA5 reanalysis); upcoming races within ~16 days use the
forecast. Values are for the two hours from the scheduled start (F1DB times are UTC) at the circuit.

    python -m f1predict.weather            # fill the cache for every race since START_YEAR

The cache (src/f1predict/assets/weather.csv) is committed, so training never depends on the API
being reachable. Races missing from the cache get NaN weather, which the model handles natively.
"""
from __future__ import annotations

import json
import logging
import urllib.parse
import urllib.request
from datetime import date

import pandas as pd

from . import config

log = logging.getLogger("f1predict.weather")
COLUMNS = ["raceId", "rain", "air_temp", "source"]


def load_cache() -> pd.DataFrame:
    if config.WEATHER_CACHE.exists():
        return pd.read_csv(config.WEATHER_CACHE)
    return pd.DataFrame(columns=COLUMNS)


def _window(race) -> tuple[str, int]:
    """Race day (UTC) and the start hour. Unknown start time: 13:00 UTC, a typical European start."""
    t = str(race.time) if pd.notna(race.time) else "13:00"
    return str(race.date)[:10], int(t[:2])


def fetch_one(race, lat: float, lon: float, forecast: bool = False, timeout: int = 20) -> dict | None:
    day, hour = _window(race)
    q = {"latitude": round(lat, 4), "longitude": round(lon, 4), "start_date": day, "end_date": day,
         "hourly": "precipitation,temperature_2m", "timezone": "UTC"}
    url = (config.WEATHER_FORECAST_URL if forecast else config.WEATHER_ARCHIVE_URL) + "?" + urllib.parse.urlencode(q)
    with urllib.request.urlopen(url, timeout=timeout) as r:
        h = json.loads(r.read())["hourly"]
    hours = [i for i, t in enumerate(h["time"]) if hour <= int(t[11:13]) < hour + 2]
    if not hours:
        return None
    rain = [h["precipitation"][i] for i in hours if h["precipitation"][i] is not None]
    temp = [h["temperature_2m"][i] for i in hours if h["temperature_2m"][i] is not None]
    if not rain and not temp:
        return None
    return {"raceId": int(race.raceId), "rain": round(sum(rain), 2) if rain else None,
            "air_temp": round(sum(temp) / len(temp), 1) if temp else None, "source": "forecast" if forecast else "archive"}


def update_cache(races: pd.DataFrame, circuits: pd.DataFrame, max_new: int = 400) -> pd.DataFrame:
    """Fetch weather for past races missing from the cache. Network errors leave the cache as it is."""
    cache = load_cache()
    have = set(cache.loc[cache.source == "archive", "raceId"])
    today = date.today().isoformat()
    todo = races[(races.year >= config.START_YEAR) & (races.date.astype(str) < today) & ~races.raceId.isin(have)]
    todo = todo.merge(circuits[["id", "latitude", "longitude"]], left_on="circuitId", right_on="id")
    new = []
    for race in todo.head(max_new).itertuples():
        try:
            row = fetch_one(race, race.latitude, race.longitude)
        except Exception as e:      # host blocked or offline: keep what we have
            log.warning("weather fetch failed (%s); keeping cached weather", e)
            break
        if row:
            new.append(row)
    if new:
        cache = pd.concat([cache[~cache.raceId.isin([r["raceId"] for r in new])], pd.DataFrame(new)], ignore_index=True)
        config.WEATHER_CACHE.parent.mkdir(parents=True, exist_ok=True)
        cache.sort_values("raceId").to_csv(config.WEATHER_CACHE, index=False)
    return cache


def forecast(race, lat: float, lon: float) -> dict | None:
    """Forecast for an upcoming race (Open-Meteo covers ~16 days ahead). None if unavailable."""
    try:
        days = (pd.Timestamp(race.date) - pd.Timestamp(date.today())).days
        if not 0 <= days <= 15:
            return None
        return fetch_one(race, lat, lon, forecast=True, timeout=8)
    except Exception:
        return None


def main():
    logging.basicConfig(level=logging.INFO)
    from . import data
    data.download()
    races = data._read("races").rename(columns={"id": "raceId"})
    cache = update_cache(races, data._read("circuits"), max_new=10_000)
    print(f"{len(cache)} races with weather in {config.WEATHER_CACHE}")


if __name__ == "__main__":
    main()
