"""Load daily collisions and weather, from the 2013-2018 CSV or the live APIs.

Both loaders return the same table, indexed by date:
    collisions  count of reported collisions (missing for future days)
    temp_f      mean temperature, Fahrenheit
    rain_in     precipitation, inches
"""
import os
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
CSV_PATH = ROOT / "data" / "csv_2013_2018" / "collisions_weather.csv"

COLLISIONS_URL = "https://data.cityofnewyork.us/resource/h9gi-nx95.json"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
CENTRAL_PARK = {"latitude": 40.78, "longitude": -73.97}

LIVE_START = "2022-01-01"  # after the pandemic drop in traffic
IMMATURE_DAYS = 7          # newest days are still being filled in, so drop them
FORECAST_DAYS = 14


# ---------- 2013-2018 CSV ----------

def load_csv(path=CSV_PATH):
    raw = pd.read_csv(path)
    # Dates are day-first. Letting pandas guess turns 2 January into 1 February.
    raw["date"] = pd.to_datetime(raw["collision_date"], format="%d/%m/%Y")
    raw = raw.set_index("date").sort_index()
    df = pd.DataFrame({
        "collisions": raw["NUM_COLLISIONS"].astype(float),
        "temp_f": raw["temp"].mask(raw["temp"] == 9999.9),
        # A NOAA daily rain total often runs past midnight, so rain that fell today
        # can be logged today or tomorrow. Average the two reports.
        "rain_in": _straddle(raw["prcp"].mask(raw["prcp"] == 99.99)),
    })
    # 31 December 2018 has 10 collisions: the extract was taken mid-count.
    df = df[df.index < "2018-12-31"]
    return check(df)


def _straddle(rain):
    return pd.concat([rain, rain.shift(-1)], axis=1).mean(axis=1)


# ---------- live ----------

def _get(url, params, headers=None):
    response = requests.get(url, params=params, headers=headers, timeout=60)
    response.raise_for_status()
    return response.json()


def fetch_collisions(start=LIVE_START):
    """Daily counts from NYC Open Data, aggregated on their server."""
    token = os.environ.get("NYC_APP_TOKEN")  # optional, raises the rate limit
    rows = _get(COLLISIONS_URL, {
        "$select": "date_trunc_ymd(crash_date) as date, count(*) as collisions",
        "$where": f"crash_date >= '{start}T00:00:00'",
        "$group": "date",
        "$order": "date",
        "$limit": 50000,
    }, {"X-App-Token": token} if token else None)
    out = pd.DataFrame(rows)
    out["date"] = pd.to_datetime(out["date"])
    return out.set_index("date")["collisions"].astype(float).sort_index()


def fetch_weather(start=LIVE_START, today=None):
    """History from the Open-Meteo archive, then recent days and the forecast."""
    today = today or date.today()
    common = {
        **CENTRAL_PARK,
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum",
        "temperature_unit": "fahrenheit",
        "precipitation_unit": "inch",
        "timezone": "America/New_York",
    }
    archive_end = today - timedelta(days=7)
    history = _get(ARCHIVE_URL, {**common, "start_date": start, "end_date": str(archive_end)})
    recent = _get(FORECAST_URL, {**common, "past_days": 14, "forecast_days": FORECAST_DAYS + 1})
    history, recent = _weather_frame(history), _weather_frame(recent)
    return pd.concat([history, recent[recent.index > history.index.max()]])


def _weather_frame(payload):
    daily = pd.DataFrame(payload["daily"])
    out = pd.DataFrame({
        "temp_f": (daily["temperature_2m_max"] + daily["temperature_2m_min"]) / 2,
        "rain_in": daily["precipitation_sum"],
    })
    out.index = pd.DatetimeIndex(pd.to_datetime(daily["time"]), name="date")
    return out.dropna()


def load_live(today=None):
    today = today or date.today()
    collisions = fetch_collisions()
    last_mature = pd.Timestamp(today - timedelta(days=IMMATURE_DAYS))
    collisions = collisions[collisions.index <= last_mature]
    if (last_mature - collisions.index.max()).days > 7:
        raise ValueError(f"Collision feed looks stale: latest day is {collisions.index.max():%Y-%m-%d}")
    return check(fetch_weather(today=today).join(collisions)[["collisions", "temp_f", "rain_in"]])


# ---------- shared ----------

def check(df):
    """Stop loudly rather than train on gaps, duplicates or placeholder values."""
    if df.index.has_duplicates:
        raise ValueError("Duplicate dates")
    gaps = pd.date_range(df.index.min(), df.index.max()).difference(df.index)
    if len(gaps):
        raise ValueError(f"{len(gaps)} missing dates, first {gaps[0]:%Y-%m-%d}")
    if df[["temp_f", "rain_in"]].isna().any().any():
        raise ValueError("Missing weather")
    if not df["temp_f"].between(-30, 120).all() or not df["rain_in"].between(0, 20).all():
        raise ValueError("Impossible weather value: check missing-data codes and units")
    known = df["collisions"].dropna()
    if df.loc[: known.index.max(), "collisions"].isna().any():
        raise ValueError("Missing collision counts inside the history")
    return df


def load(source):
    return {"csv": load_csv, "live": load_live}[source]()
