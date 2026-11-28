"""Download daily NYC weather from Open-Meteo (free, open data, CC BY 4.0).

Archive data lags about 5 days, so the most recent days are filled from the
forecast endpoint (which also serves recent observations/analysis).

Run from the repo root:
    python -m src.ingestion.weather
"""
from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import requests

from src.utils.config import load_config, resolve_path
from src.utils.logging import get_logger

log = get_logger(__name__)

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
DAILY_VARS = [
    "temperature_2m_max",
    "temperature_2m_min",
    "temperature_2m_mean",
    "precipitation_sum",
    "snowfall_sum",
    "wind_speed_10m_max",
]
RENAME = {
    "time": "day",
    "temperature_2m_max": "temp_max",
    "temperature_2m_min": "temp_min",
    "temperature_2m_mean": "temp_mean",
    "precipitation_sum": "precip_mm",
    "snowfall_sum": "snowfall_cm",
    "wind_speed_10m_max": "wind_max",
}
ARCHIVE_DELAY_DAYS = 7  # archive is complete up to roughly this many days ago


def _to_frame(payload: dict) -> pd.DataFrame:
    df = pd.DataFrame(payload["daily"]).rename(columns=RENAME)
    df["day"] = pd.to_datetime(df["day"])
    return df


def download_weather(start: str, end: str, latitude: float, longitude: float,
                     timezone: str = "America/New_York") -> pd.DataFrame:
    """Daily weather between start and end (inclusive). Temperatures in C, precip in mm, snow in cm."""
    start_d, end_d = pd.Timestamp(start).date(), pd.Timestamp(end).date()
    archive_end = min(end_d, date.today() - timedelta(days=ARCHIVE_DELAY_DAYS))
    base = {"latitude": latitude, "longitude": longitude, "daily": ",".join(DAILY_VARS), "timezone": timezone}

    resp = requests.get(ARCHIVE_URL, params={**base, "start_date": start_d.isoformat(),
                                             "end_date": archive_end.isoformat()}, timeout=120)
    resp.raise_for_status()
    frames = [_to_frame(resp.json())]

    if end_d > archive_end:  # recent days that the archive does not have yet
        past_days = min((date.today() - archive_end).days + 1, 92)
        resp = requests.get(FORECAST_URL, params={**base, "past_days": past_days, "forecast_days": 1}, timeout=120)
        resp.raise_for_status()
        recent = _to_frame(resp.json())
        frames.append(recent[recent["day"] > pd.Timestamp(archive_end)])

    df = pd.concat(frames, ignore_index=True).drop_duplicates("day").sort_values("day")
    df = df[(df["day"] >= pd.Timestamp(start_d)) & (df["day"] <= pd.Timestamp(end_d))].reset_index(drop=True)
    # fill short gaps only (at most a week)
    value_cols = [c for c in df.columns if c != "day"]
    df[value_cols] = df[value_cols].ffill(limit=7)
    log.info("Weather: %d days, %s to %s", len(df), df["day"].min().date(), df["day"].max().date())
    return df


def load_weather(cfg: dict | None = None, refresh: bool = False) -> pd.DataFrame:
    """Read the cached weather file, downloading it first if needed."""
    cfg = cfg or load_config()
    path = resolve_path(cfg["weather"]["path"])
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    start = pd.Timestamp(cfg["data"]["start_month"] + "-01").date().isoformat()
    end = (date.today() - timedelta(days=1)).isoformat()
    w = cfg["weather"]
    df = download_weather(start, end, w["latitude"], w["longitude"], w.get("timezone", "America/New_York"))
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    log.info("Saved %s", path)
    return df


if __name__ == "__main__":
    out = load_weather(refresh=True)
    print(out.describe().T[["count", "mean", "min", "max"]].round(1))