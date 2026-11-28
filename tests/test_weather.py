"""Weather downloader logic, tested with a fake Open-Meteo (no network)."""
from datetime import date, timedelta

import numpy as np
import pandas as pd

from src.ingestion import weather as wx


def fake_payload(start, end):
    days = pd.date_range(start, end)
    n = len(days)
    return {"daily": {"time": [d.strftime("%Y-%m-%d") for d in days],
                      "temperature_2m_max": [15.0] * n, "temperature_2m_min": [5.0] * n,
                      "temperature_2m_mean": [10.0] * n, "precipitation_sum": [1.0] * n,
                      "snowfall_sum": [0.0] * n, "wind_speed_10m_max": [20.0] * n}}


class FakeResp:
    def __init__(self, payload): self._p = payload
    def raise_for_status(self): pass
    def json(self): return self._p


def test_download_combines_archive_and_recent_forecast(monkeypatch):
    today = date.today()
    calls = []

    def fake_get(url, params=None, timeout=None):
        calls.append(url)
        if url == wx.ARCHIVE_URL:
            return FakeResp(fake_payload(params["start_date"], params["end_date"]))
        past = params["past_days"]
        return FakeResp(fake_payload(today - timedelta(days=past), today))  # also contains 'today'

    monkeypatch.setattr(wx.requests, "get", fake_get)
    start, end = "2024-01-01", (today - timedelta(days=1)).isoformat()
    df = wx.download_weather(start, end, 40.7, -74.0)

    assert calls == [wx.ARCHIVE_URL, wx.FORECAST_URL]
    assert list(df.columns) == ["day", "temp_max", "temp_min", "temp_mean", "precip_mm", "snowfall_cm", "wind_max"]
    assert df["day"].min() == pd.Timestamp(start) and df["day"].max() == pd.Timestamp(end)
    assert df["day"].is_unique and df["day"].is_monotonic_increasing
    assert len(df) == (pd.Timestamp(end) - pd.Timestamp(start)).days + 1   # no gaps
    assert not df.isna().any().any()