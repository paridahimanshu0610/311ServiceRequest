"""Inject KNOWN drift events into a copy of the data, so detectors and policies can be scored
against events with exact start dates (detection delay, recovery time).

Event types
  level_shift           category counts x factor from `start`                    (label shift)
  trend                 counts drift linearly to x factor over `ramp_days`        (gradual label shift)
  weather_relationship  on cold days (temp_mean < cold_below) counts x factor     (concept drift:
                        same weather, different demand)
  weather_feed_offset   the temperature INPUT reads `offset` degrees C warmer,    (covariate shift:
                        while the real demand is unchanged                         inputs move, y does not)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_INJECTIONS = [
    {"name": "inj_level_parking", "type": "level_shift", "category": "vehicles_parking",
     "start": "2025-05-05", "factor": 1.35, "family": "label"},
    {"name": "inj_trend_noise", "type": "trend", "category": "noise",
     "start": "2025-08-04", "factor": 0.75, "ramp_days": 90, "family": "label"},
    {"name": "inj_weather_rel_heat", "type": "weather_relationship", "category": "heat_hot_water",
     "start": "2025-11-10", "factor": 1.6, "cold_below": 5.0, "family": "concept"},
    {"name": "inj_weather_feed", "type": "weather_feed_offset", "category": None,
     "start": "2026-02-02", "offset": 6.0, "family": "covariate"},
]


def inject_drift(daily: pd.DataFrame, weather: pd.DataFrame, events: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return modified copies of (daily, weather). `daily` is the complete grid (day, category, borough, n, ...)."""
    d = daily.copy()
    w = weather.copy()
    w["day"] = pd.to_datetime(w["day"])
    true_temp = w.set_index("day")["temp_mean"]          # the real temperature, before any feed offset
    n = d["n"].to_numpy(float)

    for ev in events:
        start = pd.Timestamp(ev["start"])
        after = (d["day"] >= start).to_numpy()
        in_cat = np.ones(len(d), bool) if ev.get("category") is None else (d["category"] == ev["category"]).to_numpy()
        t = ev["type"]
        if t == "level_shift":
            n = np.where(after & in_cat, n * ev["factor"], n)
        elif t == "trend":
            ramp = max(int(ev.get("ramp_days", 60)), 1)
            frac = np.clip((d["day"] - start).dt.days.to_numpy() / ramp, 0, 1)
            mult = 1.0 + (ev["factor"] - 1.0) * frac
            n = np.where(after & in_cat, n * mult, n)
        elif t == "weather_relationship":
            temp = d["day"].map(true_temp).to_numpy(float)
            cold = np.nan_to_num(temp, nan=np.inf) < ev.get("cold_below", 5.0)
            n = np.where(after & in_cat & cold, n * ev["factor"], n)
        elif t == "weather_feed_offset":
            m = w["day"] >= start
            for c in ("temp_mean", "temp_min", "temp_max"):
                if c in w:
                    w.loc[m, c] = w.loc[m, c] + ev["offset"]
        else:
            raise ValueError(f"Unknown injection type: {t}")

    d["n"] = np.rint(n).astype("int64")
    return d, w


# Events already seen in the real data (from the Phase 1 and 2 analysis). Used to score alarms and recovery.
# "approx" = the start date is an estimate. Check it against your plots and edit configs/config.yaml.
NATURAL_EVENTS = [
    {"name": "noise_drop_2025-01", "category": "noise", "start": "2025-01-14", "family": "label", "approx": False},
    {"name": "heat_season_start_2025", "category": "heat_hot_water", "start": "2025-10-01", "family": "label", "approx": True},
    {"name": "sanitation_shift_2026", "category": "sanitation_pests", "start": "2026-02-01", "family": "label", "approx": True},
    {"name": "heat_season_start_2026", "category": "heat_hot_water", "start": "2026-10-01", "family": "label", "approx": True},
]