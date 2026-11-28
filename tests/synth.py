"""Small synthetic data helpers shared by the Phase 3 tests."""
import numpy as np
import pandas as pd

from src.features.build_features import build_feature_table, complete_grid

CATS = ["noise", "heat_hot_water", "vehicles_parking"]
BOROS = ["BRONX", "QUEENS"]


def make_weather(start="2023-01-01", end="2025-12-31", seed=1):
    rng = np.random.default_rng(seed)
    days = pd.date_range(start, end)
    doy = days.day_of_year.to_numpy()
    t = 12 - 14 * np.cos(2 * np.pi * (doy - 15) / 365.25) + rng.normal(0, 3, len(days))
    return pd.DataFrame({"day": days, "temp_mean": t, "temp_min": t - 4, "temp_max": t + 4,
                         "precip_mm": rng.gamma(0.7, 4, len(days)), "snowfall_cm": np.where(t < 0, 1.0, 0.0),
                         "wind_max": 20.0})


def make_daily(start="2023-01-01", end="2025-12-31", seed=0, weather=None):
    rng = np.random.default_rng(seed)
    days = pd.date_range(start, end)
    w = weather if weather is not None else make_weather(start, end)
    hdd = np.clip(18.3 - w.set_index("day")["temp_mean"].reindex(days).to_numpy(), 0, None)
    rows = []
    for c in CATS:
        for b in BOROS:
            if c == "heat_hot_water":
                lam = 5 + 6 * hdd
            elif c == "noise":
                lam = np.full(len(days), 120.0) * np.where(days.day_of_week >= 5, 1.2, 1.0)
            else:
                lam = 80 * (1 + 0.0006 * np.arange(len(days)))
            n = rng.poisson(lam)
            rows.append(pd.DataFrame({"day": days, "category": c, "borough": b, "n": n}))
    return complete_grid(pd.concat(rows, ignore_index=True), CATS, BOROS, drop_last_days=0)


def make_rd(horizon=1, **kw):
    from src.retraining.replay_data import ReplayData
    w = make_weather()
    daily = make_daily(weather=w, **kw)
    table = build_feature_table(daily, horizon, weather=w)
    return ReplayData(table, horizon), w, daily