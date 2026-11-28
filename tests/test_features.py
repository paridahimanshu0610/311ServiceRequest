"""Feature tests. The most important one: features must not depend on the future."""
import numpy as np
import pandas as pd
import pytest

from src.features.build_features import build_feature_table, complete_grid, feature_columns

CATS, BOROS = ["noise", "heat_hot_water"], ["BRONX", "QUEENS"]


def make_daily(n_days=150, seed=0, drop_some=True):
    rng = np.random.default_rng(seed)
    days = pd.date_range("2024-01-01", periods=n_days)
    rows = [(d, c, b, int(rng.poisson(50 + 10 * (d.day_of_week < 5))))
            for d in days for c in CATS for b in BOROS]
    df = pd.DataFrame(rows, columns=["day", "category", "borough", "n"])
    if drop_some:  # remove a few rows: they must come back as zeros
        df = df.drop(df.sample(5, random_state=1).index)
    return df


def make_weather(n_days=150, seed=1):
    rng = np.random.default_rng(seed)
    days = pd.date_range("2024-01-01", periods=n_days)
    t = 10 + rng.normal(0, 5, n_days)
    return pd.DataFrame({"day": days, "temp_mean": t, "temp_min": t - 4, "temp_max": t + 4,
                         "precip_mm": rng.gamma(1, 2, n_days), "snowfall_cm": 0.0, "wind_max": 20.0})


def test_grid_is_complete_and_missing_days_are_zero():
    daily = make_daily()
    grid = complete_grid(daily, CATS, BOROS, drop_last_days=0)
    assert len(grid) == 150 * len(CATS) * len(BOROS)
    assert grid.groupby("series_id").size().nunique() == 1
    assert (grid["n"] >= 0).all()
    assert grid["n"].isna().sum() == 0


@pytest.mark.parametrize("h", [1, 7])
def test_lags_never_use_shorter_than_horizon(h):
    grid = complete_grid(make_daily(), CATS, BOROS, drop_last_days=0)
    tab = build_feature_table(grid, horizon=h)
    ks = [int(c[4:]) for c in tab.columns if c.startswith("lag_")]
    assert ks and min(ks) >= h


def test_target_and_lag_alignment():
    grid = complete_grid(make_daily(), CATS, BOROS, drop_last_days=0)
    h = 3
    tab = build_feature_table(grid, horizon=h)
    wide = grid.pivot(index="day", columns="series_id", values="n")
    for _, r in tab.sample(40, random_state=0).iterrows():
        assert r["y"] == wide.loc[r["day"], r["series_id"]]
        assert r["lag_7"] == wide.loc[r["day"] - pd.Timedelta(days=7), r["series_id"]]
        assert r["last_value"] == wide.loc[r["day"] - pd.Timedelta(days=h), r["series_id"]]
        window = wide.loc[r["origin"] - pd.Timedelta(days=6): r["origin"], r["series_id"]]
        assert r["roll_mean_7"] == pytest.approx(window.mean())


@pytest.mark.parametrize("h", [1, 7])
def test_no_future_leakage(h):
    """Change every value after a cutoff day. Features for targets up to cutoff+h must not change."""
    weather = make_weather()
    grid = complete_grid(make_daily(), CATS, BOROS, drop_last_days=0)
    cutoff = pd.Timestamp("2024-04-01")

    grid2 = grid.copy()
    grid2.loc[grid2["day"] > cutoff, "n"] = grid2.loc[grid2["day"] > cutoff, "n"] * 10 + 7
    weather2 = weather.copy()
    weather2.loc[weather2["day"] > cutoff, ["temp_mean", "precip_mm"]] += 50

    a = build_feature_table(grid, h, weather=weather, use_target_day_weather=False)
    b = build_feature_table(grid2, h, weather=weather2, use_target_day_weather=False)
    assert len(a) == len(b)

    num, _ = feature_columns(a)
    safe = a["day"] <= cutoff + pd.Timedelta(days=h)   # origin <= cutoff
    pd.testing.assert_frame_equal(a.loc[safe, num].reset_index(drop=True),
                                  b.loc[safe, num].reset_index(drop=True))

    # Sanity: the test can detect changes (rows after the cutoff do differ)
    later = a["day"] > cutoff + pd.Timedelta(days=h + 1)
    assert not np.allclose(a.loc[later, "last_value"], b.loc[later, "last_value"])


def test_target_day_weather_flag():
    weather = make_weather()
    grid = complete_grid(make_daily(), CATS, BOROS, drop_last_days=0)
    safe = build_feature_table(grid, 1, weather=weather, use_target_day_weather=False)
    oracle = build_feature_table(grid, 1, weather=weather, use_target_day_weather=True)
    assert "wx_temp_mean" not in safe.columns and "wx_temp_mean" in oracle.columns
    assert "wx_temp_mean_7d_origin" in safe.columns


def test_no_nans_in_core_features_after_warmup():
    grid = complete_grid(make_daily(), CATS, BOROS, drop_last_days=0)
    tab = build_feature_table(grid, 7)
    core = [c for c in tab.columns if c.startswith(("lag_", "roll_", "last_value"))]
    assert not tab[core].isna().any().any()