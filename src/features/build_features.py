"""Build the modeling table for daily forecasting of 311 request counts.

One row = one (series, target day). A series is one category x borough.

Forecast setup (direct multi-horizon forecasting)
  * horizon h: we forecast the count on day T using only data up to the
    "origin" O = T - h. (h = 1 means "predict tomorrow from today".)
  * Every feature below is computed from data on or before O, except
    calendar features (known in advance) and, optionally, the target day's
    weather (see `use_target_day_weather`).

NO FUTURE PEEKING rules enforced here
  * Lags: only lags >= h are created (lag_k = value k days before T).
  * `last_value` and the rolling statistics end at the origin, never at T.
  * `closed_date` / status are never used (they are filled in later).
"""
from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from src.features.categories import build_mapping
from src.utils.config import load_config, resolve_path

ID_COLS = ["day", "origin", "y", "series_id", "category", "borough", "horizon"]
CAT_COLS = ["category", "borough"]
HDD_BASE_C = 18.3  # 65 F. Heating degree days = how far below this the day's mean temperature is.


# --------------------------------------------------------------------------- loading
def complete_grid(daily: pd.DataFrame, categories=None, boroughs=None,
                  drop_last_days: int = 2, data_end=None) -> pd.DataFrame:
    """Make sure every (day, category, borough) exists. Missing days become 0 requests.

    The newest `drop_last_days` days are dropped because they may be incomplete,
    unless `data_end` is given. Freezing `data_end` makes experiments reproducible.
    """
    daily = daily.copy()
    daily["day"] = pd.to_datetime(daily["day"])
    categories = list(categories) if categories else sorted(daily["category"].unique())
    boroughs = list(boroughs) if boroughs else sorted(daily["borough"].unique())
    start = daily["day"].min()
    end = pd.Timestamp(data_end) if data_end else daily["day"].max() - pd.Timedelta(days=drop_last_days)

    idx = pd.MultiIndex.from_product(
        [pd.date_range(start, end, freq="D"), categories, boroughs],
        names=["day", "category", "borough"],
    )
    grid = (daily.groupby(["day", "category", "borough"])["n"].sum()
            .reindex(idx, fill_value=0).rename("n").reset_index())
    grid["n"] = grid["n"].astype("int64")
    grid["series_id"] = grid["category"].astype(str) + "|" + grid["borough"].astype(str)
    return grid.sort_values(["series_id", "day"]).reset_index(drop=True)


def load_daily_series(cfg: dict | None = None) -> pd.DataFrame:
    """Raw monthly Parquet files -> complete daily table (day, category, borough, n, series_id).

    Applies configs/categories.yaml itself, so results do not depend on the EDA notebook.
    """
    cfg = cfg or load_config()
    fc = cfg["forecast"]
    raw = resolve_path(cfg["data"]["raw_dir"]) / "daily_counts"
    if not any(raw.glob("*.parquet")):
        raise FileNotFoundError(f"No Parquet files in {raw}. Run scripts/download_history.sh first.")

    con = duckdb.connect()
    df = con.execute(f"""
        SELECT CAST(day AS DATE) AS day, complaint_type, borough, CAST(SUM(n) AS BIGINT) AS n
        FROM read_parquet('{raw.as_posix()}/*.parquet')
        GROUP BY ALL
    """).df()
    df["day"] = pd.to_datetime(df["day"])
    mapping = build_mapping(df["complaint_type"].unique())
    df["category"] = df["complaint_type"].map(mapping)
    df = df[df["category"].isin(fc["categories"]) & df["borough"].isin(fc["boroughs"])]
    daily = df.groupby(["day", "category", "borough"], as_index=False)["n"].sum()
    return complete_grid(daily, fc["categories"], fc["boroughs"],
                         drop_last_days=fc.get("drop_last_days", 2), data_end=fc.get("data_end"))


# --------------------------------------------------------------------------- weather
def _add_weather(out: pd.DataFrame, weather: pd.DataFrame, horizon: int, use_target_day: bool) -> pd.DataFrame:
    w = weather.copy()
    w["day"] = pd.to_datetime(w["day"])
    w = w.set_index("day").sort_index().asfreq("D")
    w["hdd"] = (HDD_BASE_C - w["temp_mean"]).clip(lower=0)

    feats = pd.DataFrame(index=w.index)
    # Observed weather up to the origin (always safe)
    feats["wx_temp_mean_7d_origin"] = w["temp_mean"].rolling(7, min_periods=4).mean().shift(horizon)
    feats["wx_hdd_7d_origin"] = w["hdd"].rolling(7, min_periods=4).sum().shift(horizon)
    feats["wx_snow_7d_origin"] = w["snowfall_cm"].rolling(7, min_periods=4).sum().shift(horizon)
    if use_target_day:
        # Weather on the target day itself. In real use this would come from a weather FORECAST.
        # Using observed weather assumes a perfect forecast. State this assumption in the report.
        tgt = w[["temp_mean", "temp_min", "temp_max", "precip_mm", "snowfall_cm", "wind_max", "hdd"]]
        feats = feats.join(tgt.add_prefix("wx_"))
    feats.index.name = "day"
    return out.merge(feats.reset_index(), on="day", how="left")


# --------------------------------------------------------------------------- features
def build_feature_table(daily: pd.DataFrame, horizon: int, lags=(7, 14, 21, 28), windows=(7, 28),
                        weather: pd.DataFrame | None = None, use_target_day_weather: bool = True,
                        drop_warmup: bool = True) -> pd.DataFrame:
    """Return the modeling table for one forecast horizon (in days)."""
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    lags = sorted(int(k) for k in lags if k >= horizon)
    if not lags:
        raise ValueError(f"No lag >= horizon={horizon}. Add larger lags in the config.")
    windows = sorted(int(w) for w in windows)

    out = (daily.sort_values(["series_id", "day"])
           .rename(columns={"n": "y"})[["day", "series_id", "category", "borough", "y"]]
           .reset_index(drop=True))
    out["origin"] = out["day"] - pd.Timedelta(days=horizon)
    out["horizon"] = horizon

    grp = out.groupby("series_id", sort=False)["y"]
    for k in lags:
        out[f"lag_{k}"] = grp.shift(k)                      # value k days before the target day (k >= h)

    at_origin = grp.shift(horizon)                           # value on the origin day
    out["last_value"] = at_origin
    by_series = at_origin.groupby(out["series_id"], sort=False)
    for w in windows:
        out[f"roll_mean_{w}"] = by_series.transform(lambda s, w=w: s.rolling(w, min_periods=w).mean())
        out[f"roll_std_{w}"] = by_series.transform(lambda s, w=w: s.rolling(w, min_periods=w).std())
    short, long_ = windows[0], windows[-1]
    out["ratio_short_long"] = out[f"roll_mean_{short}"] / (out[f"roll_mean_{long_}"] + 1.0)

    # Calendar features are known in advance, so they are safe
    d = out["day"]
    out["dow"] = d.dt.day_of_week.astype("int8")
    out["month"] = d.dt.month.astype("int8")
    out["dayofyear"] = d.dt.day_of_year.astype("int16")
    out["weekofyear"] = d.dt.isocalendar().week.astype("int16")
    out["is_weekend"] = (out["dow"] >= 5).astype("int8")
    hol = USFederalHolidayCalendar().holidays(start=d.min() - pd.Timedelta(days=2), end=d.max() + pd.Timedelta(days=2))
    out["is_holiday"] = d.isin(hol).astype("int8")
    out["day_before_holiday"] = (d + pd.Timedelta(days=1)).isin(hol).astype("int8")
    out["day_after_holiday"] = (d - pd.Timedelta(days=1)).isin(hol).astype("int8")

    if weather is not None:
        out = _add_weather(out, weather, horizon, use_target_day_weather)

    if drop_warmup:  # first rows of each series have no full history
        out = out.dropna(subset=[f"lag_{max(lags)}", f"roll_mean_{long_}"])
    return out.sort_values(["series_id", "day"]).reset_index(drop=True)


def feature_columns(table: pd.DataFrame) -> tuple[list[str], list[str]]:
    """(numeric feature columns, categorical feature columns)."""
    numeric = [c for c in table.columns if c not in ID_COLS]
    return numeric, list(CAT_COLS)