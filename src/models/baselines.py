"""Baseline models that every other model has to beat.

SeasonalNaive    "same weekday last week"
SeasonalAverage  average of the same weekday over the last few weeks
ETSBaseline      exponential smoothing (level + damped trend + weekly season), one per series

The two lag baselines also give a quantile forecast: point forecast plus the series' own
recent empirical error quantile. This gives the LightGBM quantile models a fair baseline.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from src.models.base import Forecaster, quantile_col


class _LagBaseline(Forecaster):
    def __init__(self, quantiles=(0.5, 0.9), resid_window_days: int = 365):
        self.quantiles = tuple(quantiles)
        self.resid_window_days = resid_window_days
        self._resid_q: dict[float, pd.Series] = {}

    def _point(self, df: pd.DataFrame) -> pd.Series:
        raise NotImplementedError

    @staticmethod
    def _weekly_lag_cols(df: pd.DataFrame, horizon: int) -> list[str]:
        cols = [c for c in df.columns if c.startswith("lag_")]
        ks = sorted(int(c[4:]) for c in cols)
        weekly = [f"lag_{k}" for k in ks if k % 7 == 0 and k >= horizon]
        if not weekly:
            raise ValueError("Need at least one weekly lag (7, 14, ...) that is >= the horizon.")
        return weekly

    def fit(self, train, history):
        recent = train[train["day"] > train["day"].max() - pd.Timedelta(days=self.resid_window_days)]
        resid = recent["y"] - self._point(recent)
        for tau in self.quantiles:
            self._resid_q[tau] = resid.groupby(recent["series_id"]).quantile(tau)
        return self

    def predict(self, test, history):
        point = self._point(test).clip(lower=0)
        out = pd.DataFrame({"point": point.to_numpy()}, index=test.index)
        for tau in self.quantiles:
            shift = test["series_id"].map(self._resid_q[tau]).fillna(0.0)
            out[quantile_col(tau)] = np.maximum(point + shift, 0).to_numpy()
        return out


class SeasonalNaive(_LagBaseline):
    name = "seasonal_naive"

    def _point(self, df):
        return df[self._weekly_lag_cols(df, int(df["horizon"].iloc[0]))[0]]


class SeasonalAverage(_LagBaseline):
    name = "seasonal_avg"

    def _point(self, df):
        return df[self._weekly_lag_cols(df, int(df["horizon"].iloc[0]))].mean(axis=1)


class ETSBaseline(Forecaster):
    """Per-series exponential smoothing.

    Parameters are fit once per fold on the training window. Each forecast then refilters
    the last `filter_window_days` days up to the forecast origin with those fixed parameters,
    so it only ever sees data available at the origin. Point forecasts only.
    """

    name = "ets"

    def __init__(self, horizon: int, fit_window_days: int = 730, filter_window_days: int = 365):
        self.horizon = horizon
        self.fit_window_days = fit_window_days
        self.filter_window_days = filter_window_days
        self.quantiles = ()
        self._params: dict[str, dict] = {}
        self._wide: pd.DataFrame | None = None

    @staticmethod
    def _model(y: np.ndarray, **kw):
        from statsmodels.tsa.holtwinters import ExponentialSmoothing
        return ExponentialSmoothing(y, trend="add", damped_trend=True, seasonal="add",
                                    seasonal_periods=7, **kw)

    def fit(self, train, history):
        self._wide = history.pivot(index="day", columns="series_id", values="y")
        end = train["day"].max()
        window = self._wide.loc[end - pd.Timedelta(days=self.fit_window_days - 1): end]
        default = dict(smoothing_level=0.3, smoothing_trend=0.05, smoothing_seasonal=0.1, damping_trend=0.95)
        for sid in self._wide.columns:
            y = window[sid].to_numpy(float)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    res = self._model(y, initialization_method="estimated").fit(optimized=True)
                p = res.params
                self._params[sid] = {k: float(p[k]) for k in default}
            except Exception:
                self._params[sid] = default
        return self

    def _forecast_one(self, y: np.ndarray, params: dict) -> float:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = self._model(y, initialization_method="heuristic").fit(optimized=False, **params)
                return float(res.forecast(self.horizon)[-1])
        except Exception:
            return float(y[-7:].mean())  # fall back to a simple average if the filter fails

    def predict(self, test, history):
        preds = np.empty(len(test))
        h = pd.Timedelta(days=self.horizon)
        win = pd.Timedelta(days=self.filter_window_days - 1)
        for pos, (sid, day) in enumerate(zip(test["series_id"].to_numpy(), test["day"].to_numpy())):
            origin = pd.Timestamp(day) - h
            y = self._wide.loc[origin - win: origin, sid].to_numpy(float)   # data up to the origin only
            preds[pos] = self._forecast_one(y, self._params[sid])
        return pd.DataFrame({"point": np.clip(preds, 0, None)}, index=test.index)