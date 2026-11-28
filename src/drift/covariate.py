"""Covariate shift: has the distribution of the model INPUTS changed?

Two input groups are monitored, each compared with the reference period (the data the current
model was trained on):
  * Weather (continuous)       temperature ANOMALY = temperature - normal temperature for that
                               day of year. Anomalies remove the normal seasonal swing, so only
                               unusual weather counts. Method: KS statistic.
  * Borough mix (categorical)  share of requests per borough. Method: PSI.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.drift.stats import ks_stat, psi


def build_climatology(temp: pd.Series, smooth_half_width: int = 7) -> np.ndarray:
    """Normal temperature for each day of year (index 1..366), from the given history only."""
    s = temp.dropna()
    doy = s.index.day_of_year.to_numpy()
    sums = np.bincount(doy, weights=s.to_numpy(float), minlength=367)
    cnt = np.bincount(doy, minlength=367)
    mean = np.full(366, np.nan)
    ok = cnt[1:] > 0
    mean[ok] = sums[1:][ok] / cnt[1:][ok]
    x = np.arange(1, 367)
    mean = np.zeros(366) if ok.sum() == 0 else np.interp(x, x[ok], mean[ok], period=366)
    k = smooth_half_width
    padded = np.concatenate([mean[-k:], mean, mean[:k]])
    smooth = np.convolve(padded, np.ones(2 * k + 1) / (2 * k + 1), mode="valid")
    clim = np.empty(367)
    clim[1:] = smooth
    clim[0] = smooth[0]
    return clim


def borough_shares(sums: np.ndarray) -> np.ndarray:
    sums = np.asarray(sums, float)
    return sums / max(sums.sum(), 1e-9)


def covariate_stats(anom_window: np.ndarray, anom_ref_sorted: np.ndarray,
                    borough_window: np.ndarray, borough_ref: np.ndarray) -> dict:
    """Weather KS statistic and borough-mix PSI for the recent window vs the reference."""
    return {
        "ks_weather": ks_stat(anom_window, anom_ref_sorted, b_sorted=True),
        "psi_borough": psi(borough_shares(borough_ref), borough_shares(borough_window)),
    }