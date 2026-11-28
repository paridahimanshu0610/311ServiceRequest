"""DriftSuite: all monitors in one object, driven one day at a time.

Reference period = the `ref_days` days up to the moment the current model was trained.
It is reset every time the model is retrained, so after a retrain the new normal becomes the reference.

Signals per day (all computed only from data observed up to that day):
  ks_weather    covariate shift, temperature anomaly, KS statistic
  psi_borough   covariate shift, borough mix, PSI
  ks_label      label shift, standardized request counts, largest KS over categories
  ks_label_cat  the category with the largest KS
  wape_ratio    concept drift evidence, recent WAPE / earlier WAPE (overall error stream)
  adwin_up      ADWIN upward alarm on the daily error (any monitor)
  ph_up         Page-Hinkley upward alarm on the daily error (any monitor)
  err_<key>     the daily error of each monitor (all and each category), used for calibration
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.drift.covariate import borough_shares, build_climatology
from src.drift.label_shift import LabelReference, label_stats
from src.drift.performance_monitor import ErrorMonitor
from src.drift.stats import ks_stat, psi
from src.retraining.replay_data import ReplayData


class DriftSuite:
    def __init__(self, rd: ReplayData, weather: pd.DataFrame | None, window_days: int = 28, ref_days: int = 365,
                 perf_window: int = 7, perf_ref: int = 56, adwin_delta: float | None = 0.1,
                 ph: dict | None = None):
        """ph: None (no Page-Hinkley) or {"delta":..., "threshold":..., "stats": {key: (mu, sd)}}"""
        self.rd, self.window_days, self.ref_days = rd, int(window_days), int(ref_days)
        n_days = len(rd.days)
        self.logy = np.log1p(rd.y)
        self.day_of_row = np.repeat(np.arange(n_days), rd.hi - rd.lo)

        # borough totals per day
        B = np.zeros((n_days, len(rd.boroughs)))
        np.add.at(B, (self.day_of_row, rd.boro_code), rd.y)
        self.B = B

        # temperature per day (observed)
        if weather is not None and "temp_mean" in weather:
            w = weather.copy()
            w["day"] = pd.to_datetime(w["day"])
            t = w.set_index("day")["temp_mean"].reindex(rd.days).ffill().bfill()
            self.temp = t
            self.doy = rd.days.day_of_year.to_numpy()
        else:
            self.temp = None

        self.keys = ["all"] + list(rd.cats)
        self.ph = ph
        self._monitor_args = dict(perf_window=perf_window, perf_ref=perf_ref, adwin_delta=adwin_delta)
        self.monitors = self._make_monitors()
        self.ref_end = None

    def _make_monitors(self) -> dict:
        mons = {}
        for k in self.keys:
            ph_cfg = None
            if self.ph is not None:
                mu, sd = self.ph["stats"][k]
                ph_cfg = {"delta": self.ph["delta"], "threshold": self.ph["threshold"], "mu": mu, "sd": sd}
            mons[k] = ErrorMonitor(ph=ph_cfg, **self._monitor_args)
        return mons

    # ------------------------------------------------------------------ reference
    def set_reference(self, end_i: int, reset_error_detectors: bool = True) -> None:
        rd = self.rd
        first = max(0, end_i - self.ref_days + 1)
        self.ref_end = end_i
        if self.temp is not None:
            clim = build_climatology(self.temp.iloc[: end_i + 1])
            self.anom = self.temp.to_numpy() - clim[self.doy]
            self.anom_ref_sorted = np.sort(self.anom[first: end_i + 1])
        self.borough_ref = self.B[first: end_i + 1].sum(axis=0)
        self.label_ref = LabelReference(rd.sid_code, rd.month, self.logy, rd.cat_code,
                                        int(rd.lo[first]), int(rd.hi[end_i]), rd.n_series, len(rd.cats))
        if reset_error_detectors:
            for m in self.monitors.values():
                m.reset_detectors()

    # ------------------------------------------------------------------ daily update
    def update(self, i: int, abs_err: dict, y_sum: dict) -> dict:
        """abs_err / y_sum: sums for key 'all' and for each category on day index i."""
        rd = self.rd
        first = max(0, i - self.window_days + 1)
        out: dict = {}

        if self.temp is not None:
            out["ks_weather"] = ks_stat(self.anom[first: i + 1], self.anom_ref_sorted, b_sorted=True)
        else:
            out["ks_weather"] = np.nan
        out["psi_borough"] = psi(borough_shares(self.borough_ref), borough_shares(self.B[first: i + 1].sum(axis=0)))

        lo, hi = int(rd.lo[first]), int(rd.hi[i])
        ls = label_stats(self.label_ref.z_all[lo:hi], rd.cat_code[lo:hi], self.label_ref)
        out["ks_label"] = ls["ks_label"]
        out["ks_label_cat"] = rd.cats[ls["ks_label_group"]] if ls["ks_label_group"] >= 0 else ""

        adwin, ph = 0.0, 0.0
        for k in self.keys:
            s = self.monitors[k].update(abs_err[k], y_sum[k])
            out[f"err_{k}"] = s["err_daily"]
            if k == "all":
                out["wape_ratio"] = s["wape_ratio"]      # overall stream only: single categories are too noisy
            adwin = max(adwin, s["adwin_up"])
            ph = max(ph, s["ph_up"])
        out["adwin_up"], out["ph_up"] = adwin, ph
        return out