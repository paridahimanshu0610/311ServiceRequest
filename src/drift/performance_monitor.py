"""Model-performance monitoring (the only way to see CONCEPT drift).

The daily forecast error is tracked as one number per day:
    e_t = sum |actual - forecast| / sum actual       (daily WAPE)

Signals produced each day
  wape_ratio  WAPE of the last `perf_window` days / WAPE of the `perf_ref` days before them
  adwin_up    1 if ADWIN detects an UPWARD change in the mean of e_t (adaptive windowing)
  ph_up       1 if the Page-Hinkley test detects an upward change in e_t
"""
from __future__ import annotations

import numpy as np

from src.drift.stats import PageHinkley

try:  # river is only needed for ADWIN
    from river.drift import ADWIN
except Exception:  # pragma: no cover
    ADWIN = None


def make_adwin(delta: float):
    """ADWIN that checks after every observation. Its bound assumes values in [0, 1], so for a small,
    smooth stream like daily WAPE it needs a fairly large delta to react within weeks."""
    if ADWIN is None:
        raise ImportError("ADWIN needs the 'river' package: pip install river")
    return ADWIN(delta=delta, clock=1)


class ErrorMonitor:
    def __init__(self, perf_window: int = 7, perf_ref: int = 56, adwin_delta: float | None = None,
                 ph: dict | None = None):
        self.perf_window, self.perf_ref = perf_window, perf_ref
        self.adwin_delta = adwin_delta
        self.ph_cfg = dict(ph) if ph else None
        self.abs_err: list[float] = []
        self.y_sum: list[float] = []
        self.reset_detectors()

    def reset_detectors(self) -> None:
        """Called after a retrain: the new model has a new normal error level."""
        self.adwin = None
        if self.adwin_delta is not None:
            self.adwin = make_adwin(self.adwin_delta)
        self.ph = None
        if self.ph_cfg is not None:
            p = dict(self.ph_cfg)
            self.ph_mu, self.ph_sd = p.pop("mu"), max(p.pop("sd"), 1e-9)
            self.ph = PageHinkley(**p)

    def update(self, abs_err_sum: float, y_sum: float) -> dict:
        e = abs_err_sum / max(y_sum, 1.0)
        self.abs_err.append(abs_err_sum)
        self.y_sum.append(y_sum)

        ratio = np.nan
        n, pw, pr = len(self.abs_err), self.perf_window, self.perf_ref
        if n >= pw + pr:
            a, y = np.asarray(self.abs_err), np.asarray(self.y_sum)
            cur = a[-pw:].sum() / max(y[-pw:].sum(), 1.0)
            ref = a[-(pw + pr):-pw].sum() / max(y[-(pw + pr):-pw].sum(), 1.0)
            ratio = cur / max(ref, 1e-9)

        adwin_up = ph_up = 0.0
        if self.adwin is not None:
            before = self.adwin.estimation
            self.adwin.update(e)
            if self.adwin.drift_detected and self.adwin.estimation > before:
                adwin_up = 1.0
        if self.ph is not None:
            ph_up = 1.0 if self.ph.update((e - self.ph_mu) / self.ph_sd) else 0.0
        return {"err_daily": e, "wape_ratio": ratio, "adwin_up": adwin_up, "ph_up": ph_up}