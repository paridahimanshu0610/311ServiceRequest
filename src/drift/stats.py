"""Statistical building blocks for drift detection.

psi          Population Stability Index for a categorical (or binned) distribution
ks_stat      Kolmogorov-Smirnov statistic for a continuous variable (max CDF gap, 0 to 1)
PageHinkley  streaming detector for an increase in the mean of a stream
episode_starts  turns a statistic series + threshold into alarm episodes (with persistence)
"""
from __future__ import annotations

import numpy as np


def psi(p_ref, p_cur, eps: float = 1e-6) -> float:
    """PSI between two probability vectors. About 0 = same, above 0.25 = large shift (rule of thumb)."""
    p = np.clip(np.asarray(p_ref, float), eps, None)
    q = np.clip(np.asarray(p_cur, float), eps, None)
    p, q = p / p.sum(), q / q.sum()
    return float(np.sum((q - p) * np.log(q / p)))


def ks_stat(a, b, b_sorted: bool = False) -> float:
    """Two-sample KS statistic. Pass b_sorted=True if b is already sorted (fast path)."""
    a = np.asarray(a, float)
    a = np.sort(a[~np.isnan(a)])
    b = np.asarray(b, float)
    b = b if b_sorted else np.sort(b[~np.isnan(b)])
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    grid = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, grid, side="right") / len(a)
    cdf_b = np.searchsorted(b, grid, side="right") / len(b)
    return float(np.max(np.abs(cdf_a - cdf_b)))


class PageHinkley:
    """Page-Hinkley test for an UPWARD change in the mean of a stream (e.g. forecast error).

    Feed standardized values (mean 0, sd 1 in the calm period). `delta` is the change we tolerate
    (in sd units). The alarm fires when the cumulative sum rises `threshold` above its minimum.
    """

    def __init__(self, delta: float = 0.5, threshold: float = 10.0, min_instances: int = 14):
        self.delta, self.threshold, self.min_instances = delta, threshold, min_instances
        self.reset()

    def reset(self) -> None:
        self.n, self.m, self.m_min = 0, 0.0, 0.0

    def update(self, x: float) -> bool:
        if x is None or np.isnan(x):
            return False
        self.n += 1
        self.m += x - self.delta          # x is already standardized, so its calm-period mean is 0
        self.m_min = min(self.m_min, self.m)
        if self.n >= self.min_instances and (self.m - self.m_min) > self.threshold:
            self.reset()
            return True
        return False


def episode_starts(values, threshold: float, persist: int = 3, release: int = 14) -> list[int]:
    """Indices where an alarm episode starts.

    An episode starts when the statistic stays above `threshold` for `persist` consecutive days.
    It ends after `release` consecutive days at or below the threshold. NaN counts as 'not above'.
    """
    streak = quiet = 0
    active = False
    starts: list[int] = []
    for i, v in enumerate(np.asarray(values, float)):
        if not np.isnan(v) and v > threshold:
            streak += 1
            quiet = 0
        else:
            streak = 0
            quiet += 1
        if not active and streak >= persist:
            starts.append(i)
            active = True
        if active and quiet >= release:
            active = False
    return starts


def event_days(flags) -> list[int]:
    """Indices where a 0/1 event flag equals 1 (for ADWIN / Page-Hinkley alarms)."""
    return [int(i) for i in np.flatnonzero(np.nan_to_num(np.asarray(flags, float)) > 0)]