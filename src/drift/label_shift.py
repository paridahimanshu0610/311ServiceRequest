"""Label shift: has the distribution of the TARGET (request counts) changed?

Raw counts have strong seasonality and very different sizes per series, so they are standardized:
    z = (log(1 + y) - normal level of this series in this calendar month) / typical spread
where "normal level" and "typical spread" (per series and calendar month) come from the reference period only. Recent z values are
then compared with the reference z values with the KS statistic, separately for each GROUP
(here: category), so a shift in one category is not diluted by the others.
"""
from __future__ import annotations

import numpy as np

from src.drift.stats import ks_stat

MIN_DAYS_PER_MONTH = 5


class LabelReference:
    def __init__(self, sid_code, month, logy, group_code, lo: int, hi: int,
                 n_series: int, n_groups: int, max_ref: int = 5000):
        key = sid_code * 13 + month
        tr_key, tr_y, tr_sid = key[lo:hi], logy[lo:hi], sid_code[lo:hi]

        size = n_series * 13
        sums = np.bincount(tr_key, weights=tr_y, minlength=size)
        cnt = np.bincount(tr_key, minlength=size)
        n_ser = np.maximum(np.bincount(tr_sid, minlength=n_series), 1)
        ser_mean = np.bincount(tr_sid, weights=tr_y, minlength=n_series) / n_ser

        base = np.where(cnt >= MIN_DAYS_PER_MONTH, sums / np.maximum(cnt, 1), np.nan)
        base_all = base[key]
        base_all = np.where(np.isnan(base_all), ser_mean[sid_code], base_all)

        resid = tr_y - base_all[lo:hi]
        var_ser = np.bincount(tr_sid, weights=resid ** 2, minlength=n_series) / n_ser
        var_mon = np.bincount(tr_key, weights=resid ** 2, minlength=size) / np.maximum(cnt, 1)
        k = 10.0     # shrink the month-specific variance towards the series variance
        var = (cnt * var_mon + k * np.repeat(var_ser, 13)) / (cnt + k)
        sd_all = np.maximum(np.sqrt(var), 0.05)[key]

        self.z_all = (logy - base_all) / sd_all
        ref_z, ref_g = self.z_all[lo:hi], group_code[lo:hi]
        self.ref_sorted = []
        for g in range(n_groups):
            r = ref_z[ref_g == g]
            r = r[:: max(1, len(r) // max_ref)]
            self.ref_sorted.append(np.sort(r))


def label_stats(z_window: np.ndarray, group_window: np.ndarray, ref: LabelReference) -> dict:
    """KS per group. Returns the largest and which group it is."""
    best, best_g = np.nan, -1
    for g, ref_sorted in enumerate(ref.ref_sorted):
        zw = z_window[group_window == g]
        if len(zw) == 0 or len(ref_sorted) == 0:
            continue
        v = ks_stat(zw, ref_sorted, b_sorted=True)
        if np.isnan(best) or v > best:
            best, best_g = v, g
    return {"ks_label": best, "ks_label_group": best_g}