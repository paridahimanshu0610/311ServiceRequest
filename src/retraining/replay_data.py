"""Day-sorted view of the feature table, shared by the replay engine, monitors and E1."""
from __future__ import annotations

import numpy as np
import pandas as pd


class ReplayData:
    """The feature table sorted by (day, series). All series share the same days, so every
    day is one contiguous block of rows and every window of days is a contiguous slice."""

    def __init__(self, table: pd.DataFrame, horizon: int):
        tbl = table.sort_values(["day", "series_id"]).reset_index(drop=True)
        days = pd.DatetimeIndex(np.sort(tbl["day"].unique()))
        if len(days) > 1 and not ((days[1:] - days[:-1]) == pd.Timedelta(days=1)).all():
            raise ValueError("Table days must be contiguous (one row per series per day).")
        counts = tbl.groupby("day").size()
        if counts.nunique() != 1:
            raise ValueError("Every day must have the same number of series.")
        d = tbl["day"].to_numpy()
        self.tbl = tbl
        self.horizon = int(horizon)
        self.days = days
        self.lo = np.searchsorted(d, days.to_numpy(), side="left")
        self.hi = np.searchsorted(d, days.to_numpy(), side="right")
        self.y = tbl["y"].to_numpy(float)
        self.sid_code = pd.factorize(tbl["series_id"], sort=True)[0]
        self.n_series = int(self.sid_code.max()) + 1
        self.cats = sorted(tbl["category"].unique())
        self.cat_code = pd.Categorical(tbl["category"], categories=self.cats).codes.astype(int)
        self.boroughs = sorted(tbl["borough"].unique())
        self.boro_code = pd.Categorical(tbl["borough"], categories=self.boroughs).codes.astype(int)
        self.month = tbl["day"].dt.month.to_numpy().astype(int)

    def idx(self, day) -> int:
        """Index of a day (clipped into the available range)."""
        t = pd.Timestamp(day)
        if t <= self.days[0]:
            return 0
        if t >= self.days[-1]:
            return len(self.days) - 1
        return int(self.days.get_loc(t))

    def window_slice(self, end_i: int, window_days: int | None) -> tuple[int, int, int]:
        """Row slice (lo, hi) and first day index for the `window_days` days ending at day index end_i."""
        first = 0 if window_days is None else max(0, end_i - int(window_days) + 1)
        return int(self.lo[first]), int(self.hi[end_i]), first