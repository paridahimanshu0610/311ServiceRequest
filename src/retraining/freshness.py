"""E1: how much does fresh data help, and which training window is best?

For every test block (default 28 days) and every combination of
  window  how many days of history the model is trained on (60, 120, 240, 365, all)
  age     how stale the model is at the start of the block (0 = trained on data up to the day before)
a model is trained and scored on the block. Averaging over blocks gives, for each combination, the
error you can expect from a model of that age and window.

    gain from fresh data = WAPE(age = a) / WAPE(age = 0)  - 1     (how much worse a stale model is)

The model is fixed during a block, so the real staleness grows by up to `block_days` more days.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.models.lightgbm_model import LGBMForecaster
from src.retraining.replay_data import ReplayData

MIN_TRAIN_DAYS = 30     # skip a (window, age) combination if it leaves fewer than ~30 days of training data


def freshness_grid(rd: ReplayData, windows, ages, start, end=None, block_days: int = 28,
                   lgbm_params: dict | None = None, progress: bool = True, model_factory=None) -> pd.DataFrame:
    """Long table: window, age, block_start, category, abs_err, y_sum.

    model_factory: optional callable returning an untrained forecaster (default: LightGBM with lgbm_params).
    """
    h = rd.horizon
    lgbm_params = lgbm_params or {"n_estimators": 150, "learning_rate": 0.1}
    if model_factory is None:
        def model_factory():
            return LGBMForecaster((), **lgbm_params)
    si = rd.idx(start)
    ei = rd.idx(end) if end is not None else len(rd.days) - 1
    blocks = [(b, min(b + block_days - 1, ei)) for b in range(si, ei + 1, block_days)]
    n_cat = len(rd.cats)
    rows = []
    jobs = [(b, e, a, w) for (b, e) in blocks for a in ages for w in windows]
    for b, e, age, win in tqdm(jobs, desc="E1 fits", disable=not progress, leave=False):
        train_end = b - h - int(age)
        if train_end < 0:
            continue
        lo, hi, _ = rd.window_slice(train_end, win)
        if hi - lo < MIN_TRAIN_DAYS * rd.n_series:
            continue
        model = model_factory().fit(rd.tbl.iloc[lo:hi])
        tl, th = int(rd.lo[b]), int(rd.hi[e])
        test = rd.tbl.iloc[tl:th]
        pred = model.predict(test)["point"].to_numpy()
        ae = np.abs(rd.y[tl:th] - pred)
        cat = rd.cat_code[tl:th]
        ae_c = np.bincount(cat, weights=ae, minlength=n_cat)
        y_c = np.bincount(cat, weights=rd.y[tl:th], minlength=n_cat)
        for k, c in enumerate(rd.cats):
            rows.append({"window": "all" if win is None else int(win), "age": int(age),
                         "block_start": rd.days[b], "category": c, "abs_err": ae_c[k], "y_sum": y_c[k]})
    return pd.DataFrame(rows)


def wape_table(grid: pd.DataFrame, by: str | None = None) -> pd.DataFrame:
    """WAPE for each window (rows) and age (columns), overall or for one category."""
    g = grid if by is None else grid[grid["category"] == by]
    t = g.groupby(["window", "age"]).agg(ae=("abs_err", "sum"), y=("y_sum", "sum"))
    w = (t["ae"] / t["y"]).unstack("age")
    order = sorted(w.index, key=lambda x: 10 ** 9 if x == "all" else x)
    return w.loc[order]


def freshness_gain(wape: pd.DataFrame) -> pd.DataFrame:
    """Relative error increase vs a model with age 0, for each window. Positive = worse when stale."""
    return wape.div(wape[0], axis=0) - 1.0


def choose_window(wape: pd.DataFrame, tol: float = 0.01):
    """Shortest window whose age-0 WAPE is within `tol` (relative) of the best window. 'all' counts as longest."""
    col = wape[0].dropna()
    best = col.min()
    ok = [w for w in col.index if col[w] <= best * (1 + tol)]
    ok.sort(key=lambda x: 10 ** 9 if x == "all" else x)
    pick = ok[0]
    return None if pick == "all" else int(pick)


def tune_per_window(rd: ReplayData, windows, alphas, make_model, start, end=None, block_days: int = 28,
                    progress: bool = False):
    """Pick the ridge penalty separately for every training window.

    A short window has few rows for many columns, so it needs a stronger penalty than a long one. Comparing
    windows with one shared penalty would blame the window for what is really under-regularisation.
    make_model(alpha) -> untrained forecaster. Models are trained on the window before each block (age 0)
    and scored on the block. Returns (best alpha per window, WAPE table with windows as rows).
    """
    rows = {}
    for a in alphas:
        g = freshness_grid(rd, windows, [0], start, end, block_days, progress=progress,
                           model_factory=lambda a=a: make_model(a))
        t = g.groupby("window").agg(ae=("abs_err", "sum"), y=("y_sum", "sum"))
        rows[a] = t["ae"] / t["y"]
    table = pd.DataFrame(rows)
    order = sorted(table.index, key=lambda x: 10 ** 9 if x == "all" else x)
    table = table.loc[order]
    best = {(None if w == "all" else int(w)): float(table.loc[w].idxmin()) for w in table.index}
    return best, table