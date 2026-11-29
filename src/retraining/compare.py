"""Helpers for comparing model families (LightGBM vs ridge) in notebook 04."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.evaluate import coverage, pinball
from src.models.ridge_model import RidgeForecaster
from src.retraining import freshness as fr


# ----------------------------------------------------------------------------- saved LightGBM results
def read_wape_csv(path) -> pd.DataFrame:
    """Read a saved E1 table (rows = windows, columns = model ages) back with proper labels."""
    df = pd.read_csv(path, index_col=0, dtype={0: str})
    df.index = pd.Index(["all" if str(i) == "all" else int(float(i)) for i in df.index], name="window")
    df.columns = pd.Index([int(float(c)) for c in df.columns], name="age")
    return df


def load_lgbm_results(out_dir) -> dict:
    """Results notebook 03 saved (E1 to E4, thresholds). Missing files come back as None."""
    out = Path(out_dir)

    def read(name, **kw):
        p = out / name
        return pd.read_csv(p, **kw) if p.exists() else None

    res = {"e1": read_wape_csv(out / "e1_selection_wape.csv") if (out / "e1_selection_wape.csv").exists() else None,
           "e3": read("e3_summary.csv", index_col=0), "e4": read("e4_stateful.csv", index_col=[0, 1]),
           "alarms": read("e2_alarms.csv"), "thresholds": read("thresholds.csv", index_col=0)}
    if res["alarms"] is not None and "day" in res["alarms"]:
        res["alarms"]["day"] = pd.to_datetime(res["alarms"]["day"])
    res["window"] = fr.choose_window(res["e1"], tol=0.01) if res["e1"] is not None else None
    return res


# ----------------------------------------------------------------------------- tuning and comparison
def path_grid(rd, make_model, alphas, windows, start, end=None, block_days: int = 28, age: int = 0) -> pd.DataFrame:
    """WAPE for every (training window, penalty). One fit per window and block serves all penalties.

    make_model() -> untrained RidgeForecaster. Models are trained on the window ending `age` days before the
    block (plus the horizon gap) and scored on the block, as in E1. Returns windows (rows) x alphas (columns).
    """
    h = rd.horizon
    si = rd.idx(start)
    ei = rd.idx(end) if end is not None else len(rd.days) - 1
    acc = {(w, float(a)): [0.0, 0.0] for w in windows for a in alphas}
    for b in range(si, ei + 1, block_days):
        e = min(b + block_days - 1, ei)
        train_end = b - h - age
        if train_end < 0:
            continue
        tl, th = int(rd.lo[b]), int(rd.hi[e])
        test, y = rd.tbl.iloc[tl:th], rd.y[tl:th]
        for w in windows:
            lo, hi, _ = rd.window_slice(train_end, w)
            if hi - lo < fr.MIN_TRAIN_DAYS * rd.n_series:
                continue
            for a, m in make_model().fit_path(rd.tbl.iloc[lo:hi], alphas).items():
                acc[(w, a)][0] += float(np.abs(y - m.predict(test)["point"].to_numpy()).sum())
                acc[(w, a)][1] += float(y.sum())
    table = pd.DataFrame({a: {("all" if w is None else int(w)): v[0] / v[1] if v[1] else np.nan
                              for (w, aa), v in acc.items() if aa == float(a)} for a in alphas})
    order = sorted(table.index, key=lambda x: 10 ** 9 if x == "all" else x)
    return table.loc[order]


def tune_alpha_per_window(rd, params: dict, alphas, windows, start, end=None, block_days: int = 28):
    """Best penalty for every training window (short windows need a stronger one). Returns (dict, table)."""
    table = path_grid(rd, lambda: RidgeForecaster(**params), alphas, windows, start, end, block_days)
    best = {(None if w == "all" else int(w)): float(table.loc[w].idxmin()) for w in table.index}
    return best, table


def tune_configs(rd, configs: dict, alphas, window, start, end=None, block_days: int = 28):
    """Try several ridge settings (each a dict without alpha). Returns (best alpha and WAPE per config, full table)."""
    t0 = time.perf_counter()
    rows, secs = {}, {}
    for name, params in configs.items():
        t1 = time.perf_counter()
        rows[name] = path_grid(rd, lambda p=params: RidgeForecaster(**p), alphas, [window], start, end, block_days).iloc[0]
        secs[name] = time.perf_counter() - t1
    full = pd.DataFrame(rows).T
    best = pd.DataFrame({"wape": full.min(axis=1), "alpha": full.idxmin(axis=1), "seconds": pd.Series(secs)})
    return best, full


def side_by_side(a: pd.DataFrame, b: pd.DataFrame, names=("lgbm", "ridge"),
                 cols=("wape", "retrains", "train_seconds")) -> pd.DataFrame:
    """Policies present in both summaries, with the chosen columns for each family next to each other."""
    keep = [p for p in a.index if p in b.index]
    out = pd.concat({names[0]: a.loc[keep, list(cols)], names[1]: b.loc[keep, list(cols)]}, axis=1)
    out = out.swaplevel(axis=1).sort_index(axis=1, level=0, sort_remaining=False)
    out[("wape", "ridge_vs_lgbm_%")] = (b.loc[keep, "wape"] / a.loc[keep, "wape"] - 1.0) * 100
    return out


def breakdown(preds: dict[str, pd.DataFrame], by: str) -> pd.DataFrame:
    """WAPE by category or borough for several prediction tables (columns: name -> by-group WAPE)."""
    cols = {}
    for name, p in preds.items():
        g = p.assign(ae=(p["y"] - p["point"]).abs()).groupby(by).agg(ae=("ae", "sum"), y=("y", "sum"))
        cols[name] = g["ae"] / g["y"]
    return pd.DataFrame(cols)


def interval_table(preds: dict[str, pd.DataFrame], tau: float = 0.9) -> pd.DataFrame:
    """Busy-day forecast quality: pinball loss and coverage of the 90th percentile forecast."""
    rows = {}
    for name, p in preds.items():
        if "q90" in p:
            y = p["y"].to_numpy(float)
            rows[name] = {"pinball_q90": pinball(y, p["q90"], tau), "coverage_q90": coverage(y, p["q90"]),
                          "mean_q90_over_actual": float(p["q90"].sum() / y.sum())}
    return pd.DataFrame(rows).T
