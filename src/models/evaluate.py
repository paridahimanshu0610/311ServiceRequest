"""Rolling-origin evaluation and metrics.

Rolling origin = train on the past, test on the next block, move forward, repeat.
Never random splits. For horizon h, the training rows of a fold are only those whose
labels were already known at the forecast origin of the first test day.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.models.base import Forecaster, quantile_col


# --------------------------------------------------------------------------- metrics
def mae(y, yhat) -> float:
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(yhat, float))))


def wape(y, yhat) -> float:
    """Weighted absolute percentage error: total absolute error / total actual requests."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return float(np.abs(y - yhat).sum() / max(np.abs(y).sum(), 1e-9))


def pinball(y, q, tau: float) -> float:
    """Quantile (pinball) loss. Under-prediction costs tau, over-prediction costs (1 - tau)."""
    d = np.asarray(y, float) - np.asarray(q, float)
    return float(np.mean(np.maximum(tau * d, (tau - 1.0) * d)))


def coverage(y, q) -> float:
    """Share of actual values at or below the quantile forecast. Should be close to tau."""
    return float(np.mean(np.asarray(y, float) <= np.asarray(q, float)))


def mase_scales(table: pd.DataFrame, test_start, season: int = 7) -> pd.Series:
    """Per-series MASE scale: mean absolute seasonal-naive error on the training period only."""
    wide = table.pivot(index="day", columns="series_id", values="y")
    train = wide[wide.index < pd.Timestamp(test_start)]
    scale = train.diff(season).abs().mean()
    return scale.replace(0, np.nan)


def score_predictions(preds: pd.DataFrame, scales: pd.Series | None = None, taus=(0.5, 0.9)) -> dict:
    y, p = preds["y"].to_numpy(float), preds["point"].to_numpy(float)
    row = {"rows": len(preds), "wape": wape(y, p), "mae": mae(y, p)}
    if scales is not None:
        per_series = (preds["y"] - preds["point"]).abs().groupby(preds["series_id"]).mean()
        row["mase"] = float((per_series / scales.reindex(per_series.index)).mean())
    for tau in taus:
        col = quantile_col(tau)
        if col in preds and preds[col].notna().all():
            q = preds[col].to_numpy(float)
            row[f"pinball_{col}"] = pinball(y, q, tau)
            row[f"nql_{col}"] = float(pinball(y, q, tau) * len(y) / max(y.sum(), 1e-9))  # scaled by total volume
            row[f"coverage_{col}"] = coverage(y, q)
    return row


def compare_models(results: dict[str, pd.DataFrame], scales: pd.Series | None = None,
                   baseline: str = "seasonal_naive", group: str | None = None) -> pd.DataFrame:
    """One row per model (or per model x group). rel_mae < 1 means better than the baseline on the same rows."""
    keys = ["day", "series_id"]
    base = results[baseline][keys + ["y", "point"]].rename(columns={"point": "base_point"})
    rows = []
    for name, df in results.items():
        merged = df.merge(base[keys + ["base_point"]], on=keys, how="inner")
        groups = [(None, merged)] if group is None else list(merged.groupby(group))
        for g, part in groups:
            r = {"model": name, **({group: g} if group else {})}
            r.update(score_predictions(part, scales))
            r["rel_mae"] = mae(part["y"], part["point"]) / max(mae(part["y"], part["base_point"]), 1e-9)
            rows.append(r)
    out = pd.DataFrame(rows)
    return out.set_index(["model"] + ([group] if group else []))


def accuracy_over_time(results: dict[str, pd.DataFrame], freq: str = "M", group: str | None = None) -> pd.DataFrame:
    """WAPE per period (and per group) for every model. Shows where accuracy degrades after shocks."""
    frames = []
    for name, df in results.items():
        d = df.assign(period=df["day"].dt.to_period(freq).dt.to_timestamp())
        keys = ["period"] + ([group] if group else [])
        agg = d.assign(err=(d["y"] - d["point"]).abs()).groupby(keys).agg(err=("err", "sum"), tot=("y", "sum"))
        agg["wape"] = agg["err"] / agg["tot"].clip(lower=1e-9)
        frames.append(agg["wape"].rename(name))
    return pd.concat(frames, axis=1)


# --------------------------------------------------------------------------- rolling origin
def make_folds(test_start, last_day, step_days: int) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Consecutive, non-overlapping test blocks of `step_days` days."""
    last_day = pd.Timestamp(last_day)
    starts = pd.date_range(pd.Timestamp(test_start), last_day, freq=f"{step_days}D")
    return [(s, min(s + pd.Timedelta(days=step_days - 1), last_day)) for s in starts]


def rolling_origin(table: pd.DataFrame, model_factory: Callable[[], Forecaster], horizon: int,
                   test_start, step_days: int = 28, progress: bool = True) -> pd.DataFrame:
    """Refit the model at the start of every fold and forecast that fold's days.

    Training rows: target day <= fold_start - horizon, i.e. labels known at the first forecast origin.
    The model stays fixed during the fold (this is the "scheduled retraining" setting).
    """
    folds = make_folds(test_start, table["day"].max(), step_days)
    out = []
    for fs, fe in tqdm(folds, desc=f"folds (h={horizon})", disable=not progress, leave=False):
        train = table[table["day"] <= fs - pd.Timedelta(days=horizon)]
        test = table[(table["day"] >= fs) & (table["day"] <= fe)]
        if test.empty or train.empty:
            continue
        model = model_factory()
        model.fit(train, table)
        pred = model.predict(test, table).reset_index(drop=True)
        res = test[["day", "series_id", "category", "borough", "y"]].reset_index(drop=True)
        res = pd.concat([res, pred], axis=1)
        res["fold_start"] = fs
        out.append(res)
    result = pd.concat(out, ignore_index=True)
    result.attrs["model"] = getattr(model, "name", "model")
    return result