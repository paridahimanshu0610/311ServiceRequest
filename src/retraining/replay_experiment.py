"""Streaming-style replay: feed the data one day at a time and let a retraining policy decide.

At the end of every day the engine
  1. scores yesterday's forecasts (the labels have arrived),
  2. updates the drift monitors,
  3. asks the policy whether to retrain; if yes it trains a new model on data up to today.
A retrained model is used for forecasts issued after that day (effective after `horizon` days).
Nothing after the current day is ever read, so this is a faithful event-time replay (a Kafka
topic would deliver the same events in the same order).
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.drift.stats import PageHinkley
from src.drift.suite import DriftSuite
from src.models.base import quantile_col
from src.models.lightgbm_model import LGBMForecaster
from src.models.ridge_model import RidgeForecaster
from src.retraining.policies import Policy, PolicyState, TimeBased
from src.retraining.replay_data import ReplayData

DEFAULTS = {
    "horizon": 1,
    "calibration": {"start": "2024-01-01", "end": "2024-12-31"},
    "replay": {"start": "2025-01-01", "end": None},
    "drift": {"window_days": 28, "ref_days": 365, "perf_window": 7, "perf_ref": 56, "quantile": 0.95,
              "floors": {"ks_weather": 0.35, "psi_borough": 0.05, "ks_label": 0.30, "wape_ratio": 1.15},
              "persist_days": 3, "cooldown_days": 7, "false_alarm_budget": 5,
              "ph_delta": 0.5, "ph_grid": [4, 6, 8, 12, 16, 24, 32, 48],
              "adwin_grid": [0.3, 0.1, 0.05, 0.01, 0.002, 0.0005, 0.0001]},
    "model": {"family": "lgbm", "window_days": None, "lgbm": {"n_estimators": 150, "learning_rate": 0.1},
              "ridge": {"mode": "rff", "alpha": 1e-2, "n_features": 800, "gamma": 0.5, "cat_strength": 1.0,
                        "half_life_days": None, "warm_half_life_days": 90},
              "warm": {"window_days": 90, "n_new_trees": 40, "refresh_every": 8}},
    "freshness": {"windows": [60, 120, 240, 365, None], "ages": [0, 28, 84, 168], "block_days": 28},
    "policies": {"time_days": [7, 14, 28, 56], "volume_fracs": [0.015, 0.03], "perf_ratios": [1.2, 1.35]},
}


def merged_settings(cfg: dict) -> dict:
    """DEFAULTS overlaid with cfg['retraining'] (deep merge)."""
    def merge(a, b):
        out = copy.deepcopy(a)
        for k, v in (b or {}).items():
            out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
        return out
    return merge(DEFAULTS, cfg.get("retraining", {}))


@dataclass
class ModelSpec:
    window_days: int | None = None          # None = all history
    warm_start: bool = False                # stateful training (continue from the last model)
    warm_window_days: int = 90
    n_new_trees: int = 40
    warm_refresh_every: int = 8             # every N-th retrain starts from scratch again
    quantiles: tuple = ()
    lgbm_params: dict = field(default_factory=lambda: {"n_estimators": 150, "learning_rate": 0.1})
    exclude_prefixes: tuple = ()
    family: str = "lgbm"                    # "lgbm" or "ridge"
    ridge_params: dict = field(default_factory=lambda: {"mode": "rff", "alpha": 1e-2})
    warm_half_life_days: float | None = None   # ridge only: fading used by stateful updates (None = use ridge_params)

    @classmethod
    def from_settings(cls, st: dict, **over) -> "ModelSpec":
        m = st["model"]
        ridge = dict(m.get("ridge", {}))
        warm_hl = ridge.pop("warm_half_life_days", None)
        kw = dict(window_days=m["window_days"], lgbm_params=dict(m["lgbm"]),
                  warm_window_days=m["warm"]["window_days"], n_new_trees=m["warm"]["n_new_trees"],
                  warm_refresh_every=m["warm"]["refresh_every"], family=m.get("family", "lgbm"),
                  ridge_params=ridge, warm_half_life_days=warm_hl)
        kw.update(over)
        return cls(**kw)

    def label(self) -> str:
        if self.family == "ridge":
            p = self.ridge_params
            return f"ridge_{p.get('mode', 'rff')}"
        return "lgbm"


@dataclass
class ReplayResult:
    name: str
    preds: pd.DataFrame
    signals: pd.DataFrame
    retrains: pd.DataFrame
    seconds: float
    spec: ModelSpec


def make_model(spec: ModelSpec, warm: bool = False):
    """A fresh, untrained forecaster of the family named in the spec."""
    if spec.family == "ridge":
        p = dict(spec.ridge_params)
        if warm and spec.warm_half_life_days:
            p["half_life_days"] = spec.warm_half_life_days      # stateful updates fade old days smoothly
        return RidgeForecaster(quantiles=spec.quantiles, **p)
    return LGBMForecaster(spec.quantiles, exclude_prefixes=spec.exclude_prefixes, **spec.lgbm_params)


def _fit(rd: ReplayData, spec: ModelSpec, end_i: int, prev, updates_since_full: int):
    t0 = time.perf_counter()
    warm = spec.warm_start and prev is not None and updates_since_full < spec.warm_refresh_every
    if warm and spec.family == "ridge":
        # exact update: only the days after the previous model's last day are added (no overlap, no gap)
        window = max(end_i - rd.idx(prev.last_day), 1)
    else:
        window = spec.warm_window_days if warm else spec.window_days
    lo, hi, _ = rd.window_slice(end_i, window)
    if warm:
        model = make_model(spec, warm=True)
        model.fit(rd.tbl.iloc[lo:hi], warm_start=prev, n_new_trees=spec.n_new_trees)
    else:
        model = make_model(spec, warm=spec.warm_start and spec.family == "ridge")
        model.fit(rd.tbl.iloc[lo:hi])
    return model, ("warm" if warm else "scratch"), hi - lo, time.perf_counter() - t0


def run_replay(rd: ReplayData, spec: ModelSpec, policy: Policy, start, end=None,
               suite: DriftSuite | None = None, name: str | None = None, progress: bool = False) -> ReplayResult:
    h = rd.horizon
    si = rd.idx(start)
    ei = rd.idx(end) if end is not None else len(rd.days) - 1
    if si - h < 0 or ei <= si:
        raise ValueError("Replay period is empty or starts before there is any training data.")
    name = name or policy.name
    policy.reset()
    t_all = time.perf_counter()

    train_end = si - h                                   # labels known before the replay starts
    model, kind, n_rows, secs = _fit(rd, spec, train_end, None, 0)
    retrains = [{"day": rd.days[si], "trained_through": rd.days[train_end], "reason": "initial",
                 "kind": kind, "rows": n_rows, "seconds": secs, "trees": getattr(model, "n_trees", 0),
                 "params": getattr(model, "n_params", np.nan)}]
    if suite is not None:
        suite.set_reference(train_end)
    rows_at_last_train, updates_since_full, pending = n_rows, 0, None
    prev_model = model

    r0, r1 = int(rd.lo[si]), int(rd.hi[ei])
    qcols = [quantile_col(t) for t in spec.quantiles]
    out = {c: np.empty(r1 - r0) for c in ["point"] + qcols}
    signals = []
    n_cat = len(rd.cats)

    it = range(si, ei + 1)
    for i in tqdm(it, desc=name, disable=not progress, leave=False):
        if pending is not None and i >= pending[0]:
            model, pending = pending[1], None
        lo, hi = int(rd.lo[i]), int(rd.hi[i])
        pred = model.predict(rd.tbl.iloc[lo:hi])
        for c in out:
            out[c][lo - r0: hi - r0] = pred[c].to_numpy()

        y = rd.y[lo:hi]
        ae = np.abs(y - pred["point"].to_numpy())
        cat = rd.cat_code[lo:hi]
        ae_c = np.bincount(cat, weights=ae, minlength=n_cat)
        y_c = np.bincount(cat, weights=y, minlength=n_cat)
        sig: dict = {}
        if suite is not None:
            abs_err = {"all": ae.sum(), **{c: ae_c[k] for k, c in enumerate(rd.cats)}}
            y_sum = {"all": y.sum(), **{c: y_c[k] for k, c in enumerate(rd.cats)}}
            sig = suite.update(i, abs_err, y_sum)
        sig["day"] = rd.days[i]
        signals.append(sig)

        if i == ei:
            break
        state = PolicyState(i=i, day=rd.days[i], days_since_retrain=i - train_end,
                            rows_since_retrain=(i - train_end) * rd.n_series,
                            rows_at_last_train=rows_at_last_train, n_retrains=len(retrains) - 1, signals=sig)
        reason = policy.check(state)
        if reason:
            model_new, kind, n_rows, secs = _fit(rd, spec, i, prev_model, updates_since_full)
            updates_since_full = 0 if kind == "scratch" else updates_since_full + 1
            pending = (i + h, model_new)
            prev_model, train_end, rows_at_last_train = model_new, i, n_rows
            retrains.append({"day": rd.days[min(i + h, ei)], "trained_through": rd.days[i], "reason": reason,
                             "kind": kind, "rows": n_rows, "seconds": secs, "trees": getattr(model_new, "n_trees", 0),
                             "params": getattr(model_new, "n_params", np.nan)})
            if suite is not None:
                suite.set_reference(i)
            policy.on_retrain()

    preds = rd.tbl.iloc[r0:r1][["day", "series_id", "category", "borough", "y"]].reset_index(drop=True)
    for c, v in out.items():
        preds[c] = v
    sig_df = pd.DataFrame(signals)
    return ReplayResult(name, preds, sig_df, pd.DataFrame(retrains), time.perf_counter() - t_all, spec)


# ----------------------------------------------------------------------------- calibration
def calibrate(rd: ReplayData, weather, spec: ModelSpec, st: dict, start=None, end=None) -> dict:
    """Pick alarm thresholds from a calibration year of ROUTINE operation (retrain every 28 days).

    * KS / PSI / WAPE-ratio thresholds = the `quantile` (default 95th percentile) of each signal that
      year, but never below a floor (a rule-of-thumb minimum effect size).
    * Page-Hinkley threshold and ADWIN delta = the most sensitive setting that gives at most
      `false_alarm_budget` alarms across all monitors in the calibration year.
    Thresholds are never tuned on the test period.
    """
    d = st["drift"]
    start = start or st["calibration"]["start"]
    end = end or st["calibration"]["end"]
    suite = DriftSuite(rd, weather, d["window_days"], d["ref_days"], d["perf_window"], d["perf_ref"],
                       adwin_delta=None, ph=None)
    res = run_replay(rd, spec, TimeBased(28), start, end, suite, name="calibration")
    sig = res.signals

    thr = {}
    for k in ("ks_weather", "psi_borough", "ks_label", "wape_ratio"):
        v = sig[k].dropna()
        q = float(np.quantile(v, d["quantile"])) if len(v) else 0.0
        thr[k] = max(q, d["floors"][k])

    keys = ["all"] + list(rd.cats)
    stats = {k: (float(sig[f"err_{k}"].mean()), float(sig[f"err_{k}"].std())) for k in keys}
    z = {k: ((sig[f"err_{k}"] - stats[k][0]) / max(stats[k][1], 1e-9)).to_numpy() for k in keys}

    budget = d["false_alarm_budget"]
    ph_thr, ph_alarms = d["ph_grid"][-1], None
    for cand in sorted(d["ph_grid"]):
        n = 0
        for k in keys:
            ph = PageHinkley(d["ph_delta"], cand)
            n += sum(ph.update(x) for x in z[k])
        if n <= budget:
            ph_thr, ph_alarms = cand, n
            break

    from src.drift.performance_monitor import make_adwin
    adwin_delta, adwin_alarms = d["adwin_grid"][-1], None
    for cand in sorted(d["adwin_grid"], reverse=True):      # largest delta = most sensitive
        n = 0
        for k in keys:
            a = make_adwin(cand)
            for x in sig[f"err_{k}"].to_numpy():
                before = a.estimation
                a.update(x)
                n += int(a.drift_detected and a.estimation > before)
        if n <= budget:
            adwin_delta, adwin_alarms = cand, n
            break

    thr["ph"] = {"delta": d["ph_delta"], "threshold": float(ph_thr), "stats": stats}
    thr["adwin_delta"] = float(adwin_delta)
    thr["calibration"] = {"days": len(sig), "ph_alarms": ph_alarms, "adwin_alarms": adwin_alarms,
                          "retrains": int(len(res.retrains) - 1)}
    return thr


def make_suite(rd: ReplayData, weather, thr: dict, st: dict) -> DriftSuite:
    d = st["drift"]
    return DriftSuite(rd, weather, d["window_days"], d["ref_days"], d["perf_window"], d["perf_ref"],
                      adwin_delta=thr["adwin_delta"], ph=thr["ph"])


def run_policies(rd, weather, policies: list[Policy], spec: ModelSpec, thr: dict, st: dict,
                 start=None, end=None, progress: bool = True) -> dict[str, ReplayResult]:
    """Run every policy on the same data with its own fresh DriftSuite."""
    start = start or st["replay"]["start"]
    end = end or st["replay"]["end"]
    out = {}
    for pol in policies:
        t0 = time.perf_counter()
        out[pol.name] = run_replay(rd, spec, pol, start, end, make_suite(rd, weather, thr, st), progress=False)
        if progress:
            r = out[pol.name]
            print(f"{pol.name:16s} retrains={len(r.retrains) - 1:3d}  {time.perf_counter() - t0:6.0f}s")
    return out


def baseline_frame(rd: ReplayData, start, end=None) -> pd.DataFrame:
    """Seasonal naive (same weekday last week) and seasonal average forecasts for the replay period."""
    si = rd.idx(start)
    ei = rd.idx(end) if end is not None else len(rd.days) - 1
    t = rd.tbl.iloc[int(rd.lo[si]): int(rd.hi[ei])]
    weekly = [c for c in t.columns if c.startswith("lag_") and int(c[4:]) % 7 == 0 and int(c[4:]) >= rd.horizon]
    out = t[["day", "series_id", "category", "y"]].reset_index(drop=True)
    out["naive"] = t[weekly[0]].to_numpy()
    out["avg"] = t[weekly].mean(axis=1).to_numpy()
    return out