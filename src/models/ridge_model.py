"""Ridge regression on an explicit feature map: polynomial features or Random Fourier Features.

Why this model is in the project
  * A kernel method made scalable. Random Fourier Features (RFF) approximate an RBF kernel with D random
    cosines, so the model is a plain ridge regression on D + p columns. Training cost grows linearly with
    the number of rows. `mode="poly"` is the simple sanity check: ridge on degree-2 polynomial features.
  * Retraining is cheap and EXACT. Ridge only needs two summaries of the data,
        A = sum_i w_i phi_i phi_i'      b = sum_i w_i phi_i r_i
    so a "stateful" update just adds the new days to A and b (after fading the old ones). The result is
    identical to training from scratch on all the data with the same fading. No approximation, no tree growth.
  * Forgetting is a smooth knob. `half_life_days` makes a day's weight halve every H days. This is the soft
    version of the "training window" studied in E1.

Same conventions as the LightGBM model
  * The target is y / (recent_level + 1) with recent_level = 28-day mean at the origin. Rows are weighted by
    the level, so the loss is  sum (y - yhat)^2 / level  in the original units (a Poisson-like loss).
  * Lag, rolling and level features are divided by the same level, so every series is on the same scale.
  * Features come only from the feature table, so the leakage rules of build_features still hold.

Quantiles (the "busy-day" forecast)
  Ridge predicts a mean, so the 50th and 90th percentiles are added with out-of-sample residuals:
      e = (y - yhat) / sqrt(yhat + 1)         (standardised residual, roughly unit variance for counts)
      q_tau = yhat + quantile_tau(e) * sqrt(yhat + 1)
  The residuals come from days the model had not seen: the newest `conf_days` of the training window when
  training from scratch, or the previous model's forecasts for the new days when updating.
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
from scipy import linalg
from sklearn.preprocessing import PolynomialFeatures

from src.features.build_features import CAT_COLS
from src.models.base import Forecaster, quantile_col

FLAG_COLS = ("is_weekend", "is_holiday", "day_before_holiday", "day_after_holiday")
_CHUNK = 4096
# everything below is copied when a model is updated from a previous one
_STATE = ("rel_cols", "wx_cols", "flag_cols", "has_doy", "mu", "sd", "dow_levels", "cat_levels", "W", "b_rff",
          "scales", "poly", "w_scale", "A", "b", "w_sum", "n_rows", "last_day", "resid", "n_cols")


def rff_map(u: np.ndarray, W: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Random Fourier Features: sqrt(2/D) cos(uW + b). Then phi(x).phi(y) ~ exp(-gamma ||x - y||^2)."""
    return np.sqrt(2.0 / W.shape[1]) * np.cos(u @ W + b)


class RidgeForecaster(Forecaster):
    name = "ridge"

    def __init__(self, mode: str = "rff", quantiles=(), alpha: float = 1e-2, n_features: int = 800,
                 gamma=0.5, cat_strength: float = 1.0, interactions: bool = True,
                 half_life_days: float | None = None,
                 train_window_days: int | None = None, level_col: str = "roll_mean_28",
                 rel_clip: float = 5.0, z_clip: float = 4.0, conf_days: int = 28, resid_keep_days: int = 120,
                 seed: int = 42, name: str | None = None):
        if mode not in ("poly", "rff"):
            raise ValueError("mode must be 'poly' or 'rff'")
        self.mode = mode
        self.quantiles = tuple(quantiles)
        self.alpha = float(alpha)
        self.n_features = int(n_features)
        self.gammas = tuple(float(g) for g in np.atleast_1d(gamma))
        self.cat_strength = float(cat_strength)
        self.interactions = bool(interactions)
        self.half_life_days = half_life_days
        self.train_window_days = train_window_days
        self.level_col = level_col
        self.rel_clip, self.z_clip = float(rel_clip), float(z_clip)
        self.conf_days, self.resid_keep_days = int(conf_days), int(resid_keep_days)
        self.seed = int(seed)
        if name:
            self.name = name
        self.theta: np.ndarray | None = None
        self.q_off: dict = {}
        self.A = self.b = None
        self.last_day = None

    # ------------------------------------------------------------------ properties
    @property
    def n_params(self) -> int:
        return 0 if self.theta is None else int(len(self.theta))

    @property
    def decay(self) -> float:
        """Weight multiplier per day (1.0 = no forgetting)."""
        return 1.0 if not self.half_life_days else 0.5 ** (1.0 / float(self.half_life_days))

    # ------------------------------------------------------------------ inputs
    def _level(self, df: pd.DataFrame) -> np.ndarray:
        return df[self.level_col].to_numpy(float) + 1.0

    def _raw_inputs(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """(continuous block before standardisation, one-hot block)."""
        L = self._level(df)[:, None]
        cols = []
        if self.rel_cols:
            cols.append(np.clip(df[self.rel_cols].to_numpy(float) / L, 0.0, self.rel_clip))
        if "ratio_short_long" in df.columns:
            cols.append(np.clip(df[["ratio_short_long"]].to_numpy(float), 0.0, self.rel_clip))
        if self.wx_cols:
            cols.append(df[self.wx_cols].to_numpy(float))
        if self.flag_cols:
            cols.append(df[self.flag_cols].to_numpy(float))
        if self.has_doy:
            ang = 2 * np.pi * df["dayofyear"].to_numpy(float) / 365.25
            cols.append(np.column_stack([np.sin(ang), np.cos(ang), np.sin(2 * ang), np.cos(2 * ang)]))
        cont = np.hstack(cols)
        hot = [(df["dow"].to_numpy()[:, None] == np.asarray(self.dow_levels)[None, :]).astype(float)]
        for c in CAT_COLS:
            hot.append((df[c].astype(str).to_numpy()[:, None] == np.asarray(self.cat_levels[c])[None, :]).astype(float))
        return cont, np.hstack(hot)

    def _inputs(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        cont, hot = self._raw_inputs(df)
        z = np.nan_to_num((cont - self.mu) / self.sd, nan=0.0)
        return np.clip(z, -self.z_clip, self.z_clip), hot

    def _phi(self, df: pd.DataFrame) -> np.ndarray:
        """Design matrix: [1, linear inputs, nonlinear map]."""
        z, hot = self._inputs(df)
        u = np.hstack([z, hot])
        parts = [np.ones((len(df), 1)), u]
        if self.mode == "rff" and self.interactions:
            parts.append(self._interaction_block(z, hot))
        if self.mode == "poly":
            parts.append(self.poly.transform(u))
        else:
            d = self.W.shape[1] // len(self.scales)
            for k, s in enumerate(self.scales if d else ()):
                us = np.hstack([z, hot * s])
                parts.append(rff_map(us, self.W[:, k * d:(k + 1) * d], self.b_rff[k * d:(k + 1) * d]))
        return np.hstack(parts)

    def _interaction_block(self, z: np.ndarray, hot: np.ndarray) -> np.ndarray:
        """Parametric part of the RFF model: what each category does with each input.

        category x every continuous input (e.g. heating requests react to cold, noise does not),
        category x weekday, and category x borough (one level per series). The random features then only
        have to model the smooth leftover shape. (`mode="poly"` already contains all these products.)
        """
        nc = len(self.cat_levels["category"])
        cat = hot[:, 7:7 + nc]
        dow = hot[:, :7]
        boro = hot[:, 7 + nc:]
        blocks = [(cat[:, [k]] * z) for k in range(nc)]
        blocks += [(cat[:, [k]] * dow) for k in range(nc)]
        blocks += [(cat[:, [k]] * boro) for k in range(nc)]
        return np.hstack(blocks)

    # ------------------------------------------------------------------ set-up from the first training window
    def _init_transform(self, train: pd.DataFrame) -> None:
        c = train.columns
        self.rel_cols = [x for x in c if x.startswith(("lag_", "roll_mean_", "roll_std_")) or x == "last_value"]
        self.wx_cols = [x for x in c if x.startswith("wx_")]
        self.flag_cols = [x for x in FLAG_COLS if x in c]
        self.has_doy = "dayofyear" in c
        self.dow_levels = list(range(7))
        self.cat_levels = {k: sorted(train[k].astype(str).unique()) for k in CAT_COLS}
        cont, hot = self._raw_inputs(train)
        self.mu = np.nanmean(cont, axis=0)
        sd = np.nanstd(cont, axis=0)
        self.sd = np.where(sd < 1e-8, 1.0, sd)
        d_c, d_u = cont.shape[1], cont.shape[1] + hot.shape[1]
        self.w_scale = float(np.mean(self._level(train)))
        rng = np.random.default_rng(self.seed)
        if self.mode == "poly":
            self.poly = PolynomialFeatures(degree=2, include_bias=False).fit(np.zeros((1, d_u)))
            self.W = self.b_rff = None
            self.scales = ()
            n_phi = 1 + d_u + self.poly.n_output_features_
        else:
            self.poly = None
            self.scales = []
            Ws, bs = [], []
            per = self.n_features // len(self.gammas)           # 0 = no random features (ablation)
            for g in self.gammas:
                g_eff = g / d_c                          # kernel exp(-g_eff ||x - y||^2) on the continuous block
                # one-hot columns are scaled so that a different category lowers the kernel by exp(-cat_strength)
                self.scales.append(float(np.sqrt(self.cat_strength / (2.0 * g_eff))))
                Ws.append(rng.normal(0.0, np.sqrt(2.0 * g_eff), size=(d_u, per)))
                bs.append(rng.uniform(0.0, 2 * np.pi, size=per))
            self.W, self.b_rff = np.hstack(Ws), np.concatenate(bs)
            n_phi = 1 + d_u + self.W.shape[1]
            if self.interactions:
                nc, nb = len(self.cat_levels["category"]), len(self.cat_levels["borough"])
                n_phi += nc * d_c + nc * 7 + nc * nb
        self.n_cols = n_phi
        self.A = np.zeros((n_phi, n_phi))
        self.b = np.zeros(n_phi)
        self.w_sum, self.n_rows = 0.0, 0
        self.resid = pd.DataFrame({"day": pd.to_datetime([]), "cat": [], "e": []})

    # ------------------------------------------------------------------ statistics
    def _fade(self, new_last_day) -> None:
        """Make old rows count less because time has moved on to `new_last_day`."""
        if self.last_day is not None and self.decay < 1.0:
            f = self.decay ** max((new_last_day - self.last_day).days, 0)
            self.A *= f
            self.b *= f
            self.w_sum *= f
        self.last_day = new_last_day

    def _accumulate(self, df: pd.DataFrame) -> None:
        """Add rows to A and b. `self.last_day` must already be set (the reference day for fading)."""
        for s in range(0, len(df), _CHUNK):
            ch = df.iloc[s:s + _CHUNK]
            w = self._level(ch) / self.w_scale
            if self.decay < 1.0:
                age = (self.last_day - ch["day"]).dt.days.to_numpy(float)
                w = w * self.decay ** age
            r = ch["y"].to_numpy(float) / self._level(ch)
            phi = self._phi(ch)
            self.A += phi.T @ (phi * w[:, None])
            self.b += phi.T @ (w * r)
            self.w_sum += float(w.sum())
        self.n_rows += len(df)

    def _solve(self) -> None:
        pen = np.full(self.n_cols, self.alpha * max(self.w_sum, 1e-9))
        pen[0] = 1e-9 * max(self.w_sum, 1.0)              # the intercept is not shrunk
        M = self.A + np.diag(pen)
        try:
            self.theta = linalg.solve(M, self.b, assume_a="pos")
        except (linalg.LinAlgError, ValueError):
            self.theta = np.linalg.lstsq(M, self.b, rcond=None)[0]

    def _ratio(self, df: pd.DataFrame) -> np.ndarray:
        return np.concatenate([self._phi(df.iloc[s:s + _CHUNK]) @ self.theta for s in range(0, len(df), _CHUNK)]) \
            if len(df) else np.empty(0)

    def _point(self, df: pd.DataFrame) -> np.ndarray:
        return np.clip(self._ratio(df) * self._level(df), 0.0, None)

    # ------------------------------------------------------------------ residuals for quantiles
    def _add_residuals(self, df: pd.DataFrame, pred: np.ndarray) -> None:
        e = (df["y"].to_numpy(float) - pred) / np.sqrt(pred + 1.0)
        new = pd.DataFrame({"day": df["day"].to_numpy(), "cat": df["category"].astype(str).to_numpy(), "e": e})
        keep = pd.concat([self.resid, new], ignore_index=True)
        cut = keep["day"].max() - pd.Timedelta(days=self.resid_keep_days)
        self.resid = keep[keep["day"] > cut].reset_index(drop=True)

    def _set_offsets(self) -> None:
        self.q_off = {}
        if not self.quantiles or self.resid.empty:
            return
        pooled = np.quantile(self.resid["e"], self.quantiles)
        self.q_off["*"] = dict(zip(self.quantiles, pooled))
        for c, g in self.resid.groupby("cat"):
            if len(g) >= 60:
                self.q_off[c] = dict(zip(self.quantiles, np.quantile(g["e"], self.quantiles)))

    # ------------------------------------------------------------------ API
    def fit(self, train: pd.DataFrame, history=None, warm_start: "RidgeForecaster | None" = None,
            n_new_trees: int | None = None):
        """Train from scratch, or (warm_start=old model) add only the days after the old model's last day.

        Rows the old model has already seen are ignored, so passing overlapping windows cannot double count.
        """
        if warm_start is None:
            if self.train_window_days:
                train = train[train["day"] > train["day"].max() - pd.Timedelta(days=self.train_window_days)]
            self._init_transform(train)
            last = pd.Timestamp(train["day"].max())
            self.last_day = last
            if self.quantiles and train["day"].nunique() >= 2 * self.conf_days:
                cut = last - pd.Timedelta(days=self.conf_days)
                old, recent = train[train["day"] <= cut], train[train["day"] > cut]
                self._accumulate(old)
                self._solve()
                self._add_residuals(recent, self._point(recent))       # forecasts for days not yet seen
                self._accumulate(recent)
            else:
                self._accumulate(train)
                if self.quantiles:                                       # window too short to hold anything back
                    self._solve()
                    self._add_residuals(train, self._point(train))
            self._solve()
            self._set_offsets()
            return self

        for k in _STATE:
            setattr(self, k, copy.deepcopy(getattr(warm_start, k)))
        new = train[train["day"] > warm_start.last_day]
        if len(new):
            if self.quantiles:
                self.theta = warm_start.theta
                self._add_residuals(new, warm_start._point(new))        # the old model's real forecasts
            self._fade(pd.Timestamp(new["day"].max()))
            self._accumulate(new)
        self._solve()
        self._set_offsets()
        return self

    def fit_path(self, train: pd.DataFrame, alphas) -> dict:
        """Train from scratch once and return one model per penalty (same data, same features).

        The expensive part (the A and b sums) is shared, so trying 5 penalties costs about the same as trying 1.
        Used for tuning. The returned models share the feature settings and differ only in `alpha` and `theta`.
        """
        self.fit(train)
        out = {}
        for a in alphas:
            m = copy.copy(self)
            m.alpha = float(a)
            m._solve()
            m._set_offsets()
            out[float(a)] = m
        return out

    def predict(self, test: pd.DataFrame, history=None) -> pd.DataFrame:
        out = pd.DataFrame(index=test.index)
        point = self._point(test)
        out["point"] = point
        if self.quantiles:
            cats = test["category"].astype(str).to_numpy()
            scale = np.sqrt(point + 1.0)
            for tau in self.quantiles:
                off = np.array([self.q_off.get(c, self.q_off["*"])[tau] for c in cats])
                out[quantile_col(tau)] = np.clip(point + off * scale, 0.0, None)
        return out
