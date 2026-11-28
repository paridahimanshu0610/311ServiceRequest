"""Global LightGBM forecaster (one model for all series).

Key design choices
  * Forecast RELATIVE to the recent level. Trees cannot predict values above what they saw in
    training, so a trending series would be under-forecast. Instead the model learns the ratio
        y / (recent_level + 1)      with recent_level = 28-day mean up to the origin
    and the prediction is multiplied by (recent_level + 1) again. Rows are weighted by the
    level, so the loss is the same as the loss in original units.
  * Point forecast: Poisson objective (counts). Quantiles: quantile objective (median, 90th).
  * `train_window_days` limits training to the most recent days.
  * Stateful training: `fit(..., warm_start=old_model, n_new_trees=K)` continues boosting from
    an existing model (adds K trees fit on the new data) instead of starting from scratch.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.features.build_features import feature_columns
from src.models.base import Forecaster, quantile_col


class LGBMForecaster(Forecaster):
    name = "lightgbm"

    def __init__(self, quantiles=(0.5, 0.9), level_col: str = "roll_mean_28",
                 train_window_days: int | None = None, exclude_prefixes: tuple[str, ...] = (),
                 name: str | None = None, **params):
        self.quantiles = tuple(quantiles)
        self.level_col = level_col
        self.train_window_days = train_window_days
        self.exclude_prefixes = tuple(exclude_prefixes)
        if name:
            self.name = name
        self.params = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=50,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                           random_state=42, verbose=-1, n_jobs=-1)
        self.params.update(params)
        self.models: dict[str, lgb.LGBMRegressor] = {}
        self.num_cols: list[str] = []
        self.cat_cols: list[str] = []
        self.cats: dict[str, list] = {}

    # ---------------------------------------------------------------- helpers
    def _X(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df[self.num_cols + self.cat_cols].copy()
        for c in self.cat_cols:
            X[c] = pd.Categorical(X[c], categories=self.cats[c])
        return X

    def _level(self, df: pd.DataFrame) -> np.ndarray:
        return df[self.level_col].to_numpy(float) + 1.0

    @property
    def n_trees(self) -> int:
        return int(self.models["point"].booster_.num_trees())

    # ---------------------------------------------------------------- API
    def fit(self, train, history=None, warm_start: "LGBMForecaster | None" = None,
            n_new_trees: int | None = None):
        if self.train_window_days:
            train = train[train["day"] > train["day"].max() - pd.Timedelta(days=self.train_window_days)]

        if warm_start is None:
            num, cat = feature_columns(train)
            self.num_cols = [c for c in num if not c.startswith(self.exclude_prefixes)] if self.exclude_prefixes else num
            self.cat_cols = cat
            self.cats = {c: sorted(train[c].astype(str).unique()) for c in cat}
        else:  # keep exactly the same features and category codes as the model we continue from
            self.num_cols = list(warm_start.num_cols)
            self.cat_cols = list(warm_start.cat_cols)
            self.cats = {k: list(v) for k, v in warm_start.cats.items()}

        X = self._X(train)
        level = self._level(train)
        target = train["y"].to_numpy(float) / level

        params = dict(self.params)
        if n_new_trees:
            params["n_estimators"] = int(n_new_trees)

        self.models = {"point": lgb.LGBMRegressor(objective="poisson", **params)}
        for tau in self.quantiles:
            self.models[quantile_col(tau)] = lgb.LGBMRegressor(objective="quantile", alpha=tau, **params)
        for key, m in self.models.items():
            init = None
            if warm_start is not None:
                if key not in warm_start.models:
                    raise ValueError(f"warm_start model has no '{key}' component")
                init = warm_start.models[key]
            m.fit(X, target, sample_weight=level, categorical_feature=self.cat_cols, init_model=init)
        return self

    def predict(self, test, history=None):
        X = self._X(test)
        level = self._level(test)
        out = pd.DataFrame(index=test.index)
        out["point"] = np.clip(self.models["point"].predict(X) * level, 0, None)
        qcols = [quantile_col(t) for t in self.quantiles]
        if qcols:
            q = np.column_stack([np.clip(self.models[c].predict(X) * level, 0, None) for c in qcols])
            q = np.sort(q, axis=1)          # a higher quantile can never be below a lower one
            for i, c in enumerate(qcols):
                out[c] = q[:, i]
        return out

    def importance(self, kind: str = "gain") -> pd.Series:
        """Feature importance of the point model."""
        m = self.models["point"]
        imp = m.booster_.feature_importance(importance_type=kind)
        return pd.Series(imp, index=m.booster_.feature_name()).sort_values(ascending=False)