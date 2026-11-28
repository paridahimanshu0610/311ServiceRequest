"""Common interface so every model is evaluated the same way."""
from __future__ import annotations

import pandas as pd


class Forecaster:
    """A forecasting model.

    fit(train, history)
        train:   feature-table rows the model may learn from (labels already known).
        history: the whole feature table. Models that need raw past values (ETS) read
                 from it, but must only use days on or before each forecast origin.
    predict(test, history) -> DataFrame, same row order as `test`
        column "point": the main (mean-like) forecast
        columns "q50", "q90", ...: optional quantile forecasts
    """

    name = "base"

    def fit(self, train: pd.DataFrame, history: pd.DataFrame) -> "Forecaster":
        return self

    def predict(self, test: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
        raise NotImplementedError


def quantile_col(tau: float) -> str:
    return f"q{int(round(tau * 100))}"