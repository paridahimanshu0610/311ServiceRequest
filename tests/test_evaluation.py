"""Tests for metrics, fold construction, the evaluation loop, and the models."""
import numpy as np
import pandas as pd
import pytest

from src.features.build_features import build_feature_table, complete_grid
from src.models.base import Forecaster
from src.models.baselines import ETSBaseline, SeasonalAverage, SeasonalNaive
from src.models.evaluate import (compare_models, coverage, make_folds, mase_scales, pinball,
                                 rolling_origin, score_predictions, wape)
from src.models.lightgbm_model import LGBMForecaster

CATS, BOROS = ["noise", "heat_hot_water"], ["BRONX", "QUEENS"]


def make_table(h=1, n_days=330, seed=0):
    rng = np.random.default_rng(seed)
    days = pd.date_range("2024-01-01", periods=n_days)
    rows = []
    for d in days:
        for c in CATS:
            for b in BOROS:
                lam = 60 + 15 * (d.day_of_week < 5) + (0.1 * (d - days[0]).days if c == "noise" else 0)
                rows.append((d, c, b, int(rng.poisson(lam))))
    daily = complete_grid(pd.DataFrame(rows, columns=["day", "category", "borough", "n"]), CATS, BOROS, drop_last_days=0)
    return daily, build_feature_table(daily, h)


# ------------------------------------------------------------------ metrics
def test_metrics_known_values():
    y = np.array([10.0, 20.0, 30.0])
    assert wape(y, y + 3) == pytest.approx(9 / 60)
    assert pinball([10], [8], 0.9) == pytest.approx(0.9 * 2)      # under-prediction costs tau
    assert pinball([10], [12], 0.9) == pytest.approx(0.1 * 2)     # over-prediction costs 1 - tau
    assert coverage([1, 2, 3, 4], [2, 2, 2, 2]) == pytest.approx(0.5)


def test_make_folds_are_contiguous_and_do_not_overlap():
    folds = make_folds("2024-06-01", "2024-08-20", 28)
    for (s1, e1), (s2, e2) in zip(folds[:-1], folds[1:]):
        assert e1 < s2 and (s2 - e1).days == 1
    assert folds[-1][1] == pd.Timestamp("2024-08-20")


# ------------------------------------------------------------------ evaluation loop
class _Recorder(Forecaster):
    name = "recorder"
    seen = []

    def fit(self, train, history):
        self.train_max = train["day"].max()
        return self

    def predict(self, test, history):
        _Recorder.seen.append((self.train_max, test["day"].min(), int(test["horizon"].iloc[0])))
        return pd.DataFrame({"point": test["lag_7"].to_numpy()}, index=test.index)


@pytest.mark.parametrize("h", [1, 7])
def test_training_labels_are_known_at_forecast_origin(h):
    _, table = make_table(h)
    _Recorder.seen = []
    rolling_origin(table, _Recorder, h, "2024-10-01", step_days=14, progress=False)
    assert _Recorder.seen
    for train_max, test_min, horizon in _Recorder.seen:
        assert train_max <= test_min - pd.Timedelta(days=horizon)


def test_seasonal_naive_equals_lag7_and_quantiles_are_ordered():
    _, table = make_table(1)
    res = rolling_origin(table, SeasonalNaive, 1, "2024-10-01", step_days=14, progress=False)
    expected = table.set_index(["day", "series_id"]).loc[list(zip(res["day"], res["series_id"])), "lag_7"].to_numpy()
    assert np.allclose(res["point"], expected)
    assert (res["q90"] >= res["q50"]).all()
    assert len(res) == len(table[table["day"] >= "2024-10-01"])


def test_scoring_and_comparison():
    _, table = make_table(1)
    res = {"seasonal_naive": rolling_origin(table, SeasonalNaive, 1, "2024-10-01", 14, progress=False),
           "seasonal_avg": rolling_origin(table, SeasonalAverage, 1, "2024-10-01", 14, progress=False)}
    scales = mase_scales(table, "2024-10-01")
    cmp = compare_models(res, scales)
    assert cmp.loc["seasonal_naive", "rel_mae"] == pytest.approx(1.0)
    assert {"wape", "mase", "pinball_q90", "coverage_q90"} <= set(cmp.columns)
    assert 0.5 < cmp.loc["seasonal_naive", "coverage_q90"] <= 1.0
    s = score_predictions(res["seasonal_naive"], scales)
    assert s["mase"] > 0


# ------------------------------------------------------------------ models
def test_ets_does_not_use_future_values():
    """Change y after day D. Forecasts for target days <= D + h must not change."""
    _, table = make_table(1, n_days=300)
    cut = pd.Timestamp("2024-10-10")
    table2 = table.copy()
    table2.loc[table2["day"] > cut, "y"] = table2.loc[table2["day"] > cut, "y"] * 5 + 100

    def run(t):
        train = t[t["day"] <= pd.Timestamp("2024-10-01")]
        test = t[(t["day"] >= "2024-10-02") & (t["day"] <= "2024-10-20")]
        m = ETSBaseline(horizon=1, fit_window_days=200, filter_window_days=120).fit(train, t)
        return test, m.predict(test, t)

    test, p1 = run(table)
    _, p2 = run(table2)
    safe = (test["day"] <= cut + pd.Timedelta(days=1)).to_numpy()
    assert safe.sum() > 0
    assert np.allclose(p1["point"].to_numpy()[safe], p2["point"].to_numpy()[safe])
    assert np.isfinite(p1["point"]).all() and (p1["point"] >= 0).all()


def test_lightgbm_runs_and_quantiles_are_sane():
    _, table = make_table(1, n_days=330)
    train = table[table["day"] < "2024-10-01"]
    test = table[table["day"] >= "2024-10-01"]
    m = LGBMForecaster(n_estimators=40, min_child_samples=10).fit(train, table)
    out = m.predict(test, table)
    assert list(out.columns) == ["point", "q50", "q90"]
    assert np.isfinite(out.to_numpy()).all() and (out >= 0).all().all()
    assert (out["q90"] >= out["q50"]).all()
    assert 0.6 < coverage(test["y"], out["q90"]) <= 1.0
    # should do clearly better than a trivial constant forecast
    assert wape(test["y"], out["point"]) < wape(test["y"], np.full(len(test), train["y"].mean()))
    assert not m.importance().empty


def test_lightgbm_can_exclude_feature_groups():
    daily, _ = make_table(1)
    weather = pd.DataFrame({"day": daily["day"].unique(), "temp_mean": 10.0, "temp_min": 5.0, "temp_max": 15.0,
                            "precip_mm": 0.0, "snowfall_cm": 0.0, "wind_max": 10.0})
    table = build_feature_table(daily, 1, weather=weather)
    m = LGBMForecaster(n_estimators=10, min_child_samples=10, exclude_prefixes=("wx_",)).fit(table.iloc[:2000], table)
    assert not any(c.startswith("wx_") for c in m.num_cols)