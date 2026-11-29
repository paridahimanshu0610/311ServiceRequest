"""Tests for the ridge models (polynomial and Random Fourier Features) and their use in the replay."""
import numpy as np
import pandas as pd
import pytest

from src.features.build_features import build_feature_table
from src.models.ridge_model import RidgeForecaster, rff_map
from src.retraining import freshness as fr
from src.retraining.policies import NeverRetrain, TimeBased
from src.retraining.replay_data import ReplayData
from src.retraining.replay_experiment import ModelSpec, baseline_frame, merged_settings, run_replay
from src.retraining.scoring import summary_table
from tests.synth import make_rd

RFF = dict(mode="rff", alpha=1e-3, n_features=300, gamma=0.5)
POLY = dict(mode="poly", alpha=1e-2)


def wape(y, f):
    return float(np.abs(np.asarray(y) - np.asarray(f)).sum() / np.sum(y))


def split(rd, cut="2025-01-01"):
    t = rd.tbl
    return t[t["day"] < cut], t[t["day"] >= cut]


# ------------------------------------------------------------------ the kernel approximation itself
def test_rff_approximates_the_rbf_kernel():
    rng = np.random.default_rng(0)
    d, D, g = 5, 20000, 0.3
    W = rng.normal(0, np.sqrt(2 * g), (d, D))
    b = rng.uniform(0, 2 * np.pi, D)
    x, y = rng.normal(size=(40, d)), rng.normal(size=(40, d))
    approx = (rff_map(x, W, b) * rff_map(y, W, b)).sum(axis=1)
    exact = np.exp(-g * ((x - y) ** 2).sum(axis=1))
    assert np.abs(approx - exact).max() < 0.03


# ------------------------------------------------------------------ accuracy sanity
@pytest.mark.parametrize("params", [POLY, RFF])
def test_ridge_beats_seasonal_naive_on_synthetic_data(params):
    rd, w, _ = make_rd()
    train, test = split(rd)
    m = RidgeForecaster(**params).fit(train)
    p = m.predict(test)
    assert len(p) == len(test) and np.isfinite(p["point"]).all() and (p["point"] >= 0).all()
    naive = test["lag_7"].to_numpy()
    assert wape(test["y"], p["point"]) < wape(test["y"], naive)


def test_predict_does_not_read_the_target():
    rd, w, _ = make_rd()
    train, test = split(rd)
    m = RidgeForecaster(**RFF).fit(train)
    a = m.predict(test)["point"].to_numpy()
    b = m.predict(test.assign(y=-999.0))["point"].to_numpy()
    np.testing.assert_allclose(a, b)


def test_deterministic_given_seed():
    rd, w, _ = make_rd()
    train, test = split(rd)
    a = RidgeForecaster(**RFF, seed=3).fit(train).predict(test)["point"].to_numpy()
    b = RidgeForecaster(**RFF, seed=3).fit(train).predict(test)["point"].to_numpy()
    c = RidgeForecaster(**RFF, seed=4).fit(train).predict(test)["point"].to_numpy()
    np.testing.assert_allclose(a, b)
    assert not np.allclose(a, c)


# ------------------------------------------------------------------ exact stateful updates
@pytest.mark.parametrize("params", [POLY, RFF])
@pytest.mark.parametrize("half_life", [None, 60.0])
def test_warm_chain_equals_training_on_all_data(params, half_life):
    """Adding days one chunk at a time gives the same model as training once on all days (same fading)."""
    rd, w, _ = make_rd()
    t = rd.tbl
    d1, d2, d3 = (t[(t["day"] >= a) & (t["day"] < b)] for a, b in
                  [("2023-03-01", "2024-06-01"), ("2024-06-01", "2024-07-15"), ("2024-07-15", "2024-09-01")])
    m1 = RidgeForecaster(**params, half_life_days=half_life).fit(d1)
    m2 = RidgeForecaster(**params, half_life_days=half_life).fit(d2, warm_start=m1)
    m3 = RidgeForecaster(**params, half_life_days=half_life).fit(d3, warm_start=m2)

    ref = RidgeForecaster(**params, half_life_days=half_life)           # same transform, one pass
    ref.__dict__.update({k: v for k, v in m1.__dict__.items() if k not in ("A", "b", "w_sum", "n_rows", "theta")})
    ref.A, ref.b, ref.w_sum, ref.n_rows = np.zeros_like(m1.A), np.zeros_like(m1.b), 0.0, 0
    ref.last_day = pd.Timestamp(d3["day"].max())
    ref._accumulate(pd.concat([d1, d2, d3]))
    ref._solve()
    np.testing.assert_allclose(m3.theta, ref.theta, rtol=1e-7, atol=1e-9)
    assert m3.n_rows == len(d1) + len(d2) + len(d3)


def test_warm_update_ignores_rows_it_has_already_seen():
    rd, w, _ = make_rd()
    t = rd.tbl
    old, mid = t[t["day"] < "2024-06-01"], t[(t["day"] >= "2024-06-01") & (t["day"] < "2024-08-01")]
    m1 = RidgeForecaster(**RFF).fit(old)
    clean = RidgeForecaster(**RFF).fit(mid, warm_start=m1)
    overlap = RidgeForecaster(**RFF).fit(pd.concat([old.tail(500), mid]), warm_start=m1)
    np.testing.assert_allclose(clean.theta, overlap.theta)
    np.testing.assert_allclose(m1.theta, RidgeForecaster(**RFF).fit(old).theta)       # the old model is untouched


def test_forgetting_fades_old_days_by_the_half_life():
    rd, w, _ = make_rd()
    t = rd.tbl
    old, new = t[t["day"] < "2024-06-01"], t[(t["day"] >= "2024-06-01") & (t["day"] < "2024-07-01")]
    base = RidgeForecaster(**RFF).fit(old)                       # no fading inside the first model
    upd = RidgeForecaster(**RFF, half_life_days=30.0).fit(new, warm_start=base)
    delta = (new["day"].max() - base.last_day).days
    age = (new["day"].max() - new["day"]).dt.days.to_numpy(float)
    w_new = (new["roll_mean_28"].to_numpy(float) + 1) / base.w_scale * 0.5 ** (age / 30.0)
    expect = base.w_sum * 0.5 ** (delta / 30.0) + w_new.sum()
    assert upd.w_sum == pytest.approx(expect, rel=1e-9)
    assert upd.w_sum < base.w_sum + ((new["roll_mean_28"] + 1) / base.w_scale).sum()


# ------------------------------------------------------------------ quantiles
def test_quantiles_are_ordered_and_roughly_calibrated():
    rd, w, _ = make_rd()
    train, test = split(rd)
    m = RidgeForecaster(**RFF, quantiles=(0.5, 0.9)).fit(train)
    p = m.predict(test)
    assert (p["q90"] >= p["q50"] - 1e-9).all() and (p["q50"] >= 0).all()
    cover = float((test["y"].to_numpy() <= p["q90"].to_numpy()).mean())
    assert 0.80 <= cover <= 0.97


def test_quantile_residuals_for_updates_come_from_the_old_models_forecasts():
    rd, w, _ = make_rd()
    t = rd.tbl
    old, new = t[t["day"] < "2024-06-01"], t[(t["day"] >= "2024-06-01") & (t["day"] < "2024-07-01")]
    base = RidgeForecaster(**RFF, quantiles=(0.9,)).fit(old)
    upd = RidgeForecaster(**RFF, quantiles=(0.9,)).fit(new, warm_start=base)
    last = upd.resid[upd.resid["day"] >= "2024-06-01"]
    pred = base.predict(new)["point"].to_numpy()
    expect = (new["y"].to_numpy() - pred) / np.sqrt(pred + 1)
    np.testing.assert_allclose(np.sort(last["e"].to_numpy()), np.sort(expect))
    assert len(base.resid) > 0 and base.q_off["*"][0.9] != 0


# ------------------------------------------------------------------ inside the replay engine
def test_replay_with_ridge_family_and_stateful_updates():
    rd, w, _ = make_rd()
    spec = ModelSpec(family="ridge", ridge_params=dict(RFF), warm_start=True, warm_half_life_days=60.0,
                     warm_refresh_every=2)
    res = run_replay(rd, spec, TimeBased(14), "2025-01-01", "2025-04-30")
    kinds = res.retrains["kind"].tolist()
    assert kinds[0] == "scratch" and kinds[1] == "warm" and kinds[3] == "scratch"
    assert res.preds["point"].notna().all() and len(res.preds) == rd.n_series * 120
    assert (res.retrains["params"] > 0).all()
    # an exact update only needs the new days, so its training set is small
    assert res.retrains["rows"].iloc[1] == 14 * rd.n_series
    never = run_replay(rd, ModelSpec(family="ridge", ridge_params=dict(RFF)), NeverRetrain(), "2025-01-01", "2025-04-30")
    assert len(never.retrains) == 1


def test_replay_with_ridge_never_uses_future_labels():
    rd, w, daily = make_rd()
    cut = pd.Timestamp("2025-04-01")
    d2 = daily.copy()
    d2.loc[d2["day"] > cut, "n"] = d2.loc[d2["day"] > cut, "n"] * 7 + 50
    rd2 = ReplayData(build_feature_table(d2, 1, weather=w), 1)
    spec = ModelSpec(family="ridge", ridge_params=dict(RFF), warm_start=True, warm_half_life_days=90.0)
    a = run_replay(rd, spec, TimeBased(14), "2025-02-01", "2025-05-01").preds
    b = run_replay(rd2, spec, TimeBased(14), "2025-02-01", "2025-05-01").preds
    safe = a["day"] <= cut
    np.testing.assert_allclose(a.loc[safe, "point"].to_numpy(), b.loc[safe, "point"].to_numpy())
    assert not np.allclose(a.loc[~safe, "point"], b.loc[~safe, "point"])


def test_replay_with_ridge_horizon_7_and_summary():
    rd, w, _ = make_rd(horizon=7)
    spec = ModelSpec(family="ridge", ridge_params=dict(POLY))
    res = run_replay(rd, spec, TimeBased(14), "2025-03-01", "2025-05-01")
    assert ((res.retrains["day"] - res.retrains["trained_through"]).dt.days.iloc[1:] == 7).all()
    base = baseline_frame(rd, "2025-03-01", "2025-05-01")
    assert "wape" in summary_table({"r": res}, base).columns


def test_settings_build_a_ridge_spec():
    st = merged_settings({"retraining": {"model": {"family": "ridge",
                                                   "ridge": {"mode": "poly", "alpha": 0.1, "warm_half_life_days": 45}}}})
    spec = ModelSpec.from_settings(st)
    assert spec.family == "ridge" and spec.ridge_params["mode"] == "poly" and spec.warm_half_life_days == 45
    assert "warm_half_life_days" not in spec.ridge_params and spec.label() == "ridge_poly"


def test_freshness_grid_accepts_a_ridge_factory():
    rd, w, _ = make_rd()
    grid = fr.freshness_grid(rd, [60, None], [0, 28], "2024-10-01", "2024-12-31", 28,
                             model_factory=lambda: RidgeForecaster(mode="poly", alpha=0.1), progress=False)
    t = fr.wape_table(grid)
    assert set(t.columns) == {0, 28} and t.notna().all().all()
    assert (t.to_numpy() < 0.5).all()


def test_short_windows_need_a_stronger_penalty():
    rd, w, _ = make_rd()
    best, table = fr.tune_per_window(rd, [60, None], [0.01, 1.0, 10.0], lambda a: RidgeForecaster(mode="poly", alpha=a),
                                     "2024-10-01", "2024-12-31", 28)
    assert best[60] > best[None]
    assert table.shape == (2, 3) and list(table.index) == [60, "all"]


# ------------------------------------------------------------------ comparison helpers
def test_compare_helpers(tmp_path):
    from src.retraining import compare as cp
    w = pd.DataFrame({"0": [0.1, 0.09], "28": [0.12, 0.1]}, index=pd.Index(["60", "all"], name="window"))
    w.index.name = "window"
    w.to_csv(tmp_path / "e1_selection_wape.csv")
    pd.DataFrame({"retrains": [0, 5], "wape": [0.09, 0.08], "train_seconds": [0, 3.0]},
                 index=pd.Index(["never", "time_28d"], name="policy")).to_csv(tmp_path / "e3_summary.csv")
    r = cp.load_lgbm_results(tmp_path)
    assert list(r["e1"].index) == [60, "all"] and list(r["e1"].columns) == [0, 28]
    assert r["window"] is None                                   # 'all' is within 1% of the best at age 0
    assert r["e4"] is None and r["alarms"] is None
    b = r["e3"].assign(wape=[0.10, 0.07])
    t = cp.side_by_side(r["e3"], b)
    assert t.loc["time_28d", ("wape", "ridge_vs_lgbm_%")] == pytest.approx(-12.5)

    p = pd.DataFrame({"category": ["a", "a", "b"], "borough": ["x", "y", "x"], "y": [10.0, 10.0, 20.0],
                      "point": [9.0, 12.0, 20.0], "q90": [12.0, 13.0, 25.0]})
    bd = cp.breakdown({"m": p}, "category")
    assert bd.loc["a", "m"] == pytest.approx(3 / 20) and bd.loc["b", "m"] == 0
    it = cp.interval_table({"m": p})
    assert it.loc["m", "coverage_q90"] == 1.0


def test_fit_path_matches_separate_fits():
    rd, w, _ = make_rd()
    train, test = split(rd)
    path = RidgeForecaster(**RFF).fit_path(train, [1e-3, 1e-1])
    for a, m in path.items():
        ref = RidgeForecaster(**{**RFF, "alpha": a}).fit(train)
        np.testing.assert_allclose(m.predict(test)["point"], ref.predict(test)["point"], rtol=1e-8)
    assert not np.allclose(path[1e-3].theta, path[1e-1].theta)


def test_alpha_tuning_helpers():
    from src.retraining import compare as cp
    rd, w, _ = make_rd()
    best, table = cp.tune_alpha_per_window(rd, dict(mode="poly"), [0.01, 1.0, 10.0], [60, None],
                                           "2024-10-01", "2024-12-31", 28)
    assert best[60] > best[None] and table.shape == (2, 3)
    b, full = cp.tune_configs(rd, {"g=0.5": dict(mode="rff", n_features=200, gamma=0.5),
                                   "g=2": dict(mode="rff", n_features=200, gamma=2.0)},
                              [1e-3, 1e-1], 365, "2024-10-01", "2024-12-31", 28)
    assert list(b.index) == ["g=0.5", "g=2"] and full.shape == (2, 2) and (b["wape"] < 0.5).all()


def test_interaction_block_helps_and_random_features_are_optional():
    rd, w, _ = make_rd()
    train, test = split(rd)
    full = RidgeForecaster(**RFF).fit(train)
    plain = RidgeForecaster(**{**RFF, "interactions": False}).fit(train)
    no_rff = RidgeForecaster(**{**RFF, "n_features": 0}).fit(train)
    assert full.n_params > plain.n_params
    f = lambda m: wape(test["y"], m.predict(test)["point"])
    assert f(full) < f(plain)                      # category-specific behaviour needs the interaction terms
    assert np.isfinite(f(no_rff)) and no_rff.n_params < full.n_params
