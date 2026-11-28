"""Tests for policies, the replay engine, warm starts, injection, E1 and scoring."""
import numpy as np
import pandas as pd
import pytest

from src.features.build_features import build_feature_table
from src.models.lightgbm_model import LGBMForecaster
from src.retraining import freshness as fr
from src.retraining.inject import inject_drift
from src.retraining.policies import (DriftBased, NeverRetrain, PerformanceBased, PolicyState, TimeBased,
                                     VolumeBased, default_policies)
from src.retraining.replay_data import ReplayData
from src.retraining.replay_experiment import (ModelSpec, baseline_frame, calibrate, merged_settings,
                                              run_policies, run_replay)
from src.retraining.scoring import (alarm_episodes, classify_alarms, detection_table, event_impact,
                                    match_events, pick_cheapest_near_best, summary_table)
from tests.synth import make_rd

FAST = {"n_estimators": 25, "learning_rate": 0.1, "min_child_samples": 20}


def S(days=0, rows=0, base=1000, **sig):
    return PolicyState(i=0, day=None, days_since_retrain=days, rows_since_retrain=rows,
                       rows_at_last_train=base, n_retrains=0, signals=sig)


# ------------------------------------------------------------------ policies
def test_time_policy_and_cooldown():
    p = TimeBased(14)
    assert p.check(S(days=13)) is None and p.check(S(days=14)) is not None
    assert NeverRetrain().check(S(days=999)) is None


def test_volume_policy():
    p = VolumeBased(0.05)
    assert p.check(S(days=20, rows=49, base=1000)) is None
    assert p.check(S(days=20, rows=50, base=1000)) is not None


def test_performance_policy_needs_streak_and_ignores_nan():
    p = PerformanceBased(1.2, persist=2)
    assert p.check(S(days=30, wape_ratio=1.3)) is None            # first day only
    assert p.check(S(days=30, wape_ratio=1.3)) is not None
    p.reset()
    assert p.check(S(days=30, wape_ratio=np.nan)) is None
    p.check(S(days=30, wape_ratio=1.3))
    assert p.check(S(days=30, wape_ratio=1.0)) is None            # streak broken
    assert p.check(S(days=30, wape_ratio=1.3)) is None


def test_drift_policy_families_and_persistence():
    thr = {"ks_weather": 0.4, "psi_borough": 0.1, "ks_label": 0.4}
    cov, lab, con = (DriftBased(k, thr, persist=3) for k in ("covariate", "label", "concept"))
    for _ in range(2):
        assert cov.check(S(days=30, ks_weather=0.9)) is None
    assert "covariate" in cov.check(S(days=30, ks_weather=0.9))
    assert lab.check(S(days=30, ks_weather=0.9, ks_label=0.1)) is None      # wrong family
    assert con.check(S(days=30, adwin_up=1.0)) is not None                   # concept: immediate
    assert con.check(S(days=30, ks_label=0.9)) is None
    any_p = DriftBased("any", thr, persist=3)
    assert "concept" in any_p.check(S(days=30, ph_up=1.0))
    # cooldown blocks a second retrain
    assert DriftBased("concept", thr, cooldown=7).check(S(days=3, adwin_up=1.0)) is None


def test_default_policy_names_are_unique():
    names = [p.name for p in default_policies({"ks_weather": 1, "psi_borough": 1, "ks_label": 1})]
    assert len(names) == len(set(names)) and "never" in names


# ------------------------------------------------------------------ engine
def test_replay_counts_and_timing():
    rd, w, _ = make_rd()
    spec = ModelSpec(lgbm_params=FAST)
    never = run_replay(rd, spec, NeverRetrain(), "2025-01-01", "2025-06-30")
    assert len(never.retrains) == 1 and len(never.preds) == rd.n_series * 181
    t28 = run_replay(rd, spec, TimeBased(28), "2025-01-01", "2025-06-30")
    assert len(t28.retrains) - 1 == 6
    # a model trained through day t is only used from t + horizon, and never sees later labels
    r = t28.retrains.iloc[1:]
    assert ((r["day"] - r["trained_through"]).dt.days == rd.horizon).all()
    assert (r["trained_through"] >= pd.Timestamp("2025-01-01")).all()


def test_replay_never_uses_future_labels():
    """Change every label after a cutoff and rebuild features. Forecasts up to the cutoff must not change."""
    rd, w, daily = make_rd()
    cut = pd.Timestamp("2025-04-01")
    d2 = daily.copy()
    d2.loc[d2["day"] > cut, "n"] = d2.loc[d2["day"] > cut, "n"] * 7 + 50
    rd2 = ReplayData(build_feature_table(d2, 1, weather=w), 1)
    spec = ModelSpec(lgbm_params=FAST)
    a = run_replay(rd, spec, TimeBased(14), "2025-02-01", "2025-05-01").preds
    b = run_replay(rd2, spec, TimeBased(14), "2025-02-01", "2025-05-01").preds
    safe = a["day"] <= cut
    assert safe.sum() > 0
    np.testing.assert_allclose(a.loc[safe, "point"].to_numpy(), b.loc[safe, "point"].to_numpy())
    assert not np.allclose(a.loc[~safe, "point"], b.loc[~safe, "point"])       # the test can see changes


def test_replay_respects_horizon_7():
    rd, w, _ = make_rd(horizon=7)
    res = run_replay(rd, ModelSpec(lgbm_params=FAST), TimeBased(14), "2025-03-01", "2025-05-01")
    r = res.retrains
    assert ((r["day"] - r["trained_through"]).dt.days.iloc[1:] == 7).all()
    assert (r["trained_through"].iloc[0] == pd.Timestamp("2025-03-01") - pd.Timedelta(days=7))


def test_warm_start_adds_trees_and_keeps_features():
    rd, w, _ = make_rd()
    tbl = rd.tbl
    train = tbl[tbl["day"] < "2025-01-01"]
    base = LGBMForecaster((0.9,), **FAST).fit(train)
    recent = train[train["day"] >= "2024-10-01"]
    warm = LGBMForecaster((0.9,), **FAST).fit(recent, warm_start=base, n_new_trees=10)
    assert warm.n_trees == base.n_trees + 10
    assert warm.num_cols == base.num_cols and warm.cats == base.cats
    test = tbl[tbl["day"] >= "2025-01-01"].head(200)
    pb, pw = base.predict(test), warm.predict(test)
    assert not np.allclose(pb["point"], pw["point"]) and (pw["q90"] >= 0).all()


def test_warm_start_engine_refreshes_from_scratch():
    rd, w, _ = make_rd()
    spec = ModelSpec(lgbm_params=FAST, warm_start=True, warm_window_days=60, n_new_trees=5, warm_refresh_every=2)
    res = run_replay(rd, spec, TimeBased(14), "2025-01-01", "2025-04-30")
    kinds = res.retrains["kind"].tolist()
    assert kinds[0] == "scratch" and "warm" in kinds and kinds[3] == "scratch"     # scratch, warm, warm, scratch
    assert res.retrains["trees"].iloc[1] == FAST["n_estimators"] + 5


def test_calibration_and_policy_sweep():
    rd, w, _ = make_rd()
    st = merged_settings({})
    spec = ModelSpec(lgbm_params=FAST)
    thr = calibrate(rd, w, spec, st)
    floors = st["drift"]["floors"]
    assert all(thr[k] >= floors[k] for k in floors)
    assert thr["calibration"]["retrains"] == 13 and thr["adwin_delta"] > 0 and thr["ph"]["threshold"] > 0
    res = run_policies(rd, w, default_policies(thr), spec, thr, st, "2025-01-01", "2025-06-30", progress=False)
    base = baseline_frame(rd, "2025-01-01", "2025-06-30")
    tab = summary_table(res, base)
    assert tab.loc["never", "retrains"] == 0 and tab.loc["time_7d", "retrains"] > tab.loc["time_28d", "retrains"]
    assert {"wape", "rel_mae_vs_naive", "train_seconds"} <= set(tab.columns)
    pick = pick_cheapest_near_best(tab, tol=0.5)
    assert pick != "never" and tab.loc[pick, "retrains"] == tab.drop(index="never")["retrains"].min()


# ------------------------------------------------------------------ injection
def test_inject_events_change_what_they_should():
    rd, w, daily = make_rd()
    ev = [{"name": "a", "type": "level_shift", "category": "noise", "start": "2025-05-01", "factor": 2.0},
          {"name": "b", "type": "trend", "category": "vehicles_parking", "start": "2025-06-01", "factor": 0.5, "ramp_days": 10},
          {"name": "c", "type": "weather_relationship", "category": "heat_hot_water", "start": "2025-01-01",
           "factor": 3.0, "cold_below": 0.0},
          {"name": "d", "type": "weather_feed_offset", "start": "2025-07-01", "offset": 5.0}]
    d2, w2 = inject_drift(daily, w, ev)
    m = lambda d, cat, a, b: d[(d["category"] == cat) & (d["day"] >= a) & (d["day"] <= b)]["n"].sum()
    assert m(d2, "noise", "2025-05-01", "2025-05-31") == pytest.approx(2 * m(daily, "noise", "2025-05-01", "2025-05-31"), rel=0.01)
    assert m(d2, "noise", "2025-04-01", "2025-04-30") == m(daily, "noise", "2025-04-01", "2025-04-30")
    assert m(d2, "vehicles_parking", "2025-08-01", "2025-08-31") == pytest.approx(
        0.5 * m(daily, "vehicles_parking", "2025-08-01", "2025-08-31"), rel=0.01)
    cold = w.set_index("day")["temp_mean"] < 0
    heat_new = d2[(d2["category"] == "heat_hot_water") & (d2["day"] >= "2025-01-01") & (d2["day"] < "2025-03-01")]
    heat_old = daily.loc[heat_new.index]
    ratio = heat_new.groupby("day")["n"].sum() / heat_old.groupby("day")["n"].sum().clip(lower=1)
    assert ratio[cold.reindex(ratio.index)].median() > 2.5 and ratio[~cold.reindex(ratio.index)].median() < 1.2
    t1, t2 = w.set_index("day"), w2.set_index("day")
    assert (t2.loc["2025-07-05", "temp_mean"] - t1.loc["2025-07-05", "temp_mean"]) == pytest.approx(5.0)
    assert t2.loc["2025-06-01", "temp_mean"] == t1.loc["2025-06-01", "temp_mean"]
    with pytest.raises(ValueError):
        inject_drift(daily, w, [{"name": "x", "type": "nope", "start": "2025-01-01"}])


# ------------------------------------------------------------------ E1
def test_freshness_training_never_extends_past_age_cutoff(monkeypatch):
    rd, w, _ = make_rd()
    seen = []

    class Rec(LGBMForecaster):
        def fit(self, train, history=None, **kw):
            seen.append((train["day"].min(), train["day"].max()))
            return super().fit(train, history, **kw)

    monkeypatch.setattr(fr, "LGBMForecaster", Rec)
    grid = fr.freshness_grid(rd, [60, None], [0, 28], "2025-03-01", "2025-04-30", block_days=28,
                             lgbm_params=FAST, progress=False)
    assert set(grid["window"]) == {60, "all"} and set(grid["age"]) == {0, 28}
    assert len(seen) == 3 * 2 * 2 or len(seen) == 2 * 2 * 3 or len(seen) == len(grid) // len(rd.cats)
    blocks = sorted(grid["block_start"].unique())
    for (lo_d, hi_d), (job) in zip(seen, [(b, a, w_) for b in blocks for a in (0, 28) for w_ in (60, None)]):
        b, a, w_ = job
        assert hi_d == b - pd.Timedelta(days=rd.horizon + a)
        if w_ == 60:
            assert (hi_d - lo_d).days == 59


def test_freshness_tables_and_choice():
    rd, w, _ = make_rd()
    grid = fr.freshness_grid(rd, [60, 240, None], [0, 84], "2025-01-01", "2025-06-30", lgbm_params=FAST, progress=False)
    wt = fr.wape_table(grid)
    assert list(wt.index) == [60, 240, "all"] and list(wt.columns) == [0, 84]
    gain = fr.freshness_gain(wt)
    assert (gain[0] == 0).all()
    assert fr.choose_window(wt, tol=10.0) == 60          # huge tolerance -> shortest window
    assert fr.choose_window(pd.DataFrame({0: [0.3, 0.2, 0.25]}, index=[60, 240, "all"]), tol=0.0) == 240
    assert fr.wape_table(grid, by="noise").shape == wt.shape


# ------------------------------------------------------------------ scoring
def _res(daily_wape_fn, start="2025-01-01", n=200):
    """Fake ReplayResult with a controllable error level for one category."""
    from types import SimpleNamespace
    days = pd.date_range(start, periods=n)
    rows = []
    for k, d in enumerate(days):
        for cat in ("noise", "heat_hot_water"):
            y = 100.0
            rows.append({"day": d, "series_id": cat + "|X", "category": cat, "borough": "X", "y": y,
                         "point": y * (1 - daily_wape_fn(cat, k))})
    retr = pd.DataFrame({"day": [days[0]], "trained_through": [days[0]], "reason": ["initial"], "kind": ["scratch"],
                         "rows": [1], "seconds": [0.1], "trees": [1]})
    return SimpleNamespace(name="fake", preds=pd.DataFrame(rows), retrains=retr, signals=pd.DataFrame())


def test_event_impact_measures_peak_and_recovery():
    # noise error 0.1, jumps to 0.4 at day 100 for 20 days, then back to 0.1
    res = _res(lambda cat, k: 0.4 if (cat == "noise" and 100 <= k < 120) else 0.1)
    ev = {"name": "e", "category": "noise", "start": str(pd.Timestamp("2025-01-01") + pd.Timedelta(days=100))[:10]}
    out = event_impact(res, ev)
    assert out["baseline"] == pytest.approx(0.1, rel=0.05)
    assert out["peak_ratio"] == pytest.approx(4.0, rel=0.1)
    assert 20 <= out["recovery_days"] <= 30 and out["excess_error_pct"] > 0
    quiet = event_impact(_res(lambda cat, k: 0.1), ev)
    assert quiet["recovery_days"] == 0.0
    never = event_impact(_res(lambda cat, k: 0.4 if (cat == "noise" and k >= 100) else 0.1), ev)
    assert np.isnan(never["recovery_days"])


def test_alarm_classification_rules():
    n = 120
    sig = pd.DataFrame({"day": pd.date_range("2025-01-01", periods=n)})
    for c in ("ks_weather", "psi_borough", "ks_label", "wape_ratio"):
        sig[c] = 0.0
    sig["ks_label_cat"] = "noise"
    sig["adwin_up"] = 0.0
    sig["ph_up"] = 0.0
    sig.loc[10:20, "ks_weather"] = 0.9                       # input shift, no error alarm afterwards -> harmless
    sig.loc[40:50, "ks_label"] = 0.9                         # label shift followed by an error alarm
    sig.loc[52, "adwin_up"] = 1.0
    sig.loc[90, "ph_up"] = 1.0                               # error alarm alone -> concept drift
    thr = {"ks_weather": 0.4, "psi_borough": 0.1, "ks_label": 0.4, "wape_ratio": 1.3}
    al = classify_alarms(alarm_episodes(sig, thr))
    typ = dict(zip(zip(al["signal"], al["day"].dt.day_of_year), al["drift_type"]))
    assert typ[("ks_weather", 13)] == "covariate shift (harmless so far)"
    assert typ[("ks_label", 43)] == "label shift (hurts accuracy)"
    assert typ[("adwin_up", 53)] == "label shift (hurts accuracy)"
    assert typ[("ph_up", 91)].startswith("concept drift")
    ev = [{"name": "lab", "category": "noise", "start": "2025-02-05", "family": "label"}]
    m = match_events(al, ev)
    assert (m.loc[m["signal"] == "ks_label", "event"] == "lab").all()
    assert (m.loc[m["signal"] == "ks_weather", "event"] == "unmatched").all()
    dt = detection_table(al, ev)
    assert dt.loc["lab", "ks_label"] == 7 and np.isnan(dt.loc["lab", "ks_weather"])


def test_event_impact_works_with_short_baseline():
    """An event shortly after the replay starts has few pre-event days. It must still be scored."""
    res = _res(lambda cat, k: 0.4 if (cat == "noise" and 13 <= k < 33) else 0.1, n=120)
    ev = {"name": "e", "category": "noise", "start": str(pd.Timestamp("2025-01-01") + pd.Timedelta(days=13))[:10]}
    out = event_impact(res, ev)
    assert not np.isnan(out["peak_ratio"]) and out["peak_ratio"] > 2