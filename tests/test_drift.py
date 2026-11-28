"""Tests for the drift statistics, monitors and the DriftSuite."""
import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps

from src.drift.covariate import build_climatology
from src.drift.label_shift import LabelReference, label_stats
from src.drift.performance_monitor import ErrorMonitor
from src.drift.stats import PageHinkley, episode_starts, ks_stat, psi
from src.drift.suite import DriftSuite
from src.retraining.inject import inject_drift
from tests.synth import make_rd


def test_psi_basic():
    assert psi([.5, .5], [.5, .5]) == pytest.approx(0.0, abs=1e-9)
    assert psi([.5, .5], [.9, .1]) > 0.25
    assert psi([.2, .3, .5], [.25, .3, .45]) < 0.1


def test_ks_matches_scipy():
    rng = np.random.default_rng(0)
    a, b = rng.normal(0, 1, 200), rng.normal(0.5, 1, 300)
    assert ks_stat(a, b) == pytest.approx(sps.ks_2samp(a, b).statistic)
    assert ks_stat(a, np.sort(b), b_sorted=True) == pytest.approx(sps.ks_2samp(a, b).statistic)


def test_page_hinkley_quiet_then_alarm():
    rng = np.random.default_rng(1)
    ph = PageHinkley(delta=0.5, threshold=12)
    assert sum(ph.update(x) for x in rng.normal(0, 1, 400)) == 0
    fired = [i for i, x in enumerate(rng.normal(3, 1, 60)) if ph.update(x)]
    assert fired and fired[0] < 15


def test_episode_starts_needs_persistence_and_releases():
    v = np.array([0, 1, 1, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1], float)
    assert episode_starts(v, 0.5, persist=3, release=3) == [6, 17] or episode_starts(v, 0.5, 3, 3) == [6, 17]
    assert episode_starts(v, 0.5, persist=3, release=100) == [6]       # never released -> one episode
    assert episode_starts([np.nan] * 5, 0.5) == []


def test_climatology_recovers_seasonal_cycle():
    days = pd.date_range("2020-01-01", "2024-12-31")
    t = pd.Series(10 - 12 * np.cos(2 * np.pi * (days.day_of_year - 15) / 365.25), index=days)
    clim = build_climatology(t)
    anomalies = t.to_numpy() - clim[days.day_of_year.to_numpy()]
    assert np.abs(anomalies).mean() < 0.5
    assert clim[15] < clim[200]                 # January colder than July


def test_label_reference_flags_shift_in_one_group_only():
    rd, w, daily = make_rd()
    suite_logy = np.log1p(rd.y)
    ref_end = rd.idx("2024-06-30")
    lo, hi = int(rd.lo[0]), int(rd.hi[ref_end])
    ref = LabelReference(rd.sid_code, rd.month, suite_logy, rd.cat_code, lo, hi, rd.n_series, len(rd.cats))
    first, last = rd.idx("2024-05-03"), rd.idx("2024-05-30")   # inside the reference period
    a, b = int(rd.lo[first]), int(rd.hi[last])
    calm = label_stats(ref.z_all[a:b], rd.cat_code[a:b], ref)
    assert calm["ks_label"] < 0.4
    z = ref.z_all[a:b].copy()
    g = rd.cat_code[a:b]
    z[g == 1] += 3.0                            # shift one group
    shifted = label_stats(z, g, ref)
    assert shifted["ks_label"] > 0.8 and shifted["ks_label_group"] == 1


def test_error_monitor_ratio_and_adwin():
    pytest.importorskip("river")
    rng = np.random.default_rng(0)
    m = ErrorMonitor(perf_window=7, perf_ref=56, adwin_delta=0.1)
    ups, ratios = [], []
    for t in range(300):
        e = rng.normal(0.15, 0.01) if t < 200 else rng.normal(0.30, 0.01)
        s = m.update(e * 1000, 1000)
        ratios.append(s["wape_ratio"])
        if s["adwin_up"]:
            ups.append(t)
    assert ups and 200 <= ups[0] < 250
    assert np.isnan(ratios[10]) and ratios[199] == pytest.approx(1.0, abs=0.15) and max(ratios[200:]) > 1.5


def test_suite_borough_and_weather_signals():
    rd, w, daily = make_rd()
    # weather feed 6 C warmer from 2025-02-01 (covariate shift in the input only)
    _, w2 = inject_drift(daily, w, [{"name": "f", "type": "weather_feed_offset", "start": "2025-02-01", "offset": 6.0}])
    suite = DriftSuite(rd, w2, window_days=28, ref_days=365, adwin_delta=0.002)
    suite.set_reference(rd.idx("2024-12-31"))
    keys = ["all"] + list(rd.cats)
    sig_before = suite.update(rd.idx("2025-01-15"), {k: 10.0 for k in keys}, {k: 100.0 for k in keys})
    sig_after = suite.update(rd.idx("2025-03-15"), {k: 10.0 for k in keys}, {k: 100.0 for k in keys})
    assert sig_before["ks_weather"] < 0.5 < sig_after["ks_weather"]
    assert sig_after["psi_borough"] < 0.05       # borough mix did not change
    assert set(sig_after) >= {"ks_label", "ks_label_cat", "wape_ratio", "adwin_up", "ph_up", "err_all"}


def test_suite_reference_is_causal():
    """Signals on day i must not change when data after day i changes."""
    rd, w, daily = make_rd()
    d2 = daily.copy()
    d2.loc[d2["day"] > "2025-03-01", "n"] *= 5
    from src.features.build_features import build_feature_table
    from src.retraining.replay_data import ReplayData
    rd2 = ReplayData(build_feature_table(d2, 1, weather=w), 1)
    keys = ["all"] + list(rd.cats)
    vals = []
    for r in (rd, rd2):
        s = DriftSuite(r, w, adwin_delta=None)
        s.set_reference(r.idx("2025-02-20"))      # close to the cutoff, so any peek forward would show
        vals.append(s.update(r.idx("2025-03-01"), {k: 1.0 for k in keys}, {k: 10.0 for k in keys}))
    assert vals[0]["ks_label"] == pytest.approx(vals[1]["ks_label"])
    assert vals[0]["ks_weather"] == pytest.approx(vals[1]["ks_weather"])
    assert vals[0]["psi_borough"] == pytest.approx(vals[1]["psi_borough"])