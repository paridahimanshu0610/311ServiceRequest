"""Scoring for the experiments: accuracy, cost, alarm classification, detection delay, recovery time."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.drift.stats import episode_starts, event_days
from src.models.evaluate import coverage, pinball

FAMILY = {"ks_weather": "covariate", "psi_borough": "covariate", "ks_label": "label",
          "adwin_up": "concept", "ph_up": "concept", "wape_ratio": "concept"}


# ----------------------------------------------------------------------------- accuracy and cost
def summarize_run(res, base: pd.DataFrame) -> dict:
    """One row per policy: accuracy, number of retrains, and cost."""
    p = res.preds
    y, f = p["y"].to_numpy(float), p["point"].to_numpy(float)
    n = base[["day", "series_id", "naive"]].merge(p[["day", "series_id"]], on=["day", "series_id"])
    mae = float(np.mean(np.abs(y - f)))
    mae_naive = float(np.mean(np.abs(base["y"].to_numpy(float) - base["naive"].to_numpy(float))))
    r = res.retrains
    row = {"policy": res.name, "retrains": int(len(r) - 1), "wape": float(np.abs(y - f).sum() / y.sum()),
           "mae": mae, "rel_mae_vs_naive": mae / mae_naive,
           "train_seconds": float(r["seconds"].iloc[1:].sum()), "rows_trained": int(r["rows"].iloc[1:].sum())}
    if "q90" in p:
        row["pinball_q90"] = pinball(y, p["q90"], 0.9)
        row["coverage_q90"] = coverage(y, p["q90"])
    return row


def summary_table(results: dict, base: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame([summarize_run(r, base) for r in results.values()]).set_index("policy")


def pick_cheapest_near_best(summary: pd.DataFrame, tol: float = 0.02, exclude=("never",)) -> str:
    """Fewest retrains among policies whose WAPE is within `tol` (relative) of the best WAPE."""
    s = summary.drop(index=[e for e in exclude if e in summary.index])
    best = s["wape"].min()
    ok = s[s["wape"] <= best * (1 + tol)]
    return ok.sort_values(["retrains", "wape"]).index[0]


def daily_category_wape(res, window: int = 7) -> pd.DataFrame:
    """Rolling WAPE per category (rows = days)."""
    p = res.preds.assign(ae=lambda d: (d["y"] - d["point"]).abs())
    g = p.groupby(["day", "category"]).agg(ae=("ae", "sum"), y=("y", "sum"))
    ae = g["ae"].unstack().rolling(window).sum()
    y = g["y"].unstack().rolling(window).sum()
    return ae / y.clip(lower=1)


# ----------------------------------------------------------------------------- events
def event_impact(res, event: dict, pre_days: int = 56, horizon_days: int = 120, tol: float = 1.15,
                 hold: int = 7) -> dict:
    """Accuracy damage and recovery time for one event.

    baseline = median 7-day WAPE in the `pre_days` before the event (at least 7 days of it are needed)
    peak_ratio = worst 7-day WAPE in the next `horizon_days` divided by the baseline
    recovery_days = first day (counted from the event) after which WAPE stays within `tol` x baseline
                    for `hold` days. 0 = never got worse. NaN = had not recovered by the end of the replay.
    """
    roll = daily_category_wape(res)
    cat = event.get("category")
    s = roll[cat] if cat else (res.preds.assign(ae=lambda d: (d["y"] - d["point"]).abs()).groupby("day")
                               .apply(lambda g: g["ae"].sum() / max(g["y"].sum(), 1)).rolling(7).mean())
    start = pd.Timestamp(event["start"])
    pre = s[(s.index < start) & (s.index >= start - pd.Timedelta(days=pre_days))].dropna()
    post = s[(s.index >= start) & (s.index < start + pd.Timedelta(days=horizon_days))].dropna()
    if len(pre) < 7 or len(post) < 7:      # events right at the start of the replay have a short baseline
        return {"baseline": np.nan, "peak_ratio": np.nan, "recovery_days": np.nan, "excess_error_pct": np.nan}
    base = float(pre.median())
    peak = float(post.max() / max(base, 1e-9))
    full_post = s[s.index >= start].dropna()
    bad = (full_post > base * tol).to_numpy()
    if not bad.any():
        rec = 0.0
    else:
        rec = np.nan
        for j in range(int(np.flatnonzero(bad)[0]), len(bad) - hold + 1):
            if not bad[j:j + hold].any():
                rec = float((full_post.index[j] - start).days)
                break
    # excess absolute error in the window, relative to the requests in that window
    p = res.preds
    if cat:
        p = p[p["category"] == cat]
    w = p[(p["day"] >= start) & (p["day"] < start + pd.Timedelta(days=horizon_days))]
    excess = float(((w["y"] - w["point"]).abs().sum() - base * w["y"].sum()) / max(w["y"].sum(), 1))
    return {"baseline": base, "peak_ratio": peak, "recovery_days": rec, "excess_error_pct": 100 * excess}


def event_table(results: dict, events: list[dict], **kw) -> pd.DataFrame:
    rows = []
    for ev in events:
        for name, res in results.items():
            rows.append({"event": ev["name"], "policy": name, **event_impact(res, ev, **kw)})
    return pd.DataFrame(rows)


def response_delay(res, event: dict, max_days: int = 90) -> float:
    """Days from the event start to the first retrain that happened after it (NaN if none)."""
    r = res.retrains.iloc[1:]
    start = pd.Timestamp(event["start"])
    after = r[(r["trained_through"] >= start) & (r["trained_through"] < start + pd.Timedelta(days=max_days))]
    return float((after["trained_through"].min() - start).days) if len(after) else np.nan


# ----------------------------------------------------------------------------- alarms
def alarm_episodes(signals: pd.DataFrame, thr: dict, persist: int = 3, release: int = 14) -> pd.DataFrame:
    """Every alarm episode in a signal table: which signal, which drift family, which day."""
    rows = []
    days = signals["day"].to_numpy()
    for sig in ("ks_weather", "psi_borough", "ks_label"):
        for i in episode_starts(signals[sig].to_numpy(), thr[sig], persist, release):
            extra = signals["ks_label_cat"].iloc[i] if sig == "ks_label" else ""
            rows.append({"day": pd.Timestamp(days[i]), "signal": sig, "family": FAMILY[sig], "category": extra})
    for i in episode_starts(signals["wape_ratio"].to_numpy(), thr["wape_ratio"], 2, release):
        rows.append({"day": pd.Timestamp(days[i]), "signal": "wape_ratio", "family": "concept", "category": ""})
    for sig in ("adwin_up", "ph_up"):
        for i in event_days(signals[sig].to_numpy()):
            rows.append({"day": pd.Timestamp(days[i]), "signal": sig, "family": "concept", "category": ""})
    cols = ["day", "signal", "family", "category"]
    return pd.DataFrame(rows, columns=cols).sort_values("day").reset_index(drop=True)


def classify_alarms(alarms: pd.DataFrame, near: int = 14, after: int = 28) -> pd.DataFrame:
    """Label each alarm with a drift type, using the rule:
         error alarm + label/input alarm nearby   -> that shift, and it hurts accuracy
         error alarm alone                        -> concept drift (the relationship changed)
         label or input alarm followed by an error alarm -> hurts accuracy
         label or input alarm alone               -> shift, but no accuracy loss (harmless so far)
    """
    if alarms.empty:
        return alarms.assign(drift_type=[])
    out = []
    err_days = alarms.loc[alarms["family"] == "concept", "day"].to_numpy()
    for _, a in alarms.iterrows():
        t = a["day"]
        near_fam = lambda fam: ((alarms["family"] == fam) &
                                ((alarms["day"] - t).abs() <= pd.Timedelta(days=near))).any()
        err_after = ((err_days >= np.datetime64(t)) & (err_days <= np.datetime64(t + pd.Timedelta(days=after)))).any()
        if a["family"] == "concept":
            if near_fam("label"):
                typ = "label shift (hurts accuracy)"
            elif near_fam("covariate"):
                typ = "covariate shift (hurts accuracy)"
            else:
                typ = "concept drift (error up, inputs and target quiet)"
        elif a["family"] == "label":
            typ = "label shift (hurts accuracy)" if err_after else "label shift (no accuracy loss yet)"
        else:
            typ = "covariate shift (hurts accuracy)" if err_after else "covariate shift (harmless so far)"
        out.append(typ)
    return alarms.assign(drift_type=out)


def match_events(alarms: pd.DataFrame, events: list[dict], window: int = 60) -> pd.DataFrame:
    """Add the event each alarm belongs to (alarm within `window` days after the start), else 'unmatched'."""
    names = []
    for _, a in alarms.iterrows():
        hit = "unmatched"
        for ev in events:
            s = pd.Timestamp(ev["start"])
            if s <= a["day"] <= s + pd.Timedelta(days=window):
                if a["signal"] == "ks_label" and ev.get("category") and a["category"] != ev["category"]:
                    continue
                hit = ev["name"]
                break
        names.append(hit)
    return alarms.assign(event=names)


def detection_table(alarms: pd.DataFrame, events: list[dict], window: int = 60) -> pd.DataFrame:
    """Detection delay (days from event start to the first alarm) per event and signal."""
    rows = []
    for ev in events:
        s = pd.Timestamp(ev["start"])
        row = {"event": ev["name"], "start": s.date(), "family": ev.get("family", "")}
        for sig in ("ks_weather", "psi_borough", "ks_label", "wape_ratio", "adwin_up", "ph_up"):
            a = alarms[(alarms["signal"] == sig) & (alarms["day"] >= s) & (alarms["day"] <= s + pd.Timedelta(days=window))]
            if sig == "ks_label" and ev.get("category"):
                a = a[a["category"] == ev["category"]]
            row[sig] = float((a["day"].min() - s).days) if len(a) else np.nan
        rows.append(row)
    return pd.DataFrame(rows).set_index("event")


def false_alarm_table(alarms: pd.DataFrame, events: list[dict], window: int = 60) -> pd.DataFrame:
    """Alarms per signal that do not belong to any listed event. These are 'unmatched', not
    necessarily false: the data has real events nobody listed. Report them as such."""
    m = match_events(alarms, events, window)
    return (m.assign(unmatched=m["event"] == "unmatched").groupby("signal")
              .agg(alarms=("day", "size"), unmatched=("unmatched", "sum")))