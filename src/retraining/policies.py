"""When should the model be retrained? The four trigger mechanisms, as small objects.

Every policy answers one question each day, after that day's labels are known:
    decide(state) -> a short reason string if we should retrain now, else None.

time        retrain every `days` days
volume      retrain when the amount of NEW labelled rows since the last retrain reaches `frac` of
            the rows the current model was trained on
performance retrain when recent WAPE is `ratio` times worse than before, for `persist` days in a row
drift       retrain when the chosen drift detector fires (covariate, label, concept, or any)
never       control: train once and never update

All policies wait at least `cooldown` days after a retrain, so one event cannot trigger many retrains.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class PolicyState:
    i: int
    day: object
    days_since_retrain: int
    rows_since_retrain: int
    rows_at_last_train: int
    n_retrains: int
    signals: dict = field(default_factory=dict)


class Policy:
    name = "policy"
    cooldown = 7

    def reset(self) -> None:
        """Called at the start of every replay (clears streak counters)."""

    def on_retrain(self) -> None:
        """Called right after a retrain."""

    def decide(self, s: PolicyState):
        raise NotImplementedError

    def check(self, s: PolicyState):
        reason = self.decide(s)          # always evaluate, so streak counters keep updating
        if s.days_since_retrain < self.cooldown:
            return None
        return reason


class NeverRetrain(Policy):
    name = "never"

    def decide(self, s):
        return None


class TimeBased(Policy):
    def __init__(self, days: int):
        self.days = int(days)
        self.name = f"time_{self.days}d"
        self.cooldown = min(7, self.days)

    def decide(self, s):
        return f"every {self.days} days" if s.days_since_retrain >= self.days else None


class VolumeBased(Policy):
    def __init__(self, frac: float, cooldown: int = 7):
        self.frac = float(frac)
        self.name = f"volume_{self.frac * 100:g}pct"
        self.cooldown = cooldown

    def decide(self, s):
        if s.rows_at_last_train <= 0:
            return None
        grown = s.rows_since_retrain / s.rows_at_last_train
        return f"labelled data +{grown:.1%}" if grown >= self.frac else None


class _Streak(Policy):
    """Condition must hold `persist` days in a row."""

    def __init__(self, persist: int):
        self.persist = int(persist)
        self.streak = 0

    def reset(self):
        self.streak = 0

    def on_retrain(self):
        self.streak = 0

    def _update(self, cond: bool) -> bool:
        self.streak = self.streak + 1 if cond else 0
        return self.streak >= self.persist


class PerformanceBased(_Streak):
    def __init__(self, ratio: float, persist: int = 2, cooldown: int = 7):
        super().__init__(persist)
        self.ratio, self.cooldown = float(ratio), cooldown
        self.name = f"perf_{self.ratio:g}x"

    def decide(self, s):
        r = s.signals.get("wape_ratio", np.nan)
        ok = self._update(bool(r == r and r > self.ratio))     # r == r is False for NaN
        return f"WAPE ratio {r:.2f} > {self.ratio:g}" if ok else None


class DriftBased(_Streak):
    """kind: 'covariate' | 'label' | 'concept' | 'any'. thresholds come from calibration."""

    def __init__(self, kind: str, thresholds: dict, persist: int = 3, cooldown: int = 7):
        super().__init__(persist)
        if kind not in ("covariate", "label", "concept", "any"):
            raise ValueError(kind)
        self.kind, self.thr, self.cooldown = kind, thresholds, cooldown
        self.name = f"drift_{kind}"

    def _flags(self, sig: dict) -> dict:
        def above(key):
            v = sig.get(key, np.nan)
            return bool(v == v and v > self.thr[key])
        return {
            "covariate": above("ks_weather") or above("psi_borough"),
            "label": above("ks_label"),
            "concept": bool(sig.get("adwin_up", 0) > 0 or sig.get("ph_up", 0) > 0),
        }

    def decide(self, s):
        f = self._flags(s.signals)
        # Covariate and label alarms must persist for `persist` days (their statistics are noisy).
        # Concept alarms (ADWIN / Page-Hinkley) are one-day events and count immediately.
        slow = [k for k in ("covariate", "label") if f[k] and self.kind in (k, "any")]
        persistent = self._update(bool(slow))
        hit = list(slow) if persistent else []
        if f["concept"] and self.kind in ("concept", "any"):
            hit.append("concept")
        return ("drift: " + "+".join(hit)) if hit else None


def default_policies(thresholds: dict, time_days=(7, 14, 28, 56), volume_fracs=(0.015, 0.03),
                     perf_ratios=(1.2, 1.35), persist: int = 3, cooldown: int = 7) -> list[Policy]:
    pols: list[Policy] = [NeverRetrain()]
    pols += [TimeBased(d) for d in time_days]
    pols += [VolumeBased(f, cooldown) for f in volume_fracs]
    pols += [PerformanceBased(r, 2, cooldown) for r in perf_ratios]
    pols += [DriftBased(k, thresholds, persist, cooldown) for k in ("covariate", "label", "concept", "any")]
    return pols