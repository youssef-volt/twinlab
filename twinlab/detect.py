"""Diagnostics: turn the telemetry stream into features, and the features into an alarm.

The twin knows what the cell should be doing, so the strongest signal is not the sensor itself but
the gap between the sensor and the twin: the current the model expects against the current the motor
draws. Four more features cover what the current cannot see: how far the joints lag their command,
how much vacuum the gripper fails to reach, whether the belt runs at the speed it was told to, and
how long the last cycle took.

Two design choices are forced by the plant, and both are measured rather than assumed:

* the raw signals are strongly non-stationary inside one cycle, so every feature is reduced to a
  window average longer than a cycle before it is compared with anything;
* a CUSUM on those windowed values accumulates the duty cycle and false-alarms on a healthy cell,
  so the detector is a persistence test instead: the windowed z has to stay above the threshold for
  ``PERSIST_S`` seconds.

The baseline is the run-to-run spread of healthy runs, not the within-run noise, and the threshold
is calibrated on healthy runs only. Every detection number in the README is measured on runs the
threshold never saw.
"""
from collections import deque
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

from . import twin as tw

FEATURES: tuple[str, ...] = ("resid_j1", "resid_j2", "track_err", "vacuum_gap", "belt_err",
                             "cycle_over")

#: smallest standard deviation each feature may have, in its own units
STD_FLOOR: dict[str, float] = {
    "resid_j1": 2.0e-3, "resid_j2": 2.0e-3, "track_err": 5.0e-4,
    "vacuum_gap": 0.5, "belt_err": 7.0e-4, "cycle_over": 2.0e-2,
}

#: how long the windowed z must stay above the threshold before the detector fires, s
PERSIST_S: float = 1.0
#: margin applied to the worst healthy run when the threshold is set
CALIBRATION_MARGIN: float = 1.5


@dataclass
class Baseline:
    """Healthy statistics for each feature and the alarm threshold they imply."""

    mean: dict[str, float] = field(default_factory=dict)
    std: dict[str, float] = field(default_factory=dict)
    threshold: float = 0.0
    persist_frames: int = int(PERSIST_S * tw.SENSOR_HZ)

    def z(self, name: str, value: float) -> float:
        s = self.std.get(name, 0.0)
        return 0.0 if s <= 0.0 else (value - self.mean[name]) / s


class FeatureExtractor:
    """Per-frame features, averaged over a window longer than one cell cycle."""

    WINDOW_S: float = 2.5

    def __init__(self) -> None:
        self._trk = 0.0
        self._raw: deque[dict[str, float]] = deque(maxlen=int(self.WINDOW_S * tw.SENSOR_HZ))
        self._vac: deque[float] = deque(maxlen=int(self.WINDOW_S * tw.SENSOR_HZ))
        self._cycle = 0.0
        self.cycle_baseline: float | None = None

    def update(self, frame: dict) -> dict[str, float]:
        err = np.subtract(frame["q"], frame["q_cmd"])
        self._trk = 0.8 * self._trk + 0.2 * float(np.mean(err ** 2))
        # the vacuum only exists during a grasp, and the pump ramp itself is not a fault
        if frame["phase"] == "grasp" and frame["phase_t"] >= 0.15:
            self._vac.append(max(0.0, frame["vacuum_kpa"] - tw.VACUUM_ON_KPA))
        if frame["cycle_s"] is not None:
            self._cycle = float(frame["cycle_s"])
        self._raw.append({
            "resid_j1": float(frame["resid_lp"][0]),
            "resid_j2": float(frame["resid_lp"][1]),
            "track_err": float(np.sqrt(self._trk)),
            # signed: the belt offset is stationary, so the noise has to average out before the
            # absolute value is taken. Rectifying first turns the sensor noise into a bias of
            # E|N(0, 4 mm/s)| = 3.2 mm/s that a real slip then has to climb over.
            "belt_err": float(frame["belt_mps"]) - float(frame["belt_cmd"]),
        })
        out = {name: float(np.mean([r[name] for r in self._raw])) for name in self._raw[0]}
        out["belt_err"] = abs(out["belt_err"])
        out["vacuum_gap"] = max(self._vac) if self._vac else 0.0
        out["cycle_over"] = (0.0 if self.cycle_baseline is None or self._cycle <= 0.0
                             else max(0.0, self._cycle - self.cycle_baseline))
        return out


def features(frames: Iterable[dict]) -> list[dict[str, float]]:
    """Feature vectors for a whole run, from one extractor so the smoothing stays continuous."""
    ex = FeatureExtractor()
    return [ex.update(f) for f in frames]


def _sustained(stat: list[float], persist: int) -> list[float]:
    """Running minimum over the last ``persist`` samples: what the detector compares with the
    threshold. A value above the threshold therefore means the statistic stayed there."""
    out: list[float] = []
    window: deque[float] = deque(maxlen=max(persist, 1))
    for v in stat:
        window.append(v)
        out.append(min(window) if len(window) == persist else 0.0)
    return out


def statistic(feats: list[dict[str, float]], base: Baseline) -> list[float]:
    """Largest one-sided z over the features, per frame, and its persistence-filtered version."""
    return _sustained([max(max(0.0, base.z(n, f[n])) for n in FEATURES) for f in feats],
                      base.persist_frames)


def dominant(feats: list[dict[str, float]], base: Baseline) -> list[str]:
    """The feature with the largest one-sided z at each frame.

    The detector takes the max over the features, so an alarm does not say which one raised it. That
    matters when deciding whether a feature earns its place: one that never wins an alarm is being
    carried by the others, and this is the record that shows it.
    """
    return [max(FEATURES, key=lambda n: max(0.0, base.z(n, f[n]))) for f in feats]


def dominant_feature(feats: list[dict[str, float]], base: Baseline,
                     start_s: float | None = None) -> dict:
    """Which feature is loudest at the first alarm, and how often each one wins over the run."""
    names = dominant(feats, base)
    stat = statistic(feats, base)
    wins = {n: 0 for n in FEATURES}
    for k, v in enumerate(stat):
        if v > base.threshold:
            wins[names[k]] += 1
    first = next((k for k, v in enumerate(stat) if v > base.threshold), None)
    counts: dict[str, int] = {}
    for n in names:
        counts[n] = counts.get(n, 0) + 1
    # how loud each feature ever got, on the persistence-filtered statistic it is judged on: a
    # feature that never wins an alarm may still have come close, and that is the difference between
    # a feature worth keeping and one that is dead weight
    peak = {}
    for n in FEATURES:
        series = _sustained([max(0.0, base.z(n, f[n])) for f in feats], base.persist_frames)
        peak[n] = max(series) if series else 0.0
    return {
        "peak_z": peak,
        "at_alarm": names[first] if first is not None else None,
        "at_alarm_s": (first / tw.SENSOR_HZ) if first is not None else None,
        "frames_won": wins,
        "frames_leading": counts,
        "alarmed": first is not None,
    }


def calibrate(healthy_runs: list[list[dict]], margin: float = CALIBRATION_MARGIN) -> Baseline:
    """Baseline statistics from run-to-run spread, and a threshold above every healthy run.

    ``healthy_runs`` must be healthy by construction: nothing here looks at a fault case.
    """
    base = Baseline()
    per_run = [features(r) for r in healthy_runs]
    for name in FEATURES:
        means = [float(np.mean([f[name] for f in fs])) for fs in per_run]
        base.mean[name] = float(np.mean(means))
        base.std[name] = max(float(np.std(means, ddof=1)) if len(means) > 1 else 0.0,
                             STD_FLOOR[name])
    worst = 0.0
    for fs in per_run:
        stat = statistic(fs, base)
        worst = max(worst, max(stat) if stat else 0.0)
    base.threshold = float(max(worst * margin, 3.0))
    return base


def alarm_times(feats: list[dict[str, float]], base: Baseline) -> list[float]:
    """Times at which the sustained statistic crosses the threshold."""
    return [k / tw.SENSOR_HZ for k, v in enumerate(statistic(feats, base)) if v > base.threshold]


def detect_delay(feats: list[dict[str, float]], base: Baseline, start_s: float) -> float | None:
    """Seconds from the fault start to the first alarm, or None if it was never caught."""
    for t in alarm_times(feats, base):
        if t >= start_s:
            return t - start_s
    return None


def false_alarm_upper(alarms: int, minutes: float, confidence: float = 0.95) -> float:
    """One-sided upper bound on the false-alarm rate, per minute, from a measured count.

    Zero observed alarms is not a zero rate. With no events in `minutes` of cell time, the
    one-sided `confidence` upper bound for a Poisson rate is -ln(1 - confidence) / minutes, which
    at 95% and thirty-six minutes is 0.08 per minute: the control rules out a noisy detector, not a
    rare one. For a positive count the bound uses the Wilson-Hilferty approximation to the chi-square
    quantile, which is within a few percent of the exact value for counts above about five.
    """
    import math
    if minutes <= 0:
        raise ValueError("minutes must be positive")
    if alarms < 0:
        raise ValueError("alarms must not be negative")
    if alarms == 0:
        return -math.log(1.0 - confidence) / minutes
    # chi-square quantile by Wilson-Hilferty, then the Poisson link: upper = chi2(2(k+1))/2
    df = 2.0 * (alarms + 1)
    z = _normal_quantile(confidence)
    chi2 = df * (1.0 - 2.0 / (9.0 * df) + z * math.sqrt(2.0 / (9.0 * df))) ** 3
    return 0.5 * chi2 / minutes


def _normal_quantile(p: float) -> float:
    """Inverse standard normal by bisection on erf, which is all this file needs."""
    import math
    if not 0.0 < p < 1.0:
        raise ValueError("p must be in (0, 1)")
    lo, hi = -10.0, 10.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if 0.5 * (1.0 + math.erf(mid / math.sqrt(2.0))) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)
