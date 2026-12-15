"""The fault matrix: every detection number in the README comes from here.

Each case is a labelled fault injected at a known time into the same simulation the healthy runs
use. The detector is calibrated on healthy runs only, then scored on cases it has never seen: did
it fire, and how long after the fault started. The healthy false-alarm rate is measured on separate
seeds for the same reason.
"""
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from . import detect, twin as tw

DURATION_S: float = 30.0
FAULT_START_S: float = 10.0
CALIBRATION_SEEDS: tuple[int, ...] = tuple(range(1, 7))
HEALTHY_SEEDS: tuple[int, ...] = tuple(range(21, 29))
CASE_SEEDS: tuple[int, ...] = tuple(range(101, 104))


@dataclass(frozen=True)
class Case:
    """One labelled fault: a family, a severity label, and the parameters it sets."""

    family: str
    severity: str
    params: dict[str, float]

    def fault(self, start_s: float = FAULT_START_S) -> tw.Fault:
        return tw.Fault(name=f"{self.family}/{self.severity}", start_s=start_s, **self.params)


CASES: tuple[Case, ...] = (
    Case("bearing friction", "mild", {"bearing": 1.15}),
    Case("bearing friction", "moderate", {"bearing": 1.25}),
    Case("bearing friction", "severe", {"bearing": 1.50}),
    Case("belt slip", "mild", {"belt_scale": 0.96}),
    Case("belt slip", "moderate", {"belt_scale": 0.92}),
    Case("belt slip", "severe", {"belt_scale": 0.85}),
    Case("vacuum leak", "mild", {"vacuum_leak_kpa_s": 150.0}),
    Case("vacuum leak", "moderate", {"vacuum_leak_kpa_s": 300.0}),
    Case("vacuum leak", "severe", {"vacuum_leak_kpa_s": 900.0}),
    Case("payload overload", "mild", {"payload_scale": 1.10}),
    Case("payload overload", "moderate", {"payload_scale": 1.20}),
    Case("payload overload", "severe", {"payload_scale": 1.40}),
    Case("encoder bias", "mild", {"encoder_bias_rad": 0.001}),
    Case("encoder bias", "moderate", {"encoder_bias_rad": 0.002}),
    Case("encoder bias", "severe", {"encoder_bias_rad": 0.004}),
)


def _run(fault: tw.Fault | None, seed: int, duration_s: float = DURATION_S) -> list[dict]:
    return tw.Twin(fault=fault, sensors=tw.Sensors(seed=seed)).run(duration_s)


#: bearing severities for the one-joint probe: the same scale the two-joint family uses
ONE_JOINT_SEVERITIES: tuple[float, ...] = (1.15, 1.25, 1.50)


def one_joint_bearing(severities=ONE_JOINT_SEVERITIES, seeds=tuple(range(101, 106)),
                      duration_s: float = DURATION_S, start_s: float = FAULT_START_S,
                      results: str = "results", *, joint: int = 2) -> list[dict]:
    """A bearing fault on one selected joint, and which feature leads on it.

    The committed matrix has bearing friction on both joints, which raises resid_j1 and resid_j2
    together and so can never show which of them is the joint-2 one. This runs the same fault on one
    joint, using the per-joint form of `Fault.bearing`, and reports the peak z each residual reaches
    after the fault starts. It is a probe, not a matrix row: the committed cases are unchanged.
    """
    import json
    import os
    if joint not in (1, 2):
        raise ValueError("joint must be 1 or 2")
    with open(os.path.join(results, "baseline.json")) as fh:
        payload = json.load(fh)
    base = detect.Baseline(mean=payload["mean"], std=payload["std"],
                           threshold=payload["threshold"],
                           persist_frames=payload["persist_frames"])
    rows = []
    for sev in severities:
        peak = {n: [] for n in detect.FEATURES}
        for seed in seeds:
            fault = tw.Fault(name="bearing friction, joint %d only/%.2f" % (joint, sev),
                             start_s=start_s, bearing=(sev, 1.0) if joint == 1 else (1.0, sev))
            feats = detect.features(_run(fault, seed, duration_s))
            post = [f for f in feats if f["t"] >= start_s + 2.0] if "t" in feats[0] else feats[-40:]
            for n in detect.FEATURES:
                peak[n].append(max(base.z(n, f[n]) for f in post))
        row = {"severity": sev, "seeds": len(seeds)}
        for n in detect.FEATURES:
            row[n] = round(float(np.mean(peak[n])), 1)
        row["leads"] = max(detect.FEATURES, key=lambda n: row[n])
        rows.append(row)
    return rows


def run_matrix(duration_s: float = DURATION_S, start_s: float = FAULT_START_S,
               calibration_seeds: tuple[int, ...] = CALIBRATION_SEEDS,
               healthy_seeds: tuple[int, ...] = HEALTHY_SEEDS,
               case_seeds: tuple[int, ...] = CASE_SEEDS,
               cases: tuple[Case, ...] = CASES) -> dict[str, Any]:
    """Calibrate on healthy runs, then score every case on seeds the calibration never used."""
    calibration = [_run(None, s, duration_s) for s in calibration_seeds]
    base = detect.calibrate(calibration)

    healthy_alarms = 0
    for s in healthy_seeds:
        healthy_alarms += len(detect.alarm_times(detect.features(_run(None, s, duration_s)), base))
    healthy_minutes = len(healthy_seeds) * duration_s / 60.0

    results = []
    for case in cases:
        delays = []
        for s in case_seeds:
            feats = detect.features(_run(case.fault(start_s), s, duration_s))
            delays.append(detect.detect_delay(feats, base, start_s))
        caught = [d for d in delays if d is not None]
        results.append({
            "family": case.family, "severity": case.severity, "params": case.params,
            "seeds": len(delays), "detected": len(caught),
            "detection_rate": len(caught) / len(delays),
            "median_delay_s": float(np.median(caught)) if caught else None,
            "delays_s": delays,
        })
    return {
        "settings": {"duration_s": duration_s, "fault_start_s": start_s,
                     "persist_s": detect.PERSIST_S,
                     "calibration_seeds": list(calibration_seeds),
                     "healthy_seeds": list(healthy_seeds), "case_seeds": list(case_seeds)},
        "baseline": {"mean": base.mean, "std": base.std, "threshold": base.threshold},
        "healthy": {"runs": len(healthy_seeds), "minutes": healthy_minutes,
                    "alarms": healthy_alarms,
                    "false_alarms_per_min": healthy_alarms / healthy_minutes},
        "cases": results,
    }



#: belt scales the edge sweep uses: 4% to 6% slip in half-point steps
BELT_EDGE_SCALES: tuple[float, ...] = (0.96, 0.955, 0.95, 0.945, 0.94)


def belt_slip_edge(scales: tuple[float, ...] = BELT_EDGE_SCALES,
                   seeds: tuple[int, ...] = tuple(range(301, 311)),
                   duration_s: float = DURATION_S, start_s: float = FAULT_START_S,
                   results: str = "results") -> list[dict]:
    """Where belt slip stops being invisible, on seeds the committed matrix never used.

    The Limits section used to say "below about 4%", which is a memory of the mild case rather than a
    measurement. This walks the scale from 4% slip up in half-point steps and reports how many of ten
    fresh seeds are caught at each one, so the sentence can quote an edge instead of a feeling.
    """
    import json
    import os
    with open(os.path.join(results, "baseline.json")) as fh:
        payload = json.load(fh)
    base = detect.Baseline(mean=payload["mean"], std=payload["std"],
                           threshold=payload["threshold"],
                           persist_frames=payload["persist_frames"])
    rows = []
    for scale in scales:
        delays = []
        for s in seeds:
            feats = detect.features(_run(tw.Fault(name="belt slip edge", start_s=start_s,
                                                  belt_scale=scale), s, duration_s))
            delays.append(detect.detect_delay(feats, base, start_s))
        caught = [d for d in delays if d is not None]
        rows.append({"belt_scale": scale, "slip_pct": round(100.0 * (1.0 - scale), 1),
                     "seeds": len(seeds), "detected": len(caught),
                     "median_delay_s": float(np.median(caught)) if caught else None})
    return rows


def to_markdown(rep: dict[str, Any]) -> str:
    lines = ["| fault | severity | detected | median delay |", "| --- | --- | --- | --- |"]
    for c in rep["cases"]:
        delay = "-" if c["median_delay_s"] is None else "%.2f s" % c["median_delay_s"]
        lines.append("| %s | %s | %d/%d | %s |" % (
            c["family"], c["severity"], c["detected"], c["seeds"], delay))
    lines.append("")
    healthy = rep["healthy"]
    if "rows" in healthy:
        th = rep["baseline"]["threshold"]
        row = min(healthy["rows"], key=lambda r: abs(r["threshold"] - th))
        lines.append("Healthy control at the nearest measured threshold (%.2f; calibrated %.2f): "
                     "%d alarms in %.1f minutes of cell time (%.2f per minute)."
                     % (row["threshold"], th, row["alarms"], healthy["minutes"],
                        row["false_alarms_per_min"]))
    else:
        lines.append("Healthy control: %d alarms in %.1f minutes of cell time (%.2f per minute)."
                     % (healthy["alarms"], healthy["minutes"],
                        healthy["false_alarms_per_min"]))
    return "\n".join(lines)
