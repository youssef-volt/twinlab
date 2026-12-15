"""The detector as a tradeoff: detection delay against the false-alarm rate it costs.

One pass over the runs, one feature series each, then every threshold is scored on the same series.
A higher threshold means fewer false alarms and a longer wait, and the README quotes the point the
shipped detector sits at rather than a single number with no context.
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from twinlab import bench, detect, twin as tw  # noqa: E402

RES = os.path.join(ROOT, "results")
DURATION_S = 30.0
FAULT_START_S = 10.0
HEALTHY_SEEDS = tuple(range(41, 49))
CASE_SEEDS = tuple(range(201, 206))
THRESHOLDS = (2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 8.0)


def main() -> None:
    with open(os.path.join(RES, "baseline.json")) as fh:
        payload = json.load(fh)
    base = detect.Baseline(mean=payload["mean"], std=payload["std"],
                           threshold=payload["threshold"],
                           persist_frames=payload["persist_frames"])

    healthy = [detect.features(tw.Twin(sensors=tw.Sensors(seed=s)).run(DURATION_S))
               for s in HEALTHY_SEEDS]
    minutes = len(HEALTHY_SEEDS) * DURATION_S / 60.0

    series = []
    for case in bench.CASES:
        for seed in CASE_SEEDS:
            frames = tw.Twin(fault=case.fault(FAULT_START_S), sensors=tw.Sensors(seed=seed)).run(DURATION_S)
            series.append((case.family, case.severity, detect.features(frames)))

    rows = []
    for th in THRESHOLDS:
        probe = detect.Baseline(mean=base.mean, std=base.std, threshold=th,
                                persist_frames=base.persist_frames)
        alarms = sum(len(detect.alarm_times(f, probe)) for f in healthy)
        per_family: dict[str, list[float]] = {}
        caught = 0
        total = 0
        for family, severity, feats in series:
            delay = detect.detect_delay(feats, probe, FAULT_START_S)
            total += 1
            if delay is not None:
                caught += 1
                per_family.setdefault(family, []).append(delay)
        rows.append({
            "threshold": th,
            "false_alarms_per_min": alarms / minutes,
            # zero alarms in four minutes is not a zero rate: carry the one-sided bound with it
            "false_alarm_upper_per_min": detect.false_alarm_upper(alarms, minutes),
            "detection_rate": caught / total,
            "median_delay_s": float(np.median([d for v in per_family.values() for d in v]))
            if per_family else None,
            "per_family_median_s": {k: float(np.median(v)) for k, v in per_family.items()},
        })
    out = {"runs": {"healthy": len(HEALTHY_SEEDS), "cases": len(series),
                    "seeds_per_case": len(CASE_SEEDS), "minutes": minutes},
           "shipped_threshold": base.threshold, "rows": rows}
    with open(os.path.join(RES, "curve.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    for r in rows:
        print("th %.1f  far %.2f/min  caught %.0f%%  median %s"
              % (r["threshold"], r["false_alarms_per_min"], 100 * r["detection_rate"],
                 "-" if r["median_delay_s"] is None else "%.2f s" % r["median_delay_s"]))


if __name__ == "__main__":
    main()
