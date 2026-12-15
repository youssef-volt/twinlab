"""Run the labelled fault matrix in resumable chunks and write the results the README quotes.

Twenty seeds per case takes a few minutes of CPU, so this script saves each family as it finishes
and skips work it has already done. Everything it writes is reproducible: the twin and the detector
are deterministic given the seed.

    python3 tools/run_matrix.py            # runs whatever is missing, then merges
    python3 tools/run_matrix.py --merge    # merge only
"""
import argparse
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
CALIBRATION_SEEDS = tuple(range(1, 9))
# 48 healthy runs of 30 s: the control is the binding limit on what this tool can say about
# false alarms, so it is worth the extra minute of CPU rather than a bound that excludes
# only a rate this detector would never have anyway
HEALTHY_SEEDS = tuple(range(21, 93))
CASE_SEEDS = tuple(range(101, 121))
THRESHOLDS = (2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0)


def baseline() -> dict:
    path = os.path.join(RES, "baseline.json")
    if os.path.exists(path):
        with open(path) as fh:
            return json.load(fh)
    runs = [tw.Twin(sensors=tw.Sensors(seed=s)).run(DURATION_S) for s in CALIBRATION_SEEDS]
    base = detect.calibrate(runs)
    payload = {"mean": base.mean, "std": base.std, "threshold": base.threshold,
               "persist_frames": base.persist_frames,
               "calibration_seeds": list(CALIBRATION_SEEDS)}
    with open(path, "w") as fh:
        json.dump(payload, fh, indent=1)
    return payload


def as_baseline(payload: dict) -> detect.Baseline:
    return detect.Baseline(mean=payload["mean"], std=payload["std"],
                           threshold=payload["threshold"],
                           persist_frames=payload["persist_frames"])


def healthy_curve(base: detect.Baseline) -> dict:
    path = os.path.join(RES, "healthy.json")
    if os.path.exists(path):
        with open(path) as fh:
            return json.load(fh)
    minutes = len(HEALTHY_SEEDS) * DURATION_S / 60.0
    # one pass over the healthy seeds, then every threshold is scored on the same features
    runs = [detect.features(tw.Twin(sensors=tw.Sensors(seed=s)).run(DURATION_S))
            for s in HEALTHY_SEEDS]
    rows = []
    for th in THRESHOLDS:
        probe = detect.Baseline(mean=base.mean, std=base.std, threshold=th,
                                persist_frames=base.persist_frames)
        alarms = sum(len(detect.alarm_times(feats, probe)) for feats in runs)
        rows.append({"threshold": th, "alarms": alarms,
                     "false_alarms_per_min": alarms / minutes})
    payload = {"runs": len(HEALTHY_SEEDS), "minutes": minutes, "rows": rows}
    with open(path, "w") as fh:
        json.dump(payload, fh, indent=1)
    return payload


def family_cases(family: str, base: detect.Baseline) -> dict:
    path = os.path.join(RES, "cases_%s.json" % family.replace(" ", "_"))
    if os.path.exists(path):
        with open(path) as fh:
            return json.load(fh)
    cases = [c for c in bench.CASES if c.family == family]
    out = []
    for case in cases:
        delays, vectors = [], []
        for seed in CASE_SEEDS:
            frames = tw.Twin(fault=case.fault(FAULT_START_S),
                             sensors=tw.Sensors(seed=seed)).run(DURATION_S)
            feats = detect.features(frames)
            delays.append(detect.detect_delay(feats, base, FAULT_START_S))
            post = [f for k, f in enumerate(feats) if k / tw.SENSOR_HZ >= FAULT_START_S + 2.0]
            vectors.append({"seed": seed,
                            "mean": {n: float(np.mean([f[n] for f in post]))
                                     for n in detect.FEATURES},
                            "max_z": {n: float(max(base.z(n, f[n]) for f in post))
                                      for n in detect.FEATURES}})
        caught = [d for d in delays if d is not None]
        out.append({"family": case.family, "severity": case.severity,
                    "params": case.params, "seeds": len(delays), "detected": len(caught),
                    "detection_rate": len(caught) / len(delays),
                    "median_delay_s": float(np.median(caught)) if caught else None,
                    "delays_s": delays, "vectors": vectors})
    payload = {"family": family, "cases": out}
    with open(path, "w") as fh:
        json.dump(payload, fh, indent=1)
    return payload


def merge(base: dict, healthy: dict) -> dict:
    families = []
    for case in bench.CASES:
        if case.family not in families:
            families.append(case.family)
    cases, vectors = [], []
    for family in families:
        payload = family_cases(family, as_baseline(base))
        for c in payload["cases"]:
            cases.append({k: v for k, v in c.items() if k != "vectors"})
            for v in c["vectors"]:
                vectors.append({"family": c["family"], "severity": c["severity"], **v})
    out = {
        "settings": {"duration_s": DURATION_S, "fault_start_s": FAULT_START_S,
                     "persist_s": detect.PERSIST_S,
                     "calibration_seeds": list(CALIBRATION_SEEDS),
                     "healthy_seeds": list(HEALTHY_SEEDS),
                     "case_seeds": list(CASE_SEEDS)},
        "baseline": base,
        "healthy": healthy,
        "cases": cases,
        "vectors": vectors,
    }
    with open(os.path.join(RES, "detection.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    with open(os.path.join(RES, "detection.md"), "w") as fh:
        fh.write(bench.to_markdown(out) + "\n")
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--merge", action="store_true")
    p.add_argument("--family", default=None, help="run one family and stop")
    args = p.parse_args()
    base = baseline()
    if args.merge:
        healthy = healthy_curve(as_baseline(base))
        out = merge(base, healthy)
        print("merged %d cases, %d feature vectors" % (len(out["cases"]), len(out["vectors"])))
        return
    if args.family:
        payload = family_cases(args.family, as_baseline(base))
        print("family %s: %d cases done" % (args.family, len(payload["cases"])))
        return
    healthy = healthy_curve(as_baseline(base))
    print("healthy curve done")
    out = merge(base, healthy)
    print("merged %d cases" % len(out["cases"]))


if __name__ == "__main__":
    main()
