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

from twinlab import bench, currentfit, detect, isolate, twin as tw  # noqa: E402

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
            cached = json.load(fh)
        # a baseline without the seventh feature's statistics cannot score the classifier this
        # repository ships, so it is rebuilt rather than trusted
        if isolate.LOAD_FEATURE in cached.get("std", {}):
            return cached
    runs = [tw.Twin(sensors=tw.Sensors(seed=s)).run(DURATION_S) for s in CALIBRATION_SEEDS]
    base = detect.calibrate(runs)
    stats = currentfit.healthy_stats(runs, FAULT_START_S)
    base.mean[isolate.LOAD_FEATURE] = stats.mean
    base.std[isolate.LOAD_FEATURE] = stats.std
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


def healthy_curve(base: detect.Baseline, max_runs: int | None = None) -> dict:
    path = os.path.join(RES, "healthy.json")
    if os.path.exists(path):
        with open(path) as fh:
            return json.load(fh)
    minutes = len(HEALTHY_SEEDS) * DURATION_S / 60.0
    # one pass over the healthy seeds, then every threshold is scored on the same features.
    # Each run is cached, so a control that outlasts one call can resume.
    os.makedirs(PARTIAL, exist_ok=True)
    todo = [s for s in HEALTHY_SEEDS
            if not os.path.exists(os.path.join(PARTIAL, "healthy__%d.json" % s))]
    if max_runs is not None:
        todo = todo[:max_runs]
    for seed in todo:
        feats = detect.features(tw.Twin(sensors=tw.Sensors(seed=seed)).run(DURATION_S))
        with open(os.path.join(PARTIAL, "healthy__%d.json" % seed), "w") as fh:
            json.dump(feats, fh)
    if any(not os.path.exists(os.path.join(PARTIAL, "healthy__%d.json" % s))
           for s in HEALTHY_SEEDS):
        raise SystemExit("healthy control not finished: %d runs still missing"
                         % sum(not os.path.exists(os.path.join(PARTIAL, "healthy__%d.json" % s))
                               for s in HEALTHY_SEEDS))
    runs = []
    for seed in HEALTHY_SEEDS:
        with open(os.path.join(PARTIAL, "healthy__%d.json" % seed)) as fh:
            runs.append(json.load(fh))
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


PARTIAL = os.path.join(RES, "partial")


def _seed_path(family: str, severity: str, seed: int) -> str:
    return os.path.join(PARTIAL, "%s__%s__%d.json"
                        % (family.replace(" ", "_"), severity, seed))


def run_one(base: detect.Baseline, family: str, severity: str, seed: int) -> dict:
    """One seed of one case, cached so a matrix that outlasts one call can resume."""
    path = _seed_path(family, severity, seed)
    if os.path.exists(path):
        with open(path) as fh:
            row = json.load(fh)
        # a row cached before the isolator had a seventh feature is missing it, so it is recomputed
        if isolate.LOAD_FEATURE in row.get("mean", {}):
            return row
    case = next(c for c in bench.CASES if c.family == family and c.severity == severity)
    frames = tw.Twin(fault=case.fault(FAULT_START_S),
                     sensors=tw.Sensors(seed=seed)).run(DURATION_S)
    feats = detect.features(frames)
    post = [f for k, f in enumerate(feats) if k / tw.SENSOR_HZ >= FAULT_START_S + 2.0]
    # the seventh entry is not a mean of anything: it is the current fit's answer for the whole
    # post-fault window. It lives in the same dict because that is the vector the classifier reads.
    mean = {n: float(np.mean([f[n] for f in post])) for n in detect.FEATURES}
    mean[isolate.LOAD_FEATURE] = currentfit.estimate(frames, FAULT_START_S)["dm_kg"]
    row = {"seed": seed,
           "delay": detect.detect_delay(feats, base, FAULT_START_S),
           "mean": mean,
           "max_z": {n: float(max(base.z(n, f[n]) for f in post)) for n in detect.FEATURES}}
    os.makedirs(PARTIAL, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(row, fh, indent=1)
    return row


def family_cases(family: str, base: detect.Baseline, max_seeds: int | None = None) -> dict:
    path = os.path.join(RES, "cases_%s.json" % family.replace(" ", "_"))
    if os.path.exists(path):
        with open(path) as fh:
            cached = json.load(fh)
        # a family file written before the isolator had a seventh feature carries vectors without
        # it, so it is rebuilt from the seed rows, which are invalidated the same way
        rows = [v for c in cached["cases"] for v in c.get("vectors", [])]
        if rows and all(isolate.LOAD_FEATURE in v.get("mean", {}) for v in rows):
            return cached
    cases = [c for c in bench.CASES if c.family == family]
    out = []
    for case in cases:
        delays, vectors = [], []
        missing = [s for s in CASE_SEEDS
                   if not os.path.exists(_seed_path(family, case.severity, s))]
        todo = missing if max_seeds is None else missing[:max_seeds]
        for seed in todo:
            run_one(base, family, case.severity, seed)
        rows = [run_one(base, family, case.severity, s) for s in CASE_SEEDS]
        for row in rows:
            delays.append(row["delay"])
            vectors.append({"seed": row["seed"], "mean": row["mean"], "max_z": row["max_z"]})
        if any(d is None for d in delays) and missing and max_seeds is not None:
            raise SystemExit("family %s not finished: %d seeds still missing"
                             % (family, len(missing) - len(todo)))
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
    p.add_argument("--max-seeds", type=int, default=None,
                   help="run at most this many missing seeds per case, then stop")
    p.add_argument("--max-runs", type=int, default=None,
                   help="run at most this many missing healthy runs, then stop")
    args = p.parse_args()
    base = baseline()
    if args.merge:
        healthy = healthy_curve(as_baseline(base))
        out = merge(base, healthy)
        print("merged %d cases, %d feature vectors" % (len(out["cases"]), len(out["vectors"])))
        return
    if args.family:
        payload = family_cases(args.family, as_baseline(base), args.max_seeds)
        print("family %s: %d cases done" % (args.family, len(payload["cases"])))
        return
    healthy = healthy_curve(as_baseline(base), args.max_runs)
    print("healthy curve done")
    out = merge(base, healthy)
    print("merged %d cases" % len(out["cases"]))


if __name__ == "__main__":
    main()
