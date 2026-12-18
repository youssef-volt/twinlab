"""Hours of healthy cell time through the calibrated detector, cached per run.

The shipped healthy control is 72 runs of 30 s, thirty-six minutes of cell time, which bounds the
false-alarm rate at 0.08 per minute and nothing tighter. This runs the same cell for much longer per
run, with the calibration left exactly as it shipped, and reports what the detector did. Each run is
cached under results/partial/, so the sweep can be run a few seeds at a time and resumed.
"""
import argparse
import json

import numpy as np
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from twinlab import detect, twin as tw

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(HERE, "results")
CACHE = os.path.join(RES, "partial")

#: cell time per run, in seconds: fifteen minutes each
DURATION_S = 900.0
#: the seeds the shipped control used, so the long control is the same cell, not a new one
SEEDS = tuple(range(21, 29))


def shipped_baseline() -> "detect.Baseline":
    """The calibration the repository ships, rebuilt from results/baseline.json."""
    with open(os.path.join(RES, "baseline.json")) as fh:
        b = json.load(fh)
    return detect.Baseline(mean=b["mean"], std=b["std"], threshold=b["threshold"],
                           persist_frames=b["persist_frames"])


def run_one(seed: int, duration_s: float, base) -> list[float]:
    path = os.path.join(CACHE, "healthy_hours__%d_%d.json" % (seed, int(duration_s)))
    if os.path.exists(path):
        with open(path) as fh:
            return json.load(fh)
    os.makedirs(CACHE, exist_ok=True)
    twin = tw.Twin(sensors=tw.Sensors(seed=seed))
    feats = detect.features(twin.run(duration_s))
    alarms = detect.alarm_times(feats, base)
    with open(path, "w") as fh:
        json.dump(alarms, fh)
    return alarms


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    p.add_argument("--duration", type=float, default=DURATION_S)
    p.add_argument("--out", default=os.path.join(RES, "healthy_long.json"))
    p.add_argument("--drift-seed", type=int, default=None,
                   help="also report the sustained statistic in quarters of one run, to show "
                        "whether the long run is stationary")
    args = p.parse_args()

    base = shipped_baseline()
    alarms = {s: run_one(s, args.duration, base) for s in args.seeds}
    runs = {s: {"duration_s": args.duration, "alarms": len(v), "times_s": v[:20]}
            for s, v in alarms.items()}
    minutes = sum(r["duration_s"] for r in runs.values()) / 60.0
    total = sum(r["alarms"] for r in runs.values())
    bound = detect.false_alarm_upper(total, minutes)
    out = {
        "duration_s": args.duration,
        "seeds": sorted(runs),
        "runs": runs,
        "minutes": minutes,
        "hours": minutes / 60.0,
        "alarms": total,
        "measured_per_min": total / minutes,
        "upper_95_per_min": bound,
        "upper_95_period_min": (1.0 / bound) if bound > 0 else None,
        "threshold": base.threshold,
    }
    if args.drift_seed is not None:
        twin = tw.Twin(sensors=tw.Sensors(seed=args.drift_seed))
        feats = detect.features(twin.run(args.duration))
        stat = np.asarray(detect.statistic(feats, base), dtype=float)
        edges = [int(len(stat) * k / 4) for k in range(5)]
        out["drift"] = {"seed": args.drift_seed,
                        "quarter_mean": [float(stat[edges[k]:edges[k + 1]].mean()) for k in range(4)],
                        "quarter_max": [float(stat[edges[k]:edges[k + 1]].max()) for k in range(4)],
                        "threshold": base.threshold}
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=1)
    print("%d runs of %.0f s: %.0f minutes (%.1f h) of healthy cell time, %d alarms, %.4f per "
          "minute, 95%% upper bound %.4f per minute (one every %.1f minutes)"
          % (len(runs), args.duration, minutes, minutes / 60.0, total, out["measured_per_min"],
             bound, out["upper_95_period_min"]))


if __name__ == "__main__":
    main()
