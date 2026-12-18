"""Where belt slip becomes visible: sweep the belt scale on seeds the matrix never used.

The detector is calibrated on eight healthy runs and never sees these seeds. Each scale is run on
its own and saved as it finishes, so the sweep can be done in chunks:

    python3 tools/belt_edge.py --scales 0.99,0.98     # run two scales now
    python3 tools/belt_edge.py --merge                # write results/belt_edge.json

A scale counts as caught only when every seed alarms, so the edge reported is the smallest slip
that is caught on all of them.
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from twinlab import detect, twin as tw  # noqa: E402

RES = os.path.join(ROOT, "results")
DURATION_S = 30.0
FAULT_START_S = 10.0
SEEDS = tuple(range(301, 311))
SCALES = (0.995, 0.99, 0.985, 0.98, 0.96)


def baseline() -> detect.Baseline:
    with open(os.path.join(RES, "baseline.json")) as fh:
        payload = json.load(fh)
    return detect.Baseline(mean=payload["mean"], std=payload["std"],
                           threshold=payload["threshold"],
                           persist_frames=payload["persist_frames"])


def run_scale(base: detect.Baseline, scale: float) -> dict:
    delays = []
    for seed in SEEDS:
        fault = tw.Fault(belt_scale=scale, start_s=FAULT_START_S)
        frames = tw.Twin(fault=fault, sensors=tw.Sensors(seed=seed)).run(DURATION_S)
        delay = detect.detect_delay(detect.features(frames), base, FAULT_START_S)
        if delay is not None:
            delays.append(delay)
    return {
        "belt_scale": scale,
        "slip_pct": round((1.0 - scale) * 100.0, 2),
        "seeds": len(SEEDS),
        "detected": len(delays),
        "median_delay_s": (round(float(np.median(delays)), 2) if delays else None),
    }


def merge() -> None:
    rows = []
    for scale in SCALES:
        path = os.path.join(RES, f"belt_edge_{scale:.4f}.json")
        if not os.path.exists(path):
            print(f"missing {os.path.basename(path)}")
            continue
        with open(path) as fh:
            rows.append(json.load(fh))
    rows.sort(key=lambda r: r["belt_scale"], reverse=True)
    doc = {"seeds": list(SEEDS), "scales": [r["belt_scale"] for r in rows], "rows": rows,
           "threshold": baseline().threshold}
    with open(os.path.join(RES, "belt_edge.json"), "w") as fh:
        json.dump(doc, fh, indent=1)
    for r in rows:
        print(f"{r['slip_pct']:5.2f}%  {r['detected']}/{r['seeds']}  {r['median_delay_s']}")
    caught = [r for r in rows if r["detected"] == r["seeds"]]
    if caught:
        edge = min(caught, key=lambda r: r["slip_pct"])
        print(f"edge: {edge['slip_pct']}% caught on all {edge['seeds']} seeds, "
              f"median delay {edge['median_delay_s']} s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scales", help="comma-separated belt scales to run now")
    ap.add_argument("--merge", action="store_true", help="merge the finished scales")
    args = ap.parse_args()
    if args.merge:
        merge()
        return
    scales = ([float(x) for x in args.scales.split(",")] if args.scales else list(SCALES))
    base = baseline()
    for scale in scales:
        row = run_scale(base, scale)
        path = os.path.join(RES, f"belt_edge_{scale:.4f}.json")
        with open(path, "w") as fh:
            json.dump(row, fh, indent=1)
        print(f"{row['slip_pct']:5.2f}%  {row['detected']}/{row['seeds']}  {row['median_delay_s']}")


if __name__ == "__main__":
    main()
