"""Rebuild the table for a torque constant that is wrong by a common factor, from saved runs.

`python3 tools/scale_error.py` prints the markdown the README carries; nothing is re-simulated, so
this is a pass over results/detection.json and takes a moment. What it measures is the claim the
Limits make in prose: the separation between a heavy part and a tight bearing survives a common
scale error, and the kilograms do not.
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from twinlab import detect, loadsep  # noqa: E402

RES = os.path.join(ROOT, "results")


def main() -> None:
    with open(os.path.join(RES, "detection.json")) as fh:
        doc = json.load(fh)
    payload = doc["baseline"]
    base = detect.Baseline(mean=payload["mean"], std=payload["std"],
                           threshold=payload["threshold"],
                           persist_frames=payload["persist_frames"])
    print(loadsep.scale_markdown(loadsep.scale_error(doc["vectors"], base)))


if __name__ == "__main__":
    main()
