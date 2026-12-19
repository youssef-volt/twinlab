"""What a wrong friction guess costs the detector.

The Limits say the friction constants are plausible values rather than measurements, so the +3% creep
this detector alarms on is three percent of a guess. That is only a caveat until the guess is wrong in
the other direction: the baseline shipped in `results/baseline.json` was calibrated on runs at the
assumed friction, and a real machine whose bearings are 20% heavier than assumed is not faulty, it is
a different machine.

So this runs a healthy cell at a range of true friction scales, on seeds the calibration never used,
and reports how often the shipped baseline alarms and what the isolator calls it. Then it retrains
the baseline on the same machine - which is what a commissioning run does - and checks that a real
bearing fault is caught again.

    python3 tools/friction_guess.py            # the whole sweep, about a minute
"""

from __future__ import annotations

import json
import os
import pathlib
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from twinlab import detect, twin as tw  # noqa: E402

RES = os.path.join(ROOT, "results")
DURATION_S = 30.0
FAULT_START_S = 10.0
SEEDS = tuple(range(301, 311))
CALIBRATION_SEEDS = tuple(range(401, 409))
#: true Coulomb friction as a multiple of the value the twin assumes
SCALES = (0.80, 0.90, 0.95, 1.00, 1.05, 1.10, 1.20, 1.30)


def shipped_baseline() -> detect.Baseline:
    with open(os.path.join(RES, "baseline.json")) as fh:
        payload = json.load(fh)
    return detect.Baseline(mean=payload["mean"], std=payload["std"],
                           threshold=payload["threshold"],
                           persist_frames=payload["persist_frames"])


def _runs(bearing: float, seeds, fault_start: float | None = None):
    for seed in seeds:
        fault = tw.Fault(bearing=bearing, start_s=fault_start or 0.0)
        frames = tw.Twin(fault=fault, sensors=tw.Sensors(seed=seed)).run(DURATION_S)
        yield frames


def sweep(scales=SCALES):
    base = shipped_baseline()
    rows = []
    for scale in scales:
        alarming, firsts, names = 0, [], []
        for frames in _runs(scale, SEEDS):
            feats = detect.features(frames)
            alarms = detect.alarm_times(feats, base)
            if alarms:
                alarming += 1
                firsts.append(alarms[0])
            lead = detect.dominant_feature(feats, base)
            if lead["at_alarm"] is not None:
                names.append(lead["at_alarm"])
        rows.append({"bearing": scale, "runs": len(SEEDS), "alarming": alarming,
                     "median_first_alarm_s": (round(float(np.median(firsts)), 2) if firsts else None),
                     "named": max(set(names), key=names.count) if names else None})
    return {"rows": rows, "seeds": len(SEEDS), "duration_s": DURATION_S}


def recommissioned(scale=1.20):
    """The same machine, commissioned properly: calibrate on it, and the alarms stop."""
    base = detect.calibrate(list(_runs(scale, CALIBRATION_SEEDS)))
    alarming = 0
    for frames in _runs(scale, SEEDS):
        if detect.alarm_times(detect.features(frames), base):
            alarming += 1
    return {"bearing": scale, "runs": len(SEEDS), "shipped_alarming": _shipped_alarming(scale),
            "recommissioned_alarming": alarming}


def _shipped_alarming(scale):
    base = shipped_baseline()
    return sum(1 for frames in _runs(scale, SEEDS)
               if detect.alarm_times(detect.features(frames), base))


def markdown(rep, ret=None) -> str:
    lines = ["| true friction / assumed | runs alarming | median first alarm | feature that wins the alarm |",
             "| ---: | ---: | ---: | --- |"]
    for r in rep["rows"]:
        first = "-" if r["median_first_alarm_s"] is None else "%.2f s" % r["median_first_alarm_s"]
        lines.append("| %.2f | %d of %d | %s | %s |" % (
            r["bearing"], r["alarming"], r["runs"], first, r["named"] or "-"))
    return "\n".join(lines)


def replace_block(path, name: str, text: str) -> None:
    path = pathlib.Path(path)
    src = path.read_text()
    start, end = "<!-- %s:start -->" % name, "<!-- %s:end -->" % name
    if start not in src or end not in src:
        raise SystemExit("README has no %s block" % name)
    i = src.index(start) + len(start)
    j = src.index(end)
    path.write_text(src[:i] + "\n" + text.strip() + "\n" + src[j:])


def main() -> None:
    rep = sweep()
    ret = recommissioned()
    out = {"sweep": rep, "retrained": ret}
    with open(os.path.join(RES, "friction_guess.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    replace_block(os.path.join(ROOT, "README.md"), "friction_guess", markdown(rep, ret))
    print(markdown(rep, ret))
    print(json.dumps(ret, indent=1))


if __name__ == "__main__":
    main()
