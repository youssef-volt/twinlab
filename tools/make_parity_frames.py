"""Write the noiseless reference stream the JavaScript engine is checked against.

The page runs demo/engine.js, which is a second implementation of the same model. Two
implementations that are never compared drift apart, so this script records a deterministic run
(no sensor noise, so the only difference left is arithmetic) and tools/parity_check.js replays it in
node and reports the largest disagreement in every channel.

Regenerate after any change to twinlab/model.py, twinlab/twin.py or twinlab/detect.py.
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from twinlab import detect, telemetry, twin as tw  # noqa: E402

RES = os.path.join(ROOT, "results")
SECONDS = 8.0
FAULT_START = 4.0
FAULT = {"name": "bearing friction", "start_s": FAULT_START, "bearing": 1.25}


def main() -> None:
    with open(os.path.join(RES, "baseline.json")) as fh:
        payload = json.load(fh)
    base = detect.Baseline(mean=payload["mean"], std=payload["std"],
                           threshold=payload["threshold"],
                           persist_frames=payload["persist_frames"])
    quiet = tw.Sensors(seed=1, encoder_noise_rad=0.0, current_noise_a=0.0,
                       vacuum_noise_kpa=0.0, belt_noise_mps=0.0)
    frames = tw.Twin(fault=tw.Fault(**FAULT), sensors=quiet).run(SECONDS)
    stat = detect.statistic(detect.features(frames), base)
    rows = [[f["t"], telemetry.PHASES.index(f["phase"]),
             f["q"][0], f["q"][1], f["i"][0], f["i"][1], f["i_model"][0], f["i_model"][1],
             f["vacuum_kpa"], f["belt_mps"], f["part_x"], f["tool"][0], f["tool"][1],
             stat[k] if k < len(stat) else 0.0]
            for k, f in enumerate(frames)]
    out = {"seconds": SECONDS, "fault": FAULT, "fault_start_s": FAULT_START,
           "columns": ["t", "phase", "q1", "q2", "i1", "i2", "im1", "im2", "vac", "belt",
                       "part_x", "tool_x", "tool_z", "stat"],
           "baseline": payload, "rows": rows}
    path = os.path.join(RES, "parity_frames.json")
    with open(path, "w") as fh:
        json.dump(out, fh, separators=(",", ":"))
    print("wrote", path, os.path.getsize(path), "bytes,", len(rows), "frames")


if __name__ == "__main__":
    main()
