"""The telemetry interface: the one format the twin publishes and the dashboard consumes.

A frame is a plain dict inside Python, which is convenient for the twin and wasteful to ship to a
browser. :func:`pack` turns a run into column arrays with the phase as an index into a legend, which
is the format ``demo/index.html`` replays. ``docs/telemetry.md`` is the contract; the tests check
that a frame carries exactly these fields.
"""
import json
from typing import Any

PHASES: tuple[str, ...] = ("wait", "approach", "descend", "grasp", "lift", "transfer", "place",
                           "release", "return")

#: column order of the exported frames, documented in docs/telemetry.md
COLUMNS: tuple[str, ...] = ("t", "phase", "q1", "q2", "qc1", "qc2", "i1", "i2", "im1", "im2",
                            "vac", "belt", "part_x", "tool_x", "tool_z", "stat", "cycle_s",
                            "cycle_n", "holding")


def pack(frames: list[dict[str, Any]], stat: list[float] | None = None,
         downsample: int = 4) -> dict[str, Any]:
    """Column arrays for a run, downsampled to keep the page small. ``downsample=4`` is 25 Hz."""
    rows = []
    for k, f in enumerate(frames):
        if k % downsample:
            continue
        s = 0.0 if stat is None or k >= len(stat) else float(stat[k])
        rows.append([
            round(float(f["t"]), 3),
            PHASES.index(f["phase"]),
            round(float(f["q"][0]), 4), round(float(f["q"][1]), 4),
            round(float(f["q_cmd"][0]), 4), round(float(f["q_cmd"][1]), 4),
            round(float(f["i"][0]), 3), round(float(f["i"][1]), 3),
            round(float(f["i_model"][0]), 3), round(float(f["i_model"][1]), 3),
            round(float(f["vacuum_kpa"]), 2), round(float(f["belt_mps"]), 4),
            round(float(f["part_x"]), 4),
            round(float(f["tool"][0]), 4), round(float(f["tool"][1]), 4),
            round(s, 3), -1.0 if f["cycle_s"] is None else round(float(f["cycle_s"]), 3),
            int(f["cycle_n"]), 1 if f["holding"] else 0,
        ])
    return {"columns": list(COLUMNS), "phases": list(PHASES), "rows": rows}


def write(path: str, payload: dict[str, Any]) -> None:
    with open(path, "w") as fh:
        json.dump(payload, fh, separators=(",", ":"))


def load(path: str) -> dict[str, Any]:
    with open(path) as fh:
        return json.load(fh)
