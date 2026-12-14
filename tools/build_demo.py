"""Build demo/index.html from the committed telemetry streams.

The page is one self-contained file: no server, no build step, no network calls. It replays the
recorded streams and draws the 3D cell, the currents and the diagnostic statistic from the same
frames, so the picture cannot drift away from the numbers.
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from twinlab import model as m, telemetry  # noqa: E402

TEMPLATE = os.path.join(ROOT, "tools", "dashboard_template.html")
OUT = os.path.join(ROOT, "demo", "index.html")


def main() -> None:
    healthy = telemetry.load(os.path.join(ROOT, "results", "telemetry_healthy.json"))
    fault = telemetry.load(os.path.join(ROOT, "results", "telemetry_bearing.json"))
    payload = {
        "healthy": healthy,
        "fault": fault,
        "meta": {
            "l1": m.L1, "l2": m.L2, "base_z": m.BASE_Z, "pick_x": m.PICK_X, "bin_x": m.BIN_X,
            "threshold": healthy["meta"]["threshold"], "persist_s": healthy["meta"]["persist_s"],
            "start_s": fault["meta"]["start_s"], "fault": fault["meta"]["fault"],
        },
    }
    payload["fault"]["meta"] = {**fault["meta"], "bin_x": m.BIN_X}
    with open(TEMPLATE) as fh:
        html = fh.read()
    html = html.replace("/*__DATA__*/", json.dumps(payload, separators=(",", ":")))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as fh:
        fh.write(html)
    print("wrote", OUT, os.path.getsize(OUT), "bytes")


if __name__ == "__main__":
    main()
