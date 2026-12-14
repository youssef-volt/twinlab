"""Build demo/index.html: the twin, inlined, in one self-contained file.

No server, no build step, no network calls. The page embeds demo/engine.js, the JS port of the
model, the state machine and the detector, and runs the cell live from it. The two committed
telemetry streams are embedded only as a fallback for a browser that cannot construct the engine,
and the baseline the detector compares against comes from results/baseline.json.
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
    with open(os.path.join(ROOT, "results", "baseline.json")) as fh:
        baseline = json.load(fh)
    with open(os.path.join(ROOT, "demo", "engine.js")) as fh:
        engine = fh.read()
    payload = {
        "baseline": {"mean": baseline["mean"], "std": baseline["std"],
                     "threshold": baseline["threshold"],
                     "persist_frames": baseline["persist_frames"], "persist_s": 1.0},
        "noise": {"encoder": 2.0e-4, "current": 0.03, "vacuum": 0.4, "belt": 0.004},
        "faultStart": 10.0,
        "faults": {
            "healthy": {"label": "healthy", "fault": {}},
            "bearing": {"label": "bearing friction",
                        "fault": {"name": "bearing friction", "start_s": 10.0, "bearing": 1.25}},
            "belt": {"label": "belt slip",
                     "fault": {"name": "belt slip", "start_s": 10.0, "belt_scale": 0.92}},
            "vacuum": {"label": "vacuum leak",
                       "fault": {"name": "vacuum leak", "start_s": 10.0,
                                 "vacuum_leak_kpa_s": 300.0}},
            "payload": {"label": "payload overload",
                        "fault": {"name": "payload overload", "start_s": 10.0,
                                  "payload_scale": 1.2}},
        },
        "replay": {"healthy": healthy, "fault": fault},
    }
    with open(TEMPLATE) as fh:
        html = fh.read()
    html = html.replace("/*__DATA__*/", json.dumps(payload, separators=(",", ":")))
    html = html.replace("<script>\nconst DATA", "<script>\n" + engine + "\nconst DATA", 1)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as fh:
        fh.write(html)
    print("wrote", OUT, os.path.getsize(OUT), "bytes")


if __name__ == "__main__":
    main()
