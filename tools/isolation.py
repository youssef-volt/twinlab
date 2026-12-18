"""Rebuild results/isolation.json from the committed runs.

The confusion matrix is trained on the first ten seeds of each family and scored on the rest, using
the feature vectors already saved in results/detection.json, so this is a pass over saved data and
takes a moment. `python3 tools/make_figures.py` then redraws results/isolation.png from it.
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from twinlab import detect, isolate  # noqa: E402

RES = os.path.join(ROOT, "results")


def main() -> None:
    with open(os.path.join(RES, "detection.json")) as fh:
        doc = json.load(fh)
    payload = doc["baseline"]
    base = detect.Baseline(mean=payload["mean"], std=payload["std"],
                           threshold=payload["threshold"],
                           persist_frames=payload["persist_frames"])
    rep = isolate.confusion(doc["vectors"], base)
    with open(os.path.join(RES, "isolation.json"), "w") as fh:
        json.dump(rep, fh, indent=1)
    print(isolate.to_markdown(rep))


if __name__ == "__main__":
    main()
