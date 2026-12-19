"""Fault isolation: from "not healthy" to a named fault family.

Detection answers whether the cell is behaving. Isolation answers which fault it is, and it is a
separate question with its own score: a detector that fires on everything can still be useless at
naming the cause.

The classifier is deliberately the simplest one that can work: a cosine match against a per-class
feature profile in the standardised space the detector already uses. Every training run contributes
the mean z of each feature over the two seconds after the fault; the class profile is the mean of
those, normalised. A new run is assigned to the class whose profile it points along most closely,
and a run whose z vector is too short to point anywhere is reported as unnamed rather than guessed.

Cosine rather than distance, because the severity spread inside a family is large: mild and severe
bearing friction differ mostly in magnitude, and a distance rule ends up placing every class
centroid somewhere no individual run sits.
"""
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import currentfit, detect

#: the seventh feature: the current's fit for part mass, which is what separates a heavy part from a
#: tight bearing. It is not in ``detect.FEATURES``, so it never raises an alarm and the detector's
#: threshold is untouched; the classifier reads it and the detector does not.
LOAD_FEATURE: str = currentfit.NAME

#: the features the shipped classifier is trained and scored on
SHIPPED: tuple[str, ...] = detect.FEATURES + (LOAD_FEATURE,)


@dataclass
class Centroids:
    """Class centroids in standardised feature space."""

    classes: list[str]
    centres: np.ndarray          # (n_classes, n_features), unit length, in z space
    base: detect.Baseline

    min_norm: float = 0.5
    #: the features the profiles are built on. The shipped classifier uses ``SHIPPED`` - the six the
    #: detector alarms on plus the mass estimate; passing ``detect.FEATURES`` reproduces the
    #: six-feature classifier this repository shipped before, which is what the README's before
    #: column is.
    features: tuple[str, ...] = SHIPPED

    def predict(self, vector: dict[str, float]) -> str:
        """Name the fault for one run's feature means, or ``unnamed`` when there is no shape."""
        x = np.array([self.base.z(n, vector[n]) for n in self.features], dtype=float)
        norm = float(np.linalg.norm(x))
        if norm < self.min_norm:
            return "unnamed"
        return self.classes[int(np.argmax(self.centres @ x / norm))]


def train(vectors: list[dict[str, Any]], base: detect.Baseline,
          features: tuple[str, ...] = SHIPPED) -> Centroids:
    """Fit centroids on labelled runs. ``vectors`` carry a ``family`` and a ``mean`` per feature."""
    classes = sorted({v["family"] for v in vectors})
    rows = []
    for name in classes:
        members = [v for v in vectors if v["family"] == name]
        z = np.array([[base.z(n, m["mean"][n]) for n in features] for m in members])
        profile = z.mean(axis=0)
        rows.append(profile / (np.linalg.norm(profile) or 1.0))
    return Centroids(classes=classes, centres=np.array(rows), base=base, features=features)


def confusion(vectors: list[dict[str, Any]], base: detect.Baseline,
              train_seeds: int = 10,
              features: tuple[str, ...] = SHIPPED) -> dict[str, Any]:
    """Train on the first ``train_seeds`` seeds of each class, score on the rest."""
    by_class: dict[str, list[dict[str, Any]]] = {}
    for v in vectors:
        by_class.setdefault(v["family"], []).append(v)
    train_set, test_set = [], []
    for name, members in by_class.items():
        members = sorted(members, key=lambda m: m["seed"])
        train_set.extend(members[:train_seeds])
        test_set.extend(members[train_seeds:])
    model = train(train_set, base, features)
    labels = model.classes + ["unnamed"]
    matrix = {a: {b: 0 for b in labels} for a in model.classes}
    for v in test_set:
        matrix[v["family"]][model.predict(v["mean"])] += 1
    per_class = {}
    for name in model.classes:
        total = sum(matrix[name].values())
        hit = matrix[name][name]
        per_class[name] = {"n": total, "correct": hit, "recall": hit / total if total else None}
    correct = sum(v["correct"] for v in per_class.values())
    total = sum(v["n"] for v in per_class.values())
    return {"classes": labels, "matrix": matrix, "per_class": per_class,
            "accuracy": correct / total if total else None,
            "train_seeds_per_class": train_seeds, "test_runs": total}


def to_markdown(rep: dict[str, Any]) -> str:
    classes = rep["classes"]
    head = "| true \\ predicted | " + " | ".join(classes) + " |"
    lines = [head, "|" + " --- |" * (len(classes) + 1)]
    for a in classes:
        cells = [str(rep["matrix"].get(a, {}).get(b, 0)) for b in classes]
        lines.append("| %s | %s |" % (a, " | ".join(cells)))
    lines.append("")
    lines.append("Accuracy %.0f%% on %d held-out runs (%d training seeds per class)."
                 % (100 * rep["accuracy"], rep["test_runs"], rep["train_seeds_per_class"]))
    return "\n".join(lines)

def margins(vectors: list[dict[str, Any]], base: detect.Baseline, train_seeds: int = 10,
            features: tuple[str, ...] = SHIPPED) -> dict[str, Any]:
    """How close each held-out call was: the gap between the best and the second class.

    Accuracy on its own says nothing about how much room there was. A cosine classifier that is
    right by 0.002 on one run and by 0.4 on the next is a different instrument from one that is
    always right by 0.4, and the confusion matrix cannot tell them apart. This reports the gap
    between the top two classes for every held-out run, the median, and the closest call.
    """
    by_class: dict[str, list[dict[str, Any]]] = {}
    for v in vectors:
        by_class.setdefault(v["family"], []).append(v)
    train_set, test_set = [], []
    for name, members in by_class.items():
        members = sorted(members, key=lambda m: m["seed"])
        train_set.extend(members[:train_seeds])
        test_set.extend(members[train_seeds:])
    model = train(train_set, base, features)
    rows = []
    for v in test_set:
        x = np.array([base.z(n, v["mean"][n]) for n in features], dtype=float)
        norm = float(np.linalg.norm(x))
        if norm < model.min_norm:
            continue
        cos = model.centres @ x / norm
        order = np.argsort(cos)[::-1]
        rows.append({
            "family": v["family"], "severity": v.get("severity"), "seed": v["seed"],
            "predicted": model.classes[int(order[0])],
            "best": float(cos[order[0]]), "second": float(cos[order[1]]),
            "runner_up": model.classes[int(order[1])],
            "margin": float(cos[order[0]] - cos[order[1]]),
        })
    gaps = np.array([r["margin"] for r in rows])
    closest = min(rows, key=lambda r: r["margin"]) if rows else None
    per_class = {}
    for name in sorted(by_class):
        mine = [r["margin"] for r in rows if r["family"] == name]
        if mine:
            per_class[name] = {"n": len(mine), "median_margin": float(np.median(mine)),
                               "min_margin": float(np.min(mine))}
    return {"runs": len(rows), "median_margin": float(np.median(gaps)) if rows else None,
            "min_margin": float(gaps.min()) if rows else None,
            "closest": closest, "per_class": per_class,
            "train_seeds_per_class": train_seeds}
