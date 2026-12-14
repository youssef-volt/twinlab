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

from . import detect


@dataclass
class Centroids:
    """Class centroids in standardised feature space."""

    classes: list[str]
    centres: np.ndarray          # (n_classes, n_features), unit length, in z space
    base: detect.Baseline

    min_norm: float = 0.5

    def predict(self, vector: dict[str, float]) -> str:
        """Name the fault for one run's feature means, or ``unnamed`` when there is no shape."""
        x = np.array([self.base.z(n, vector[n]) for n in detect.FEATURES], dtype=float)
        norm = float(np.linalg.norm(x))
        if norm < self.min_norm:
            return "unnamed"
        return self.classes[int(np.argmax(self.centres @ x / norm))]


def train(vectors: list[dict[str, Any]], base: detect.Baseline) -> Centroids:
    """Fit centroids on labelled runs. ``vectors`` carry a ``family`` and a ``mean`` per feature."""
    classes = sorted({v["family"] for v in vectors})
    rows = []
    for name in classes:
        members = [v for v in vectors if v["family"] == name]
        z = np.array([[base.z(n, m["mean"][n]) for n in detect.FEATURES] for m in members])
        profile = z.mean(axis=0)
        rows.append(profile / (np.linalg.norm(profile) or 1.0))
    return Centroids(classes=classes, centres=np.array(rows), base=base)


def confusion(vectors: list[dict[str, Any]], base: detect.Baseline,
              train_seeds: int = 10) -> dict[str, Any]:
    """Train on the first ``train_seeds`` seeds of each class, score on the rest."""
    by_class: dict[str, list[dict[str, Any]]] = {}
    for v in vectors:
        by_class.setdefault(v["family"], []).append(v)
    train_set, test_set = [], []
    for name, members in by_class.items():
        members = sorted(members, key=lambda m: m["seed"])
        train_set.extend(members[:train_seeds])
        test_set.extend(members[train_seeds:])
    model = train(train_set, base)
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
