"""Does the current say how heavy the part is, and does that separate load from friction?

The README has carried this question since the margin table: bearing friction and payload overload
are named correctly but separated by 0.009 on the median held-out run, because both raise
``resid_j1`` and their six-feature profiles point almost the same way. The feature that would
separate them was named there and never computed: *current at steady speed against current during
acceleration*. This module measures it - a two-parameter fit over every holding frame of a run -
and that fit is now the isolator's seventh feature, computed in ``currentfit`` for the shipped
classifier and swept here for every case in the matrix.

The model is the one the twin already has. The current residual (measured minus the model run with
the nominal payload and nominal friction) is, to first order, two things:

    residual torque  =  d_mass * payload_regressor(q, qd, qdd)  +  d_friction * friction_regressor(qd)

The payload regressor is the derivative of the joint torque with respect to the part's mass - the
gravity and inertial torque one extra kilogram of part would add at this configuration and speed.
The friction regressor is the Coulomb term, ``COULOMB * tanh(qd / 0.02)``, which is what a bearing
fault scales. A payload error pushes the first; a bearing error pushes the second; over a cycle the
two regressors are nearly orthogonal, which is why one least-squares fit over the frames can report
both at once. ``cond`` in each result is the condition number of that fit, so the orthogonality is
measured rather than asserted.

What this is not: a validated mass sensor. The plant and the estimator are the same equations, so
the estimate is an upper bound in exactly the way the isolation matrix is - a real cell's friction
varies with temperature and position, its torque constant drifts, and neither is in this model.
The point of the probe is the *separation* between two faults, which survives a common scale error,
not the absolute kilograms.
"""
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import bench, currentfit, detect, twin as tw
#: the fit itself lives in ``currentfit``, because the shipped isolator reads it as a feature
from .currentfit import derivatives, estimate, regressors  # noqa: F401


@dataclass(frozen=True)
class Run:
    """One estimate, labelled the way the case matrix labels its runs."""

    family: str
    severity: str
    seed: int
    dm_kg: float
    d_friction: float
    rms_nm: float
    cond: float
    samples: int
    truth_dm_kg: float
    truth_d_friction: float
    mean: dict[str, float]

    def as_dict(self) -> dict[str, Any]:
        return {"family": self.family, "severity": self.severity, "seed": self.seed,
                "dm_kg": round(self.dm_kg, 5), "d_friction": round(self.d_friction, 4),
                "rms_nm": round(self.rms_nm, 4), "cond": round(self.cond, 1),
                "samples": self.samples, "truth_dm_kg": round(self.truth_dm_kg, 5),
                "truth_d_friction": round(self.truth_d_friction, 4),
                "mean": {k: round(v, 6) for k, v in self.mean.items()}}


def run_one(fault: tw.Fault, seed: int, duration_s: float = bench.DURATION_S,
            start_s: float = bench.FAULT_START_S) -> dict[str, Any]:
    frames = tw.Twin(fault=fault, sensors=tw.Sensors(seed=seed)).run(duration_s)
    return estimate(frames, start_s)


def feature_means(frames: list[dict], start_s: float = bench.FAULT_START_S) -> dict[str, float]:
    """The six shipped feature means, over the same window the committed matrix uses.

    ``tools/run_matrix.py`` averages from two seconds after the fault starts, which is where the
    detector's 2.5 s window has filled with faulted samples; this has to match it or the vectors
    here are not comparable with the ones the confusion matrix was trained on.
    """
    feats = detect.features(frames)
    post = [f for k, f in enumerate(feats) if k / tw.SENSOR_HZ >= start_s + 2.0]
    return {n: float(np.mean([f[n] for f in post])) for n in detect.FEATURES}


def _cached(path: str | None, key: str, build) -> Any:
    """One run's result, kept on disk so a sweep that outlasts one call can resume."""
    import json
    import os
    if path is None:
        return build()
    full = os.path.join(path, key + ".json")
    if os.path.exists(full):
        with open(full) as fh:
            return json.load(fh)
    value = build()
    os.makedirs(path, exist_ok=True)
    with open(full, "w") as fh:
        json.dump(value, fh)
    return value


def sweep(seeds: tuple[int, ...] = tuple(range(101, 121)),
          healthy_seeds: tuple[int, ...] = bench.HEALTHY_SEEDS,
          duration_s: float = bench.DURATION_S,
          start_s: float = bench.FAULT_START_S,
          cache: str | None = "/tmp/loadsep_partial") -> dict[str, Any]:
    """Every case in the matrix at every severity, plus the healthy noise floor, all estimated.

    The case seeds are the matrix's own, so a row here is the same run as a cell there. The healthy
    seeds are the shipped control's, and they are what the estimate reads on a cell with nothing
    wrong with it - the floor the fault rows have to clear.
    """
    def healthy_run(seed: int) -> dict[str, Any]:
        e = run_one(None, seed, duration_s, start_s)
        return {"seed": seed, **{k: e[k] for k in ("dm_kg", "d_friction", "rms_nm", "cond")}}

    healthy = [_cached(cache, "healthy__%d" % seed, lambda s=seed: healthy_run(s))
               for seed in healthy_seeds]
    cases = []
    for case in bench.CASES:
        truth = case.fault()
        truth_dm = tw.PART_MASS * (truth.payload_scale - 1.0)
        truth_db = truth.bearing - 1.0
        def case_run(seed: int, case=case, truth_dm=truth_dm, truth_db=truth_db) -> dict[str, Any]:
            frames = tw.Twin(fault=case.fault(start_s),
                             sensors=tw.Sensors(seed=seed)).run(duration_s)
            e = estimate(frames, start_s)
            return Run(case.family, case.severity, seed, e["dm_kg"], e["d_friction"],
                       e["rms_nm"], e["cond"], e["samples"], truth_dm, truth_db,
                       feature_means(frames, start_s)).as_dict()

        for seed in seeds:
            key = "case__%s__%s__%d" % (case.family.replace(" ", "_"), case.severity, seed)
            cases.append(_cached(cache, key, lambda s=seed: case_run(s)))
    return {"healthy": healthy, "cases": cases, "seeds": len(seeds),
            "duration_s": duration_s, "start_s": start_s}


# ---- what a torque constant that is wrong does to it ---------------------------------

#: the fit's two coefficients both divide by the scale; only the mass one is a classifier feature
SCALED: tuple[str, ...] = (currentfit.NAME,)

#: a cell whose torque constant is this many times the model's. 1.0 is the model itself.
SCALE_ERRORS: tuple[float, ...] = (0.8, 0.9, 1.0, 1.1, 1.2)


def scaled_to(vectors: list[dict[str, Any]], base, scale: float) -> tuple[list[dict[str, Any]], Any]:
    """The same runs, as a cell whose torque constant is ``scale`` times the model's.

    If the true constant is ``scale`` times the one in the model, the current a given torque needs is
    divided by it, so every residual is divided by ``scale`` and a linear fit reports both of its
    coefficients divided by ``scale``. The healthy baseline is divided the same way, because the
    noise it measures is the same current noise: that is what makes the z-scores - and therefore the
    cosine the classifier calls a margin - blind to the scale. Doing it here rather than by argument
    is the point: the table below is a measurement over the committed runs.
    """
    if scale <= 0.0:
        raise ValueError("a scale is positive")
    def down(x: float) -> float:
        return x / scale
    b = type(base)(mean={k: (down(v) if k in SCALED else v) for k, v in base.mean.items()},
                   std={k: (down(v) if k in SCALED else v) for k, v in base.std.items()},
                   threshold=base.threshold, persist_frames=base.persist_frames)
    vs = [{"family": v["family"], "severity": v.get("severity"), "seed": v["seed"],
           "mean": {k: (down(x) if k in SCALED else x) for k, x in v["mean"].items()}}
          for v in vectors]
    return vs, b


def scale_error(vectors: list[dict[str, Any]], base, scales: tuple[float, ...] = SCALE_ERRORS,
                train_seeds: int = 10) -> list[dict[str, Any]]:
    """The margin and the kilograms at each torque-constant error.

    The margin is what the README claims survives a common scale error; the kilograms are what it
    calls an upper bound. This measures both, and it also measures the claim directly rather than
    inferring it: ``z_shift`` is the largest change in the load feature's z-score over every run in
    the matrix, which is the quantity the classifier actually reads. Zero means blind.
    """
    from . import isolate
    ref_vs, ref_b = scaled_to(vectors, base, 1.0)
    rows = []
    for s in scales:
        vs, b = scaled_to(vectors, base, s)
        m = isolate.margins(vs, b, train_seeds=train_seeds)
        zs = []
        for v0, v1 in zip(ref_vs, vs):
            for name in SCALED:
                zs.append(abs(ref_b.z(name, v0["mean"][name]) - b.z(name, v1["mean"][name])))
        dms = [v["mean"][currentfit.NAME] for v in vs if v["family"] == "payload overload"]
        rows.append({"scale": s,
                     "dm_median": float(np.median(dms)),
                     "dm_max": float(np.max(dms)),
                     "margin_median": m["median_margin"],
                     "margin_min": m["min_margin"],
                     "z_shift": float(np.max(zs)) if zs else 0.0})
    return rows


def scale_markdown(rows: list[dict[str, Any]]) -> str:
    out = ["<!-- scale:start -->",
           "| torque constant | part mass, kg (median) | part mass, kg (worst) | median margin | closest call | largest z change |",
           "| ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in rows:
        out.append("| %.1fx | %.4f | %.4f | %.3f | %.3f | %.1e |" % (
            r["scale"], r["dm_median"], r["dm_max"], r["margin_median"], r["margin_min"],
            r["z_shift"]))
    out.append("<!-- scale:end -->")
    return "\n".join(out)


def _spread(values: list[float]) -> tuple[float, float, float]:
    return (float(np.median(values)), float(np.min(values)), float(np.max(values)))


def summary(rep: dict[str, Any]) -> list[dict[str, Any]]:
    """Median and range of the two estimates per case, beside what the case actually set."""
    rows = []
    for case in bench.CASES:
        mine = [c for c in rep["cases"]
                if c["family"] == case.family and c["severity"] == case.severity]
        dm = _spread([c["dm_kg"] for c in mine])
        db = _spread([c["d_friction"] for c in mine])
        rows.append({"family": case.family, "severity": case.severity, "runs": len(mine),
                     "dm_median": dm[0], "dm_min": dm[1], "dm_max": dm[2],
                     "db_median": db[0], "db_min": db[1], "db_max": db[2],
                     "truth_dm": mine[0]["truth_dm_kg"], "truth_db": mine[0]["truth_d_friction"],
                     "cond_median": float(np.median([c["cond"] for c in mine]))})
    return rows


def healthy_floor(rep: dict[str, Any]) -> dict[str, float]:
    dm = [h["dm_kg"] for h in rep["healthy"]]
    db = [h["d_friction"] for h in rep["healthy"]]
    return {"runs": len(dm), "dm_median": float(np.median(dm)),
            "dm_min": float(np.min(dm)), "dm_max": float(np.max(dm)),
            "db_median": float(np.median(db)),
            "db_min": float(np.min(db)), "db_max": float(np.max(db))}


def markdown(rep: dict[str, Any]) -> str:
    """The table that goes in the README, generated from the results file rather than typed."""
    rows = summary(rep)
    floor = healthy_floor(rep)
    lines = ["| fault | severity | part mass, kg | bearing scale |",
             "| --- | --- | --- | --- |"]
    for r in rows:
        lines.append("| %s | %s | %+.4f (%+.4f to %+.4f), set %+.4f | %+.3f (%+.3f to %+.3f), set %+.3f |"
                     % (r["family"], r["severity"], r["dm_median"], r["dm_min"], r["dm_max"],
                        r["truth_dm"], r["db_median"], r["db_min"], r["db_max"], r["truth_db"]))
    lines.append("")
    lines.append("Healthy cell, %d runs: part mass %+.4f kg (range %+.4f to %+.4f), "
                 "bearing scale %+.3f (range %+.3f to %+.3f)."
                 % (floor["runs"], floor["dm_median"], floor["dm_min"], floor["dm_max"],
                    floor["db_median"], floor["db_min"], floor["db_max"]))
    return "\n".join(lines)


# ---- does a seventh feature fix the margin? ------------------------------------

SEVENTH: str = currentfit.NAME


def vectors(rep: dict[str, Any]) -> list[dict[str, Any]]:
    """The six shipped feature means plus the mass estimate, per case run.

    Both come from one run of the twin, and the six are the numbers the committed matrix holds -
    the test suite compares a sample of them against ``results/cases_*.json`` - which is what makes
    the comparison with the shipped margin a comparison and not a second experiment.
    """
    out = []
    for c in rep["cases"]:
        mean = dict(c["mean"])
        mean[SEVENTH] = c["dm_kg"]
        out.append({"family": c["family"], "severity": c["severity"], "seed": c["seed"],
                    "mean": mean})
    return out
