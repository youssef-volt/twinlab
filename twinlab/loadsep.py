"""Does the current say how heavy the part is, and does that separate load from friction?

The README has carried this question since the margin table: bearing friction and payload overload
are named correctly but separated by 0.009 on the median held-out run, because both raise
``resid_j1`` and their six-feature profiles point almost the same way. The feature that would
separate them was named there and never computed: *current at steady speed against current during
acceleration*. This module computes it, as a two-parameter fit rather than a seventh z-score.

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

from . import bench, detect, model as m, twin as tw

DT: float = 1.0 / tw.SENSOR_HZ
#: samples in the moving average applied to the differentiated encoder, 9 samples = 90 ms
SMOOTH: int = 9


def _smooth(x: np.ndarray, k: int = SMOOTH) -> np.ndarray:
    """Moving average along time, edge-padded so the ends do not taper to zero."""
    if k <= 1:
        return x
    pad = k // 2
    padded = np.pad(x, ((pad, pad), (0, 0)), mode="edge")
    ker = np.ones(k) / k
    return np.stack([np.convolve(padded[:, i], ker, mode="valid") for i in range(x.shape[1])],
                    axis=1)


def derivatives(frames: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Joint position, speed and acceleration from the encoder stream.

    The telemetry carries position only - a real cell's drive reports speed, but this probe stays
    inside the published frame contract, so speed is differentiated from the same samples the
    dashboard draws. Two moving averages keep the 0.2 mrad encoder noise from dominating the second
    difference: a raw 100 Hz second difference of that noise is about 4 rad/s^2, larger than the
    motion.
    """
    q = np.array([f["q"] for f in frames], dtype=float)
    qd = _smooth(np.gradient(q, DT, axis=0))
    qdd = _smooth(np.gradient(qd, DT, axis=0))
    return q, qd, qdd


def regressors(q: np.ndarray, qd: np.ndarray, qdd: np.ndarray,
               payload: float = tw.PART_MASS, step: float = 1.0e-2) -> tuple[np.ndarray, np.ndarray]:
    """The two columns of the fit, per joint: per kilogram of part, and per unit of bearing scale."""
    r_mass = ((m.joint_torque(q, qd, qdd, payload=payload + step)
               - m.joint_torque(q, qd, qdd, payload=payload)) / step)
    r_fric = m.friction(qd, 1.0) - m.friction(qd, 0.0)
    return r_mass, r_fric


def estimate(frames: list[dict], start_s: float, payload: float = tw.PART_MASS) -> dict[str, Any]:
    """Fit the residual current for a part-mass error and a bearing-scale error, in one pass.

    Frames before ``start_s`` are dropped, as is every frame with no part in the gripper: the
    payload regressor is zero there and a frame with nothing to weigh only adds noise to the
    friction column.
    """
    q, qd, qdd = derivatives(frames)
    rows: list[list[float]] = []
    rhs: list[float] = []
    for k, f in enumerate(frames):
        if f["t"] < start_s or not f["holding"]:
            continue
        r_mass, r_fric = regressors(q[k], qd[k], qdd[k], payload=payload)
        d_tau = (np.array(f["i"], dtype=float) - np.array(f["i_model"], dtype=float)) * m.KT
        for j in (0, 1):
            rows.append([float(r_mass[j]), float(r_fric[j])])
            rhs.append(float(d_tau[j]))
    if not rows:
        return {"dm_kg": None, "d_friction": None, "rms_nm": None, "samples": 0, "cond": None}
    a = np.array(rows)
    y = np.array(rhs)
    sol, *_ = np.linalg.lstsq(a, y, rcond=None)
    resid = y - a @ sol
    sv = np.linalg.svd(a, compute_uv=False)
    return {"dm_kg": float(sol[0]), "d_friction": float(sol[1]),
            "rms_nm": float(np.sqrt(np.mean(resid ** 2))), "samples": int(len(y)),
            "cond": float(sv[0] / sv[-1]) if sv[-1] > 0 else None}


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

SEVENTH: str = "payload_kg"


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


def seventh_baseline(rep: dict[str, Any], baseline: detect.Baseline) -> detect.Baseline:
    """A baseline for the seventh feature, from the healthy runs and nothing else."""
    values = [h["dm_kg"] for h in rep["healthy"]]
    std = max(float(np.std(values)), 5.0e-4)
    mean = dict(baseline.mean)
    sd = dict(baseline.std)
    mean[SEVENTH] = float(np.mean(values))
    sd[SEVENTH] = std
    return detect.Baseline(mean=mean, std=sd, threshold=baseline.threshold,
                           persist_frames=baseline.persist_frames)
