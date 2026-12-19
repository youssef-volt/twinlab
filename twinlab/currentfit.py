"""The current residual, fitted for a part mass and a bearing scale.

The detector's six features are one-sided z-scores: each asks "is this bigger than a healthy cell's".
That is the right shape for an alarm and the wrong shape for telling two faults apart, because
bearing friction and payload overload both push the same joint residual and only differ in *which*
part of the torque they push. The fit below separates them:

    residual torque  =  d_mass * payload_regressor(q, qd, qdd)  +  d_friction * friction_regressor(qd)

The payload regressor is the derivative of the joint torque with respect to the part's mass - the
gravity and inertial torque one extra kilogram of part would add at that configuration and speed.
The friction regressor is the Coulomb term, ``COULOMB * tanh(qd / 0.02)``, which is what a bearing
fault scales. Over a cycle the two are nearly orthogonal, which is why one least-squares fit over the
frames can report both at once; ``cond`` in each result is the condition number, so the orthogonality
is measured rather than asserted.

This is the isolator's seventh feature. It is not in the detector's statistic: the alarm is still the
largest one-sided z over the six features, so nothing about when the detector fires depends on the
fit, and the threshold does not move. What changes is the direction a run points in, which is the
only thing the classifier reads.

What this is not: a validated mass sensor. The plant and the estimator are the same equations, so
the estimate is an upper bound in exactly the way the isolation matrix is - a real cell's friction
varies with temperature and position, its torque constant drifts, and neither is in this model. What
survives a common scale error is the *separation* between two faults, not the absolute kilograms.
"""
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import model as m, twin as tw

DT: float = 1.0 / tw.SENSOR_HZ
#: samples in the moving average applied to the differentiated encoder, 9 samples = 90 ms
SMOOTH: int = 9
#: the name the classifier knows this feature by
NAME: str = "payload_kg"
#: floor on its healthy standard deviation, kg - the same 0.5 g the sweep's baseline used
STD_FLOOR: float = 5.0e-4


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

    The telemetry carries position only - a real cell's drive reports speed, but this stays inside
    the published frame contract, so speed is differentiated from the same samples the dashboard
    draws. Two moving averages keep the 0.2 mrad encoder noise from dominating the second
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


@dataclass
class Stats:
    """Healthy mean and standard deviation of the estimate, which is what the classifier's z needs."""

    mean: float
    std: float


def healthy_stats(runs: list[list[dict]], start_s: float) -> Stats:
    """Run-to-run spread of the mass estimate on healthy runs, with the same floor the sweep used."""
    values = [estimate(frames, start_s)["dm_kg"] for frames in runs]
    std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    return Stats(mean=float(np.mean(values)), std=max(std, STD_FLOOR))
