"""The workcell: geometry, the two-link arm, and the physics the twin integrates.

The cell is a vertical-plane arm over a short conveyor. Parts arrive from the left along the
belt, the arm picks one at the pick window, carries it to a bin on the right and drops it in.
Two revolute joints, gravity in the plane, friction in the joints: everything the diagnostics
panel later has to distinguish from a fault is here, in one place.

Every number is a plausible value for a small cell, not a measured machine. The README says so
and the tests are written against the equations, not against a real workcell.
"""
import math

import numpy as np

G = 9.81

# geometry, m
L1 = 0.34          # shoulder to elbow
L2 = 0.30          # elbow to tool flange
LC1 = 0.17         # link 1 centre of mass, from the shoulder
LC2 = 0.15         # link 2 centre of mass, from the elbow
BASE_Z = 0.55      # shoulder axis height above the belt surface

# inertia and mass, kg and kg m^2 (assumed)
M1 = 1.10
M2 = 0.55
I1 = 0.013
I2 = 0.006
MOTOR_INERTIA = 4.0e-5     # reflected through the gearbox
GEAR = 60.0

# joint limits, rad, and the torque each motor can give at the joint, N*m
LIMITS = np.array([[-1.55, 1.20], [-2.30, 2.30]])
TAU_MAX = np.array([42.0, 22.0])

# friction: viscous N*m*s/rad and Coulomb N*m, both at the joint
VISCOUS = np.array([0.55, 0.22])
COULOMB = np.array([1.10, 0.55])

# torque constant of the motor, N*m/A, after the gearbox
KT = np.array([GEAR * 0.020, GEAR * 0.011])

# the cell layout on the belt: pick window and bin, world x, m
PICK_X = 0.28
BIN_X = -0.12
BELT_Z = 0.0
PART_HALF = 0.035

# trajectory: smoothstep between waypoints, with a per-phase duration, s
PHASE_S = 0.55
GRASP_S = 0.22
HOME = np.array([0.62, -1.05])


def fk(q):
    """Tool point in the arm plane: x forward, z up from the belt surface."""
    q1, q2 = float(q[0]), float(q[1])
    x = L1 * math.cos(q1) + L2 * math.cos(q1 + q2)
    z = BASE_Z + L1 * math.sin(q1) + L2 * math.sin(q1 + q2)
    return np.array([x, z])


def ik(point, elbow_up: bool = False):
    """Joint angles for a tool point in the arm plane, or None if it is out of reach.

    A planar two-link arm has two solutions for a reachable point. The requested elbow branch is
    tried first and the other one second, so a point that is reachable only with the elbow the
    other way still resolves instead of returning None.
    """
    x, z = float(point[0]), float(point[1]) - BASE_Z
    c2 = (x * x + z * z - L1 * L1 - L2 * L2) / (2 * L1 * L2)
    if c2 < -1.0 or c2 > 1.0:
        return None
    q2_abs = math.acos(c2)
    for sign in ((1.0 if elbow_up else -1.0), (-1.0 if elbow_up else 1.0)):
        q2 = sign * q2_abs
        q1 = math.atan2(z, x) - math.atan2(L2 * math.sin(q2), L1 + L2 * math.cos(q2))
        q = np.array([q1, q2])
        if np.all(q >= LIMITS[:, 0]) and np.all(q <= LIMITS[:, 1]):
            return q
    return None


def mass_matrix(q, payload=0.0):
    """2x2 mass matrix of the planar arm, payload treated as a point at the tool."""
    q2 = float(q[1])
    m2 = M2 + payload
    c2 = math.cos(q2)
    a = (M1 * LC1 ** 2 + I1 + m2 * (L1 * L1 + LC2 ** 2) + I2 + MOTOR_INERTIA)
    b = m2 * L1 * LC2 * c2 + I2 + MOTOR_INERTIA
    d = m2 * LC2 ** 2 + I2 + MOTOR_INERTIA
    return np.array([[a + 2.0 * b - (I2 + MOTOR_INERTIA), b],
                     [b, d]])


def coriolis(q, qd, payload=0.0):
    """C(q, qd) qd for the planar arm."""
    q2 = float(q[1])
    m2 = M2 + payload
    h = m2 * L1 * LC2 * math.sin(q2)
    qd1, qd2 = float(qd[0]), float(qd[1])
    return np.array([-h * (2.0 * qd1 * qd2 + qd2 * qd2), h * qd1 * qd1])


def gravity(q, payload=0.0):
    """Gravity torque on each joint, payload as a point mass at the tool."""
    q1, q2 = float(q[0]), float(q[1])
    m2 = M2 + payload
    tau1 = (G * ((M1 * LC1 + m2 * L1) * math.cos(q1) + m2 * LC2 * math.cos(q1 + q2)))
    tau2 = G * m2 * LC2 * math.cos(q1 + q2)
    return np.array([tau1, tau2])


def friction(qd, bearing=1.0, warm=1.0, stribeck=1.0, stribeck_rad_s=0.0, dwell=1.0):
    """Joint friction at this speed.

    `bearing` scales the Coulomb term, which is what wear does: a rougher surface adds the same
    torque at every speed above the Stribeck knee. `warm` scales the viscous term, which is what
    temperature does: thinner oil shears more easily, so the part of the friction that grows with
    speed falls while the Coulomb term stays where it was. The two changes have opposite signs.

    `stribeck` is the ratio of the friction at rest to the Coulomb level, which is what a greased
    contact has and a Coulomb model does not: the curve peaks at breakaway and decays to the Coulomb
    value with a speed constant of `stribeck_rad_s`. At `stribeck = 1.0` - the default, and what
    every number in this package was computed with - the factor is exactly 1 and the expression is
    the Coulomb model unchanged. The decay is a separate knob from the smoothing: ``tanh(qd / 0.02)``
    is how the sign is made continuous across zero, `stribeck_rad_s` is where the contact stops
    remembering it was standing still.

    `dwell` scales the Coulomb term by how long the joint has stood still, which is the one thing the
    Stribeck curve cannot say: it is a function of speed alone, so a joint that has rested for a
    second and one that has rested for a minute have the same breakaway torque. The caller supplies
    the level per joint, because only the caller has the history; at 1.0 - the default - the
    expression is the Coulomb model unchanged.
    """
    qd = np.asarray(qd, dtype=float)
    level = np.asarray(dwell, dtype=float)
    if stribeck == 1.0:
        return VISCOUS * warm * qd + COULOMB * bearing * level * np.tanh(qd / 0.02)
    decay = np.exp(-(qd / float(stribeck_rad_s)) ** 2) if stribeck_rad_s > 0.0 else np.zeros_like(qd)
    return (VISCOUS * warm * qd
            + COULOMB * bearing * level * (1.0 + (float(stribeck) - 1.0) * decay)
            * np.tanh(qd / 0.02))


def joint_torque(q, qd, qdd, payload=0.0, bearing=1.0, warm=1.0, stribeck=1.0,
                 stribeck_rad_s=0.0, dwell=1.0):
    """Torque the motor has to deliver at each joint."""
    return (mass_matrix(q, payload) @ np.asarray(qdd, dtype=float)
            + coriolis(q, qd, payload) + gravity(q, payload)
            + friction(qd, bearing, warm, stribeck, stribeck_rad_s, dwell))


def motor_current(tau):
    """Motor current for a joint torque, A. What the current sensor sees, before noise."""
    return np.asarray(tau, dtype=float) / KT


def smoothstep(s):
    s = min(max(float(s), 0.0), 1.0)
    return s * s * (3.0 - 2.0 * s)


def interp(q0, q1, s):
    return np.asarray(q0, dtype=float) + (np.asarray(q1, dtype=float) - np.asarray(q0, dtype=float)) * smoothstep(s)
