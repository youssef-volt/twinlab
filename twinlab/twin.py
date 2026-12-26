"""The twin: the workcell state machine, its sensors, and the telemetry it publishes.

One loop, one clock. The physics and the controller run at 1 kHz, the sensors and the telemetry
at 100 Hz. Everything the dashboard draws and everything the detector scores comes out of the
same frame stream, which is the point of a twin: the picture and the numbers cannot disagree
because they are the same objects.

The interface is :meth:`Twin.run`, which returns a list of frames. Each frame is a plain dict with
the fields documented in ``docs/telemetry.md``. A fault is a parameter set for the same code path,
so a labelled fault case and a healthy case cannot drift apart.
"""
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import model as m

DT: float = 1.0e-3

#: what counts as standing still for the dwell state, rad/s. It is the same speed the friction's own
#: smoothing turns over at, so the joint is "at rest" exactly while the Coulomb term is at its peak.
DWELL_SPEED: float = 0.02
SENSOR_HZ: float = 100.0
PART_MASS: float = 0.35
VACUUM_ON_KPA: float = -70.0
VACUUM_LOST_KPA: float = -45.0
BELT_SPEED: float = 0.22
PUMP_TAU_S: float = 0.04
BELT_SPAWN_S: float = 2.4
PART_START_X: float = -0.60
PART_GONE_X: float = m.PICK_X + 0.35


@dataclass(frozen=True)
class Fault:
    """A labelled fault case: which parameter changes, and from when.

    ``healthy`` is the same dataclass with every field at its nominal value, so a fault run and a
    healthy run differ only in these numbers.
    """

    name: str = "healthy"
    start_s: float = 0.0
    bearing: float = 1.0
    belt_scale: float = 1.0
    vacuum_leak_kpa_s: float = 0.0
    payload_scale: float = 1.0
    encoder_bias_rad: float = 0.0


@dataclass
class Sensors:
    """Measurement noise. Assumed values, stated in the README, not from any part."""

    seed: int = 0
    encoder_noise_rad: float = 2.0e-4
    current_noise_a: float = 0.03
    vacuum_noise_kpa: float = 0.4
    belt_noise_mps: float = 0.004
    rng: np.random.Generator = field(init=False)

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)


class Twin:
    """The cell. Construct it, then call :meth:`run` for a stream of telemetry frames."""

    def __init__(self, fault: Fault | None = None, sensors: Sensors | None = None,
                 belt_tau_s: float = 0.0, backlash_rad: float = 0.0,
                 backlash_start_s: float = 0.0, scan_s: float = 0.0,
                 drift_frac: float = 0.0, drift_ramp_s: float = 0.0,
                 drift_start_s: float = 0.0, motor_encoder: bool = False,
                 belt_backlash_rad: float = 0.0, motor_inertia_kgm2: float = 0.0,
                 belt_stiffness_nm_per_rad: float = 0.0,
                 belt_gap_plant_rad: float = 0.0, warm_viscous: float = 1.0,
                 part_mass_kg: float = PART_MASS, stribeck: float = 1.0,
                 stribeck_rad_s: float = 0.0, dwell: float = 1.0,
                 dwell_s: float = 0.0) -> None:
        self.fault = fault or Fault()
        #: the belt's own compliance: the surface under the part takes ``belt_tau_s`` to reach the
        #: speed the pulley is running at. The pulley measurement is unaffected, which is the point -
        #: a compliant belt does not look like slip to a detector that reads the pulley.
        self.belt_tau_s = float(belt_tau_s)
        #: lost motion in the joint, radians of total gap: the joint transmits nothing until the
        #: command has crossed half the gap, which is what a gearbox or a belt tooth does
        self.backlash_rad = float(backlash_rad)
        #: when the gap appears, so a run can start with a healthy gearbox and lose it at ``start_s``
        self.backlash_start_s = float(backlash_start_s)
        #: the controller's own scan period, s: a PLC computes a torque once per scan and holds it.
        #: Zero means the controller runs at the integration step, which is what the rest of the
        #: package does and what no real drive does.
        self.scan_s = float(scan_s)
        #: a healthy cell's own slow drift: bearing friction rising by ``drift_frac`` (as a fraction
        #: of the nominal Coulomb term) over ``drift_ramp_s``, starting at ``drift_start_s``. This is
        #: not a fault - nothing is broken - it is the warm-up a machine does over a shift, and it is
        #: what the fixed healthy baseline has to survive.
        self.drift_frac = float(drift_frac)
        self.drift_ramp_s = float(drift_ramp_s)
        self.drift_start_s = float(drift_start_s)
        #: a second encoder on the motor shaft, which is the usual arrangement on a belt axis. The
        #: joint encoder is on the load side of the gearbox, so the two disagree by whatever happens
        #: between them - and a bias in the joint encoder is one of those things. Off by default:
        #: this cell, like the one the rest of the package models, has one encoder at the joint.
        #: a warm bearing: the viscous friction term scales by this, below 1 for a bearing that has
        #: run long enough to thin its grease. Not a fault in the wear sense - nothing is rougher -
        #: and its friction change has the opposite sign to wear's, which is the point.
        self.warm_viscous = float(warm_viscous)
        self.motor_encoder = bool(motor_encoder)
        #: lost motion in the belt rather than in the joint: the motor turns, the belt takes up the
        #: slack and the joint does not move. Only visible to an encoder on the motor, which is why
        #: the second encoder and this knob arrived together - with one encoder at the joint the two
        #: kinds of gap are the same deadband and the Limits say so.
        self.belt_backlash_rad = float(belt_backlash_rad)
        #: the two-body belt: with a motor inertia and a belt stiffness the controller drives the
        #: motor, the belt transmits ``k (q_motor - q)`` through its own dead zone, and the joint
        #: takes what the belt gives it. Zero (the default) collapses the pair back to the rigid
        #: drive every published number was computed with. ``belt_gap_plant_rad`` is lost motion in
        #: the belt itself, which is the thing the Limits say this model has never had: with it, a
        #: belt gap moves the joint and shows up in the tracking error, not only in the difference
        #: between two encoders.
        self.motor_inertia_kgm2 = float(motor_inertia_kgm2)
        self.belt_stiffness_nm_per_rad = float(belt_stiffness_nm_per_rad)
        self.belt_gap_plant_rad = float(belt_gap_plant_rad)
        #: a contact that is not Coulomb: the friction at breakaway stands ``stribeck`` times the
        #: Coulomb level and decays to it with a speed constant of ``stribeck_rad_s``. At 1.0 the
        #: plant is the Coulomb model every other number here was computed with, exactly.
        self.stribeck = float(stribeck)
        self.stribeck_rad_s = float(stribeck_rad_s)
        #: friction that remembers how long the joint has stood still: the Coulomb level rises from
        #: 1.0 toward ``dwell`` with a time constant of ``dwell_s`` seconds of rest, and is back at
        #: 1.0 as soon as the joint moves. At ``dwell = 1.0`` - the default - nothing changes.
        self.dwell = float(dwell)
        self.dwell_s = float(dwell_s)
        self._rest_s = np.zeros(2)
        self._dwell_level = np.ones(2)
        self.q_motor = self.q.copy() if hasattr(self, "q") else None
        self.qd_motor = np.zeros(2)
        self._tau_held = None
        self._scan_count = 0
        self.belt_rate = BELT_SPEED
        self._nominal = Fault()
        self.sensors = sensors or Sensors()
        self.q = m.HOME.copy()
        self.q_motor = m.HOME.copy()
        self.qd = np.zeros(2)
        self.qdd = np.zeros(2)
        self.q_cmd = m.HOME.copy()
        self.qd_cmd = np.zeros(2)
        self.t = 0.0
        self.phase = "wait"
        self.phase_t = 0.0
        self.phase_from = m.HOME.copy()
        self.phase_to = m.HOME.copy()
        self.phase_dur = m.PHASE_S
        self.holding = False
        self.vacuum_kpa = 0.0
        self.part_x = PART_START_X
        #: the part this cell runs, which is a cell property and not a fault: a line that runs a
        #: different part is a different machine as far as a baseline built on this one is concerned
        self.part_mass_kg = float(part_mass_kg)
        self.part_mass = self.part_mass_kg
        self.cycle_start = 0.0
        self.last_cycle_s: float | None = None
        self.attempts = 0
        self.parts_done = 0
        self.cycles_done = 0
        self._lp = np.zeros(2)

    def active(self) -> Fault:
        """The fault parameters in force now: nominal until ``start_s``, the fault after it."""
        return self.fault if self.t >= self.fault.start_s else self._nominal

    def drift(self) -> float:
        """How far the slow drift has run, as a fraction of the nominal friction: 0 to drift_frac."""
        if self.drift_frac == 0.0 or self.t < self.drift_start_s:
            return 0.0
        if self.drift_ramp_s <= 0.0:
            return self.drift_frac
        return self.drift_frac * min(1.0, (self.t - self.drift_start_s) / self.drift_ramp_s)

    def bearing_now(self):
        """The bearing scale in force, fault and drift together: the number friction multiplies."""
        b = self.active().bearing
        g = 1.0 + self.drift()
        if isinstance(b, tuple):
            return tuple(v * g for v in b)
        return b * g

    # ---- trajectory ------------------------------------------------------------
    def _goto(self, phase: str, target: np.ndarray, duration: float) -> None:
        self.phase = phase
        self.phase_from = self.q_cmd.copy()
        self.phase_to = np.asarray(target, dtype=float)
        self.phase_dur = max(duration, 1e-3)
        self.phase_t = 0.0

    def _advance_phase(self) -> None:
        if self.phase == "wait":
            if self.part_x >= m.PICK_X - 0.005:
                above = m.ik([m.PICK_X, 2 * m.PART_HALF + 0.06])
                if above is not None:
                    self.cycle_start = self.t
                    self.attempts = 0
                    self._goto("approach", above, m.PHASE_S)
        elif self.phase == "grasp":
            # first-order pump toward the working vacuum, plus whatever the leak gives back
            self.vacuum_kpa += ((VACUUM_ON_KPA - self.vacuum_kpa) / PUMP_TAU_S
                                + self.active().vacuum_leak_kpa_s) * DT
            if self.phase_t >= m.GRASP_S:
                if self.vacuum_kpa < VACUUM_LOST_KPA:
                    self.holding = True
                    self.part_mass = self.part_mass_kg * self.active().payload_scale
                    self.part_x = PART_START_X          # the next part is already on the belt
                    self.parts_done += 1
                    self._goto("lift", m.ik([m.PICK_X, 2 * m.PART_HALF + 0.06]), m.PHASE_S * 0.7)
                else:
                    self.attempts += 1
                    self._goto("lift", m.ik([m.PICK_X, 2 * m.PART_HALF + 0.12]), m.PHASE_S * 0.7)
        elif self.phase == "release":
            self.vacuum_kpa = 0.0
            if self.phase_t >= 0.12:
                self.holding = False
                self.last_cycle_s = self.t - self.cycle_start
                self.cycles_done += 1
                self._goto("return", m.HOME, m.PHASE_S * 1.2)
        elif self.phase_t >= self.phase_dur:
            self._next_after_phase()

    def _next_after_phase(self) -> None:
        if self.phase == "approach":
            self._goto("descend", m.ik([m.PICK_X, m.PART_HALF + 0.004]), m.PHASE_S * 0.7)
        elif self.phase == "descend":
            self.phase, self.phase_t, self.vacuum_kpa = "grasp", 0.0, 0.0
        elif self.phase == "lift":
            if self.holding:
                self._goto("transfer", m.ik([m.BIN_X, 2 * m.PART_HALF + 0.12]), m.PHASE_S * 1.2)
            else:
                self._goto("return", m.HOME, m.PHASE_S * 1.2)
        elif self.phase == "transfer":
            self._goto("place", m.ik([m.BIN_X, 0.12]), m.PHASE_S * 0.8)
        elif self.phase == "place":
            self.phase, self.phase_t = "release", 0.0
        elif self.phase == "return":
            self.phase, self.phase_t = "wait", 0.0
            self.q_cmd = m.HOME.copy()

    # ---- physics ---------------------------------------------------------------
    def _control(self) -> np.ndarray:
        """PD on the joint error plus gravity feedforward, with the torque clipped at the motor."""
        # gains from the joint inertia at this configuration, not from the total mass: the elbow
        # moves a small inertia and a mass-based gain would saturate it on every cycle
        wn = 2.0 * math.pi * 8.0
        inertia = np.diag(m.mass_matrix(self.q, self.part_mass if self.holding else 0.0))
        kp = inertia * wn ** 2
        kd = 2.0 * 0.9 * np.sqrt(inertia * kp)
        err = self.q_cmd - self.q
        if self.backlash_rad and self.t >= self.backlash_start_s:
            half = 0.5 * self.backlash_rad
            err = np.sign(err) * np.maximum(np.abs(err) - half, 0.0)
        tau = kp * err + kd * (self.qd_cmd - self.qd) + m.gravity(self.q_cmd)
        return np.clip(tau, -m.TAU_MAX, m.TAU_MAX)

    def _step_physics(self) -> None:
        payload = self.part_mass if self.holding else 0.0
        if self.scan_s > 0.0:
            per_scan = max(1, int(round(self.scan_s / DT)))
            if self._tau_held is None or self._scan_count % per_scan == 0:
                self._tau_held = self._control()
            self._scan_count += 1
            tau = self._tau_held
        else:
            tau = self._control()
        if self.motor_inertia_kgm2 > 0.0 and self.belt_stiffness_nm_per_rad > 0.0:
            # the motor turns, the belt carries the difference, the joint takes what the belt gives
            rel = self.q_motor - self.q
            half = 0.5 * self.belt_gap_plant_rad
            slack = np.abs(rel) <= half
            stretch = rel - np.sign(rel) * half
            k = self.belt_stiffness_nm_per_rad
            c = 2.0 * 0.7 * np.sqrt(k * self.motor_inertia_kgm2)
            tau_belt = np.where(slack, 0.0, k * stretch + c * (self.qd_motor - self.qd))
            qdd_motor = (tau - tau_belt) / self.motor_inertia_kgm2
            self.qd_motor = self.qd_motor + qdd_motor * DT
            self.q_motor = np.clip(self.q_motor + self.qd_motor * DT,
                                   m.LIMITS[:, 0], m.LIMITS[:, 1])
            tau = tau_belt
        if self.dwell_s > 0.0 and self.dwell != 1.0:
            still = np.abs(self.qd) < DWELL_SPEED
            self._rest_s = np.where(still, self._rest_s + DT, 0.0)
            self._dwell_level = 1.0 + (self.dwell - 1.0) * (1.0 - np.exp(-self._rest_s / self.dwell_s))
        qdd = np.linalg.solve(m.mass_matrix(self.q, payload),
                              tau - m.coriolis(self.q, self.qd, payload)
                              - m.gravity(self.q, payload)
                              - m.friction(self.qd, self.bearing_now(), self.warm_viscous,
                                           self.stribeck, self.stribeck_rad_s, self._dwell_level))
        self.qd = self.qd + qdd * DT
        self.q = np.clip(self.q + self.qd * DT, m.LIMITS[:, 0], m.LIMITS[:, 1])
        self.qdd = qdd

    # ---- sensors and the frame -------------------------------------------------
    def _frame(self) -> dict[str, Any]:
        s = self.sensors
        q_meas = self.q + s.rng.normal(0.0, s.encoder_noise_rad, 2)
        q_meas[1] += self.active().encoder_bias_rad
        payload = self.part_mass if self.holding else 0.0
        i_meas = m.motor_current(m.joint_torque(self.q, self.qd, self.qdd,
                                                payload=payload, bearing=self.bearing_now(),
                                                warm=self.warm_viscous,
                                                dwell=self._dwell_level))
        i_meas = i_meas + s.rng.normal(0.0, s.current_noise_a, 2)
        i_model = m.motor_current(m.joint_torque(self.q, self.qd, self.qdd,
                                                payload=PART_MASS if self.holding else 0.0,
                                                bearing=1.0, dwell=self._dwell_level))
        self._lp = 0.8 * self._lp + 0.2 * np.abs(i_meas - i_model)
        belt_meas = BELT_SPEED * self.active().belt_scale + s.rng.normal(0.0, s.belt_noise_mps)
        vacuum_meas = self.vacuum_kpa + s.rng.normal(0.0, s.vacuum_noise_kpa)
        out = {
            "t": round(self.t, 4),
            "phase": self.phase,
            "phase_t": round(float(self.phase_t), 4),
            "q": [round(float(v), 5) for v in q_meas],

            "q_cmd": [round(float(v), 5) for v in self.q_cmd],
            "i": [round(float(v), 4) for v in i_meas],
            "i_model": [round(float(v), 4) for v in i_model],
            "resid_lp": [round(float(v), 4) for v in self._lp],
            "vacuum_kpa": round(float(vacuum_meas), 2),
            "belt_mps": round(float(belt_meas), 4),
            "belt_cmd": BELT_SPEED,
            "part_x": round(float(self.part_x), 4),
            "holding": bool(self.holding),
            "tool": [round(float(v), 4) for v in m.fk(self.q)],
            "cycle_s": None if self.last_cycle_s is None else round(float(self.last_cycle_s), 3),
            "cycle_n": int(self.cycles_done),
            "attempts": int(self.attempts),
        }
        # only when the second encoder exists: the frame is otherwise exactly what it was, which is
        # what keeps every committed number in this repository comparable
        if self.motor_encoder:
            q_motor = (self.q_motor.copy()
                       if self.motor_inertia_kgm2 > 0.0 and self.belt_stiffness_nm_per_rad > 0.0
                       else self.q.copy())
            if self.belt_backlash_rad:
                half = 0.5 * self.belt_backlash_rad
                q_motor[1] += half if self.qd[1] >= 0.0 else -half
            out["q_motor"] = [round(float(v), 5) for v in
                              q_motor + s.rng.normal(0.0, s.encoder_noise_rad, 2)]
        return out

    # ---- the run ---------------------------------------------------------------
    def run(self, duration_s: float = 30.0) -> list[dict[str, Any]]:
        """Integrate the cell for ``duration_s`` and return the telemetry frames."""
        frames: list[dict[str, Any]] = []
        sample_dt = 1.0 / SENSOR_HZ
        next_sample = 0.0
        for _ in range(int(round(duration_s / DT))):
            self._advance_phase()
            self.phase_t += DT
            if self.phase in ("wait", "grasp", "release"):
                self.qd_cmd = np.zeros(2)
            else:
                s = self.phase_t / self.phase_dur
                self.q_cmd = m.interp(self.phase_from, self.phase_to, s)
                self.qd_cmd = ((self.phase_to - self.phase_from) * (6.0 * s * (1.0 - s))
                               / self.phase_dur) if 0.0 < s < 1.0 else np.zeros(2)
            self._step_physics()
            target_rate = BELT_SPEED * self.active().belt_scale
            if self.belt_tau_s > 0.0:
                self.belt_rate += (1.0 - np.exp(-DT / self.belt_tau_s)) * (target_rate
                                                                          - self.belt_rate)
            else:
                self.belt_rate = target_rate
            self.part_x += self.belt_rate * DT
            if self.holding:
                self.part_x = m.PICK_X
            elif self.part_x > PART_GONE_X:
                self.part_x = PART_START_X
            self.t += DT
            if self.t >= next_sample:
                frames.append(self._frame())
                next_sample += sample_dt
        return frames
