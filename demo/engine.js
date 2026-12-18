/* The twin, in JavaScript: the same model and the same state machine as twinlab/model.py and
 * twinlab/twin.py, so the dashboard can run the cell instead of replaying a recording.
 *
 * Parity with the Python package is checked by tools/parity_check.js against a noiseless reference
 * stream committed as results/parity_frames.json. Keep the two implementations in step: any change
 * here needs the reference regenerated (tools/make_parity_frames.py).
 */
(function (root) {
  "use strict";

  // ---- model.py ----------------------------------------------------------------
  const G = 9.81;
  const L1 = 0.34, L2 = 0.30, LC1 = 0.17, LC2 = 0.15, BASE_Z = 0.55;
  const M1 = 1.10, M2 = 0.55, I1 = 0.013, I2 = 0.006, MOTOR_INERTIA = 4.0e-5, GEAR = 60.0;
  const LIMITS = [[-1.55, 1.20], [-2.30, 2.30]];
  const TAU_MAX = [42.0, 22.0];
  const VISCOUS = [0.55, 0.22];
  const COULOMB = [1.10, 0.55];
  const KT = [GEAR * 0.020, GEAR * 0.011];
  const PICK_X = 0.28, BIN_X = -0.12, PART_HALF = 0.035;
  const PHASE_S = 0.55, GRASP_S = 0.22;
  const HOME = [0.62, -1.05];

  // ---- twin.py -----------------------------------------------------------------
  const DT = 1.0e-3, SENSOR_HZ = 100.0;
  const PART_MASS = 0.35, VACUUM_ON_KPA = -70.0, VACUUM_LOST_KPA = -45.0;
  const BELT_SPEED = 0.22, PART_START_X = -0.60, PUMP_TAU_S = 0.04;
  const PART_GONE_X = PICK_X + 0.35;
  const PHASES = ["wait", "approach", "descend", "grasp", "lift", "transfer", "place",
                  "release", "return"];

  const NOMINAL = {name: "healthy", start_s: 0.0, bearing: 1.0, belt_scale: 1.0,
                   vacuum_leak_kpa_s: 0.0, payload_scale: 1.0, encoder_bias_rad: 0.0};

  function fk(q) {
    return [L1 * Math.cos(q[0]) + L2 * Math.cos(q[0] + q[1]),
            BASE_Z + L1 * Math.sin(q[0]) + L2 * Math.sin(q[0] + q[1])];
  }

  function ik(point, elbowUp) {
    const x = point[0], z = point[1] - BASE_Z;
    const c2 = (x * x + z * z - L1 * L1 - L2 * L2) / (2 * L1 * L2);
    if (c2 < -1.0 || c2 > 1.0) return null;
    const a2 = Math.acos(c2);
    const signs = elbowUp ? [1.0, -1.0] : [-1.0, 1.0];
    for (const s of signs) {
      const q2 = s * a2;
      const q1 = Math.atan2(z, x) - Math.atan2(L2 * Math.sin(q2), L1 + L2 * Math.cos(q2));
      if (q1 >= LIMITS[0][0] && q1 <= LIMITS[0][1] && q2 >= LIMITS[1][0] && q2 <= LIMITS[1][1]) {
        return [q1, q2];
      }
    }
    return null;
  }

  function massMatrix(q, payload) {
    const m2 = M2 + payload, c2 = Math.cos(q[1]);
    const a = M1 * LC1 * LC1 + I1 + m2 * (L1 * L1 + LC2 * LC2) + I2 + MOTOR_INERTIA;
    const b = m2 * L1 * LC2 * c2 + I2 + MOTOR_INERTIA;
    const d = m2 * LC2 * LC2 + I2 + MOTOR_INERTIA;
    return [[a + 2.0 * b - (I2 + MOTOR_INERTIA), b], [b, d]];
  }

  function coriolis(q, qd, payload) {
    const m2 = M2 + payload, h = m2 * L1 * LC2 * Math.sin(q[1]);
    return [-h * (2.0 * qd[0] * qd[1] + qd[1] * qd[1]), h * qd[0] * qd[0]];
  }

  function gravity(q, payload) {
    const m2 = M2 + payload, q1 = q[0], q2 = q[1];
    return [G * ((M1 * LC1 + m2 * L1) * Math.cos(q1) + m2 * LC2 * Math.cos(q1 + q2)),
            G * m2 * LC2 * Math.cos(q1 + q2)];
  }

  function friction(qd, bearing) {
    return [VISCOUS[0] * qd[0] + COULOMB[0] * bearing * Math.tanh(qd[0] / 0.02),
            VISCOUS[1] * qd[1] + COULOMB[1] * bearing * Math.tanh(qd[1] / 0.02)];
  }

  function jointTorque(q, qd, qdd, payload, bearing) {
    const M = massMatrix(q, payload), C = coriolis(q, qd, payload);
    const g = gravity(q, payload), f = friction(qd, bearing);
    return [M[0][0] * qdd[0] + M[0][1] * qdd[1] + C[0] + g[0] + f[0],
            M[1][0] * qdd[0] + M[1][1] * qdd[1] + C[1] + g[1] + f[1]];
  }

  function motorCurrent(tau) { return [tau[0] / KT[0], tau[1] / KT[1]]; }

  function smoothstep(s) {
    s = Math.min(Math.max(s, 0.0), 1.0);
    return s * s * (3.0 - 2.0 * s);
  }

  function interp(q0, q1, s) {
    const k = smoothstep(s);
    return [q0[0] + (q1[0] - q0[0]) * k, q0[1] + (q1[1] - q0[1]) * k];
  }

  function solve2(M, rhs) {
    const det = M[0][0] * M[1][1] - M[0][1] * M[1][0];
    return [(rhs[0] * M[1][1] - M[0][1] * rhs[1]) / det,
            (M[0][0] * rhs[1] - rhs[0] * M[1][0]) / det];
  }

  // ---- the twin -----------------------------------------------------------------
  class Twin {
    constructor(opts) {
      opts = opts || {};
      this.fault = Object.assign({}, NOMINAL, opts.fault || {});
      this.noise = opts.noise || {encoder: 0, current: 0, vacuum: 0, belt: 0};
      this.seed = opts.seed || 0;
      this.q = HOME.slice();
      this.qd = [0, 0];
      this.qdd = [0, 0];
      this.q_cmd = HOME.slice();
      this.qd_cmd = [0, 0];
      this.t = 0;
      this.phase = "wait";
      this.phase_t = 0;
      this.phase_from = HOME.slice();
      this.phase_to = HOME.slice();
      this.phase_dur = PHASE_S;
      this.holding = false;
      this.vacuum_kpa = 0;
      this.part_x = PART_START_X;
      this.part_mass = PART_MASS;
      this.cycle_start = 0;
      this.last_cycle_s = null;
      this.cycles_done = 0;
      this.attempts = 0;
      this.parts_done = 0;
      this._lp = [0, 0];
      this._rand = mulberry32(this.seed);
    }

    active() { return this.t >= this.fault.start_s ? this.fault : NOMINAL; }

    _goto(phase, target, duration) {
      this.phase = phase;
      this.phase_from = this.q_cmd.slice();
      this.phase_to = target.slice();
      this.phase_dur = Math.max(duration, 1e-3);
      this.phase_t = 0;
    }

    _advancePhase() {
      if (this.phase === "wait") {
        if (this.part_x >= PICK_X - 0.005) {
          const above = ik([PICK_X, 2 * PART_HALF + 0.06], false);
          if (above) {
            this.cycle_start = this.t;
            this.attempts = 0;
            this._goto("approach", above, PHASE_S);
          }
        }
      } else if (this.phase === "grasp") {
        this.vacuum_kpa += ((VACUUM_ON_KPA - this.vacuum_kpa) / PUMP_TAU_S
                            + this.active().vacuum_leak_kpa_s) * DT;
        if (this.phase_t >= GRASP_S) {
          if (this.vacuum_kpa < VACUUM_LOST_KPA) {
            this.holding = true;
            this.part_mass = PART_MASS * this.active().payload_scale;
            this.part_x = PART_START_X;
            this.parts_done += 1;
            this._goto("lift", ik([PICK_X, 2 * PART_HALF + 0.06], false), PHASE_S * 0.7);
          } else {
            this.attempts += 1;
            this._goto("lift", ik([PICK_X, 2 * PART_HALF + 0.12], false), PHASE_S * 0.7);
          }
        }
      } else if (this.phase === "release") {
        this.vacuum_kpa = 0;
        if (this.phase_t >= 0.12) {
          this.holding = false;
          this.last_cycle_s = this.t - this.cycle_start;
          this.cycles_done += 1;
          this._goto("return", HOME, PHASE_S * 1.2);
        }
      } else if (this.phase_t >= this.phase_dur) {
        this._nextAfterPhase();
      }
    }

    _nextAfterPhase() {
      if (this.phase === "approach") {
        this._goto("descend", ik([PICK_X, PART_HALF + 0.004], false), PHASE_S * 0.7);
      } else if (this.phase === "descend") {
        this.phase = "grasp"; this.phase_t = 0; this.vacuum_kpa = 0;
      } else if (this.phase === "lift") {
        if (this.holding) {
          this._goto("transfer", ik([BIN_X, 2 * PART_HALF + 0.12], false), PHASE_S * 1.2);
        } else {
          this._goto("return", HOME, PHASE_S * 1.2);
        }
      } else if (this.phase === "transfer") {
        this._goto("place", ik([BIN_X, 0.12], false), PHASE_S * 0.8);
      } else if (this.phase === "place") {
        this.phase = "release"; this.phase_t = 0;
      } else if (this.phase === "return") {
        this.phase = "wait"; this.phase_t = 0; this.q_cmd = HOME.slice();
      }
    }

    _control() {
      const wn = 2.0 * Math.PI * 8.0;
      const payload = this.holding ? this.part_mass : 0.0;
      const M = massMatrix(this.q, payload);
      const kp = [M[0][0] * wn * wn, M[1][1] * wn * wn];
      const kd = [2.0 * 0.9 * Math.sqrt(M[0][0] * kp[0]), 2.0 * 0.9 * Math.sqrt(M[1][1] * kp[1])];
      const g = gravity(this.q_cmd, 0.0);
      const tau = [kp[0] * (this.q_cmd[0] - this.q[0]) + kd[0] * (this.qd_cmd[0] - this.qd[0]) + g[0],
                   kp[1] * (this.q_cmd[1] - this.q[1]) + kd[1] * (this.qd_cmd[1] - this.qd[1]) + g[1]];
      return [Math.min(Math.max(tau[0], -TAU_MAX[0]), TAU_MAX[0]),
              Math.min(Math.max(tau[1], -TAU_MAX[1]), TAU_MAX[1])];
    }

    _stepPhysics() {
      const payload = this.holding ? this.part_mass : 0.0;
      const tau = this._control();
      const C = coriolis(this.q, this.qd, payload), g = gravity(this.q, payload);
      const f = friction(this.qd, this.active().bearing);
      const qdd = solve2(massMatrix(this.q, payload),
                         [tau[0] - C[0] - g[0] - f[0], tau[1] - C[1] - g[1] - f[1]]);
      this.qd = [this.qd[0] + qdd[0] * DT, this.qd[1] + qdd[1] * DT];
      this.q = [Math.min(Math.max(this.q[0] + this.qd[0] * DT, LIMITS[0][0]), LIMITS[0][1]),
                Math.min(Math.max(this.q[1] + this.qd[1] * DT, LIMITS[1][0]), LIMITS[1][1])];
      this.qdd = qdd;
    }

    frame() {
      const a = this.active(), n = this.noise;
      const q = [this.q[0] + gauss(this._rand) * n.encoder,
                 this.q[1] + gauss(this._rand) * n.encoder + a.encoder_bias_rad];
      const payload = this.holding ? this.part_mass : 0.0;
      const iTrue = motorCurrent(jointTorque(this.q, this.qd, this.qdd, payload, a.bearing));
      const i = [iTrue[0] + gauss(this._rand) * n.current, iTrue[1] + gauss(this._rand) * n.current];
      const iModel = motorCurrent(jointTorque(this.q, this.qd, this.qdd,
                                              this.holding ? PART_MASS : 0.0, 1.0));
      this._lp = [0.8 * this._lp[0] + 0.2 * Math.abs(i[0] - iModel[0]),
                  0.8 * this._lp[1] + 0.2 * Math.abs(i[1] - iModel[1])];
      const belt = BELT_SPEED * a.belt_scale + gauss(this._rand) * n.belt;
      const vac = this.vacuum_kpa + gauss(this._rand) * n.vacuum;
      // the frame is the interface, so it carries the same rounding as the Python one: the
      // detector on either side then sees exactly the same numbers
      const tool = fk(this.q);
      return {
        t: round(this.t, 4), phase: this.phase, phase_t: round(this.phase_t, 4),
        q: [round(q[0], 5), round(q[1], 5)],
        q_cmd: [round(this.q_cmd[0], 5), round(this.q_cmd[1], 5)],
        i: [round(i[0], 4), round(i[1], 4)],
        i_model: [round(iModel[0], 4), round(iModel[1], 4)],
        resid_lp: [round(this._lp[0], 4), round(this._lp[1], 4)],
        vacuum_kpa: round(vac, 2), belt_mps: round(belt, 4), belt_cmd: BELT_SPEED,
        part_x: round(this.part_x, 4), holding: this.holding,
        tool: [round(tool[0], 4), round(tool[1], 4)],
        cycle_s: this.last_cycle_s === null ? null : round(this.last_cycle_s, 3),
        cycle_n: this.cycles_done, attempts: this.attempts,
      };
    }

    step() {
      this._advancePhase();
      this.phase_t += DT;
      if (this.phase === "wait" || this.phase === "grasp" || this.phase === "release") {
        this.qd_cmd = [0, 0];
      } else {
        const s = this.phase_t / this.phase_dur;
        this.q_cmd = interp(this.phase_from, this.phase_to, s);
        const k = (s > 0.0 && s < 1.0) ? (6.0 * s * (1.0 - s)) / this.phase_dur : 0.0;
        this.qd_cmd = [(this.phase_to[0] - this.phase_from[0]) * k,
                       (this.phase_to[1] - this.phase_from[1]) * k];
      }
      this._stepPhysics();
      this.part_x += BELT_SPEED * this.active().belt_scale * DT;
      if (this.holding) {
        this.part_x = PICK_X;
      } else if (this.part_x > PART_GONE_X) {
        this.part_x = PART_START_X;
      }
      this.t += DT;
    }

    run(seconds) {
      const frames = [];
      const sampleDt = 1.0 / SENSOR_HZ;
      let nextSample = 0.0;
      const n = Math.round(seconds / DT);
      for (let k = 0; k < n; k++) {
        this.step();
        if (this.t >= nextSample) {
          frames.push(this.frame());
          nextSample += sampleDt;
        }
      }
      return frames;
    }
  }

  // ---- detect.py -----------------------------------------------------------------
  const FEATURES = ["resid_j1", "resid_j2", "track_err", "vacuum_gap", "belt_err", "cycle_over"];
  const WINDOW_S = 2.5;

  class FeatureExtractor {
    constructor() {
      this._trk = 0.0;
      this._raw = [];
      this._vac = [];
      this._cycle = 0.0;
      this.cycleBaseline = null;
    }
    update(f) {
      const e0 = f.q[0] - f.q_cmd[0], e1 = f.q[1] - f.q_cmd[1];
      this._trk = 0.8 * this._trk + 0.2 * (e0 * e0 + e1 * e1) / 2.0;
      if (f.phase === "grasp" && f.phase_t >= 0.15) {
        this._vac.push(Math.max(0.0, f.vacuum_kpa - VACUUM_ON_KPA));
      }
      if (f.cycle_s !== null) this._cycle = f.cycle_s;
      // signed: the belt offset is stationary, so the noise averages out before the absolute
      // value is taken (rectifying first turns 4 mm/s of noise into a 3.2 mm/s bias)
      this._raw.push([f.resid_lp[0], f.resid_lp[1], Math.sqrt(this._trk),
                      f.belt_mps - f.belt_cmd]);
      if (this._raw.length > Math.floor(WINDOW_S * SENSOR_HZ)) this._raw.shift();
      if (this._vac.length > Math.floor(WINDOW_S * SENSOR_HZ)) this._vac.shift();
      const m = [0, 0, 0, 0];
      for (const r of this._raw) { m[0] += r[0]; m[1] += r[1]; m[2] += r[2]; m[3] += r[3]; }
      const n = this._raw.length;
      const over = (this.cycleBaseline === null || this._cycle <= 0.0) ? 0.0
        : Math.max(0.0, this._cycle - this.cycleBaseline);
      return {resid_j1: m[0] / n, resid_j2: m[1] / n, track_err: m[2] / n,
              belt_err: Math.abs(m[3] / n),
              vacuum_gap: this._vac.length ? Math.max.apply(null, this._vac) : 0.0,
              cycle_over: over};
    }
  }

  class Diagnostics {
    constructor(baseline) {
      this.base = baseline;
      this.ex = new FeatureExtractor();
      this.window = [];
      this.persist = baseline.persist_frames;
      this.stat = 0.0;
      this.alarm = false;
      this.feats = null;
    }
    update(f) {
      this.feats = this.ex.update(f);
      let top = 0.0;
      for (const name of FEATURES) {
        const mu = this.base.mean[name], sd = this.base.std[name];
        const z = sd > 0 ? (this.feats[name] - mu) / sd : 0.0;
        top = Math.max(top, Math.max(0.0, z));
      }
      this.window.push(top);
      if (this.window.length > this.persist) this.window.shift();
      this.stat = this.window.length === this.persist ? Math.min.apply(null, this.window) : 0.0;
      this.alarm = this.stat > this.base.threshold;
      return this.stat;
    }
  }

  // ---- helpers ---------------------------------------------------------------------
  function mulberry32(a) {
    return function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function round(x, n) {
    const k = Math.pow(10, n);
    return Math.round(x * k) / k;
  }
  function gauss(rand) {
    // Box-Muller on the seeded generator; only used when a noise level is set
    const u = Math.max(rand(), 1e-12), v = rand();
    return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
  }

  const api = {G, L1, L2, LC1, LC2, BASE_Z, M1, M2, LIMITS, TAU_MAX, KT, PICK_X, BIN_X,
               PART_HALF, PHASE_S, HOME, DT, SENSOR_HZ, PART_MASS, VACUUM_ON_KPA,
               BELT_SPEED, PHASES, FEATURES, fk, ik, massMatrix, coriolis, gravity,
               friction, jointTorque, motorCurrent, smoothstep, interp,
               Twin, FeatureExtractor, Diagnostics, NOMINAL};
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  root.Twinlab = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
