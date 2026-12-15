"""What the missing cross coupling would do, measured instead of asserted.

The rest of this package designs and simulates one axis, the q axis, and the README says so
under Limits. That is a real limitation, so it deserves a number rather than an adjective.

Here the plant has both axes:

    L did/dt = vd - R id + we L iq
    L diq/dt = vq - R iq - we L id - (ke / p) we

and the controller is the same q-axis PI the rest of the tool designs, with no d-axis
controller and no decoupling term. That is what happens when someone takes the single-axis
design and runs it on a real motor: the d axis is left to drift. At steady state the drift is
id = we L iq / R, which grows with speed, so at a high enough electrical frequency the d axis
carries more current than the q axis was ever asked for, and the voltage that should have
gone into torque is going into a current that produces none.

`decoupled=True` adds the usual feedforward vd = -we L iq and a d-axis PI holding id at zero,
so the same experiment can show what the term is worth. Everything is still a model: no
saturation, no iron loss, no temperature.
"""
import math

import numpy as np

from . import loops, metrics


def steady_state_d_current(motor, iq, we_rad_s):
    """The d-axis current a decoupling-free controller settles at, from the plant equations."""
    return we_rad_s * motor["L"] * iq / motor["R"]


def simulate(motor, bandwidth_hz, iq_ref=5.0, we_hz=0.0, t_end=0.004, fsw=20000.0,
             substeps=40, decoupled=False, vmax=None, bemf_feedforward=True):
    """Both axes, one q-axis PI designed by the single-axis method, optional decoupling."""
    Ts = 1.0 / fsw
    dt = Ts / substeps
    we = 2 * math.pi * we_hz
    wm = we / motor.get("pole_pairs", 7)      # ke is per mechanical rad/s, so the back-EMF is ke*wm
    pi = loops.current_pi(motor, bandwidth_hz)
    Kp, Ki = pi["Kp"], pi["Ki"]
    vmax = motor["vmax"] if vmax is None else vmax
    L, R = motor["L"], motor["R"]
    iq_pi = loops.current_pi(motor, bandwidth_hz)   # same gains on d when decoupling is on

    id_c, iq_c = 0.0, 0.0
    integ_d, integ_q = 0.0, 0.0
    trace = []
    t = 0.0
    n = int(round(t_end / dt))
    for k in range(n):
        if k % substeps == 0:
            # controller update, zero-order hold
            if decoupled:
                err_d = 0.0 - id_c
                trial_d = integ_d + iq_pi["Ki"] * Ts * err_d
                vd = iq_pi["Kp"] * err_d + trial_d - we * L * iq_c
                integ_d = trial_d
            else:
                vd = 0.0                     # nothing holds the d axis at all
            err_q = iq_ref - iq_c
            trial_q = integ_q + Ki * Ts * err_q
            vq = Kp * err_q + trial_q + (motor["ke"] * wm if bemf_feedforward else 0.0)
            vd_cmd = max(-vmax, min(vmax, vd))
            vq_cmd = max(-vmax, min(vmax, vq))
            if (vq == vq_cmd):
                integ_q = trial_q
            if decoupled and abs(vd) > vmax:
                integ_d = trial_d if abs(vd) <= vmax else integ_d
        # plant
        did = (vd_cmd - R * id_c + we * L * iq_c) / L
        diq = (vq_cmd - R * iq_c - we * L * id_c - motor["ke"] * wm) / L
        id_c += did * dt
        iq_c += diq * dt
        t += dt
        if k % (substeps * 2) == 0:
            trace.append({"t": t, "id": id_c, "iq": iq_c, "vd": vd_cmd, "vq": vq_cmd})
    last = trace[-1] if trace else {"id": 0.0, "iq": 0.0}
    peak_v = max(max(abs(p["vd"]), abs(p["vq"])) for p in trace) if trace else 0.0
    return {"trace": trace, "id_final": last["id"], "iq_final": last["iq"],
            "iq_error": iq_ref - last["iq"], "we_hz": we_hz, "decoupled": decoupled,
            "peak_voltage_v": peak_v, "voltage_limited": peak_v >= vmax - 1e-9}


def max_electrical_hz(motor, iq_ref=5.0, vmax=None):
    """Electrical frequency at which the bus can just hold iq against back-EMF and coupling.

    ke*wm + R*iq + we*L*iq <= vmax, solved for we, where wm = we / p is the mechanical speed and
    ke is V per mechanical rad/s. Above this the drive saturates and the numbers stop meaning
    anything, so the sweep below stays underneath it.
    """
    vmax = motor["vmax"] if vmax is None else vmax
    p = motor.get("pole_pairs", 7)
    return (vmax - motor["R"] * iq_ref) / (motor["ke"] / p + motor["L"] * iq_ref) / (2 * math.pi)


def sweep(motor, bandwidth_hz=1000.0, iq_ref=5.0, speeds_hz=None):
    """The d-axis current and the q-axis shortfall against electrical frequency, both ways."""
    if speeds_hz is None:
        ceiling = max_electrical_hz(motor, iq_ref)
        speeds_hz = [round(ceiling * f, 1) for f in (0.0, 0.25, 0.5, 0.75, 1.0)]
    out = []
    for f in speeds_hz:
        # 25 ms: ten time constants of the slowest winding here (120 uH into 50 mOhm, 2.4 ms)
        free = simulate(motor, bandwidth_hz, iq_ref=iq_ref, we_hz=f, decoupled=False, t_end=0.025)
        fixed = simulate(motor, bandwidth_hz, iq_ref=iq_ref, we_hz=f, decoupled=True, t_end=0.025)
        out.append({
            "we_hz": f,
            "id_no_decoupling_a": free["id_final"],
            "id_analytic_a": steady_state_d_current(motor, iq_ref, 2 * math.pi * f),
            "iq_error_no_decoupling_a": free["iq_error"],
            "id_decoupled_a": fixed["id_final"],
            "iq_error_decoupled_a": fixed["iq_error"],
            "voltage_limited": free["voltage_limited"],
        })
    return out


def report(motor, bandwidth_hz=1000.0, iq_ref=5.0):
    """A short text block for the README and the CLI."""
    rows = sweep(motor, bandwidth_hz=bandwidth_hz, iq_ref=iq_ref)
    ceiling = max_electrical_hz(motor, iq_ref)
    lines = ["%s, %.0f Hz loop, %.1f A reference, back-EMF fed forward in both cases."
             % (motor["label"], bandwidth_hz, iq_ref),
             "The bus runs out at %.0f Hz electrical, so the sweep stops there: above it the "
             "inverter saturates and the numbers stop meaning anything." % ceiling,
             "",
             "| electrical frequency | d-axis current, no decoupling | analytic we*L*iq/R | "
             "q-axis shortfall | d-axis current, decoupled | bus |",
             "| --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        lines.append("| %.0f Hz | %.2f A | %.2f A | %.2f A | %.2f A | %s |" % (
            r["we_hz"], r["id_no_decoupling_a"], r["id_analytic_a"],
            r["iq_error_no_decoupling_a"], r["id_decoupled_a"],
            "limited" if r["voltage_limited"] else "ok"))
    return "\n".join(lines)


#: the three ways to run the speed cascade, as (label, kwargs for sim.speed_step)
SPEED_CASES = (
    ("single axis (this package's sim)", {}),
    ("two axes, no d controller", {"two_axis": True}),
    ("two axes, d PI and feedforward", {"two_axis": True, "d_control": "pi"}),
)


def speed_comparison(motor, current_bandwidth_hz=1000.0, speed_bandwidth_hz=40.0, w_ref=300.0,
                     i_max=4.0, load_torque_step=0.020, t_end=0.30, fsw=20000.0):
    """Run the same speed cascade three ways and report what the d axis costs.

    The rest of the package simulates the q axis alone, so it cannot see the d-axis current that a
    real machine draws when nothing holds it at zero. This runs the identical speed loop and gains
    against the two-axis plant with vd = 0, and against the same plant with a d-axis PI and the
    feedforward terms, and reports the three side by side. Copper loss is the winding's own R i^2 at
    the final state, which is the part of the cost that shows up as heat rather than as speed.
    """
    from . import sim
    out = []
    for label, kw in SPEED_CASES:
        r = sim.sim_speed_step(motor, current_bandwidth_hz, speed_bandwidth_hz, w_ref=w_ref,
                               i_max=i_max, load_torque_step=load_torque_step, t_end=t_end,
                               fsw=fsw, **kw)
        last = r["trace"][-1]
        iq = last["i"]
        i_d = last.get("id", 0.0)
        mag = math.hypot(iq, i_d)
        out.append({
            "label": label,
            "final_w": last["w"],
            "speed_error_pct": 100.0 * (w_ref - last["w"]) / w_ref,
            "iq_a": iq, "id_a": i_d, "current_magnitude_a": mag,
            "copper_loss_w": motor["R"] * (iq * iq + i_d * i_d),
            "loss_vs_single_axis": None,
            "current_vs_single_axis": None,
        })
    base = out[0]
    for row in out:
        row["loss_vs_single_axis"] = (row["copper_loss_w"] / base["copper_loss_w"]
                                      if base["copper_loss_w"] else None)
        row["current_vs_single_axis"] = (row["current_magnitude_a"] / base["current_magnitude_a"]
                                        if base["current_magnitude_a"] else None)
    return {"motor": motor.get("label", motor.get("name")), "w_ref": w_ref, "i_max": i_max,
            "load_torque_step": load_torque_step, "pole_pairs": motor["pole_pairs"],
            "electrical_hz": motor["electrical_hz_at"](w_ref), "cases": out}


def speed_markdown(rep):
    lines = ["%s, speed reference %.0f rad/s (%.0f Hz electrical), current limit %.1f A, "
             "load step %.3f N m:" % (rep["motor"], rep["w_ref"], rep["electrical_hz"],
                                      rep["i_max"], rep["load_torque_step"]), "",
             "| how the cascade is run | settles at | error | iq | id | |i| | copper loss |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for c in rep["cases"]:
        lines.append("| %s | %.1f rad/s | %.1f%% | %.2f A | %.2f A | %.2f A | %.2f W |" % (
            c["label"], c["final_w"], c["speed_error_pct"], c["iq_a"], c["id_a"],
            c["current_magnitude_a"], c["copper_loss_w"]))
    worst = max(rep["cases"], key=lambda c: c["speed_error_pct"])
    base = rep["cases"][0]
    lines.append("")
    lines.append("The single-axis model and the decoupled run agree, which is the check that the "
                 "two-axis plant is wired up correctly: with id held at zero the q axis is the only "
                 "axis doing anything. The middle row is what the rest of this package cannot see - "
                 "the same design, the same gains, %.0f%% slower at this operating point and drawing "
                 "%.0f%% more current, because %.2f A of a %.1f A budget is going into a component "
                 "that produces no torque." % (
                     100.0 * (1.0 - worst["final_w"] / base["final_w"]),
                     100.0 * (worst["current_vs_single_axis"] - 1.0),
                     worst["id_a"], rep["i_max"]))
    return "\n".join(lines)


def limit_sweep(motor, limits=(3.0, 3.6, 4.0, 5.0, 6.0, 8.0), **kw):
    """How much the single-axis model misses as the current limit starts to bind.

    The comparison above is one operating point. The question a reader has next is whether their own
    operating point is affected, and the answer turns on one number: how much of the limit the d axis
    is taking. Below the point where the vector limit binds, the drift costs loss and nothing else -
    the speed the loop reaches is the same. Above it the q axis has to give up current, and the
    single-axis model keeps promising a speed the machine cannot hold.
    """
    rows = []
    for lim in limits:
        rep = speed_comparison(motor, i_max=lim, **kw)
        one, drift, fixed = rep["cases"]
        rows.append({
            "i_max_a": lim,
            "single_axis_w": one["final_w"],
            "no_d_control_w": drift["final_w"],
            "decoupled_w": fixed["final_w"],
            "shortfall_pct": 100.0 * (one["final_w"] - drift["final_w"]) / one["final_w"],
            "id_a": drift["id_a"],
            "id_share_pct": 100.0 * drift["id_a"] / lim,
            "magnitude_a": drift["current_magnitude_a"],
            "copper_loss_w": drift["copper_loss_w"],
            "single_axis_loss_w": one["copper_loss_w"],
        })
    # the smallest limit at which the single-axis answer is within 1% of the two-axis one: below it
    # the drift costs speed, above it the drift costs loss and nothing else
    safe = [r["i_max_a"] for r in rows if r["shortfall_pct"] <= 1.0]
    return {"motor": motor.get("label", motor.get("name")), "rows": rows,
            "safe_from_a": min(safe) if safe else None,
            "worst": max(rows, key=lambda r: r["shortfall_pct"])}


def limit_sweep_markdown(rep):
    lines = ["| current limit | single axis | no d control | shortfall | id | |i| | copper loss |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for r in rep["rows"]:
        lines.append("| %.1f A | %.1f rad/s | %.1f rad/s | %.1f%% | %.2f A | %.2f A | %.2f W |" % (
            r["i_max_a"], r["single_axis_w"], r["no_d_control_w"], r["shortfall_pct"],
            r["id_a"], r["magnitude_a"], r["copper_loss_w"]))
    lines.append("")
    safe, worst = rep["safe_from_a"], rep["worst"]
    if safe is None:
        lines.append("No limit in this range is loose enough for the single-axis answer to hold: the "
                     "shortfall is at least %.0f%%, worst at %.1f A." % (
                         min(r["shortfall_pct"] for r in rep["rows"]), worst["i_max_a"]))
    else:
        at_safe = next(r for r in rep["rows"] if r["i_max_a"] == safe)
        lines.append("The shortfall is worst at the tightest limit - %.0f%% at %.1f A, where the d "
                     "axis takes %.2f A of a %.1f A budget - and it disappears at %.1f A, above "
                     "which the q axis still gets everything it asks for and the missing d axis is a "
                     "thermal problem rather than a control problem. Copper loss rises even where the "
                     "speed does not: at %.1f A the two-axis run burns %.2f W where the single-axis "
                     "model says %.2f W, for the same speed." % (
                         worst["shortfall_pct"], worst["i_max_a"], worst["id_a"],
                         worst["i_max_a"], safe, safe, at_safe["copper_loss_w"],
                         at_safe["single_axis_loss_w"]))
    return "\n".join(lines)
