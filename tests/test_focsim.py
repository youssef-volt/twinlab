"""Tests that run without pytest: python3 tests/test_focsim.py"""
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from focsim import autotune, cascade, coupling, fieldweakening as fw, loops, metrics, motor as motor_mod, sensing, sim

fails = []


def check(name, cond, detail=""):
    if not cond:
        fails.append("%s %s" % (name, detail))
        print("FAIL", name, detail)
    else:
        print("ok  ", name)


m = motor_mod.get("2207-drone")

# 1. the textbook design really lands on the requested bandwidth
for bw in (200.0, 1000.0, 2000.0):
    ci = loops.current_pi(m, bw)
    tf = lambda s, ci=ci: loops.current_loop(m, ci["Kp"], ci["Ki"], s)
    got = loops.closed_loop_bandwidth(tf)
    check("bandwidth %g Hz" % bw, abs(got - bw) / bw < 0.05, "got %.1f" % got)

# 2. zero cancellation leaves a 90 degree phase margin, so the loop is never marginal
ci = loops.current_pi(m, 1000.0)
delay = 2.0 / 20000.0
tf = lambda s: loops.current_loop(m, ci["Kp"], ci["Ki"], s)
tf_d = lambda s: loops.current_loop(m, ci["Kp"], ci["Ki"], s, delay_s=delay)
mi = loops.margins(tf)
mi_d = loops.margins(tf_d)
check("phase margin near 90", abs(mi["phase_margin_deg"] - 90.0) < 2.0, str(mi["phase_margin_deg"]))
# a first-order plant with a PI has -90 degrees of phase asymptotically, so the
# classic gain margin is infinite; the phase margin is the whole story here
check("gain margin absent as expected", mi["gain_margin_db"] is None, str(mi["gain_margin_db"]))
check("delay costs phase margin", 40.0 < mi_d["phase_margin_deg"] < mi["phase_margin_deg"],
      "%.1f vs %.1f" % (mi_d["phase_margin_deg"], mi["phase_margin_deg"]))

# 3. the simulated step reaches the reference and stays there
run = sim.sim_current_step(m, 1000.0, i_ref=5.0, t_end=0.004)
sm = metrics.step_metrics(run["trace"], "i", 5.0)
check("current step settles", abs(sm["error"]) < 0.02 * 5.0, "err %.3f" % sm["error"])
check("rise time in a plausible range", 0.00005 < sm["rise_s"] < 0.002, "%.6f" % sm["rise_s"])
# with two control periods of delay the 1 kHz design overshoots well above the
# ideal first-order response; that is the point of the tool, so pin the range
check("delay makes the step overshoot", 5.0 < sm["overshoot_pct"] < 45.0, "%.2f" % sm["overshoot_pct"])

# 4. voltage limit is respected
vmax = m["vmax"]
check("voltage limit respected", all(abs(p["v"]) <= vmax + 1e-9 for p in run["trace"]),
      str(max(abs(p["v"]) for p in run["trace"])))

# 5. windup is visible: without anti-windup the overshoot is larger
hard = sim.sim_current_step(m, 2000.0, i_ref=20.0, t_end=0.006, anti_windup=True)
windy = sim.sim_current_step(m, 2000.0, i_ref=20.0, t_end=0.006, anti_windup=False)
o_anti = metrics.step_metrics(hard["trace"], "i", 20.0)["overshoot_pct"]
o_wind = metrics.step_metrics(windy["trace"], "i", 20.0)["overshoot_pct"]
check("anti-windup cuts overshoot", o_anti < o_wind, "%.1f vs %.1f" % (o_anti, o_wind))

# 6. speed loop tracks a step and rejects a load step
srun = sim.sim_speed_step(m, 1000.0, 100.0, w_ref=100.0, t_end=0.30, i_max=10.0,
                          load_torque_step=0.02, load_step_time=0.15)
before = [p for p in srun["trace"] if p["t"] <= 0.15]
ss = metrics.step_metrics(before, "w", 100.0)
check("speed step reaches reference", abs(ss["error"]) < 2.0, "err %.2f rad/s" % ss["error"])
dip = metrics.disturbance_dip(srun["trace"], "w", 100.0, 0.15)
check("load step is rejected", dip["recovery_s"] is not None and dip["recovery_s"] < 0.2,
      str(dip["recovery_s"]))

# 7. a hopeless design is reported, not hidden: high bandwidth against a slow plant
slow = motor_mod.get("servo-small")
ci_fast = loops.current_pi(slow, 20000.0)
tf_fast = lambda s: loops.current_loop(slow, ci_fast["Kp"], ci_fast["Ki"], s)
check("absurd bandwidth still returns a number", loops.closed_loop_bandwidth(tf_fast) is not None)

# 8. the overshoot cliff: a higher bandwidth must not be quieter than a lower one
lo = sim.sim_current_step(m, 500.0, i_ref=5.0, t_end=0.004, delay_samples=2)
hi = sim.sim_current_step(m, 2000.0, i_ref=5.0, t_end=0.004, delay_samples=2)
o_lo = metrics.step_metrics(lo["trace"], "i", 5.0)["overshoot_pct"]
o_hi = metrics.step_metrics(hi["trace"], "i", 5.0)["overshoot_pct"]
check("higher bandwidth rings more", o_hi > o_lo + 20.0, "%.1f vs %.1f" % (o_hi, o_lo))

# 9. tune builds the same motor the example set does, so the CLI path is not a second model
from focsim.__main__ import motor_from_args, max_bandwidth_with_overshoot


class Args(object):
    resistance_mohm = 120.0
    inductance_uh = 45.0
    ke = 0.00584
    inertia = 5.0e-6
    friction = 1.0e-6
    vdc = 16.8
    pole_pairs = 7
    label = "same as 2207-drone"


custom = motor_from_args(Args())
for key in ("R", "L", "kt", "J", "B", "vmax"):
    check("tune motor %s matches the example" % key,
          abs(custom[key] - m[key]) <= 1e-12 * max(abs(m[key]), 1e-12),
          "%r vs %r" % (custom[key], m[key]))

# 10. a smaller bus cannot buy a higher bandwidth
low_bus = dict(custom, vdc_v=8.5, vmax=8.5 / 3 ** 0.5)
check("a smaller bus cannot buy a higher bandwidth",
      (max_bandwidth_with_overshoot(low_bus)["bandwidth_hz"] or 0.0)
      <= (max_bandwidth_with_overshoot(custom)["bandwidth_hz"] or 0.0))

# 11. the coupled simulation settles where the plant equations say it should
hub = motor_mod.get("5065-hub")
ceiling = coupling.max_electrical_hz(hub, 5.0)
for frac in (0.25, 0.5, 0.75):
    f = ceiling * frac
    r = coupling.simulate(hub, 1000.0, iq_ref=5.0, we_hz=f, t_end=0.025)
    # against the current the loop actually reached, not the reference: near the bus
    # ceiling the q axis falls a little short and the d-axis steady state follows it down
    want = coupling.steady_state_d_current(hub, r["iq_final"], 2 * math.pi * f)
    check("d-axis current follows we*L*iq/R at %.0f Hz" % f,
          abs(r["id_final"] - want) <= 0.02 * abs(want) + 0.02,
          "%.2f vs %.2f" % (r["id_final"], want))

# 12. decoupling actually holds the d axis
r = coupling.simulate(hub, 1000.0, iq_ref=5.0, we_hz=ceiling * 0.5, t_end=0.025, decoupled=True)
check("decoupling holds id near zero", abs(r["id_final"]) < 0.1, r["id_final"])

# 13. with no speed there is no coupling at all
r = coupling.simulate(hub, 1000.0, iq_ref=5.0, we_hz=0.0, t_end=0.025)
check("no speed, no d-axis current", abs(r["id_final"]) < 1e-9, r["id_final"])

# 14. the bus ceiling falls as the current reference rises
check("a bigger current reference lowers the ceiling",
      coupling.max_electrical_hz(hub, 10.0) < coupling.max_electrical_hz(hub, 2.0))

# 15. a clean measurement has no ripple
rep_clean = sensing.report(motor_mod.get("2207-drone"), "2207-drone", bandwidth_hz=700.0, noise_a=0.0)
check("no noise, no ripple", rep_clean["rows"][0]["ripple_a"] < 1e-3,
      rep_clean["rows"][0]["ripple_a"])

# 16. more noise, more ripple
r_low = sensing.one(motor_mod.get("2207-drone"), 700.0, None, noise_a=0.1)
r_high = sensing.one(motor_mod.get("2207-drone"), 700.0, None, noise_a=0.6)
check("ripple grows with the noise", r_high["ripple_a"] > 3 * r_low["ripple_a"],
      "%.3f vs %.3f A" % (r_high["ripple_a"], r_low["ripple_a"]))

# 17. the filter buys ripple and pays phase margin
rep = sensing.report(motor_mod.get("2207-drone"), "2207-drone", bandwidth_hz=700.0)
none_row, slow_row = rep["rows"][0], rep["rows"][-1]
check("filtering cuts the ripple", slow_row["ripple_a"] < 0.7 * none_row["ripple_a"],
      "%.3f vs %.3f A" % (slow_row["ripple_a"], none_row["ripple_a"]))
check("filtering costs phase margin",
      slow_row["phase_margin_deg"] < none_row["phase_margin_deg"] - 20.0,
      "%.1f vs %.1f deg" % (slow_row["phase_margin_deg"], none_row["phase_margin_deg"]))

# 18. the margin falls monotonically as the filter slows down
pms = [r["phase_margin_deg"] for r in rep["rows"]]
check("margin falls as the filter corner falls", all(b <= a + 1e-9 for a, b in zip(pms, pms[1:])),
      " ".join("%.0f" % p for p in pms))

# 19. the closed-form base speed agrees with a numeric scan of the voltage
hub_motor = motor_mod.get("5065-hub")
we_exact = fw.max_we_without_field_weakening(hub_motor, 5.0)
scan = None
for k in range(4001):
    we = we_exact * 0.9 * (1.3 ** (k / 4000.0))
    if fw.voltage(hub_motor, 0.0, 5.0, we)["fits"]:
        scan = we
check("base speed matches a numeric scan", scan is not None and abs(scan / we_exact - 1) < 0.01,
      "%.1f vs %.1f rad/s" % (scan or 0, we_exact))

# 20. field weakening never costs speed, and the id it uses is inside the current circle
for name in ("5065-hub", "2207-drone", "servo-small"):
    mo = motor_mod.get(name)
    base = fw.max_we_without_field_weakening(mo, 5.0)
    top = fw.max_we_with_field_weakening(mo, 5.0, 10.0)
    check("%s: field weakening extends the speed" % name, top >= base - 1e-9,
          "%.1f -> %.1f Hz" % (base / 6.283185, top / 6.283185))
    id_top = fw.best_id(mo, 5.0, top, 10.0)
    check("%s: id stays inside the current circle" % name,
          -1e-9 <= -id_top <= (10.0 ** 2 - 25.0) ** 0.5 + 1e-9,
          "%+.3f A" % id_top)

# 21. more current headroom buys more speed
small = fw.report(motor_mod.get("5065-hub"), "hub", iq_a=5.0, imax_a=6.0)
big = fw.report(motor_mod.get("5065-hub"), "hub", iq_a=5.0, imax_a=20.0)
check("more headroom, more field weakening", big["top_hz"] > small["top_hz"],
      "%.0f vs %.0f Hz" % (big["top_hz"], small["top_hz"]))

# 22. the conservative linear estimate is below the exact root, which is what the coupling sweep used
for name in ("5065-hub", "2207-drone"):
    mo = motor_mod.get(name)
    exact = fw.max_we_without_field_weakening(mo, 5.0)
    linear = fw.linear_estimate_we(mo, 5.0)
    check("%s: the linear estimate is the conservative one" % name, linear < exact,
          "%.1f vs %.1f rad/s" % (linear, exact))

# 23. a clean recording gives back the resistance and the inductance it was made with
rec = autotune.record_step(m, noise_a=0.0, quant_a=autotune.QUANT_A, seed=0)
fit = autotune.fit_step(rec, delay_samples=2.0)
check("autotune: R from a clean step", abs(fit["R_ohm"] - m["R"]) / m["R"] < 0.002,
      "%.5f vs %.5f ohm" % (fit["R_ohm"], m["R"]))
check("autotune: L from a clean step", abs(fit["L_h"] - m["L"]) / m["L"] < 0.01,
      "%.1f vs %.1f uH" % (fit["L_uh"], m["L"] * 1e6))

# 24. the recording carries the applied delay, so a fit that searches for it loses precision:
# the delay and the time constant trade against each other, and noise exploits the freedom
free_err, fixed_err = [], []
for seed in range(6):
    rec = autotune.record_step(m, noise_a=0.1, quant_a=autotune.QUANT_A, seed=seed)
    a = autotune.fit_step(rec)
    b = autotune.fit_step(rec, delay_samples=2.0)
    free_err.append(abs(a["L_h"] - m["L"]))
    fixed_err.append(abs(b["L_h"] - m["L"]))
free_med = sorted(free_err)[len(free_err) // 2]
fixed_med = sorted(fixed_err)[len(fixed_err) // 2]
check("autotune: fixing the delay beats searching for it", fixed_med < free_med,
      "%.2f vs %.2f uH median error" % (fixed_med * 1e6, free_med * 1e6))

# 25. a loop designed from the fitted parameters behaves like one designed from the true ones
rec = autotune.record_step(m, noise_a=autotune.NOISE_A, quant_a=autotune.QUANT_A, seed=3)
fit = autotune.fit_step(rec, delay_samples=2.0)
cost = autotune.closed_loop_cost(fit, m, 800.0)
check("autotune: the fitted design lands on the true plant",
      abs(cost["overshoot_pp"]) < 1.5,
      "overshoot %.2f -> %.2f%%" % (cost["true"]["overshoot_pct"], cost["fitted"]["overshoot_pct"]))

# 26. the method trusts the commanded voltage, so a bus that is 5% high reads as 5% low resistance
nominal = min(m["vmax"], m["R"] * autotune.I_STEP_A)
rec = autotune.record_step(m, v_step_v=nominal * 1.05, noise_a=0.0, quant_a=0.0, seed=0)
rec["v_step_v"] = nominal          # the fitter only knows what was commanded, not what was applied
bias = autotune.fit_step(rec, delay_samples=2.0)
err_pct = (bias["R_ohm"] - m["R"]) / m["R"] * 100.0
check("autotune: a 5% voltage error shows as -4.8% in R", -5.6 < err_pct < -4.0,
      "%.2f%%" % err_pct)

# 27. back-calculation trades overshoot for settling time against conditional integration
m20 = motor_mod.get("2207-drone")
pi20 = loops.current_pi(m20, 1000.0)
tt = pi20["Kp"] / pi20["Ki"]
runs = {}
for key, aw, tracking in (("none", False, None), ("cond", True, None),
                          ("back", "backcalc", tt)):
    run = sim.sim_current_step(m20, 1000.0, i_ref=20.0, t_end=0.004, vmax=4.9,
                               anti_windup=aw, tracking_s=tracking)
    sm = metrics.step_metrics(run["trace"], "i", 20.0)
    runs[key] = {"over": sm["overshoot_pct"], "settle": sm["settling_s"],
                 "peak": max(p["i"] for p in run["trace"]),
                 "u_max": max(p["u"] for p in run["trace"])}
check("backcalc settles faster than conditional",
      runs["back"]["settle"] < runs["cond"]["settle"],
      "%.2f vs %.2f ms" % (runs["back"]["settle"] * 1000, runs["cond"]["settle"] * 1000))
check("backcalc overshoots more than conditional",
      runs["back"]["over"] > runs["cond"]["over"],
      "%.1f vs %.1f %%" % (runs["back"]["over"], runs["cond"]["over"]))
check("no anti-windup is the worst of the three",
      runs["none"]["over"] > runs["back"]["over"] and runs["none"]["peak"] > runs["back"]["peak"],
      "%.1f%% peak %.2f A" % (runs["none"]["over"], runs["none"]["peak"]))
check("the integrator winds up furthest with no anti-windup",
      runs["none"]["u_max"] > runs["back"]["u_max"] > runs["cond"]["u_max"],
      "%.2f / %.2f / %.2f A" % (runs["none"]["u_max"], runs["back"]["u_max"], runs["cond"]["u_max"]))

# 28. the tracking time constant walks the trade: short is conditional, long is nothing at all
overs = []
for mult in (0.1, 1.0, 4.0):
    run = sim.sim_current_step(m20, 1000.0, i_ref=20.0, t_end=0.004, vmax=4.9,
                               anti_windup="backcalc", tracking_s=mult * tt)
    overs.append(metrics.step_metrics(run["trace"], "i", 20.0)["overshoot_pct"])
check("a longer tracking time constant overshoots more",
      overs[0] < overs[1] < overs[2], ["%.1f%%" % o for o in overs])
check("very short tracking looks like conditional integration", overs[0] < 0.5,
      "%.1f%%" % overs[0])

# 29a. clamping the current lowers the peak and holds the current at the limit
m20b = motor_mod.get("2207-drone")
free_run = sim.sim_current_step(m20b, 1000.0, i_ref=20.0, t_end=0.004, vmax=4.9,
                                anti_windup="backcalc")
clamped = sim.sim_current_step(m20b, 1000.0, i_ref=20.0, t_end=0.004, vmax=4.9,
                               anti_windup="backcalc", current_limit_a=10.0)
peak_free = max(p["i"] for p in free_run["trace"])
peak_clamped = max(p["i"] for p in clamped["trace"])
check("clamping the current lowers the peak", peak_clamped < peak_free,
      "%.2f vs %.2f A" % (peak_clamped, peak_free))
check("the clamped run settles on the limit", abs(clamped["trace"][-1]["i"] - 10.0) < 0.05,
      "%.3f A" % clamped["trace"][-1]["i"])

# 29b. and it cannot beat the physical bound: the winding integrates vmax*Td/L during the delay
bound = sim.unavoidable_overshoot_a(m20b, vmax=4.9, delay_samples=2, fsw=20000.0)
check("the bound is vmax*Td/L", abs(bound - 4.9 * (2 / 20000.0) / m20b["L"]) < 1e-9, "%.2f A" % bound)
check("the clamped peak stays inside limit + bound", peak_clamped <= 10.0 + bound + 0.05,
      "%.2f vs %.2f A" % (peak_clamped, 10.0 + bound))
check("the clamped peak is not far below the bound either", peak_clamped > 10.0 + 0.5 * bound,
      "%.2f A" % peak_clamped)

# 29. the trace carries the integrator, so the figure can show what it does
check("the current trace records the integrator",
      all("u" in p for p in run["trace"]) and len(run["trace"]) > 10)

# 30. the cascade ratio: margin falls as the loops approach each other, and it falls monotonically
rep = cascade.report(motor_mod.get("2207-drone"), "2207-drone", current_bandwidth_hz=1000.0,
                     ratios=(1.0, 2.0, 3.0, 5.0, 10.0, 20.0))
pms = [r["phase_margin_deg"] for r in rep["rows"]]
check("a closer cascade ratio costs phase margin", pms[0] < pms[1] < pms[2] < pms[3] < pms[4] < pms[5],
      ["%.1f" % p for p in pms])
check("the 10:1 design rule keeps a healthy margin", pms[4] > 70.0, "%.1f deg" % pms[4])
check("parity between the loops is marginal, not unstable", 15.0 < pms[0] < 40.0, "%.1f deg" % pms[0])

# 31. the time domain disagrees with the margin about how much the ratio matters: a faster outer loop
# rejects the load step better, even as its margin falls
dips = [r["load_dip_pct"] for r in rep["rows"]]
check("a slower speed loop loses more speed to the same load step", dips[-1] > dips[3] > dips[0],
      ["%.1f%%" % d for d in dips])

# 32. the current limit clamps the reference, so the current overshoots it at every ratio
peaks = [r["peak_current_a"] for r in rep["rows"]]
check("the peak current is above the reference limit at every ratio", min(peaks) > 10.0,
      "min %.2f A" % min(peaks))

# 33. the d axis: the default is still the single-axis model, so every committed result stands
one_axis = sim.sim_speed_step(m, 1000.0, 40.0, w_ref=300.0, t_end=0.05, i_max=4.0)
check("the default speed step is still single-axis", one_axis["two_axis"] is False
      and "id" not in one_axis["trace"][-1], str(one_axis["two_axis"]))

# 34. wiring check: with a d PI holding id at zero, the two-axis plant reproduces the q-only one
kw = dict(w_ref=300.0, t_end=0.30, i_max=4.0, load_torque_step=0.020)
q_only = sim.sim_speed_step(m, 1000.0, 40.0, **kw)["trace"][-1]
dec = sim.sim_speed_step(m, 1000.0, 40.0, two_axis=True, d_control="pi", **kw)["trace"][-1]
check("a d PI makes the two-axis plant agree with the single-axis one",
      abs(dec["w"] - q_only["w"]) < 0.5 and abs(dec["id"]) < 0.02,
      "%.1f vs %.1f rad/s, id %.3f" % (q_only["w"], dec["w"], dec["id"]))

# 35. left alone, the d current settles where the plant equations say it does
drift = sim.sim_speed_step(m, 1000.0, 40.0, w_ref=300.0, t_end=0.30, i_max=6.0,
                           load_torque_step=0.020, two_axis=True)["trace"][-1]
predicted = coupling.steady_state_d_current(m, drift["i"], m["pole_pairs"] * drift["w"])
check("the uncontrolled d current settles at we L iq / R", drift["id"] > 1.0
      and abs(drift["id"] - predicted) < 0.35 * abs(predicted),
      "%.2f A, plant says %.2f" % (drift["id"], predicted))

# 36. the limit is on the vector, so the q axis cannot spend the d axis's current as well. The
# reference is clamped, not the current: the same overshoot the single-axis model has against iq
# shows up here against the vector magnitude, so the check is on the settling point and on the size
# of the overshoot rather than on the peak.
settled, peaks = [], []
for d_control in ("none", "pi"):
    tr = sim.sim_speed_step(m, 1000.0, 40.0, w_ref=300.0, t_end=0.20, i_max=3.6,
                            load_torque_step=0.020, two_axis=True,
                            d_control=d_control)["trace"]
    mags = [(p["i"] ** 2 + p["id"] ** 2) ** 0.5 for p in tr]
    settled.append(mags[-1])
    peaks.append(max(mags))
check("the two-axis runs settle on the vector current limit", max(settled) <= 3.6 * 1.01,
      ["%.3f A" % v for v in settled])
check("the vector current overshoots the limit by less than 40%", max(peaks) < 3.6 * 1.4,
      ["%.2f A" % v for v in peaks])

# 37. and the whole point: what the single-axis model cannot see
rep_speed = coupling.speed_comparison(m)
one, drift_case, fixed = rep_speed["cases"]
check("the missing d axis costs speed at the current limit",
      drift_case["final_w"] < one["final_w"] - 5.0,
      "%.1f vs %.1f rad/s" % (drift_case["final_w"], one["final_w"]))
check("the missing d axis costs copper loss too",
      drift_case["copper_loss_w"] > one["copper_loss_w"],
      "%.2f vs %.2f W" % (drift_case["copper_loss_w"], one["copper_loss_w"]))
check("decoupling recovers the single-axis answer", abs(fixed["final_w"] - one["final_w"]) < 0.5,
      "%.1f vs %.1f rad/s" % (fixed["final_w"], one["final_w"]))
check("the speed comparison renders a table", "copper loss" in coupling.speed_markdown(rep_speed)
      and "no d controller" in coupling.speed_markdown(rep_speed))

# 38. how the gap closes as the current limit opens: the drift costs speed only while the budget binds
sweep = coupling.limit_sweep(m)
shortfalls = [r["shortfall_pct"] for r in sweep["rows"]]
check("a tighter current limit makes the missing d axis cost more speed",
      shortfalls[0] > shortfalls[2] > 0.0,
      ["%.1f%%" % v for v in shortfalls])
check("the shortfall goes to zero once the budget is loose enough", min(shortfalls) <= 1.0,
      "min %.1f%%" % min(shortfalls))
safe = sweep["safe_from_a"]
at_safe = next(r for r in sweep["rows"] if r["i_max_a"] == safe)
check("at the safe limit the two runs reach the same speed",
      abs(at_safe["no_d_control_w"] - at_safe["single_axis_w"]) < 0.5,
      "%.1f vs %.1f rad/s" % (at_safe["no_d_control_w"], at_safe["single_axis_w"]))
check("the drift still costs copper loss where it costs no speed",
      at_safe["copper_loss_w"] > at_safe["single_axis_loss_w"],
      "%.2f vs %.2f W" % (at_safe["copper_loss_w"], at_safe["single_axis_loss_w"]))
check("the limit sweep renders a table", "copper loss" in coupling.limit_sweep_markdown(sweep)
      and "%.1f A" % safe in coupling.limit_sweep_markdown(sweep))

# 39. the design table in the README is a claim about 36 numbers, so it is checked against the code
from focsim.__main__ import design_one
readme_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "README.md")
readme = open(readme_path).read()
table = readme[readme.index("## Design table"):readme.index("The servo row carries a warning")]
rows_md = [l for l in table.splitlines() if l.startswith("|")][2:]
mismatches = []
checked = 0
for line in rows_md:
    cells = [c.strip() for c in line.strip("|").split("|")]
    name = cells[0]
    match = next((k for k in motor_mod.EXAMPLES if motor_mod.EXAMPLES[k]["label"].startswith(name)),
                 None)
    if match is None:
        mismatches.append("%s: no motor with that label" % name)
        continue
    d = design_one(match)
    mo, ci = d["motor"], d["current_loop"]
    want = [
        ("R mOhm", cells[1], mo["R_ohm"] * 1000.0),
        ("L uH", cells[2], mo["L_uh"]),
        ("ke", cells[3], mo["ke"]),
        ("Vdc", cells[4], float(mo["vdc_v"])),
        ("bw", cells[5].replace(" Hz", ""), ci["design_bandwidth_hz"]),
        ("Kp", cells[6], ci["Kp_v_per_a"]),
        ("Ki", cells[7], ci["Ki_v_per_a_s"]),
        ("PM ideal", cells[8].replace(" deg", ""), ci["phase_margin_ideal_deg"]),
        ("PM with delay", cells[9].replace(" deg", ""), ci["phase_margin_deg"]),
        ("rise", cells[10].replace(" us", ""), ci["rise_s"] * 1e6),
        ("overshoot", cells[11].replace("%", ""), ci["overshoot_pct"]),
        ("max bw", cells[12].split(" ")[0],
         ci["max_bandwidth_10pct_overshoot"]["bandwidth_hz"]),
    ]
    for label, printed, actual in want:
        checked += 1
        try:
            pv = float(printed)
        except ValueError:
            mismatches.append("%s %s: %r is not a number" % (name, label, printed))
            continue
        # the README rounds, so compare at the precision it prints: half a unit in the last place
        decimals = len(printed.split(".")[1]) if "." in printed else 0
        tol = 0.505 * 10.0 ** (-decimals)
        if abs(pv - float(actual)) > tol:
            mismatches.append("%s %s: README %s, code %.4f" % (name, label, printed, actual))
    if ("voltage limited" in cells[12]) != bool(ci["max_bandwidth_10pct_overshoot"]["voltage_limited"]):
        mismatches.append("%s max bw: the voltage-limited note disagrees with the code" % name)
check("the README design table matches the code", not mismatches,
      "%d numbers checked, %s" % (checked, mismatches[:6]))

# 40. a stale speed measurement costs overshoot, and the cost grows with the loop's bandwidth
delay = cascade.speed_delay_sweep(m, bandwidths=(40.0, 320.0), delay_ms=2.0)
costs = [r["cost_pct"] for r in delay["rows"]]
check("a stale speed measurement costs overshoot", costs[-1] > 3.0, "%.1f points" % costs[-1])
check("the cost grows with the speed bandwidth", costs[-1] > costs[0],
      ["%.1f" % c for c in costs])
clean = cascade.speed_delay_sweep(m, bandwidths=(80.0,), delay_ms=0.0)
check("no delay reproduces the clean run", abs(clean["rows"][0]["cost_pct"]) < 1e-9,
      "%.3f" % clean["rows"][0]["cost_pct"])
check("the delay sweep renders a table",
      "stale" in cascade.speed_delay_markdown(delay)
      and "speed-loop periods" in cascade.speed_delay_markdown(delay))

# 41. the standstill assumption is load bearing: off it the fit refuses rather than biasing R
still = autotune.fit_step(autotune.record_step(m))
check("at standstill the fit recovers R", still is not None
      and abs(still["R_ohm"] - m["R_ohm"]) / m["R_ohm"] < 0.01,
      "%.4f vs %.4f" % (still["R_ohm"], m["R_ohm"]) if still else "no fit")
running = {we: autotune.fit_step(autotune.record_step(m, we_rad_s=we))
           for we in (200.0, 700.0)}
check("off standstill the fit returns nothing rather than a biased R",
      all(v is None for v in running.values()),
      {k: ("fit" if v else "none") for k, v in running.items()})
check("the recording says which frequency it was made at",
      autotune.record_step(m, we_rad_s=700.0)["we_rad_s"] == 700.0
      and autotune.record_step(m)["we_rad_s"] == 0.0)

# the CLI has to reach the standstill refusal too, not just the library
import argparse as _argparse
from focsim import __main__ as _cli


def _autotune_args(we_hz, motors=("2207-drone",)):
    return _argparse.Namespace(we_hz=we_hz, motors=list(motors), noise=[0.0], json=False,
                               bandwidth=800.0, seeds=10)


_cli_rows = _cli.cmd_autotune(_autotune_args([0.0, 200.0]))
check("the CLI fits a standstill step", _cli_rows[0]["fit"] and abs(_cli_rows[0]["R_ohm"] - 0.12) < 0.002,
      _cli_rows[0])
check("and the same step at 200 Hz comes back with no fit",
      not _cli_rows[1]["fit"] and _cli_rows[1]["R_ohm"] is None, _cli_rows[1])
_cli_turning = _cli.cmd_autotune(_autotune_args([0.0, 700.0], motors=("5065-hub",)))
check("the CLI recording reports the frequency it was made at",
      all(abs(r["recording_we_hz"] - r["we_hz"]) < 1e-9 for r in _cli_turning),
      [(r["we_hz"], r["recording_we_hz"]) for r in _cli_turning])

# the coupled fit: the same recording, a model that keeps the d axis
_mo = motor_mod.EXAMPLES["2207-drone"]
_rec700 = autotune.record_step(_mo, noise_a=0.05, seed=3, we_rad_s=700.0 * 2.0 * math.pi)
_c700 = autotune.fit_step_coupled(_rec700, _mo["ke"])
check("the coupled fit recovers R at 700 Hz within 1%",
      abs(_c700["R_ohm"] - _mo["R_ohm"]) / _mo["R_ohm"] < 0.01, _c700["R_ohm"])
check("and L within 2%",
      abs(_c700["L_h"] - _mo["L_uh"] * 1e-6) / (_mo["L_uh"] * 1e-6) < 0.02, _c700["L_h"] * 1e6)
_rec200 = autotune.record_step(_mo, noise_a=0.05, seed=4, we_rad_s=200.0 * 2.0 * math.pi)
check("where the first-order fit refuses, the coupled one still answers",
      autotune.fit_step(_rec200) is None
      and abs(autotune.fit_step_coupled(_rec200, _mo["ke"])["R_ohm"] - _mo["R_ohm"])
      / _mo["R_ohm"] < 0.01)

# 41. what the control rate costs: the README table, the committed file and the code agree
from focsim.__main__ import rate_sweep
_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_sweep = rate_sweep(motor_mod.get("2207-drone"))
_bw = [r["bandwidth_hz"] for r in _sweep["rows"]]
check("halving the control rate halves the loop that can be closed",
      _bw[1] <= 0.6 * _bw[0] and _bw[2] <= 0.6 * _bw[1] and _bw[3] <= 0.7 * _bw[2],
      ["%.0f" % b for b in _bw])
check("and the delay-bandwidth product stays near 0.07",
      all(0.05 <= r["delay_bandwidth_product"] <= 0.09 for r in _sweep["rows"]),
      ["%.3f" % r["delay_bandwidth_product"] for r in _sweep["rows"]])
_committed = json.load(open(os.path.join(_root, "results", "rate_sweep.json")))
check("the committed rate sweep is the one the code runs",
      [(r["fsw_hz"], r["bandwidth_hz"]) for r in _committed["rows"]]
      == [(r["fsw_hz"], r["bandwidth_hz"]) for r in _sweep["rows"]],
      [r["bandwidth_hz"] for r in _committed["rows"]])
_sec = readme[readme.index("### What the control rate costs"):readme.index("Bandwidth is not the only thing")]
_rows = [l for l in _sec.splitlines() if l.startswith("|")][2:]
check("the README rate table has one row per control rate", len(_rows) == len(_committed["rows"]),
      len(_rows))
_bad = []
for line, row in zip(_rows, _committed["rows"]):
    cells = [c.strip() for c in line.strip("|").split("|")]
    pairs = [("fsw kHz", cells[0].replace(" kHz", ""), row["fsw_hz"] / 1000.0),
             ("delay us", cells[1].replace(" us", ""), row["delay_us"]),
             ("bandwidth Hz", cells[2].replace(" Hz", ""), row["bandwidth_hz"]),
             ("margin deg", cells[3].replace(" deg", ""), row["phase_margin_deg"]),
             ("product", cells[4], row["delay_bandwidth_product"])]
    for label, printed, actual in pairs:
        dec = len(printed.split(".")[1]) if "." in printed else 0
        if abs(float(printed) - float(actual)) > 0.505 * 10.0 ** (-dec):
            _bad.append("%s %s: README %s, code %.4f" % (label, cells[0], printed, actual))
check("the README rate table matches the committed sweep", not _bad, _bad[:4])
_ov100 = sim.unavoidable_overshoot_a(motor_mod.get("2207-drone"), delay_samples=2, fsw=20000.0)
_ov800 = sim.unavoidable_overshoot_a(motor_mod.get("2207-drone"), delay_samples=2, fsw=2500.0)
check("the peak a clamp cannot prevent scales with the delay",
      abs(_ov800 / _ov100 - 8.0) < 0.01 and 21.0 < _ov100 < 22.0,
      "%.1f A at 100 us, %.0f A at 800 us" % (_ov100, _ov800))
check("and the README quotes those two currents",
      "21.6 A at 100 us" in readme and "172 A at 800 us" in readme)


# 42. ke is V per mechanical rad/s: the steady-state modules and the simulation must agree on it
# (an earlier version of fieldweakening and coupling multiplied it by the electrical frequency, which
# overstated the back-EMF by the pole-pair count and put the base speed seven times too low)
_convention_bad = []
for _name in sorted(motor_mod.EXAMPLES):
    _mo = motor_mod.get(_name)
    _p = _mo["pole_pairs"]
    _wm = 300.0                      # mechanical rad/s
    _we = _p * _wm                   # the electrical frequency that goes with it
    _v = fw.voltage(_mo, 0.0, 2.0, _we)
    # vq = R iq + we L id + ke wm, with id = 0, so the back-EMF term is ke times mechanical speed
    if abs(_v["vq"] - (_mo["R"] * 2.0 + _mo["ke"] * _wm)) > 1e-9:
        _convention_bad.append((_name, _v["vq"], _mo["R"] * 2.0 + _mo["ke"] * _wm))
check("the steady-state voltage uses ke per mechanical rad/s", not _convention_bad,
      _convention_bad)

_mo = motor_mod.get("5065-hub")
_we_base = fw.max_we_without_field_weakening(_mo, 5.0)
check("the base speed is the exact root, so the bus is used up there",
      abs(fw.voltage(_mo, 0.0, 5.0, _we_base)["mag"] - _mo["vmax"]) < 1e-6 * _mo["vmax"],
      fw.voltage(_mo, 0.0, 5.0, _we_base)["mag"])
_wrong = dict(_mo)
_wrong["ke"] = _mo["ke"] * _mo["pole_pairs"]
check("the electrical convention this package used to have was pole_pairs too low",
      fw.max_we_without_field_weakening(_wrong, 5.0) < _we_base / 3.0,
      (fw.max_we_without_field_weakening(_wrong, 5.0), _we_base))
check("and the coupling bus ceiling is the same root, linearly estimated",
      abs(coupling.max_electrical_hz(_mo, 5.0) - fw.linear_estimate_we(_mo, 5.0) / (2 * math.pi))
      < 1e-9)

print()
if fails:
    print("%d failure(s)" % len(fails))
    sys.exit(1)
print("all tests passed")
