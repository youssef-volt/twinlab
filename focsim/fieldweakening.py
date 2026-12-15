"""Field weakening: how much speed a negative d-axis current buys, and what it costs.

The current loop holds iq and the voltage stays inside the bus until the back-EMF uses it all up.
Past that point the drive is voltage-limited: the q axis cannot follow its reference any more, and
the speed stops rising. A negative d-axis current pushes flux out of the machine, which lowers the
back-EMF at the same speed, and that is field weakening.

This module answers the question with the steady-state dq equations rather than a slogan:

    vd = R id - we L iq
    vq = R iq + we L id + (ke / p) we
    |v| = sqrt(vd^2 + vq^2) <= vmax,   id^2 + iq^2 <= imax^2

`ke` is V per *mechanical* rad/s, as `motor.py` documents and the simulations use, so the back-EMF
at an electrical frequency `we` is `ke * we / p`, where p is the pole-pair count. An earlier version
of this module used `ke * we` and was wrong by exactly p, which put the base speed seven times too
low on the three example motors; `test_the_two_ke_conventions_agree` now pins the two together.

Two speeds come out. The first is where the bus runs out with id = 0. The second is the highest
speed for which any id inside the current circle still fits the voltage, which is a one-dimensional
search because the voltage magnitude is a quadratic in id with a closed-form minimum.

The example motors have small inductance for their back-EMF constant, so the answer here is a few
percent, not the factor of two a textbook chapter suggests. That is the number this reports.
"""
import math

#: example current headroom used when a caller does not give one, A
IMAX_A = 10.0


def kel(motor):
    """The back-EMF constant per *electrical* rad/s, V s/rad: ke is per mechanical rad/s."""
    return motor["ke"] / motor.get("pole_pairs", 7)


def voltage(motor, id_a, iq_a, we_rad_s, vmax=None):
    """Steady-state dq voltage at this operating point, and whether it fits the bus."""
    R, L, ke = motor["R"], motor["L"], kel(motor)
    vmax = motor["vmax"] if vmax is None else vmax
    vd = R * id_a - we_rad_s * L * iq_a
    vq = R * iq_a + we_rad_s * L * id_a + ke * we_rad_s
    mag = math.hypot(vd, vq)
    return {"vd": vd, "vq": vq, "mag": mag, "vmax": vmax, "fits": mag <= vmax}


def max_we_without_field_weakening(motor, iq_a, vmax=None):
    """Highest electrical speed with id = 0: (we L iq)^2 + (R iq + ke we)^2 = vmax^2.

    This is the exact root, not the linear sum of the two voltage terms, so it is slightly higher
    than the conservative estimate the coupling sweep uses.
    """
    R, L, ke = motor["R"], motor["L"], kel(motor)
    vmax = motor["vmax"] if vmax is None else vmax
    a = (L * iq_a) ** 2 + ke ** 2
    b = 2.0 * R * iq_a * ke
    c = (R * iq_a) ** 2 - vmax ** 2
    disc = b * b - 4.0 * a * c
    if disc < 0 or a <= 0:
        return 0.0
    return (-b + math.sqrt(disc)) / (2.0 * a)


def linear_estimate_we(motor, iq_a, vmax=None):
    """The conservative estimate: R iq + we (L iq + ke) = vmax, i.e. the terms added not squared."""
    vmax = motor["vmax"] if vmax is None else vmax
    return (vmax - motor["R"] * iq_a) / (kel(motor) + motor["L"] * iq_a)


def best_id(motor, iq_a, we_rad_s, imax_a=IMAX_A, vmax=None):
    """The d-axis current that minimises the voltage magnitude, inside the current circle."""
    R, L, ke = motor["R"], motor["L"], kel(motor)
    id_floor = -math.sqrt(max(imax_a ** 2 - iq_a ** 2, 0.0))
    if we_rad_s <= 0:
        return 0.0
    a = we_rad_s * L * iq_a                 # the constant part of vd
    b = R * iq_a + ke * we_rad_s            # the constant part of vq
    c = we_rad_s * L                        # the id coefficient in vq
    id_star = (R * a - c * b) / (R * R + c * c)
    return float(min(0.0, max(id_floor, id_star)))


def max_we_with_field_weakening(motor, iq_a, imax_a=IMAX_A, vmax=None, iterations=80):
    """Highest electrical speed that still fits the bus with the best id the current circle allows."""
    vmax = motor["vmax"] if vmax is None else vmax
    lo = 0.0
    hi = max_we_without_field_weakening(motor, iq_a, vmax) * 8.0 + 1.0
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        id_a = best_id(motor, iq_a, mid, imax_a, vmax)
        if voltage(motor, id_a, iq_a, mid, vmax)["fits"]:
            lo = mid
        else:
            hi = mid
    return lo


def point(motor, iq_a, we_hz, imax_a=IMAX_A, vmax=None):
    """One operating point: the id that fits, the voltage it uses, and the speed in rpm."""
    we = 2.0 * math.pi * we_hz
    id_a = best_id(motor, iq_a, we, imax_a, vmax)
    v = voltage(motor, id_a, iq_a, we, vmax)
    poles = motor.get("pole_pairs", 7)
    return {"we_hz": we_hz, "id_a": id_a, "iq_a": iq_a, "voltage_v": v["mag"],
            "voltage_pct": 100.0 * v["mag"] / v["vmax"], "fits": v["fits"],
            "mech_rpm": we_hz * 60.0 / poles}


def sweep(motor, iq_a=5.0, imax_a=IMAX_A, vmax=None, fractions=None):
    """Voltage use and the id it needs, from the base speed out past the field-weakened ceiling.

    The rows are fractions of the base speed. By default they span the range this motor actually
    has - base to ceiling - with the last one just past the ceiling, so the table shows where it
    stops fitting instead of five rows that all fit.
    """
    base = max_we_without_field_weakening(motor, iq_a, vmax) / (2.0 * math.pi)
    top = max_we_with_field_weakening(motor, iq_a, imax_a, vmax) / (2.0 * math.pi)
    if fractions is None:
        span = (top / base - 1.0) if base else 0.0
        fractions = tuple(1.0 + span * t for t in (0.0, 0.3, 0.6, 0.9, 1.02))
    rows = []
    for f in fractions:
        hz = base * f
        rows.append(point(motor, iq_a, hz, imax_a, vmax))
    return {"base_hz": base, "top_hz": top, "rows": rows}


def report(motor, name=None, iq_a=5.0, imax_a=IMAX_A, vmax=None):
    sw = sweep(motor, iq_a, imax_a, vmax)
    base, top = sw["base_hz"], sw["top_hz"]
    linear = linear_estimate_we(motor, iq_a, vmax) / (2.0 * math.pi)
    id_top = best_id(motor, iq_a, 2.0 * math.pi * top, imax_a, vmax)
    return {"motor": name, "iq_a": iq_a, "imax_a": imax_a,
            "vmax_v": vmax if vmax is not None else motor["vmax"],
            "pole_pairs": motor.get("pole_pairs", 7),
            "base_hz": base, "top_hz": top, "linear_estimate_hz": linear,
            "gain_pct": 100.0 * (top / base - 1.0) if base else None,
            "id_at_top_a": id_top, "rows": sw["rows"]}


def to_markdown(rep):
    lines = ["%s: iq %.1f A, %.1f A of current headroom, bus %.1f V." % (
        rep["motor"] or "the motor", rep["iq_a"], rep["imax_a"], rep["vmax_v"]), "",
        "| electrical speed | mechanical speed | id needed | bus used | fits |",
        "| --- | --- | --- | --- | --- |"]
    for r in rep["rows"]:
        lines.append("| %.0f Hz | %.0f rpm | %+.2f A | %.0f%% | %s |" % (
            r["we_hz"], r["mech_rpm"], r["id_a"], r["voltage_pct"], "yes" if r["fits"] else "no"))
    lines.append("")
    lines.append("Base speed %.0f Hz (%.0f rpm), field-weakened ceiling %.0f Hz (%.0f rpm): "
                 "%+.1f%%, at an id of %+.2f A. The linear estimate of the base speed, which adds "
                 "the two voltage terms instead of squaring them, gives %.0f Hz."
                 % (rep["base_hz"], rep["base_hz"] * 60.0 / rep["pole_pairs"], rep["top_hz"],
                    rep["top_hz"] * 60.0 / rep["pole_pairs"], rep["gain_pct"],
                    rep["id_at_top_a"], rep["linear_estimate_hz"]))
    return "\n".join(lines)
