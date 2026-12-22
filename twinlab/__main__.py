"""Command line: run the cell, replay a fault, or rebuild the detection results."""
import argparse
import json
import os

from . import bench, detect, isolate, loadsep, twin as tw


def cmd_bench(args: argparse.Namespace) -> None:
    """The fault matrix and every README block, or one section of them.

    ``--only <section>`` writes that section's block and nothing else, which is what makes this
    generator usable in a command window: the whole thing takes about four minutes, and a section is
    seconds. A full run still does everything for anyone with a longer budget, and it fails loudly if
    a section has no block in the README, because a section that writes nothing is a check that
    cannot fail.
    """
    if args.only:
        missing = [n for n in bench.SECTIONS if not bench.replace_block(
            n, bench.section_markdown(n))] if args.only == "all" else []
        if args.only == "all":
            if missing:
                raise SystemExit("no block in the README for: %s" % ", ".join(missing))
            print("wrote %d section blocks" % len(bench.SECTIONS))
            return
        if args.only.startswith("matrix:"):
            key = args.only.split(":", 1)[1]
            row = bench.run_matrix_case(key, results=args.out)
            print("%s: %d/%d, median delay %s s" % (
                key, row["detected"], row["seeds"],
                "-" if row["median_delay_s"] is None else "%.2f" % row["median_delay_s"]))
            return
        if args.only not in bench.SECTIONS:
            raise SystemExit("no section called %r; this generator writes %s, and the matrix "
                             "case by case as matrix:<family>/<severity>"
                             % (args.only, ", ".join(sorted(bench.SECTIONS))))
        text = bench.section_markdown(args.only)
        if not bench.replace_block(args.only, text):
            raise SystemExit("no block in the README for %r" % args.only)
        print(text)
        return
    rep = bench.run_matrix()
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "detection.json"), "w") as fh:
        json.dump(rep, fh, indent=1)
    with open(os.path.join(args.out, "detection.md"), "w") as fh:
        fh.write(bench.to_markdown(rep) + "\n")
    missing = [n for n in bench.SECTIONS if not bench.replace_block(n, bench.section_markdown(n))]
    if missing:
        raise SystemExit("no block in the README for: %s" % ", ".join(missing))
    print(bench.to_markdown(rep))


def cmd_attribute(args: argparse.Namespace) -> None:
    """Which feature raises each alarm, from the committed baseline and the labelled cases."""
    with open(os.path.join(args.results, "baseline.json")) as fh:
        payload = json.load(fh)
    base = detect.Baseline(mean=payload["mean"], std=payload["std"],
                           threshold=payload["threshold"],
                           persist_frames=payload["persist_frames"])
    with open(os.path.join(args.results, "detection.json")) as fh:
        cases = json.load(fh)["cases"]
    rows = []
    for c in cases:
        fault = tw.Fault(name=c["family"], start_s=args.fault_start, **c["params"])
        frames = tw.Twin(fault=fault, sensors=tw.Sensors(seed=args.seed)).run(args.duration)
        d = detect.dominant_feature(detect.features(frames), base, args.fault_start)
        rows.append({"family": c["family"], "severity": c["severity"],
                     "at_alarm": d["at_alarm"],
                     "peak_z": d["peak_z"],
                     "delay_s": None if d["at_alarm_s"] is None
                     else round(d["at_alarm_s"] - args.fault_start, 2)})
    if args.json:
        print(json.dumps(rows, indent=1))
        return
    print("%-20s %-9s %-12s %s" % ("family", "severity", "at alarm", "delay s"))
    for r in rows:
        print("%-20s %-9s %-12s %s" % (
            r["family"], r["severity"], r["at_alarm"] or "-",
            "missed" if r["delay_s"] is None else "%.2f" % r["delay_s"]))
    won = sorted({r["at_alarm"] for r in rows if r["at_alarm"]})
    quiet = [n for n in detect.FEATURES if n not in won]
    peak = {n: 0.0 for n in detect.FEATURES}
    for r in rows:
        for n, v in r["peak_z"].items():
            peak[n] = max(peak[n], v)
    print("")
    print("%-12s %9s  %s" % ("feature", "peak z", "of the %.2f threshold" % base.threshold))
    for n in detect.FEATURES:
        print("%-12s %9.2f  %.0f%%" % (n, peak[n], 100.0 * peak[n] / base.threshold))
    print("")
    print("Features that raise an alarm somewhere in the matrix: %s." % ", ".join(won))
    if quiet:
        near = [n for n in quiet if peak[n] > base.threshold]
        dead = [n for n in quiet if peak[n] <= base.threshold]
        if near:
            print("Features that never lead but do cross the threshold: %s. They fire on cases where "
                  "another feature is louder, so on this matrix they are redundant rather than "
                  "inert." % ", ".join(near))
        if dead:
            print("Features that never reach the threshold at all: %s." % ", ".join(dead))


def cmd_onejoint(args: argparse.Namespace) -> None:
    """A bearing fault on one joint only: which residual leads, which the matrix cannot show."""
    rows = bench.one_joint_bearing(severities=tuple(args.severity),
                                  seeds=tuple(range(101, 101 + args.seeds)), joint=args.joint)
    if args.json:
        print(json.dumps(rows, indent=1))
        return
    print("Bearing fault on joint %d only: mean peak z after the fault, %d seeds per setting."
          % (args.joint, args.seeds))
    print()
    print("| severity | resid_j1 | resid_j2 | track_err | leads |")
    print("| --- | --- | --- | --- | --- |")
    for r in rows:
        print("| %.2f | %.1f | %.1f | %.1f | %s |"
              % (r["severity"], r["resid_j1"], r["resid_j2"], r["track_err"], r["leads"]))
    print()
    print("The committed bearing family applies friction to both joints. This probe changes only "
          "the selected joint and does not update the detection or isolation matrices.")


def cmd_control(args: argparse.Namespace) -> None:
    """What the healthy control actually rules out, rather than just that it saw nothing."""
    with open(os.path.join(args.results, "baseline.json")) as fh:
        threshold = json.load(fh)["threshold"]
    with open(os.path.join(args.results, "healthy.json")) as fh:
        healthy = json.load(fh)
    rows = sorted(healthy["rows"], key=lambda r: r["threshold"])
    row = next((r for r in rows if r["threshold"] >= threshold), rows[-1])
    minutes = healthy["minutes"]
    bound = detect.false_alarm_upper(row["alarms"], minutes)
    out = {
        "threshold": threshold,
        "tabulated_at": row["threshold"],
        "runs": healthy["runs"],
        "minutes": minutes,
        "alarms": row["alarms"],
        "measured_per_min": row["false_alarms_per_min"],
        "upper_95_per_min": bound,
        "upper_95_period_min": (1.0 / bound) if bound > 0 else None,
    }
    if args.json:
        print(json.dumps(out, indent=1))
        return
    print("threshold          %.2f (the calibrated one)" % threshold)
    print("healthy control    %d runs, %.1f minutes, %d alarms"
          % (healthy["runs"], minutes, row["alarms"]))
    print("measured           %.2f false alarms per minute" % row["false_alarms_per_min"])
    print("95%% upper bound    %.2f per minute, one every %.1f minutes"
          % (bound, out["upper_95_period_min"]))
    print("")
    print("Zero observed is not zero: %d alarms in %.1f minutes only excludes a rate above %.2f "
          "per minute, and the tabulated count is the one at %.2f, not at %.2f."
          % (row["alarms"], minutes, bound, row["threshold"], threshold))


def cmd_margins(args: argparse.Namespace) -> None:
    """How close the isolation calls were, from the committed runs."""
    from . import isolate
    with open(os.path.join(args.results, "baseline.json")) as fh:
        payload = json.load(fh)
    base = detect.Baseline(mean=payload["mean"], std=payload["std"],
                           threshold=payload["threshold"],
                           persist_frames=payload["persist_frames"])
    with open(os.path.join(args.results, "detection.json")) as fh:
        vectors = json.load(fh)["vectors"]
    rep = isolate.margins(vectors, base, train_seeds=args.train_seeds)
    # the same runs through the six-feature classifier this repository shipped before the mass
    # estimate joined it, so the before column is measured and not remembered
    before = isolate.margins(vectors, base, train_seeds=args.train_seeds,
                             features=detect.FEATURES)
    if args.json:
        print(json.dumps({"shipped": rep, "six_features": before}, indent=1))
        return
    print("%-18s %4s %14s %12s %14s" % ("family", "runs", "median margin", "closest call",
                                        "six features"))
    for name, row in rep["per_class"].items():
        print("%-18s %4d %14.4f %12.4f %14.4f" % (
            name, row["n"], row["median_margin"], row["min_margin"],
            before["per_class"][name]["median_margin"]))
    print("")
    print("%d held-out runs, median margin %.4f, closest %.4f." % (
        rep["runs"], rep["median_margin"], rep["min_margin"]))
    print("Six-feature classifier on the same runs: median margin %.4f, closest %.4f." % (
        before["median_margin"], before["min_margin"]))
    c = rep["closest"]
    print("The closest call was %s %s seed %d, called %s at %.4f against %s at %.4f." % (
        c["severity"], c["family"], c["seed"], c["predicted"], c["best"], c["runner_up"], c["second"]))


def cmd_drift(args: argparse.Namespace) -> None:
    """A healthy cell that creeps: how much friction rise the fixed baseline tolerates."""
    rep = bench.drift_report(args.results)
    case_md = bench.drift_case_markdown(rep["case"])
    rate_md = bench.drift_rate_markdown(rep["rate"])
    if args.write:
        with open(os.path.join(args.results, "drift.json"), "w") as fh:
            json.dump(rep, fh, indent=1)
    if args.json:
        print(json.dumps(rep, indent=1))
        return
    print(case_md)
    print("")
    print(rate_md)


def cmd_simulate(args: argparse.Namespace) -> None:
    fault = tw.Fault(name=args.fault, start_s=args.fault_start, bearing=args.bearing,
                     belt_scale=args.belt_scale, vacuum_leak_kpa_s=args.vacuum_leak,
                     payload_scale=args.payload_scale, encoder_bias_rad=args.encoder_bias)
    frames = tw.Twin(fault=fault, sensors=tw.Sensors(seed=args.seed)).run(args.seconds)
    cycles = [f["cycle_s"] for f in frames if f["cycle_s"]]
    completed = frames[-1]["cycle_n"] if frames else 0
    out = {"fault": fault.name, "seconds": args.seconds, "frames": len(frames),
           "cycles": completed, "cycle_s": cycles[-1] if cycles else None,
           "max_current_a": max(max(f["i"]) for f in frames)}
    if args.json:
        print(json.dumps(out, indent=1))
    else:
        print("%s: %d frames, %d cycles, cycle %.2f s, peak current %.1f A"
              % (out["fault"], out["frames"], out["cycles"], out["cycle_s"] or 0.0,
                 out["max_current_a"]))


def cmd_loadsep(args: argparse.Namespace) -> None:
    """Does the current say how heavy the part is, and does that separate load from friction?"""
    seeds = tuple(range(101, 101 + args.seeds))
    rep = loadsep.sweep(seeds=seeds)
    if args.write:
        os.makedirs(args.results, exist_ok=True)
        with open(os.path.join(args.results, "loadsep.json"), "w") as fh:
            json.dump(rep, fh, indent=1)
    if args.json:
        print(json.dumps({"summary": loadsep.summary(rep),
                          "healthy": loadsep.healthy_floor(rep)}, indent=1))
        return
    print(loadsep.markdown(rep))
    floor = loadsep.healthy_floor(rep)
    print("")
    print("The healthy floor is what a cell with nothing wrong with it reads: a part-mass estimate "
          "within %+.4f to %+.4f kg of zero over %d runs." %
          (floor["dm_min"], floor["dm_max"], floor["runs"]))
    if not args.no_margin:
        with open(os.path.join(args.results, "baseline.json")) as fh:
            payload = json.load(fh)
        base = detect.Baseline(mean=payload["mean"], std=payload["std"],
                               threshold=payload["threshold"],
                               persist_frames=payload["persist_frames"])
        vec = loadsep.vectors(rep)
        # the same committed baseline the shipped classifier uses, so the seven column here is the
        # one `twinlab margins` reports and not a second calibration
        six = isolate.margins(vec, base, features=detect.FEATURES)
        seven = isolate.margins(vec, base)
        print("")
        print("Held-out isolation, same runs, with and without the mass estimate:")
        print("%-20s %10s %10s" % ("family", "six", "seven"))
        for name in sorted(six["per_class"]):
            a = six["per_class"][name]["median_margin"]
            b = seven["per_class"][name]["median_margin"]
            print("%-20s %10.4f %10.4f" % (name, a, b))
        print("%-20s %10.4f %10.4f" % ("all 250 runs", six["median_margin"],
                                       seven["median_margin"]))
        print("%-20s %10.4f %10.4f" % ("closest call", six["min_margin"], seven["min_margin"]))


def main() -> None:
    p = argparse.ArgumentParser(prog="twinlab", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("bench", help="run the labelled fault matrix and write results/")
    b.add_argument("--out", default="results")
    b.add_argument("--only", default=None,
                   help="regenerate one section's README block (or 'all' for every block) "
                        "instead of the whole matrix; see bench.SECTIONS")
    b.set_defaults(func=cmd_bench)

    a = sub.add_parser("attribute", help="which feature raises each alarm")
    a.add_argument("--results", default="results")
    a.add_argument("--seed", type=int, default=101)
    a.add_argument("--duration", type=float, default=30.0)
    a.add_argument("--fault-start", type=float, default=10.0)
    a.add_argument("--json", action="store_true")
    a.set_defaults(func=cmd_attribute)

    m = sub.add_parser("margins", help="how close the isolation calls were")
    m.add_argument("--results", default="results")
    m.add_argument("--train-seeds", type=int, default=10)
    m.add_argument("--json", action="store_true")
    m.set_defaults(func=cmd_margins)

    oj = sub.add_parser("onejoint", help="a bearing fault on one joint only, and which residual leads")
    oj.add_argument("--joint", type=int, choices=(1, 2), default=2)
    oj.add_argument("--severity", type=float, nargs="+", default=[1.15, 1.25, 1.50])
    oj.add_argument("--seeds", type=int, default=5)
    oj.add_argument("--json", action="store_true")
    oj.set_defaults(func=cmd_onejoint)

    c = sub.add_parser("control", help="what the healthy control rules out, not just what it saw")
    c.add_argument("--results", default="results")
    c.add_argument("--json", action="store_true")
    c.set_defaults(func=cmd_control)

    ls = sub.add_parser("loadsep", help="does the current say how heavy the part is?")
    ls.add_argument("--results", default="results")
    ls.add_argument("--seeds", type=int, default=20)
    ls.add_argument("--write", action="store_true")
    ls.add_argument("--no-margin", action="store_true")
    ls.add_argument("--json", action="store_true")
    ls.set_defaults(func=cmd_loadsep)

    d = sub.add_parser("drift", help="a healthy cell whose friction creeps, and what it costs")
    d.add_argument("--results", default="results")
    d.add_argument("--write", action="store_true")
    d.add_argument("--json", action="store_true")
    d.set_defaults(func=cmd_drift)

    s = sub.add_parser("simulate", help="run the cell for a while, optionally with a fault")
    s.add_argument("--seconds", type=float, default=20.0)
    s.add_argument("--seed", type=int, default=1)
    s.add_argument("--fault", default="healthy")
    s.add_argument("--fault-start", type=float, default=0.0)
    s.add_argument("--bearing", type=float, default=1.0)
    s.add_argument("--belt-scale", type=float, default=1.0)
    s.add_argument("--vacuum-leak", type=float, default=0.0)
    s.add_argument("--payload-scale", type=float, default=1.0)
    s.add_argument("--encoder-bias", type=float, default=0.0)
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_simulate)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
