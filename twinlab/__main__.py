"""Command line: run the cell, replay a fault, or rebuild the detection results."""
import argparse
import json
import os

from . import bench, detect, twin as tw


def cmd_bench(args: argparse.Namespace) -> None:
    rep = bench.run_matrix()
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "detection.json"), "w") as fh:
        json.dump(rep, fh, indent=1)
    with open(os.path.join(args.out, "detection.md"), "w") as fh:
        fh.write(bench.to_markdown(rep) + "\n")
    print(bench.to_markdown(rep))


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


def main() -> None:
    p = argparse.ArgumentParser(prog="twinlab", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("bench", help="run the labelled fault matrix and write results/")
    b.add_argument("--out", default="results")
    b.set_defaults(func=cmd_bench)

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
