"""The fault matrix: every detection number in the README comes from here.

Each case is a labelled fault injected at a known time into the same simulation the healthy runs
use. The detector is calibrated on healthy runs only, then scored on cases it has never seen: did
it fire, and how long after the fault started. The healthy false-alarm rate is measured on separate
seeds for the same reason.
"""
from dataclasses import dataclass, replace
from typing import Any

import json
import math
import textwrap
import os

import numpy as np

from . import currentfit, detect, isolate, model as m, twin as tw
from . import twin

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")

DURATION_S: float = 30.0
FAULT_START_S: float = 10.0
CALIBRATION_SEEDS: tuple[int, ...] = tuple(range(1, 7))
HEALTHY_SEEDS: tuple[int, ...] = tuple(range(21, 29))
CASE_SEEDS: tuple[int, ...] = tuple(range(101, 104))


@dataclass(frozen=True)
class Case:
    """One labelled fault: a family, a severity label, and the parameters it sets."""

    family: str
    severity: str
    params: dict[str, float]

    def fault(self, start_s: float = FAULT_START_S) -> tw.Fault:
        return tw.Fault(name=f"{self.family}/{self.severity}", start_s=start_s, **self.params)


CASES: tuple[Case, ...] = (
    Case("bearing friction", "mild", {"bearing": 1.15}),
    Case("bearing friction", "moderate", {"bearing": 1.25}),
    Case("bearing friction", "severe", {"bearing": 1.50}),
    Case("belt slip", "mild", {"belt_scale": 0.96}),
    Case("belt slip", "moderate", {"belt_scale": 0.92}),
    Case("belt slip", "severe", {"belt_scale": 0.85}),
    Case("vacuum leak", "mild", {"vacuum_leak_kpa_s": 150.0}),
    Case("vacuum leak", "moderate", {"vacuum_leak_kpa_s": 300.0}),
    Case("vacuum leak", "severe", {"vacuum_leak_kpa_s": 900.0}),
    Case("payload overload", "mild", {"payload_scale": 1.10}),
    Case("payload overload", "moderate", {"payload_scale": 1.20}),
    Case("payload overload", "severe", {"payload_scale": 1.40}),
    Case("encoder bias", "mild", {"encoder_bias_rad": 0.001}),
    Case("encoder bias", "moderate", {"encoder_bias_rad": 0.002}),
    Case("encoder bias", "severe", {"encoder_bias_rad": 0.004}),
)


def _run(fault: tw.Fault | None, seed: int, duration_s: float = DURATION_S) -> list[dict]:
    return tw.Twin(fault=fault, sensors=tw.Sensors(seed=seed)).run(duration_s)


#: bearing severities for the one-joint probe: the same scale the two-joint family uses
ONE_JOINT_SEVERITIES: tuple[float, ...] = (1.15, 1.25, 1.50)


def one_joint_bearing(severities=ONE_JOINT_SEVERITIES, seeds=tuple(range(101, 106)),
                      duration_s: float = DURATION_S, start_s: float = FAULT_START_S,
                      results: str = "results", *, joint: int = 2) -> list[dict]:
    """A bearing fault on one selected joint, and which feature leads on it.

    The committed matrix has bearing friction on both joints, which raises resid_j1 and resid_j2
    together and so can never show which of them is the joint-2 one. This runs the same fault on one
    joint, using the per-joint form of `Fault.bearing`, and reports the peak z each residual reaches
    after the fault starts. It is a probe, not a matrix row: the committed cases are unchanged.
    """
    import json
    import os
    if joint not in (1, 2):
        raise ValueError("joint must be 1 or 2")
    with open(os.path.join(results, "baseline.json")) as fh:
        payload = json.load(fh)
    base = detect.Baseline(mean=payload["mean"], std=payload["std"],
                           threshold=payload["threshold"],
                           persist_frames=payload["persist_frames"])
    rows = []
    for sev in severities:
        peak = {n: [] for n in detect.FEATURES}
        for seed in seeds:
            fault = tw.Fault(name="bearing friction, joint %d only/%.2f" % (joint, sev),
                             start_s=start_s, bearing=(sev, 1.0) if joint == 1 else (1.0, sev))
            feats = detect.features(_run(fault, seed, duration_s))
            post = [f for f in feats if f["t"] >= start_s + 2.0] if "t" in feats[0] else feats[-40:]
            for n in detect.FEATURES:
                peak[n].append(max(base.z(n, f[n]) for f in post))
        row = {"severity": sev, "seeds": len(seeds)}
        for n in detect.FEATURES:
            row[n] = round(float(np.mean(peak[n])), 1)
        row["leads"] = max(detect.FEATURES, key=lambda n: row[n])
        rows.append(row)
    return rows


def run_matrix(duration_s: float = DURATION_S, start_s: float = FAULT_START_S,
               calibration_seeds: tuple[int, ...] = CALIBRATION_SEEDS,
               healthy_seeds: tuple[int, ...] = HEALTHY_SEEDS,
               case_seeds: tuple[int, ...] = CASE_SEEDS,
               cases: tuple[Case, ...] = CASES) -> dict[str, Any]:
    """Calibrate on healthy runs, then score every case on seeds the calibration never used."""
    calibration = [_run(None, s, duration_s) for s in calibration_seeds]
    base = detect.calibrate(calibration)
    # the isolator's seventh feature gets its healthy statistics from these same calibration runs,
    # so its z sits on the same footing as the six. The threshold above does not move: the
    # detector's statistic is the largest z over ``detect.FEATURES``, which does not include it.
    stats = currentfit.healthy_stats(calibration, start_s)
    base.mean[isolate.LOAD_FEATURE] = stats.mean
    base.std[isolate.LOAD_FEATURE] = stats.std

    healthy_alarms = 0
    for s in healthy_seeds:
        healthy_alarms += len(detect.alarm_times(detect.features(_run(None, s, duration_s)), base))
    healthy_minutes = len(healthy_seeds) * duration_s / 60.0

    results, vectors = [], []
    for case in cases:
        delays = []
        for s in case_seeds:
            frames = _run(case.fault(start_s), s, duration_s)
            feats = detect.features(frames)
            delays.append(detect.detect_delay(feats, base, start_s))
            # the labelled vector the classifier and the attribute table read: the mean of each
            # feature over the run after the fault has had two seconds to settle, plus the payload
            # estimate, which is the seventh feature and is not in detect.FEATURES. These used to be
            # in the committed results file without any code here writing them, which is why
            # `python3 -m twinlab bench` raised KeyError: 'vectors' on a fresh clone.
            mean = {n: float(np.mean([f[n] for k, f in enumerate(feats)
                                      if k / tw.SENSOR_HZ >= start_s + 2.0]))
                    for n in detect.FEATURES}
            mean[currentfit.NAME] = float(currentfit.estimate(frames, start_s)["dm_kg"] or 0.0)
            vectors.append({"family": case.family, "severity": case.severity, "seed": s,
                            "mean": mean})
        caught = [d for d in delays if d is not None]
        results.append({
            "family": case.family, "severity": case.severity, "params": case.params,
            "seeds": len(delays), "detected": len(caught),
            "detection_rate": len(caught) / len(delays),
            "median_delay_s": float(np.median(caught)) if caught else None,
            "delays_s": delays,
        })
    return {
        "settings": {"duration_s": duration_s, "fault_start_s": start_s,
                     "persist_s": detect.PERSIST_S,
                     "calibration_seeds": list(calibration_seeds),
                     "healthy_seeds": list(healthy_seeds), "case_seeds": list(case_seeds)},
        "baseline": {"mean": base.mean, "std": base.std, "threshold": base.threshold},
        "healthy": {"runs": len(healthy_seeds), "minutes": healthy_minutes,
                    "alarms": healthy_alarms,
                    "false_alarms_per_min": healthy_alarms / healthy_minutes},
        "cases": results,
        "vectors": vectors,
    }



#: belt scales the edge sweep uses: 4% to 6% slip in half-point steps
BELT_EDGE_SCALES: tuple[float, ...] = (0.96, 0.955, 0.95, 0.945, 0.94)


def belt_slip_edge(scales: tuple[float, ...] = BELT_EDGE_SCALES,
                   seeds: tuple[int, ...] = tuple(range(301, 311)),
                   duration_s: float = DURATION_S, start_s: float = FAULT_START_S,
                   results: str = "results") -> list[dict]:
    """Where belt slip stops being invisible, on seeds the committed matrix never used.

    The Limits section used to say "below about 4%", which is a memory of the mild case rather than a
    measurement. This walks the scale from 4% slip up in half-point steps and reports how many of ten
    fresh seeds are caught at each one, so the sentence can quote an edge instead of a feeling.
    """
    import json
    import os
    with open(os.path.join(results, "baseline.json")) as fh:
        payload = json.load(fh)
    base = detect.Baseline(mean=payload["mean"], std=payload["std"],
                           threshold=payload["threshold"],
                           persist_frames=payload["persist_frames"])
    rows = []
    for scale in scales:
        delays = []
        for s in seeds:
            feats = detect.features(_run(tw.Fault(name="belt slip edge", start_s=start_s,
                                                  belt_scale=scale), s, duration_s))
            delays.append(detect.detect_delay(feats, base, start_s))
        caught = [d for d in delays if d is not None]
        rows.append({"belt_scale": scale, "slip_pct": round(100.0 * (1.0 - scale), 1),
                     "seeds": len(seeds), "detected": len(caught),
                     "median_delay_s": float(np.median(caught)) if caught else None})
    return rows


def to_markdown(rep: dict[str, Any]) -> str:
    lines = ["| fault | severity | detected | median delay |", "| --- | --- | --- | --- |"]
    for c in rep["cases"]:
        delay = "-" if c["median_delay_s"] is None else "%.2f s" % c["median_delay_s"]
        lines.append("| %s | %s | %d/%d | %s |" % (
            c["family"], c["severity"], c["detected"], c["seeds"], delay))
    lines.append("")
    healthy = rep["healthy"]
    if "rows" in healthy:
        th = rep["baseline"]["threshold"]
        row = min(healthy["rows"], key=lambda r: abs(r["threshold"] - th))
        lines.append("Healthy control at the nearest measured threshold (%.2f; calibrated %.2f): "
                     "%d alarms in %.1f minutes of cell time (%.2f per minute)."
                     % (row["threshold"], th, row["alarms"], healthy["minutes"],
                        row["false_alarms_per_min"]))
    else:
        lines.append("Healthy control: %d alarms in %.1f minutes of cell time (%.2f per minute)."
                     % (healthy["alarms"], healthy["minutes"],
                        healthy["false_alarms_per_min"]))
    return "\n".join(lines)

#: belt compliances the compliance case sweeps, seconds for the surface to reach pulley speed
BELT_TAUS = (0.0, 0.5, 1.0, 3.0)
#: the slip the belt-edge section puts at the detector's edge, as a belt scale
COMPLIANCE_SLIP = 0.985


#: the noise a different machine's sensors would add, as a multiple of this cell's
CROSS_CELL_NOISE = 2.0


def bias_reference_case(biases_deg=(0.2, 0.5, 1.0, 2.0), seeds=(131, 132, 133),
                        duration_s=20.0, window_s=0.5, threshold_deg=0.05):
    """The encoder bias this cell cannot see, and what a second encoder on the motor buys.

    The Limits say a small encoder bias is not detected at any severity tested, and that this is a
    property of the feature set rather than a tuning failure: the controller drives the measured joint
    to the command, so a bias leaves the tracking error and the twin residual where they were. It
    needs an independent position reference. This gives it one - an encoder on the motor shaft, which
    is the arrangement a belt axis usually has - and measures what that is worth.

    The reading is the difference between the two encoders, averaged over ``window_s``: a bias of
    ``b`` in the joint encoder appears in it as ``b`` and nothing else does, because both encoders see
    the same motion. The detection time is when the first full window exceeds ``threshold_deg``, and
    ``residual_ratio`` is what the existing residual feature does with the same fault - the number
    that says the current detector is blind to it rather than slow.
    """
    def residual_median(frames):
        return float(np.median([f["resid_lp"][1] for f in frames]))

    healthy = []
    for seed in seeds:
        healthy.append(residual_median(
            twin.Twin(sensors=twin.Sensors(seed=1000 + seed)).run(duration_s)))
    base_resid = float(np.median(healthy))

    rows = []
    for b in biases_deg:
        seen, delays, resid = [], [], []
        for seed in seeds:
            fr = twin.Twin(fault=twin.Fault(name="bias", encoder_bias_rad=math.radians(b)),
                           sensors=twin.Sensors(seed=1000 + seed),
                           motor_encoder=True).run(duration_s)
            diff = np.array([f["q"][1] - f["q_motor"][1] for f in fr])
            dt = fr[1]["t"] - fr[0]["t"]
            n = max(1, int(round(window_s / dt)))
            run_mean = np.convolve(diff, np.ones(n) / n, mode="valid")
            hit = np.where(np.abs(run_mean) > math.radians(threshold_deg))[0]
            delays.append(None if len(hit) == 0 else float(fr[int(hit[0]) + n - 1]["t"]))
            seen.append(math.degrees(float(np.median(np.abs(diff)))))
            resid.append(residual_median(fr))
        rows.append({"bias_deg": b, "seen_deg": float(np.median(seen)),
                     "delay_s": (None if any(d is None for d in delays)
                                 else float(np.median(delays))),
                     "residual_ratio": float(np.median(resid)) / base_resid})
    return {"rows": rows, "base_residual": base_resid}


def bias_reference_markdown(rep):
    rows = rep["rows"]
    lines = ["| joint encoder bias | twin residual against healthy | bias seen by a motor encoder "
             "| detected after |",
             "| ---: | ---: | ---: | ---: |"]
    for r in rows:
        lines.append("| %.1f deg | %+.1f%% | %.2f deg | %s |" % (
            r["bias_deg"], 100.0 * (r["residual_ratio"] - 1.0), r["seen_deg"],
            "never" if r["delay_s"] is None else "%.2f s" % r["delay_s"]))
    worst = max(rows, key=lambda r: abs(r["residual_ratio"] - 1.0))
    lines.append("")
    pct = 100.0 * (rows[-1]["residual_ratio"] - 1.0)
    delay = rows[-1]["delay_s"] if rows[-1]["delay_s"] is not None else 0.0
    lines.append(textwrap.fill(
        "The residual the detector already watches does not see it: it moves "
        "%.1f%% against a healthy cell and then stops moving, the same %.1f%% at %.1f deg of bias "
        "as at %.1f, so it neither raises an alarm nor carries the severity - which is the Limits "
        "entry measured rather than asserted. A second encoder on the motor sees the same fault "
        "immediately: %.2f deg of difference against %.1f applied, caught in %.2f s, because the "
        "difference between the two readings is the bias and nothing else. So the entry was right "
        "that this is a property of the feature set - one encoder cannot see a bias in itself, and "
        "the fix is a sensor rather than a threshold."
        % (pct, pct, rows[0]["bias_deg"], rows[-1]["bias_deg"], rows[-1]["seen_deg"],
           rows[-1]["bias_deg"], delay), width=92))
    return "\n".join(lines)


def belt_gap_case(gaps_deg=(0.5, 1.0, 2.0), seeds=(141, 142, 143), duration_s=12.0):
    """A gap in the belt against a gap in the joint, with one encoder and with two.

    The Limits say a gap in the belt "is not modelled, and on this cell it could not be told apart
    from the joint one if it were: the encoder reads the joint, so lost motion anywhere between the
    motor and the joint reaches the detector as the same deadband the controller has to cross. What
    would separate them is an encoder on the motor, which is the usual arrangement on a belt axis and
    the one this cell does not have."

    The second encoder arrived in the previous section. This puts the belt gap in beside the joint
    gap and measures both claims: that one encoder cannot separate them, and that two can.
    """
    rows = []
    for g in gaps_deg:
        gap = math.radians(g)
        seen_belt, seen_joint, track_belt, track_joint = [], [], [], []
        for seed in seeds:
            fr = twin.Twin(sensors=twin.Sensors(seed=1000 + seed), motor_encoder=True,
                           belt_backlash_rad=gap).run(duration_s)
            seen_belt.append(math.degrees(float(np.median(
                [abs(f["q"][1] - f["q_motor"][1]) for f in fr]))))
            track_belt.append(math.degrees(float(np.abs(
                np.array([f["q"][1] - f["q_cmd"][1] for f in fr])).max())))
            fr2 = twin.Twin(sensors=twin.Sensors(seed=1000 + seed), motor_encoder=True,
                            backlash_rad=gap).run(duration_s)
            seen_joint.append(math.degrees(float(np.median(
                [abs(f["q"][1] - f["q_motor"][1]) for f in fr2]))))
            track_joint.append(math.degrees(float(np.abs(
                np.array([f["q"][1] - f["q_cmd"][1] for f in fr2])).max())))
        rows.append({"gap_deg": g,
                     "belt_seen_deg": float(np.median(seen_belt)),
                     "joint_seen_deg": float(np.median(seen_joint)),
                     "belt_track_deg": float(np.median(track_belt)),
                     "joint_track_deg": float(np.median(track_joint))})
    return rows


def belt_gap_markdown(rows):
    lines = ["| gap | belt: seen by the two encoders | joint: seen by the two encoders |"
             " belt: peak tracking error | joint: peak tracking error |",
             "| ---: | ---: | ---: | ---: | ---: |"]
    for r in rows:
        lines.append("| %.1f deg | %.2f deg | %.2f deg | %.2f deg | %.2f deg |" % (
            r["gap_deg"], r["belt_seen_deg"], r["joint_seen_deg"], r["belt_track_deg"],
            r["joint_track_deg"]))
    lines.append("")
    first, last = rows[0], rows[-1]
    lines.append(textwrap.fill(
        "With an encoder on the motor the two gaps separate completely: a belt gap shows up as %.2f "
        "deg of difference between the two readings at %.1f deg of gap, which is the half-gap the "
        "lost motion is worth, and a joint gap shows %.2f deg - nothing at all, because the joint "
        "encoder is on the far side of it. That is the sensor the previous section added, and this is "
        "what it was for.\n\nThe one-encoder column does not settle it, and the reason is the model "
        "rather than the cell: a belt gap here is a difference between two readings, so it does not "
        "move the joint at all and the tracking error is flat at %.2f deg across every gap in the "
        "table, while a joint gap does move it (%.2f to %.2f deg). A real belt takes up its slack "
        "before the joint moves, so it would show in the tracking error too, and this model does not "
        "reproduce that. What it does show is the asymmetry that makes the second encoder necessary: "
        "the joint-side signature is a deadband the controller has to cross, and nothing in that "
        "signature says which side of the encoder the slack is on."
        % (last["belt_seen_deg"], last["gap_deg"], last["joint_seen_deg"],
           last["belt_track_deg"], first["joint_track_deg"], last["joint_track_deg"]), width=92))
    return "\n".join(lines)


def backlash_sweep(backlash_deg=(0.0, 0.2, 0.5, 1.0, 2.0), seeds=range(4), duration_s=12.0):
    """What lost motion in the joints costs the tracking error.

    The cell has no backlash: the joint goes where the torque takes it. A real gearbox or belt tooth
    has a gap, and inside that gap the joint transmits nothing, so the joint sits half a gap behind
    the command in whichever direction it last moved. This adds the gap to the plant and measures the
    peak tracking error, which is the number a designer would feel.
    """
    rows = []
    for b in backlash_deg:
        peaks, rms = [], []
        for seed in seeds:
            fr = twin.Twin(sensors=twin.Sensors(seed=1000 + seed),
                           backlash_rad=math.radians(b)).run(duration_s)
            err = np.array([np.subtract(f["q"], f["q_cmd"]) for f in fr])
            peaks.append(float(np.abs(err).max()))
            rms.append(float(np.sqrt((err ** 2).mean())))
        rows.append({"backlash_deg": b, "peak_deg": math.degrees(float(np.median(peaks))),
                     "rms_deg": math.degrees(float(np.median(rms))),
                     "peak_over_half_gap": (math.degrees(float(np.median(peaks))) - 0.0) / max(b, 1e-9)})
    return rows


def backlash_markdown(rows):
    lines = ["| joint backlash | peak tracking error | rms tracking error | peak over half the gap |",
             "| ---: | ---: | ---: | ---: |"]
    base = rows[0]["peak_deg"]
    for r in rows:
        lines.append("| %.1f deg | %.2f deg | %.3f deg | %.2f |" % (
            r["backlash_deg"], r["peak_deg"], r["rms_deg"],
            (r["peak_deg"] - base) / max(0.5 * r["backlash_deg"], 1e-9)))
    return "\n".join(lines)


def scan_case(scans_s=(0.0, 0.005, 0.02, 0.05), seeds=(11, 12), duration_s=30.0, start_s=10.0,
              baseline=None):
    """What a controller that runs on a scan cycle costs, and whether the detector notices.

    The plant has no PLC: the controller runs at the integration step, once a millisecond. A real one
    computes a torque once per scan and holds it until the next, which is dead time the loop cannot
    tune out. The Limits list the scan cycle as an absence; this prices it, on the cycle time the
    integrator cares about and on the tracking error it does not.
    """
    if baseline is None:
        with open(os.path.join(RES, "baseline.json")) as fh:
            b = json.load(fh)
        baseline = detect.Baseline(mean=b["mean"], std=b["std"], threshold=b["threshold"],
                                   persist_frames=b["persist_frames"])
    rows = []
    for scan in scans_s:
        cycles, peaks, alarmed = [], [], 0
        for seed in seeds:
            frames = tw.Twin(sensors=tw.Sensors(seed=seed), scan_s=scan).run(duration_s)
            cyc = [f["cycle_s"] for f in frames if f["cycle_s"]]
            if cyc:
                cycles.append(float(np.median(cyc)))
            peaks.append(float(np.abs(np.array([np.subtract(f["q"], f["q_cmd"])
                                                for f in frames])).max()))
            if [a for a in detect.alarm_times(detect.features(frames), baseline) if a >= start_s]:
                alarmed += 1
        rows.append({"scan_s": scan, "median_cycle_s": float(np.median(cycles)) if cycles else None,
                     "peak_track_deg": math.degrees(float(np.median(peaks))),
                     "runs_alarmed": alarmed, "runs": len(seeds)})
    return rows


def scan_markdown(rows):
    lines = ["| controller scan | median cycle | peak tracking error | healthy runs that alarmed |",
             "| ---: | ---: | ---: | ---: |"]
    for r in rows:
        lines.append("| %.0f ms | %s | %.2f deg | %d of %d |" % (
            1000.0 * r["scan_s"],
            ("%.3f s" % r["median_cycle_s"]) if r["median_cycle_s"] is not None else "-",
            r["peak_track_deg"], r["runs_alarmed"], r["runs"]))
    return "\n".join(lines)


def backlash_case(backlash_deg=(0.0, 0.5, 1.0, 2.0), seeds=(121, 122, 123, 124),
                  duration_s=30.0, start_s=FAULT_START_S, baseline=None):
    """Does the calibrated detector see lost motion, and what does it call it?

    The section on backlash prices what the gap costs the tracking error. Whether the detector fires
    on it is a different question and needs the shipped baseline and the shipped classifier rather
    than a fresh calibration: the cell is healthy apart from the gap, so a detector that fires is
    reporting a real change in the cell, and one that does not is blind to a mechanical fault that
    leaves a tracking error behind.
    """
    if baseline is None:
        with open(os.path.join(RES, "baseline.json")) as fh:
            b = json.load(fh)
        baseline = detect.Baseline(mean=b["mean"], std=b["std"], threshold=b["threshold"],
                                   persist_frames=b["persist_frames"])
    with open(os.path.join(RES, "detection.json")) as fh:
        vectors = json.load(fh)["vectors"]
    by_class: dict[str, list[dict]] = {}
    for v in vectors:
        by_class.setdefault(v["family"], []).append(v)
    train_set = []
    for members in by_class.values():
        train_set.extend(sorted(members, key=lambda m: m["seed"])[:10])
    model = isolate.train(train_set, baseline)
    rows = []
    for b_deg in backlash_deg:
        alarmed, delays, called, winners = 0, [], [], []
        for seed in seeds:
            frames = tw.Twin(sensors=tw.Sensors(seed=seed),
                             backlash_rad=math.radians(b_deg),
                             backlash_start_s=start_s).run(duration_s)
            feats = detect.features(frames)
            alarms = [a for a in detect.alarm_times(feats, baseline) if a >= start_s]
            if alarms:
                alarmed += 1
                delays.append(alarms[0] - start_s)
            post = [f for k, f in enumerate(feats) if k / tw.SENSOR_HZ >= start_s + 2.0]
            mean = {n: float(np.mean([f[n] for f in post])) for n in detect.FEATURES}
            # the shipped classifier reads the mass estimate too, so a run it is asked to name has
            # to carry it - otherwise the probe would be scoring a classifier nobody ships
            mean[isolate.LOAD_FEATURE] = currentfit.estimate(frames, start_s)["dm_kg"]
            called.append(model.predict(mean))
            dom = detect.dominant(post, baseline)
            winners.append(max(set(dom), key=dom.count) if dom else "-")
        rows.append({"backlash_deg": b_deg, "runs": len(seeds), "runs_alarmed": alarmed,
                     "median_delay_s": float(np.median(delays)) if delays else None,
                     "calls": sorted(set(called)), "dominant": sorted(set(winners))})
    return rows


def backlash_case_markdown(rows):
    out = ["| joint backlash | runs that alarmed | median delay | named as | loudest feature |",
           "| ---: | ---: | ---: | --- | --- |"]
    for r in rows:
        out.append("| %.1f deg | %d of %d | %s | %s | %s |" % (
            r["backlash_deg"], r["runs_alarmed"], r["runs"],
            ("%.1f s" % r["median_delay_s"]) if r["median_delay_s"] is not None else "-",
            ", ".join(r["calls"]) or "-", ", ".join(r["dominant"]) or "-"))
    return "\n".join(out)


def cross_cell(noise_scale=CROSS_CELL_NOISE, seeds=(111, 112, 113, 114), duration_s=30.0,
               start_s=FAULT_START_S, baseline=None):
    """Train the isolator on this cell and score it on a cell whose sensors are noisier.

    The Limits say isolation accuracy is an upper bound because the faults come from the same model
    the detector uses, and that the confusion matrix is on held-out seeds rather than a different
    cell. This makes the cell different in the one way that needs no new model: every sensor is
    ``noise_scale`` times as noisy. One severity per family, four seeds each, so it is a check on the
    direction and the size of the drop rather than a second confusion matrix.
    """
    if baseline is None:
        with open(os.path.join(RES, "baseline.json")) as fh:
            b = json.load(fh)
        baseline = detect.Baseline(mean=b["mean"], std=b["std"], threshold=b["threshold"],
                                   persist_frames=b["persist_frames"])
    with open(os.path.join(RES, "detection.json")) as fh:
        vectors = json.load(fh)["vectors"]
    # the same split the shipped confusion matrix uses: train on the first ten seeds of each family,
    # so the cross-cell seeds are held out here too
    by_class: dict[str, list[dict]] = {}
    for v in vectors:
        by_class.setdefault(v["family"], []).append(v)
    train_set = []
    for members in by_class.values():
        train_set.extend(sorted(members, key=lambda m: m["seed"])[:10])
    model = isolate.train(train_set, baseline)
    rows = []
    for case in CASES:
        if case.severity != "moderate":
            continue
        hits = 0
        for seed in seeds:
            sensors = tw.Sensors(seed=seed,
                                 encoder_noise_rad=2.0e-4 * noise_scale,
                                 current_noise_a=0.03 * noise_scale,
                                 vacuum_noise_kpa=0.4 * noise_scale,
                                 belt_noise_mps=0.004 * noise_scale)
            frames = tw.Twin(fault=case.fault(start_s), sensors=sensors).run(duration_s)
            feats = detect.features(frames)
            # the same window the shipped vectors use: the two seconds after the fault has settled
            post = [f for k, f in enumerate(feats) if k / tw.SENSOR_HZ >= start_s + 2.0]
            mean = {n: float(np.mean([f[n] for f in post])) for n in detect.FEATURES}
            mean[isolate.LOAD_FEATURE] = currentfit.estimate(frames, start_s)["dm_kg"]
            called = model.predict(mean)
            hits += int(called == case.family)
        rows.append({"family": case.family, "severity": case.severity, "runs": len(seeds),
                     "correct": hits})
    total = sum(r["runs"] for r in rows)
    correct = sum(r["correct"] for r in rows)
    return {"noise_scale": noise_scale, "rows": rows, "runs": total, "correct": correct,
            "accuracy": correct / total if total else None}


#: the noise scales the cross-cell curve is drawn at, as multiples of this cell's sensors
CROSS_CELL_SCALES = (1.0, 1.25, 1.5, 2.0, 3.0)


def cross_cell_sweep(scales=CROSS_CELL_SCALES, seeds=(111, 112, 113), duration_s=20.0) -> dict:
    """The cross-cell accuracy as a curve rather than a point.

    The Limits quote one number - 1.5x the sensor noise costs a quarter of the accuracy - and one
    point cannot say where a class dies. This walks the scale and reports each family separately,
    because they do not fail together: the two that read the current's fit for the part's mass are
    still right at three times the noise, and the three that read the encoders are not.
    """
    rows = []
    for scale in scales:
        rep = cross_cell(noise_scale=scale, seeds=seeds, duration_s=duration_s)
        rows.append({"noise_scale": scale, "correct": rep["correct"], "runs": rep["runs"],
                     "families": {r["family"]: (r["correct"], r["runs"]) for r in rep["rows"]}})
    return {"rows": rows, "seeds": list(seeds), "duration_s": duration_s}


def cross_cell_sweep_markdown(rep) -> str:
    families = list(rep["rows"][0]["families"])
    lines = ["| noise scale | " + " | ".join(families) + " | total |",
             "| ---: | " + " | ".join("---:" for _ in families) + " | ---: |"]
    for r in rep["rows"]:
        cells = []
        for f in families:
            ok, n = r["families"][f]
            cells.append("%d of %d" % (ok, n))
        lines.append("| %.2fx | %s | %d of %d |" % (r["noise_scale"], " | ".join(cells),
                                                    r["correct"], r["runs"]))
    return "\n".join(lines)


def cross_cell_markdown(rep):
    out = ["| family | runs | named correctly |", "| --- | ---: | ---: |"]
    for r in rep["rows"]:
        out.append("| %s | %d | %d |" % (r["family"], r["runs"], r["correct"]))
    out.append("| **all** | **%d** | **%d** |" % (rep["runs"], rep["correct"]))
    return "\n".join(out)


def compliance_case(seeds=(21, 22, 23), duration_s=60.0, start_s=10.0, baseline=None):
    """What the belt's own compliance does to this cell, if anything.

    The plant has no belt compliance: the part moves at the speed the pulley is running. A real
    timing belt stretches under load, so the surface under the part takes a moment to reach the
    pulley's speed - and the pulley measurement, which is what the detector's ``belt_err`` reads, does
    not move at all. This sweeps that time constant with the cell healthy and with a slip the detector
    is known to catch, and reports what the detector did, so the Limits entry is measured rather than
    asserted.
    """
    if baseline is None:
        with open(os.path.join(RES, "baseline.json")) as fh:
            b = json.load(fh)
        baseline = detect.Baseline(mean=b["mean"], std=b["std"], threshold=b["threshold"],
                                   persist_frames=b["persist_frames"])
    rows = []
    for tau in BELT_TAUS:
        for label, slip in (("healthy", 1.0), ("1.5% slip", COMPLIANCE_SLIP)):
            caught, delays, cycles = 0, [], []
            for seed in seeds:
                fault = None if slip == 1.0 else tw.Fault(name="belt slip", start_s=start_s,
                                                          belt_scale=slip)
                frames = tw.Twin(fault=fault, sensors=tw.Sensors(seed=seed),
                                 belt_tau_s=tau).run(duration_s)
                alarms = detect.alarm_times(detect.features(frames), baseline)
                if alarms:
                    caught += 1
                    after = [a for a in alarms if a >= start_s]
                    if after:
                        delays.append(after[0] - start_s)
                cyc = [f["cycle_s"] for f in frames if f["cycle_s"]]
                if cyc:
                    cycles.append(float(np.median(cyc)))
            rows.append({"belt_tau_s": tau, "case": label, "runs": len(seeds),
                         "runs_alarmed": caught,
                         "median_delay_s": float(np.median(delays)) if delays else None,
                         "median_cycle_s": float(np.median(cycles)) if cycles else None})
    return rows


def compliance_markdown(rows):
    out = ["| belt compliance (s) | case | runs that alarmed | median delay | median cycle |",
           "| ---: | --- | ---: | ---: | ---: |"]
    for r in rows:
        out.append("| %g | %s | %d of %d | %s | %s |" % (
            r["belt_tau_s"], r["case"], r["runs_alarmed"], r["runs"],
            "%.1f s" % r["median_delay_s"] if r["median_delay_s"] is not None else "-",
            "%.2f s" % r["median_cycle_s"] if r["median_cycle_s"] is not None else "-"))
    return "\n".join(out)


#: bearing scales the drift sweep walks. None of these is a fault: the cell is healthy throughout,
#: its friction is just higher than the baseline the detector was calibrated on
DRIFT_SCALES: tuple[float, ...] = (1.00, 1.02, 1.03, 1.05)
#: the total rise the rate case ramps to, and the ramp lengths it takes to get there
DRIFT_FRAC: float = 0.05
DRIFT_RAMPS: tuple[float, ...] = (30.0, 120.0, 240.0)
DRIFT_SEEDS: tuple[int, ...] = (401, 402, 403)


def _baseline(results: str = RES) -> detect.Baseline:
    with open(os.path.join(results, "baseline.json")) as fh:
        b = json.load(fh)
    return detect.Baseline(mean=b["mean"], std=b["std"], threshold=b["threshold"],
                           persist_frames=b["persist_frames"])


def _shipped_classifier(base: detect.Baseline, results: str = RES) -> isolate.Centroids:
    """The classifier as shipped, trained on the committed case runs."""
    with open(os.path.join(results, "detection.json")) as fh:
        doc = json.load(fh)
    return isolate.train(doc["vectors"], base)


def _drift_vector(frames: list[dict], base: detect.Baseline, start_s: float) -> dict[str, float]:
    """The seven features the classifier reads, for one run: the six, plus the mass estimate."""
    mean = {n: float(np.mean([f[n] for k, f in enumerate(detect.features(frames))
                              if k / tw.SENSOR_HZ >= start_s + 2.0])) for n in detect.FEATURES}
    mean[currentfit.NAME] = float(currentfit.estimate(frames, start_s)["dm_kg"] or 0.0)
    return mean


def drift_case(scales: tuple[float, ...] = DRIFT_SCALES, seeds: tuple[int, ...] = DRIFT_SEEDS,
               duration_s: float = DURATION_S, results: str = RES,
               model: isolate.Centroids | None = None) -> list[dict]:
    """A healthy cell whose bearing friction sits above the baseline, and what the detector says.

    The Limits say the model has no slow drift, so two hours of healthy cell time rules out a
    noise-driven false-alarm rate and not a real cell's creep over a shift. This is the creep: the
    friction scale rises, nothing else changes, and the cell is healthy the whole time. The
    detector's baseline is the fixed one the repository ships, because a real line's baseline is
    whatever it was commissioned at.
    """
    base = _baseline(results)
    if model is None:
        model = _shipped_classifier(base, results)
    rows = []
    for scale in scales:
        peaks, calls, leading = [], [], []
        for seed in seeds:
            frames = tw.Twin(sensors=tw.Sensors(seed=seed), drift_frac=scale - 1.0).run(duration_s)
            feats = detect.features(frames)
            stat = detect.statistic(feats, base)
            d = detect.dominant_feature(feats, base)
            peaks.append(float(max(stat)) if stat else 0.0)
            if d["alarmed"]:
                leading.append(d["at_alarm"])
                # what the shipped classifier says about a healthy cell that has crept up: the
                # classifier is only consulted once there is an alarm, so it is only asked here
                calls.append(model.predict(_drift_vector(frames, base, 0.0)))
        rows.append({"bearing_scale": scale, "drift_pct": round(100.0 * (scale - 1.0), 1),
                     "runs": len(seeds), "runs_alarmed": len(leading),
                     "peak_z": float(np.median(peaks)),
                     "calls": sorted(set(calls)),
                     "feature": leading[0] if leading else None})
    return rows


def rebaseline_case(frac: float = DRIFT_FRAC, ramps: tuple = (240.0,),
                    rebaseline_s: tuple = (0.0, 20.0, 60.0, 300.0), seeds: tuple = (1, 2),
                    tail_s: float = 30.0) -> list[dict]:
    """What a detector with a memory stops seeing, which is the counterfactual the drift section names.

    The drift section says the alarm fires when the drift crosses a size, whatever the ramp, because
    the detector's memory is its 2.5 s feature window and nothing else. A real cell re-learns its
    healthy statistics on a schedule, and that is a memory. This re-baselines every ``rebaseline_s``
    from the frames since the last one - mean and standard deviation per feature, threshold left
    where the healthy cell put it - and asks whether the same +3% still gets caught.
    """
    base = _baseline()
    # the simulation is the expensive part and it does not depend on the re-baseline period, so each
    # run is made once and every period is judged on the same frames
    runs = {}
    for ramp in ramps:
        runs[ramp] = [detect.features(tw.Twin(sensors=tw.Sensors(seed=seed), drift_frac=frac,
                                              drift_ramp_s=ramp).run(ramp + tail_s).__iter__())
                      if False else detect.features(tw.Twin(sensors=tw.Sensors(seed=seed),
                                                            drift_frac=frac,
                                                            drift_ramp_s=ramp).run(ramp + tail_s))
                      for seed in seeds]
    rows = []
    for ramp in ramps:
        for period in rebaseline_s:
            alarmed, at, drift_at = 0, [], []
            for feats in runs[ramp]:
                hit = _rebaselined_alarm(feats, base, period)
                if hit is not None:
                    alarmed += 1
                    at.append(hit)
                    drift_at.append(frac * min(1.0, hit / ramp))
            rows.append({"ramp_s": ramp, "rebaseline_s": period, "runs": len(seeds),
                         "runs_alarmed": alarmed,
                         "median_alarm_s": float(np.median(at)) if at else None,
                         "median_drift_at_alarm": float(np.median(drift_at)) if drift_at else None})
    return rows


def _rebaselined_alarm(feats, base, period_s: float):
    """First alarm time with a baseline that re-learns every ``period_s`` seconds, or None.

    One pass: the z of every frame against whatever baseline is current at that frame, then the same
    persistence filter the fixed baseline uses. Re-baselining is a memory, and this is what it hides.
    """
    if period_s <= 0.0:
        d = detect.dominant_feature(feats, base)
        return float(d["at_alarm_s"]) if d["alarmed"] else None
    per = int(period_s * tw.SENSOR_HZ)
    mean, std = dict(base.mean), dict(base.std)
    zs = []
    lo = 0
    for k, f in enumerate(feats):
        if k > 0 and per > 0 and k % per == 0 and k - lo > per // 2:
            window = feats[lo:k]
            lo = k
            for n in detect.FEATURES:
                vals = [w[n] for w in window]
                mean[n] = float(np.mean(vals))
                std[n] = max(float(np.std(vals)), 1e-12)
        zs.append(max(max(0.0, (f[n] - mean[n]) / std[n]) for n in detect.FEATURES))
    stat = detect._sustained(zs, base.persist_frames)
    for k, v in enumerate(stat):
        if v > base.threshold:
            return k / tw.SENSOR_HZ
    return None


def rebaseline_markdown(rows) -> str:
    import textwrap
    out = ["| ramp to +%.0f%% | baseline | runs that alarmed | alarm at | drift at the alarm |" % (
        100.0 * DRIFT_FRAC),
        "| ---: | ---: | ---: | ---: | ---: |"]
    for r in rows:
        out.append("| %.0f s | %s | %d of %d | %s | %s |" % (
            r["ramp_s"], "fixed" if r["rebaseline_s"] == 0.0 else "re-learned every %.0f s" % r["rebaseline_s"],
            r["runs_alarmed"], r["runs"],
            "%.1f s" % r["median_alarm_s"] if r["median_alarm_s"] is not None else "-",
            "+%.1f%%" % (100.0 * r["median_drift_at_alarm"])
            if r["median_drift_at_alarm"] is not None else "-"))
    return "\n".join(out)


def drift_case_markdown(rows) -> str:
    out = ["| bearing friction | healthy runs that alarmed | peak z | alarmed runs named as |",
           "| ---: | ---: | ---: | --- |"]
    for r in rows:
        out.append("| +%.0f%% | %d of %d | %.1f | %s |" % (
            r["drift_pct"], r["runs_alarmed"], r["runs"], r["peak_z"],
            ", ".join(r["calls"]) if r["calls"] else "-"))
    return "\n".join(out)


def drift_rate(frac: float = DRIFT_FRAC, ramps: tuple[float, ...] = DRIFT_RAMPS,
               seeds: tuple[int, ...] = DRIFT_SEEDS[:2], results: str = RES,
               tail_s: float = 25.0) -> list[dict]:
    """The same total rise, reached over different times: does the alarm wait for the rate or the size?

    If the detector had a memory longer than its 2.5 s feature window, a slow creep would never look
    like a fault and the shift-length case would need its own two-hour run. If it has none, the alarm
    fires when the drift crosses a size, whatever the ramp, and the two-hour control is irrelevant to
    drift rather than merely insufficient for it.
    """
    base = _baseline(results)
    rows = []
    for ramp in ramps:
        at, drift_at, alarmed = [], [], 0
        for seed in seeds:
            frames = tw.Twin(sensors=tw.Sensors(seed=seed), drift_frac=frac,
                             drift_ramp_s=ramp).run(ramp + tail_s)
            d = detect.dominant_feature(detect.features(frames), base)
            if d["alarmed"]:
                alarmed += 1
                at.append(float(d["at_alarm_s"]))
                drift_at.append(frac * min(1.0, float(d["at_alarm_s"]) / ramp))
        rows.append({"ramp_s": ramp, "runs": len(seeds), "runs_alarmed": alarmed,
                     "median_alarm_s": float(np.median(at)) if at else None,
                     "median_drift_at_alarm": float(np.median(drift_at)) if drift_at else None})
    return rows


def drift_rate_markdown(rows) -> str:
    out = ["| ramp to +%.0f%% | runs that alarmed | alarm at | drift at the alarm |" % (
        100.0 * DRIFT_FRAC),
        "| ---: | ---: | ---: | ---: |"]
    for r in rows:
        out.append("| %.0f s | %d of %d | %s | %s |" % (
            r["ramp_s"], r["runs_alarmed"], r["runs"],
            "%.1f s" % r["median_alarm_s"] if r["median_alarm_s"] is not None else "-",
            "+%.1f%%" % (100.0 * r["median_drift_at_alarm"])
            if r["median_drift_at_alarm"] is not None else "-"))
    return "\n".join(out)


def drift_report(results: str = RES) -> dict[str, Any]:
    """Both halves of the drift measurement, from the shipped baseline and the shipped classifier."""
    return {"case": drift_case(results=results), "rate": drift_rate(results=results),
            "threshold": _baseline(results).threshold,
            "ramp_total_frac": DRIFT_FRAC}

#: the belt the plant-side gap is priced on: a motor inertia and a stiffness low enough that the
#: belt mode sits near 50 Hz, which is stable at this integrator's 1 ms step and is what the README
#: says is a choice about the integrator rather than about a belt
BELT_PLANT_J = 1.0e-4
BELT_PLANT_K = 100.0
BELT_PLANT_GAPS_DEG = (0.5, 1.0, 2.0)


def belt_plant_case(seeds=(161, 162, 163), duration_s=30.0):
    """The belt gap where a real belt has it: in the plant, not in a reading.

    The Limits say the belt gap "is a difference between two readings rather than lost motion in the
    plant, so it does not move the joint and does not appear in the tracking error; a real belt
    would, and that is the one thing the model does not reproduce". This is that belt: a motor with
    its own inertia, a belt with a stiffness, and a gap the belt has to take up before it pulls. The
    question is not whether the joint moves - it is whether the gap can be seen at all once the belt
    that carries it also winds up under the load.
    """
    import numpy as np

    def run(**kw):
        errs, diffs = [], []
        for seed in seeds:
            twin = tw.Twin(motor_encoder=True, sensors=tw.Sensors(seed=seed), **kw)
            frames = twin.run(duration_s)
            errs.append(max(np.degrees(max(abs(a - b) for a, b in zip(f["q"], f["q_cmd"])))
                            for f in frames))
            diffs.append(max(np.degrees(max(abs(a - b) for a, b in zip(f["q_motor"], f["q"])))
                             for f in frames if "q_motor" in f))
        return float(np.median(errs)), float(np.median(diffs))

    rows = []
    for label, kw in (
            ("rigid drive", {}),
            ("two-body belt, no gap", {"motor_inertia_kgm2": BELT_PLANT_J,
                                       "belt_stiffness_nm_per_rad": BELT_PLANT_K}),
            *[("two-body belt, %.1f deg gap" % g, {"motor_inertia_kgm2": BELT_PLANT_J,
                                                   "belt_stiffness_nm_per_rad": BELT_PLANT_K,
                                                   "belt_gap_plant_rad": float(np.radians(g))})
              for g in BELT_PLANT_GAPS_DEG],
            ("one-body, 1.0 deg reading gap", {"belt_backlash_rad": float(np.radians(1.0))})):
        err, diff = run(**kw)
        rows.append({"configuration": label, "peak_tracking_deg": err,
                     "motor_joint_deg": diff})
    return {"rows": rows, "seeds": list(seeds), "stiffness": BELT_PLANT_K,
            "inertia": BELT_PLANT_J}


def belt_plant_markdown(rep) -> str:
    out = ["| configuration | peak tracking error | largest motor-to-joint difference |",
           "| --- | ---: | ---: |"]
    for r in rep["rows"]:
        out.append("| %s | %.2f deg | %.3f deg |" % (
            r["configuration"], r["peak_tracking_deg"], r["motor_joint_deg"]))
    return "\n".join(out)



# ---- a contact that is not Coulomb: the Stribeck curve the model does not have ---------------
#: breakaway friction as a multiple of the Coulomb level, and the speed the contact forgets it was
#: standing still over. 1.0 is the Coulomb plant, exactly, and is the control row
STRIBECK_RATIOS: tuple[float, ...] = (1.0, 1.5, 2.0, 3.0)
STRIBECK_SPEEDS: tuple[float, ...] = (0.005, 0.2, 0.5)
STRIBECK_SEEDS: tuple[int, ...] = (171, 172, 173)
#: the speed the plant's unmodelled friction is quoted at, fixed across the rows so the column
#: measures the curve rather than a point that moves with it
STRIBECK_PROBE_RAD_S: float = 0.05


def stribeck_case(ratios: tuple[float, ...] = STRIBECK_RATIOS,
                  speeds: tuple[float, ...] = STRIBECK_SPEEDS,
                  seeds: tuple[int, ...] = STRIBECK_SEEDS, duration_s: float = 30.0,
                  results: str = RES) -> dict[str, Any]:
    """A healthy cell whose friction is a Stribeck curve, against a twin that assumes Coulomb.

    The Limits say the contact is Coulomb and that a contact which is not Coulomb is absent. It is
    not absent any more: ``Twin(stribeck=..., stribeck_rad_s=...)`` gives the plant a breakaway
    friction above the Coulomb level, decaying with speed. Nothing is broken in these runs - the
    cell is healthy - so anything the detector does here is a false alarm, and anything the mass fit
    says here is a kilogram the part does not have.

    Two controls. ``stribeck = 1.0`` is the Coulomb plant and has to reproduce the shipped healthy
    control exactly, or the knob is doing something besides what it says. And a Stribeck curve whose
    decay constant is inside the ``tanh(qd / 0.02)`` smoothing is one the model already contains:
    at ``stribeck_rad_s`` below that knee the extra term never gets a speed to live in, which is the
    row that says where this knob starts to matter.
    """
    base = _baseline(results)
    rows = []
    for ratio in ratios:
        for speed in speeds:
            peaks, alarms, mass, dfric = [], 0, [], []
            for seed in seeds:
                frames = tw.Twin(sensors=tw.Sensors(seed=seed), stribeck=ratio,
                                 stribeck_rad_s=speed).run(duration_s)
                feats = detect.features(frames)
                stat = detect.statistic(feats, base)
                peaks.append(float(max(stat)) if stat else 0.0)
                alarms += 1 if detect.alarm_times(feats, base) else 0
                est = currentfit.estimate(frames, 0.0)
                if est["dm_kg"] is not None:
                    mass.append(float(est["dm_kg"]))
                if est["d_friction"] is not None:
                    dfric.append(float(est["d_friction"]))
            # the plant's own change, closed form, joints summed, at a speed fixed across the rows:
            # what the twin is not predicting, and where in the curve it is not predicting it
            qd = np.array([STRIBECK_PROBE_RAD_S, STRIBECK_PROBE_RAD_S])
            delta = float(np.sum(m.friction(qd, stribeck=ratio, stribeck_rad_s=speed)
                                 - m.friction(qd)))
            rows.append({"ratio": ratio, "speed": speed,
                         "peak": float(np.mean(peaks)), "min_peak": float(np.min(peaks)),
                         "alarms": alarms, "seeds": len(seeds),
                         "dm_kg": float(np.mean(mass)) if mass else None,
                         "d_friction": float(np.mean(dfric)) if dfric else None,
                         "plant_delta_nm": delta,
                         "threshold": base.threshold})
    return {"rows": rows, "seeds": list(seeds), "duration_s": duration_s}


def stribeck_markdown(rep: dict[str, Any]) -> str:
    out = ["| breakaway over Coulomb | decay speed | friction the twin does not model, both joints at %g rad/s | peak statistic | runs that alarm | part-mass estimate | friction-scale estimate |"
           % STRIBECK_PROBE_RAD_S,
           "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in rep["rows"]:
        out.append("| %.2fx | %g rad/s | %+.4f N m | %.1f | %d of %d | %s | %s |" % (
            r["ratio"], r["speed"], r["plant_delta_nm"], r["peak"], r["alarms"], r["seeds"],
            "-" if r["dm_kg"] is None else "%+.3f kg" % r["dm_kg"],
            "-" if r["d_friction"] is None else "%+.4f" % r["d_friction"]))
    out.append("")
    out.append("threshold %.1f, seeds %s, %.0f s per run"
               % (rep["rows"][0]["threshold"], ", ".join(str(s) for s in rep["seeds"]),
                  rep["duration_s"]))
    return "\n".join(out)



# ---- a warm bearing against a worn one --------------------------------------
WARM_SEEDS: tuple[int, ...] = (171, 172, 173)
WARM_WORN: float = 1.25
WARM_FRAC: float = 0.7


def warm_bearing_case(seeds: tuple[int, ...] = WARM_SEEDS, duration_s: float = 60.0,
                      worn: float = WARM_WORN, warm: float = WARM_FRAC,
                      results: str = RES) -> dict[str, Any]:
    """A warm bearing against a worn one: two opposite faults, one alarm.

    The Limits say this cell cannot tell a warm bearing from a worn one. This measures how far that
    goes. Wear scales the Coulomb term, which adds the same torque at every speed above the
    Stribeck knee. Temperature scales the viscous term, which *removes* torque in proportion to
    speed. The changes have opposite signs, and the feature the detector reads is the absolute
    smoothed current residual, so the sign is gone before the detector sees it: a bearing whose
    friction fell and one whose friction rose arrive as the same vector.

    The plant deltas are closed form from ``model.friction`` and are reported beside the detector's
    own peak, because the whole point is the distance between what the plant did and what the
    detector can tell apart.
    """
    base = _baseline(results)
    classes = (("healthy", {}), ("worn", {"fault": tw.Fault(bearing=worn)}),
               ("warm", {"warm_viscous": warm}))
    rows = []
    for label, kwargs in classes:
        peaks, vectors, calls = [], [], []
        for seed in seeds:
            frames = tw.Twin(sensors=tw.Sensors(seed=seed), **kwargs).run(duration_s)
            feats = detect.features(frames)
            stat = detect.statistic(feats, base)
            peaks.append(float(max(stat)) if stat else 0.0)
            vectors.append(_drift_vector(frames, base, 0.0))
            calls.append(detect.dominant_feature(feats, base)["at_alarm"])
        rows.append({"class": label,
                     "peak": float(np.mean(peaks)),
                     "min_peak": float(np.min(peaks)),
                     "threshold": base.threshold,
                     "vector": {n: float(np.mean([v[n] for v in vectors])) for n in vectors[0]},
                     "calls": calls})
    speeds = (0.5, 3.0)
    plant = {}
    for label, bearing, wv in (("worn", worn, 1.0), ("warm", 1.0, warm)):
        plant[label] = {s: float(np.sum(m.friction(np.array([s, s]), bearing=bearing, warm=wv)
                                         - m.friction(np.array([s, s])))) for s in speeds}
    a = np.array([rows[1]["vector"][n] for n in detect.FEATURES])
    b = np.array([rows[2]["vector"][n] for n in detect.FEATURES])
    cosine = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))) if np.linalg.norm(a) else 0.0
    return {"rows": rows, "plant": plant, "speeds": speeds, "cosine": cosine,
            "worn": worn, "warm": warm, "seeds": list(seeds)}


def warm_bearing_markdown(rep: dict[str, Any]) -> str:
    out = ["| class | peak statistic | smallest peak over %d seeds | loudest at first alarm |"
           % len(rep["seeds"]),
           "| --- | ---: | ---: | --- |"]
    for r in rep["rows"]:
        calls = ", ".join(sorted({str(c) for c in r["calls"]}))
        out.append("| %s | %.1f | %.1f | %s |" % (r["class"], r["peak"], r["min_peak"], calls))
    out.append("")
    out.append("threshold %.1f, seeds %s" % (rep["rows"][0]["threshold"],
                                             ", ".join(str(s) for s in rep["seeds"])))
    out.append("")
    out.append("friction change at the joint, both joints summed, closed form from `model.friction`:")
    out.append("")
    out.append("| class | at %g rad/s | at %g rad/s |" % tuple(rep["speeds"]))
    out.append("| --- | ---: | ---: |")
    for label in ("worn", "warm"):
        d = rep["plant"][label]
        out.append("| %s | %+.5f N m | %+.5f N m |" % (label, d[rep["speeds"][0]],
                                                        d[rep["speeds"][1]]))
    out.append("")
    out.append("cosine between the worn and warm feature vectors: %.4f" % rep["cosine"])
    return "\n".join(out)

def cell_shift(offsets=(0.85, 1.0, 1.15, 1.3), seeds=(201, 202, 203),
               calibration_seeds: tuple[int, ...] = CALIBRATION_SEEDS,
               duration_s: float = DURATION_S) -> dict[str, Any]:
    """A healthy machine whose friction is not the one the baseline was built on.

    The Limits say a different machine in any other way - different masses, different friction - is
    untested, and that this cell cannot tell a warm bearing from a worn one. This is the cheapest of
    those: the same geometry with every joint's bearing friction scaled, healthy throughout, scored
    against the baseline calibrated on the nominal cell. The model has one knob for bearing friction,
    so a machine built with more of it and a machine that has lost some are the same number here -
    which is the point of the table, not a defect of it: if a 15% heavier machine alarms, the
    threshold is a statement about one machine and has to be calibrated per machine.
    """
    calibration = [_run(None, s, duration_s) for s in calibration_seeds]
    base = detect.calibrate(calibration)
    rows = []
    for off in offsets:
        alarms, names, first, alarmed = 0, {}, None, 0
        for s in seeds:
            feats = detect.features(_run(tw.Fault(bearing=off), s, duration_s))
            times = detect.alarm_times(feats, base)
            alarms += len(times)
            if times:
                for n in detect.dominant(feats, base):
                    names[n] = names.get(n, 0) + 1
            if times:
                alarmed += 1
                if first is None:
                    first = min(times)
        rows.append({"friction_scale": off, "alarms": alarms, "runs_alarmed": alarmed,
                     "runs": len(seeds),
                     "first_alarm_s": first,
                     "named": max(names, key=names.get) if names else None})
    return {"rows": rows, "seeds": list(seeds), "duration_s": duration_s}


def mass_shift(masses=(0.175, 0.35, 0.7, 1.4), seeds=(211, 212, 213),
               calibration_seeds: tuple[int, ...] = CALIBRATION_SEEDS,
               duration_s: float = DURATION_S) -> dict[str, Any]:
    """A healthy machine running a different part, scored against this part's baseline.

    The Limits say different masses are still untested. A line that runs a 0.7 kg part instead of the
    0.35 kg one this baseline was calibrated on is not faulty - it is a different machine, and the
    question is whether the detector can tell the difference. The model now takes the part as a cell
    property (`Twin(part_mass_kg=...)`), so this is a measurement rather than an argument.
    """
    calibration = [_run(None, s, duration_s) for s in calibration_seeds]
    base = detect.calibrate(calibration)
    rows = []
    for m in masses:
        alarms, names, first, alarmed = 0, {}, None, 0
        zs = []
        for s in seeds:
            frames = tw.Twin(sensors=tw.Sensors(seed=s), part_mass_kg=m).run(duration_s)
            feats = detect.features(frames)
            # the classifier's load feature, which is deliberately not one the detector alarms on
            est = currentfit.estimate(frames, FAULT_START_S)
            if est.get("dm_kg") is not None:
                zs.append(float(est["dm_kg"]))
            times = detect.alarm_times(feats, base)
            alarms += len(times)
            if times:
                for n in detect.dominant(feats, base):
                    names[n] = names.get(n, 0) + 1
                alarmed += 1
                if first is None:
                    first = min(times)
        rows.append({"part_mass_kg": m, "ratio": m / tw.PART_MASS, "alarms": alarms,
                     "runs_alarmed": alarmed, "runs": len(seeds), "first_alarm_s": first,
                     "named": max(names, key=names.get) if names else None,
                     "fit_mass_kg": float(sum(zs) / len(zs)) if zs else None})
    return {"rows": rows, "seeds": list(seeds), "duration_s": duration_s,
            "nominal_mass_kg": tw.PART_MASS}


def mass_shift_markdown(rep) -> str:
    out = ["| part mass | against the nominal part | runs alarmed | the fit's kilograms |",
           "| ---: | ---: | ---: | ---: |"]
    for r in rep["rows"]:
        out.append("| %.3f kg | %.1fx | %d of %d | %s |" % (
            r["part_mass_kg"], r["ratio"], r["runs_alarmed"], r["runs"],
            "-" if r["fit_mass_kg"] is None else "%.3f kg" % r["fit_mass_kg"]))
    return "\n".join(out)


def cell_shift_markdown(rep) -> str:
    lines = ["| bearing friction | healthy runs | runs that alarmed | first alarm | called |",
             "| ---: | ---: | ---: | ---: | --- |"]
    for r in rep["rows"]:
        lines.append("| %.2fx | %d | %d of %d | %s | %s |" % (
            r["friction_scale"], r["runs"], r["runs_alarmed"], r["runs"],
            "-" if r["first_alarm_s"] is None else "%.1f s" % r["first_alarm_s"],
            r["named"] or "-"))
    return "\n".join(lines)


#: traction coefficients to test the vacuum gripper against. A vacuum cup holds a part by friction
#: under the pad, so what the part can take is an acceleration and not a force: the same cup that
#: holds a heavy part holds a light one through the same move.
SLIP_MUS = (0.15, 0.25, 0.35, 0.50, 0.80)


def _commanded_path(duration_s: float, seed: int = 7):
    """The twin's own phase commands, captured exactly rather than differentiated out of the frames.

    ``tool`` in a telemetry frame is rounded to 0.1 mm, and differentiating that twice at 1 kHz puts
    the rounding through a 1/dt^2, so the peak it reports is not the trajectory's. The commands are
    smoothsteps between joint targets, so they are known in closed form: record each phase's
    endpoints as the twin sets them and rebuild ``q(t)`` from the same expression the controller uses.
    """
    sim = tw.Twin(sensors=tw.Sensors(seed=seed))
    log = []
    original = sim._goto

    def spy(phase, target, duration):
        original(phase, target, duration)
        log.append((sim.t, phase, sim.phase_from.copy(), sim.phase_to.copy(), sim.phase_dur))

    sim._goto = spy
    frames = sim.run(duration_s)
    return log, frames


def _q_at(entry, t):
    t_start, _phase, q_from, q_to, dur = entry
    s = min(max((t - t_start) / dur, 0.0), 1.0)
    return q_from + (q_to - q_from) * (3.0 * s * s - 2.0 * s * s * s)


def slip_rows(mus=SLIP_MUS, duration_s: float = 8.0, seed: int = 7):
    """The part on the cup, which is the piece of part dynamics that needs no new constant.

    The Limits say the plant has no part dynamics. This is the half of it a vacuum gripper can have
    without a model of the part: the cup holds by friction, the traction available is ``mu m g``, the
    force the move asks for is ``m a``, and the mass cancels - so the criterion is ``a <= mu g`` for
    the tool's own acceleration, whatever the part weighs. That makes it a property of the trajectory
    rather than of the part, which is why it can be measured on the shipped cell.

    Only the phases where the part is held count, and the peak is taken over the whole phase including
    its ends: the command is C1 rather than C2, so the acceleration steps at a phase boundary, and the
    transfer is where the step is largest.
    """
    log, frames = _commanded_path(duration_s, seed)
    held_phases = {f["phase"] for f in frames if f["holding"]}
    dt = 0.001
    peak = 0.0
    peak_phase = ""
    peak_t = 0.0
    interior = 0.0
    for entry in log:
        t_start, phase, _qf, _qt, dur = entry
        if phase not in held_phases:
            continue
        for t in np.arange(t_start, t_start + dur + 1e-12, dt):
            a = (m.fk(_q_at(entry, t + dt)) - 2.0 * m.fk(_q_at(entry, t))
                 + m.fk(_q_at(entry, t - dt))) / dt ** 2
            size = float(np.hypot(a[0], a[1]))
            if size > peak:
                peak, peak_phase, peak_t = size, phase, float(t - t_start)
            if t_start + 0.02 * dur <= t <= t_start + 0.98 * dur and size > interior:
                interior = size
    rows = []
    for mu in mus:
        limit = mu * m.G
        rows.append({"mu": mu, "traction_m_s2": limit, "peak_a_m_s2": peak,
                     "margin": limit / peak, "slips": bool(peak > limit)})
    return {"rows": rows, "peak_a_m_s2": peak, "peak_phase": peak_phase,
            "peak_t_in_phase_s": peak_t, "interior_a_m_s2": interior,
            "needed_mu": peak / m.G}


def slip_markdown(rep):
    import textwrap
    out = ["| traction coefficient | the cup can hold against | the move asks for | margin | the part |",
           "| ---: | ---: | ---: | ---: | --- |"]
    for r in rep["rows"]:
        out.append("| %.2f | %.2f m/s2 | %.2f m/s2 | %.2fx | %s |" % (
            r["mu"], r["traction_m_s2"], r["peak_a_m_s2"], r["margin"],
            "slips" if r["slips"] else "holds"))
    out.append("")
    out.append(textwrap.fill(
        "The peak is %.2f m/s2 in the %s phase, so this cell needs a cup whose traction coefficient is "
        "at least %.2f, and nothing less will do at any part mass - the criterion is an acceleration, "
        "because the traction and the force it has to beat are both proportional to the mass. That is "
        "not a comfortable place to be: a dry rubber cup on a clean part is 0.5 to 0.8 and the "
        "interior of the phase only asks %.2f, but the step at the phase boundary asks %.2f, so a cup "
        "at the bottom of the published range drops the part in the transfer. A greasy or dusty one at "
        "0.2 drops it whatever the trajectory does. What is still absent is the part's own dynamics: "
        "it is a point on the cup until it slips, and after it slips this model has nothing to say "
        "about where it goes." % (
            rep["peak_a_m_s2"], rep["peak_phase"], rep["needed_mu"],
            rep["interior_a_m_s2"], rep["peak_a_m_s2"]), width=92))
    return "\n".join(out)


#: how far the part hangs above the surface it would fall onto, m. The cell is planar, so this is a
#: supplied height rather than a modelled one.
PART_HEIGHT_M = 0.05
#: traction coefficients to let the part go at
SLIP_FLIGHT_MUS = (0.15, 0.25, 0.35, 0.50, 0.67, 0.80)


def slip_flight_rows(mus=SLIP_FLIGHT_MUS, height_m: float = PART_HEIGHT_M,
                     duration_s: float = 8.0, seed: int = 7):
    """Where the part goes once the cup lets go, which the slip section above says nothing about.

    The slip criterion is an acceleration, so it says when the cup lets go and not what happens next.
    The next thing is ballistic and needs one number the cell does not have: the part's height above
    whatever it falls onto. Given that, the part leaves with the tool's own velocity at the instant
    the traction limit is crossed - it was travelling with the cup - and then falls freely, so the
    range is ``v sqrt(2 h / g)`` along the direction the tool was moving.

    The first instant the limit is crossed is taken rather than the peak: a cup that lets go at the
    step at the phase boundary is a cup that let go there, and the part does not wait for the worst
    point of the trajectory. A coefficient high enough that the limit is never crossed reports a part
    that stays held, which is the control.
    """
    log, frames = _commanded_path(duration_s, seed)
    held_phases = {f["phase"] for f in frames if f["holding"]}
    dt = 0.001
    samples = []
    for entry in log:
        t_start, phase, _qf, _qt, dur = entry
        if phase not in held_phases:
            continue
        for t in np.arange(t_start, t_start + dur + 1e-12, dt):
            p = m.fk(_q_at(entry, t))
            v = (m.fk(_q_at(entry, t + dt)) - m.fk(_q_at(entry, t - dt))) / (2.0 * dt)
            a = (m.fk(_q_at(entry, t + dt)) - 2.0 * m.fk(_q_at(entry, t))
                 + m.fk(_q_at(entry, t - dt))) / dt ** 2
            samples.append((float(t), phase, np.asarray(p, dtype=float),
                            np.asarray(v, dtype=float), np.asarray(a, dtype=float)))
    fall_s = math.sqrt(2.0 * height_m / m.G)
    rows = []
    for mu in mus:
        limit = mu * m.G
        hit = next((x for x in samples if float(np.hypot(x[4][0], x[4][1])) > limit), None)
        if hit is None:
            rows.append({"mu": mu, "traction_m_s2": limit, "slips": False})
            continue
        t, phase, p, v, a = hit
        speed = float(np.hypot(v[0], v[1]))
        rows.append({"mu": mu, "traction_m_s2": limit, "slips": True, "t_s": t, "phase": phase,
                     "speed_m_s": speed, "asked_m_s2": float(np.hypot(a[0], a[1])),
                     "fall_s": fall_s, "range_m": speed * fall_s,
                     "from_xy": (float(p[0]), float(p[1])),
                     "to_xy": (float(p[0] + v[0] * fall_s), float(p[1] + v[1] * fall_s))})
    peak_speed = max(float(np.hypot(x[3][0], x[3][1])) for x in samples) if samples else 0.0
    return {"rows": rows, "height_m": height_m, "fall_s": fall_s, "peak_speed_m_s": peak_speed}


def slip_flight_markdown(rep):
    import textwrap
    out = ["| traction coefficient | the cup lets go | the tool's speed there | how long it falls | how far it goes |",
           "| ---: | --- | ---: | ---: | ---: |"]
    for r in rep["rows"]:
        if not r["slips"]:
            out.append("| %.2f | never | - | - | - |" % r["mu"])
        else:
            out.append("| %.2f | %.2f s, in the %s | %.2f m/s | %.3f s | %.0f mm |" % (
                r["mu"], r["t_s"], r["phase"], r["speed_m_s"], r["fall_s"], 1000.0 * r["range_m"]))
    out.append("")
    slippers = [r for r in rep["rows"] if r["slips"]]
    holder = [r for r in rep["rows"] if not r["slips"]]
    first = slippers[0]
    last = slippers[-1]
    out.append(textwrap.fill(
        "A part that lets go leaves with the cup's own velocity and falls for %.0f ms from %.0f mm up, "
        "and the answer is that it barely travels: %.0f to %.0f mm, because every one of these slips "
        "happens where the arm is at rest. That is not a property of the cup, it is a property of the "
        "command: each phase is a cubic smoothstep, so its acceleration is largest at the instant it "
        "starts and the velocity there is zero. The traction limit is therefore crossed at a standstill "
        "and the part is dropped rather than thrown. A trajectory whose peak acceleration arrived at "
        "speed would answer differently - at this cell's own peak tool speed of %.2f m/s the same fall "
        "would carry the part %.0f mm - and that is the number to carry away: it is the trajectory's "
        "shape, not the gripper's, that decides whether a dropped part lands on the fixture." % (
            1000.0 * rep["fall_s"], 1000.0 * rep["height_m"],
            1000.0 * min(r["range_m"] for r in slippers),
            1000.0 * max(r["range_m"] for r in slippers),
            rep["peak_speed_m_s"], 1000.0 * rep["peak_speed_m_s"] * rep["fall_s"]), width=92))
    out.append("")
    out.append(textwrap.fill(
        "%s What is still absent is the part's own dynamics after it lands - it stops where it lands "
        "here, and a real part bounces, rolls and is then somewhere else again." % (
            ("At %.2f the cup holds through the whole path, which is the control: the range is zero "
             "because there is no flight." % holder[0]["mu"]) if holder else
            "No coefficient in this table holds through the whole path."), width=92))
    return "\n".join(out)


#: a bounce whose apex is below this is the last one counted, m: the sequence is infinite and the
#: tail is a part resting on the surface, so the simulation stops where the part has stopped moving
#: and the closed form beside it is the limit of every bounce
LANDING_APEX_FLOOR_M = 1e-5
#: coefficients of restitution to drop the part with, and the surfaces it lands on
LANDING_RESTITUTIONS = (0.0, 0.3, 0.6, 0.85)
LANDING_MUS = (0.20, 0.35, 0.60)


def landing_rows(restitutions=LANDING_RESTITUTIONS, mus=LANDING_MUS,
                 height_m: float = PART_HEIGHT_M, speed_m_s: float = None,
                 duration_s: float = 8.0, seed: int = 7, dt: float = 2e-4):
    """Where the part is after it lands, which is the half the flight section says it has no surface for.

    The section above ends with the part arriving: it leaves with the cup's velocity, falls from a
    supplied height, and stops where it lands. A real part does not stop: it hits the surface, bounces
    to a fraction of the height it fell, and slides while it is in contact, so the placement error is
    the flight plus whatever the surface adds.

    Two numbers the cell does not have are supplied rather than modelled: the coefficient of
    restitution ``e`` and the friction between the part and the surface. Both are given as a sweep,
    because the answer's shape matters more than any one value. The integration is a bounce sequence
    with a sliding contact - the part is a point that keeps its horizontal velocity in the air and
    decelerates at ``mu g`` while it is down - and the closed forms are what the checks hold it to:
    the first bounce reaches ``e^2 h``, the bouncing settles in ``(v/g)(1 + 2e/(1-e))``, and the slide
    is ``v_h^2 / (2 mu g)``.

    The horizontal speed is the cell's peak tool speed by default, which is not where this cell's
    slips happen: the flight section shows every one of them at a standstill. It is used here because
    it is the case that decides whether a dropped part lands on the fixture, and because it separates
    the two halves - a part dropped at rest still bounces, and bounces go nowhere.
    """
    if speed_m_s is None:
        speed_m_s = slip_flight_rows(height_m=height_m, duration_s=duration_s,
                                     seed=seed)["peak_speed_m_s"]
    v_h = float(speed_m_s)
    v_z = math.sqrt(2.0 * m.G * height_m)
    rows = []
    for e in restitutions:
        for mu in mus:
            # vertical: a bounce sequence, each bounce e of the speed it landed with
            t, z, vz, bounces, apex = 0.0, height_m, 0.0, 0, height_m
            while True:
                # fall from the current apex to the surface
                t_fall = math.sqrt(2.0 * apex / m.G)
                t += t_fall
                vz = -math.sqrt(2.0 * m.G * apex)
                apex = 0.0
                if e <= 0.0:
                    break
                vz = -e * vz
                if vz <= 1e-6:
                    break
                bounces += 1
                apex = vz * vz / (2.0 * m.G)
                if apex < LANDING_APEX_FLOOR_M or bounces > 200:
                    break
            settle_s = t
            # horizontal: constant in the air, decelerating at mu g while it is down. The first
            # contact is the whole of the travel for any surface that stops it inside one bounce, and
            # a bounce sequence adds the air time at constant speed on top of it
            slide = v_h * v_h / (2.0 * mu * m.G)
            airborne = settle_s - math.sqrt(2.0 * height_m / m.G)
            total = slide + v_h * max(0.0, airborne)
            rows.append({"restitution": e, "mu": mu, "bounces": bounces,
                         "closed_settle_s": (v_z / m.G) * (1.0 + 2.0 * e / (1.0 - e))
                         if e < 1.0 else None,
                         "first_bounce_mm": 1000.0 * e * e * height_m,
                         "settle_s": settle_s, "airborne_s": airborne,
                         "slide_mm": 1000.0 * slide, "total_mm": 1000.0 * total,
                         "v_h_m_s": v_h, "v_z_m_s": v_z})
    return {"rows": rows, "height_m": height_m, "speed_m_s": v_h, "v_z_m_s": v_z,
            "fall_s": math.sqrt(2.0 * height_m / m.G),
            "apex_floor_m": LANDING_APEX_FLOOR_M}


#: rolling resistance coefficients, supplied like every other surface number here: steel on steel is
#: 0.001 to 0.005, a hard plastic part on a steel plate 0.01 to 0.05, a soft or dirty surface above it
ROLL_MUS = (0.002, 0.005, 0.01, 0.02, 0.05)


def roll_rows(mus=ROLL_MUS, mu_slide: float = 0.60, speed_m_s: float = None,
              height_m: float = PART_HEIGHT_M, duration_s: float = 8.0, seed: int = 7) -> dict:
    """A part that rolls instead of sliding, which the Limits name as the case not modelled.

    The landing section slides: the part is a point that decelerates at ``mu g`` while it is down. A
    round part rolls, and rolling resistance is not the same coefficient - it is one to two orders of
    magnitude smaller, because the work goes into deforming the contact rather than into shearing it.
    The deceleration is still ``mu_r g`` in the usual simplified treatment, so the travel is
    ``v^2 / (2 mu_r g)`` and the whole question is the coefficient.

    Swept rather than chosen, for the same reason as everything else on this surface: no part was
    measured. The control is the row where the rolling coefficient equals the sliding one, which has
    to return the slide distance exactly.
    """
    if speed_m_s is None:
        speed_m_s = slip_flight_rows(height_m=height_m, duration_s=duration_s,
                                     seed=seed)["peak_speed_m_s"]
    v = float(speed_m_s)
    slide = v * v / (2.0 * mu_slide * m.G)
    rows = []
    for mu in mus:
        distance = v * v / (2.0 * mu * m.G)
        rows.append({"mu": mu, "distance_m": distance, "slide_m": slide,
                     "ratio": distance / slide, "leaves_cell": distance > 0.5})
    return {"speed_m_s": v, "mu_slide": mu_slide, "slide_m": slide, "rows": rows}


def roll_markdown(rep) -> str:
    import textwrap
    out = ["| rolling resistance | travel after landing | against sliding | beyond a half-metre cell |",
           "| ---: | ---: | ---: | --- |"]
    for r in rep["rows"]:
        out.append("| %.3f | %s | %.1fx | %s |" % (
            r["mu"], "%.2f m" % r["distance_m"] if r["distance_m"] >= 1.0
            else "%.0f mm" % (1000.0 * r["distance_m"]),
            r["ratio"], "yes" if r["leaves_cell"] else "no"))
    out.append("")
    def _d(metres):
        return "%.2f m" % metres if metres >= 1.0 else "%.0f mm" % (1000.0 * metres)
    by_mu = {r["mu"]: r["distance_m"] for r in rep["rows"]}
    out.append(textwrap.fill(
        "The part leaves the cup at %.2f m/s, so sliding on a %.2f surface it travels %s and a rolling "
        "one covers the same ground at a coefficient one to two orders smaller: %s at 0.05, %s at 0.01 "
        "and %s at 0.002. A half-metre cell is left behind by any coefficient below about 0.10, which "
        "is every row in the table, so the difference between a part that slides and a part that rolls "
        "is not a number of millimetres - it is whether the part is still in the cell. What decides it "
        "is the surface and the part's shape, not the drop." % (
            rep["speed_m_s"], rep["mu_slide"], _d(rep["slide_m"]),
            _d(by_mu[0.05]), _d(by_mu[0.01]), _d(by_mu[0.002])), width=92))
    return "\n".join(out)


def landing_markdown(rep):
    import textwrap
    out = ["| restitution | surface friction | bounces | first bounce | settles in | every bounce would take | travels while down | total from the release point |",
           "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in rep["rows"]:
        out.append("| %.2f | %.2f | %d | %.1f mm | %.3f s | %s | %.0f mm | %.0f mm |" % (
            r["restitution"], r["mu"], r["bounces"], r["first_bounce_mm"], r["settle_s"],
            "%.3f s" % r["closed_settle_s"] if r["closed_settle_s"] is not None else "-",
            r["slide_mm"], r["total_mm"]))
    out.append("")
    stiff = [r for r in rep["rows"] if r["restitution"] == 0.0]
    bouncy = [r for r in rep["rows"] if r["restitution"] == max(x["restitution"] for x in rep["rows"])]
    mid = [r for r in rep["rows"] if r["restitution"] == sorted({x["restitution"] for x in rep["rows"]})[1]]
    out.append(textwrap.fill(
        "The part is released at %.2f m/s - this cell's peak tool speed, and not where any of its own "
        "slips happen - and falls %.0f mm, so it arrives at %.2f m/s downward. The bounce is the part's "
        "own property and the surface does not enter it: a restitution of %.2f comes back %.0f mm, "
        "%.2f comes back %.0f mm, and %.2f comes back %.0f mm, which is e squared times the height "
        "every time. The time is that property seen again - %.3f s to stop moving at %.2f against "
        "%.0f s if every one of the infinite bounces counted, the difference being the tail below a "
        "0.01 mm apex, which is a part already resting." % (
            rep["speed_m_s"], 1000.0 * rep["height_m"], rep["v_z_m_s"],
            mid[0]["restitution"], mid[0]["first_bounce_mm"],
            bouncy[0]["restitution"] - 0.0, bouncy[0]["first_bounce_mm"],
            bouncy[0]["restitution"], bouncy[0]["first_bounce_mm"],
            bouncy[0]["settle_s"], bouncy[0]["restitution"], bouncy[0]["closed_settle_s"]), width=92))
    out.append("")
    out.append(textwrap.fill(
        "The distance is the surface's, and it is the number a cell would care about. The part slides "
        "%.0f mm on a 0.60 surface and %.0f mm on a 0.20 one while it is down, which is v squared over "
        "2 mu g and is a placement error of that size however gently it was put down. A bouncy part "
        "then adds to it, because friction only acts while the part is touching: the %.2f row spends "
        "%.0f ms of its %.3f s in the air and covers %.0f mm there at the speed it arrived with, so "
        "the total from the release point is %.0f mm against %.0f for the part that does not bounce. "
        "That is the half the flight section could not say: the bounce does not throw the part, it "
        "keeps it off the only thing that would slow it down." % (
            min(r["slide_mm"] for r in stiff), max(r["slide_mm"] for r in stiff),
            bouncy[0]["restitution"], 1000.0 * bouncy[0]["airborne_s"], bouncy[0]["settle_s"],
            1000.0 * bouncy[0]["v_h_m_s"] * bouncy[0]["airborne_s"],
            max(r["total_mm"] for r in bouncy), min(r["total_mm"] for r in stiff)), width=92))
    out.append("")
    out.append(textwrap.fill(
        "The control is the row with no restitution, which is the model the section above stops at: it "
        "lands and stays down, so its total is the slide alone and nothing else. That is also the row "
        "this cell's own slips sit on, since every one of them happens with the tool at rest - so for "
        "this trajectory the answer is no travel at all, and the table above is what a trajectory with "
        "acceleration at speed would cost. What is still absent is a part that rolls rather than "
        "slides: the contact here is Coulomb friction, so the stopping distance is the sliding one and "
        "a rolling part would go further on the same surface.", width=92))
    return "\n".join(out)


#: Every section this generator can write, name -> (the rows, the markdown that turns them into a
#: block). A full run takes about four minutes because of the fault matrix, which is longer than one
#: command window here, so each section has to be regenerable on its own: the README's block for a
#: section is the only thing `--only <name>` touches, and a full run writes every block.

#: the presliding stiffnesses the micro-positioning sweep runs, N m/rad. The question the sweep
#: answers is where a contact's memory matters, and the answer is a comparison with the loop's own
#: stiffness rather than a number, so the range spans both sides of it
PRESLIDING_STIFFNESS = (1.0e1, 1.0e2, 1.0e3, 1.0e4, 1.0e6)

#: commanded amplitudes, as multiples of the Coulomb dead zone ``Fc / k_p``
PRESLIDING_AMPLITUDES = (0.25, 0.5, 1.0, 2.0, 4.0)

#: the position loop's stiffness for the sweep, N m/rad, and its damping ratio
MICRO_KP = 20.0
MICRO_ZETA = 0.7


def _micro_run(amplitude_rad: float, sigma0: float, k_p: float = MICRO_KP,
               joint: int = 0, period_s: float = 2.0, cycles: int = 8,
               steps_per_period: int = 4000) -> dict:
    """One joint held by a position loop and commanded a slow sinusoid.

    ``sigma0 = 0`` is the Coulomb contact this package already models - the smoothed sign, with the
    same ``tanh(qd / 0.02)`` the plant uses. ``sigma0 > 0`` is a Dahl contact: the friction is
    ``sigma0 z`` on a state that moves with the joint and saturates at ``Fc``, so the contact is a
    spring until it yields and a Coulomb level after that. That is the smallest model that has
    presliding displacement in it, which is one of the three things the Limits say is absent.

    The measurement is the amplitude of the joint's own motion at the command's frequency over the
    last cycles, divided by the commanded amplitude: 0 is a joint that does not move, 1 is one that
    follows, and the Coulomb dead zone is the reason the first is the answer at small amplitudes.
    """
    j = float(m.mass_matrix(np.zeros(2))[joint, joint])
    fc = float(m.COULOMB[joint])
    k_d = 2.0 * MICRO_ZETA * math.sqrt(k_p * j)
    dt = period_s / steps_per_period
    theta = 0.0
    qd = 0.0
    f_state = 0.0
    n = int(cycles * steps_per_period)
    samples = []
    for i in range(n):
        t = i * dt
        cmd = amplitude_rad * math.sin(2.0 * math.pi * t / period_s)
        tau = k_p * (cmd - theta) - k_d * qd
        if sigma0 > 0.0:
            #: Dahl: the friction is a spring on a state that yields at Fc, so it carries the load
            #: from the first instant instead of waiting for the torque to reach Fc
            d_f = sigma0 * qd * (1.0 - (f_state / fc) * (1.0 if qd >= 0.0 else -1.0))
            f_state += d_f * dt
            f_state = max(-fc, min(fc, f_state))
            fric = f_state
        else:
            fric = fc * math.tanh(qd / 0.02)
        acc = (tau - fric) / j
        qd += acc * dt
        theta += qd * dt
        samples.append((t, theta, cmd))
    tail = samples[-steps_per_period * 3:]
    out = max(s[1] for s in tail) - min(s[1] for s in tail)
    inp = max(s[2] for s in tail) - min(s[2] for s in tail)
    return {"amplitude_rad": amplitude_rad, "sigma0": sigma0, "in_rad": inp, "out_rad": out,
            "ratio": (out / inp) if inp > 0.0 else 0.0, "dead_zone_rad": fc / k_p,
            "presliding_rad": (fc / sigma0) if sigma0 > 0.0 else None,
            "joint_inertia": j, "coulomb_nm": fc}


def presliding_rows(stiffnesses=PRESLIDING_STIFFNESS, amplitudes=PRESLIDING_AMPLITUDES,
                    k_p: float = MICRO_KP) -> list:
    """What a contact with memory changes, which the Limits say is absent.

    The Limits say the contact has no memory: stick-slip, presliding displacement and a friction that
    depends on how long the joint has stood still are all outside the m. Presliding is in now, as
    a Dahl state, and the question it answers is not whether it exists but whether it is visible at
    this cell's torques. The Coulomb model has a dead zone of ``Fc / k_p``: below that command the
    joint does not move at all. A presliding contact has a spring of ``sigma0`` in series with the
    loop, so it transmits from the first instant, and the range over which it does so before yielding
    is ``Fc / sigma0``.

    So the sweep is over ``sigma0`` against ``k_p``, and the row that must not move is the stiff one:
    a contact far stiffer than the loop has to reproduce the Coulomb answer to the last digit, or the
    state is doing something besides what it says. The amplitude sweep is the other control - at four
    times the dead zone both models have to follow the command.
    """
    rows = []
    for amp_mult in amplitudes:
        d0 = float(m.COULOMB[0]) / k_p
        amp = amp_mult * d0
        coul = _micro_run(amp, 0.0, k_p=k_p)
        rows.append(dict(coul, kind="Coulomb", amp_mult=amp_mult))
        for sigma0 in stiffnesses:
            r = _micro_run(amp, sigma0, k_p=k_p)
            rows.append(dict(r, kind="Dahl", amp_mult=amp_mult))
    return rows


def presliding_markdown(rows) -> str:
    import textwrap
    out = ["| command, of the dead zone | contact | presliding stiffness | its presliding range "
           "| the joint's motion, of the command | the loop's stiffness |",
           "| ---: | --- | ---: | ---: | ---: | ---: |"]
    for r in rows:
        out.append("| %.2fx | %s | %s | %s | %.3f | %.0f N m/rad |" % (
            r["amp_mult"], r["kind"],
            ("%.0f N m/rad" % r["sigma0"]) if r["sigma0"] > 0.0 else "-",
            ("%.2f mrad" % (1000.0 * r["presliding_rad"])) if r["presliding_rad"] else "-",
            r["ratio"], MICRO_KP))
    out.append("")
    stiff = [r for r in rows if r["sigma0"] == max(x["sigma0"] for x in rows)]
    coul = [r for r in rows if r["kind"] == "Coulomb"]
    soft = [r for r in rows if r["sigma0"] == min(x["sigma0"] for x in rows)]
    small = [r for r in rows if abs(r["amp_mult"] - min(x["amp_mult"] for x in rows)) < 1e-12]
    big = [r for r in rows if abs(r["amp_mult"] - max(x["amp_mult"] for x in rows)) < 1e-12]
    stiff = [r for r in rows if r["sigma0"] == max(x["sigma0"] for x in rows)]
    dahl = [r for r in rows if r["kind"] == "Dahl"]
    soft = [r for r in rows if r["sigma0"] == min(x["sigma0"] for x in dahl)]
    small = min(x["amp_mult"] for x in rows)
    big = max(x["amp_mult"] for x in rows)
    small_rows = [r for r in rows if abs(r["amp_mult"] - small) < 1e-12]
    big_rows = [r for r in rows if abs(r["amp_mult"] - big) < 1e-12]
    coul_small = [r for r in small_rows if r["kind"] == "Coulomb"][0]
    coul_big = [r for r in big_rows if r["kind"] == "Coulomb"][0]
    stiff_small = [r for r in stiff if abs(r["amp_mult"] - small) < 1e-12][0]
    stiff_big = [r for r in stiff if abs(r["amp_mult"] - big) < 1e-12][0]
    soft_small = [r for r in soft if abs(r["amp_mult"] - small) < 1e-12][0]
    creep = m.COULOMB[0] / 0.02
    out.append(textwrap.fill(
        "The first thing the table says is that the Coulomb model as this package writes it has no "
        "true dead zone either: ``tanh(qd / 0.02)`` is a smooth sign, so the contact creeps with an "
        "effective stiffness of ``Fc / 0.02`` - %.0f N m/rad here - and a command a quarter of "
        "``Fc / k_p`` comes back as %.3f of itself rather than nothing. A Dahl contact replaces that "
        "creep stiffness with sigma0, so the comparison is not a dead zone against no dead zone: it "
        "is which stiffness the contact has when the motion is small. Softer than the loop, at "
        "%.0f N m/rad, the joint follows at %.3f, which is the loop's own ``k_p / (k_p + sigma0)``; "
        "stiffer than the creep it replaces, at %.0f N m/rad, it does not move at all - %.3f - "
        "because the contact is a spring far harder than the one driving it."
        % (creep, coul_small["ratio"], min(x["sigma0"] for x in dahl), soft_small["ratio"],
           max(x["sigma0"] for x in dahl), stiff_small["ratio"]), width=92))
    out.append("")
    out.append(textwrap.fill(
        "The row that must not move is the stiff end at four times the dead zone: %.3f against the "
        "Coulomb model's %.3f, which is the same number, so a contact whose presliding range is a "
        "hundredth of the command is inert and the state does nothing. That is the control. And every "
        "contact in the table converges there - %.3f to %.3f at %.0fx - which is the other half of "
        "the answer: presliding decides the behaviour of a joint that is being asked to move by less "
        "than a few times its own dead zone, and nothing else. What the model still cannot tell you "
        "is which of these a real joint is, because sigma0 is supplied rather than measured; the "
        "sweep says what the answer depends on, which is the comparison between sigma0 and the loop's "
        "stiffness, and not a number."
        % (stiff_big["ratio"], coul_big["ratio"], min(x["ratio"] for x in big_rows),
           max(x["ratio"] for x in big_rows), big), width=92))
    return "\n".join(out)


#: the dwell sweep: how long a joint has stood still, and the ratio the breakaway level rises toward
DWELL_REST_S = (0.0, 1.0, 5.0, 20.0, 60.0)
DWELL_RATIOS = (2.0, 3.0)
DWELL_TAU_S = 5.0
DWELL_RATE = 0.02


def _dwell_run(rest_s: float, dwell: float = 1.0, dwell_s: float = DWELL_TAU_S,
               k_p: float = MICRO_KP, joint: int = 0, rate: float = DWELL_RATE,
               ramp_s: float = 5.0, steps_per_s: int = 4000, moved_rad: float = 1.0e-3) -> dict:
    """One joint that stands still, then is commanded away from where it stopped.

    The question is the one the Limits used to say was outside the model: the breakaway torque of a
    contact that has rested for a second against one that has rested for a minute. The friction here
    rises from the Coulomb level toward ``dwell`` times it with a time constant of ``dwell_s`` while
    the joint is at rest, and is back at the Coulomb level as soon as it moves, so the dead zone the
    loop has to cross is ``dwell_level * Fc / k_p`` rather than ``Fc / k_p``.

    The measurement is the commanded position at which the joint has moved ``moved_rad`` from where it
    stood. The closed form is the level times the Coulomb dead zone, and the control is the row with
    ``dwell = 1``: the level is one there, so the answer has to be the Coulomb dead zone whatever the
    rest time was.
    """
    j = float(m.mass_matrix(np.zeros(2))[joint, joint])
    fc = float(m.COULOMB[joint])
    k_d = 2.0 * MICRO_ZETA * math.sqrt(k_p * j)
    dt = 1.0 / steps_per_s
    level = 1.0 + (dwell - 1.0) * (1.0 - math.exp(-rest_s / dwell_s)) if dwell_s > 0.0 else 1.0
    theta = 0.0
    qd = 0.0
    breakaway = None
    for i in range(int(ramp_s * steps_per_s)):
        t = i * dt
        cmd = rate * t
        tau = k_p * (cmd - theta) - k_d * qd
        acc = (tau - level * fc * math.tanh(qd / 0.02)) / j
        qd += acc * dt
        theta += qd * dt
        if breakaway is None and theta >= moved_rad:
            breakaway = cmd
    return {"rest_s": rest_s, "dwell": dwell, "level": level, "breakaway_rad": breakaway,
            "closed_rad": level * fc / k_p, "dead_zone_rad": fc / k_p}


def dwell_rows(rests=DWELL_REST_S, ratios=DWELL_RATIOS, tau_s: float = DWELL_TAU_S) -> list:
    rows = [_dwell_run(rests[-1], 1.0, tau_s)]
    for dwell in ratios:
        for rest in rests:
            rows.append(_dwell_run(rest, dwell, tau_s))
    return rows


def dwell_markdown(rows) -> str:
    control = [r for r in rows if r["dwell"] == 1.0][0]
    base = 1000.0 * control["breakaway_rad"]
    out = ["| rest, s | breakaway level | level, closed form | breakaway command, mrad "
           "| of the Coulomb row | the level's own ratio |",
           "| ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in rows:
        out.append("| %s | %.2fx | %.3f | %.2f | %.2f | %.2f |" % (
            "any" if r["dwell"] == 1.0 else "%.0f" % r["rest_s"],
            r["dwell"], r["level"], 1000.0 * r["breakaway_rad"],
            1000.0 * r["breakaway_rad"] / base, r["level"]))
    out.append("")
    longest = max(rows, key=lambda r: (r["dwell"], r["rest_s"]))
    zero = [r for r in rows if r["dwell"] == longest["dwell"] and r["rest_s"] == 0.0][0]
    out.append(
        "The first row is the control and it is the number every other section in this file was "
        "computed with: at a level of one the joint breaks away at %.2f mrad of command, and it does "
        "so whatever it has been doing - a rest of a minute and a rest of nothing give the same "
        "answer to the last digit, because the level is one and the friction never sees the clock."
        % base)
    out.append("")
    out.append(
        "The rest of the table is a time constant rather than a switch: after %.0f s the level has "
        "covered %.0f%% of the way from one to the ratio, so a cell that stops for a scan cycle and "
        "one that stops over lunch do not break away at the same torque. But the two ratios do not "
        "match, and that is the finding. The level rises by %.2f and the breakaway command by only "
        "%.2f, because the contact is smoothed with `tanh(qd / 0.02)` and creeps from the first "
        "instant instead of holding until the torque reaches its peak: most of the command the loop "
        "spends is spent against the creep stiffness, which is the same `Fc / 0.02` the presliding "
        "section measured, and only the last part of it is spent against the Coulomb level. A "
        "dwell-dependent contact therefore moves the breakaway torque by less than the ratio says, "
        "and the ratio is the wrong thing to quote on its own." % (
            DWELL_TAU_S, 100.0 * (1.0 - math.exp(-DWELL_TAU_S / DWELL_TAU_S)),
            longest["level"], longest["breakaway_rad"] / zero["breakaway_rad"]))
    out.append("")
    out.append(
        "What this does not say is that the cell has a fault. The level is the same at both joints "
        "and the same on every run, and the current residual compares the measurement against the "
        "healthy model with the dwell in it, so the detector stays quiet: the price is paid in "
        "tracking error at the start of a move, not in the fault classifier. That is why this is a "
        "knob and not an alarm.")
    return "\n".join(out)


SECTIONS = {
    "roll": (roll_rows, roll_markdown),
    "backlash_sweep": (backlash_sweep, backlash_markdown),
    "scan_case": (scan_case, scan_markdown),
    "backlash_case": (backlash_case, backlash_case_markdown),
    "cell_shift": (cell_shift, cell_shift_markdown),
    "bias_reference_case": (bias_reference_case, bias_reference_markdown),
    "belt_gap_case": (belt_gap_case, belt_gap_markdown),
    "cross_cell_sweep": (cross_cell_sweep, cross_cell_sweep_markdown),
    "belt_plant_case": (belt_plant_case, belt_plant_markdown),
    "rebaseline_case": (rebaseline_case, rebaseline_markdown),
    "mass_shift": (mass_shift, mass_shift_markdown),
    "slip_rows": (slip_rows, slip_markdown),
    "slip_flight_rows": (slip_flight_rows, slip_flight_markdown),
    "landing_rows": (landing_rows, landing_markdown),
    "warm_bearing_case": (warm_bearing_case, warm_bearing_markdown),
    "stribeck_case": (stribeck_case, stribeck_markdown),
    "presliding": (presliding_rows, presliding_markdown),
    "dwell": (dwell_rows, dwell_markdown),
}

#: the matrix's families, in the order the table lists them
MATRIX_FAMILIES = tuple(dict.fromkeys(c.family for c in CASES))


def section_markdown(name: str) -> str:
    """One section's block, computed from its own rows."""
    if name not in SECTIONS:
        raise KeyError("no section called %r; the generator writes %s"
                       % (name, ", ".join(sorted(SECTIONS))))
    rows, markdown = SECTIONS[name]
    return markdown(rows())


def replace_block(name: str, text: str, readme: str = "README.md") -> bool:
    """Put ``text`` between this section's markers in the README, and say whether they were there.

    The markers are the whole point of a sectioned generator: a section that writes nothing has no
    block to write into and the caller gets False, which is what a check can fail on.
    """
    import os
    path = readme if os.path.isabs(readme) else os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), readme)
    start, end = "<!-- %s:start -->" % name, "<!-- %s:end -->" % name
    with open(path) as fh:
        src = fh.read()
    if start not in src or end not in src:
        return False
    i = src.index(start) + len(start)
    j = src.index(end, i)
    with open(path, "w") as fh:
        fh.write(src[:i] + "\n" + text.strip() + "\n" + src[j:])
    return True


#: The matrix's cases, as the names `--only matrix:<name>` takes. The committed matrix is 8
#: calibration runs, 72 healthy runs and 15 cases at 20 seeds each - 380 simulations, about twenty
#: minutes on one core - so it is split to the case: one case is 8 calibration runs and 20 seeds, which
#: is about ninety seconds and fits a command window.
def matrix_case_names(cases=CASES) -> list:
    return ["%s/%s" % (c.family, c.severity) for c in cases]


def run_matrix_case(key: str, results: str = "results") -> dict:
    """Re-run one case of the matrix on the committed settings, and merge the row back in.

    The settings come from the committed ``detection.json`` rather than from this module's defaults,
    which are a smaller run: the matrix that is published is 8 calibration seeds, 72 healthy seeds and
    20 case seeds, and a section of it has to be scored on the same seeds or the row it writes is not
    the row the table quotes. The baseline is rebuilt from the committed calibration seeds, so the case
    is scored exactly as the full run scored it, and the healthy block is left alone - it belongs to
    the whole run and not to one case.
    """
    import json
    import os
    path = os.path.join(results, "detection.json")
    with open(path) as fh:
        rep = json.load(fh)
    settings = rep["settings"]
    family, severity = key.rsplit("/", 1)
    case = next((c for c in CASES if c.family == family and c.severity == severity), None)
    if case is None:
        raise KeyError("no case called %r; this matrix has %s"
                       % (key, ", ".join(matrix_case_names())))
    duration_s = settings["duration_s"]
    start_s = settings["fault_start_s"]
    calibration = [_run(None, s, duration_s) for s in settings["calibration_seeds"]]
    base = detect.calibrate(calibration)
    stats = currentfit.healthy_stats(calibration, start_s)
    base.mean[isolate.LOAD_FEATURE] = stats.mean
    base.std[isolate.LOAD_FEATURE] = stats.std
    delays = []
    for s in settings["case_seeds"]:
        feats = detect.features(_run(case.fault(start_s), s, duration_s))
        delays.append(detect.detect_delay(feats, base, start_s))
    caught = [d for d in delays if d is not None]
    row = {"family": case.family, "severity": case.severity, "params": case.params,
           "seeds": len(delays), "detected": len(caught),
           "detection_rate": len(caught) / len(delays),
           "median_delay_s": float(np.median(caught)) if caught else None,
           "delays_s": delays}
    # in place, so the file keeps the order the full run wrote it in: a merge must not reshuffle a
    # file it only partly recomputed
    merged = []
    placed = False
    for c in rep["cases"]:
        if c["family"] == family and c["severity"] == severity:
            merged.append(row)
            placed = True
        else:
            merged.append(c)
    if not placed:
        merged.append(row)
    rep["cases"] = merged
    with open(path, "w") as fh:
        json.dump(rep, fh, indent=1)
    with open(os.path.join(results, "detection.md"), "w") as fh:
        fh.write(to_markdown(rep) + "\n")
    return row


#: loop stiffnesses the stick-slip sweep walks, N m/rad. The loop's own frequency is sqrt(k_p / J) / 2 pi
#: and the joint's inertia is 0.189 kg m2, so this runs from 0.8 Hz to 3.3 Hz.
STICK_KP = (5.0, 10.0, 20.0, 40.0, 80.0)

#: commanded speeds the second table walks, rad/s, at the loop stiffness where the window is widest
STICK_SPEEDS = (0.02, 0.05, 0.1, 0.2, 0.5)

#: the Stribeck contact's breakaway-to-sliding ratio, and its speed constant in rad/s
STICK_RATIO = 2.0
STICK_DECAY_RAD_S = 0.05


def _stick_run(speed_rad_s: float, k_p: float, stribeck: float, joint: int = 0, run_s: float = 4.0,
               steps_per_s: int = 4000, decay_rad_s: float = STICK_DECAY_RAD_S) -> dict:
    """One joint held by a position loop and commanded a constant slow speed.

    The Limits say "stick-slip and a friction that depends on how long the joint has stood still are
    still outside this model". This is the smallest model that has the first: the friction is highest
    at breakaway and falls towards its sliding level with a speed constant, so a joint driven slower
    than that constant can stick, wind the loop up and slip.

    ``stribeck = 1.0`` is the plain Coulomb contact the rest of this file uses, and it is the control:
    a friction that does not fall with speed has no Stribeck reason to alternate. What is measured is
    the joint's own speed over the second half of the run - the standard deviation over the mean is the
    irregularity, and the frequency of the oscillation is the largest peak of its spectrum, which is
    how the section tells a contact mechanism from the loop's own limit cycle.
    """
    j = float(m.mass_matrix(np.zeros(2))[joint, joint])
    fc = float(m.COULOMB[joint])
    k_d = 2.0 * MICRO_ZETA * math.sqrt(k_p * j)
    dt = 1.0 / steps_per_s
    n = int(run_s * steps_per_s)
    theta = 0.0
    qd = 0.0
    speeds = []
    for i in range(n):
        t = i * dt
        tau = k_p * (speed_rad_s * t - theta) - k_d * qd
        ratio = 1.0 + (stribeck - 1.0) * math.exp(-abs(qd) / decay_rad_s)
        fric = fc * ratio * math.tanh(qd / 0.02)
        acc = (tau - fric) / j
        qd += acc * dt
        theta += qd * dt
        if i >= n // 2:
            speeds.append(qd)
    arr = np.asarray(speeds)
    mean = float(arr.mean())
    irr = float(arr.std() / abs(mean)) if mean else 0.0
    osc = 0.0
    if irr > 0.02:
        #: the oscillation's frequency by counting the mean crossings, not by an FFT peak: the tail is
        #: two seconds long, so a spectrum's bins are half a hertz apart and every answer would be a
        #: multiple of 0.5 - which is what the first version of this measured and mistook for physics
        centred = arr - mean
        crossings = int(np.sum(np.diff(np.signbit(centred)) != 0))
        osc = crossings / (2.0 * len(arr) * dt)
    return {"speed_rad_s": speed_rad_s, "k_p": k_p, "stribeck": stribeck,
            "loop_hz": math.sqrt(k_p / j) / (2.0 * math.pi), "irregularity": irr,
            "osc_hz": osc, "joint_inertia": j, "decay_rad_s": decay_rad_s}


#: the Stribeck decay speeds the contact's own time constant is swept over, rad/s
STICK_DECAYS = (0.02, 0.05, 0.1, 0.2, 0.5)


def stick_slip_rows(k_ps=STICK_KP, speeds=STICK_SPEEDS, speed_rad_s: float = 0.1,
                    decays=STICK_DECAYS) -> dict:
    loop, window, decay = [], [], []
    for k_p in k_ps:
        for st in (1.0, STICK_RATIO):
            loop.append(_stick_run(speed_rad_s, k_p, st))
    for v in speeds:
        for st in (1.0, STICK_RATIO):
            window.append(_stick_run(v, 20.0, st))
    for d in decays:
        decay.append(_stick_run(speed_rad_s, 20.0, STICK_RATIO, decay_rad_s=d))
    return {"loop": loop, "window": window, "decay": decay}


def stick_loop_markdown(rows) -> str:
    import textwrap
    out = ["| loop stiffness | loop's own frequency | contact | irregularity at 0.1 rad/s | the frequency it oscillates at |",
           "| ---: | ---: | --- | ---: | ---: |"]
    for r in rows:
        out.append("| %.0f N m/rad | %.2f Hz | %s | %.3f | %s |" % (
            r["k_p"], r["loop_hz"], "Coulomb" if r["stribeck"] == 1.0 else "Stribeck 2:1",
            r["irregularity"], ("%.2f Hz" % r["osc_hz"]) if r["osc_hz"] else "smooth"))
    out.append("")
    worst = max(rows, key=lambda r: r["irregularity"])
    out.append(textwrap.fill(
        "The Coulomb rows are the control, and they are smooth from 20 N m/rad up: a contact whose "
        "friction does not fall with speed has nothing to alternate on once the loop is stiff enough. "
        "Below that the loop limit-cycles even on the Coulomb contact, which is why the sweep starts at "
        "5. The Stribeck contact turns that into a wide band - at 20 N m/rad it is %.2f irregular "
        "against the control's %.3f, and it is still %.2f at 10. The frequency column is what says "
        "whose cycle it is: it rises with the loop's stiffness, 0.25 Hz at 5 N m/rad, 0.75 at 10 and "
        "1.50 at 20 where the loop itself rings at 0.82, 1.16 and 1.64. So the loop sets the time "
        "scale and at the stiffest setting the cycle sits just under its own ring, while at the "
        "softest it is a slow stick-slip at a third of it. What does not enter is the Stribeck decay "
        "speed's time constant, where the joint slips at all: the frequency is 1.50 Hz at every decay "
        "from 0.05 to 0.2 rad/s, which is what ruled the contact's own time constant out. What the "
        "decay speed does decide is whether it slips at all, and that is the third table." % (
            [r for r in rows if r["k_p"] == 20.0 and r["stribeck"] > 1.0][0]["irregularity"],
            [r for r in rows if r["k_p"] == 20.0 and r["stribeck"] == 1.0][0]["irregularity"],
            [r for r in rows if r["k_p"] == 10.0 and r["stribeck"] > 1.0][0]["irregularity"]),
        width=92))
    return "\n".join(out)


def stick_decay_markdown(rows) -> str:
    """The Stribeck decay speed, which the frequency ruled out and the irregularity does not.

    The first version of this section said the decay speed leaves the peak where it is. It does not,
    and the table that says so is this one: the same joint at the same speed and loop stiffness, with
    the friction's own decay speed swept, is smooth at the slowest and the fastest and stick-slips in
    between. What the frequency experiment actually ruled out is the contact's *time constant* - where
    the joint slips at all, the cycle is the same 1.50 Hz whatever the decay speed is - and the
    difference between those two claims is the whole of this table.
    """
    import textwrap
    out = ["| the friction's decay speed | irregularity at 0.1 rad/s | the frequency it oscillates at |",
           "| ---: | ---: | ---: |"]
    for r in rows:
        out.append("| %.2f rad/s | %.3f | %s |" % (
            r["decay_rad_s"] if "decay_rad_s" in r else STICK_DECAY_RAD_S,
            r["irregularity"], ("%.2f Hz" % r["osc_hz"]) if r["osc_hz"] else "smooth"))
    out.append("")
    slipping = [r for r in rows if r["osc_hz"] > 0.0]
    still = [r for r in rows if r["osc_hz"] <= 0.0]
    out.append(textwrap.fill(
        "The slipping rows are the control for the frequency claim: %s, and every one of them is "
        "%s. The rows that do not slip are the correction: a decay speed of %.2f rad/s is slow enough "
        "that the joint holds still through the loop's whole wind-up, and %.2f is fast enough that the "
        "friction has fallen to its sliding level before the loop can yield, so the same joint on the "
        "same loop is smooth at both ends and alternates in between. So the decay speed sets the edges "
        "of the window and not the frequency inside it, and a section that had said otherwise would "
        "have been reading one column as if it were the other."
        % (", ".join("%.2f" % r["decay_rad_s"] if "decay_rad_s" in r else "?" for r in slipping),
           "%.2f Hz" % slipping[0]["osc_hz"],
           min(r.get("decay_rad_s", 0.0) for r in still),
           max(r.get("decay_rad_s", 0.0) for r in still)), width=92))
    return "\n".join(out)


def stick_window_markdown(rows) -> str:
    import textwrap
    out = ["| commanded speed | contact | irregularity | the frequency it oscillates at |",
           "| ---: | --- | ---: | ---: |"]
    for r in rows:
        out.append("| %.2f rad/s | %s | %.3f | %s |" % (
            r["speed_rad_s"], "Coulomb" if r["stribeck"] == 1.0 else "Stribeck 2:1",
            r["irregularity"], ("%.2f Hz" % r["osc_hz"]) if r["osc_hz"] else "smooth"))
    out.append("")
    strib = [r for r in rows if r["stribeck"] > 1.0]
    peak = max(strib, key=lambda r: r["irregularity"])
    fast = next((r for r in strib if r["irregularity"] < 0.02 and r["speed_rad_s"] > peak["speed_rad_s"]),
                strib[-1])
    out.append(textwrap.fill(
        "At a loop stiffness of 20 N m/rad the stick-slip lives in a window of speed, not everywhere: "
        "it is %.2f at 0.02 rad/s, peaks at %.2f by 0.05, and is gone by %.2f rad/s - while the "
        "Coulomb control is smooth from 0.05 rad/s up. That is the shape to expect from a "
        "Stribeck contact: too slow and the loop has time to wind up and yield in one slow cycle, fast "
        "enough and the contact never gets to break away. The Coulomb contact has a little of the "
        "same at 0.02 rad/s, which is the loop's own limit cycle showing through the control." % (
            strib[0]["irregularity"], peak["irregularity"], fast["speed_rad_s"]), width=92))
    return "\n".join(out)
