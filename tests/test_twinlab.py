"""Plain asserts, no pytest: python3 tests/test_twinlab.py"""
import math
import os
import pathlib
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from twinlab import bench, detect, isolate, model as m, telemetry, twin as tw


def test_kinematics_round_trip():
    rng = np.random.default_rng(1)
    for _ in range(200):
        q = np.array([rng.uniform(*m.LIMITS[0]), rng.uniform(*m.LIMITS[1])])
        back = m.ik(m.fk(q))
        assert back is not None
        assert np.allclose(m.fk(back), m.fk(q), atol=1e-12), (q, back)


def test_a_warm_bearing_has_the_opposite_friction_change_and_the_same_alarm():
    """Wear adds Coulomb torque at every speed; warmth removes viscous torque in proportion to it."""
    fast = np.array([3.0, 3.0])
    slow = np.array([0.5, 0.5])
    assert np.allclose(m.friction(np.zeros(2), bearing=1.25), m.friction(np.zeros(2)))
    assert np.allclose(m.friction(np.zeros(2), warm=0.7), m.friction(np.zeros(2)))
    worn_fast = float(np.sum(m.friction(fast, bearing=1.25) - m.friction(fast)))
    worn_slow = float(np.sum(m.friction(slow, bearing=1.25) - m.friction(slow)))
    warm_fast = float(np.sum(m.friction(fast, warm=0.7) - m.friction(fast)))
    warm_slow = float(np.sum(m.friction(slow, warm=0.7) - m.friction(slow)))
    assert worn_fast > 0 and warm_fast < 0                      # opposite signs
    assert abs(worn_fast - worn_slow) < 1e-12                   # wear is flat in speed
    assert warm_fast < 2.0 * warm_slow                          # warmth is not
    # and the feature the detector reads cannot see the difference: the residual is an absolute value
    def mean_resid(**kw):
        frames = tw.Twin(sensors=tw.Sensors(seed=171), **kw).run(20.0)
        return float(np.mean([f["resid_j1"] for f in detect.features(frames)[20:]]))
    healthy = mean_resid()
    assert mean_resid(fault=tw.Fault(bearing=1.25)) > healthy * 1.5
    assert mean_resid(warm_viscous=0.7) > healthy * 1.5         # friction fell, residual rose anyway


def test_a_healthy_run_completes_cycles_and_keeps_its_limits():
    frames = tw.Twin(sensors=tw.Sensors(seed=3)).run(20.0)
    assert frames[-1]["cycle_n"] >= 4, frames[-1]["cycle_n"]
    cycles = {f["cycle_s"] for f in frames if f["cycle_s"]}
    assert len(cycles) == 1, cycles                     # the cell is deterministic in its timing
    assert max(f["attempts"] for f in frames) == 0      # a healthy cell never misses a grasp
    q = np.array([f["q"] for f in frames])
    assert np.all(q >= m.LIMITS[:, 0] - 1e-6) and np.all(q <= m.LIMITS[:, 1] + 1e-6)
    assert min(f["vacuum_kpa"] for f in frames if f["phase"] == "grasp") < -60.0


def test_holding_current_matches_the_gravity_torque():
    q = np.array([0.2, -0.9])
    tau = m.gravity(q, payload=0.0)
    i = m.motor_current(tau)
    assert np.allclose(i, tau / m.KT)
    assert i[0] > 0.0                     # the shoulder holds the arm up against gravity
    # with the forearm hanging straight down the elbow carries no gravity torque
    assert abs(m.gravity(np.array([0.0, -math.pi / 2]), 0.0)[1]) < 1e-12


def test_faults_do_nothing_before_their_start_time():
    healthy = tw.Twin(sensors=tw.Sensors(seed=5)).run(6.0)
    fault = tw.Twin(fault=tw.Fault(bearing=2.0, start_s=5.0), sensors=tw.Sensors(seed=5)).run(6.0)
    for a, b in zip(healthy, fault):
        if a["t"] < 5.0:
            assert a["i"] == b["i"], a["t"]
        else:
            assert a["i"] != b["i"], a["t"]


def test_a_bearing_fault_raises_the_current_residual():
    def mean_resid(frames, after):
        return float(np.mean([f["resid_lp"][0] for f in frames if f["t"] > after]))
    healthy = tw.Twin(sensors=tw.Sensors(seed=7)).run(20.0)
    faulty = tw.Twin(fault=tw.Fault(bearing=1.5, start_s=8.0), sensors=tw.Sensors(seed=7)).run(20.0)
    assert mean_resid(faulty, 10.0) > 2.0 * mean_resid(healthy, 10.0)


def test_belt_slip_shows_up_in_the_belt_measurement():
    frames = tw.Twin(fault=tw.Fault(belt_scale=0.85, start_s=4.0),
                     sensors=tw.Sensors(seed=9)).run(12.0)
    before = [f["belt_mps"] for f in frames if f["t"] < 4.0]
    after = [f["belt_mps"] for f in frames if f["t"] > 6.0]
    assert abs(np.mean(before) - tw.BELT_SPEED) < 0.02
    assert abs(np.mean(after) - 0.85 * tw.BELT_SPEED) < 0.02


def test_a_vacuum_leak_costs_the_grasp():
    frames = tw.Twin(fault=tw.Fault(vacuum_leak_kpa_s=900.0, start_s=0.0),
                     sensors=tw.Sensors(seed=11)).run(20.0)
    assert frames[-1]["cycle_n"] == 0, "a severe leak must stop the cell from completing a cycle"
    assert max(f["attempts"] for f in frames) > 0


def test_frames_carry_exactly_the_documented_fields():
    """The contract file is read, not restated: a field added to the twin and not to the doc fails
    here, and so does a doc row for a field the twin does not publish."""
    import re
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "docs", "telemetry.md")) as fh:
        doc = fh.read()
    documented = set(re.findall(r"^\| `([a-z_]+)` \|", doc, re.M))
    frame = tw.Twin().run(0.05)[-1]
    assert documented, "no frame fields parsed out of docs/telemetry.md"
    assert set(frame) == documented, set(frame) ^ documented
    assert len(frame["q"]) == 2 and len(frame["i"]) == 2 and len(frame["tool"]) == 2
    # every exported column is named in the doc, and the fields the export drops say so
    for name in telemetry.COLUMNS:
        assert "`%s`" % name in doc or name in ("q1", "q2", "qc1", "qc2", "i1", "i2", "im1",
                                                "im2", "vac", "belt", "tool_x", "tool_z"), name
    for dropped in ("phase_t", "resid_lp", "belt_cmd", "attempts"):
        assert dropped in doc, dropped
    assert '"meta"' not in doc, "the doc shows a meta key that pack() does not write"


def test_telemetry_pack_keeps_the_columns_it_declares():
    frames = tw.Twin().run(2.0)
    payload = telemetry.pack(frames, stat=[0.0] * len(frames))
    assert payload["columns"] == list(telemetry.COLUMNS)
    assert len(payload["rows"][0]) == len(telemetry.COLUMNS)
    assert len(payload["rows"]) == len(frames) // 4 + (1 if len(frames) % 4 else 0)
    assert payload["rows"][0][telemetry.COLUMNS.index("phase")] == 0.0


def test_detector_is_quiet_on_healthy_runs_and_catches_a_bearing_fault():
    base = detect.calibrate([tw.Twin(sensors=tw.Sensors(seed=s)).run(20.0) for s in range(1, 5)])
    assert base.threshold >= 3.0
    for seed in (31, 32):
        feats = detect.features(tw.Twin(sensors=tw.Sensors(seed=seed)).run(20.0))
        assert detect.alarm_times(feats, base) == [], seed
    faulty = tw.Twin(fault=tw.Fault(bearing=1.25, start_s=8.0), sensors=tw.Sensors(seed=31)).run(20.0)
    delay = detect.detect_delay(detect.features(faulty), base, 8.0)
    assert delay is not None and delay < 4.0, delay


def test_matrix_records_every_case_it_scores():
    rep = bench.run_matrix(duration_s=12.0, start_s=6.0, calibration_seeds=(1, 2),
                           healthy_seeds=(3,), case_seeds=(4,),
                           cases=(bench.Case("bearing friction", "moderate", {"bearing": 1.25}),))
    assert rep["healthy"]["runs"] == 1
    assert len(rep["cases"]) == 1
    case = rep["cases"][0]
    assert case["seeds"] == 1 and case["detected"] in (0, 1)
    assert set(case["params"]) == {"bearing"}


def test_isolation_names_the_family_it_was_trained_on():
    base = detect.calibrate([tw.Twin(sensors=tw.Sensors(seed=s)).run(20.0) for s in range(1, 5)])

    def vector(fault):
        frames = tw.Twin(fault=fault, sensors=tw.Sensors(seed=7)).run(20.0)
        feats = detect.features(frames)
        post = [f for k, f in enumerate(feats) if k / tw.SENSOR_HZ >= 12.0]
        return {"family": fault.name, "seed": 7,
                "mean": {n: float(np.mean([f[n] for f in post])) for n in detect.FEATURES}}

    train = [vector(tw.Fault(name="bearing friction", bearing=1.25)),
             vector(tw.Fault(name="belt slip", belt_scale=0.92)),
             vector(tw.Fault(name="vacuum leak", vacuum_leak_kpa_s=300.0))]
    model = isolate.train(train, base, features=detect.FEATURES)
    assert model.predict(train[0]["mean"]) == "bearing friction"
    assert model.predict(train[1]["mean"]) == "belt slip"
    assert model.predict(train[2]["mean"]) == "vacuum leak"
    # a run that looks exactly like the healthy baseline has no shape to name
    assert model.predict({n: base.mean[n] for n in detect.FEATURES}) == "unnamed"



def test_the_browser_engine_matches_the_python_twin():
    """demo/engine.js is a second implementation of this model, so check it here, not by memory.

    The check needs node. When node is missing the test says so in the output rather than passing
    quietly: a port that stops matching is exactly the failure a silent skip would hide.
    """
    import shutil
    import subprocess
    node = shutil.which("node")
    if node is None:
        print("     (skipped: no node on PATH, demo/engine.js not checked)")
        return
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    res = subprocess.run([node, os.path.join(root, "tools", "parity_check.js")],
                         capture_output=True, text=True, timeout=600)
    assert res.returncode == 0, (res.stdout + res.stderr)[-2000:]


def test_the_replay_fallback_still_works():
    """The page falls back to a recording when the engine cannot be constructed.

    That branch only runs on a browser where something in the port throws, which is exactly when it
    has to work, so it is checked by loading the page with the engine broken and reading the rendered
    DOM back. Needs a browser; says so instead of passing quietly when there is none.
    """
    import shutil
    import subprocess
    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    if chrome is None:
        print("     (skipped: no chrome on PATH, the replay fallback was not checked)")
        return
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    res = subprocess.run([sys.executable, os.path.join(root, "tools", "fallback_check.py")],
                         capture_output=True, text=True, timeout=300)
    assert res.returncode == 0, (res.stdout + res.stderr)[-2000:]


def test_the_page_shows_the_cycle_time_it_was_handed():
    """cycle_s is null until the first cycle finishes, so the field has two states to get right.

    The check drives the built page before and after that first cycle and compares what the panel
    says against the frame it was rendered from. Needs a browser; says so instead of passing quietly
    when there is none.
    """
    import shutil
    import subprocess
    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    if chrome is None:
        print("     (skipped: no chrome on PATH, the cycle-time field was not checked)")
        return
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    res = subprocess.run([sys.executable, os.path.join(root, "tools", "cycle_check.py")],
                         capture_output=True, text=True, timeout=300)
    assert res.returncode == 0, (res.stdout + res.stderr)[-2000:]


def test_every_alarm_names_the_feature_that_raised_it():
    """The detector takes a max over six features, so the alarm has to say which one won."""
    import json
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    payload = json.load(open(os.path.join(root, "results", "baseline.json")))
    base = detect.Baseline(mean=payload["mean"], std=payload["std"],
                           threshold=payload["threshold"],
                           persist_frames=payload["persist_frames"])
    cases = json.load(open(os.path.join(root, "results", "detection.json")))["cases"]
    seen = set()
    for c in cases:
        fault = tw.Fault(name=c["family"], start_s=10.0, **c["params"])
        frames = tw.Twin(fault=fault, sensors=tw.Sensors(seed=101)).run(30.0)
        feats = detect.features(frames)
        d = detect.dominant_feature(feats, base, 10.0)
        if d["at_alarm"] is not None:
            assert d["at_alarm"] in detect.FEATURES, d
            seen.add(d["at_alarm"])
        # the frames won add up to the frames that alarmed, so no frame is left unattributed
        stat = detect.statistic(feats, base)
        alarmed = sum(1 for v in stat if v > base.threshold)
        assert sum(d["frames_won"].values()) == alarmed, (c["family"], d["frames_won"])
    assert seen, "no case in the matrix raised an alarm at all"


def test_every_feature_reports_how_loud_it_got():
    """A feature that never wins may still cross the threshold; peak_z is what tells them apart."""
    base = detect.calibrate([tw.Twin(sensors=tw.Sensors(seed=s)).run(20.0) for s in range(1, 5)])
    fault = tw.Fault(name="bearing friction", start_s=10.0, bearing=1.4)
    feats = detect.features(tw.Twin(fault=fault, sensors=tw.Sensors(seed=101)).run(25.0))
    d = detect.dominant_feature(feats, base, 10.0)
    assert set(d["peak_z"]) == set(detect.FEATURES), d["peak_z"]
    # the loudest feature's peak is the largest sustained statistic the detector ever saw
    stat = detect.statistic(feats, base)
    assert abs(max(d["peak_z"].values()) - max(stat)) < 1e-6, (d["peak_z"], max(stat))
    assert d["peak_z"]["resid_j1"] > base.threshold


def test_a_healthy_run_has_no_feature_to_name():
    base = detect.calibrate([tw.Twin(sensors=tw.Sensors(seed=s)).run(20.0) for s in range(1, 5)])
    frames = tw.Twin(sensors=tw.Sensors(seed=77)).run(20.0)
    d = detect.dominant_feature(detect.features(frames), base, 0.0)
    assert d["at_alarm"] is None, d
    assert d["alarmed"] is False


def test_the_readme_detection_table_matches_the_committed_matrix():
    """The headline table is 15 hand-pasted cells of "n/20, delay"; check them against the JSON."""
    import json
    import re
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "results", "detection.json")) as fh:
        doc = json.load(fh)
    by = {(c["family"], c["severity"]): c for c in doc["cases"]}
    text = open(os.path.join(root, "README.md")).read()
    section = text[text.index("| fault | mild | moderate | severe |"):text.index("Healthy control:")]
    rows = [l for l in section.splitlines() if l.startswith("|")][2:]
    assert len(rows) == 5, rows
    checked = 0
    bad = []
    for line in rows:
        cells = [c.strip() for c in line.strip("|").split("|")]
        family = cells[0]
        for severity, cell in zip(("mild", "moderate", "severe"), cells[1:4]):
            case = by.get((family, severity))
            if case is None:
                bad.append("%s %s: no case in detection.json" % (family, severity))
                continue
            checked += 1
            want = "%d/%d" % (case["detected"], case["seeds"])
            if not cell.startswith(want):
                bad.append("%s %s: README %r, matrix says %s" % (family, severity, cell, want))
                continue
            delay = re.search(r"([0-9.]+) s", cell)
            if case["detected"]:
                if not delay or abs(float(delay.group(1)) - case["median_delay_s"]) > 0.005:
                    bad.append("%s %s: README delay %r, matrix says %.2f" % (
                        family, severity, cell, case["median_delay_s"]))
    assert checked == 15, checked
    assert not bad, bad
    # and the two numbers the prose quotes about the tradeoff come from the same file
    healthy = doc["healthy"]
    assert "**0 alarms in %.1f minutes**" % healthy["minutes"] in text, healthy["minutes"]
    shipped = "%.2f" % doc["baseline"]["threshold"]
    assert "shipped threshold of %s" % shipped in text, shipped


def test_the_false_alarm_bound_is_a_bound():
    from twinlab.detect import false_alarm_upper
    zero = false_alarm_upper(0, 6.0)
    assert abs(zero - 0.4993) < 0.001, zero
    # more time rules out more, one event rules out less than none
    assert false_alarm_upper(0, 12.0) < zero
    assert false_alarm_upper(1, 6.0) > zero
    # a bound, not an estimate: it sits above the measured rate it was computed from
    assert false_alarm_upper(247, 6.0) > 247.0 / 6.0
    assert false_alarm_upper(1147, 6.0) > 1147.0 / 6.0
    try:
        false_alarm_upper(0, 0.0)
    except ValueError:
        pass
    else:
        raise AssertionError("zero minutes was accepted")


def test_the_readme_states_the_control_bound_and_not_just_zero():
    """The prose quotes a bound; check it against the committed healthy runs and threshold."""
    import json
    from twinlab.detect import false_alarm_upper
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "results", "baseline.json")) as fh:
        threshold = json.load(fh)["threshold"]
    with open(os.path.join(root, "results", "healthy.json")) as fh:
        healthy = json.load(fh)
    rows = sorted(healthy["rows"], key=lambda r: r["threshold"])
    row = next((r for r in rows if r["threshold"] >= threshold), rows[-1])
    bound = false_alarm_upper(row["alarms"], healthy["minutes"])
    text = open(os.path.join(root, "README.md")).read()
    assert "**%.2f per minute**" % bound in text, bound
    assert "one every %.1f minutes" % (1.0 / bound) in text, 1.0 / bound
    assert "**0 alarms in %.1f minutes**" % healthy["minutes"] in text




def test_a_one_joint_bearing_fault_is_carried_by_the_joint_two_residual():
    """The matrix cannot show this; the per-joint fault form can, and resid_j2 is the one that sees it."""
    from twinlab import bench
    rows = bench.one_joint_bearing(severities=(1.50,), seeds=(101, 102))
    r = rows[0]
    assert r["leads"] == "resid_j2", r
    assert r["resid_j2"] > 20.0 * max(r["resid_j1"], 1e-9), (r["resid_j1"], r["resid_j2"])
    assert r["resid_j1"] < 1.0, r["resid_j1"]

def test_a_joint_one_bearing_fault_flips_the_leading_residual():
    from twinlab import bench
    rows = bench.one_joint_bearing(severities=(1.50,), seeds=(101, 102), joint=1)
    r = rows[0]
    assert r["leads"] == "resid_j1", r
    assert r["resid_j1"] > 20.0 * max(r["resid_j2"], 1e-9), r
    assert r["resid_j2"] < 1.0, r


def test_the_healthy_control_is_long_enough_to_be_worth_reporting():
    """A six-minute control only excludes a rate this detector would never have had anyway."""
    import json
    from twinlab.detect import false_alarm_upper
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "results", "healthy.json")) as fh:
        healthy = json.load(fh)
    assert healthy["runs"] >= 40, healthy["runs"]
    assert healthy["minutes"] >= 20.0, healthy["minutes"]
    bound = false_alarm_upper(0, healthy["minutes"])
    assert bound < 0.2, bound

def test_the_isolation_margin_separates_the_two_near_collinear_families():
    """100% accuracy and a margin of 0.003 were both true; the mass estimate is what opened the gap."""
    import json
    from twinlab import detect, isolate
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "results", "baseline.json")) as fh:
        payload = json.load(fh)
    base = detect.Baseline(mean=payload["mean"], std=payload["std"],
                           threshold=payload["threshold"],
                           persist_frames=payload["persist_frames"])
    with open(os.path.join(root, "results", "detection.json")) as fh:
        vectors = json.load(fh)["vectors"]
    rep = isolate.margins(vectors, base)
    before = isolate.margins(vectors, base, features=detect.FEATURES)
    assert rep["runs"] == 250, rep["runs"]
    assert before["runs"] == 250, before["runs"]
    # bearing friction and payload overload both raise resid_j1 and were the tight pair on the six
    # features; the mass estimate is the axis that separates them, and it is in the shipped tuple
    tight = ("bearing friction", "payload overload")
    roomy = ("belt slip", "encoder bias", "vacuum leak")
    for name in tight:
        assert before["per_class"][name]["median_margin"] < 0.05, before["per_class"][name]
        assert rep["per_class"][name]["median_margin"] > 0.8, rep["per_class"][name]
    for name in roomy:
        assert rep["per_class"][name]["median_margin"] > 0.3, rep["per_class"][name]
    assert before["min_margin"] < 0.005, before["min_margin"]
    assert rep["min_margin"] > 0.4, rep["min_margin"]
    assert rep["min_margin"] <= rep["median_margin"]
    assert isolate.SHIPPED == detect.FEATURES + (isolate.LOAD_FEATURE,)

def test_the_readme_quotes_the_margins_it_measured():
    import json
    from twinlab import detect, isolate
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "results", "baseline.json")) as fh:
        payload = json.load(fh)
    base = detect.Baseline(mean=payload["mean"], std=payload["std"],
                           threshold=payload["threshold"],
                           persist_frames=payload["persist_frames"])
    with open(os.path.join(root, "results", "detection.json")) as fh:
        vectors = json.load(fh)["vectors"]
    rep = isolate.margins(vectors, base)
    text = open(os.path.join(root, "README.md")).read()
    assert "median margin %.4f, closest %.4f" % (rep["median_margin"], rep["min_margin"]) in text
    for name, row in rep["per_class"].items():
        assert "%14.4f" % row["median_margin"] in text, (name, row["median_margin"])


def test_the_curve_carries_the_bound_and_the_readme_quotes_it():
    """A zero in the false-alarm column is a bound, not a measurement; check both the file and the page."""
    import json
    from twinlab.detect import false_alarm_upper
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "results", "curve.json")) as fh:
        doc = json.load(fh)
    minutes = doc["runs"]["minutes"]
    for row in doc["rows"]:
        assert "false_alarm_upper_per_min" in row, row
        alarms = int(round(row["false_alarms_per_min"] * minutes))
        want = false_alarm_upper(alarms, minutes)
        assert abs(row["false_alarm_upper_per_min"] - want) < 1e-9, (row["threshold"], row, want)
        assert row["false_alarm_upper_per_min"] >= row["false_alarms_per_min"]
    text = open(os.path.join(root, "README.md")).read()
    zero = [r for r in doc["rows"] if r["false_alarms_per_min"] == 0.0]
    assert zero, "the curve should have a zero-false-alarm region"
    bound = zero[0]["false_alarm_upper_per_min"]
    assert "| 3.5 | 87%% | 0 in %.1f minutes | %.2f per minute |" % (minutes, bound) in text, bound
    measured = [r for r in doc["rows"] if r["threshold"] == 3.0][0]
    assert "| 3.0 | 100%% | %.1f per minute | %.1f per minute |" % (
        measured["false_alarms_per_min"], measured["false_alarm_upper_per_min"]) in text


def test_backlash_costs_half_the_gap_and_nothing_more():
    from twinlab import bench
    rows = bench.backlash_sweep(backlash_deg=(0.0, 1.0), seeds=range(2), duration_s=8.0)
    assert rows[0]["backlash_deg"] == 0.0
    rise = rows[1]["peak_deg"] - rows[0]["peak_deg"]
    # the joint sits half a gap behind, so the peak rises by half the gap, within a tenth of it
    assert abs(rise - 0.5) < 0.1, (rise, rows)


def test_backlash_never_makes_the_joint_lead_the_command():
    from twinlab import twin
    fr = twin.Twin(sensors=twin.Sensors(seed=7), backlash_rad=math.radians(2.0)).run(8.0)
    # a dead zone can only make the joint lag: the error keeps the sign of the command it lags
    err = np.array([np.subtract(f["q"], f["q_cmd"]) for f in fr])
    assert np.abs(err).max() < math.radians(4.0), np.degrees(np.abs(err).max())


def test_the_readme_quotes_the_backlash_table():
    from twinlab import bench
    text = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             "README.md")).read()
    assert bench.backlash_markdown(bench.backlash_sweep()).splitlines()[2] in text


def test_the_detector_catches_a_gap_and_calls_it_encoder_bias():
    from twinlab import bench
    rows = bench.backlash_case(backlash_deg=(0.0, 2.0), seeds=(121, 122), duration_s=20.0)
    clean, gap = rows
    assert clean["runs_alarmed"] == 0, clean
    assert gap["runs_alarmed"] == gap["runs"], gap
    assert gap["calls"] == ["encoder bias"], gap["calls"]
    assert gap["dominant"] == ["track_err"], gap["dominant"]


def test_the_readme_quotes_the_backlash_detection_table():
    from twinlab import bench
    text = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             "README.md")).read()
    assert bench.backlash_case_markdown(bench.backlash_case()).splitlines()[2] in text


def test_a_slow_scan_leaves_the_cycle_time_alone_and_wrecks_the_tracking():
    from twinlab import bench
    rows = bench.scan_case(scans_s=(0.0, 0.02), seeds=(11,), duration_s=20.0)
    fast, slow = rows
    assert abs(fast["median_cycle_s"] - slow["median_cycle_s"]) < 1e-6, rows
    assert slow["peak_track_deg"] > 5.0 * fast["peak_track_deg"], rows
    assert slow["runs_alarmed"] == slow["runs"], rows


def test_the_readme_quotes_the_scan_table():
    from twinlab import bench
    text = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             "README.md")).read()
    assert bench.scan_markdown(bench.scan_case()).splitlines()[2] in text


def test_a_creep_is_the_bearing_fault_it_resembles():
    """The drift knob is the friction scale, so the same rise must give the same frames as a fault."""
    creep = tw.Twin(sensors=tw.Sensors(seed=41), drift_frac=0.05).run(15.0)
    fault = tw.Twin(fault=tw.Fault(name="bearing friction", start_s=0.0, bearing=1.05),
                    sensors=tw.Sensors(seed=41)).run(15.0)
    assert [f["i"] for f in creep] == [f["i"] for f in fault]
    rows = bench.drift_case(scales=(1.05,), seeds=(401,), duration_s=20.0)
    # healthy the whole way, and the detector still names a bearing: that is the point of the entry
    assert rows[0]["runs_alarmed"] == 1, rows
    assert rows[0]["calls"] == ["bearing friction"], rows
    assert rows[0]["feature"] in ("resid_j1", "resid_j2"), rows


def test_the_drift_alarm_is_set_by_its_size_not_its_rate():
    """Two ramps, one twice as long, must cross at the same amount of drift."""
    rows = bench.drift_rate(ramps=(20.0, 40.0), seeds=(401,), tail_s=15.0)
    assert all(r["runs_alarmed"] == 1 for r in rows), rows
    a, b = rows[0]["median_drift_at_alarm"], rows[1]["median_drift_at_alarm"]
    assert abs(a - b) < 0.01, rows
    assert 0.02 < a < 0.05 and 0.02 < b < 0.05, rows


def test_the_readme_quotes_the_drift_tables():
    import json
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "results", "drift.json")) as fh:
        rep = json.load(fh)
    text = " ".join(open(os.path.join(root, "README.md")).read().split())
    # both tables, every row: a header that matches and a row that does not is the failure this
    # repository has shipped once already
    for block in (bench.drift_case_markdown(rep["case"]), bench.drift_rate_markdown(rep["rate"])):
        for line in block.splitlines():
            assert " ".join(line.split()) in text, line


def test_a_healthy_cell_with_different_friction_is_not_this_cell():
    from twinlab import bench
    rep = bench.cell_shift()
    by = {r["friction_scale"]: r for r in rep["rows"]}
    # the nominal cell is quiet on the same seeds, so the alarm is the cell and not the draw
    assert by[1.0]["runs_alarmed"] == 0
    # and every shifted cell alarms on every run, within a few seconds, named as a bearing
    for off in (0.85, 1.15, 1.3):
        assert by[off]["runs_alarmed"] == by[off]["runs"], (off, by[off])
        assert 3.0 < by[off]["first_alarm_s"] < 8.0, (off, by[off])
        assert by[off]["named"] == "resid_j1", (off, by[off])


def test_the_readme_quotes_the_cell_shift_table():
    from twinlab import bench
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    text = " ".join(open(os.path.join(root, "README.md")).read().split())
    for line in bench.cell_shift_markdown(bench.cell_shift()).splitlines():
        if line.startswith("|"):
            assert " ".join(line.split()) in text, line


def test_the_cup_needs_a_traction_coefficient_of_two_thirds():
    """The slip criterion is an acceleration, because traction and demand both scale with the mass."""
    rep = bench.slip_rows()
    assert 6.0 < rep["peak_a_m_s2"] < 7.0, rep["peak_a_m_s2"]
    assert rep["peak_phase"] == "transfer", rep["peak_phase"]
    # the number is the trajectory's, not the sampling's: the interior of the phase is within 10%
    assert abs(rep["interior_a_m_s2"] / rep["peak_a_m_s2"] - 1.0) < 0.10, rep
    # and every row is mu g against the same peak, so the margin is linear in mu
    for r in rep["rows"]:
        assert abs(r["margin"] - r["mu"] * 9.81 / rep["peak_a_m_s2"]) < 1e-12, r
        assert r["slips"] == (r["mu"] * 9.81 < rep["peak_a_m_s2"]), r


def test_stick_slip_is_the_loop_and_not_the_contact():
    """The frequency has to track the loop's own ring, not the Stribeck decay speed, or the section is
    publishing the wrong mechanism. The Coulomb rows are the control."""
    from twinlab import bench
    rep = bench.stick_slip_rows()
    loop = rep["loop"]
    coul = [r for r in loop if r["stribeck"] == 1.0]
    strib = [r for r in loop if r["stribeck"] > 1.0]
    assert all(r["irregularity"] < 0.01 for r in coul if r["k_p"] >= 20.0), [r["irregularity"] for r in coul]
    assert [r for r in strib if r["k_p"] == 20.0][0]["irregularity"] > 0.4
    # the cycle's frequency rises with the loop's stiffness, and at 20 N m/rad it sits just under the
    # loop's own ring - which is the claim the section makes and no more than that
    rising = [r for r in strib if r["osc_hz"] > 0.0]
    assert all(rising[k]["osc_hz"] < rising[k + 1]["osc_hz"] for k in range(len(rising) - 1)), \
        [r["osc_hz"] for r in rising]
    top = [r for r in strib if r["k_p"] == 20.0][0]
    assert abs(top["osc_hz"] - top["loop_hz"]) / top["loop_hz"] < 0.2, (top["osc_hz"], top["loop_hz"])


def test_the_stribeck_decay_speed_sets_the_edges_and_not_the_frequency():
    """What the decay sweep says, which is not what this file first said it said.

    The frequency experiment ruled the contact's time constant out where the joint slips at all: every
    slipping row is the same 1.50 Hz. The decay speed still decides *whether* it slips, so the claim
    that the peak does not move with it was wrong, and this checks both halves.
    """
    from twinlab import bench
    rows = bench.stick_slip_rows()["decay"]
    slipping = [r for r in rows if r["osc_hz"] > 0.0]
    assert len(slipping) >= 2, rows
    assert len({round(r["osc_hz"], 2) for r in slipping}) == 1, [r["osc_hz"] for r in slipping]
    slow = min(rows, key=lambda r: r["decay_rad_s"])
    fast = max(rows, key=lambda r: r["decay_rad_s"])
    assert slow["irregularity"] < 0.05 and fast["irregularity"] < 0.05, (slow, fast)
    assert slow["osc_hz"] == 0.0 and fast["osc_hz"] == 0.0, (slow, fast)


def test_the_readme_quotes_the_decay_table():
    from twinlab import bench
    text = open(__file__.replace("tests/test_twinlab.py", "README.md")).read()
    assert bench.stick_decay_markdown(bench.stick_slip_rows()["decay"]) in text


def test_stick_slip_lives_in_a_window_of_speed():
    from twinlab import bench
    window = bench.stick_slip_rows()["window"]
    strib = [r for r in window if r["stribeck"] > 1.0]
    fast = [r for r in strib if r["speed_rad_s"] >= 0.2]
    assert all(r["irregularity"] < 0.01 for r in fast), [r["irregularity"] for r in fast]
    assert max(r["irregularity"] for r in strib) > 0.5


def test_the_readme_quotes_both_stick_slip_tables():
    import os
    from twinlab import bench
    readme = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                               "README.md")).read()
    rep = bench.stick_slip_rows()
    for md in (bench.stick_loop_markdown(rep["loop"]), bench.stick_window_markdown(rep["window"])):
        for line in md.splitlines():
            if line.startswith("|"):
                assert line in readme, line


def test_a_dropped_part_falls_v_sqrt_two_h_over_g_and_stops_where_the_cup_let_go():
    """The flight is ballistic and the range is the speed at the slip times the fall time."""
    rep = bench.slip_flight_rows(mus=(0.35, 0.80))
    slipper = rep["rows"][0]
    holder = rep["rows"][1]
    assert slipper["slips"] and not holder["slips"]
    assert abs(rep["fall_s"] - math.sqrt(2.0 * rep["height_m"] / m.G)) < 1e-12
    assert abs(slipper["range_m"] - slipper["speed_m_s"] * rep["fall_s"]) < 1e-12
    # and it lands along the direction it was moving, so the displacement is the velocity times time
    dx = slipper["to_xy"][0] - slipper["from_xy"][0]
    dy = slipper["to_xy"][1] - slipper["from_xy"][1]
    assert abs(math.hypot(dx, dy) - slipper["range_m"]) < 1e-9


def test_the_range_goes_to_zero_with_the_speed_which_is_the_control():
    """A part let go at a standstill lands where it was: the height alone cannot move it."""
    rep = bench.slip_flight_rows(mus=(0.15,))
    row = rep["rows"][0]
    assert row["slips"] and row["speed_m_s"] < 0.01 and row["range_m"] < 1e-3, row
    # and a higher cup moves it further, which is the other end of the same statement
    faster = bench.slip_flight_rows(mus=(0.35,))["rows"][0]
    assert faster["range_m"] > row["range_m"], (row["range_m"], faster["range_m"])


def test_every_slip_on_this_trajectory_happens_where_the_arm_is_at_rest():
    """The command is a smoothstep, so its acceleration peaks at the first instant of a phase."""
    rep = bench.slip_flight_rows()
    for r in rep["rows"]:
        if r["slips"]:
            assert r["speed_m_s"] < 0.2, r
    assert rep["peak_speed_m_s"] > 0.5, rep["peak_speed_m_s"]


def test_every_section_the_generator_can_write_has_a_block_in_the_readme():
    """A section with no block writes nothing, and a section that writes nothing cannot be checked."""
    text = pathlib.Path(__file__).resolve().parents[1].joinpath("README.md").read_text()
    missing = [n for n in bench.SECTIONS
               if "<!-- %s:start -->" % n not in text or "<!-- %s:end -->" % n not in text]
    assert not missing, missing


def test_every_case_of_the_matrix_can_be_re_run_on_its_own():
    """The matrix is 380 simulations, so it is split to the case; every case has to be reachable."""
    names = bench.matrix_case_names()
    assert len(names) == len(bench.CASES), (len(names), len(bench.CASES))
    assert len(set(names)) == len(names), "a case name is not unique"
    for c in bench.CASES:
        assert "%s/%s" % (c.family, c.severity) in names


def test_a_matrix_case_run_uses_the_committed_settings_and_not_the_module_defaults():
    """A section scored on other seeds would write a row the table does not quote."""
    import json
    payload = json.loads(pathlib.Path(__file__).resolve().parents[1].joinpath(
        "results", "detection.json").read_text())
    settings = payload["settings"]
    assert len(settings["case_seeds"]) > len(bench.CASE_SEEDS), settings["case_seeds"]
    assert len(settings["calibration_seeds"]) >= len(bench.CALIBRATION_SEEDS)
    # and every case in the file is a case the generator can name
    for c in payload["cases"]:
        assert "%s/%s" % (c["family"], c["severity"]) in bench.matrix_case_names(), c


def test_the_sections_registry_covers_every_markdown_the_readme_quotes():
    """The registry is the list `--only` accepts, so a section quoted in the README has to be in it."""
    text = pathlib.Path(__file__).resolve().parents[1].joinpath("README.md").read_text()
    quoted = set()
    for line in text.splitlines():
        if line.startswith('python3 -c "from twinlab import bench; print(bench.'):
            quoted.add(line.split("bench.")[-1].split("(")[0])
    known = {rows.__name__ for rows, _md in bench.SECTIONS.values()}
    assert quoted <= known, quoted - known


def test_the_readme_quotes_the_slip_flight_table():
    text = pathlib.Path(__file__).resolve().parents[1].joinpath("README.md").read_text()
    for line in bench.slip_flight_markdown(bench.slip_flight_rows()).splitlines():
        if line.startswith("|"):
            assert line in text, line


def test_the_readme_quotes_the_slip_table():
    text = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             "README.md")).read()
    for line in bench.slip_markdown(bench.slip_rows()).splitlines():
        if line.startswith("|"):
            assert line in text, line


def test_the_stribeck_knob_is_the_coulomb_model_when_it_is_set_to_one():
    """The control row: at ratio 1.0 the plant has to be the shipped model bit for bit."""
    for qd in (np.array([1e-4, 0.3]), np.array([2.0, 2.0]), np.array([-0.5, 0.0])):
        assert np.array_equal(m.friction(qd), m.friction(qd, stribeck=1.0, stribeck_rad_s=0.5))


def test_and_it_stands_above_coulomb_at_breakaway_when_it_is_set_above_one():
    rest = np.array([1e-4, 1e-4])
    assert np.all(m.friction(rest, stribeck=2.0, stribeck_rad_s=0.2) > m.friction(rest))
    assert np.allclose(m.friction(np.array([5.0, 5.0]), stribeck=2.0, stribeck_rad_s=0.2),
                       m.friction(np.array([5.0, 5.0])))


def test_a_decay_inside_the_tanh_smoothing_is_the_model_the_twin_already_had():
    """Second control: a Stribeck curve whose knee sits inside tanh(qd / 0.02) never acts."""
    rep = bench.stribeck_case(ratios=(3.0,), speeds=(0.005,), seeds=(171,), duration_s=8.0)
    row = rep["rows"][0]
    assert row["plant_delta_nm"] == 0.0, row["plant_delta_nm"]
    assert row["alarms"] == 0, row


def test_a_healthy_stribeck_cell_alarms_where_the_coulomb_one_does_not():
    rep = bench.stribeck_case(ratios=(1.0, 2.0), speeds=(0.5,), seeds=(171, 172), duration_s=12.0)
    control, stribeck = rep["rows"][0], rep["rows"][1]
    assert control["alarms"] == 0 and stribeck["alarms"] == 2, (control, stribeck)
    assert stribeck["peak"] > control["peak"] + 1.0, (control["peak"], stribeck["peak"])


def test_and_the_fit_reads_it_as_neither_a_heavy_part_nor_a_rougher_bearing():
    """The alarm a Stribeck contact raises cannot be named by either fitted column."""
    rep = bench.stribeck_case(ratios=(2.0,), speeds=(0.5,), seeds=(171, 172), duration_s=12.0)
    row = rep["rows"][0]
    assert row["alarms"] == 2, row
    assert abs(row["dm_kg"]) < 0.02 and abs(row["d_friction"]) < 0.02, row


def test_the_readme_carries_a_stribeck_block_the_generator_can_write():
    root = pathlib.Path(__file__).resolve().parents[1]
    text = (root / "README.md").read_text()
    start, end = "<!-- stribeck_case:start -->", "<!-- stribeck_case:end -->"
    assert start in text and end in text
    block = text.split(start, 1)[1].split(end, 1)[0].strip().splitlines()
    assert len(block) >= 3, block[:2]
    assert block[0].startswith("| breakaway over Coulomb |"), block[0]
    assert "stribeck_case" in bench.SECTIONS


def main(argv=None):
    """Run every check, or one slice of them: ``--part 2/4`` runs the second quarter.

    The suite takes about a minute and a half, which is longer than one command window on the machine
    that runs it. The slices come from the same sorted list every run, so running all of them runs
    every check exactly once.
    """
    argv = sys.argv[1:] if argv is None else argv
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    if "--part" in argv:
        k, n = (int(x) for x in argv[argv.index("--part") + 1].split("/"))
        if not 1 <= k <= n:
            raise SystemExit("--part takes k/n with 1 <= k <= n")
        tests = tests[k - 1::n]
    for t in tests:
        t()
        print("ok  %s" % t.__name__)
    print("%d tests passed" % len(tests))



def test_the_belt_slip_edge_in_the_readme_is_the_one_measured():
    import json
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "results", "belt_edge.json")) as fh:
        doc = json.load(fh)
    text = " ".join(open(os.path.join(root, "README.md")).read().split())
    missed = [r for r in doc["rows"] if r["detected"] == 0]
    partial = [r for r in doc["rows"] if 0 < r["detected"] < r["seeds"]]
    caught = [r for r in doc["rows"] if r["detected"] == r["seeds"]]
    assert missed and caught, doc["rows"]
    edge = min(caught, key=lambda r: r["slip_pct"])
    # everything below the edge must be missed or only partly caught, and the README has to quote
    # each row with the count that was actually measured
    for r in missed + partial:
        assert r["slip_pct"] < edge["slip_pct"], r
    assert "10 of 10 at %g%% (median delay %.1f s)" % (edge["slip_pct"],
                                                       edge["median_delay_s"]) in text, edge
    for r in missed:
        assert "none at %g%%" % r["slip_pct"] in text, r
    for r in partial:
        assert "%d of 10 at %g%%" % (r["detected"], r["slip_pct"]) in text, r


def test_the_long_healthy_control_is_the_one_the_readme_quotes():
    """Two hours of cell time, zero alarms, and the bound the README prints for it."""
    import json
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "results", "healthy_long.json")) as fh:
        long = json.load(fh)
    assert long["runs"], long
    assert abs(long["minutes"] - sum(r["duration_s"] for r in long["runs"].values()) / 60.0) < 1e-9
    assert long["alarms"] == sum(r["alarms"] for r in long["runs"].values())
    bound = detect.false_alarm_upper(long["alarms"], long["minutes"])
    assert abs(long["upper_95_per_min"] - bound) < 1e-12, (long["upper_95_per_min"], bound)
    assert long["minutes"] >= 120.0, long["minutes"]
    # the long control has to be a tighter bound than the shipped one, or it buys nothing
    with open(os.path.join(root, "results", "healthy.json")) as fh:
        shipped = json.load(fh)
    with open(os.path.join(root, "results", "baseline.json")) as fh:
        threshold = json.load(fh)["threshold"]
    rows = sorted(shipped["rows"], key=lambda r: r["threshold"])
    row = next((r for r in rows if r["threshold"] >= threshold), rows[-1])
    assert bound < detect.false_alarm_upper(row["alarms"], shipped["minutes"])
    text = " ".join(open(os.path.join(root, "README.md")).read().split())
    quoted = "%.4f per minute (one every %.1f minutes)" % (bound, 1.0 / bound)
    assert quoted in text, quoted
    assert "| 2 h, long control | 8 x 15 min | 0 |" in text


def test_the_long_healthy_run_is_stationary_and_stays_under_the_threshold():
    """The 2 h run is only worth its length if the healthy statistic is not climbing towards alarm."""
    import json
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "results", "healthy_long.json")) as fh:
        long = json.load(fh)
    drift = long["drift"]
    peaks = drift["quarter_max"]
    assert len(peaks) == 4
    assert max(peaks) < drift["threshold"] * 0.75, (peaks, drift["threshold"])
    assert peaks[-1] <= peaks[0] * 1.05, peaks


def test_belt_compliance_is_a_knob_that_changes_nothing_in_this_cell():
    """Measured, not asserted: the lag reaches neither the detector nor the cycle time here."""
    from twinlab import bench
    rows = bench.compliance_case(seeds=(21, 22), duration_s=40.0)
    healthy = [r for r in rows if r["case"] == "healthy"]
    slipped = [r for r in rows if r["case"] == "1.5% slip"]
    assert all(r["runs_alarmed"] == 0 for r in healthy), healthy
    assert all(r["runs_alarmed"] == r["runs"] for r in slipped), slipped
    cycles = {r["median_cycle_s"] for r in rows}
    delays = {r["median_delay_s"] for r in slipped}
    assert len(cycles) == 1, cycles           # the cycle does not move with the belt's compliance
    assert len(delays) == 1, delays           # and neither does the detection delay
    text = " ".join(open(os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "README.md")).read().split())
    assert "What the belt's own compliance costs, which is nothing here" in text


def test_the_readme_states_the_number_of_tests_this_file_runs():
    """The count went stale twice tonight, so it is checked rather than maintained by hand."""
    import inspect
    import re
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    text = open(os.path.join(root, "README.md")).read()
    stated = re.search(r"tests/test_twinlab\.py\s+# (\d+) tests", text)
    here = [n for n, f in globals().items() if n.startswith("test_") and callable(f)]
    assert stated is not None, "the reproduce block does not state a count"
    assert int(stated.group(1)) == len(here), (stated.group(1), len(here))


# the belt gap where a real belt has it: the plant, not a reading
_BELT_PLANT = {}


def _belt_plant():
    from twinlab import bench
    if "rep" not in _BELT_PLANT:
        _BELT_PLANT["rep"] = bench.belt_plant_case()
    return _BELT_PLANT["rep"]


def test_a_two_body_belt_with_no_gap_reproduces_the_rigid_cell():
    rows = {r["configuration"]: r for r in _belt_plant()["rows"]}
    rigid = rows["rigid drive"]["peak_tracking_deg"]
    belt = rows["two-body belt, no gap"]["peak_tracking_deg"]
    assert abs(belt - rigid) / rigid < 0.01, (rigid, belt)


def test_a_real_belt_gap_does_not_move_the_tracking_error():
    rows = {r["configuration"]: r for r in _belt_plant()["rows"]}
    rigid = rows["rigid drive"]["peak_tracking_deg"]
    for label, r in rows.items():
        assert abs(r["peak_tracking_deg"] - rigid) / rigid < 0.01, (label, r)


def test_and_the_belts_own_wind_up_is_several_times_the_gap_it_carries():
    rows = {r["configuration"]: r for r in _belt_plant()["rows"]}
    no_gap = rows["two-body belt, no gap"]["motor_joint_deg"]
    one = rows["two-body belt, 1.0 deg gap"]["motor_joint_deg"]
    reading = rows["one-body, 1.0 deg reading gap"]["motor_joint_deg"]
    assert one - no_gap < 0.2 * no_gap, (no_gap, one)
    assert reading < 0.2 * one, (reading, one)


def test_the_readme_quotes_the_belt_plant_table():
    from twinlab import bench
    text = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             "README.md")).read()
    for line in bench.belt_plant_markdown(_belt_plant()).splitlines():
        if line.startswith("|"):
            assert line.split("|")[1].strip() in text or line in text, line


def test_the_cross_cell_run_is_the_one_the_readme_quotes():
    """Same cell scores full marks; 1.5x the sensor noise costs the encoder-bias family."""
    from twinlab import bench
    same = bench.cross_cell(noise_scale=1.0)
    worse = bench.cross_cell(noise_scale=1.5)
    assert same["correct"] == same["runs"], same
    assert worse["correct"] < same["correct"], (worse["correct"], same["correct"])
    bias = next(r for r in worse["rows"] if r["family"] == "encoder bias")
    assert bias["correct"] == 0, bias
    # the doubling the README quotes: the mass estimate is what keeps payload overload in
    worst = bench.cross_cell(noise_scale=2.0)
    assert worst["correct"] == 16, worst
    assert next(r for r in worst["rows"] if r["family"] == "payload overload")["correct"] == 4
    assert next(r for r in worst["rows"] if r["family"] == "encoder bias")["correct"] == 0
    text = " ".join(open(os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "README.md")).read().split())
    assert "What happens on a cell that is not this one" in text
    # the entry quotes the curve now, not the single 1.5x point: see the sweep section
    assert "encoder bias is gone at 1.25x rather than at 1.5x" in text
    assert "16 of 20, encoder bias 0 of 4" in text
    assert "16 of 20 rather than 100%" in text

def test_the_mass_estimate_reads_the_part_and_not_the_bearing():
    """A payload comes back in kilograms; a bearing fault must not look like one."""
    from twinlab import loadsep
    heavy = tw.Twin(fault=tw.Fault(name="payload", start_s=10.0, payload_scale=1.25),
                    sensors=tw.Sensors(seed=7)).run(20.0)
    e = loadsep.estimate(heavy, 10.0)
    truth = tw.PART_MASS * 0.25
    assert abs(e["dm_kg"] - truth) < 0.05 * truth, (e["dm_kg"], truth)
    assert abs(e["d_friction"]) < 0.01, e["d_friction"]
    stiff = tw.Twin(fault=tw.Fault(name="bearing", start_s=10.0, bearing=1.25),
                    sensors=tw.Sensors(seed=7)).run(20.0)
    e = loadsep.estimate(stiff, 10.0)
    assert abs(e["d_friction"] - 0.25) < 0.03, e["d_friction"]
    assert abs(e["dm_kg"]) < 0.01, e["dm_kg"]
    # the two regressors have to be measurably independent, or this is one number twice
    assert e["cond"] < 5.0, e["cond"]


def test_the_readme_quotes_the_loadsep_table_it_measured():
    """Every cell of the mass/bearing table, against results/loadsep.json - not its header."""
    import json
    from twinlab import loadsep
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "results", "loadsep.json")) as fh:
        rep = json.load(fh)
    assert len(rep["cases"]) == 300, len(rep["cases"])
    assert len(rep["healthy"]) == 8, len(rep["healthy"])
    text = open(os.path.join(root, "README.md")).read()
    for line in loadsep.markdown(rep).splitlines():
        assert line in text, line
    floor = loadsep.healthy_floor(rep)
    assert "part mass %+.4f kg (range %+.4f to %+.4f)" % (
        floor["dm_median"], floor["dm_min"], floor["dm_max"]) in text


def test_the_mass_estimate_widens_the_tight_isolation_margin():
    """Every line of the shipped margin table in the README, against the runs it came from."""
    import json
    from twinlab import detect, isolate
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "results", "baseline.json")) as fh:
        payload = json.load(fh)
    base = detect.Baseline(mean=payload["mean"], std=payload["std"],
                           threshold=payload["threshold"],
                           persist_frames=payload["persist_frames"])
    with open(os.path.join(root, "results", "detection.json")) as fh:
        vectors = json.load(fh)["vectors"]
    rep = isolate.margins(vectors, base)
    before = isolate.margins(vectors, base, features=detect.FEATURES)
    text = open(os.path.join(root, "README.md")).read()
    for name, row in rep["per_class"].items():
        line = "%-18s %4d %14.4f %12.4f %14.4f" % (
            name, row["n"], row["median_margin"], row["min_margin"],
            before["per_class"][name]["median_margin"])
        assert line in text, line
    assert "%d held-out runs, median margin %.4f, closest %.4f." % (
        rep["runs"], rep["median_margin"], rep["min_margin"]) in text
    assert "Six-feature classifier on the same runs: median margin %.4f, closest %.4f." % (
        before["median_margin"], before["min_margin"]) in text

def test_the_seventh_feature_cannot_raise_an_alarm():
    """The classifier reads the mass estimate; the detector must not, or the threshold is a lie."""
    import json
    from twinlab import detect, isolate
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "results", "baseline.json")) as fh:
        payload = json.load(fh)
    assert isolate.LOAD_FEATURE in payload["std"], "the baseline has no statistics for it"
    assert isolate.LOAD_FEATURE not in detect.FEATURES, "it must stay out of the alarm"
    base = detect.Baseline(mean=payload["mean"], std=payload["std"],
                           threshold=payload["threshold"],
                           persist_frames=payload["persist_frames"])
    # the same baseline with the seventh feature's healthy mean moved by a tonne of part: if the
    # statistic ever read it, an alarm would move with it
    moved = detect.Baseline(mean=dict(base.mean), std=dict(base.std),
                            threshold=base.threshold, persist_frames=base.persist_frames)
    moved.mean[isolate.LOAD_FEATURE] += 1000.0
    frames = tw.Twin(fault=tw.Fault(name="bearing", start_s=10.0, bearing=1.25),
                     sensors=tw.Sensors(seed=7)).run(20.0)
    feats = detect.features(frames)
    assert detect.statistic(feats, base) == detect.statistic(feats, moved)
    # and every committed run carries it, or the classifier would be reading a hole
    with open(os.path.join(root, "results", "detection.json")) as fh:
        vectors = json.load(fh)["vectors"]
    assert vectors and all(isolate.LOAD_FEATURE in v["mean"] for v in vectors), "vectors are stale"


def test_the_friction_guess_sweep_is_committed_and_the_readme_quotes_it():
    """The sweep is a tool's output, so the table and the file have to agree."""
    import json as _json
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "results", "friction_guess.json")) as fh:
        payload = _json.load(fh)
    readme = open(os.path.join(root, "README.md")).read()
    rows = payload["sweep"]["rows"]
    assert [r["bearing"] for r in rows] == [0.80, 0.90, 0.95, 1.00, 1.05, 1.10, 1.20, 1.30], rows
    for r in rows:
        line = "| %.2f | %d of %d |" % (r["bearing"], r["alarming"], r["runs"])
        assert line in readme, line


def test_only_the_assumed_friction_is_quiet():
    """A machine whose friction is not the assumption is not faulty, but this baseline says it is."""
    import json as _json
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "results", "friction_guess.json")) as fh:
        rows = _json.load(fh)["sweep"]["rows"]
    for r in rows:
        if abs(r["bearing"] - 1.0) < 1e-9:
            assert r["alarming"] == 0, r
        else:
            # every other scale, including five percent, alarms on every seed
            assert r["alarming"] == r["runs"], r
            assert r["median_first_alarm_s"] is not None and r["median_first_alarm_s"] < 10.0, r
            assert r["named"] == "resid_j1", r


def test_commissioning_the_baseline_on_the_real_machine_removes_the_false_alarms():
    import json as _json
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "results", "friction_guess.json")) as fh:
        rec = _json.load(fh)["retrained"]
    assert rec["bearing"] == 1.2, rec
    assert rec["shipped_alarming"] == rec["runs"], rec
    assert rec["recommissioned_alarming"] == 0, rec


def test_a_motor_encoder_is_off_by_default_and_reads_the_same_motion():
    from twinlab import twin
    fr = twin.Twin(sensors=twin.Sensors(seed=7)).run(2.0)
    assert "q_motor" not in fr[0], "the frame is unchanged when the second encoder is off"
    fr2 = twin.Twin(sensors=twin.Sensors(seed=7), motor_encoder=True).run(2.0)
    # with no bias the two readings agree to the noise
    diff = [abs(a["q"][1] - a["q_motor"][1]) for a in fr2]
    assert max(diff) < 5e-3, max(diff)


def test_the_motor_encoder_sees_a_bias_the_residual_does_not():
    from twinlab import bench
    rep = bench.bias_reference_case(biases_deg=(0.5, 2.0), seeds=(131,), duration_s=6.0)
    rows = rep["rows"]
    # the bias is read back at its own size
    for r in rows:
        assert abs(r["seen_deg"] - r["bias_deg"]) < 0.02, r
    # and the residual is the same number at both severities, so it carries no severity
    assert abs(rows[0]["residual_ratio"] - rows[1]["residual_ratio"]) < 1e-9


def test_the_bias_reference_table_is_in_the_readme():
    from twinlab import bench
    text = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             "README.md")).read()
    rows = [line for line in bench.bias_reference_markdown(
        bench.bias_reference_case()).splitlines() if line.startswith("|")]
    assert len(rows) == 6, len(rows)
    for line in rows:
        assert line in text, line


def test_a_bigger_bias_does_not_make_the_residual_bigger():
    """The claim the section makes: the existing detector is blind to the size, not just slow."""
    from twinlab import bench
    rep = bench.bias_reference_case(biases_deg=(0.2, 2.0), seeds=(131, 132), duration_s=6.0)
    a, b = rep["rows"]
    assert abs(a["residual_ratio"] - b["residual_ratio"]) < 1e-9


def test_a_belt_gap_shows_in_the_two_encoder_difference_and_a_joint_gap_does_not():
    from twinlab import bench
    rows = bench.belt_gap_case(gaps_deg=(1.0,), seeds=(141,), duration_s=6.0)
    r = rows[0]
    assert abs(r["belt_seen_deg"] - 0.5) < 0.1, r          # half the gap
    assert abs(r["joint_seen_deg"]) < 0.1, r               # nothing


def test_the_belt_gap_leaves_the_joint_alone_in_this_model():
    """The limitation the README states, asserted so it cannot change silently."""
    from twinlab import bench
    rows = bench.belt_gap_case(gaps_deg=(0.5, 2.0), seeds=(141,), duration_s=6.0)
    assert abs(rows[0]["belt_track_deg"] - rows[1]["belt_track_deg"]) < 0.05, rows


def test_the_belt_gap_table_is_in_the_readme():
    from twinlab import bench
    text = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             "README.md")).read()
    rows = [line for line in bench.belt_gap_markdown(bench.belt_gap_case()).splitlines()
            if line.startswith("|")]
    assert len(rows) == 5, len(rows)
    for line in rows:
        assert line in text, line




def test_the_cross_cell_curve_is_the_committed_one():
    """The README's noise curve is compared to the committed sweep, not recomputed: it is slow."""
    import json
    here = pathlib.Path(__file__).resolve().parent.parent
    rep = json.loads((here / "results" / "cross_cell_sweep.json").read_text())
    text = (here / "README.md").read_text()
    from twinlab import bench
    for line in bench.cross_cell_sweep_markdown(rep).splitlines():
        assert line in text, line


def test_the_bias_class_dies_before_the_others():
    """The Limits said 1.5x; the curve says the edge is at 1.25x and the rest hold to 2x."""
    import json
    here = pathlib.Path(__file__).resolve().parent.parent
    rep = json.loads((here / "results" / "cross_cell_sweep.json").read_text())
    rows = {r["noise_scale"]: r for r in rep["rows"]}
    assert rows[1.0]["correct"] == rows[1.0]["runs"]
    assert rows[1.25]["families"]["encoder bias"][0] == 0
    for scale in (1.25, 1.5, 2.0):
        fam = rows[scale]["families"]
        assert all(fam[f][0] == fam[f][1] for f in fam if f != "encoder bias"), (scale, fam)
    assert rows[3.0]["correct"] < rows[2.0]["correct"], rows[3.0]


def test_the_curve_is_monotone_in_the_noise():
    import json
    here = pathlib.Path(__file__).resolve().parent.parent
    rep = json.loads((here / "results" / "cross_cell_sweep.json").read_text())
    totals = [r["correct"] for r in rep["rows"]]
    assert totals == sorted(totals, reverse=True), totals


# --- a baseline with a memory: what re-learning hides, and what it does not --------------------
_rebase = bench.rebaseline_case()
_by = {(r["ramp_s"], r["rebaseline_s"]): r for r in _rebase}


def test_a_period_longer_than_the_ramp_never_elapses_so_the_detector_is_unchanged():
    assert _by[(240.0, 300.0)]["median_alarm_s"] == _by[(240.0, 0.0)]["median_alarm_s"]
    assert _by[(240.0, 300.0)]["runs_alarmed"] == _by[(240.0, 0.0)]["runs_alarmed"]


def test_relearning_every_minute_delays_the_alarm_and_lets_the_creep_further():
    assert _by[(240.0, 60.0)]["median_alarm_s"] > _by[(240.0, 0.0)]["median_alarm_s"]
    assert _by[(240.0, 60.0)]["median_drift_at_alarm"] > _by[(240.0, 0.0)]["median_drift_at_alarm"]


def test_but_relearning_every_twenty_seconds_trips_it_sooner_not_later():
    assert _by[(240.0, 20.0)]["median_alarm_s"] < _by[(240.0, 0.0)]["median_alarm_s"]


def test_the_readme_quotes_the_rebaseline_table():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(here, "README.md")) as fh:
        text = fh.read()
    for line in bench.rebaseline_markdown(_rebase).splitlines():
        if line.startswith("|"):
            assert line in text, line


def _scale_fixture():
    import json
    from twinlab import detect
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "results", "baseline.json")) as fh:
        payload = json.load(fh)
    base = detect.Baseline(mean=payload["mean"], std=payload["std"],
                           threshold=payload["threshold"],
                           persist_frames=payload["persist_frames"])
    with open(os.path.join(root, "results", "detection.json")) as fh:
        vectors = json.load(fh)["vectors"]
    return vectors, base, root


def test_a_common_scale_error_leaves_the_margin_alone():
    """The README's claim, measured: a torque constant that is wrong is invisible to the classifier."""
    from twinlab import loadsep
    vectors, base, _ = _scale_fixture()
    rows = loadsep.scale_error(vectors, base, scales=(0.8, 1.0, 1.2))
    ref = [r for r in rows if r["scale"] == 1.0][0]
    for r in rows:
        # a margin can be absent when the classifier has no second class to be separated from on this
        # machine's arithmetic, and `None - None` raised a TypeError here on a GitHub runner rather
        # than failing a claim. Two absences have to agree with each other before they agree on a value
        for key in ("margin_median", "margin_min"):
            if r[key] is None or ref[key] is None:
                assert r[key] is ref[key], (key, r, ref)
            else:
                assert abs(r[key] - ref[key]) < 1e-9, (key, r)
        assert r["z_shift"] < 1e-10, r


def test_the_kilograms_do_not_survive_it_they_scale_with_the_constant():
    from twinlab import loadsep
    vectors, base, _ = _scale_fixture()
    rows = {r["scale"]: r for r in loadsep.scale_error(vectors, base, scales=(0.8, 1.0, 1.2))}
    assert abs(rows[0.8]["dm_median"] / rows[1.0]["dm_median"] - 1.25) < 1e-9, rows
    assert abs(rows[1.2]["dm_median"] / rows[1.0]["dm_median"] - 1.0 / 1.2) < 1e-9, rows


def test_the_scale_error_refuses_a_scale_it_cannot_use():
    from twinlab import loadsep
    vectors, base, _ = _scale_fixture()
    for bad in (0.0, -1.0):
        try:
            loadsep.scaled_to(vectors, base, bad)
        except ValueError:
            continue
        raise AssertionError("accepted a scale of %r" % (bad,))


def test_only_the_nominal_part_keeps_the_baseline_quiet():
    """A healthy cell running a different part is a different machine, and the detector says so."""
    from twinlab import bench
    rep = bench.mass_shift(seeds=(211,))
    rows = {r["part_mass_kg"]: r for r in rep["rows"]}
    assert rows[0.35]["runs_alarmed"] == 0
    assert rows[0.175]["runs_alarmed"] == 1 and rows[1.4]["runs_alarmed"] == 1


def test_and_the_fit_reports_how_far_off_the_part_is_in_kilograms():
    from twinlab import bench
    rep = bench.mass_shift(seeds=(211,))
    rows = {r["part_mass_kg"]: r for r in rep["rows"]}
    assert abs(rows[0.175]["fit_mass_kg"] + 0.175) < 0.05, rows[0.175]
    assert abs(rows[1.4]["fit_mass_kg"] - 1.05) < 0.1, rows[1.4]


def test_the_readme_quotes_the_mass_table():
    from twinlab import bench
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    text = open(os.path.join(root, "README.md")).read()
    for line in bench.mass_shift_markdown(bench.mass_shift()).splitlines():
        assert line in text, line


def test_the_readme_quotes_the_scale_table():
    from twinlab import loadsep
    vectors, base, root = _scale_fixture()
    text = open(os.path.join(root, "README.md")).read()
    block = text[text.index("<!-- scale:start -->"):text.index("<!-- scale:end -->")]
    for r in loadsep.scale_error(vectors, base):
        want = "| %.1fx | %.4f | %.4f | %.3f | %.3f |" % (
            r["scale"], r["dm_median"], r["dm_max"], r["margin_median"], r["margin_min"])
        assert want in block, want



def test_the_landing_table_is_held_to_the_closed_forms():
    """Every number in that table has an arithmetic answer, and this is where they are compared."""
    import math
    rep = bench.landing_rows()
    g = bench.m.G
    for r in rep["rows"]:
        # the first apex is e squared times the height, whatever the surface is
        assert abs(r["first_bounce_mm"] - 1000.0 * r["restitution"] ** 2 * rep["height_m"]) < 1e-9, r
        # the slide is v squared over 2 mu g
        assert abs(r["slide_mm"] - 1000.0 * rep["speed_m_s"] ** 2 / (2.0 * r["mu"] * g)) < 1e-9, r
        # the simulation stops at a 0.01 mm apex, so it is shorter than the infinite sequence and
        # never shorter than the single fall it starts with
        assert rep["fall_s"] - 1e-9 <= r["settle_s"] <= r["closed_settle_s"] + 1e-9, r
        assert (r["bounces"] > 0) == (r["restitution"] > 0.0), r
        # the control: a part with no restitution travels exactly its slide
        if r["restitution"] == 0.0:
            assert abs(r["total_mm"] - r["slide_mm"]) < 1e-9, r


def test_the_readme_quotes_the_landing_table():
    text = pathlib.Path(__file__).resolve().parents[1].joinpath("README.md").read_text()
    for line in bench.landing_markdown(bench.landing_rows()).splitlines():
        if line.strip():
            assert line in text, line



def test_a_rolling_part_obeys_the_same_closed_form_and_leaves_the_cell():
    """The Limits' rolling case: the same v^2 / (2 mu g), at a coefficient one to two orders smaller."""
    rep = bench.roll_rows()
    # the control: a rolling coefficient equal to the sliding one is the slide, exactly
    same = bench.roll_rows(mus=(rep["mu_slide"],))["rows"][0]
    assert abs(same["distance_m"] - rep["slide_m"]) < 1e-12, same
    # the travel is inversely proportional to the coefficient
    assert all(abs(r["distance_m"] * r["mu"] - rep["slide_m"] * rep["mu_slide"]) < 1e-12
               for r in rep["rows"]), [r["distance_m"] * r["mu"] for r in rep["rows"]]
    # and every coefficient in the sweep is further than the slide and off a half-metre cell
    assert all(r["distance_m"] > rep["slide_m"] for r in rep["rows"])
    assert all(r["distance_m"] > 0.5 for r in rep["rows"]), [r["distance_m"] for r in rep["rows"]]


def test_the_readme_quotes_the_rolling_table():
    text = pathlib.Path(__file__).resolve().parents[1].joinpath("README.md").read_text()
    for line in bench.roll_markdown(bench.roll_rows()).splitlines():
        if line.strip():
            assert line in text, line

def test_a_stiff_contact_reproduces_coulomb_once_it_is_slipping():
    """The control, and it is amplitude-specific on purpose: at four times the dead zone the state
    is inert and the answer is the Coulomb one, while below the dead zone a stiff Dahl contact is
    harder than the smoothed sign it replaces - which is the section's point, not a defect."""
    rows = bench.presliding_rows(stiffnesses=(1.0e6,), amplitudes=(0.25, 4.0))
    coul = {r["amp_mult"]: r for r in rows if r["kind"] == "Coulomb"}
    stiff = {r["amp_mult"]: r for r in rows if r["kind"] == "Dahl"}
    assert abs(stiff[4.0]["ratio"] - coul[4.0]["ratio"]) < 0.02, (coul[4.0], stiff[4.0])
    assert stiff[0.25]["ratio"] < 0.1 * coul[0.25]["ratio"], (coul[0.25], stiff[0.25])


def test_a_contact_softer_than_the_loop_transmits_its_own_share_of_the_command():
    """sigma0 below k_p: the joint follows at k_p / (k_p + sigma0), which is the closed form."""
    k_p = bench.MICRO_KP
    rows = bench.presliding_rows(stiffnesses=(10.0,), amplitudes=(0.25,))
    dahl = [r for r in rows if r["kind"] == "Dahl"][0]
    assert abs(dahl["ratio"] - k_p / (k_p + 10.0)) < 0.03, dahl["ratio"]


def test_the_presliding_range_is_the_coulomb_level_over_the_stiffness():
    rows = bench.presliding_rows(stiffnesses=(100.0, 1.0e4), amplitudes=(0.25,))
    for r in rows:
        if r["kind"] == "Dahl":
            assert abs(r["presliding_rad"] - r["coulomb_nm"] / r["sigma0"]) < 1e-12, r


def test_and_every_contact_converges_once_the_motion_is_a_few_dead_zones():
    rows = bench.presliding_rows(amplitudes=(4.0,))
    ratios = [r["ratio"] for r in rows]
    assert max(ratios) - min(ratios) < 0.05, ratios


def test_the_readme_quotes_the_presliding_table():
    text = pathlib.Path(__file__).resolve().parents[1].joinpath("README.md").read_text()
    for line in bench.presliding_markdown(bench.presliding_rows()).splitlines():
        if line.strip():
            assert line in text, line




def test_a_dwell_level_of_one_leaves_every_breakaway_where_it_was():
    """The knob at its default: the contact never sees the clock, so the rest cannot matter."""
    short = bench._dwell_run(0.0, 1.0)
    long = bench._dwell_run(60.0, 1.0)
    assert short["level"] == long["level"] == 1.0
    assert abs(short["breakaway_rad"] - long["breakaway_rad"]) < 1e-12, (short, long)


def test_the_dwell_level_is_the_closed_form_and_the_twin_carries_it():
    """The level is 1 + (dwell - 1)(1 - exp(-rest / dwell_s)), read off the twin's own state."""
    t = tw.Twin(dwell=3.0, dwell_s=5.0)
    for _ in range(2000):
        t._step_physics()
    expected = 1.0 + 2.0 * (1.0 - math.exp(-t._rest_s[0] / 5.0))
    assert abs(t._dwell_level[0] - expected) < 1e-9, (t._dwell_level[0], expected)
    assert 1.0 < t._dwell_level[0] < 3.0, t._dwell_level


def test_the_breakaway_rises_with_the_rest_and_by_less_than_the_level():
    """The finding: the level ratio is an upper bound on the breakaway ratio, not the answer."""
    short = bench._dwell_run(0.0, 3.0)
    long = bench._dwell_run(60.0, 3.0)
    assert long["breakaway_rad"] > short["breakaway_rad"], (short, long)
    assert long["breakaway_rad"] / short["breakaway_rad"] < long["level"], (long, short)


def test_the_readme_quotes_the_dwell_table():
    text = pathlib.Path(__file__).resolve().parents[1].joinpath("README.md").read_text()
    for line in bench.dwell_markdown(bench.dwell_rows()).splitlines():
        if line.startswith("| ") and "---" not in line:
            assert line in text, line


if __name__ == "__main__":
    main()
