# twinlab

A digital twin of a pick-and-place workcell, with a diagnostics layer whose detection performance is
measured against labelled faults rather than asserted.

One Python package runs the cell: a two-link arm over a conveyor, a vacuum gripper, a state machine
that picks a part and drops it in a bin, and sensors with noise on them. The same run produces a
telemetry stream, a browser dashboard that replays it, and a detector that decides whether the cell
is behaving like a healthy cell. Every number below comes from `python3 -m twinlab bench`, which is
reproducible from a fresh clone.

<p align="center">
  <img src="docs/architecture.svg" alt="model.py and twin.Fault feed twin.py, which publishes telemetry frames to detect.py and bench.py, which write the demo and the results" width="880">
</p>

## What it does

* **The twin.** `Twin.run(seconds)` integrates the arm at 1 kHz with the controller, the belt, the
  gripper and the state machine, and publishes a frame every 10 ms. A healthy cell completes a
  pick-and-place cycle every 2.76 s, with a peak motor current of 6.3 A on joint 1 and 3.0 A on
  joint 2, and a joint tracking error of 8.4 mrad rms.
* **The interface.** Every frame is documented in [`docs/telemetry.md`](docs/telemetry.md): 17
  fields with units, and which of them are sensor readings and which come from the twin's own state.
* **The dashboard.** [`demo/index.html`](demo/index.html) is one self-contained file with no server
  and no network calls. It replays two committed runs, healthy and faulty, draws the cell in 3D from
  the joint encoders, plots the measured current against the twin's model, and shows the detector's
  statistic crossing its threshold.
* **The diagnostics.** Six features, a baseline built from healthy runs only, and a persistence
  test. It catches bearing friction, belt slip, a vacuum leak and a payload overload within about
  one to three cycles, with no false alarm in four minutes of healthy cell time.

<p align="center">
  <img src="results/cycle.png" alt="left: measured joint currents against the twin model over three cycles; right: the tool path in the arm plane with the pick window and the bin" width="900">
</p>

<p align="center">
  <sub>Left: three cycles, measured current against the current the twin's own model expects. Right:
  the tool path the same run produces, with the pick window and the bin.</sub>
</p>

## Quick start

```bash
python3 -m twinlab simulate --seconds 20          # run the cell, print the cycle summary
python3 -m twinlab simulate --seconds 20 --fault bearing --bearing 1.25 --fault-start 5
python3 tests/test_twinlab.py                     # 11 tests, no pytest needed
```

To rebuild everything the README shows, from the repository alone:

```bash
python3 -m twinlab bench                          # ~50 s, writes results/detection.json + .md
python3 tools/make_figures.py                     # results/cycle.png, results/detection.png
python3 tools/build_demo.py                       # demo/index.html from the committed telemetry
```

Requires Python 3.10+ and numpy; matplotlib for the figures. The dashboard needs a browser and
nothing else: open `demo/index.html` directly.

## Results

The detector is calibrated on eight healthy runs, then scored on cases it has never seen: three
seeds per case, 30 s of cell time each, the fault injected at 10 s. The healthy control runs on
eight further seeds.

| fault | severity | detected | median delay |
| --- | --- | --- | --- |
| bearing friction | mild (+15% Coulomb) | 3/3 | 1.34 s |
| bearing friction | moderate (+25%) | 3/3 | 1.23 s |
| bearing friction | severe (+50%) | 3/3 | 1.13 s |
| belt slip | mild (-4%) | 0/3 | not detected |
| belt slip | moderate (-8%) | 3/3 | 2.66 s |
| belt slip | severe (-15%) | 3/3 | 1.80 s |
| vacuum leak | mild (150 kPa/s) | 3/3 | 2.90 s |
| vacuum leak | moderate (300 kPa/s) | 3/3 | 2.90 s |
| vacuum leak | severe (900 kPa/s) | 3/3 | 2.90 s |
| payload overload | mild (+10%) | 3/3 | 3.34 s |
| payload overload | moderate (+20%) | 3/3 | 3.11 s |
| payload overload | severe (+40%) | 3/3 | 3.05 s |
| encoder bias | mild (1 mrad) | 0/3 | not detected |
| encoder bias | moderate (2 mrad) | 0/3 | not detected |
| encoder bias | severe (4 mrad) | 0/3 | not detected |

**Healthy control: 0 alarms in 4.0 minutes of cell time (0.00 per minute).**

<p align="center">
  <img src="results/detection.png" alt="left: the diagnostic statistic crossing the threshold 1.2 s after a bearing fault is injected; right: median detection delay for every fault family and severity, with the misses marked" width="900">
</p>

Three things in that table are worth reading rather than skimming.

* **The delays are dominated by the averaging window, not by the fault.** A feature has to move a
  window that is 2.5 s long, which is most of one cycle, so a fast fault cannot be reported faster
  than about a second and the severe and mild cases land within a few tenths of each other.
* **Belt slip at -4% is invisible.** The belt is measured with 4 mm/s of noise on a 220 mm/s
  command, so a 9 mm/s error sits inside the noise of a single sample and only shows up in the
  window average when it is twice that.
* **An encoder bias is not detected at any severity tested.** This is not a tuning failure, it is
  the feature set: the controller drives the *measured* joint to the command, so a constant bias
  disappears from the tracking error, and the twin's current model is evaluated at the same biased
  angle, so it disappears from the residual too. Catching it needs an independent position
  reference, which this cell does not have.

## How the detector works

`twinlab/detect.py`, six features:

| feature | what it measures | why |
| --- | --- | --- |
| `resid_j1`, `resid_j2` | measured current minus the current the twin's nominal model expects | friction and payload change the torque before they change anything visible |
| `track_err` | joint error against the command, smoothed | a controller that cannot keep up |
| `vacuum_gap` | how far the grasp falls short of its working vacuum | a leak, before the grasp fails outright |
| `belt_err` | measured belt speed minus its command | slip |
| `cycle_over` | last cycle time beyond the healthy median | the behavioural cost of everything else |

Each feature is averaged over 2.5 s, standardised against the run-to-run spread of healthy runs, and
the detector fires when the largest standardised value stays above the threshold for 1.0 s. The
threshold itself is the worst healthy run times a margin of 1.5, floored at 3.0; nothing in the
calibration looks at a fault case.

Two designs were tried and rejected on measurement, and both are still visible in the code's history
of comments: a CUSUM on the raw features false-alarmed 18 to 309 times per minute because it
accumulates the duty cycle of the cell as if it were a fault, and a CUSUM on windowed features still
crept upward on a healthy run because the windowed values are strongly autocorrelated.

## Limits

* **No real cell.** Every parameter is a plausible value for a small workcell: link lengths, masses,
  inertias, friction, torque limits, sensor noise. Nothing here was measured on hardware, and the
  twin is not validated against a real machine.
* **The plant is deliberately simple.** Two revolute joints in a vertical plane, a belt, a vacuum
  gripper. No gearbox backlash, no belt compliance, no part dynamics, no vision, no PLC scan cycle.
* **One part type.** Parts differ only in mass, and the mass is a fault parameter rather than
  something the twin estimates.
* **Three seeds per case.** The detection rates are 3/3 or 0/3, so the table shows what happened, not
  a confidence interval. A 3/3 says the case was caught on every seed tried.
* **The threshold is calibrated on eight runs.** A different cell, or the same cell after a rebuild,
  needs its own healthy runs before the numbers transfer.
* **The detector is one persistence test.** No classifier, no learning, no fault isolation: it says
  "not healthy", not which fault it is. Naming the fault would be the next layer.
* **The dashboard replays a recording.** It does not run the twin live; it draws committed telemetry
  at 25 Hz. The 3D view is an axonometric drawing of the arm plane, not a renderer with lighting or
  collision.

## Layout

```
twinlab/model.py        geometry, IK, mass matrix, Coriolis, gravity, joint friction
twinlab/twin.py         Fault and Sensors dataclasses, state machine, controller, Twin.run()
twinlab/detect.py       features, healthy baseline, persistence test
twinlab/bench.py        the fault matrix and the markdown table it writes
twinlab/telemetry.py    the exported column format the dashboard reads
twinlab/__main__.py     CLI: simulate, bench
docs/telemetry.md       the frame contract, field by field
docs/architecture.svg   the diagram above
demo/index.html         generated dashboard, no build step, no network
results/                detection.json, detection.md, telemetry streams, figures
tests/test_twinlab.py   plain asserts, no pytest
tools/build_demo.py     builds demo/index.html from results/telemetry_*.json
tools/make_figures.py   rebuilds the two figures from the twin and results/detection.json
tools/dashboard_template.html  the dashboard source, with one data placeholder
```

## Data and attribution

No third-party data, code or assets: the geometry, the physics and the fault definitions are written
for this repository, and the figures and the page are generated by the scripts in `tools/`. No
licence file is included.
