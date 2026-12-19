# Method

The README carries the numbers. This file carries how they are produced.

## The cell

A two-link arm in a vertical plane above a conveyor, a vacuum gripper, and a state machine that
waits for a part, approaches, descends, grasps, lifts, transfers, places and returns. The physics is
a 2x2 mass matrix, Coriolis terms, gravity, and joint friction split into a viscous and a Coulomb
part, integrated at 1 kHz. The controller is PD on the joint error plus gravity feedforward, with
gains from the joint inertia at the current configuration and the torque clipped at the motor
limit. Sensors add Gaussian noise: 0.2 mrad on the encoders, 0.03 A on the currents, 0.4 kPa on the
vacuum, 4 mm/s on the belt.

The healthy cell completes a cycle every 2.76 s with a peak motor current of 6.3 A on joint 1 and
3.0 A on joint 2, and a joint tracking error of 8.4 mrad rms. Nothing about that is measured on
hardware; the parameters are plausible values for a small cell, and `twinlab/model.py` is where
they live.

The plant has a knob for the cell's own creep as well as for its faults: `Twin(drift_frac=...,
drift_ramp_s=...)` raises the Coulomb term by `drift_frac` over `drift_ramp_s` seconds and breaks
nothing, which is what a bearing does on its way to running temperature. It defaults to zero, so
every number in the fault matrix is unchanged, and the README's drift section is where it is priced:
the shipped baseline tolerates +2% and alarms at +3%, and the alarm arrives at the same +3% whether
the rise takes thirty seconds or four minutes, because no feature here is averaged over more than
2.5 s. A creep and a step are therefore the same event to this detector once they are the same size,
and the cell cannot tell a warm bearing from a worn one.

## Faults

Five families, three severities each, all injected at a known time into the same code path:

| family | parameter | mild | moderate | severe |
| --- | --- | --- | --- | --- |
| bearing friction | Coulomb torque multiplier | 1.15 | 1.25 | 1.50 |
| belt slip | belt speed multiplier | 0.96 | 0.92 | 0.85 |
| vacuum leak | leak rate, kPa/s | 150 | 300 | 900 |
| payload overload | part mass multiplier | 1.10 | 1.20 | 1.40 |
| encoder bias | joint 2 offset, rad | 0.001 | 0.002 | 0.004 |

## Features and detector

Six features, each averaged over a 2.5 s window because the raw signals are strongly
non-stationary inside one cycle: the current residual on each joint against the twin's nominal
model, the joint tracking error, the shortfall in grasp vacuum, the belt speed error, and the last
cycle time beyond the healthy median.

Each feature is standardised against the run-to-run spread of eight healthy runs. The detector
fires when the largest standardised value stays above the threshold for 1.0 s. The threshold is the
worst healthy run times 1.5, floored at 3.0, which lands at 4.76.

Two designs were rejected on measurement. A CUSUM over the raw features false-alarmed 18 to 309
times per minute, because it accumulates the cell's duty cycle as if it were a fault. A CUSUM over
the windowed features still crept upward on a healthy run, because the windowed values are strongly
autocorrelated.

## Isolation

A cosine match against a per-class feature profile: the profile is the mean standardised feature
vector of the training runs of that class, normalised, and a run is assigned to the profile it
points along most closely. A run whose vector is shorter than 0.5 is reported as unnamed rather than
guessed. Ten training seeds per class, ten held-out seeds per class, and the confusion matrix in the
README is the held-out half.

Cosine rather than distance because the severity spread inside a family is large: mild and severe
bearing friction differ mostly in magnitude, and a distance rule ends up placing every class
centroid somewhere no individual run sits.

## Reproducing the matrix

`tools/run_matrix.py` runs the matrix in resumable chunks: it writes `results/baseline.json`,
`results/healthy.json` and one `results/cases_<family>.json` per family, then merges them into
`results/detection.json`. Twenty seeds per case is about four minutes of CPU on one core, so a run
that is interrupted can be resumed with `python3 tools/run_matrix.py`. `tools/curve.py` writes
`results/curve.json`, the threshold sweep, from five seeds per case and eight healthy runs.
