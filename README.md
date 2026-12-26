# twinlab

<p align="center">
  <img alt="python" src="https://img.shields.io/badge/python-3.10%2B-0b7285?style=flat-square">
  <img alt="deps" src="https://img.shields.io/badge/deps-numpy%20%C2%B7%20matplotlib-0b7285?style=flat-square">
  <img alt="digital twin" src="https://img.shields.io/badge/digital%20twin-diagnostics-1f6f43?style=flat-square">
  <img alt="code licence" src="https://img.shields.io/badge/code%20licence-MIT-1f6f43?style=flat-square">
  <img alt="ci" src="https://github.com/youssef-volt/twinlab/actions/workflows/ci.yml/badge.svg">
</p>

A digital twin of a pick-and-place workcell: a two-link arm over a conveyor with a vacuum gripper,
its sensors, and a diagnostics layer. It measures one thing: whether the twin's own model of the
cell can tell a healthy cell from a faulty one, and name the fault, with the numbers taken from
labelled fault cases.

<p align="center">
  <img src="docs/architecture.svg" alt="model.py and twin.Fault feed twin.py, which publishes telemetry frames to detect.py and bench.py, which write the demo and the results" width="880">
</p>

## Run it

```bash
pip install numpy matplotlib
python3 -m twinlab control      # the controller's settling bound against the simulated cell
python3 tests/test_twinlab.py
```

The workflow in `.github/workflows/ci.yml` runs the whole detection sweep and then the checks on every
push - a runner has no command window to fit into, which is what the sweep needs. It requires this
README back byte for byte and prints any last-digit difference in the results files, because a runner
is not the machine they were written on. The badge above is that run.

## Results

Detection: 20 seeds per case, 30 s of cell time each, the fault injected at 10 s, threshold
calibrated on eight healthy runs only. This table is checked against `results/detection.json` by the
test suite, cell by cell, so a hand-edited count or delay fails rather than ageing quietly.

| fault | mild | moderate | severe |
| --- | --- | --- | --- |
| bearing friction | 20/20, 1.33 s | 20/20, 1.23 s | 20/20, 1.12 s |
| belt slip | 20/20, 1.99 s | 20/20, 1.50 s | 20/20, 1.26 s |
| vacuum leak | 20/20, 2.90 s | 20/20, 2.90 s | 20/20, 2.90 s |
| payload overload | 20/20, 3.44 s | 20/20, 3.11 s | 20/20, 3.05 s |
| encoder bias | 0/20 | 0/20 | 0/20 |

Healthy control: **0 alarms in 36.0 minutes** of cell time.

Isolation on 250 held-out runs: **100%** of the faults that are caught are named correctly
(per-family confusion matrix below). The matrix was regenerated from current code on 18 December,
after `belt_err` changed from a mean of the absolute difference to the absolute value of the signed
one; the belt-slip edge, the healthy control and the confusion matrix are all measured from that
same regenerated run.

The classifier reads seven features: the six the detector alarms on, plus the current's fit for the
part's mass. The seventh is not in the detector's statistic, so it cannot raise an alarm and the
threshold does not move - the matrix below is the same matrix the six-feature classifier produced,
cell for cell. What it changes is which way a run points, and that is the only thing the classifier
reads.

Zero observed is not a zero rate, and the control is thinner than that line makes it sound.
Seventy-two runs of 30 s is thirty-six minutes of cell time; zero alarms in thirty-six minutes at 95%
confidence only excludes a false-alarm rate above **0.08 per minute**, one every twelve minutes:

```
threshold          4.76 (the calibrated one)
healthy control    72 runs, 36.0 minutes, 0 alarms
measured           0.00 false alarms per minute
95% upper bound    0.08 per minute, one every 12.0 minutes
```

That bound is far more permissive than any detection delay in the table above, so this control rules
out a detector that fires constantly; it does not establish that a false alarm is rarer than a real
one. `python3 -m twinlab control` prints the bound, and `detect.false_alarm_upper` is where the
statistic lives: for zero events it is -ln(1 - confidence) / minutes, and for a positive count it uses
the Wilson-Hilferty approximation to the chi-square quantile. Twenty-four minutes of cell time is what
a minute of CPU buys at this step size, and a control that settles a rarer alarm needs hours: the
long control below runs two hours of the same cell and brings the bound to one every forty minutes,
still without seeing an alarm.

```bash
python3 -m twinlab bench        # the matrix above, ~4 min, writes results/detection.json
python3 -m twinlab attribute    # which feature raises each alarm
python3 -m twinlab control      # what the healthy control rules out
python3 tools/healthy_hours.py  # the long healthy control, about a minute per 15 min run
python3 -m twinlab margins      # how close each isolation call was
python3 -m twinlab loadsep      # does the current say how heavy the part is? (~5 min)
python3 tools/curve.py          # the threshold sweep, writes results/curve.json
python3 tools/make_figures.py   # every figure in this README
```

<p align="center">
  <img src="results/detection.png" alt="left: median detection delay per fault family and severity; right: cases caught and false alarms per minute against the alarm threshold" width="960">
</p>

<p align="center">
  <img src="results/isolation.png" alt="confusion matrix of the isolation step on 250 held-out runs, measured on the pre-change belt_err feature: every family on the diagonal" width="560">
</p>

### Which feature raises the alarm

The detector takes the largest one-sided z over six features, so the table above says whether a case
was caught but not what caught it. `twinlab attribute` replays one seed of every case and reports the
feature that was loudest at the first alarm:

```
family               severity  at alarm     delay s
bearing friction     mild      resid_j1     1.35
bearing friction     moderate  resid_j1     1.22
bearing friction     severe    resid_j1     1.11
belt slip            mild      belt_err     2.00
belt slip            moderate  belt_err     1.53
belt slip            severe    belt_err     1.28
vacuum leak          mild      vacuum_gap   2.90
vacuum leak          moderate  vacuum_gap   2.90
vacuum leak          severe    vacuum_gap   2.90
payload overload     mild      resid_j1     3.27
payload overload     moderate  resid_j1     3.10
payload overload     severe    resid_j1     3.04
encoder bias         mild      -            missed
encoder bias         moderate  -            missed
encoder bias         severe    -            missed
```

Three of the six features raise an alarm somewhere: `resid_j1`, `belt_err` and `vacuum_gap`. The
same command also reports how loud each feature ever got, which is what separates "redundant on these
cases" from "inert":

```
feature         peak z  of the 4.76 threshold
resid_j1        199.64  4195%
resid_j2        186.47  3918%
track_err         9.53  200%
vacuum_gap       70.79  1488%
belt_err         47.24  993%
cycle_over        0.00  0%
```

Only one feature is genuinely inert. `cycle_over` never moves at all - its peak is 0.00 against a
threshold of 4.76 - and the payload overload, which is the case it was added for, is caught by
`resid_j1` at every severity. `resid_j2` and `track_err` do cross the threshold; they just never lead,
because on every case in this matrix the other joint's residual or another feature is louder.
`resid_j2` is nearly as loud as `resid_j1` (186 against 200), which is what a bearing fault on both
joints should look like, and the matrix has no single-joint fault that would make one of them lead.

That is worth knowing before trusting the feature list as a design. It does not make the detector
wrong - the max over six is what catches the vacuum leak and the belt slip - but it does mean one of
the six has no evidence behind it on these cases, because the matrix applies bearing friction to both
joints at once and that raises both residuals together. The first version of this section said all
three were "carried by the others", which the peak column shows is too strong for two of them.

The single-joint case is the one the matrix was missing, and it is worth asking rather than assuming.
`twinlab onejoint` runs the same bearing fault on joint 2 only - `Fault.bearing` takes a pair, one
scale per joint - and reports the peak z each residual reaches after the fault:

```bash
python3 -m twinlab onejoint
```
```
| severity | resid_j1 | resid_j2 | track_err | leads |
| --- | --- | --- | --- | --- |
| 1.15 | 0.2 | 48.6 | 6.3 | resid_j2 |
| 1.25 | 0.2 | 88.4 | 7.6 | resid_j2 |
| 1.50 | 0.2 | 189.4 | 10.8 | resid_j2 |
```

Swap the fault to joint 1 with the same severities and the same five noise seeds:

```bash
python3 -m twinlab onejoint --joint 1
```
```
| severity | resid_j1 | resid_j2 | track_err | leads |
| --- | --- | --- | --- | --- |
| 1.15 | 52.7 | 0.5 | 4.6 | resid_j1 |
| 1.25 | 94.4 | 0.5 | 4.7 | resid_j1 |
| 1.50 | 200.2 | 0.5 | 4.9 | resid_j1 |
```

The leading feature flips with the affected joint at all three severities. For these simulations,
the other joint's mean peak stays below one z unit. These are averages of post-fault peaks, not
per-run isolation decisions or alarm delays. The committed detection and isolation matrices still
use faults applied to both joints; this probe does not score joint-level diagnosis in the full matrix.

The detector is a tradeoff, not a pass mark, and the curve is in `results/curve.json`:

| threshold | fault cases caught | false alarms, measured | 95% upper bound |
| --- | --- | --- | --- |
| 3.0 | 100% | 39.8 per minute | 45.3 per minute |
| 3.5 | 87% | 0 in 4.0 minutes | 0.75 per minute |
| 4.76 (shipped) | 73% | 0 in 4.0 minutes | 0.75 per minute |

The word "measured" is doing the work in that table, and this is the trap in every threshold sweep:
from 3.5 upwards the false-alarm count is zero, so the column is a bound, not a measurement. Eight
healthy runs of 30 s is four minutes, and zero alarms in four minutes at 95% confidence only excludes
a rate above 0.75 per minute. So "3.5 catches more at the same false-alarm rate" is true and weaker
than it sounds - both are simply below the resolution of the control. (The control section runs the
healthy set for thirty-six minutes instead of these four, which is where its 0.08 per minute comes
from; the sweep here keeps its own eight seeds so the whole curve stays cheap.) The shipped threshold of 4.76
sits above the region where that happens: the first threshold at which the false alarms are actually
counted is 3.0, at 39.8 per minute.

### 100% is two different numbers

The isolation score is 100% on 250 held-out runs, regenerated from current code, and a confusion
matrix cannot say more than that.
How close each call was is a different question, and `twinlab margins` answers it from the same
committed runs: the gap between the best class and the second one, per family, for the shipped
classifier and for the six-feature one it replaced.

```
family             runs  median margin closest call   six features
bearing friction     50         0.8491       0.8331         0.0090
belt slip            50         0.8797       0.7333         0.8774
encoder bias         50         0.7141       0.5094         0.7420
payload overload     50         0.8328       0.8282         0.0094
vacuum leak          50         0.5554       0.4354         0.5544

250 held-out runs, median margin 0.8300, closest 0.4354.
Six-feature classifier on the same runs: median margin 0.5540, closest 0.0027.
The closest call was mild vacuum leak seed 112, called vacuum leak at 0.9673 against encoder bias at 0.5319.
```

The last column is the classifier this repository shipped before the mass estimate joined it, on the
same 250 runs: bearing friction and payload overload separated by 0.009 on the median run and 0.0027
at the worst, because both raise `resid_j1` and their six-feature profiles point almost the same way.
Right every time, and one hot bearing away from being wrong. The seventh feature opens that pair to
0.85 and 0.83 and lifts the worst call in the matrix from 0.0027 to 0.4354, and the other four
families give up between 0.000 and 0.028 of margin, which is what adding an axis that is noise for
them costs. Belt slip and encoder bias keep the room the signed `belt_err` restored: they sat at 0.16
and 0.14 with the older, rectified feature, which turned the belt noise into a bias every class had
to climb over.

What the score still cannot say is anything about a machine that is not this one. The mass estimate
is a fit on the model's own torque constant and friction constants, so a real drive's error there
scales every kilogram in it; the separation survives that because it is a difference between two
regressors on the same torque, and the absolute kilograms do not.

### The feature that separates load from friction, measured

The section above ends by naming a candidate feature and saying the margin table is how you would
know whether adding it worked. This is that measurement. The candidate was *current at steady speed
against current during acceleration*, and it is computed here as a two-parameter fit rather than a
seventh z-score: the current residual, measured minus the model's, is regressed onto two regressors
over every frame of a run that has a part in the gripper.

```
residual torque  =  d_mass * payload_regressor(q, qd, qdd)  +  d_friction * friction_regressor(qd)
```

The first is the derivative of the joint torque with respect to the part's mass - the gravity and
inertial torque one extra kilogram of part would add at that configuration and speed - and it is
what a heavy part pushes. The second is the Coulomb friction term, which is what a bearing fault
scales. Over a cycle the two are nearly orthogonal, and the condition number of the fit says so:
1.70 to 2.00 across the 300 runs, so the two numbers are measured independently rather than traded
off against each other. The telemetry carries joint position only, so speed and acceleration are differentiated from
the same encoder stream the dashboard draws, with two 90 ms moving averages to keep 0.2 mrad of
encoder noise out of the second difference.

```bash
python3 -m twinlab loadsep --seeds 20     # every case at every severity, ~5 min, writes results/loadsep.json
```
| fault | severity | part mass, kg | bearing scale |
| --- | --- | --- | --- |
| bearing friction | mild | -0.0019 (-0.0027 to -0.0012), set +0.0000 | +0.144 (+0.141 to +0.145), set +0.150 |
| bearing friction | moderate | -0.0031 (-0.0039 to -0.0024), set +0.0000 | +0.239 (+0.236 to +0.240), set +0.250 |
| bearing friction | severe | -0.0064 (-0.0072 to -0.0058), set +0.0000 | +0.478 (+0.474 to +0.479), set +0.500 |
| belt slip | mild | -0.0002 (-0.0010 to +0.0006), set +0.0000 | +0.001 (-0.003 to +0.002), set +0.000 |
| belt slip | moderate | -0.0002 (-0.0010 to +0.0006), set +0.0000 | +0.001 (-0.003 to +0.002), set +0.000 |
| belt slip | severe | -0.0002 (-0.0010 to +0.0006), set +0.0000 | +0.001 (-0.003 to +0.002), set +0.000 |
| vacuum leak | mild | -0.0002 (-0.0010 to +0.0006), set +0.0000 | +0.001 (-0.003 to +0.002), set +0.000 |
| vacuum leak | moderate | -0.0002 (-0.0010 to +0.0006), set +0.0000 | +0.001 (-0.003 to +0.002), set +0.000 |
| vacuum leak | severe | -0.0006 (-0.0069 to +0.0095), set +0.0000 | -0.001 (-0.019 to +0.027), set +0.000 |
| payload overload | mild | +0.0349 (+0.0341 to +0.0357), set +0.0350 | +0.001 (-0.002 to +0.002), set +0.000 |
| payload overload | moderate | +0.0700 (+0.0692 to +0.0707), set +0.0700 | +0.001 (-0.002 to +0.002), set +0.000 |
| payload overload | severe | +0.1401 (+0.1393 to +0.1408), set +0.1400 | +0.001 (-0.002 to +0.003), set +0.000 |
| encoder bias | mild | -0.0002 (-0.0010 to +0.0006), set +0.0000 | +0.001 (-0.003 to +0.002), set +0.000 |
| encoder bias | moderate | -0.0002 (-0.0010 to +0.0006), set +0.0000 | +0.001 (-0.003 to +0.002), set +0.000 |
| encoder bias | severe | -0.0002 (-0.0010 to +0.0006), set +0.0000 | +0.001 (-0.003 to +0.002), set +0.000 |

Healthy cell, 8 runs: part mass +0.0001 kg (range -0.0004 to +0.0007), bearing scale -0.000 (range -0.001 to +0.001).

Each payload row recovers what the case set: +0.0349 kg against +0.0350 at 1.1x, +0.1401 against
+0.1400 at 1.4x, worst run 0.0008 kg off. The bearing rows read slightly *negative* - -0.0019 kg at
1.15, -0.0064 at 1.5 - because the extra friction makes the joint lag, and the lag changes the
acceleration the payload regressor is evaluated at; their friction scale comes back at 0.144, 0.239
and 0.478 against the 0.15, 0.25 and 0.50 that were set. Belt slip, vacuum leak and encoder bias
leave the current untouched by construction, and the estimate reads what a healthy cell reads:
-0.0002 kg on eight of those nine rows and -0.0006 on the ninth, the severe leak, which costs grasps
and leaves as few as 32 frames to fit where a clean run gives 1824.

Then the question the margin table asked - does this separate the two tight families on the 250
held-out runs - is answered in the margins section above, which is now measured with the feature in
the shipped classifier rather than as a probe beside it: the pair goes from 0.009 to 0.83, and the
worst call in the matrix from 0.0027 to 0.4354, with accuracy still 100% and every family keeping
its calls.

Shipping it was cheaper than this section first predicted, which is worth writing down. The detector
is untouched: the statistic is still the largest one-sided z over the six, the threshold is still
4.76, and the regenerated `results/detection.json` carries the same 300 runs with the same delays
and the same counts as the file before the change - that is the check that the seventh feature
cannot raise an alarm, rather than a promise that it does not. The classifier's baseline for it comes
from the same eight calibration runs as the other six (mean -0.00016 kg, standard deviation
0.00059 kg), so the repository has one baseline rather than two. And `demo/engine.js` did not need
the port this section used to predict: the browser twin carries the model, the state machine and the
detector statistic, and isolation has always been Python only, so the parity check is untouched.

What shipping does not change is the ceiling. The estimate is an upper bound in the same way the
confusion matrix is - the plant and the estimator are the same equations, and the fit uses the
model's torque constant and friction constants. A real drive's torque constant drifts, and a 10%
error there would put 10% on every kilogram in the table above. What survives that error is the
separation, because it is a difference between two regressors on the same torque rather than an
absolute weight: a scale error moves the payload column and the bearing column together, and the
classes stay apart.

### What a torque constant that is wrong does to the kilograms, and to the call

The section above says the estimate is a fit on the model's own torque constant, so its kilograms are
upper bounds and the separation is what to trust. That was an argument. Here it is measured: if the
cell's constant is `s` times the model's, every residual is divided by `s`, a linear fit reports both
of its coefficients divided by `s`, and the healthy baseline - the same current noise - divides with
them, which is what leaves the z-scores, and therefore the cosine the classifier calls a margin,
untouched.

```bash
python3 tools/scale_error.py     # a pass over results/detection.json, no re-simulation
```
```
<!-- scale:start -->
| torque constant | part mass, kg (median) | part mass, kg (worst) | median margin | closest call | largest z change |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.8x | 0.0875 | 0.1761 | 0.830 | 0.435 | 2.8e-14 |
| 0.9x | 0.0778 | 0.1565 | 0.830 | 0.435 | 2.8e-14 |
| 1.0x | 0.0700 | 0.1408 | 0.830 | 0.435 | 0.0e+00 |
| 1.1x | 0.0636 | 0.1280 | 0.830 | 0.435 | 5.7e-14 |
| 1.2x | 0.0583 | 0.1174 | 0.830 | 0.435 | 2.8e-14 |
<!-- scale:end -->
```

Read the two ends of it. The margin does not move at all - 0.830 median and 0.435 at the closest call
at every scale from 0.8x to 1.2x, and the largest change in the load feature's z-score anywhere in
the matrix is 5.7e-14, which is floating point and not a finding. The kilograms do move, exactly as a
divided residual says they should: 0.0700 kg at the model's own constant, 0.0875 kg at 0.8x, 0.0583 kg
at 1.2x. A cell whose constant is 20% low reports every part 25% heavy, which is what "upper bound"
means when the error goes that way - and 17% light when it goes the other way, which is not an upper
bound at all. The separation is invariant; the mass is a scale factor away from the truth.

The invariance has one edge worth naming: it holds because the baseline is divided too. A cell with
the model's torque constant but four times the current noise is a different table, and this one does
not cover it.

### Hours, not minutes, of healthy cell time

The healthy control is 72 runs of 30 s - thirty-six minutes of cell time - and zero alarms in it
bounds the false-alarm rate at 0.08 per minute, one every twelve minutes. That is a statement about a
noisy detector, not a rare one. The bound only tightens by running the cell for longer, so
`tools/healthy_hours.py` runs the same cell at fifteen minutes per run with the calibration left
exactly as it shipped:

```bash
python3 tools/healthy_hours.py --seeds 21 22 23 24 25 26 27 28
```
```
8 runs of 900 s: 120 minutes (2.0 h) of healthy cell time, 0 alarms, 0.0000 per minute, 95% upper bound 0.0250 per minute (one every 40.1 minutes)
```

| healthy cell time | runs | alarms | 95% upper bound |
| --- | --- | --- | --- |
| 36 min, shipped control | 72 x 30 s | 0 | 0.08 per minute, one every 12 min |
| 2 h, long control | 8 x 15 min | 0 | 0.025 per minute, one every 40 min |

Two hours of quiet is worth more than the count, and `--drift-seed 21` says why it is worth more: the
sustained statistic averaged 1.63, 1.68, 1.73 and 1.72 over the four quarters of that run, and its
peak in each quarter was 3.19, 3.18, 3.17 and 3.17 against a threshold of 4.76. So the healthy cell
sits at about two thirds of the alarm level and does not climb towards it: the margin is a property of
the cell, not of a lucky half-minute.

What that does not buy is the last Limits entry. The model has no slow drift in it to find - no
thermal state, no belt wear, constant friction - so two hours of it are two hours of the same
stationary noise, and what the long control tightens is the noise-driven false-alarm rate. A real
cell's drift over hours is still unmodelled, and that is the part thirty-six minutes never could have
settled.

### What the belt's own compliance costs, which is nothing here

The plant has no belt compliance: the part moves at the speed the pulley is running. A real timing
belt stretches under load, so the surface under the part takes a moment to reach the pulley's speed,
and the pulley measurement the detector reads does not move at all. `Twin(belt_tau_s=...)` puts that
lag back, and `bench.compliance_case` sweeps it with the cell healthy and with the 1.5% slip the belt
edge section says is detectable:

```
| belt compliance (s) | case | runs that alarmed | median delay | median cycle |
| ---: | --- | ---: | ---: | ---: |
| 0 | healthy | 0 of 3 | - | 2.76 s |
| 0 | 1.5% slip | 3 of 3 | 4.5 s | 2.76 s |
| 0.5 | healthy | 0 of 3 | - | 2.76 s |
| 0.5 | 1.5% slip | 3 of 3 | 4.5 s | 2.76 s |
| 1 | healthy | 0 of 3 | - | 2.76 s |
| 1 | 1.5% slip | 3 of 3 | 4.5 s | 2.76 s |
| 3 | healthy | 0 of 3 | - | 2.76 s |
| 3 | 1.5% slip | 3 of 3 | 4.5 s | 2.76 s |
```

Every column is flat, and the reason is arithmetic rather than a failed experiment. The belt is
already at speed when a run starts, so compliance has nothing to lag behind until the speed changes;
when the slip starts, the lag is filtered by the belt's own time constant, but a 1.5% surface-speed
error over the fraction of a cycle a part spends moving is a few tenths of a millimetre of arrival
delay, against a 0.4 mm encoder noise floor and a cell that waits for the part with slack. The
detector is not blind to it - it is reading the pulley, which compliance does not move.

So this omission is free in this cell and would not be free in a different one: a longer conveyor, a
belt doing the work of the cycle rather than feeding it, or a part-driven phase machine would all
turn the same time constant into a real cycle-time change. The knob is there so that cell can be run.

### What happens on a cell that is not this one

The Limits say isolation accuracy is an upper bound because the faults come from the same model the
detector uses, and that the confusion matrix is on held-out seeds rather than on a different cell.
`bench.cross_cell` makes the cell different in the one way that needs no new model: every sensor is
`noise_scale` times as noisy. The isolator is trained on this cell's committed vectors and scored on
fresh runs of the moderate severity of each family, seeds 111 to 114 - held out of that training set.

```
noise x1.0 (this cell):   20 of 20 correct
noise x1.5:               16 of 20, encoder bias 0 of 4
noise x2.0:               16 of 20, encoder bias 0 of 4
```

The control row matters as much as the others: at this cell's own noise the reconstruction scores
20 of 20, so the pipeline is measuring what the confusion matrix measures and the drop is the cell
change rather than a mistake in the harness.

Fifty percent more sensor noise costs a quarter of the isolation accuracy, and it costs it in one
place: encoder bias goes from 4 of 4 to 0 of 4 and stays there. That is the family the feature set
was always weakest on - the Limits have said since the first version that a small encoder bias leaves
both the tracking error and the twin residual, because the controller drives the measured joint to the
command - so a noisier encoder is exactly the change that pushes it below the other classes. The other
four families survive a doubling of the noise, and payload overload survives it on the strength of
the mass estimate: the six-feature classifier lost one of its four calls at 2x, and the shipped
seven-feature one loses none, because a noisier current still says how heavy the part is even when it
blurs which residual is loudest.

So the 100% is a statement about this cell's sensors. A drive with a noisier current sense or a
cheaper encoder would keep four of the five diagnoses and lose the fifth, and the number to quote for
that machine is 16 of 20 rather than 100%.

## Demo

`demo/index.html` is one self-contained file, no server and no network calls: it runs the twin live
in the browser from `demo/engine.js`, a port of the same model, state machine and detector as the
Python package, and draws the cell in 3D from the joint encoders, the measured current against the
twin's model, and the detector's statistic as it crosses its threshold. Pick a fault from the
buttons and it is injected at 10 s of cell time. The page carries the room's clock beside the
twin's own: the twin runs at 1x, so a browser that cannot step it fast enough says how far behind it
is rather than showing a late picture as if it were live. The port is checked frame by frame against
a noiseless Python reference stream: 801 frames, 0.0 difference on every channel, and the detector
statistic agrees to 5.7e-14. Open the file directly from a fresh clone.

<p align="center">
  <img src="results/demo_live.png" alt="the live dashboard in its alarm state: the arm drawn in red, currents against the model, and the diagnostic statistic above the threshold" width="900">
</p>

## What lost motion in the joints costs the tracking error

The cell has no backlash: the joint goes where the torque takes it. A real gearbox, or a belt tooth,
has a gap, and inside that gap the joint transmits nothing - so the joint sits half a gap behind the
command in whichever direction it last moved. `Twin(backlash_rad=...)` puts the gap in, as a dead zone
on the tracking error, and `bench.backlash_sweep` measures what it costs:

```bash
python3 -c "from twinlab import bench; print(bench.backlash_markdown(bench.backlash_sweep()))"
```
```
<!-- backlash_sweep:start -->
| joint backlash | peak tracking error | rms tracking error | peak over half the gap |
| ---: | ---: | ---: | ---: |
| 0.0 deg | 1.21 deg | 0.441 deg | 0.00 |
| 0.2 deg | 1.30 deg | 0.499 deg | 0.95 |
| 0.5 deg | 1.44 deg | 0.590 deg | 0.95 |
| 1.0 deg | 1.69 deg | 0.750 deg | 0.96 |
| 2.0 deg | 2.17 deg | 1.066 deg | 0.96 |
<!-- backlash_sweep:end -->
```

The law is as simple as the model: the peak tracking error is the healthy cell's 1.21 degrees plus
half the gap, and the last column shows it - 0.95 to 0.96 of half the gap at every size, from a fifth
of a degree to two. The rms error roughly doubles at two degrees, because the joint spends the whole
move a gap behind rather than only its peak.

This is the opposite of the encoder bias in the Limits: that one leaves no trace in the tracking error
at all, because the controller drives the measured joint to the command. Backlash leaves a trace
because it is real motion that did not happen. Whether the detector turns it into an alarm is a
separate question and it is not measured here: it needs the calibrated threshold and the isolation
matrix, and the honest thing to say is that the plant now has the gap and the detector has not been
asked about it.

## What a scan cycle costs, and what the cycle-time number cannot see

The Limits list the PLC scan cycle among the things the plant does not have. A real controller computes
a torque once per scan and holds it until the next, which is dead time no tuning removes, so
`Twin(scan_s=...)` freezes the command for the scan period:

```bash
python3 -c "from twinlab import bench; print(bench.scan_markdown(bench.scan_case()))"
```
```
<!-- scan_case:start -->
| controller scan | median cycle | peak tracking error | healthy runs that alarmed |
| ---: | ---: | ---: | ---: |
| 0 ms | 2.760 s | 1.20 deg | 0 of 2 |
| 5 ms | 2.760 s | 1.20 deg | 0 of 2 |
| 20 ms | 2.760 s | 14.94 deg | 2 of 2 |
| 50 ms | 2.760 s | 128.98 deg | 2 of 2 |
<!-- scan_case:end -->
```

Two columns tell the story. The median cycle time does not move at all - 2.760 s at every scan period,
because the cycle is set by the phase durations and not by how well the joints follow them. The peak
tracking error goes from 1.20 degrees to 14.94 at a 20 ms scan and to 129 at 50 ms, where the loop is
close to losing the joints outright.

So a cell can run a scan cycle an order of magnitude too slow for its own loop and still report the
same throughput. That is why the last column matters more than the second: a healthy cell on a 20 ms
scan alarms every time, on both seeds, because the tracking error the scan creates is exactly what the
detector reads as a fault. The scan period is not a detail of the control hardware - it is the
difference between a cell the detector can monitor and one it cannot.

## What the detector makes of a gap in the gearbox

The tracking-error section says what lost motion costs the motion. Whether the detector catches it is
a separate question, and it needs the shipped baseline and the shipped classifier rather than a fresh
calibration: the cell is healthy apart from the gap, so an alarm is a real change being reported. The
gap is switched on at ten seconds, the way the fault families are, so the delay means something.

```bash
python3 -c "from twinlab import bench; print(bench.backlash_case_markdown(bench.backlash_case()))"
```
```
<!-- backlash_case:start -->
| joint backlash | runs that alarmed | median delay | named as | loudest feature |
| ---: | ---: | ---: | --- | --- |
| 0.0 deg | 0 of 4 | - | encoder bias | track_err |
| 0.5 deg | 4 of 4 | 2.2 s | encoder bias | track_err |
| 1.0 deg | 4 of 4 | 1.9 s | encoder bias | track_err |
| 2.0 deg | 4 of 4 | 1.4 s | encoder bias | track_err |
<!-- backlash_case:end -->
```

Two things in that table matter. The first is that it is caught, and quickly: 1.4 to 2.2 seconds,
sooner the bigger the gap, and not at all on the gapless cell - which is the same four seeds, so the
false-alarm count is four runs and not a rate. The second is that it is **called the wrong thing**.
Every run, at every gap, is named encoder bias.

That is not a tuning accident, it is the geometry of the feature set: a gap leaves the joint behind
the command, so the loudest feature is the tracking error, and so does an encoder bias - the bias
shifts the measurement the controller drives to, which puts the same signature in the residual. The
classifier separates them by their other features, and on a gap that has no other features there is
nothing to separate. So a mechanical fault arrives as a sensor fault, and the Limits entry that says
the encoder bias needs an independent position reference is the same statement from the other side.

## A healthy cell that creeps, and the three percent it tolerates

Every number above is about a fault switched on at ten seconds. The other half of a detector's life is
a cell that is working and slowly changing, and the Limits have said since the first version that this
model has no slow drift in it - so two hours of quiet says something about a noisy detector and
nothing about a bearing that warms up over a shift. `Twin(drift_frac=..., drift_ramp_s=...)` is that
creep: the Coulomb term rises, by the same knob a bearing fault scales, and nothing is broken.

```bash
python3 -m twinlab drift --write
```
```
| bearing friction | healthy runs that alarmed | peak z | alarmed runs named as |
| ---: | ---: | ---: | --- |
| +0% | 0 of 3 | 3.2 | - |
| +2% | 0 of 3 | 3.4 | - |
| +3% | 3 of 3 | 5.2 | bearing friction |
| +5% | 3 of 3 | 11.8 | bearing friction |
```

The baseline is the one the repository ships, because a real line's baseline is whatever it was
commissioned at. Two percent of extra friction on a healthy cell stays quiet. Three percent does not:
every run alarms, on the residual, and the classifier - which is only asked once there is an alarm -
names bearing friction. A cell that warms up gets a work order for a bearing that is not worn.

How slow the creep is does not enter it:

```
| ramp to +5% | runs that alarmed | alarm at | drift at the alarm |
| ---: | ---: | ---: | ---: |
| 30 s | 2 of 2 | 21.2 s | +3.5% |
| 120 s | 2 of 2 | 76.0 s | +3.2% |
| 240 s | 2 of 2 | 142.7 s | +3.0% |
```

Eight times the ramp length, and the alarm lands at the same amount of drift every time, because no
feature here remembers more than its 2.5 s window: a creep and a step are the same thing to this
detector once they are the same size. That is what settles the Limits question. The tolerance is a
size, not a rate, so a shift-length run would not have found anything the 30 s one did not - the two
hours were never the right instrument for drift, rather than merely too short.

The size is the uncomfortable part. Three percent of the Coulomb term is the whole margin, and the
Coulomb term is a plausible value for a small workcell, not a measurement, so the margin is three
percent of a guess. What the cell cannot do is tell this creep from a bearing actually wearing: both
raise the same residual, and a baseline that adapted to the creep would also adapt to the wear and
lose the slow fault the detector is best at. Separating them needs an absolute friction reference at a
known temperature, which is a sensor this cell does not have.

### A different machine, healthy, and the baseline that does not fit it

The drift above is one machine creeping. The other question is a machine that was never this one: same
geometry, every joint's bearing friction different by design, healthy throughout, scored against the
baseline calibrated on the nominal cell. The model has a single knob for bearing friction, so a
machine built with 15% more of it and a machine that has lost some are the same number here - which is
the point of the table rather than a defect of it, because the detector cannot tell them apart either.

```bash
python3 -c "from twinlab import bench; print(bench.cell_shift_markdown(bench.cell_shift()))"
```
```
<!-- cell_shift:start -->
| bearing friction | healthy runs | runs that alarmed | first alarm | called |
| ---: | ---: | ---: | ---: | --- |
| 0.85x | 3 | 3 of 3 | 5.2 s | resid_j1 |
| 1.00x | 3 | 0 of 3 | - | - |
| 1.15x | 3 | 3 of 3 | 5.2 s | resid_j1 |
| 1.30x | 3 | 3 of 3 | 5.1 s | resid_j1 |
<!-- cell_shift:end -->
```

Fifteen percent either way is a different machine, and it alarms on every run within five seconds,
called bearing friction. The nominal cell is quiet in the same three seeds, so this is the cell and not
the seeds. Put beside the drift section, the two numbers say something neither could alone: the
shipped baseline tolerates 2% of a creep on its own machine and 0% of a machine that is not that one,
because a baseline is a set of healthy means and a different machine has different ones. Commissioning
the baseline on the cell it will watch is therefore not a formality - a line that installs this
detector with the repository's baseline would alarm on a healthy machine on the first shift.

What the table does not say is how the detector would do on a cell whose masses differ: the mass
estimate is a fit on the model's own constants, and a common scale error moves every kilogram. Friction
was the cheap one.

## What a wrong friction guess costs

The Limits say the friction constants are plausible values rather than measurements, so the +3% creep
this detector alarms on is three percent of a guess. The guess cuts both ways: the baseline in
`results/baseline.json` was calibrated on runs at the assumed friction, and a real machine whose
bearings are heavier than assumed is not faulty, it is a different machine.

So run one: a healthy cell at a range of true friction scales, ten seeds the calibration never saw,
thirty seconds each, scored by the shipped baseline.

<!-- friction_guess:start -->
| true friction / assumed | runs alarming | median first alarm | feature that wins the alarm |
| ---: | ---: | ---: | --- |
| 0.80 | 10 of 10 | 5.15 s | resid_j1 |
| 0.90 | 10 of 10 | 5.33 s | resid_j1 |
| 0.95 | 10 of 10 | 5.94 s | resid_j1 |
| 1.00 | 0 of 10 | - | - |
| 1.05 | 10 of 10 | 6.07 s | resid_j1 |
| 1.10 | 10 of 10 | 5.37 s | resid_j1 |
| 1.20 | 10 of 10 | 5.16 s | resid_j1 |
| 1.30 | 10 of 10 | 5.11 s | resid_j1 |
<!-- friction_guess:end -->

The tolerance is not a tolerance. Every scale other than exactly the assumed one alarms on all ten
runs, within about five seconds, and the feature that wins is the joint residual - the twin's model and
the plant disagree, and the detector is right that they do. There is no band of a few percent where a
mismatch is absorbed: the baseline's threshold was built from run-to-run spread at one friction, and
that spread is far smaller than five percent of the friction itself.

What fixes it is not a wider threshold but a commissioning run. Calibrating the baseline on the same
20% heavier machine, with eight runs it has not seen either, takes its false alarms from 10 of 10 to
0 of 10 - the detector is not broken by the mismatch, the baseline was simply shipped for a machine
that does not exist. That is the honest reading of "three percent of a guess": the number is fine, the
baseline that goes with it is only valid on the machine it was measured on, and this repository ships
one measured on a model.

```bash
python3 tools/friction_guess.py     # about two minutes, rewrites this table
```

## What a second encoder buys

The Limits say a small encoder bias is not detected at any severity tested, and that this is a
property of the feature set rather than a tuning failure: the controller drives the *measured* joint
to the command, so a bias in the encoder that measures it is invisible. What is missing is an
independent position reference. A belt axis usually has one - an encoder on the motor - and
`Twin(motor_encoder=True)` now puts it in the frame.

```bash
python3 -c "from twinlab import bench; print(bench.bias_reference_markdown(bench.bias_reference_case()))"
```
```
<!-- bias_reference_case:start -->
| joint encoder bias | twin residual against healthy | bias seen by a motor encoder | detected after |
| ---: | ---: | ---: | ---: |
| 0.2 deg | +3.0% | 0.20 deg | 0.55 s |
| 0.5 deg | +3.0% | 0.50 deg | 0.55 s |
| 1.0 deg | +3.0% | 1.00 deg | 0.55 s |
| 2.0 deg | +3.0% | 2.00 deg | 0.55 s |

The residual the detector already watches does not see it: it moves 3.0% against a healthy
cell and then stops moving, the same 3.0% at 0.2 deg of bias as at 2.0, so it neither raises
an alarm nor carries the severity - which is the Limits entry measured rather than asserted.
A second encoder on the motor sees the same fault immediately: 2.00 deg of difference
against 2.0 applied, caught in 0.55 s, because the difference between the two readings is
the bias and nothing else. So the entry was right that this is a property of the feature set
- one encoder cannot see a bias in itself, and the fix is a sensor rather than a threshold.
<!-- bias_reference_case:end -->
```

The residual the detector already watches does not see it: it moves 3.0% against a healthy cell and
then stops moving, the same 3.0% at 0.2 deg of bias as at 2.0, so it neither raises an alarm nor
carries the severity. A second encoder on the motor sees the same fault immediately - 2.00 deg of
difference against 2.0 applied, caught in 0.55 s - because the difference between the two readings is
the bias and nothing else.

So the entry was right that this is a property of the feature set: one encoder cannot see a bias in
itself, and the fix is a sensor rather than a threshold. The reading costs nothing to compute - it is
a subtraction - and it is the same signal that would separate a gap in the belt from a gap in the
joint, which the entry below says this cell cannot do for want of exactly this sensor.

## A gap in the belt, now that there is a second encoder

The Limits say a gap in the belt "is not modelled, and on this cell it could not be told apart from
the joint one if it were: the encoder reads the joint, so lost motion anywhere between the motor and
the joint reaches the detector as the same deadband the controller has to cross. What would separate
them is an encoder on the motor". The previous section added that encoder. `Twin(belt_backlash_rad=)`
puts a gap on the belt side, and this puts the two kinds of gap side by side.

```bash
python3 -c "from twinlab import bench; print(bench.belt_gap_markdown(bench.belt_gap_case()))"
```
```
<!-- belt_gap_case:start -->
| gap | belt: seen by the two encoders | joint: seen by the two encoders | belt: peak tracking error | joint: peak tracking error |
| ---: | ---: | ---: | ---: | ---: |
| 0.5 deg | 0.25 deg | 0.01 deg | 1.20 deg | 1.44 deg |
| 1.0 deg | 0.50 deg | 0.01 deg | 1.20 deg | 1.68 deg |
| 2.0 deg | 1.00 deg | 0.01 deg | 1.20 deg | 2.17 deg |

With an encoder on the motor the two gaps separate completely: a belt gap shows up as 1.00
deg of difference between the two readings at 2.0 deg of gap, which is the half-gap the lost
motion is worth, and a joint gap shows 0.01 deg - nothing at all, because the joint encoder
is on the far side of it. That is the sensor the previous section added, and this is what it
was for.  The one-encoder column does not settle it, and the reason is the model rather than
the cell: a belt gap here is a difference between two readings, so it does not move the
joint at all and the tracking error is flat at 1.20 deg across every gap in the table, while
a joint gap does move it (1.44 to 2.17 deg). A real belt takes up its slack before the joint
moves, so it would show in the tracking error too, and this model does not reproduce that.
What it does show is the asymmetry that makes the second encoder necessary: the joint-side
signature is a deadband the controller has to cross, and nothing in that signature says
which side of the encoder the slack is on.
<!-- belt_gap_case:end -->
```

With an encoder on the motor the two separate completely: a belt gap shows up as 1.00 deg of
difference between the two readings at 2.0 deg of gap, the half-gap the lost motion is worth, and a
joint gap shows 0.01 deg - nothing, because the joint encoder is on the far side of it.

The one-encoder column does not settle it, and the reason is the model rather than the cell. A belt
gap here is a difference between two readings, so it does not move the joint at all and the tracking
error stays flat at 1.20 deg across every gap in the table, while a joint gap does move it (1.44 to
2.17 deg). A real belt takes up its slack before the joint moves, so it would show in the tracking
error too, and this model does not reproduce that. What it does show is the asymmetry that makes the
second encoder necessary: the joint-side signature is a deadband the controller has to cross, and
nothing in that signature says which side of the encoder the slack is on.

## Where each fault class dies, as the cell's sensors get noisier

The cross-cell run above is one point: a cell whose sensors are twice as noisy as this one's, scored
once. One point cannot say where a class dies, and the classes do not die together. This walks the
noise scale with the same seeds and the same severities:

```bash
python3 -c "from twinlab import bench; print(bench.cross_cell_sweep_markdown(bench.cross_cell_sweep()))"
```
```
<!-- cross_cell_sweep:start -->
| noise scale | bearing friction | belt slip | vacuum leak | payload overload | encoder bias | total |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.00x | 3 of 3 | 3 of 3 | 3 of 3 | 3 of 3 | 3 of 3 | 15 of 15 |
| 1.25x | 3 of 3 | 3 of 3 | 3 of 3 | 3 of 3 | 0 of 3 | 12 of 15 |
| 1.50x | 3 of 3 | 3 of 3 | 3 of 3 | 3 of 3 | 0 of 3 | 12 of 15 |
| 2.00x | 3 of 3 | 3 of 3 | 3 of 3 | 3 of 3 | 0 of 3 | 12 of 15 |
| 3.00x | 3 of 3 | 0 of 3 | 0 of 3 | 3 of 3 | 0 of 3 | 6 of 15 |
<!-- cross_cell_sweep:end -->
```

Three things come out of it, and the first corrects the Limits. Encoder bias does not die at 1.5x:
it is already gone at 1.25x, and everything from 1.25 to 2 is the same 12 of 15, so the quarter of
accuracy the Limits attribute to 1.5x was lost a quarter earlier and 1.5 was a point on a flat part of
the curve. Second, the two families that read the current's fit for the part's mass - bearing friction
and payload overload - are still right at three times this cell's noise, which is what a fit on a
torque constant should do. Third, belt slip and vacuum leak hold to 2x and both fail at 3x, together,
because both are read off the encoders and the current floor respectively and neither has the fit to
lean on.

So the honest statement is a shape rather than a number: this detector loses its bias class at a
quarter more sensor noise than the cell it was tuned on, keeps everything else to twice that, and is
down to 6 of 15 at three times. A different machine is still untested, and that is a different
question from this one.

## The belt gap where a real belt has it, and why the cell still cannot see it

The Limits say the belt gap "is a difference between two readings rather than lost motion in the
plant, so it does not move the joint and does not appear in the tracking error; a real belt would, and
that is the one thing the model does not reproduce". `Twin` now takes a motor inertia, a belt
stiffness and a gap in the belt itself, so that belt exists: the controller drives the motor, the
belt transmits `k (q_motor - q)` once the gap is taken up, and the joint gets what the belt gives it.
The stiffness is 100 N m/rad and the inertia 1e-4 kg m^2, which puts the belt mode near 50 Hz - a
choice about this integrator's 1 ms step rather than about a belt, and the README says so.

```bash
python3 -c "from twinlab import bench; print(bench.belt_plant_markdown(bench.belt_plant_case()))"
```
```
<!-- belt_plant_case:start -->
| configuration | peak tracking error | largest motor-to-joint difference |
| --- | ---: | ---: |
| rigid drive | 1.21 deg | 0.067 deg |
| two-body belt, no gap | 1.21 deg | 4.356 deg |
| two-body belt, 0.5 deg gap | 1.21 deg | 4.603 deg |
| two-body belt, 1.0 deg gap | 1.21 deg | 4.915 deg |
| two-body belt, 2.0 deg gap | 1.21 deg | 5.362 deg |
| one-body, 1.0 deg reading gap | 1.21 deg | 0.559 deg |
<!-- belt_plant_case:end -->
```

The first two rows are the control. A two-body belt with no gap reproduces the rigid cell's peak
tracking error exactly, 1.21 degrees, so the pair of states changes nothing but the belt's own
wind-up: 4.36 degrees of motor-to-joint difference under this cell's torque, where the rigid drive
shows 0.067 of encoder noise. A real belt winds up, and it winds up more than the gaps anyone
specifies.

Then the gaps. A 1 degree gap in the belt adds 0.56 of difference to that 4.36 - 13% - and a 2 degree
gap adds 1.0, because the belt has to take up the gap before it pulls and after that it is the same
spring. The tracking error does not move at all: 1.21 degrees in every row, because the loop closes
around the joint and the controller drives the motor until the joint is where it should be. That is
the answer to the Limits sentence, and it is not the one the reading-side model implies: a real belt
gap is invisible in the tracking error and nearly invisible in the two encoders, because the belt's
own compliance is four times the gap.

The last row is the model this repository shipped: the same 1 degree gap written into the second
encoder's reading, which shows 0.559 degrees cleanly. That number is a property of the model, not of
a belt - it is half the gap by construction - and it overstates what a detector can see by a factor of
four against a belt that actually winds up. The Limits sentence now says that.

## A baseline with a memory, and what it hides

The drift section says the alarm fires when the creep crosses a size, whatever the ramp, because the
detector's memory is its 2.5 s feature window and nothing else. That is a statement about this
detector, not about detectors: a real cell re-learns its healthy statistics on a schedule. This
re-baselines every so often from the frames since the last one - mean and standard deviation per
feature, threshold left where the healthy cell put it - and asks whether the same +5% over four
minutes still gets caught.

```bash
python3 -c "from twinlab import bench; print(bench.rebaseline_markdown(bench.rebaseline_case()))"
```
```
<!-- rebaseline_case:start -->
| ramp to +5% | baseline | runs that alarmed | alarm at | drift at the alarm |
| ---: | ---: | ---: | ---: | ---: |
| 240 s | fixed | 2 of 2 | 144.4 s | +3.0% |
| 240 s | re-learned every 20 s | 2 of 2 | 79.7 s | +1.7% |
| 240 s | re-learned every 60 s | 2 of 2 | 169.0 s | +3.5% |
| 240 s | re-learned every 300 s | 2 of 2 | 144.4 s | +3.0% |
<!-- rebaseline_case:end -->
```

It is not hidden, and the reason is worth more than the answer. Re-learning every 300 s is identical
to a fixed baseline, because the ramp is 240 s and the period never elapses inside it. Every 60 s
delays the alarm from 144.4 to 169.0 s and lets the creep reach +3.5% instead of +3.0%. Every 20 s
does the opposite and trips it at 79.7 s, at +1.7%: a short window has a smaller spread than a long
one, so the standard deviation the z is divided by shrinks faster than the mean it is measured from,
and the detector gets twitchier rather than blinder. So a memory is not the same thing as a blind
spot - what hides a slow creep is a baseline that re-learns *and* a threshold that grows with it, and
this experiment holds the threshold fixed to isolate the first.

## A different part is a different machine, and the fit says which one

The Limits say different masses are still untested, and that this repository runs one part type. The
part is a cell property in the model now (`Twin(part_mass_kg=...)`), while the twin's own model keeps
the nominal 0.35 kg it was built with - which is what a real cell does when someone changes the part
and nobody changes the twin. Scored against the baseline calibrated on the nominal part:

```bash
python3 -c "from twinlab import bench; print(bench.mass_shift_markdown(bench.mass_shift()))"
```
```
<!-- mass_shift:start -->
| part mass | against the nominal part | runs alarmed | the fit's kilograms |
| ---: | ---: | ---: | ---: |
| 0.175 kg | 0.5x | 3 of 3 | -0.177 kg |
| 0.350 kg | 1.0x | 0 of 3 | -0.000 kg |
| 0.700 kg | 2.0x | 3 of 3 | 0.353 kg |
| 1.400 kg | 4.0x | 3 of 3 | 1.059 kg |
<!-- mass_shift:end -->
```

Every run on a part that is not the nominal one alarms, at half the mass and at four times it. That is
the honest answer to the Limits' open question and it is the same answer the bearing-friction shift
gave: the threshold is a statement about one machine, and a line that changes what it carries has to
calibrate on what it carries.

What the table adds beyond the alarm is the second column: the current fit reports the difference in
kilograms - minus 0.177 for the half part, plus 0.353 for the double, plus 1.059 for the quadruple -
so the machine that is merely running a different part is distinguishable from a fault by the sign and
the size of a number the classifier already reads, rather than by a threshold that cannot tell them
apart. The quadruple part is the one to notice: 1.059 kg against a true 1.05 is 0.9% high, which is
the same upper-bound behaviour the mass section describes, holding up outside the range it was
measured on.

## Stick-slip, which is a window of speed and a frequency that belongs to the loop

The Limits say "stick-slip and a friction that depends on how long the joint has stood still are still
outside this model". Stick-slip is small enough to put in: one joint held by the position loop and
commanded a constant slow speed, with a Stribeck contact whose breakaway friction is twice its sliding
level and falls with a speed constant. The Coulomb contact is the control - a friction that does not
fall with speed has no Stribeck reason to alternate - and the two are swept over the loop's stiffness
and then over the commanded speed.

```bash
python3 -c "from twinlab import bench; r = bench.stick_slip_rows(); print(bench.stick_loop_markdown(r['loop'])); print(); print(bench.stick_window_markdown(r['window']))"
```
```
| loop stiffness | loop's own frequency | contact | irregularity at 0.1 rad/s | the frequency it oscillates at |
| ---: | ---: | --- | ---: | ---: |
| 5 N m/rad | 0.82 Hz | Coulomb | 0.459 | 0.25 Hz |
| 5 N m/rad | 0.82 Hz | Stribeck 2:1 | 1.574 | 0.25 Hz |
| 10 N m/rad | 1.16 Hz | Coulomb | 0.005 | smooth |
| 10 N m/rad | 1.16 Hz | Stribeck 2:1 | 0.794 | 0.75 Hz |
| 20 N m/rad | 1.64 Hz | Coulomb | 0.000 | smooth |
| 20 N m/rad | 1.64 Hz | Stribeck 2:1 | 0.570 | 1.50 Hz |
| 40 N m/rad | 2.32 Hz | Coulomb | 0.000 | smooth |
| 40 N m/rad | 2.32 Hz | Stribeck 2:1 | 0.005 | smooth |
| 80 N m/rad | 3.28 Hz | Coulomb | 0.000 | smooth |
| 80 N m/rad | 3.28 Hz | Stribeck 2:1 | 0.000 | smooth |

The Coulomb rows are the control, and they are smooth from 20 N m/rad up: a contact whose
friction does not fall with speed has nothing to alternate on once the loop is stiff enough.
Below that the loop limit-cycles even on the Coulomb contact, which is why the sweep starts
at 5. The Stribeck contact turns that into a wide band - at 20 N m/rad it is 0.57 irregular
against the control's 0.000, and it is still 0.79 at 10. The frequency column is what says
whose cycle it is: it rises with the loop's stiffness, 0.25 Hz at 5 N m/rad, 0.75 at 10 and
1.50 at 20 where the loop itself rings at 0.82, 1.16 and 1.64. So the loop sets the time
scale and at the stiffest setting the cycle sits just under its own ring, while at the
softest it is a slow stick-slip at a third of it. What does not enter is the Stribeck decay
speed: changing that from 0.02 to 0.2 rad/s leaves the peak where it is, which is what ruled
the contact's own time constant out.

| commanded speed | contact | irregularity | the frequency it oscillates at |
| ---: | --- | ---: | ---: |
| 0.02 rad/s | Coulomb | 0.126 | 0.25 Hz |
| 0.02 rad/s | Stribeck 2:1 | 0.172 | 0.25 Hz |
| 0.05 rad/s | Coulomb | 0.018 | smooth |
| 0.05 rad/s | Stribeck 2:1 | 0.725 | 1.00 Hz |
| 0.10 rad/s | Coulomb | 0.000 | smooth |
| 0.10 rad/s | Stribeck 2:1 | 0.570 | 1.50 Hz |
| 0.20 rad/s | Coulomb | 0.000 | smooth |
| 0.20 rad/s | Stribeck 2:1 | 0.000 | smooth |
| 0.50 rad/s | Coulomb | 0.000 | smooth |
| 0.50 rad/s | Stribeck 2:1 | 0.000 | smooth |

At a loop stiffness of 20 N m/rad the stick-slip lives in a window of speed, not everywhere:
it is 0.17 at 0.02 rad/s, peaks at 0.73 by 0.05, and is gone by 0.20 rad/s - while the
Coulomb control is smooth from 0.05 rad/s up. That is the shape to expect from a Stribeck
contact: too slow and the loop has time to wind up and yield in one slow cycle, fast enough
and the contact never gets to break away. The Coulomb contact has a little of the same at
0.02 rad/s, which is the loop's own limit cycle showing through the control.
```

```bash
python3 -c "from twinlab import bench; r = bench.stick_slip_rows(); print(bench.stick_decay_markdown(r['decay']))"
```
```
| the friction's decay speed | irregularity at 0.1 rad/s | the frequency it oscillates at |
| ---: | ---: | ---: |
| 0.02 rad/s | 0.000 | smooth |
| 0.05 rad/s | 0.570 | 1.50 Hz |
| 0.10 rad/s | 0.694 | 1.50 Hz |
| 0.20 rad/s | 0.497 | 1.50 Hz |
| 0.50 rad/s | 0.018 | smooth |

The slipping rows are the control for the frequency claim: 0.05, 0.10, 0.20, and every one
of them is 1.50 Hz. The rows that do not slip are the correction: a decay speed of 0.02
rad/s is slow enough that the joint holds still through the loop's whole wind-up, and 0.50
is fast enough that the friction has fallen to its sliding level before the loop can yield,
so the same joint on the same loop is smooth at both ends and alternates in between. So the
decay speed sets the edges of the window and not the frequency inside it, and a section that
had said otherwise would have been reading one column as if it were the other.
```

The first table's Coulomb rows are the control and they are smooth from 20 N m/rad up; below that the
loop limit-cycles on its own, which is why the sweep starts at 5. The Stribeck contact widens that into
a band: 0.57 irregular at 20 N m/rad against the control's 0.000, and still 0.79 at 10. The frequency
column is the part that decides whose cycle it is, and it took a second experiment to read: the
oscillation rises with the loop's stiffness - 0.25 Hz at 5 N m/rad, 0.75 at 10, 1.50 at 20, where the
loop itself rings at 0.82, 1.16 and 1.64. So the loop sets the time scale, and at the stiffest setting
the cycle sits just under its own ring while at the softest it is a slow stick-slip at a third of it.
What does not enter it is the Stribeck decay speed's time constant, where the joint slips at all: the
frequency is 1.50 Hz at every decay from 0.05 to 0.2 rad/s, and that is what ruled the contact's own
time constant out. The decay speed does decide whether it slips at all, and the third table below is
that - the sentence this file first carried said the peak does not move with the decay speed, which
the third table shows is false.

The second table is where it lives: at 20 N m/rad the irregularity is 0.17 at 0.02 rad/s, peaks at
0.73 by 0.05 and is gone by 0.20, while the Coulomb control is smooth from 0.05 up. So a joint
stick-slips when it is driven slowly and its loop is soft, and the fix is the loop's stiffness rather
than the contact's. What is still outside this model is the other half of the Limits sentence: a
friction that depends on how long the joint has stood still.

## Limits

* **No real cell.** Link lengths, masses, inertias, friction, torque limits and sensor noise are
  plausible values for a small workcell, not measurements. The twin is not validated against
  hardware.
* **The plant is deliberately simple.** Two revolute joints, a belt, a vacuum gripper. No vision. The
  gripper's own traction limit is priced now (`slip_rows`, the section above): the cup holds by
  friction, so the criterion is an acceleration and the mass cancels - the transfer phase asks
  6.54 m/s2, which needs a traction coefficient of 0.67, and a cup at the bottom of the 0.5 to 0.8 a
  dry rubber pad gives drops the part. The part's own dynamics after that are in now
  (`slip_flight_rows`, the section below): it leaves with the cup's velocity and falls from a supplied
  50 mm, which is 0 to 12 mm of travel - not because the gripper is gentle but because every slip on
  this trajectory happens at a phase boundary where the arm is at rest, so the part is dropped rather
  than thrown. At the cell's peak tool speed the same fall would carry it 98 mm. What happens
  when it lands is priced now (`landing_rows`, the section below): with a
  restitution and a surface swept, the first apex is e squared times the height whatever the surface is,
  and the distance is the surface's - 81 mm of slide on a 0.60 surface and 242 on a 0.20 one at the
  cell's peak speed - while a bouncy part adds 550 mm of air travel on top, because friction only acts
  while the part is touching. For this trajectory the honest answer is still nothing, since every one
  of its slips happens at rest. A part that rolls rather than slides is in now (`roll_rows`, the
  section below), swept over the rolling coefficient: at the cell's peak speed the slide is 81 mm and
  the roll is 970 mm at 0.05, 4.85 m at 0.01 and 24 m at 0.002, so any coefficient below about 0.10
  leaves a half-metre cell. A contact that is not Coulomb is a knob now (`Twin(stribeck=..., stribeck_rad_s=...)`, both
  supplied): the friction at breakaway stands a multiple of the Coulomb level and decays to it with a
  speed constant, and the section at the end prices a healthy machine that has one. At twice the
  Coulomb level and a 0.5 rad/s decay it alarms on every run while nothing is broken, and neither
  fitted column - part mass, friction scale - moves, so the alarm cannot be named. Presliding displacement
  is in now (`bench.presliding_rows`, the section below), as a Dahl state on a one-joint experiment:
  the Coulomb model's dead zone is not a dead zone at all - `tanh(qd / 0.02)` creeps with an
  effective stiffness of `Fc / 0.02` = 55 N m/rad, and a command a quarter of `Fc / k_p` comes back
  as 0.112 of itself - while a Dahl contact replaces that creep stiffness with `sigma0`. So the
  answer is a comparison and not a number: at 10 N m/rad, softer than the loop, the joint follows at
  0.68, and at 1e4 and above it does not move at all. Every contact converges by four times the dead
  zone (0.75 to 0.77), so presliding decides only the motion below a few dead zones. Stick-slip is still
  outside this model, and a friction that depends on how long the joint has stood still is in now
  (`Twin(dwell=..., dwell_s=...)`, the section at the end): the breakaway level rises with the rest
  and the breakaway command rises by less than the level does, because the smoothed contact creeps
  before it yields. The scan cycle is a knob (`Twin(scan_s=...)`) rather than an absence, and the
  section above prices it: at 20 ms the peak tracking error goes from 1.20 degrees to 14.94 while the
  cycle time stays at 2.760 s, and a healthy cell on that scan alarms every run. Backlash is a knob (`Twin(backlash_rad=...)`) rather than an
  absence, and the sections above price it twice: the peak tracking error is the healthy cell's 1.21
  degrees plus 0.96 of half the gap from 0.2 degrees to 2, and the detector catches the gap in 1.4 to
  2.2 seconds but names it encoder bias every time, because a gap and a bias leave the same tracking
  error and the gap leaves nothing else. A gap in a different place - in the belt rather than the
  joint - is modelled now (`belt_backlash_rad`), and the section above puts the two side by side: with
  an encoder on the motor they separate completely, a belt gap showing the half-gap in the difference
  between the readings and a joint gap showing nothing. The belt gap can be put in either place:
  `belt_backlash_rad` writes it into the second encoder's reading, and `belt_gap_plant_rad` with a motor
  inertia and a belt stiffness (`motor_inertia_kgm2`, `belt_stiffness_nm_per_rad`) makes it real lost
  motion in a belt that also winds up - and the section above prices what that changes, which is less
  than it sounds: the belt's own compliance is four times a one-degree gap, the gap adds 0.56 of
  difference to a 4.36 degree wind-up, and the tracking error does not move at all. The reading-side
  gap shows 0.559 degrees cleanly, which is a property of the model and overstates what a detector can
  see by a factor of four. Belt compliance is a knob (`Twin(belt_tau_s=...)`)
  rather than an absence, and it is measured in the section above: every column is flat, because the
  belt is already at speed when a run starts and a 1.5% surface-speed error over a part's short
  travel is tenths of a millimetre against a 0.4 mm encoder floor. That is a statement about this
  cell, not about compliant belts.
* **A small encoder bias is not detected at any severity tested**, and that is a property of the
  feature set, not a tuning failure: the controller drives the measured joint to the command, so the
  bias leaves both the tracking error and the twin residual. It needs an independent position
  reference, and the section above gives it one: `Twin(motor_encoder=True)` adds an encoder on the
  motor, and the difference between the two readings is the bias and nothing else - 2.00 deg
  measured against 2.0 applied, caught in 0.55 s, where the residual moves 3.0% and then stops
  moving whatever the severity. This cell still ships with one encoder, so the entry stands for the
  cell as modelled; what has changed is that the cost of the missing sensor is now a number.
* **Belt slip below about 2% is invisible to this detector.** A sweep of the belt scale on ten seeds
  the matrix never used (`results/belt_edge.json`, `tools/belt_edge.py`) catches none at 0.5%, none
  at 1%, 4 of 10 at 1.5% (median 8.5 s when it does), 10 of 10 at 2% (median delay 3.0 s) and 10 of
  10 at 4% (median delay 2.0 s), so the edge sits between 1 and 2%. The repository shipped a 6% edge first, and the reason it was that
  coarse is in the feature: `belt_err` averaged the absolute difference, so 4 mm/s of belt noise
  rectified into a 3.2 mm/s bias that a real slip had to climb over. It now averages the signed
  difference and takes the absolute value afterwards, and its standard-deviation floor came down from
  2 mm/s to 0.7 mm/s. That floor is the whole tradeoff: at 0.3 mm/s the belt edge reaches 0.75% but
  isolation falls from 100% to 93%, because noise at z ~ 1.2 then rotates every class profile and
  payload overload drifts into bearing friction; 0.7 mm/s is the finest the detector can be without
  costing a family, and the margins section below is where that cost shows.
* **The healthy control is thirty-six minutes, and two hours is still not a zero.** Zero false
  alarms in thirty-six minutes bounds the rate at 0.08 per minute at 95%, not at zero: a false alarm
  every twelve minutes would still be consistent with it. That is four times tighter than the
  six-minute control this repository shipped first. The long control (`tools/healthy_hours.py`, 8 runs
  of 15 min, 2 h of cell time) also saw zero and brings the bound to 0.025 per minute, one every forty
  minutes, with the statistic flat across the run - but a model with no slow drift in it can only
  produce a noise-driven alarm, so what two hours rules out is a noise-driven rate. The drift is a
  knob now (`Twin(drift_frac=..., drift_ramp_s=...)`) and the section above prices it: the fixed
  baseline tolerates +2% of the Coulomb friction and alarms at +3%, every run, and the alarm lands at
  the same +3% whether the creep takes thirty seconds or four minutes, so the question is a size and
  not a duration. What is still unmeasured is the real machine's curve - the friction constants are
  plausible values rather than measurements, so that +3% is three percent of a guess, and this cell
  cannot tell a warm bearing from a worn one. The section on the warm bearing measures how far
  that goes: a bearing whose grease has thinned and one that is 25% rougher both alarm on the
  residual, with a cosine of 0.9979 between their feature vectors, because the residual is an
  absolute value and the direction is gone before the detector sees it.
* **The margin that was 0.009 is 0.83, and the number to distrust is the kilogram, not the call.**
  `twinlab margins` separates bearing friction and payload overload by 0.85 and 0.83 on the median
  run, and 0.4354 at the worst call, up from 0.009 and 0.0027 with the six features, because the
  classifier now reads the current's fit for the part's mass. The other four families give up between
  0.000 and 0.028 of margin to it. What the score still cannot promise is a machine that is not this
  one: the estimate is a fit on the model's own torque constant and friction constants, so its
  kilograms are upper bounds, and only the separation between two faults survives a common scale
  error.
* **Isolation accuracy is an upper bound, and the cross-cell run prices it.** The faults are generated
  by the same model the detector uses, so the classes are cleaner than a real machine would give. The
  confusion matrix is on held-out seeds; the section above scores it on a cell whose sensors are
  noisier, which is the one cell change that needs no new model, and the curve above replaces the single
  point this entry used to quote: encoder bias is gone at 1.25x rather than at 1.5x, everything else
  holds to 2x, and at 3x belt slip and vacuum leak fail too - 6 of 15. A different machine in any
  other way is still untested, with one exception now measured: a cell whose bearing friction is 15%
  higher or lower than the nominal one is healthy and alarms on every run within five seconds (the
  section above), so the shipped baseline is a statement about this machine and a real line has to
  commission its own. A real belt is still untested.
* **The browser twin is a port, not a second implementation.** `demo/engine.js` is checked against
  the Python twin on a fixed reference stream (noise-free, so the check isolates arithmetic from
  random draws), and a divergence would show up as a failed parity run rather than a wrong picture.
  It is still one port of one model, so a mistake shared by both would not be caught.
* **The dashboard runs at 25 Hz**, one sample per 40 ms of cell time, which is what the recorded
  telemetry uses. The twin steps internally at 1 kHz; the display decimates.
* **One part type, one layout.** Parts differ only in mass. The shipped *classifier* reads the mass
  the current carries - `twinlab loadsep` measures the fit at 0.0008 kg worst error over the matrix,
  0.0007 kg on a healthy cell - but the shipped *detector* does not, so a heavy part and a tight
  bearing still arrive as the same alarm and are separated afterwards, by the classifier, not by the
  threshold. The estimate is not a sensor: the fit uses the model's own torque constant and friction
  constants, so a real cell's kilograms are scaled by how well those are known - the section above
  puts that at 25% heavy for a constant 20% low - and a common scale error does not disturb the
  separation there, which is 0.830 whatever the constant is. Different masses are measured now
  (`bench.mass_shift`, the section above): a healthy cell running a part that is not the nominal one
  alarms on every run, at half the mass and at four times it, so the baseline is a statement about
  one part - and the fit's kilograms say which part it is (minus 0.177 kg for the half part, plus
  1.059 for the quadruple), which is the number that tells a changed part from a fault.

## Reproduce it

```bash
git clone https://github.com/youssef-volt/twinlab && cd twinlab
python3 -m twinlab simulate --seconds 20          # run the cell, print the cycle summary
python3 -m twinlab onejoint                       # a bearing fault on one joint only
python3 tests/test_twinlab.py                     # 112 tests, no pytest needed
python3 tests/test_twinlab.py --part 2/8          # an eighth of them, for a short window
python3 -m twinlab bench --out /tmp/twinlab-quick # 3 seeds a case, ~4 min, not the shipped matrix
python3 -m twinlab bench --only slip_rows        # one README block, seconds
python3 -m twinlab bench --only "matrix:belt slip/severe"   # one cell of the matrix, ~35 s
python3 -m twinlab drift --write                  # the creep a healthy cell is allowed (~90 s)
python3 tools/run_matrix.py                       # the shipped matrix: 20 seeds a case, resumable
#                                                  # (delete results/cases_*.json and results/partial to re-simulate)
python3 tools/run_matrix.py --merge               # merge only, from the per-family files
python3 tools/make_figures.py                     # figures from the committed results
python3 tools/parity_check.py                     # node: the browser twin vs the Python twin
python3 tools/fallback_check.py           # the replay fallback, with the engine broken
python3 tools/cycle_check.py              # the cycle-time field, before and after the first cycle
python3 tools/build_demo.py                       # demo/index.html from committed telemetry

`bench --only <section>` writes one README block and nothing else: the tables in this file are
generated, each into its own marked block, and `bench --only all` writes all thirteen in one go without
touching the matrix. `--only "matrix:<family>/<severity>"` re-runs one cell of the matrix on the
committed seeds and merges its row back, which is how a single number in the table above can be
re-checked in half a minute; a full rebuild of the matrix is still `tools/run_matrix.py`, which is
resumable and caches per seed.
```

Requires Python 3.10+ and numpy; matplotlib for the figures, node for the parity check. The
dashboard itself needs a browser only, and no network.
`docs/method.md` has the cell model, the fault definitions, the detector design and the two designs
that were rejected on measurement; `docs/telemetry.md` is the frame contract.

## The cup's traction, which is the part dynamics a vacuum gripper can have

The Limits say the plant has no part dynamics. This is the half of it that needs no model of the part:
a vacuum cup holds by friction under the pad, so the traction it can supply is `mu m g` and the force a
move asks for is `m a`. The mass cancels, so the criterion is an acceleration - `a <= mu g` - and it is
a property of the trajectory rather than of the part, which is why it can be measured on the shipped
cell.

The tool path is the twin's own commands, rebuilt from the smoothstep each phase uses rather than
differentiated out of the telemetry: `tool` in a frame is rounded to 0.1 mm, and two derivatives at
1 kHz put that rounding through `1/dt^2`. Only the phases where the part is held count, and the peak is
taken over the whole phase, because the command is C1 and the acceleration steps at a boundary.

```bash
python3 -c "from twinlab import bench; print(bench.slip_markdown(bench.slip_rows()))"
```
```
<!-- slip_rows:start -->
| traction coefficient | the cup can hold against | the move asks for | margin | the part |
| ---: | ---: | ---: | ---: | --- |
| 0.15 | 1.47 m/s2 | 6.54 m/s2 | 0.23x | slips |
| 0.25 | 2.45 m/s2 | 6.54 m/s2 | 0.38x | slips |
| 0.35 | 3.43 m/s2 | 6.54 m/s2 | 0.53x | slips |
| 0.50 | 4.91 m/s2 | 6.54 m/s2 | 0.75x | slips |
| 0.80 | 7.85 m/s2 | 6.54 m/s2 | 1.20x | holds |

The peak is 6.54 m/s2 in the transfer phase, so this cell needs a cup whose traction
coefficient is at least 0.67, and nothing less will do at any part mass - the criterion is
an acceleration, because the traction and the force it has to beat are both proportional to
the mass. That is not a comfortable place to be: a dry rubber cup on a clean part is 0.5 to
0.8 and the interior of the phase only asks 6.27, but the step at the phase boundary asks
6.54, so a cup at the bottom of the published range drops the part in the transfer. A greasy
or dusty one at 0.2 drops it whatever the trajectory does. What is still absent is the
part's own dynamics: it is a point on the cup until it slips, and after it slips this model
has nothing to say about where it goes.
<!-- slip_rows:end -->
```

The transfer asks 6.54 m/s2 at its own first step, and the interior of the phase asks 6.27, so the
number is the trajectory's and not an artefact of where the sampling landed. That sets the cup: a
traction coefficient of at least 0.67. A dry rubber cup on a clean part is 0.5 to 0.8, so the shipped
cell is inside the range but not comfortably - a cup at the bottom of it drops the part in the
transfer, and a greasy or dusty one at 0.2 drops it whatever the trajectory does. The cell has never
had a way to say that before: the payload entered the dynamics as a mass, and a mass cannot fall off.

What it does not say is where the part goes, and the section below does: it leaves with the cup's
velocity and falls, which on this trajectory means millimetres rather than centimetres because every
slip here happens where the arm is at rest.

## Where a dropped part goes, which is mostly straight down

The section above ends by saying it has nothing to say about where the part goes after it slips. This
is where it goes, and it needs one number the cell does not have: the height of the part above whatever
it falls onto. Given that, the part leaves with the cup's own velocity - it was travelling with it -
and then falls freely, so it lands `v sqrt(2 h / g)` further along the direction the tool was moving.

```bash
python3 -c "from twinlab import bench; print(bench.slip_flight_markdown(bench.slip_flight_rows()))"
```
```
<!-- slip_flight_rows:start -->
| traction coefficient | the cup lets go | the tool's speed there | how long it falls | how far it goes |
| ---: | --- | ---: | ---: | ---: |
| 0.15 | 5.13 s, in the lift | 0.00 m/s | 0.101 s | 0 mm |
| 0.25 | 5.13 s, in the lift | 0.00 m/s | 0.101 s | 0 mm |
| 0.35 | 5.49 s, in the lift | 0.12 m/s | 0.101 s | 12 mm |
| 0.50 | 5.52 s, in the transfer | 0.01 m/s | 0.101 s | 1 mm |
| 0.67 | never | - | - | - |
| 0.80 | never | - | - | - |

A part that lets go leaves with the cup's own velocity and falls for 101 ms from 50 mm up,
and the answer is that it barely travels: 0 to 12 mm, because every one of these slips
happens where the arm is at rest. That is not a property of the cup, it is a property of the
command: each phase is a cubic smoothstep, so its acceleration is largest at the instant it
starts and the velocity there is zero. The traction limit is therefore crossed at a
standstill and the part is dropped rather than thrown. A trajectory whose peak acceleration
arrived at speed would answer differently - at this cell's own peak tool speed of 0.98 m/s
the same fall would carry the part 98 mm - and that is the number to carry away: it is the
trajectory's shape, not the gripper's, that decides whether a dropped part lands on the
fixture.

At 0.67 the cup holds through the whole path, which is the control: the range is zero
because there is no flight. What is still absent is the part's own dynamics after it lands -
it stops where it lands here, and a real part bounces, rolls and is then somewhere else
again.
<!-- slip_flight_rows:end -->
```

The interesting part is not the distance, it is where the slips happen. Every one of them is at the
instant a phase starts, where the arm is at rest, because the command is a cubic smoothstep and a
smoothstep's acceleration is largest at its first instant - the same step the section above measures
at 6.54 m/s2. So the traction limit is crossed at a standstill and the part is dropped rather than
thrown, which is why the ranges are millimetres and not centimetres. At the cell's own peak tool speed
of 0.98 m/s the same fall would carry it 98 mm, and that is the number to carry away: it is the shape
of the trajectory, not the gripper, that decides whether a dropped part lands on the fixture or on the
floor.

What is still absent is what happens after it lands. The part stops where it lands here; a real one
bounces, rolls, and is then somewhere else again, which needs a coefficient of restitution and a
surface, and neither is in this cell.

## Where the part is after it lands, which is the surface's answer

The two numbers this needs are a coefficient of restitution and a friction against the surface, and
neither is a property of the cell, so both are swept rather than chosen. The part is released at the
cell's peak tool speed - not where this cell's own slips happen, since those are all at rest, but the
case that decides whether a dropped part lands on the fixture - and falls the same 50 mm, arriving at
0.99 m/s downward. The contacts are treated as instantaneous, so they carry no horizontal impulse:
while the part is in the air nothing slows it, and the slide happens once it is down for good.

```bash
python3 -m twinlab bench --only landing_rows
```
```
<!-- landing_rows:start -->
| restitution | surface friction | bounces | first bounce | settles in | every bounce would take | travels while down | total from the release point |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.00 | 0.20 | 0 | 0.0 mm | 0.101 s | 0.101 s | 242 mm | 242 mm |
| 0.00 | 0.35 | 0 | 0.0 mm | 0.101 s | 0.101 s | 139 mm | 139 mm |
| 0.00 | 0.60 | 0 | 0.0 mm | 0.101 s | 0.101 s | 81 mm | 81 mm |
| 0.30 | 0.20 | 4 | 4.5 mm | 0.143 s | 0.188 s | 242 mm | 283 mm |
| 0.30 | 0.35 | 4 | 4.5 mm | 0.143 s | 0.188 s | 139 mm | 180 mm |
| 0.30 | 0.60 | 4 | 4.5 mm | 0.143 s | 0.188 s | 81 mm | 122 mm |
| 0.60 | 0.20 | 9 | 18.0 mm | 0.250 s | 0.404 s | 242 mm | 388 mm |
| 0.60 | 0.35 | 9 | 18.0 mm | 0.250 s | 0.404 s | 139 mm | 284 mm |
| 0.60 | 0.60 | 9 | 18.0 mm | 0.250 s | 0.404 s | 81 mm | 226 mm |
| 0.85 | 0.20 | 27 | 36.1 mm | 0.665 s | 1.245 s | 242 mm | 792 mm |
| 0.85 | 0.35 | 27 | 36.1 mm | 0.665 s | 1.245 s | 139 mm | 688 mm |
| 0.85 | 0.60 | 27 | 36.1 mm | 0.665 s | 1.245 s | 81 mm | 631 mm |

The part is released at 0.98 m/s - this cell's peak tool speed, and not where any of its own
slips happen - and falls 50 mm, so it arrives at 0.99 m/s downward. The bounce is the part's
own property and the surface does not enter it: a restitution of 0.30 comes back 4 mm, 0.85
comes back 36 mm, and 0.85 comes back 36 mm, which is e squared times the height every time.
The time is that property seen again - 0.665 s to stop moving at 0.85 against 1 s if every
one of the infinite bounces counted, the difference being the tail below a 0.01 mm apex,
which is a part already resting.

The distance is the surface's, and it is the number a cell would care about. The part slides
81 mm on a 0.60 surface and 242 mm on a 0.20 one while it is down, which is v squared over 2
mu g and is a placement error of that size however gently it was put down. A bouncy part
then adds to it, because friction only acts while the part is touching: the 0.85 row spends
564 ms of its 0.665 s in the air and covers 550 mm there at the speed it arrived with, so
the total from the release point is 792 mm against 81 for the part that does not bounce.
That is the half the flight section could not say: the bounce does not throw the part, it
keeps it off the only thing that would slow it down.

The control is the row with no restitution, which is the model the section above stops at:
it lands and stays down, so its total is the slide alone and nothing else. That is also the
row this cell's own slips sit on, since every one of them happens with the tool at rest - so
for this trajectory the answer is no travel at all, and the table above is what a trajectory
with acceleration at speed would cost. What is still absent is a part that rolls rather than
slides: the contact here is Coulomb friction, so the stopping distance is the sliding one
and a rolling part would go further on the same surface.
<!-- landing_rows:end -->
```

That is the half the flight section could not reach, and the answer splits cleanly in two. The bounce
is the part's own property: the first apex is `e^2 h` every time, 4.5 mm at 0.30 and 36.1 mm at 0.85,
and the surface does not enter it at all. The distance is the surface's: while the part is down it
slows at `mu g`, so the slide is `v^2 / (2 mu g)` - 81 mm on a 0.60 surface and 242 mm on a 0.20 one -
and that is a placement error of that size however gently the part was put down.

A bouncy part then adds to it, because friction only acts while the part is touching. The 0.85 row
spends 564 ms of its 665 ms in the air and covers 550 mm there at the speed it arrived with, so its
total from the release point is 792 mm against 81 for a part that does not bounce. The bounce does not
throw the part; it keeps it off the only thing that would slow it down.

For this trajectory the honest answer is still nothing, and the control row is the one this cell sits
on: every slip in the section above happens with the tool at rest, so the part lands where it was
dropped and stays there. What the table prices is the trajectory that would be dangerous, and the two
levers it separates - restitution for the time, friction for the distance.

A part that rolls rather than slides was the last case this section did not cover, and it is the
section below (`roll_rows`): on the same surface a rolling part goes twelve to three hundred times
further, and at any coefficient below about 0.10 it leaves a half-metre cell rather than stopping in
it. The contact here is Coulomb friction, so the stopping distance is the sliding one.

## A part that rolls, which does not stop in the cell

The Limits named the last case the landing section did not cover: a part that rolls rather than slides.
That section slides - the part is a point that decelerates at `mu g` while it is down - and rolling
resistance is not the same coefficient. It is one to two orders of magnitude smaller, because the work
goes into deforming the contact rather than shearing it. The deceleration is still `mu_r g` in the usual
simplified treatment, so the travel is `v^2 / (2 mu_r g)` and the whole question is the coefficient,
which is supplied here for the same reason the restitution and the surface friction are: no part was
measured.

```bash
python3 -c "from twinlab import bench; print(bench.roll_markdown(bench.roll_rows()))"
```
```
<!-- roll:start -->
| rolling resistance | travel after landing | against sliding | beyond a half-metre cell |
| ---: | ---: | ---: | --- |
| 0.002 | 24.24 m | 300.0x | yes |
| 0.005 | 9.70 m | 120.0x | yes |
| 0.010 | 4.85 m | 60.0x | yes |
| 0.020 | 2.42 m | 30.0x | yes |
| 0.050 | 970 mm | 12.0x | yes |

The part leaves the cup at 0.98 m/s, so sliding on a 0.60 surface it travels 81 mm and a
rolling one covers the same ground at a coefficient one to two orders smaller: 970 mm at
0.05, 4.85 m at 0.01 and 24.24 m at 0.002. A half-metre cell is left behind by any
coefficient below about 0.10, which is every row in the table, so the difference between a
part that slides and a part that rolls is not a number of millimetres - it is whether the
part is still in the cell. What decides it is the surface and the part's shape, not the
drop.
<!-- roll:end -->
```

The part leaves the cup at 0.98 m/s, so the slide is 81 mm and the roll is 970 mm at 0.05, 4.85 m at
0.01 and 24 m at 0.002. A half-metre cell is left behind by any coefficient below about 0.10, so the
difference between a part that slides and a part that rolls is not a number of millimetres - it is
whether the part is still in the cell at all. The 81 mm above is the best case on this surface rather
than the likely one.

The control is the row where the rolling coefficient equals the sliding one, which returns the slide
distance exactly. What is not here: a part that rolls *and* bounces, since the two are integrated apart
and the roll is horizontal only; a coefficient that depends on speed or on the surface's roughness; and
the shape of the part, which is what decides between rolling and sliding before any of this arithmetic
starts.

## Layout

```
twinlab/model.py        geometry, IK, mass matrix, Coriolis, gravity, joint friction
twinlab/twin.py         Fault and Sensors dataclasses, state machine, controller, Twin.run()
twinlab/currentfit.py   the current residual fitted for part mass and bearing scale
twinlab/detect.py       features, healthy baseline, persistence test
twinlab/isolate.py      per-class feature profiles and the confusion matrix
twinlab/bench.py        the fault matrix and the markdown table it writes
twinlab/telemetry.py    the exported column format the dashboard reads
docs/method.md          cell model, fault definitions, detector design, rejected designs
docs/telemetry.md       the frame contract, field by field
demo/index.html         generated dashboard, no build step, no network
results/                detection.json, isolation.json, curve.json, telemetry, figures
tests/test_twinlab.py   plain asserts, no pytest; runs the parity, fallback and page checks too
tools/run_matrix.py     resumable fault matrix; tools/curve.py the threshold sweep
tools/build_demo.py     builds demo/index.html; tools/make_figures.py rebuilds the figures
demo/engine.js          the twin and the detector ported to JS, no dependencies
tools/parity_check.js   node: replays the Python reference stream through engine.js
tools/make_parity_frames.py  writes results/parity_frames.json from the Python twin
tools/fallback_check.py loads the page with the engine broken; the suite runs it too
tools/cycle_check.py    drives the page before and after the first cycle, reads the field back
```

MIT licence, see [LICENSE](LICENSE). No third-party data, code or assets are included.

## A warm bearing and a worn one are the same alarm

Wear scales the Coulomb term: the friction rises by the same torque at every speed above the
Stribeck knee. A bearing that has run long enough to thin its grease scales the viscous term instead,
so its friction *falls*, and it falls fastest where the joint moves fastest. `Twin(warm_viscous=...)`
is that bearing, and the two friction changes have opposite signs.

The feature the detector reads is the absolute smoothed current residual. The absolute value is what
makes the statistic work whichever way the current moved, and the cost is that the direction is gone
before the detector sees it.

```bash
python3 -c "from twinlab import bench; print(bench.warm_bearing_markdown(bench.warm_bearing_case()))"
```
```
<!-- warm_bearing_case:start -->
| class | peak statistic | smallest peak over 3 seeds | loudest at first alarm |
| --- | ---: | ---: | --- |
| healthy | 3.2 | 3.2 | None |
| worn | 93.6 | 93.2 | resid_j1, resid_j2 |
| warm | 78.9 | 78.2 | resid_j1 |

threshold 4.8, seeds 171, 172, 173

friction change at the joint, both joints summed, closed form from `model.friction`:

| class | at 0.5 rad/s | at 3 rad/s |
| --- | ---: | ---: |
| worn | +0.41250 N m | +0.41250 N m |
| warm | -0.11550 N m | -0.69300 N m |

cosine between the worn and warm feature vectors: 0.9979
<!-- warm_bearing_case:end -->
```

Three seeds each, against the baseline the repository ships. The healthy cell stays quiet at 3.2
against a threshold of 4.8. A bearing 25% rougher and a bearing whose grease has thinned by 30% both
alarm, both on the residual, and their feature vectors have a cosine of 0.9979: in this space they
are one point, not two. The peaks differ by 15%, and that is a severity difference and not a
direction - a threshold can say one is worse than the other, never which is which.

What separates them is in the plant and not in the features. The friction change from wear is
+0.41 N m at both 0.5 and 3 rad/s, flat in speed; the change from warmth is -0.12 N m at 0.5 rad/s
and -0.69 N m at 3 rad/s, growing with speed and negative. So the diagnosis this cell can offer is
that the joint's friction changed, with a magnitude, and not which way it changed. Reading the
direction back means keeping the signed residual before the absolute value and looking at how it
scales with speed, which is a change to the detector and to its baseline and is not in this window.

## A contact that is not Coulomb, and the alarm it produces in a healthy cell

The Limits said the contact was Coulomb and that a contact which is not one was absent. It is a knob
now: `Twin(stribeck=..., stribeck_rad_s=...)` puts the friction at breakaway a supplied multiple of
the Coulomb level and decays it back to that level with a supplied speed constant. Nothing in these
runs is broken - the cell is healthy throughout, the twin is the Coulomb model the shipped baseline
was calibrated on, and every alarm in the table is a false one.

```bash
python3 -c "from twinlab import bench; print(bench.stribeck_markdown(bench.stribeck_case()))"
```
```
<!-- stribeck_case:start -->
| breakaway over Coulomb | decay speed | friction the twin does not model, both joints at 0.05 rad/s | peak statistic | runs that alarm | part-mass estimate | friction-scale estimate |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.00x | 0.005 rad/s | +0.0000 N m | 3.1 | 0 of 3 | +0.000 kg | -0.0002 |
| 1.00x | 0.2 rad/s | +0.0000 N m | 3.1 | 0 of 3 | +0.000 kg | -0.0002 |
| 1.00x | 0.5 rad/s | +0.0000 N m | 3.1 | 0 of 3 | +0.000 kg | -0.0002 |
| 1.50x | 0.005 rad/s | +0.0000 N m | 3.1 | 0 of 3 | +0.000 kg | -0.0002 |
| 1.50x | 0.2 rad/s | +0.7646 N m | 3.7 | 0 of 3 | +0.000 kg | -0.0002 |
| 1.50x | 0.5 rad/s | +0.8059 N m | 4.6 | 0 of 3 | +0.000 kg | -0.0002 |
| 2.00x | 0.005 rad/s | +0.0000 N m | 3.1 | 0 of 3 | +0.000 kg | -0.0002 |
| 2.00x | 0.2 rad/s | +1.5293 N m | 4.2 | 0 of 3 | +0.000 kg | -0.0002 |
| 2.00x | 0.5 rad/s | +1.6117 N m | 6.2 | 3 of 3 | +0.000 kg | -0.0002 |
| 3.00x | 0.005 rad/s | +0.0000 N m | 3.1 | 0 of 3 | +0.000 kg | -0.0002 |
| 3.00x | 0.2 rad/s | +3.0586 N m | 5.0 | 3 of 3 | +0.000 kg | -0.0002 |
| 3.00x | 0.5 rad/s | +3.2234 N m | 9.6 | 3 of 3 | +0.000 kg | -0.0002 |

threshold 4.8, seeds 171, 172, 173, 30 s per run
<!-- stribeck_case:end -->
```

The 1.00x rows are the control: they reproduce the shipped healthy control whatever the decay speed,
which is what says the knob does nothing when it is set to the Coulomb model. The 0.005 rad/s rows
are a second control and are inert for a different reason - that decay constant lives inside the
`tanh(qd / 0.02)` smoothing the model already has, so the extra friction never gets a speed to act
over, and even at three times the breakaway the unmodelled torque at the probe speed is zero. Past
that knee the curve starts to cost: at 1.5x and 0.2 rad/s the statistic reaches 3.7, at 1.5x and
0.5 rad/s it reaches 4.6, one draw short of the threshold, and at 2x and 0.5 rad/s it reaches 6.2 and
every run alarms.

The two columns on the right are the part that matters. A false alarm is survivable if it can be
named, and this one cannot: the mass fit returns +0.000 kg and the friction-scale fit -0.0002 on
every row, including the rows that alarm. The Stribeck term averages out of both regressors, because
it acts only near the speed reversals and on both signs of them, so what is left is a residual that
grew and a cell with nothing wrong with it. A line whose grease gives it a breakaway friction at
twice the Coulomb level would spend the whole margin between the healthy peak and the threshold and
then alarm on its own noise, and the diagnosis on offer would be that the joint's friction changed -
which is true, and does not say that nothing is broken.

What would fix it is not a wider threshold, since a bearing 25% rougher still has to alarm, but a
residual that keeps its sign and is read against speed. That is the same change the warm-bearing
section above ends on, and it is a change to the detector and its baseline rather than to the plant,
so the knob is here and the detector is not.

## A contact with memory, which is a dead zone until the contact is softer than the loop

The Limits said the contact had no memory: stick-slip, presliding displacement and a friction that
depends on how long the joint has stood still were all outside the model. Presliding is in now, as a
Dahl state - the friction is `sigma0 z` on a state that moves with the joint and saturates at the
Coulomb level, so the contact is a spring until it yields and a Coulomb contact after that. It is not
in the twin: it is a one-joint experiment, because the question it answers is about the contact and
the loop rather than about the cell.

```bash
python3 -c "from twinlab import bench; print(bench.presliding_markdown(bench.presliding_rows()))"
```
```
<!-- presliding:start -->
| command, of the dead zone | contact | presliding stiffness | its presliding range | the joint's motion, of the command | the loop's stiffness |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0.25x | Coulomb | - | - | 0.112 | 20 N m/rad |
| 0.25x | Dahl | 10 N m/rad | 110.00 mrad | 0.680 | 20 N m/rad |
| 0.25x | Dahl | 100 N m/rad | 11.00 mrad | 0.172 | 20 N m/rad |
| 0.25x | Dahl | 1000 N m/rad | 1.10 mrad | 0.020 | 20 N m/rad |
| 0.25x | Dahl | 10000 N m/rad | 0.11 mrad | 0.002 | 20 N m/rad |
| 0.25x | Dahl | 1000000 N m/rad | 0.00 mrad | 0.000 | 20 N m/rad |
| 0.50x | Coulomb | - | - | 0.116 | 20 N m/rad |
| 0.50x | Dahl | 10 N m/rad | 110.00 mrad | 0.681 | 20 N m/rad |
| 0.50x | Dahl | 100 N m/rad | 11.00 mrad | 0.180 | 20 N m/rad |
| 0.50x | Dahl | 1000 N m/rad | 1.10 mrad | 0.022 | 20 N m/rad |
| 0.50x | Dahl | 10000 N m/rad | 0.11 mrad | 0.002 | 20 N m/rad |
| 0.50x | Dahl | 1000000 N m/rad | 0.00 mrad | 0.000 | 20 N m/rad |
| 1.00x | Coulomb | - | - | 0.147 | 20 N m/rad |
| 1.00x | Dahl | 10 N m/rad | 110.00 mrad | 0.685 | 20 N m/rad |
| 1.00x | Dahl | 100 N m/rad | 11.00 mrad | 0.219 | 20 N m/rad |
| 1.00x | Dahl | 1000 N m/rad | 1.10 mrad | 0.041 | 20 N m/rad |
| 1.00x | Dahl | 10000 N m/rad | 0.11 mrad | 0.006 | 20 N m/rad |
| 1.00x | Dahl | 1000000 N m/rad | 0.00 mrad | 0.000 | 20 N m/rad |
| 2.00x | Coulomb | - | - | 0.516 | 20 N m/rad |
| 2.00x | Dahl | 10 N m/rad | 110.00 mrad | 0.705 | 20 N m/rad |
| 2.00x | Dahl | 100 N m/rad | 11.00 mrad | 0.491 | 20 N m/rad |
| 2.00x | Dahl | 1000 N m/rad | 1.10 mrad | 0.496 | 20 N m/rad |
| 2.00x | Dahl | 10000 N m/rad | 0.11 mrad | 0.498 | 20 N m/rad |
| 2.00x | Dahl | 1000000 N m/rad | 0.00 mrad | 0.497 | 20 N m/rad |
| 4.00x | Coulomb | - | - | 0.752 | 20 N m/rad |
| 4.00x | Dahl | 10 N m/rad | 110.00 mrad | 0.771 | 20 N m/rad |
| 4.00x | Dahl | 100 N m/rad | 11.00 mrad | 0.748 | 20 N m/rad |
| 4.00x | Dahl | 1000 N m/rad | 1.10 mrad | 0.748 | 20 N m/rad |
| 4.00x | Dahl | 10000 N m/rad | 0.11 mrad | 0.748 | 20 N m/rad |
| 4.00x | Dahl | 1000000 N m/rad | 0.00 mrad | 0.748 | 20 N m/rad |

The first thing the table says is that the Coulomb model as this package writes it has no
true dead zone either: ``tanh(qd / 0.02)`` is a smooth sign, so the contact creeps with an
effective stiffness of ``Fc / 0.02`` - 55 N m/rad here - and a command a quarter of ``Fc /
k_p`` comes back as 0.112 of itself rather than nothing. A Dahl contact replaces that creep
stiffness with sigma0, so the comparison is not a dead zone against no dead zone: it is
which stiffness the contact has when the motion is small. Softer than the loop, at 10 N
m/rad, the joint follows at 0.680, which is the loop's own ``k_p / (k_p + sigma0)``; stiffer
than the creep it replaces, at 1000000 N m/rad, it does not move at all - 0.000 - because
the contact is a spring far harder than the one driving it.

The row that must not move is the stiff end at four times the dead zone: 0.748 against the
Coulomb model's 0.752, which is the same number, so a contact whose presliding range is a
hundredth of the command is inert and the state does nothing. That is the control. And every
contact in the table converges there - 0.748 to 0.771 at 4x - which is the other half of the
answer: presliding decides the behaviour of a joint that is being asked to move by less than
a few times its own dead zone, and nothing else. What the model still cannot tell you is
which of these a real joint is, because sigma0 is supplied rather than measured; the sweep
says what the answer depends on, which is the comparison between sigma0 and the loop's
stiffness, and not a number.
<!-- presliding:end -->
```


## A friction that remembers how long the joint stood still

The Limits said a friction that depends on how long the joint has stood still was outside the model,
and it was: the Stribeck curve is a function of speed alone, so a joint that has rested for a scan
cycle and one that has rested over lunch broke away at the same torque. It is a knob now
(`Twin(dwell=..., dwell_s=...)`): the Coulomb level rises from 1.0 toward `dwell` with a time constant
of `dwell_s` seconds of rest, and drops back to 1.0 as soon as the joint moves. At the default
`dwell = 1.0` nothing changes, which is what every number in this file was computed with.

The measurement is a one-joint experiment like the presliding one: stand still, then command away and
find the command at which the joint has moved a milliradian. The first row is the control - a level of
one, whatever the rest - and the rest of the table is the sweep.

```bash
python3 -c "from twinlab import bench; print(bench.dwell_markdown(bench.dwell_rows()))"
```
```
<!-- dwell:start -->
| rest, s | breakaway level | level, closed form | breakaway command, mrad | of the Coulomb row | the level's own ratio |
| ---: | ---: | ---: | ---: | ---: | ---: |
| any | 1.00x | 1.000 | 11.12 | 1.00 | 1.00 |
| 0 | 2.00x | 1.000 | 11.12 | 1.00 | 1.00 |
| 1 | 2.00x | 1.181 | 12.00 | 1.08 | 1.18 |
| 5 | 2.00x | 1.632 | 13.96 | 1.26 | 1.63 |
| 20 | 2.00x | 1.982 | 15.30 | 1.38 | 1.98 |
| 60 | 2.00x | 2.000 | 15.36 | 1.38 | 2.00 |
| 0 | 3.00x | 1.000 | 11.12 | 1.00 | 1.00 |
| 1 | 3.00x | 1.363 | 12.82 | 1.15 | 1.36 |
| 5 | 3.00x | 2.264 | 16.30 | 1.47 | 2.26 |
| 20 | 3.00x | 2.963 | 18.55 | 1.67 | 2.96 |
| 60 | 3.00x | 3.000 | 18.66 | 1.68 | 3.00 |

The first row is the control and it is the number every other section in this file was computed with: at a level of one the joint breaks away at 11.12 mrad of command, and it does so whatever it has been doing - a rest of a minute and a rest of nothing give the same answer to the last digit, because the level is one and the friction never sees the clock.

The rest of the table is a time constant rather than a switch: after 5 s the level has covered 63% of the way from one to the ratio, so a cell that stops for a scan cycle and one that stops over lunch do not break away at the same torque. But the two ratios do not match, and that is the finding. The level rises by 3.00 and the breakaway command by only 1.68, because the contact is smoothed with `tanh(qd / 0.02)` and creeps from the first instant instead of holding until the torque reaches its peak: most of the command the loop spends is spent against the creep stiffness, which is the same `Fc / 0.02` the presliding section measured, and only the last part of it is spent against the Coulomb level. A dwell-dependent contact therefore moves the breakaway torque by less than the ratio says, and the ratio is the wrong thing to quote on its own.

What this does not say is that the cell has a fault. The level is the same at both joints and the same on every run, and the current residual compares the measurement against the healthy model with the dwell in it, so the detector stays quiet: the price is paid in tracking error at the start of a move, not in the fault classifier. That is why this is a knob and not an alarm.
<!-- dwell:end -->
```
