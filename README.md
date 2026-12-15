<p align="center">
  <img src="docs/hero.svg" alt="focsim: design a field-oriented-control current loop and a speed loop" width="880">
</p>

<p align="center">
  <a href="demo/index.html"><b>Interactive demo</b></a> &nbsp;·&nbsp;
  <a href="results/design.md">Design report</a> &nbsp;·&nbsp;
  <a href="#method">Method</a> &nbsp;·&nbsp;
  <a href="#limits">Limits</a> &nbsp;·&nbsp;
  <a href="#reproduce-it">Reproduce it</a>
</p>

<p align="center">
  <img alt="python" src="https://img.shields.io/badge/python-3.10%2B-0b7285?style=flat-square">
  <img alt="deps" src="https://img.shields.io/badge/deps-numpy%20%C2%B7%20matplotlib-0b7285?style=flat-square">
  <img alt="simulated" src="https://img.shields.io/badge/all%20numbers-simulated-b45309?style=flat-square">
  <img alt="data" src="https://img.shields.io/badge/third--party%20data-none-1f6f43?style=flat-square">
  <img alt="code licence" src="https://img.shields.io/badge/code%20licence-not%20chosen-6b7280?style=flat-square">
</p>

**Size the current loop and the speed loop of a field-oriented drive, and see what the transport delay and the voltage limit actually cost you.**

The textbook design gives a current loop with a 90 degree phase margin. Put that design into a real digital loop, where the voltage computed in one control period is applied a period or two later, and the same gains come back with 54 degrees of margin and 31% overshoot. focsim prints both numbers, side by side, for the same gains.

Everything here is a simulation. No motor, drive or bench was involved, and the three motor parameter sets are examples written down for the tool, not datasheet values for a product. Do not quote a number from this page as a measurement.

|  |  |
|---|---|
| **Design** | zero cancellation: `Kp = L*wc`, `Ki = R*wc` for the current loop, `Kp = J*ws/kt`, `Ki = B*ws/kt` for the speed loop |
| **Model** | winding `1/(L s + R)`, back-EMF, voltage limit `Vdc/sqrt(3)`, current limit, inertia and friction, load torque |
| **Runs at** | 20 kHz control rate, speed loop at 2 kHz, two control periods of transport delay |
| **Reports** | gains, phase margin with and without the delay, simulated rise time, overshoot, settling, load dip, and the highest bandwidth that stays under 10% overshoot |

## The demo

`demo/index.html` is one self-contained page: no server, no build step, no network calls. Move the bandwidth slider and watch the step response ring; change the delay and watch the margin collapse; load the motor and see the dip.

<p align="center">
  <a href="demo/index.html"><img src="results/demo_screenshot.png" alt="focsim demo: bandwidth, delay and load sliders, a current step and a speed step, and the design table" width="640"></a>
</p>

The page also carries the number the Limits section used to only admit: the d-axis current, computed
in the browser by `demo/coupling.js` with the same coupled model as `focsim/coupling.py`. The card
reads `2.1 to 0.0 A` for the 2207 at a 1 kHz loop, without d-axis control and then with the
feedforward, and a slider walks the electrical frequency up to the bus ceiling: at 30% of the
ceiling the card falls to `0.8 to 0.0 A`, and the note under the sliders prints the analytic
`we L iq / R` for the same point.

The page runs `demo/engine.js`, which is the same discrete loop the Python package runs. `tools/parity_check.py` runs both on five parameter sets and compares rise time, overshoot and final value; the worst relative difference is about 1e-13, so the page cannot drift away from the CLI.

## Results

<p align="center">
  <img src="results/current_loop.png" alt="loop gain and phase with and without the delay, and step responses for the three example motors" width="880">
</p>

The left column is the loop gain of the 1 kHz design, solid with the delay and dashed without it. The right column is the simulated step for each motor at its own design bandwidth. The 2207 gets to 5 A in 100 us and then overshoots to 6.5 A: 31% overshoot, from a design that has a 90 degree margin on paper.

<p align="center">
  <img src="results/bandwidth_sweep.png" alt="phase margin and simulated overshoot against current-loop bandwidth" width="880">
</p>

One motor, one delay, swept over bandwidth. The margin falls almost linearly with bandwidth, because the delay contributes phase proportional to frequency: 65 degrees at 700 Hz, 54 at 1 kHz, 36 at 1.5 kHz, and none left at 2.5 kHz. The overshoot follows the margin down and then falls off a cliff: 8% at 700 Hz, 31% at 1 kHz, 281% at 2 kHz. For this motor and this delay, 700 Hz is the last design that stays under 10%.

### What the control rate costs

That 700 Hz is a 20 kHz loop's number. The delay is two *control periods*, not 100 us, so a cheaper drive closing the same design at 5 kHz waits four times as long and pays four times the phase. `python3 -m focsim design --rate-sweep` walks the pair on the 2207 at the same 10% overshoot limit:

```bash
python3 -m focsim design --rate-sweep
```
```
| control rate | delay | max bandwidth at 10% overshoot | margin there | bw x delay |
| --- | --- | --- | --- | --- |
| 20.0 kHz | 100 us | 700 Hz | 64.8 deg | 0.070 |
| 10.0 kHz | 200 us | 350 Hz | 64.8 deg | 0.070 |
| 5.0 kHz | 400 us | 150 Hz | 68.4 deg | 0.060 |
| 2.5 kHz | 800 us | 100 Hz | 61.2 deg | 0.080 |
```

Halving the control rate roughly halves the loop you can close: 700, 350, 150, 100 Hz. The margin at
the ceiling barely moves, so the ceiling is where `bw x Td` reaches about 0.07 - a property of the
delay rather than of the motor - and the design rule that falls out of it is `bw_max ~ 0.07 / Td`.

Two caveats, both of them in the numbers. The sweep uses the design table's own 50 Hz bandwidth grid,
so the top row is exactly the 700 Hz found above; on a 5 Hz grid the four rows read 720, 370, 190 and
100 Hz, and the product drifts up from 0.072 to 0.080 because the zero-order hold adds half a control
period of lag on top of the transport delay. The 5 kHz row is grid-limited: on that grid the next
candidate is 200 Hz, which does fail, and the fine grid finds 190.

Bandwidth is not the only thing the delay buys. The peak current a clamp cannot prevent is
`vmax Td / L`, which is 21.6 A at 100 us of delay and 172 A at 800 us for this motor: on a 10 A drive
the slow loop cannot hold a current limit at all, because the winding integrates the full rail for
the whole delay before the controller sees the current. `sim.unavoidable_overshoot_a` is the function
that returns it.

<p align="center">
  <img src="results/windup.png" alt="left: the 20 A step into the voltage limit under three integrator strategies; right: the integrator state, which winds up to 3.6 A with no anti-windup, stays clamped under conditional integration, and tracks the applied voltage under back-calculation" width="880">
</p>

A 20 A step on a small 8.5 V bus asks for more volts than the drive has, for the first fraction of a
millisecond. Three answers to that nonlinearity, measured on the same step:

| what the integrator does when the voltage saturates | overshoot | settling to 2% |
| --- | --- | --- |
| nothing | 25.3% | 1.30 ms |
| conditional integration (stop charging) | 0.0% | 1.45 ms |
| back-calculation, tracking time constant `Kp/Ki` | 13.5% | 0.95 ms |

Conditional integration is the textbook answer and it is the one that overshoots least, but it is
also the slowest to settle, because the integrator has to unwind the whole way back at the error's
own rate. Back-calculation tracks the integrator to the voltage actually applied instead, and pays
for its 0.95 ms with 13.5% overshoot. Which of the two you want is a choice about overshoot against
settling, not a right answer.

The tracking time constant is the knob that moves you along that trade:

| `Tt` as a multiple of `Kp/Ki` | overshoot | settling |
| --- | --- | --- |
| 0.1 | 0.0% | 1.50 ms |
| 0.25 | 0.0% | 1.45 ms |
| 0.5 | 6.0% | 1.00 ms |
| 1 | 13.5% | 0.95 ms |
| 2 | 18.8% | 1.20 ms |
| 4 | 22.2% | 1.25 ms |

Short tracking is conditional integration in disguise, long tracking is no anti-windup at all, and
the fastest settling sits at `Tt = Kp/Ki`, which is the electrical time constant. `python3 -m focsim
report` writes the three traces and the sweep to `results/windup.json`.

### A current limit on the current, and what it cannot do

Everything above limits the *reference*. A drive that has to keep the current inside a rating clamps
the current instead: `sim_current_step(..., current_limit_a=10)` holds the voltage at the value that
sustains the limit as soon as the measured current passes it. On the same step, with back-calculation
and the same 4.9 V rail:

| | peak current | settles at |
| --- | --- | --- |
| reference limited to 20 A, no clamp | 22.7 A | 20.0 A |
| current clamped at 10 A | 19.9 A | 10.0 A |

The clamp cuts the peak by 12% and then holds the current where it was asked to. It cannot do better
than that, and the reason is a number rather than a tuning problem: with the voltage at the rail for
the transport delay, the winding integrates `vmax * Td / L`, which here is `4.9 V * 100 us / 45 uH =
10.9 A`. No controller can keep the peak below the limit plus that, so the best possible peak on this
step is 20.9 A, and the measured 19.9 A is inside it.

The right-hand panel shows the other consequence: the integrator winds up to 4.5 A, because the
reference is 20 A and the clamp makes it unreachable. Anti-windup cannot help with a permanent error;
that one needs the reference itself limited, which is what the speed loop in the cascade section does.

<p align="center">
  <img src="results/speed_loop.png" alt="speed step to 100 rad/s with a load step, and the current command during it" width="880">
</p>

The speed loop sits ten times slower than the current loop. It reaches 100 rad/s, then a 0.02 N m load step costs 6.4% of speed and is recovered. The current command shows the 10 A limit during the launch, and the small extra current the load needs afterwards.

### What the ten-to-one rule is worth

The rule is worth a number rather than a convention, so `python3 -m focsim cascade` sweeps it on the
2207 at a 1 kHz current loop. The margin comes from the linear model, where the inner loop is a
first-order lag; the step and the load dip come from the same cascade simulation as above.

| current : speed | speed loop | phase margin | step overshoot | load dip | peak current |
| --- | --- | --- | --- | --- | --- |
| 1 : 1 | 1000 Hz | 23.5 deg | 4.1% | 2.5% | 13.1 A |
| 2 : 1 | 500 Hz | 49.1 deg | 3.4% | 2.4% | 13.1 A |
| 3 : 1 | 333 Hz | 60.9 deg | 1.8% | 2.5% | 13.1 A |
| 5 : 1 | 200 Hz | 71.8 deg | 0.4% | 3.3% | 13.1 A |
| 10 : 1 | 100 Hz | 80.7 deg | 0.0% | 6.4% | 13.1 A |
| 20 : 1 | 50 Hz | 85.3 deg | 0.0% | 12.7% | 13.1 A |

Two things in that table are worth reading twice. The margin falls steadily as the loops approach
each other, 81 degrees at the design rule and 24 at parity, which is the interaction the rule exists
to avoid. The time domain barely shows it: the step overshoot *improves* as the speed loop gets
faster, and the load dip improves too, because a faster outer loop rejects a disturbance sooner. On
this plant the penalty for a close ratio is margin you are spending, not behaviour you can see, and
the visible cost of the ten-to-one rule is load rejection: 12.7% of speed lost at 20:1 against 2.4%
at 2:1.

The last column is a separate finding. The current limit is applied to the reference, so every ratio
peaks at 13.1 A against a 10 A reference: the loop overshoots the limit it was given, and a drive
that needs the limit respected has to clamp the current itself, not the command.

## Design table

| motor | R (mOhm) | L (uH) | ke | Vdc | bw | Kp | Ki | PM ideal | PM with delay | rise | overshoot | max bw under 10% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2207 drone motor | 120 | 45 | 0.0058 | 17 | 1000 Hz | 0.2827 | 754.0 | 90.0 deg | 54.0 deg | 100 us | 31.5% | 700 Hz |
| 5065 hub motor | 50 | 120 | 0.0200 | 48 | 800 Hz | 0.6032 | 251.3 | 90.0 deg | 61.2 deg | 150 us | 14.8% | 700 Hz |
| small servo motor | 800 | 250 | 0.0120 | 12 | 500 Hz | 0.7854 | 2513.3 | 90.0 deg | 72.0 deg | 350 us | 0.0% | 1650 Hz (voltage limited) |

That table is a claim about 36 numbers, so a test reads it back out of this file and recomputes every one of them from the code, at the precision printed here. A hand-edited number fails the suite instead of ageing quietly.

The servo row carries a warning on purpose. Its 1650 Hz figure is not a better loop: at that bandwidth the step spends the whole transient against the voltage limit, and a pinned voltage hides overshoot. The tool records that (`voltage_limited` in `results/design.json`) instead of letting the number look like a win.

Full table with speed-loop numbers: `results/design.md`.

## Method

Per axis, the winding is `1/(L s + R)` and the PI controller is `Kp + Ki/s`. Choosing `Kp = L*wc` and `Ki = R*wc` cancels the electrical pole and leaves a first-order closed loop of bandwidth `wc`, which is where the 90 degree margin comes from:

```
L(s) = (Kp + Ki/s) / (L s + R)      with  Kp = L wc,  Ki = R wc
     = wc / s                       ideal, infinite gain margin, 90 deg phase margin
```

A real digital loop breaks that. The voltage is computed in one control period and applied about 1.5 to 2 periods later, so the model gains a term `exp(-s*Td)` with `Td = 2/20 kHz = 100 us`. At 1 kHz that is 36 degrees of extra lag, and it grows with frequency. The voltage limit adds a nonlinearity on top, and the anti-windup is what keeps the integrator from fighting it.

The speed loop closes around the current loop, which is treated as a first-order lag of its design bandwidth. Ten times slower keeps the two loops far enough apart that the inner loop is effectively instantaneous from the outer loop's point of view.

## What the missing d axis costs

The design is one axis, and the Limits section says so. That deserves a number rather than an
adjective. `focsim/coupling.py` simulates both axes with the cross terms in
(`L did/dt = vd - R id + we L iq` and its q-axis twin), while the controller is still the same
q-axis PI with nothing holding the d axis. At steady state the d axis settles at `we L iq / R`, so
it fills up with speed:

```bash
python3 -m focsim sensing --noise 0.3
python3 -m focsim coupling --motor 5065-hub
```

```
5065 hub motor (small vehicle), 1000 Hz loop, 5.0 A reference, back-EMF fed forward in both cases.
The bus runs out at 1264 Hz electrical, so the sweep stops there: above it the inverter saturates
and the numbers stop meaning anything.

| electrical frequency | d-axis current, no decoupling | analytic we*L*iq/R | q-axis shortfall | d-axis current, decoupled | bus |
| --- | --- | --- | --- | --- | --- |
| 0 Hz | 0.00 A | 0.00 A | 0.00 A | -0.00 A | ok |
| 316 Hz | 23.10 A | 23.83 A | 0.11 A | -0.00 A | ok |
| 632 Hz | 34.00 A | 47.66 A | 1.41 A | -0.00 A | limited |
| 948 Hz | 14.88 A | 71.49 A | 3.96 A | -0.00 A | limited |
| 1264 Hz | 5.25 A | 95.33 A | 4.72 A | -0.00 A | limited |
```

Three things are worth reading off that table. At 316 Hz the simulation lands within 3% of the
analytic `we L iq / R`, 23.1 A against 23.8 A, which is the check that the coupled model is the model
it claims to be; the 3% is the q-axis shortfall, because the d axis has already taken most of the
voltage. That is the second thing, and it is the one worth the section: from 632 Hz on every row is
`limited`, and the d axis is what does it. 34 A of id produces no torque and costs `we L id` volts,
16 V of this 27.7 V bus at that speed, so the drive saturates while holding a current that does
nothing. The current limit is spent on the wrong axis and the reference was 5 A. At the ceiling the d
current falls to 5.25 A: the q axis has collapsed, so there is nothing left to fill the d axis either.

The last column is the fix. The usual feedforward `vd = -we L iq` with a d-axis PI holds id at zero
across the whole reachable range, which is why the decoupled runs stay at -0.00 A while the others
saturate.

### The same question for the whole speed loop

That section closes the current loop at a fixed speed. The speed cascade in `focsim/sim.py` had the
same gap, so it now carries the d axis and the cross terms too, behind a flag:

```bash
python3 -m focsim coupling --speed --limit 4.0 --load 0.02
```

```
2207 drone motor (drivetrain-scale), speed reference 300 rad/s (334 Hz electrical), current limit 4.0 A, load step 0.020 N m:

| how the cascade is run | settles at | error | iq | id | |i| | copper loss |
| --- | --- | --- | --- | --- | --- | --- |
| single axis (this package's sim) | 284.3 rad/s | 5.2% | 3.48 A | 0.00 A | 3.48 A | 1.45 W |
| two axes, no d controller | 253.0 rad/s | 15.7% | 3.33 A | 2.21 A | 4.00 A | 1.92 W |
| two axes, d PI and feedforward | 284.3 rad/s | 5.2% | 3.48 A | 0.00 A | 3.48 A | 1.45 W |
```

The first and third rows agree, which is the check that the two-axis plant is wired up correctly:
with `id` held at zero the q axis is the only axis doing anything, so the two models must produce the
same run, and they do. The middle row is what the rest of this package could not see. Same design,
same gains, 11% slower at this operating point, and drawing 15% more current to get there, because
2.21 A of a 4.0 A budget is going into a component that produces no torque. The copper loss rises
with it, which is the part of the cost that turns into heat rather than into a worse number on a
plot.

That is one operating point, and the obvious next question is whether your own is affected. It turns
on one number - how much of the current budget the d axis is taking - so the same comparison is swept
across the limit:

```bash
python3 -m focsim coupling --sweep-limits --load 0.02
```

```
| current limit | single axis | no d control | shortfall | id | |i| | copper loss |
| --- | --- | --- | --- | --- | --- | --- |
| 3.0 A | 208.9 rad/s | 146.4 rad/s | 29.9% | 1.08 A | 3.01 A | 1.08 W |
| 3.6 A | 284.3 rad/s | 212.7 rad/s | 25.2% | 1.76 A | 3.60 A | 1.56 W |
| 4.0 A | 284.3 rad/s | 253.0 rad/s | 11.0% | 2.21 A | 4.00 A | 1.92 W |
| 5.0 A | 284.3 rad/s | 284.3 rad/s | 0.0% | 2.59 A | 4.34 A | 2.26 W |
| 6.0 A | 284.3 rad/s | 284.3 rad/s | 0.0% | 2.59 A | 4.34 A | 2.26 W |
| 8.0 A | 284.3 rad/s | 284.3 rad/s | 0.0% | 2.59 A | 4.34 A | 2.26 W |
```

The shortfall is worst at the tightest limit - 30% at 3.0 A, where the d axis takes 1.08 A of a 3.0 A
budget - and it disappears at 5.0 A, above which the q axis still gets everything it asks for and the
missing d axis is a thermal problem rather than a control problem. Copper loss rises even where the
speed does not: at 5.0 A the two-axis run burns 2.26 W where the single-axis model says 1.45 W, for
the same speed. So the single-axis default is honest at a loose current limit and optimistic at a
tight one, which is where a small drive spends its time.

`two_axis` and `d_control` default to the single-axis model, so every result committed before this
existed is unchanged: switching the default is a separate change that has to regenerate the cascade,
windup and speed-step files and re-read their numbers.


## Your own motor

The three example motors exist so the tool can be run and checked. For a motor you have
parameters for, `tune` designs the loop from the values you give it and reports the decision
rather than a table:

```bash
python3 -m focsim tune --resistance-mohm 120 --inductance-uh 45 --ke 0.00584 \
    --inertia 5e-6 --vdc 16.8 --label "2207 drone motor"
```

```
motor            2207 drone motor
bus              16.8 V DC, so the linear limit is 9.70 V
delay            100 us (2 control periods at 20 kHz)

recommended      700 Hz current loop, the fastest that stays under 10% overshoot
gains            Kp = 0.19792 V/A    Ki = 527.8 V/(A s)
phase margin     64.8 deg with the delay (90.0 deg without)
gain margin      11.1 dB
simulated step   5.0 A: rise 200 us, overshoot 8.1%, settle 650 us
voltage          peak 1.39 V of 9.70 V available
```

It asks for the overshoot you can live with, not for a bandwidth, because the bandwidth is the
answer and the overshoot is the constraint. `--overshoot`, `--current`, `--max-bandwidth` and
`--json` change the question or the output format. The same motor through the built-in example
set gives the same 700 Hz, which is what the tests check: the command line path builds the same
motor dict, it is not a second model.

When nothing meets the target the command says so instead of returning the closest attempt, and
when the step runs into the bus it prints the peak voltage against the limit.

## What the sensor costs

Every number above comes from a clean current measurement. A real drive reads the current through
a shunt or an observer, and that reading has noise on it. The controller cannot tell noise from
signal, so the current ripples, and the usual answer is a low-pass filter on the feedback. The
filter is not free: it adds phase inside the loop, and the phase margin is already spent on the
transport delay.

```bash
python3 -m focsim sensing --noise 0.3
```

```
Sense noise 0.30 A rms (assumed), 2207-drone at 700 Hz, two control periods of delay.

| feedback filter | phase margin | overshoot | current ripple |
| --- | --- | --- | --- |
| none | 64.8 deg | 10.1% | 0.134 A |
| 5000 Hz | 57.1 deg | 15.2% | 0.132 A |
| 3000 Hz | 52.6 deg | 22.3% | 0.130 A |
| 2000 Hz | 47.7 deg | 30.5% | 0.126 A |
| 1000 Hz | 37.4 deg | 51.8% | 0.102 A |
| 500 Hz | 27.3 deg | 83.3% | 0.076 A |
```

Both columns, or the table lies. A 500 Hz filter cuts the ripple by 43% and costs 37 degrees of
margin, taking the overshoot from 10% to 83%: the drive that looks quietest on the scope is the one
about to ring. The cheap filter is worse than nothing, too. At 5 kHz the ripple barely moves
(0.134 to 0.132 A) and 8 degrees of margin are already gone: most of the noise power sits below
5 kHz, where that filter does nothing at all.

<p align="center">
  <img src="results/sensing.png" alt="current ripple falling slowly as the feedback filter slows, against phase margin and overshoot: at 500 Hz the ripple is 0.076 A rms and the overshoot 83%" width="860">
</p>

<p align="center">
  <sub>One design, 700 Hz, with 0.30 A rms of sense noise. Ripple on the left axis, margin and
  overshoot on the right. The filter only starts buying ripple once it has already spent most of
  the margin.</sub>
</p>

The noise level is **assumed**, not measured: 0.30 A rms, roughly 3% of a 10 A range. Change it with
`--noise` and the ripple column scales with it while the margin column does not, which is the useful
part of the split: noise sets the ripple, the filter corner sets the margin, and they are the same
knob.

### The same question for the speed loop

The current loop models two control periods of transport delay. The speed loop modelled none, which
is the same omission one level up: an encoder or an observer hands the outer loop a number from
several loop periods ago, and the loop cannot tell. `cascade --delay-sweep` measures what that costs,
against the outer loop's own bandwidth.

```bash
python3 -m focsim cascade --delay-sweep --delay-ms 2.0
```

```
| speed bandwidth | overshoot, clean | overshoot, 2.0 ms stale | cost |
| --- | --- | --- | --- |
| 40 Hz | -0.1% | 1.6% | +1.7 points |
| 80 Hz | -0.0% | 5.2% | +5.3 points |
| 160 Hz | -0.0% | 7.2% | +7.2 points |
| 320 Hz | 0.5% | 8.2% | +7.7 points |
```

Two milliseconds is four speed-loop periods, and at the 40 Hz the ten-to-one rule asks for it is
nearly free: 1.7 points of overshoot. Push the outer loop to 320 Hz, which the ratio table above
shows costs margin on its own, and the same delay adds 7.7 points on top. A fixed delay is a larger
share of a shorter period, so the two costs compound rather than adding up independently. That is the
argument for the ten-to-one rule stated in time rather than in degrees: at 40 Hz the loop has 25 ms
between decisions and does not care about 2; at 320 Hz it has 3 ms and does.

## Field weakening above base speed

The coupling section found the speed at which the bus runs out. Past that point the drive is
voltage-limited and iq cannot follow its reference any more, unless the d axis gives something up:
a negative id pushes flux out of the machine, lowers the back-EMF at the same speed, and buys
speed. It is not free, because id comes out of the same current circle as iq.

```bash
python3 -m focsim fieldweakening --motor 5065-hub --current 5 --imax 10
```

```
5065-hub: iq 5.0 A, 10.0 A of current headroom, bus 27.7 V.

| electrical speed | mechanical speed | id needed | bus used | fits |
| --- | --- | --- | --- | --- |
| 1497 Hz | 12835 rpm | -8.66 A | 66% | yes |
| 1730 Hz | 14829 rpm | -8.66 A | 76% | yes |
| 1963 Hz | 16823 rpm | -8.66 A | 87% | yes |
| 2195 Hz | 18816 rpm | -8.66 A | 97% | yes |
| 2288 Hz | 19614 rpm | -8.66 A | 101% | no |

Base speed 1497 Hz (12835 rpm), field-weakened ceiling 2273 Hz (19481 rpm): +51.8%, at an id of
-8.66 A.
```

<p align="center">
  <img src="results/fieldweakening.png" alt="left: the current circle and the voltage ellipses at 1497 and 2273 Hz, with the same iq reached at id = -8.7 A; right: base speed against field-weakened speed for the three example motors, +64.9, +51.8 and +1.6 percent" width="900">
</p>

<p align="center">
  <sub>Left: at base speed the iq = 5 A point sits inside the voltage limit with id = 0. At 2273 Hz
  the limit has moved left and the same iq only fits at id = -8.7 A. Right: what that is worth on
  the three example motors, from 10 A of headroom.</sub>
</p>

The gain is 52% here, 65% on the drone motor and 1.6% on the servo, and what it turns on is one
ratio: `L*id*p/ke`, the fraction of the magnet flux the d-axis current cancels. On this motor an id
of -8.66 A cancels about a third of it, so the voltage that held 1497 Hz holds 2273 Hz. The
high-resistance servo has almost nothing to cancel, because its ke is large next to its inductance,
so its current headroom goes on holding iq instead: it gets 1.6% and its id never passes 1 A.

**Correction.** Earlier versions of this section reported +5.4, +6.0 and +0.1 percent, under a
headline that field weakening was worth "about 6%, not the factor of two a textbook chapter
suggests". Those numbers came from a unit error. `ke` is V per *mechanical* rad/s, which is what
`motor.py` documents and what the simulations use, and this module and the coupling sweep were
multiplying it by the *electrical* frequency. That overstates the back-EMF by the pole-pair count, so
the base speed came out seven times too low on all three example motors and the gain was measured
from the wrong operating point. The textbook reading was right and this repository was wrong. It was
found by a torque sweep returning zero torque everywhere above base speed, which is not a physical
answer; `test_the_two_ke_conventions_agree` now pins the steady-state modules to the mechanical
convention so it cannot drift back.

Two smaller things this pins down. The base speed here is the exact root of
`(we L iq)^2 + (R iq + ke we / p)^2 = vmax^2`, which is 1497 Hz; adding the two voltage terms instead
of squaring them, as the coupling sweep does, gives 1264 Hz. The linear version is the conservative
one, and it is now checked against the exact root in the test file. And the ceiling is a
one-dimensional search, because for a fixed speed the voltage magnitude is a quadratic in id with a
closed-form minimum, so the best id is computed rather than stepped.

## Tuning from a measurement

Every section above starts from R and L. A drive does not have them: it has a nameplate, a winding
hotter than the datasheet says, and a tolerance on both. The usual way to get them is to hold the
rotor still, step the voltage on one axis, record the current, and fit the first-order rise, because
at standstill

    i(t) = (v/R) * (1 - exp(-(t - td)/tau)),  tau = L/R

so R comes from the final current and L from the time constant. `focsim/autotune.py` does that fit
without scipy: for each candidate delay and time constant the amplitude and offset are linear, so
they come out of a 2x2 least-squares solve, and only the two nonlinear parameters are searched.

```bash
python3 -m focsim autotune --noise 0.05
```

| motor | R | L | R error | L error, delay free | L error, delay fixed |
| --- | --- | --- | --- | --- | --- |
| 2207-drone | 0.120 ohm | 45 uH | 0.18% | 1.22% | 0.65% |
| 5065-hub | 0.050 ohm | 120 uH | 0.05% | 0.39% | 0.30% |
| servo-small | 0.800 ohm | 250 uH | 0.18% | 1.35% | 0.73% |

Ten seeds a point at 0.05 A rms of current-sense noise, 20 kHz sampling, two control periods of
delay. R is easy: its error is the noise on the final value, and it is under 0.4% even at 0.1 A rms.
L is the hard one, and not for the reason the noise level suggests.

<p align="center">
  <img src="results/autotune.png" alt="left: a recorded voltage step with the true plant and both fits over it, indistinguishable at that scale; right: the error in the identified L against sense noise for three motors, roughly doubling when the fit has to search for the delay instead of being told it" width="900">
</p>

The delay and the time constant trade against each other: a later delay with a shorter time constant
fits a noisy rise almost as well as the truth does, so a fit that searches for the delay spends part
of its noise budget on that trade. The drive commanded the step, so it knows the delay; hand it to
the fit and the error roughly halves. At 0.1 A rms the drone motor goes from 2.91% to 1.45% and the
servo from 4.30% to 1.22%. That is the difference between a number you can design with and one you
should not.

The loop is what the number is for. Designed from the fitted parameters and run on the true plant,
overshoot moves by at most 0.37 percentage points against the loop designed from the true ones,
across all three motors and all four noise levels, and the rise time does not move at all.

The standstill condition is load bearing, and it is worth seeing what happens without it.
`record_step` takes `we_rad_s`, the electrical frequency the machine is already running at. Off zero
the q axis is no longer the whole plant: `vd` is zero, so the d axis fills up to `we L iq / R` while
the step runs, and the q response stops being a first-order curve. The fit does not come back with a
biased R. It comes back with nothing.

```bash
python3 -m focsim autotune --we-hz 0 200 700 --motors 2207-drone
```
```
motor         we (Hz)   first-order fit          coupled fit
2207-drone          0   R 0.1200, L 44.8 uH      R 0.1200, L 45.0 uH
2207-drone        200   no usable rise           R 0.1200, L 45.0 uH
2207-drone        700   no usable rise           R 0.1200, L 45.0 uH

A step taken while the machine is turning is not a standstill step: the d axis fills while the q current rises, so the first-order fit has nothing to fit and refuses. The coupled fit integrates both axes with the back-EMF term and recovers R and L anyway, from the same recording.
```

| electrical frequency | fit |
| --- | --- |
| 0 Hz | R to 0.00%, L to 0.33% |
| 200 Hz | no fit |
| 400 Hz | no fit |
| 700 Hz | no fit |
| 1400 Hz | no fit |

The numbers behind that table are worth stating, because the failure is not subtle. On the drone motor
the step is 0.6 V and the back-EMF at 200 Hz is 7.3 V, so the current never rises at all: it reverses
and ends at -46 A. R taken from the final current there is -0.013 ohm. A fit that returned a number
would look exactly like a good one, and nothing in its output would say it was measuring back-EMF and
not resistance.

Refusing is the right failure for the first-order model, and the information is still in the
recording, just in a different model. `fit_step_coupled` integrates both axes with the back-EMF term
and fits R and L to the same trace by Gauss-Newton, taking the frequency and the flux linkage from the
recording rather than from the fit:

| electrical frequency | first-order fit | coupled fit | R error | L error |
| --- | --- | --- | --- | --- |
| 0 Hz | R 0.1200, L 44.8 uH | R 0.1200, L 45.0 uH | 0.05% | 0.19% |
| 200 Hz | no usable rise | R 0.1200, L 45.0 uH | 0.04% | 0.05% |
| 700 Hz | no usable rise | R 0.1200, L 45.0 uH | 0.02% | 0.01% |
| 1400 Hz | no usable rise | R 0.1200, L 45.0 uH | 0.02% | 0.01% |

Median of five seeds at 0.05 A rms of sense noise, against a true 0.1200 ohm and 45.0 uH. The coupled
fit is better than the standstill fit even at standstill, which is not a surprise: it is given a
richer model and the same data. What it buys is that the experiment no longer has to be done with the
rotor held still, which is the case a drive cannot always arrange.

The caveat is the one that applies to every number in this section. The recording is made by the same
coupled model that is then fitted to it, so these errors are a floor, not an accuracy claim: a real
winding at 1400 Hz has saturation, eddy currents and a temperature gradient that this model does not.

## Reproduce it

```bash
# 1. design the loops and print the table
python3 -m focsim design

# 2. run the experiments and write results/*.json plus results/design.md
python3 -m focsim report

# 2b. what the control rate costs the loop, at four rates
python3 -m focsim design --rate-sweep --json > results/rate_sweep.json

# 3. rebuild every figure in this README from the committed result files
python3 tools/make_figures.py

# 4. rebuild the demo page
python3 tools/build_demo.py

# 5. design for a motor you have parameters for
python3 -m focsim tune --resistance-mohm 120 --inductance-uh 45 --ke 0.00584 \
    --inertia 5e-6 --vdc 16.8

# 6. measure what the missing d axis would cost at the speeds the bus allows
python3 -m focsim coupling --motor 5065-hub
# ... and in the speed cascade, at one operating point and across the current limit
python3 -m focsim coupling --speed --limit 4.0 --load 0.02
python3 -m focsim coupling --sweep-limits --load 0.02

# 7. what a negative d-axis current buys above base speed
python3 -m focsim fieldweakening --motor 5065-hub --current 5 --imax 10

# 8. what current-sense noise costs, and what the filter that hides it costs
python3 -m focsim sensing --noise 0.3 --json > results/sensing.json

# 9b. what the speed/current bandwidth ratio costs
python3 -m focsim cascade --motor 2207-drone --current-bandwidth 1000
python3 -m focsim cascade --delay-sweep --delay-ms 2.0   # what a stale speed measurement costs

# 9. identify R and L from a recorded voltage step, then design from the fit
python3 -m focsim autotune --noise 0.05 --json > results/autotune.json

#    the same step taken while the machine is already turning: no fit, rather than a wrong one
python3 -m focsim autotune --we-hz 0 200 700    # first-order refuses off standstill, coupled fits

# 10. tests, no pytest needed
python3 tests/test_focsim.py      # 104 checks, and the design and rate tables above are read back out of this file

# 11. prove the page and the package agree
python3 tools/parity_check.py
```

Step 3 reads only the files in `results/`, so the figures rebuild without re-running anything (the
sensing figure reads `results/sensing.json`, which step 7 writes). The whole pipeline takes a couple
of seconds.

Requires Python 3.10+, numpy and matplotlib. The demo needs a browser; the parity check also needs node.

## Limits

- **Everything is a model.** No motor, drive or bench was involved. The motor parameters are example sets written for the tool. Replace them with your own before believing any number.
- **Field weakening is steady state.** It solves the dq voltage equations at each speed; there is
  no controller behind the id it reports, no saturation (L is a constant, and saturation is what
  limits real field weakening), and no thermal limit on holding id continuously.
- **Linear dq model only.** No magnetic saturation, no temperature. The default simulation is the q axis alone; `two_axis=True` puts the d axis and the cross terms in, and the section above measures what the single-axis default misses. A real motor at high current has a different inductance than the one you typed in.
- **No PWM detail.** The control period is modelled as a zero-order hold plus a transport delay. Ripple, dead time, device drops and switching noise are not in it.
- **The sensing model is one knob.** Current-sense noise is Gaussian with an assumed level and the
  filter is first order; quantisation and the observer's own dynamics are absent, so the real loop is
  still a little worse than this one. The speed loop can be handed a delay in whole loop periods
  (`speed_delay_steps`, and `cascade --delay-sweep` measures what it costs), but that is a pure
  transport delay, not an encoder or an observer: neither is modelled, and the current loop's own
  feedback path still has none.
- **One operating point.** The gains are designed for one bandwidth at one bus voltage; nothing here adapts them as the bus sags or the motor heats.
- **The margins are analytic, the overshoot is simulated.** They agree in shape, not to the degree: the 1 kHz design predicts 54 degrees and still overshoots 31%, because the simulation also contains the sampling and the voltage limit.
- **The autotune recording is synthetic.** It is made by the same first-order model that is then
  fitted to it, so the errors in that section are a floor, not an accuracy claim for a real winding:
  saturation, temperature and a d axis are all absent from the recording.
- **The fit trusts the commanded voltage.** It divides by the voltage the drive thinks it applied. A
  bus 5% above that reads as 4.8% low resistance, with no other symptom to give it away.
- **The speed loop treats the inner loop as a first-order lag.** That is a fair model at the 10:1
  design rule and a poor one at 1:1, where the margin drops to 24 degrees; the cascade section
  reports both the margin and what the simulation does, and they do not agree about how much it
  matters on this plant.
- **A current limit on the current is not a guarantee.** `current_limit_a` holds the current at the
  rating once it gets there, but the peak is set by `vmax * Td / L` above the limit, which for this
  winding is 10.9 A. Limiting the reference is a different guarantee: it bounds what the loop is
  asked for, not what it delivers.

## Licence

Code licence: not chosen yet. Until one is added, the code is not licensed for reuse.

No third-party data is used or redistributed: the parameter sets are written in `focsim/motor.py` and the results come from this repository's own simulation.

## Layout

```
focsim/motor.py         example motor parameter sets and the unit convention
focsim/loops.py         PI design, loop transfer functions, margins, bandwidth
focsim/sim.py           discrete-time current loop and speed loop simulation
focsim/cascade.py       what the speed/current bandwidth ratio costs, in margin and in time
focsim/coupling.py         both axes with the cross terms, to measure what the single axis misses
focsim/metrics.py       rise time, overshoot, settling, load dip
focsim/sensing.py       current-sense noise and what the feedback filter costs
focsim/fieldweakening.py  speed a negative d-axis current buys, from the dq voltage equations
focsim/autotune.py      R and L from a recorded voltage step, and the design that comes out of it
focsim/__main__.py      CLI: design, report, tune, coupling, sensing, fieldweakening, autotune, cascade
tests/test_focsim.py    runs without pytest
tools/make_figures.py   rebuilds every README figure from results/
tools/build_demo.py     builds demo/index.html from engine.js and the presets
tools/parity_check.py   compares the browser engine against the Python package
results/                design table, sweep, windup experiment, figures
docs/                   the block diagram in the header
demo/index.html         the interactive page, no build step
demo/coupling.js        the coupled dq model in the browser, checked against Python by the parity script
```
