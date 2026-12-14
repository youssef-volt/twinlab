# Telemetry interface

The twin publishes one frame per 10 ms of cell time (100 Hz). The dashboard, the detector and the
tests all consume the same frames, so this file is the contract between them.

## Frame fields

| field | type | unit | meaning |
| --- | --- | --- | --- |
| `t` | float | s | cell time since the start of the run |
| `phase` | string | - | state-machine phase: `wait`, `approach`, `descend`, `grasp`, `lift`, `transfer`, `place`, `release`, `return` |
| `phase_t` | float | s | time spent in the current phase |
| `q` | [float, float] | rad | measured joint angles (encoder, with noise and any bias) |
| `q_cmd` | [float, float] | rad | commanded joint angles from the trajectory |
| `i` | [float, float] | A | measured motor current, joint 1 then joint 2 |
| `i_model` | [float, float] | A | the current the twin expects with nominal parameters, at its own true joint state rather than the measured one |
| `resid_lp` | [float, float] | A | `abs(i - i_model)` through a first-order low pass: 0.8 of the previous frame plus 0.2 of this one, about a 45 ms time constant at 100 Hz |
| `vacuum_kpa` | float | kPa | gripper vacuum, negative when the pump is pulling |
| `belt_mps` | float | m/s | measured belt speed |
| `belt_cmd` | float | m/s | commanded belt speed |
| `part_x` | float | m | position of the part along the belt |
| `holding` | bool | - | true while the gripper carries a part |
| `tool` | [float, float] | m | tool point in the arm plane: `x` along the belt, `z` above the belt surface, from the twin's true joint state, so it carries no encoder noise or bias |
| `cycle_s` | float or null | s | duration of the last completed pick-and-place cycle |
| `cycle_n` | int | - | number of completed cycles so far |
| `attempts` | int | - | failed grasps in the current cycle |

## Units and conventions

* Joint angles are absolute, measured from the +x axis of the arm plane, counter-clockwise positive.
* Currents are motor currents at the joint after the gearbox; positive current drives positive joint
  acceleration.
* The vacuum is negative pressure relative to ambient: `-70 kPa` is a good grasp, `0` is vented.
* The sensor readings are `q`, `i`, `vacuum_kpa` and `belt_mps`. Each carries measurement noise -
  by default 2e-4 rad on the encoders, 0.03 A on the currents, 0.4 kPa on the vacuum and 0.004 m/s
  on the belt, from `twinlab.twin.Sensors` - and the fault's own contribution where it has one. The two faults differ in where that contribution
  enters: an encoder bias is added to `q` after the physics has run, so it moves `q` and nothing
  else, while a bearing fault changes the joint friction itself, so it moves the motion as well as
  the current.
* Everything else comes from the twin's own state. `phase`, `phase_t` and `holding` are the state
  machine, `q_cmd` and `belt_cmd` are the commands it was given, `part_x`, `cycle_s`, `cycle_n` and
  `attempts` are bookkeeping, and `i_model` and `tool` are the model's view of its own joint state.
  That is why `i_model` and `tool` are clean while `q` is noisy: a consumer comparing `i` against
  `i_model` is comparing a measurement against the model, not two measurements against each other.

## Exported form

`twinlab.telemetry.pack()` writes the run as column arrays, downsampled (25 Hz by default) for the
browser. The two-element fields are split into a `1` and a `2` column, and 13 of the 17 fields above
are exported: `phase_t`, `resid_lp`, `belt_cmd` and `attempts` are not, because the page does not draw
them. `stat` is not a frame field at all - it is the detector's statistic for that frame, passed in by
the caller and written as `0.0` where the caller has none:

```
{"columns": ["t", "phase", "q1", "q2", "qc1", "qc2", "i1", "i2", "im1", "im2",
             "vac", "belt", "part_x", "tool_x", "tool_z", "stat", "cycle_s", "cycle_n", "holding"],
 "phases": ["wait", "approach", ...],
 "rows": [[0.0, 0, 0.62, -1.05, ...], ...]}
```

`phase` is an index into `phases`, `stat` is the detector statistic for that frame, and `cycle_s` is
`-1` before the first cycle completes. This is the structure the twin produces in either
implementation: `twinlab/telemetry.py` writes it from Python, `demo/engine.js` produces the same
object in the browser, and `demo/index.html` reads it either way. `results/parity_frames.json` is a
Python-written stream in this format, and `tools/parity_check.js` replays it through the JS twin and
compares every column; `tests/test_twinlab.py` runs that check.
