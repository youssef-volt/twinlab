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
| `i_model` | [float, float] | A | the current the twin expects with nominal parameters at the measured state |
| `resid_lp` | [float, float] | A | low-passed absolute residual between `i` and `i_model` |
| `vacuum_kpa` | float | kPa | gripper vacuum, negative when the pump is pulling |
| `belt_mps` | float | m/s | measured belt speed |
| `belt_cmd` | float | m/s | commanded belt speed |
| `part_x` | float | m | position of the part along the belt |
| `holding` | bool | - | true while the gripper carries a part |
| `tool` | [float, float] | m | tool point in the arm plane: `x` along the belt, `z` above the belt surface |
| `cycle_s` | float or null | s | duration of the last completed pick-and-place cycle |
| `cycle_n` | int | - | number of completed cycles so far |
| `attempts` | int | - | failed grasps in the current cycle |

## Units and conventions

* Joint angles are absolute, measured from the +x axis of the arm plane, counter-clockwise positive.
* Currents are motor currents at the joint after the gearbox; positive current drives positive joint
  acceleration.
* The vacuum is negative pressure relative to ambient: `-70 kPa` is a good grasp, `0` is vented.
* Every value is a sensor reading except `q_cmd`, `i_model`, `belt_cmd`, `part_x`, `cycle_s`,
  `cycle_n` and `attempts`, which come from the twin's own state.

## Exported form

`twinlab.telemetry.pack()` writes the same run as column arrays, downsampled (25 Hz by default) for
the browser:

```
{"columns": ["t", "phase", "q1", "q2", "qc1", "qc2", "i1", "i2", "im1", "im2",
             "vac", "belt", "part_x", "tool_x", "tool_z", "stat", "cycle_s", "cycle_n", "holding"],
 "phases": ["wait", "approach", ...],
 "rows": [[0.0, 0, 0.62, -1.05, ...], ...],
 "meta": {"fault": "healthy", "start_s": 0.0, "threshold": 3.0, "persist_s": 1.0}}
```

`phase` is an index into `phases`, `stat` is the detector statistic for that frame, and `cycle_s` is
`-1` before the first cycle completes. This is the structure the twin produces in either
implementation: `twinlab/telemetry.py` writes it from Python, `demo/engine.js` produces the same
object in the browser, and `demo/index.html` reads it either way. `results/parity_frames.json` is a
Python-written stream in this format, and `tools/parity_check.js` replays it through the JS twin and
compares every column; `tests/test_twinlab.py` runs that check.
