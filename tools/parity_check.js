/* Replay the committed noiseless reference in the browser engine and report the disagreement.
 *
 * The page runs demo/engine.js; the Python package produces results/parity_frames.json. This is the
 * check that keeps them the same twin. Run it with node: exit code 0 means every channel is inside
 * tolerance, 1 means one is not.
 */
"use strict";

const fs = require("fs");
const path = require("path");
const engine = require(path.join(__dirname, "..", "demo", "engine.js"));

const ref = JSON.parse(fs.readFileSync(
  path.join(__dirname, "..", "results", "parity_frames.json"), "utf8"));

const COL = {};
ref.columns.forEach((name, i) => { COL[name] = i; });

const twin = new engine.Twin({fault: ref.fault, noise: {encoder: 0, current: 0, vacuum: 0, belt: 0}});
const diag = new engine.Diagnostics(ref.baseline);

const channels = {
  q1: {tol: 1e-6, worst: 0}, q2: {tol: 1e-6, worst: 0},
  i1: {tol: 1e-4, worst: 0}, i2: {tol: 1e-4, worst: 0},
  im1: {tol: 1e-4, worst: 0}, im2: {tol: 1e-4, worst: 0},
  vac: {tol: 1e-6, worst: 0}, belt: {tol: 1e-6, worst: 0},
  part_x: {tol: 1e-6, worst: 0}, tool_x: {tol: 1e-6, worst: 0}, tool_z: {tol: 1e-6, worst: 0},
  stat: {tol: 1e-3, worst: 0},
};

const frames = [];
const sampleDt = 1.0 / engine.SENSOR_HZ;
let nextSample = 0.0;
const steps = Math.round(ref.seconds / engine.DT);
for (let k = 0; k < steps; k++) {
  twin.step();
  if (twin.t >= nextSample) {
    frames.push(twin.frame());
    nextSample += sampleDt;
  }
}

let phaseMismatch = 0;
const n = Math.min(frames.length, ref.rows.length);
for (let k = 0; k < n; k++) {
  const f = frames[k];
  diag.update(f);
  const row = ref.rows[k];
  const mine = {
    q1: f.q[0], q2: f.q[1], i1: f.i[0], i2: f.i[1], im1: f.i_model[0], im2: f.i_model[1],
    vac: f.vacuum_kpa, belt: f.belt_mps, part_x: f.part_x, tool_x: f.tool[0], tool_z: f.tool[1],
    stat: diag.stat,
  };
  for (const name of Object.keys(channels)) {
    channels[name].worst = Math.max(channels[name].worst, Math.abs(mine[name] - row[COL[name]]));
  }
  if (engine.PHASES.indexOf(f.phase) !== row[COL.phase]) phaseMismatch++;
}

let failed = false;
console.log("parity: " + n + " frames of " + ref.rows.length + " replayed");
for (const name of Object.keys(channels)) {
  const c = channels[name];
  const ok = c.worst <= c.tol;
  failed = failed || !ok;
  console.log("  " + name.padEnd(7) + " max |diff| " + c.worst.toExponential(2)
              + "  tol " + c.tol.toExponential(1) + (ok ? "" : "  FAIL"));
}
console.log("  phase   mismatches " + phaseMismatch + (phaseMismatch ? "  FAIL" : ""));
if (frames.length !== ref.rows.length) {
  console.log("  frame count " + frames.length + " vs " + ref.rows.length + "  FAIL");
  failed = true;
}
process.exit(failed || phaseMismatch ? 1 : 0);
