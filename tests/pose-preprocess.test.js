import test from "node:test";
import assert from "node:assert/strict";
import { encodePoseFrame, normalizePoseFrames } from "../pose-preprocess.js";
import { countViSign32Detected } from "../capture-window.js";

test("pose uses shoulder width and preserves missing joints", () => {
  const landmarks = Array.from({ length: 33 }, () => ({ x: .5, y: .5, visibility: 0 }));
  landmarks[11] = { x: .4, y: .3, visibility: 1 };
  landmarks[12] = { x: .6, y: .3, visibility: 1 };
  landmarks[15] = { x: .3, y: .5, visibility: .2 };
  const pose = encodePoseFrame({ landmarks: [landmarks] }, 1280, 720);
  assert.equal(pose.length, 24);
  assert.ok(Math.abs(pose[0] + .5) < 1e-6);
  assert.ok(Math.abs(pose[3] - .5) < 1e-6);
  assert.deepEqual(pose.slice(12, 15), [0, 0, 0]);
});

test("pose-only frame is not counted as a detected hand", () => {
  const frames = [Array(126).fill(0).concat(Array(24).fill(1))];
  assert.equal(countViSign32Detected(frames), 0);
});

test("32 hand-pose frames produce one 4800-value model input", () => {
  const frames = Array.from({ length: 32 }, () => Array(126).fill(0).concat(Array(24).fill(1)));
  const output = normalizePoseFrames(frames);
  assert.equal(output.length, 32 * 150);
  assert.ok(output.subarray(0, 126).every((value) => value === 0));
  assert.ok(output.subarray(126, 150).every((value) => value === 1));
});
