import test from "node:test";
import assert from "node:assert/strict";
import { encodePoseFrame, normalizePoseFrames, poseOverlayPoints } from "../pose-preprocess.js";
import { cameraFrameTransform } from "../preprocess.js";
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

test("pose overlay uses the camera's 16:9 letterbox and skips unreliable joints", () => {
  const landmarks = Array.from({ length: 33 }, () => ({ x: .5, y: .5, visibility: 0 }));
  landmarks[11] = { x: .4, y: .3, visibility: 1 };
  landmarks[12] = { x: .6, y: .3, visibility: 1 };
  landmarks[13] = { x: .35, y: .45, visibility: 1 };
  landmarks[14] = { x: .65, y: .45, visibility: 1 };
  landmarks[15] = { x: .3, y: .6, visibility: .2 };
  landmarks[16] = { x: .7, y: .6, visibility: 1 };
  landmarks[23] = { x: .45, y: .7, visibility: 1 };
  landmarks[24] = { x: .55, y: .7, visibility: 1 };
  const width = 720, height = 1280;
  const transform = cameraFrameTransform(width, height);
  const points = poseOverlayPoints({ landmarks: [landmarks] }, width, height);
  assert.equal(points.length, 8);
  assert.ok(Math.abs(points[0].x - (.4 * transform.xScale + transform.xOffset)) < 1e-6);
  assert.ok(Math.abs(points[0].y - (.3 * transform.yScale + transform.yOffset)) < 1e-6);
  assert.equal(points[4], null);
  landmarks[12].visibility = .1;
  assert.deepEqual(poseOverlayPoints({ landmarks: [landmarks] }, width, height), []);
});

test("32 hand-pose frames produce one 4800-value model input", () => {
  const frames = Array.from({ length: 32 }, () => Array(126).fill(0).concat(Array(24).fill(1)));
  const output = normalizePoseFrames(frames);
  assert.equal(output.length, 32 * 150);
  assert.ok(output.subarray(0, 126).every((value) => value === 0));
  assert.ok(output.subarray(126, 150).every((value) => value === 1));
});
