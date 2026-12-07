import test from "node:test";
import assert from "node:assert/strict";

import { assignVideoHands, nearestResampleFrames, videoSampleTimes } from "../video-preprocess.js";

test("video sampling spans one entire clip with 60 ordered timestamps", () => {
  const times = videoSampleTimes(2.4);
  assert.equal(times.length, 60);
  assert.equal(times[0], 0);
  assert.ok(times[59] < 2.4 && times[59] > 2.39);
  assert.ok(times.every((time, index) => index === 0 || time > times[index - 1]));
});

test("ViSign32 samples the original 30 camera observations by nearest frame", () => {
  const native = Array.from({ length: 30 }, (_, index) => [index]);
  const prepared = nearestResampleFrames(native, 32);
  assert.equal(prepared.length, 32);
  assert.deepEqual(prepared.map((frame) => frame[0]),
    Array.from({ length: 32 }, (_, index) => Math.round(index * 29 / 31)));
  assert.equal(new Set(prepared).size, 30);
});

test("video hand slots follow extraction handedness and highest score", () => {
  const left = Array.from({ length: 21 }, () => ({ x: 0.2, y: 0.3, z: 0 }));
  const right = Array.from({ length: 21 }, () => ({ x: 0.8, y: 0.3, z: 0 }));
  const weak = Array.from({ length: 21 }, () => ({ x: 0.5, y: 0.3, z: 0 }));
  const assigned = assignVideoHands({
    multiHandLandmarks: [weak, left, right],
    multiHandedness: [{ label: "Right", score: 0.5 }, { label: "Right", score: 0.9 },
      { label: "Left", score: 0.8 }],
  });
  assert.equal(assigned.left, left);
  assert.equal(assigned.right, right);
});

test("video hand slots accept MediaPipe Tasks result categories", () => {
  const left = Array.from({ length: 21 }, () => ({ x: 0.2, y: 0.3, z: 0 }));
  const right = Array.from({ length: 21 }, () => ({ x: 0.8, y: 0.3, z: 0 }));
  const assigned = assignVideoHands({
    landmarks: [left, right],
    handedness: [[{ categoryName: "Right", score: 0.9 }],
      [{ categoryName: "Left", score: 0.8 }]],
  });
  assert.equal(assigned.left, left);
  assert.equal(assigned.right, right);
});
