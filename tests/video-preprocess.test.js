import test from "node:test";
import assert from "node:assert/strict";

import { assignVideoHands, videoSampleTimes } from "../video-preprocess.js";

test("video sampling spans one entire clip with 60 ordered timestamps", () => {
  const times = videoSampleTimes(2.4);
  assert.equal(times.length, 60);
  assert.equal(times[0], 0);
  assert.ok(times[59] < 2.4 && times[59] > 2.39);
  assert.ok(times.every((time, index) => index === 0 || time > times[index - 1]));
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
