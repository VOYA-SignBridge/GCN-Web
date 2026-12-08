import test from "node:test";
import assert from "node:assert/strict";

import { appendViSign32Observation, countViSign32Detected } from "../capture-window.js";
import { nearestResampleFrames, videoSampleTimes } from "../video-preprocess.js";

const hand = Array.from({ length: 21 }, (_, index) => ({
  x: 0.2 + index * 0.001, y: 0.3, z: 0,
}));

test("ViSign32 waits for the first hand, then preserves missing-hand time slots", () => {
  const frames = [];
  assert.equal(appendViSign32Observation(frames, {}, 1280, 720), false);
  assert.equal(appendViSign32Observation(frames, { left: hand }, 1280, 720), true);
  assert.equal(appendViSign32Observation(frames, {}, 1280, 720), true);
  assert.equal(appendViSign32Observation(frames, { left: hand }, 1280, 720), true);
  assert.equal(frames.length, 3);
  assert.equal(countViSign32Detected(frames), 2);
  assert.ok(frames[1].every((coordinate) => coordinate === 0));
  assert.equal(frames[0][0], frames[2][0]);
});

test("ViSign32 keeps 30 observations and resamples their blank positions to 32", () => {
  const frames = [];
  for (let index = 0; index < 30; index++) {
    const assigned = index === 12 || index === 13 ? {} : { left: hand };
    assert.equal(appendViSign32Observation(frames, assigned, 1280, 720), true);
  }
  assert.equal(appendViSign32Observation(frames, { left: hand }, 1280, 720), false);
  assert.equal(countViSign32Detected(frames), 28);
  const resampled = nearestResampleFrames(frames, 32);
  assert.equal(resampled.length, 32);
  for (const position of [13, 14]) {
    assert.ok(resampled[position].every((coordinate) => coordinate === 0));
  }
  assert.equal(countViSign32Detected(resampled), 30);
});

test("video sample timestamps retain the full clip including an empty frame", () => {
  const times = videoSampleTimes(2.4, 32);
  assert.equal(times.length, 32);
  assert.equal(times[0], 0);
  assert.ok(times[31] > 2.39);
});
