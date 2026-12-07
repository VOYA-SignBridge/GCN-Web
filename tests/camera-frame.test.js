import test from "node:test";
import assert from "node:assert/strict";

import { cameraCoverCrop, cameraFrameTransform, encodeCameraFrame, normalizeFrames } from "../preprocess.js";

function close(actual, expected) {
  assert.ok(Math.abs(actual - expected) < 1e-6, `${actual} != ${expected}`);
}

function handInPixels(width, height) {
  const points = Array.from({ length: 21 }, () => ({ x: 100 / width, y: 100 / height, z: 0 }));
  points[5] = { x: 150 / width, y: 100 / height, z: 0.02 };
  points[17] = { x: 100 / width, y: 150 / height, z: 0.02 };
  return { left: points };
}

test("16:9 camera landmarks keep their original coordinates", () => {
  const hand = handInPixels(1280, 720);
  const encoded = encodeCameraFrame(hand, 1280, 720);
  close(encoded[0], hand.left[0].x);
  close(encoded[1], hand.left[0].y);
  close(encoded[5 * 3 + 2], 0.02);
  assert.ok(encoded.slice(63).every((value) => value === 0));
});

test("portrait hand landmarks align with the 16:9 camera view", () => {
  const width = 720, height = 1280;
  const point = { x: 0.25, y: 0.4, z: 0.01 };
  const hand = { left: Array.from({ length: 21 }, () => point) };
  const transform = cameraFrameTransform(width, height);
  const encoded = encodeCameraFrame(hand, width, height);
  close(encoded[0], point.x * transform.xScale + transform.xOffset);
  close(encoded[1], point.y * transform.yScale + transform.yOffset);
  close(encoded[2], point.z * transform.xScale);
  close(transform.xScale, 405 / 1280);
  close(transform.xOffset, 437 / 1280);
});

test("portrait camera crops to a centered horizontal 16:9 image", () => {
  const crop = cameraCoverCrop(720, 1280, 960, 540);
  close(crop.x, 0);
  close(crop.y, 437.5);
  close(crop.width, 720);
  close(crop.height, 405);
  close(crop.width / crop.height, 16 / 9);
});

test("landscape camera keeps its full 16:9 image", () => {
  assert.deepEqual(cameraCoverCrop(1280, 720, 960, 540),
    { x: 0, y: 0, width: 1280, height: 720 });
});

test("portrait and 4:3 cameras preserve hand shape after 16:9 mapping", () => {
  function normalized(width, height) {
    const frame = encodeCameraFrame(handInPixels(width, height), width, height);
    return normalizeFrames(Array.from({ length: 60 }, () => frame));
  }
  const reference = normalized(1280, 720);
  for (const [width, height] of [[720, 1280], [640, 480]]) {
    const actual = normalized(width, height);
    for (const index of [5 * 3, 5 * 3 + 1, 17 * 3, 17 * 3 + 1]) {
      close(actual[index], reference[index]);
    }
  }
});

test("hands126_v1 normalizes a 32-frame sequence for the new ViSign models", () => {
  const raw = encodeCameraFrame(handInPixels(1280, 720), 1280, 720);
  const result = normalizeFrames(Array.from({ length: 32 }, () => raw), 32);
  assert.equal(result.length, 32 * 126);
  close(result[0], 0);
  close(result[17 * 3 + 1], 1);
  assert.ok(result.slice(63, 126).every((value) => value === 0));
});
