import test from "node:test";
import assert from "node:assert/strict";
import { guideFrameAt } from "../guide.js";

test("guide frames advance and loop over the source clip duration", () => {
  const clip = { duration_ms: 400, frames: ["a", "b", "c", "d"] };
  assert.equal(guideFrameAt(clip, 0), "a");
  assert.equal(guideFrameAt(clip, 120), "b");
  assert.equal(guideFrameAt(clip, 399), "d");
  assert.equal(guideFrameAt(clip, 400), "a");
  assert.equal(guideFrameAt(clip, 520), "b");
});
