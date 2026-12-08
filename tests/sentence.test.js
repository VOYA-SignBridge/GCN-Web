import test from "node:test";
import assert from "node:assert/strict";
import { createSentenceComposer } from "../sentence.js";

test("sentence takes one confident prediction per gesture", () => {
  const sentence = createSentenceComposer();
  sentence.setEnabled(true);
  assert.equal(sentence.acceptPrediction({ label: "Đồng ý", confidence: 0.85 }), false);
  assert.equal(sentence.acceptPrediction({ label: "Đồng ý", confidence: 0.9 }), true);
  assert.equal(sentence.acceptPrediction({ label: "Đồng ý", confidence: 0.99 }), false);
  sentence.nextGesture();
  assert.equal(sentence.acceptPrediction({ label: "Cảm ơn", confidence: 0.91 }), true);
  assert.deepEqual(sentence.words.map((word) => word.label), ["Đồng ý", "Cảm ơn"]);
});

test("removing, clearing and toggling do not duplicate the current gesture", () => {
  const sentence = createSentenceComposer();
  sentence.setEnabled(true);
  sentence.acceptPrediction({ label: "Chào", confidence: 0.92 });
  sentence.remove(sentence.words[0].id);
  assert.equal(sentence.acceptPrediction({ label: "Chào", confidence: 0.95 }), false);
  sentence.setEnabled(false);
  sentence.setEnabled(true);
  assert.equal(sentence.acceptPrediction({ label: "Chào", confidence: 0.96 }), false);
  sentence.nextGesture();
  assert.equal(sentence.acceptPrediction({ label: "Chào", confidence: 0.96 }), true);
  sentence.nextGesture();
  sentence.clear();
  assert.equal(sentence.words.length, 0);
  assert.equal(sentence.acceptPrediction({ label: "Chào", confidence: 0.96 }), false);
  sentence.nextGesture();
  assert.equal(sentence.acceptPrediction({ label: "Cảm ơn", confidence: 0.9 }), true);
});
