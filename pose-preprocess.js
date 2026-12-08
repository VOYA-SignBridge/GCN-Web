import { cameraFrameTransform, normalizeFrames } from "./preprocess.js";

export const POSE_VERSION = "upper_body8_shoulder_relative_xy_visibility_v1";
const JOINTS = [11, 12, 13, 14, 15, 16, 23, 24];

// Keep the overlay in the same letterboxed 16:9 coordinate space as hands.
// Null points are not drawn when MediaPipe marks a joint as unreliable.
export function poseOverlayPoints(result, width, height) {
  const landmarks = result?.landmarks?.[0];
  if (!landmarks || landmarks.length < 25) return [];
  const left = landmarks[11], right = landmarks[12];
  if (Math.min(left.visibility, right.visibility) < 0.5) return [];
  const { xScale, yScale, xOffset, yOffset } = cameraFrameTransform(width, height);
  const span = Math.abs(left.x - right.x) * xScale;
  if (!Number.isFinite(span) || span < 0.02) return [];
  return JOINTS.map((index) => {
    const point = landmarks[index];
    if (!(point.visibility >= 0.5) || ![point.x, point.y, point.visibility].every(Number.isFinite)) {
      return null;
    }
    const x = xOffset + point.x * xScale;
    const y = yOffset + point.y * yScale;
    return x >= 0 && x <= 1 && y >= 0 && y <= 1 ? { x, y } : null;
  });
}

export function encodePoseFrame(result, width, height) {
  const out = new Float32Array(24);
  const landmarks = result?.landmarks?.[0];
  if (!landmarks || landmarks.length < 25) return Array.from(out);
  const left = landmarks[11], right = landmarks[12];
  if (Math.min(left.visibility, right.visibility) < 0.5) return Array.from(out);
  const { xScale, yScale, xOffset, yOffset } = cameraFrameTransform(width, height);
  const centerX = xOffset + (left.x + right.x) * xScale / 2;
  const centerY = yOffset + (left.y + right.y) * yScale / 2;
  const span = Math.abs(left.x - right.x) * xScale;
  if (![centerX, centerY, span].every(Number.isFinite) || span < 0.02) return Array.from(out);
  JOINTS.forEach((index, position) => {
    const point = landmarks[index];
    if (!(point.visibility >= 0.5) || ![point.x, point.y, point.visibility].every(Number.isFinite)) return;
    const offset = position * 3;
    out[offset] = Math.max(-5, Math.min(5, (xOffset + point.x * xScale - centerX) / span));
    out[offset + 1] = Math.max(-5, Math.min(5, (yOffset + point.y * yScale - centerY) / span));
    out[offset + 2] = point.visibility;
  });
  return Array.from(out);
}

export function normalizePoseFrames(frames, frameCount = 32) {
  if (frames.length !== frameCount || frames.some((frame) => frame.length !== 150)) {
    throw new Error("Cần đúng 32 mốc tay và thân trên (150 giá trị/mốc).");
  }
  const hands = normalizeFrames(frames.map((frame) => frame.slice(0, 126)), frameCount);
  const combined = new Float32Array(frameCount * 150);
  for (let index = 0; index < frameCount; index++) {
    combined.set(hands.subarray(index * 126, (index + 1) * 126), index * 150);
    combined.set(frames[index].slice(126), index * 150 + 126);
  }
  if (!combined.every(Number.isFinite)) throw new Error("Pose chứa giá trị không hợp lệ.");
  return combined;
}
