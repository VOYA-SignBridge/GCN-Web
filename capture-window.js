import { encodeCameraFrame } from "./preprocess.js";

// The ViSign32 extractor samples 32 positions across the complete clip and
// preserves missing-hand frames as zeros. Start when a hand first appears, then
// keep every sampled camera observation until this word's window is complete.
export function appendViSign32Observation(frames, assigned, width, height, target = 30, pose = null) {
  if (!Array.isArray(frames) || !Number.isInteger(target) || target < 2) {
    throw new Error("Cửa sổ ViSign32 không hợp lệ.");
  }
  if (frames.length >= target) return false;
  const visible = Boolean(assigned.left || assigned.right);
  if (!visible && frames.length === 0) return false;
  const hand = encodeCameraFrame(assigned, width, height);
  if (pose !== null && (!Array.isArray(pose) || pose.length !== 24)) throw new Error("Pose phải có 24 giá trị.");
  frames.push(pose === null ? hand : hand.concat(pose));
  return true;
}

export function countViSign32Detected(frames) {
  return frames.reduce((count, frame) => count + (frame.slice(0, 126).some((coordinate) => coordinate !== 0) ? 1 : 0), 0);
}
