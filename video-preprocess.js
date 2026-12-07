// ViSign extraction samples 60 evenly spaced frames over the complete clip.
// Browser video exposes timestamps rather than frame indices, so these times
// approximate the extractor's linspace(0, frame_count - 1, 60).
export function videoSampleTimes(duration, count = 60) {
  if (!Number.isFinite(duration) || duration <= 0 || !Number.isInteger(count) || count < 2) {
    throw new Error("Video cần có thời lượng hợp lệ.");
  }
  const last = Math.max(0, duration - Math.min(0.001, duration / 1000));
  return Array.from({ length: count }, (_, index) => last * index / (count - 1));
}

// The ViSign32 training set samples 32 nearest native positions over each clip.
// Reuse the same index rule for the 30 native camera observations.
export function nearestResampleFrames(frames, count) {
  if (!Array.isArray(frames) || frames.length < 2 || !Number.isInteger(count) || count < 2) {
    throw new Error("Chuỗi frame hoặc số mốc không hợp lệ.");
  }
  return Array.from({ length: count }, (_, index) =>
    frames[Math.round(index * (frames.length - 1) / (count - 1))]);
}

// Match the extraction code: use MediaPipe's handedness for each frame,
// reversing its camera-perspective label and keeping the strongest detection
// when both detections claim the same side.
export function assignVideoHands(results) {
  const assigned = {};
  const scores = {};
  const landmarks = results.landmarks || results.multiHandLandmarks || [];
  const handedness = results.handedness || results.multiHandedness || [];
  landmarks.forEach((points, index) => {
    if (points?.length !== 21) return;
    const category = Array.isArray(handedness[index]) ? handedness[index][0] : handedness[index];
    const side = { Left: "right", Right: "left" }[category?.categoryName || category?.label];
    if (!side) return;
    const score = category?.score ?? 0;
    if (scores[side] === undefined || score > scores[side]) {
      assigned[side] = points;
      scores[side] = score;
    }
  });
  return assigned;
}
