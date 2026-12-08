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

// Keep this paired with compare_visign_hand_anchors.py::anchored, which made
// the training features for voya_wrist_anchor_400ms_v1. Wrist distances use
// raw MediaPipe coordinates, before the 16:9 letterbox transform.
export function createAnchoredHandAssigner() {
  const anchors = {};
  const maxAgeMs = 400;
  const matchRadius = 0.28;
  const soloRadius = 0.55;
  const swapMargin = 0.06;
  const distance = (first, second) =>
    Math.hypot(first.x - second.x, first.y - second.y);

  return (results, timeMs) => {
    const landmarks = results.landmarks || results.multiHandLandmarks || [];
    const handedness = results.handedness || results.multiHandedness || [];
    const detections = landmarks.flatMap((points, index) => {
      const category = Array.isArray(handedness[index]) ? handedness[index][0] : handedness[index];
      const side = { Left: "right", Right: "left" }[category?.categoryName || category?.label];
      if (points?.length !== 21 || !side || !points.every((point) =>
        Number.isFinite(point.x) && Number.isFinite(point.y) && Number.isFinite(point.z))) return [];
      return [{ points, side, score: category.score, wrist: points[0] }];
    });
    if (!detections.length) return {};
    const left = anchors.left && timeMs - anchors.left.timeMs <= maxAgeMs ? anchors.left : null;
    const right = anchors.right && timeMs - anchors.right.timeMs <= maxAgeMs ? anchors.right : null;
    let assigned = {};
    if (detections.length === 1) {
      const only = detections[0];
      if (left && !right && distance(only.wrist, left.point) <= soloRadius) {
        assigned = { left: only };
      } else if (right && !left && distance(only.wrist, right.point) <= soloRadius) {
        assigned = { right: only };
      } else {
        const toLeft = left ? distance(only.wrist, left.point) : Infinity;
        const toRight = right ? distance(only.wrist, right.point) : Infinity;
        if (Math.min(toLeft, toRight) <= matchRadius && toLeft + swapMargin < toRight) {
          assigned = { left: only };
        } else if (Math.min(toLeft, toRight) <= matchRadius && toRight + swapMargin < toLeft) {
          assigned = { right: only };
        } else assigned = { [only.side]: only };
      }
    } else {
      const [first, second] = detections.sort((a, b) => b.score - a.score).slice(0, 2);
      if (left && right) {
        const keep = distance(first.wrist, left.point) + distance(second.wrist, right.point);
        const swap = distance(first.wrist, right.point) + distance(second.wrist, left.point);
        if (Math.abs(keep - swap) > swapMargin) {
          assigned = keep < swap ? { left: first, right: second } : { left: second, right: first };
        }
      }
      if (!assigned.left && !assigned.right) {
        if (first.side === "right") assigned = { left: second, right: first };
        else if (first.side === "left") assigned = { left: first, right: second };
        else assigned = first.wrist.x <= second.wrist.x
          ? { left: first, right: second } : { left: second, right: first };
      }
    }
    for (const side of ["left", "right"]) {
      if (assigned[side]) anchors[side] = { point: assigned[side].wrist, timeMs };
    }
    return Object.fromEntries(Object.entries(assigned).map(([side, item]) => [side, item.points]));
  };
}
