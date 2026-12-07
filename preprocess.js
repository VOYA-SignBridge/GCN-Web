// ViSign extraction maps native landmarks to this canvas before normalization.
// VOYA's 16:9 camera capture uses the same coordinates without any change.
const TRAINING_WIDTH = 1280;
const TRAINING_HEIGHT = 720;

export function cameraCoverCrop(width, height, targetWidth, targetHeight) {
  if (![width, height, targetWidth, targetHeight].every((value) => Number.isFinite(value) && value > 0)) {
    throw new Error("Kích thước camera không hợp lệ.");
  }
  const sourceAspect = width / height;
  const targetAspect = targetWidth / targetHeight;
  if (sourceAspect > targetAspect) {
    const cropWidth = height * targetAspect;
    return { x: (width - cropWidth) / 2, y: 0, width: cropWidth, height };
  }
  const cropHeight = width / targetAspect;
  return { x: 0, y: (height - cropHeight) / 2, width, height: cropHeight };
}

export function cameraFrameTransform(width, height) {
  if (!(width > 0 && height > 0 && Number.isFinite(width) && Number.isFinite(height))) {
    throw new Error("Kích thước camera không hợp lệ.");
  }
  const scale = Math.min(TRAINING_WIDTH / width, TRAINING_HEIGHT / height);
  const newWidth = Math.min(TRAINING_WIDTH, Math.max(1, Math.round(width * scale)));
  const newHeight = Math.min(TRAINING_HEIGHT, Math.max(1, Math.round(height * scale)));
  const xScale = newWidth / TRAINING_WIDTH;
  const yScale = newHeight / TRAINING_HEIGHT;
  const xOffset = Math.floor((TRAINING_WIDTH - newWidth) / 2) / TRAINING_WIDTH;
  const yOffset = Math.floor((TRAINING_HEIGHT - newHeight) / 2) / TRAINING_HEIGHT;
  return { xScale, yScale, xOffset, yOffset };
}

export function encodeCameraFrame(assigned, width, height) {
  const { xScale, yScale, xOffset, yOffset } = cameraFrameTransform(width, height);
  const vector = new Float32Array(126);
  for (const [side, offset] of [["left", 0], ["right", 63]]) {
    const points = assigned[side];
    if (!points) continue;
    for (let index = 0; index < 21; index++) {
      const point = points[index];
      const base = offset + index * 3;
      vector[base] = Number.isFinite(point.x) ? point.x * xScale + xOffset : 0;
      vector[base + 1] = Number.isFinite(point.y) ? point.y * yScale + yOffset : 0;
      // The ViSign extractor scales raw z with the letterbox image scale.
      // hands126_v1 leaves this scaled z untouched during normalization.
      vector[base + 2] = Number.isFinite(point.z) ? point.z * xScale : 0;
    }
  }
  return Array.from(vector);
}

// Mirrors VOYA's hands126_v1 normalization on each raw MediaPipe frame.
export function normalizeFrames(rawFrames, frameCount = 60) {
  if (!Number.isInteger(frameCount) || ![32, 60].includes(frameCount)
      || !Array.isArray(rawFrames) || rawFrames.length !== frameCount) {
    throw new Error(`Cần đúng ${frameCount} frame camera.`);
  }
  const output = new Float32Array(frameCount * 126);
  for (let frameIndex = 0; frameIndex < frameCount; frameIndex++) {
    const raw = rawFrames[frameIndex];
    if (!Array.isArray(raw) || raw.length !== 126) throw new Error("Khung dữ liệu không đủ 126 tọa độ.");
    for (const handOffset of [0, 63]) {
      let occupied = false;
      for (let value = 0; value < 63; value++) {
        if (raw[handOffset + value] !== 0) { occupied = true; break; }
      }
      if (!occupied) continue;
      const wristX = raw[handOffset];
      const wristY = raw[handOffset + 1];
      const points = new Float32Array(63);
      let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
      for (let joint = 0; joint < 21; joint++) {
        const base = joint * 3;
        const x = Math.fround(raw[handOffset + base] - wristX);
        const y = Math.fround(raw[handOffset + base + 1] - wristY);
        points[base] = x;
        points[base + 1] = y;
        points[base + 2] = raw[handOffset + base + 2];
        if (Math.hypot(x, y) > 1e-6) {
          minX = Math.min(minX, x); maxX = Math.max(maxX, x);
          minY = Math.min(minY, y); maxY = Math.max(maxY, y);
        }
      }
      const scale = Math.max(maxX - minX, maxY - minY);
      for (let joint = 0; joint < 21; joint++) {
        const base = joint * 3;
        const target = frameIndex * 126 + handOffset + base;
        output[target] = scale > 1e-6 && Number.isFinite(scale) ? points[base] / scale : points[base];
        output[target + 1] = scale > 1e-6 && Number.isFinite(scale) ? points[base + 1] / scale : points[base + 1];
        output[target + 2] = points[base + 2];
      }
    }
  }
  if (!output.every(Number.isFinite)) throw new Error("Keypoint camera chứa giá trị không hợp lệ.");
  return output;
}
