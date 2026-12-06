// Mirrors VOYA's hands126_v1 normalization on 60 raw MediaPipe frames.
export function normalizeFrames(rawFrames) {
  if (!Array.isArray(rawFrames) || rawFrames.length !== 60) {
    throw new Error("Cần đúng 60 frame camera.");
  }
  const output = new Float32Array(60 * 126);
  for (let frameIndex = 0; frameIndex < 60; frameIndex++) {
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
