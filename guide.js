export function guideFrameAt(clip, elapsedMs) {
  if (!Array.isArray(clip?.frames) || !clip.frames.length) return null;
  const duration = Math.max(1, Number(clip.duration_ms) || clip.frames.length * 80);
  const time = ((elapsedMs % duration) + duration) % duration;
  return clip.frames[Math.min(clip.frames.length - 1,
    Math.floor(time / duration * clip.frames.length))];
}
