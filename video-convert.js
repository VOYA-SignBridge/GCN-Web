import { FFmpeg } from "@ffmpeg/ffmpeg";
import { fetchFile } from "@ffmpeg/util";
import coreURL from "@ffmpeg/core?url";
import wasmURL from "@ffmpeg/core/wasm?url";

// Loaded only when the browser cannot decode the selected video. The single
// thread core works on static GitHub Pages without cross-origin isolation.
export async function convertVideoInBrowser(file, onStatus, signal) {
  if (file.size > 128 * 1024 * 1024) {
    throw new Error("Video vượt 128 MB; thiết bị có thể không đủ bộ nhớ để tự chuyển codec.");
  }
  const ffmpeg = new FFmpeg();
  const onProgress = ({ progress }) => {
    if (Number.isFinite(progress) && progress >= 0 && progress <= 1) {
      onStatus(`Đang chuyển video sang H.264: ${Math.round(progress * 100)}%`);
    }
  };
  ffmpeg.on("progress", onProgress);
  try {
    onStatus("Đang tải bộ chuyển đổi video (~32 MB)...");
    await ffmpeg.load({ coreURL, wasmURL }, { signal });
    if (signal?.aborted) throw new DOMException("Đã hủy chuyển video.", "AbortError");
    onStatus("Đang đọc video để chuyển codec...");
    await ffmpeg.writeFile("input.mp4", await fetchFile(file), { signal });
    const exitCode = await ffmpeg.exec([
      "-i", "input.mp4", "-an", "-c:v", "libx264", "-preset", "ultrafast",
      "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
      "output.mp4",
    ], -1, { signal });
    if (exitCode !== 0) throw new Error(`FFmpeg không chuyển được video (mã ${exitCode}).`);
    const bytes = await ffmpeg.readFile("output.mp4", undefined, { signal });
    if (!(bytes instanceof Uint8Array) || !bytes.byteLength) {
      throw new Error("FFmpeg không tạo được video H.264.");
    }
    onStatus("Đã chuyển codec, đang đọc lại video...");
    return new Blob([bytes], { type: "video/mp4" });
  } finally {
    ffmpeg.off("progress", onProgress);
    ffmpeg.terminate();
  }
}
