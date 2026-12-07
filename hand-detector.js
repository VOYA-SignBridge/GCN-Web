// ViSign video and live camera use the same Hand Landmarker task asset and
// IMAGE mode as the offline ViSign extractor.
let visionFilesetPromise;

export async function createTasksHandDetector(assetsRoot) {
  const { FilesetResolver, HandLandmarker } = await import("@mediapipe/tasks-vision");
  visionFilesetPromise ||= FilesetResolver.forVisionTasks(`${assetsRoot}wasm`);
  const vision = await visionFilesetPromise;
  return HandLandmarker.createFromOptions(vision, {
    baseOptions: { modelAssetPath: `${assetsRoot}hand_landmarker.task`, delegate: "CPU" },
    runningMode: "IMAGE",
    numHands: 2,
    minHandDetectionConfidence: 0.5,
    minHandPresenceConfidence: 0.5,
    minTrackingConfidence: 0.5,
  });
}
