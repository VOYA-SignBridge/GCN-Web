let filesetPromise;

export async function createTasksPoseDetector(assetsRoot) {
  const { FilesetResolver, PoseLandmarker } = await import("@mediapipe/tasks-vision");
  filesetPromise ||= FilesetResolver.forVisionTasks(`${assetsRoot}wasm`);
  const vision = await filesetPromise;
  return PoseLandmarker.createFromOptions(vision, {
    baseOptions: { modelAssetPath: `${assetsRoot}pose_landmarker_lite.task`, delegate: "CPU" },
    runningMode: "IMAGE", numPoses: 1,
    minPoseDetectionConfidence: 0.5,
    minPosePresenceConfidence: 0.5,
    minTrackingConfidence: 0.5,
  });
}
