"use strict";

import { loadLiteRt, loadAndCompile, Tensor } from "@litertjs/core";
import { cameraCoverCrop, cameraFrameTransform, encodeCameraFrame, normalizeFrames } from "./preprocess.js";
import { assignVideoHands, createAnchoredHandAssigner, nearestResampleFrames, videoSampleTimes } from "./video-preprocess.js";
import { createTasksHandDetector } from "./hand-detector.js";
import { createTasksPoseDetector } from "./pose-detector.js";
import { encodePoseFrame, normalizePoseFrames, poseOverlayPoints, POSE_VERSION } from "./pose-preprocess.js";
import { appendViSign32Observation, countViSign32Detected } from "./capture-window.js";
import { guideFrameAt } from "./guide.js";
import { createSentenceComposer } from "./sentence.js";

const publicUrl = (path) => `${import.meta.env.BASE_URL}${path.replace(/^\/+/, "")}`;
const FRAME_COUNT = 60;
const VISIGN_NATIVE_FRAME_COUNT = 30;
const FRAME_INTERVAL_MS = 33;
// ViSign source clips are 30 frames (median ~12.34 fps), each repeated during
// extraction to form the 60-frame training sequence.
const VISIGN_FRAME_INTERVAL_MS = 80;
const PREDICT_INTERVAL_MS = 300;
const CAMERA_IDEAL_WIDTH = 960;
const CAMERA_IDEAL_HEIGHT = 540;
const DISPLAY_CONFIDENCE_THRESHOLD = 0.85;
const MODEL_REFRESH_MS = 15000;
const NO_HAND_RESET_FRAMES = 5;
const HAND_MATCH_RADIUS = 0.28;
const HAND_SOLO_RADIUS = 0.55;
const HAND_ANCHOR_MAX_AGE_MS = 400;
const HAND_AMBIGUITY_MARGIN = 0.015;
const ANCHORED_HAND_ASSIGNMENT = "voya_wrist_anchor_400ms_v1";
const HAND_CHAINS = [
  [0, 1, 2, 3, 4],
  [0, 5, 6, 7, 8],
  [0, 9, 10, 11, 12],
  [0, 13, 14, 15, 16],
  [0, 17, 18, 19, 20],
];

const el = (id) => document.getElementById(id);
const video = el("camera");
const canvas = el("skeleton");
const context = canvas.getContext("2d");
const cameraFrame = document.createElement("canvas");
cameraFrame.width = CAMERA_IDEAL_WIDTH;
cameraFrame.height = CAMERA_IDEAL_HEIGHT;
const cameraFrameContext = cameraFrame.getContext("2d");
const runSelect = el("runSelect");
const modelSelect = el("modelSelect");
const cameraButton = el("cameraButton");
const nextWordButton = el("nextWordButton");
const videoFile = el("videoFile");
const uploadButton = el("uploadButton");
const cameraTab = el("cameraTab");
const guideTab = el("guideTab");
const guideSearch = el("guideSearch");
const hideGuideButton = el("hideGuideButton");
const sentenceToggle = el("sentenceToggle");
const clearSentenceButton = el("clearSentenceButton");
const sentenceComposer = createSentenceComposer(DISPLAY_CONFIDENCE_THRESHOLD);

let models = [];
let runs = [];
let loadingModels = false;
let catalogError = false;
let runtimePromise = null;
let compiledModels = new Map();
let activeModel = null;
let activeModelId = null;
let activeModelHash = null;
let activeLabels = null;
let activeInputFrames = FRAME_COUNT;
let activeInputDim = 126;
let activeHandAssignment = "per_frame_mediapipe_handedness";
let modelLoadToken = 0;
let hands = null;
let poses = null;
let cameraUsesTasks = false;
let stream = null;
let sourceWidth = 0;
let sourceHeight = 0;
let running = false;
let sending = false;
let predicting = false;
let rafId = 0;
let videoFrameCallbackId = 0;
let videoFrameCallbackActive = false;
let generation = 0;
let lastFrameAt = 0;
let recentCameraFrames = [];
let recentFrameTimes = [];
let recentDetectionMs = [];
let lastPredictAt = 0;
let noHandStreak = 0;
let ambiguousHandStreak = 0;
let frames = [];
let anchors = {};
let cameraAnchoredAssigner = createAnchoredHandAssigner();
let activeHand = null;
let soloSwitchCandidate = null;
let soloSwitchStreak = 0;
let wordPhase = "collecting";
let uploadToken = 0;
let uploadJob = null;
let uploadedUrl = null;
let uploadAbortController = null;
let currentView = "camera";
let guideCatalog = null;
let guideClip = null;
let guideStartedAt = 0;
let guideLoadToken = 0;
const guideCache = new Map();
let guideCameraStop = Promise.resolve();

function stopGuide() {
  guideClip = null;
  el("guideControls").hidden = true;
}

function switchView(view) {
  currentView = view;
  const isGuide = view === "guide";
  cameraTab.classList.toggle("active", !isGuide);
  guideTab.classList.toggle("active", isGuide);
  cameraTab.setAttribute("aria-selected", String(!isGuide));
  guideTab.setAttribute("aria-selected", String(isGuide));
  el("cameraView").hidden = isGuide;
  el("sentencePanel").hidden = isGuide;
  el("uploadPanel").hidden = isGuide;
  el("guideView").hidden = !isGuide;
  if (isGuide) {
    stopGuide();
    if (running) guideCameraStop = stopCamera();
    if (uploadJob) cancelUpload();
    void loadGuides();
  }
}

function renderGuideClasses() {
  const labels = activeLabels || [];
  const filter = guideSearch.value.trim().toLocaleLowerCase("vi");
  const grid = el("guideClasses");
  grid.replaceChildren();
  labels.forEach((label, index) => {
    const name = label.label_original;
    if (!name.toLocaleLowerCase("vi").includes(filter)) return;
    const sample = guideCatalog?.samples?.[index];
    const button = document.createElement("button");
    button.type = "button";
    button.className = "guide-class";
    button.disabled = !sample;
    const title = document.createElement("strong");
    title.textContent = name;
    const detail = document.createElement("small");
    detail.textContent = sample
      ? `Mẫu đúng · softmax ${(sample.top1_confidence * 100).toFixed(1)}%`
      : guideCatalog ? "Chưa có clip train dự đoán đúng" : "Chưa có mẫu cho model này";
    button.append(title, detail);
    if (sample) button.addEventListener("click", () => void chooseGuide(index));
    grid.append(button);
  });
}

async function loadGuides() {
  const model = models.find((item) => item.id === modelSelect.value);
  const token = ++guideLoadToken;
  guideCatalog = null;
  renderGuideClasses();
  if (!model || !activeLabels) {
    el("guideStatus").textContent = "Đang tải model và danh sách nhãn...";
    return;
  }
  if (model.scope === "alphabet") {
    el("guideStatus").textContent = "Model bảng chữ cái chưa có video train gốc để tạo khung xương hướng dẫn. Các nhãn vẫn được liệt kê bên dưới.";
    return;
  }
  el("guideStatus").textContent = `Đang tìm mẫu hướng dẫn cho ${model.title}...`;
  const key = `${model.id}:${model.sha256}`;
  try {
    let data = guideCache.get(key);
    if (!data) {
      const response = await fetch(publicUrl(`guides/${model.id}/guides.json`), { cache: "no-store" });
      if (!response.ok) throw new Error(`Chưa có mẫu hướng dẫn cho model này (${response.status}).`);
      data = await response.json();
      if (data.schema_version !== 1 || data.model_id !== model.id ||
          data.model_sha256 !== model.sha256 ||
          data.frame_count !== model.input_shape?.[1] ||
          data.coordinate_space !== "letterboxed_16x9_normalized_xy" ||
          !Array.isArray(data.samples) || data.samples.length !== activeLabels.length ||
          !Array.isArray(data.labels) || data.labels.length !== activeLabels.length ||
          data.labels.some((name, index) => name !== activeLabels[index].label_original)) {
        throw new Error("Mẫu hướng dẫn không khớp model hoặc nhãn hiện tại.");
      }
      guideCache.set(key, data);
    }
    if (token !== guideLoadToken || modelSelect.value !== model.id) return;
    guideCatalog = data;
    const available = data.samples.filter(Boolean).length;
    el("guideStatus").textContent = `${model.title} · ${available}/${activeLabels.length} nhãn có clip train được dự đoán đúng. Chọn nhãn để mở camera.`;
    renderGuideClasses();
  } catch (error) {
    if (token !== guideLoadToken || modelSelect.value !== model.id) return;
    el("guideStatus").textContent = error.message || String(error);
    renderGuideClasses();
  }
}

async function chooseGuide(index) {
  const model = models.find((item) => item.id === modelSelect.value);
  const sample = guideCatalog?.samples?.[index];
  if (!model || !sample || !Array.isArray(sample.frames) || !sample.frames.length) return;
  guideClip = sample;
  guideStartedAt = performance.now();
  el("guideActiveLabel").textContent = `Khung hồng: ${sample.label}`;
  el("guideControls").hidden = false;
  switchView("camera");
  el("cameraView").scrollIntoView({ behavior: "smooth", block: "start" });
  await guideCameraStop;
  if (uploadJob) await uploadJob;
  if (uploadedUrl) releaseUploadedVideo();
  if (!running) await startCamera();
}

function renderSentence() {
  const words = sentenceComposer.words;
  const container = el("sentenceWords");
  if (!words.length) {
    const empty = document.createElement("p");
    empty.className = "sentence-empty";
    empty.textContent = "Các từ được nhận diện sẽ xuất hiện ở đây.";
    container.replaceChildren(empty);
  } else {
    container.replaceChildren(...words.map((word, index) => {
      const card = document.createElement("div");
      card.className = "sentence-word";
      card.setAttribute("role", "listitem");
      const label = document.createElement("span");
      label.textContent = word.label;
      const remove = document.createElement("button");
      remove.type = "button";
      remove.className = "sentence-remove";
      remove.textContent = "×";
      remove.setAttribute("aria-label", `Xóa từ ${word.label} ở vị trí ${index + 1}`);
      remove.addEventListener("click", () => {
        sentenceComposer.remove(word.id);
        renderSentence();
      });
      card.append(label, remove);
      return card;
    }));
  }
  el("sentenceCount").textContent = `${words.length} từ`;
  clearSentenceButton.disabled = words.length === 0;
  el("sentenceHint").textContent = sentenceComposer.enabled
    ? "Đang ghép từ camera realtime: mỗi lượt chỉ thêm một nhãn top 1 trên 85%. Đưa tay ra khỏi khung để bắt đầu lượt tiếp theo."
    : "Đã tắt ghép câu; các từ hiện có được giữ lại. Bật lại để tiếp tục thêm từ từ camera realtime.";
}

function showError(message) {
  const box = el("errorMessage");
  box.textContent = message;
  box.hidden = false;
}

function clearError() {
  const box = el("errorMessage");
  box.textContent = "";
  box.hidden = true;
}

function setStatus(message, live = false) {
  el("statusText").textContent = message;
  el("statusDot").classList.toggle("live", live);
  el("cameraPill").textContent = live ? "Đang nhận diện" : uploadedUrl ? "Video đã tải" : "Chưa bật";
  el("cameraPill").classList.toggle("live", live);
}

function clearPrimaryPrediction() {
  el("resultLabel").textContent = "—";
  el("resultConfidence").textContent = "—";
  el("confidenceFill").style.width = "0%";
  el("predictionOverlay").hidden = true;
}

function clearPrediction(message = "Đưa tay vào camera để xem kết quả.") {
  clearPrimaryPrediction();
  const placeholder = document.createElement("p");
  placeholder.className = "empty-copy";
  placeholder.textContent = message;
  el("topPredictions").replaceChildren(placeholder);
}

function resetWindow({ preservePrediction = false } = {}) {
  sentenceComposer.nextGesture();
  frames = [];
  anchors = {};
  cameraAnchoredAssigner = createAnchoredHandAssigner();
  activeHand = null;
  soloSwitchCandidate = null;
  soloSwitchStreak = 0;
  noHandStreak = 0;
  ambiguousHandStreak = 0;
  lastPredictAt = 0;
  wordPhase = "collecting";
  el("frameCount").textContent = `0 / ${captureFrameCount()}`;
  el("frameFill").style.width = "0%";
  el("captureDiagnostics").textContent = "";
  recentCameraFrames = [];
  recentFrameTimes = [];
  recentDetectionMs = [];
  if (!preservePrediction) clearPrediction();
}

function readyForNextWord() {
  generation++;
  resetWindow({ preservePrediction: true });
  wordPhase = "ready";
  setStatus("Sẵn sàng cho từ tiếp theo", true);
}

function updateProgress(target = captureFrameCount()) {
  el("frameCount").textContent = `${frames.length} / ${target}`;
  el("frameFill").style.width = `${Math.min(100, frames.length / target * 100)}%`;
}

function selectedScope() {
  const model = models.find((item) => item.id === modelSelect.value);
  return model?.scope || runs.find((run) => run.id === model?.run_id)?.scope || "alphabet";
}

function selectedInputFrames() {
  const model = models.find((item) => item.id === modelSelect.value);
  return model?.input_shape?.[1] === 32 ? 32 : FRAME_COUNT;
}

function captureFrameCount() {
  return selectedScope() === "visign" && selectedInputFrames() === 32
    ? VISIGN_NATIVE_FRAME_COUNT : FRAME_COUNT;
}

function isViSign32() {
  return selectedScope() === "visign" && selectedInputFrames() === 32;
}

function usesPose() { return activeInputDim === 150; }

function preparedVector(sequence, count) {
  return usesPose() ? normalizePoseFrames(sequence, count) : normalizeFrames(sequence, count);
}

function showCaptureDiagnostics() {
  if (!isViSign32() || !running) return;
  const detected = countViSign32Detected(frames);
  const fpsOf = (times) => times.length > 1 && times.at(-1) > times[0]
    ? ((times.length - 1) * 1000 / (times.at(-1) - times[0])).toFixed(1) : "—";
  const firstCameraFrame = recentCameraFrames[0];
  const lastCameraFrame = recentCameraFrames.at(-1);
  const cameraFps = firstCameraFrame && lastCameraFrame && lastCameraFrame.time > firstCameraFrame.time
    ? ((lastCameraFrame.presented - firstCameraFrame.presented) * 1000 /
      (lastCameraFrame.time - firstCameraFrame.time)).toFixed(1) : "—";
  const sampleFps = fpsOf(recentFrameTimes);
  const detectionMs = recentDetectionMs.length
    ? (recentDetectionMs.reduce((sum, value) => sum + value, 0) / recentDetectionMs.length).toFixed(0) : "—";
  el("captureDiagnostics").textContent =
    `Camera ${cameraFps} fps · lấy mẫu ${sampleFps} fps · MediaPipe ${detectionMs} ms/mốc · thấy tay ${detected}/${frames.length} mốc`;
}

function acceptsTwoHands() {
  return selectedScope() === "visign" || selectedScope() === "multivsl";
}

function usesTaskLandmarks() {
  return ["visign", "multivsl"].includes(selectedScope());
}

function setModelMeta() {
  const model = models.find((item) => item.id === modelSelect.value);
  if (!model) return;
  const score = model.test_accuracy == null ? "" : ` · Test accuracy ${(model.test_accuracy * 100).toFixed(1)}%`;
  const valCoverage = model.val_classes_with_support == null ? "" : ` · val ${model.val_classes_with_support}/${model.classes} nhãn`;
  const testCoverage = model.test_classes_with_support == null ? "" : ` · test ${model.test_classes_with_support}/${model.classes} nhãn`;
  const checkpoint = Number.isInteger(model.best_epoch) ? `Checkpoint epoch ${model.best_epoch}` : "Checkpoint VOYA gốc";
  const assignment = model.hand_assignment === ANCHORED_HAND_ASSIGNMENT ? " · neo cổ tay 400 ms" : "";
  const pose = model.input_shape?.[2] === 150 ? " · 8 điểm thân trên" : "";
  el("modelMeta").textContent = `${checkpoint} · ${selectedInputFrames()} frame · ${model.classes} nhãn${assignment}${pose}${score}${valCoverage}${testCoverage}`;
  const scope = selectedScope();
  const split = scope === "visign" ? "ViSign · từ vựng · chia theo clip"
    : scope === "multivsl" ? "Multi-VSL · từ vựng"
    : model.split_mode === "voya-original" ? "VOYA gốc"
    : model.split_mode === "signer-disjoint" ? "Signer tách riêng" : "Signer trộn";
  const coords = model.feature_mode === "xy" ? "x,y" : "x,y,z";
  el("datasetScope").textContent = `${split} · ${coords}`;
  el("captureGuidance").textContent = acceptsTwoHands()
    ? `${selectedInputFrames() === 32 ? "Thu 30 mốc theo thời gian, giữ mốc không thấy tay, lấy đều thành 32; cần thấy tay ít nhất 18/32 mốc. " : ""}Nhận một hoặc hai tay. Sau khi dự đoán, đưa tay ra khỏi khung hoặc bấm “Thử từ tiếp theo” để bắt đầu lượt mới.`
    : "Chỉ nhận một tay cho bảng chữ cái. Đổi tay hoặc mô hình sẽ thu lại 60 frame; khi thấy hai tay, hệ thống chờ bạn đưa một tay ra khỏi khung hình.";
  nextWordButton.hidden = !acceptsTwoHands();
  nextWordButton.disabled = !running;
}

function selectRun(runId, preferredModel = null, preserveWindow = false) {
  const previousModel = modelSelect.value;
  const available = models.filter((model) => model.run_id === runId);
  modelSelect.replaceChildren(...available.map((model) => new Option(model.title, model.id)));
  if (preferredModel && available.some((model) => model.id === preferredModel)) {
    modelSelect.value = preferredModel;
  }
  modelSelect.disabled = available.length === 0;
  if (!preserveWindow || modelSelect.value !== previousModel) {
    stopGuide();
    cancelUpload();
    generation++;
    resetWindow();
    if (running) setStatus(`Đã đổi phiên bản, đang thu lại ${captureFrameCount()} frame`, true);
  }
  setModelMeta();
  void loadSelectedModel();
}

async function loadSelectedModel() {
  const model = models.find((item) => item.id === modelSelect.value);
  if (!model || (activeModelId === model.id && activeModelHash === model.sha256)) return;
  cancelUpload();
  const token = ++modelLoadToken;
  cameraButton.disabled = true;
  uploadButton.disabled = true;
  activeModel = null;
  activeModelId = null;
  activeModelHash = null;
  activeLabels = null;
  activeInputFrames = FRAME_COUNT;
  activeInputDim = 126;
  activeHandAssignment = "per_frame_mediapipe_handedness";
  setStatus("Đang tải mô hình TFLite...");
  try {
    runtimePromise ||= loadLiteRt(publicUrl("litert-wasm/"));
    await runtimePromise;
    const [labelsResponse, infoResponse] = await Promise.all([
      fetch(publicUrl(model.labels_url)), fetch(publicUrl(model.info_url)),
    ]);
    if (!labelsResponse.ok || !infoResponse.ok) throw new Error("Không tải được nhãn hoặc cấu hình mô hình.");
    const [labels, info] = await Promise.all([labelsResponse.json(), infoResponse.json()]);
    const inputFrames = info.input_shape?.[1];
    const inputDim = info.input_shape?.[2];
    const poseModel = inputDim === 150;
    const handAssignment = info.hand_assignment || "per_frame_mediapipe_handedness";
    if (!Array.isArray(labels) || labels.length !== model.classes
        || info.normalization_version !== (poseModel ? `hands126_v1+${POSE_VERSION}` : "hands126_v1")
        || (poseModel && (info.pose_feature_version !== POSE_VERSION || !Array.isArray(info.pose_joint_order) || info.pose_joint_order.length !== 8))
        || !["per_frame_mediapipe_handedness", ANCHORED_HAND_ASSIGNMENT].includes(handAssignment)
        || (handAssignment === ANCHORED_HAND_ASSIGNMENT && (inputFrames !== 32 || info.scope !== "visign"))
        || (model.hand_assignment && model.hand_assignment !== handAssignment)
        || ![32, 60].includes(inputFrames)
        || ![126, 150].includes(inputDim)
        || (poseModel && (inputFrames !== 32 || info.scope !== "visign" || handAssignment !== ANCHORED_HAND_ASSIGNMENT))
        || JSON.stringify(info.input_shape) !== JSON.stringify([1, inputFrames, inputDim])
        || (inputFrames === 32 && (info.scope !== "visign"
          || info.temporal_resampling !== "native_frame_nearest_32_v1"))
        || (model.input_shape && JSON.stringify(model.input_shape) !== JSON.stringify(info.input_shape))) {
      throw new Error("Nhãn hoặc định dạng đầu vào TFLite không khớp.");
    }
    const cacheKey = `${model.id}:${model.sha256}`;
    let compiled = compiledModels.get(cacheKey);
    if (!compiled) {
      compiled = await loadAndCompile(publicUrl(model.model_url), { accelerator: "wasm" });
      compiledModels.set(cacheKey, compiled);
    }
    if (token !== modelLoadToken || modelSelect.value !== model.id) return;
    activeModel = compiled;
    activeModelId = model.id;
    activeModelHash = model.sha256;
    activeLabels = labels;
    activeInputFrames = inputFrames;
    activeInputDim = inputDim;
    activeHandAssignment = handAssignment;
    if (currentView === "guide") void loadGuides();
    if (running && cameraUsesTasks && Boolean(poses) !== poseModel) {
      await stopCamera();
      await startCamera();
    }
    el("deviceName").textContent = "BROWSER · WASM";
    cameraButton.disabled = Boolean(uploadJob);
    uploadButton.disabled = Boolean(uploadJob) || !videoFile.files?.length;
    if (running) { generation++; resetWindow(); }
    setStatus(running ? "Đang nhận diện trực tiếp" : "Sẵn sàng bật camera", running);
    if (new URLSearchParams(window.location.search).has("selftest")) {
      const logits = await inferLogits(compiled, new Float32Array(inputFrames * inputDim), inputFrames, inputDim);
      if (logits.length !== labels.length || !logits.every(Number.isFinite)) {
        throw new Error("TFLite self-test trả về logits không hợp lệ.");
      }
      setStatus(`TFLite self-test OK · ${logits.length} nhãn`, false);
    }
    clearError();
  } catch (error) {
    if (token === modelLoadToken) {
      activeModel = null;
      activeModelId = null;
      activeModelHash = null;
      activeLabels = null;
      activeInputFrames = FRAME_COUNT;
      activeInputDim = 126;
      cameraButton.disabled = true;
      uploadButton.disabled = true;
      showError(`Không tải được TFLite: ${error.message || error}`);
    }
  }
}

async function loadModels() {
  if (loadingModels) return;
  loadingModels = true;
  try {
    const response = await fetch(publicUrl("models/catalog.json"), { cache: "no-store" });
    if (!response.ok) throw new Error(`Không tải được danh sách model (${response.status}).`);
    const data = await response.json();
    const previousRun = runSelect.value;
    const previousModel = modelSelect.value;
    const changed = runs.map((run) => run.id).join("|") !== data.runs.map((run) => run.id).join("|")
      || models.map((model) => `${model.id}:${model.sha256}`).join("|")
        !== data.models.map((model) => `${model.id}:${model.sha256}`).join("|");
    models = data.models;
    runs = data.runs;
    if (changed) {
      runSelect.replaceChildren(...runs.map((run) => new Option(run.title, run.id)));
      runSelect.value = runs.some((run) => run.id === previousRun) ? previousRun : data.default_run;
      runSelect.disabled = false;
      selectRun(runSelect.value, previousModel, Boolean(previousModel));
    }
    if (!models.length) throw new Error("Chưa có model TFLite hợp lệ. Chạy sync_tflite_web.py sau khi huấn luyện.");
    if (catalogError) { clearError(); catalogError = false; }
  } catch (error) {
    if (!models.length) {
      runSelect.replaceChildren(new Option("Không có lượt huấn luyện", ""));
      modelSelect.replaceChildren(new Option("Không có checkpoint", ""));
      showError(error.message || String(error));
      catalogError = true;
    } else console.warn("Không làm mới được danh sách mô hình:", error);
  } finally {
    loadingModels = false;
  }
}

const wrist = (hand) => ({ x: hand?.[0]?.x ?? 0.5, y: hand?.[0]?.y ?? 0.5 });
const distance = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);

// Use VOYA's person-perspective slots. When two tracked wrists overlap, skip
// the ambiguous frame instead of letting a per-frame label swap the model input.
function assignHands(results) {
  const now = Date.now();
  const landmarks = results.multiHandLandmarks || [];
  const handedness = results.multiHandedness || [];
  const detections = landmarks.map((points, index) => {
    const rawLabel = handedness[index]?.label;
    return {
      points,
      label: rawLabel === "Left" ? "right" : rawLabel === "Right" ? "left" : null,
      score: handedness[index]?.score ?? 0,
    };
  }).filter((detection) => detection.points?.length === 21);
  if (!detections.length) return {};

  const leftAnchor = anchors.left && now - anchors.left.t <= HAND_ANCHOR_MAX_AGE_MS ? anchors.left : null;
  const rightAnchor = anchors.right && now - anchors.right.t <= HAND_ANCHOR_MAX_AGE_MS ? anchors.right : null;
  let assigned = {};
  if (detections.length === 1) {
    const only = detections[0];
    const point = wrist(only.points);
    if (activeHand && only.label && only.label !== activeHand && only.score >= 0.9) {
      soloSwitchStreak = soloSwitchCandidate === only.label ? soloSwitchStreak + 1 : 1;
      soloSwitchCandidate = only.label;
      if (soloSwitchStreak < 3) return {};
      assigned[only.label] = only.points;
    } else {
      soloSwitchCandidate = null;
      soloSwitchStreak = 0;
    }
    if (!assigned.left && !assigned.right && leftAnchor && !rightAnchor && distance(point, leftAnchor) <= HAND_SOLO_RADIUS) assigned.left = only.points;
    else if (!assigned.left && !assigned.right && rightAnchor && !leftAnchor && distance(point, rightAnchor) <= HAND_SOLO_RADIUS) assigned.right = only.points;
    else if (!assigned.left && !assigned.right) {
      const toLeft = leftAnchor ? distance(point, leftAnchor) : Infinity;
      const toRight = rightAnchor ? distance(point, rightAnchor) : Infinity;
      if (Math.min(toLeft, toRight) <= HAND_MATCH_RADIUS
          && Math.abs(toLeft - toRight) > HAND_AMBIGUITY_MARGIN) {
        assigned[toLeft < toRight ? "left" : "right"] = only.points;
      } else if (!leftAnchor && !rightAnchor && only.label) assigned[only.label] = only.points;
    }
  } else {
    soloSwitchCandidate = null;
    soloSwitchStreak = 0;
    const sorted = detections.sort((a, b) => b.score - a.score).slice(0, 2);
    const [first, second] = sorted;
    if (leftAnchor && rightAnchor) {
      const keep = distance(wrist(first.points), leftAnchor) + distance(wrist(second.points), rightAnchor);
      const swap = distance(wrist(first.points), rightAnchor) + distance(wrist(second.points), leftAnchor);
      if (Math.abs(keep - swap) > HAND_AMBIGUITY_MARGIN) {
        assigned = keep < swap
          ? { left: first.points, right: second.points }
          : { left: second.points, right: first.points };
      } else return {};
    } else if (leftAnchor || rightAnchor) {
      const anchor = leftAnchor || rightAnchor;
      const firstDistance = distance(wrist(first.points), anchor);
      const secondDistance = distance(wrist(second.points), anchor);
      if (Math.min(firstDistance, secondDistance) <= HAND_MATCH_RADIUS
          && Math.abs(firstDistance - secondDistance) > HAND_AMBIGUITY_MARGIN) {
        const matched = firstDistance < secondDistance ? first : second;
        const other = matched === first ? second : first;
        assigned = leftAnchor
          ? { left: matched.points, right: other.points }
          : { left: other.points, right: matched.points };
      } else return {};
    }
    if (!assigned.left && !assigned.right && !leftAnchor && !rightAnchor) {
      if (first.label && second.label && first.label !== second.label) {
        assigned = first.label === "left"
          ? { left: first.points, right: second.points }
          : { left: second.points, right: first.points };
      } else {
        // On the unmirrored camera image, the signer's left hand is normally
        // on image right. Avoid choosing a side from fluctuating scores.
        assigned = wrist(first.points).x >= wrist(second.points).x
          ? { left: first.points, right: second.points }
          : { left: second.points, right: first.points };
      }
    }
  }
  for (const side of ["left", "right"]) {
    if (assigned[side]) anchors[side] = { ...wrist(assigned[side]), t: now };
  }
  return assigned;
}

function drawHand(points, color) {
  if (!points) return;
  context.strokeStyle = color;
  context.lineWidth = Math.max(2, canvas.width / 220);
  context.lineCap = "round";
  for (const chain of HAND_CHAINS) {
    context.beginPath();
    chain.forEach((index, position) => {
      const point = points[index];
      const x = point.x * canvas.width;
      const y = point.y * canvas.height;
      if (position === 0) context.moveTo(x, y);
      else context.lineTo(x, y);
    });
    context.stroke();
  }
  for (const point of points) {
    context.beginPath();
    context.arc(point.x * canvas.width, point.y * canvas.height,
      Math.max(3, canvas.width / 150), 0, Math.PI * 2);
    context.fillStyle = "#e9fff9";
    context.fill();
    context.strokeStyle = color;
    context.lineWidth = 2;
    context.stroke();
  }
}

function drawPose(result, width, height) {
  const points = poseOverlayPoints(result, width, height);
  if (!points.length) return;
  const links = [[0, 1], [0, 2], [2, 4], [1, 3], [3, 5], [0, 6], [1, 7], [6, 7]];
  context.save();
  context.strokeStyle = "#ffca73";
  context.fillStyle = "#fff3d8";
  context.lineWidth = Math.max(2.5, canvas.width / 300);
  context.lineCap = "round";
  for (const [start, end] of links) {
    if (!points[start] || !points[end]) continue;
    context.beginPath();
    context.moveTo(points[start].x * canvas.width, points[start].y * canvas.height);
    context.lineTo(points[end].x * canvas.width, points[end].y * canvas.height);
    context.stroke();
  }
  for (const point of points) {
    if (!point) continue;
    context.beginPath();
    context.arc(point.x * canvas.width, point.y * canvas.height,
      Math.max(4, canvas.width / 210), 0, Math.PI * 2);
    context.fill();
    context.stroke();
  }
  context.restore();
}

function drawGuideOverlay() {
  if (!guideClip) return;
  const frame = guideFrameAt(guideClip, performance.now() - guideStartedAt);
  if (!frame) return;
  const position = (point) => Array.isArray(point) && point.length === 2 &&
    point.every((value) => Number.isFinite(value) && value >= 0 && value <= 1)
    ? [point[0] * canvas.width, point[1] * canvas.height] : null;
  const line = (a, b) => {
    const start = position(a), end = position(b);
    if (!start || !end) return;
    context.beginPath();
    context.moveTo(...start);
    context.lineTo(...end);
    context.stroke();
  };
  const dot = (point) => {
    const xy = position(point);
    if (!xy) return;
    context.beginPath();
    context.arc(...xy, Math.max(4, canvas.width / 180), 0, Math.PI * 2);
    context.fill();
    context.stroke();
  };
  context.save();
  context.globalAlpha = 0.9;
  context.strokeStyle = "#ff72d6";
  context.fillStyle = "#ffe2f7";
  context.lineWidth = Math.max(2, canvas.width / 250);
  context.setLineDash([7, 5]);
  context.lineCap = "round";
  for (const hand of frame.hands || []) {
    if (!Array.isArray(hand) || hand.length !== 21) continue;
    for (const chain of HAND_CHAINS) {
      for (let index = 1; index < chain.length; index++) line(hand[chain[index - 1]], hand[chain[index]]);
    }
    for (const point of hand) dot(point);
  }
  const pose = frame.pose || [];
  if (pose.length === 8) {
    for (const [from, to] of [[0, 1], [0, 2], [2, 4], [1, 3], [3, 5], [0, 6], [1, 7], [6, 7]]) {
      line(pose[from], pose[to]);
    }
    for (const point of pose) dot(point);
  }
  context.restore();
}

function showPrimaryPrediction(data) {
  const confidence = Math.max(0, Math.min(1, data.confidence));
  const percent = `${(confidence * 100).toFixed(1)}%`;
  el("resultLabel").textContent = data.label;
  el("resultConfidence").textContent = percent;
  el("confidenceFill").style.width = percent;
  el("overlayLabel").textContent = data.label;
  el("overlayConfidence").textContent = percent;
  el("predictionOverlay").hidden = false;
}

function showTopPredictions(top) {
  const container = el("topPredictions");
  if (!Array.isArray(top) || top.length === 0) {
    const placeholder = document.createElement("p");
    placeholder.className = "empty-copy";
    placeholder.textContent = "Chưa có dự đoán.";
    container.replaceChildren(placeholder);
    return;
  }
  container.replaceChildren(...top.map((item, index) => {
    const row = document.createElement("div");
    row.className = "prediction-row";
    const rank = document.createElement("span");
    rank.className = "prediction-rank";
    rank.textContent = String(index + 1).padStart(2, "0");
    const name = document.createElement("span");
    name.className = "prediction-name";
    name.textContent = item.label;
    const value = document.createElement("span");
    value.className = "prediction-value";
    value.textContent = `${(item.confidence * 100).toFixed(1)}%`;
    row.append(rank, name, value);
    return row;
  }));
}

function predictionsFromLogits(logits, labels = activeLabels) {
  if (logits.length !== labels.length || !logits.every(Number.isFinite)) {
    throw new Error("TFLite trả về logits không hợp lệ.");
  }
  const maximum = Math.max(...logits);
  const exponents = Array.from(logits, (value) => Math.exp(value - maximum));
  const total = exponents.reduce((sum, value) => sum + value, 0);
  const top = exponents.map((value, index) => ({
    label: labels[index].label_original,
    confidence: value / total,
  })).sort((a, b) => b.confidence - a.confidence).slice(0, 3);
  return { label: top[0].label, confidence: top[0].confidence, top };
}

async function inferLogits(compiled, vector, frameCount = FRAME_COUNT, inputDim = 126) {
  if (vector.length !== frameCount * inputDim) throw new Error("Số tọa độ không khớp model.");
  const input = new Tensor(vector, [1, frameCount, inputDim]);
  let outputs;
  try {
    outputs = await compiled.run(input);
    const tensors = Array.isArray(outputs) ? outputs : Object.values(outputs);
    if (tensors.length !== 1) throw new Error("Mô hình không trả về đúng một vector logits.");
    return Array.from(await tensors[0].data());
  } finally {
    input.delete();
    if (outputs) (Array.isArray(outputs) ? outputs : Object.values(outputs)).forEach((tensor) => tensor.delete());
  }
}

async function requestPrediction() {
  if (predicting || frames.length < captureFrameCount() || !running || !activeModel) return;
  predicting = true;
  const selectedModel = modelSelect.value;
  const requestGeneration = generation;
  try {
    const model = activeModel;
    const prepared = activeInputFrames === 32
      ? nearestResampleFrames(frames, activeInputFrames) : frames;
    const logits = await inferLogits(model,
      preparedVector(prepared, activeInputFrames), activeInputFrames, activeInputDim);
    const data = predictionsFromLogits(logits);
    if (running && requestGeneration === generation && selectedModel === modelSelect.value) {
      showTopPredictions(data.top);
      if (Number.isFinite(data.confidence) && data.confidence > DISPLAY_CONFIDENCE_THRESHOLD) {
        showPrimaryPrediction(data);
        if (sentenceComposer.acceptPrediction(data)) renderSentence();
        setStatus(acceptsTwoHands() ? "Đã dự đoán; đưa tay ra khỏi khung để thử từ mới" : "Đang nhận diện trực tiếp", true);
      } else {
        clearPrimaryPrediction();
        setStatus(acceptsTwoHands() ? "Chưa vượt 85%; đưa tay ra khỏi khung để thử từ mới" : "Chưa có dự đoán vượt 85%", true);
      }
      clearError();
    }
  } catch (error) {
    if (running && requestGeneration === generation) {
      clearPrediction();
      showError(error.message || String(error));
    }
  } finally {
    predicting = false;
    if (acceptsTwoHands() && wordPhase === "awaiting-clear" && noHandStreak >= NO_HAND_RESET_FRAMES) {
      readyForNextWord();
    }
  }
}

function cancelUpload() {
  uploadToken++;
  uploadAbortController?.abort();
  if (uploadJob) el("uploadStatus").textContent = "Đã dừng phân tích video.";
}

function releaseUploadedVideo() {
  if (!uploadedUrl) return;
  video.pause();
  video.removeAttribute("src");
  video.load();
  URL.revokeObjectURL(uploadedUrl);
  uploadedUrl = null;
  el("sourceTitle").textContent = "Góc nhìn trực tiếp";
  el("cameraResolution").textContent = "—";
  el("cameraPlaceholder").hidden = false;
  video.parentElement.classList.remove("uploaded-video");
  context.clearRect(0, 0, canvas.width, canvas.height);
}

function waitForVideoEvent(eventName, action) {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => finish(new Error(
      "Trình duyệt không mở được video đúng hạn. Nếu đây là video ViSign dạng mp4v, hãy chuyển sang H.264 trước khi tải lên."
    )), 15000);
    function finish(error) {
      clearTimeout(timer);
      video.removeEventListener(eventName, success);
      video.removeEventListener("error", failure);
      if (error) reject(error);
      else resolve();
    }
    function success() { finish(); }
    function failure() {
      const code = video.error?.code;
      const detail = code === 4 || code === 3
        ? "File .mp4 có thể dùng codec mp4v mà trình duyệt không hỗ trợ. Hãy chuyển video sang H.264 (yuv420p) rồi tải lại."
        : "Trình duyệt không đọc được file video. Hãy kiểm tra file hoặc chuyển sang H.264 (yuv420p).";
      finish(new Error(detail));
    }
    video.addEventListener(eventName, success);
    video.addEventListener("error", failure);
    try { action(); } catch (error) { finish(error); }
  });
}

async function seekUploadedVideo(time) {
  if (Math.abs(video.currentTime - time) >= 0.0001) {
    await waitForVideoEvent("seeked", () => { video.currentTime = time; });
  }
  if (video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) {
    await waitForVideoEvent("loadeddata", () => {});
  }
}

function drawLetterboxedHands(assigned, width, height, clear = true) {
  if (clear) context.clearRect(0, 0, canvas.width, canvas.height);
  const { xScale, yScale, xOffset, yOffset } = cameraFrameTransform(width, height);
  for (const [side, color] of [["left", "#55e2ca"], ["right", "#8db5ff"]]) {
    if (!assigned[side]) continue;
    drawHand(assigned[side].map((point) => ({
      x: point.x * xScale + xOffset,
      y: point.y * yScale + yOffset,
    })), color);
  }
}

function drawTaskCameraFrame() {
  const { xScale, yScale, xOffset, yOffset } = cameraFrameTransform(sourceWidth, sourceHeight);
  context.clearRect(0, 0, canvas.width, canvas.height);
  context.drawImage(cameraFrame,
    xOffset * canvas.width, yOffset * canvas.height,
    xScale * canvas.width, yScale * canvas.height);
}

async function analyzeUploadedVideo(file) {
  stopGuide();
  const token = ++uploadToken;
  const abortController = new AbortController();
  uploadAbortController = abortController;
  const modelId = modelSelect.value;
  const model = activeModel;
  const labels = activeLabels;
  const inputFrames = activeInputFrames;
  const handAssignment = activeHandAssignment;
  const anchoredAssigner = createAnchoredHandAssigner();
  let detector = null;
  let poseDetector = null;
  uploadButton.disabled = true;
  cameraButton.disabled = true;
  clearError();
  try {
    if (!model || !labels) throw new Error("Hãy chờ model TFLite tải xong.");
    if (running) await stopCamera();
    releaseUploadedVideo();
    generation++;
    resetWindow();
    video.autoplay = false;
    uploadedUrl = URL.createObjectURL(file);
    try {
      await waitForVideoEvent("loadedmetadata", () => {
        video.src = uploadedUrl;
        video.load();
      });
    } catch (nativeError) {
      if (token !== uploadToken) return;
      releaseUploadedVideo();
      el("uploadStatus").textContent = "Trình duyệt không đọc được codec; đang thử chuyển tự động...";
      try {
        const { convertVideoInBrowser } = await import("./video-convert.js");
        const converted = await convertVideoInBrowser(file,
          (message) => { if (token === uploadToken) el("uploadStatus").textContent = message; },
          abortController.signal);
        if (token !== uploadToken) return;
        uploadedUrl = URL.createObjectURL(converted);
        await waitForVideoEvent("loadedmetadata", () => {
          video.src = uploadedUrl;
          video.load();
        });
      } catch (conversionError) {
        throw new Error(`Video gốc không đọc được (${nativeError.message}); tự chuyển codec thất bại: ${conversionError.message || conversionError}`);
      }
    }
    video.pause();
    const width = video.videoWidth;
    const height = video.videoHeight;
    const times = videoSampleTimes(video.duration, inputFrames);
    if (!(width > 0 && height > 0)) throw new Error("Video không có kích thước khung hình hợp lệ.");
    if (token !== uploadToken || modelId !== modelSelect.value) return;
    canvas.width = CAMERA_IDEAL_WIDTH;
    canvas.height = CAMERA_IDEAL_HEIGHT;
    video.parentElement.classList.add("uploaded-video");
    el("cameraPlaceholder").hidden = true;
    el("sourceTitle").textContent = "Video đã tải lên";
    el("cameraResolution").textContent = `${width} × ${height} → 16:9`;
    setStatus("Đang trích xuất keypoint từ video...", true);
    detector = await createTasksHandDetector(publicUrl("mediapipe-tasks/"));
    if (usesPose()) poseDetector = await createTasksPoseDetector(publicUrl("mediapipe-tasks/"));
    let detected = 0;
    for (let index = 0; index < inputFrames; index++) {
      if (token !== uploadToken || modelId !== modelSelect.value) return;
      await seekUploadedVideo(times[index]);
      const result = detector.detect(video);
      const assigned = handAssignment === ANCHORED_HAND_ASSIGNMENT
        ? anchoredAssigner(result, times[index] * 1000) : assignVideoHands(result);
      if (assigned.left || assigned.right) detected++;
      const hand = encodeCameraFrame(assigned, width, height);
      const poseResults = poseDetector ? poseDetector.detect(video) : null;
      frames.push(poseResults ? hand.concat(encodePoseFrame(poseResults, width, height)) : hand);
      context.clearRect(0, 0, canvas.width, canvas.height);
      if (poseResults) drawPose(poseResults, width, height);
      drawLetterboxedHands(assigned, width, height, false);
      updateProgress(inputFrames);
      if (index % 5 === 4 || index === inputFrames - 1) {
        el("uploadStatus").textContent = `Đang đọc ${index + 1}/${inputFrames} mốc · thấy tay ${detected}/${index + 1}`;
      }
    }
    if (token !== uploadToken || modelId !== modelSelect.value) return;
    if (detected === 0) throw new Error("MediaPipe không tìm thấy tay trong video.");
    setStatus("Đang chạy TFLite trên video...", true);
    const logits = await inferLogits(model, preparedVector(frames, inputFrames), inputFrames, activeInputDim);
    if (token !== uploadToken || modelId !== modelSelect.value) return;
    const prediction = predictionsFromLogits(logits, labels);
    showTopPredictions(prediction.top);
    if (prediction.confidence > DISPLAY_CONFIDENCE_THRESHOLD) showPrimaryPrediction(prediction);
    else clearPrimaryPrediction();
    const minimumDetected = inputFrames === 32 ? 18 : 36;
    const quality = detected < minimumDetected
      ? ` · dưới ngưỡng ${minimumDetected}/${inputFrames} frame có tay của tập train` : "";
    el("uploadStatus").textContent = `Top 1: ${prediction.label} (${(prediction.confidence * 100).toFixed(1)}%) · thấy tay ${detected}/${inputFrames}${quality}`;
    setStatus("Đã phân tích xong video", false);
  } catch (error) {
    if (token === uploadToken) {
      showError(`Không phân tích được video: ${error.message || error}`);
      el("uploadStatus").textContent = "Phân tích video chưa hoàn tất.";
      setStatus("Chưa có kết quả video", false);
    }
  } finally {
    if (uploadAbortController === abortController) uploadAbortController = null;
    if (detector) {
      try { await detector.close(); } catch { /* Ignore cleanup errors. */ }
    }
    if (poseDetector) {
      try { await poseDetector.close(); } catch { /* Ignore cleanup errors. */ }
    }
    if (token === uploadToken) {
      uploadButton.disabled = !activeModel || !videoFile.files?.length;
      cameraButton.disabled = !activeModel;
    }
  }
}

function onResults(results, poseResults = null) {
  if (!running) return;
  syncCameraGeometry();
  if (cameraUsesTasks) drawTaskCameraFrame();
  else context.clearRect(0, 0, canvas.width, canvas.height);
  const assigned = cameraUsesTasks
    ? activeHandAssignment === ANCHORED_HAND_ASSIGNMENT
      ? cameraAnchoredAssigner(results, performance.now()) : assignVideoHands(results)
    : assignHands(results);
  const detected = (cameraUsesTasks ? results.landmarks : results.multiHandLandmarks || [])
    || [];
  const validHands = detected
    .filter((points) => points?.length === 21);
  const hasHand = validHands.length > 0;
  if (poses && poseResults) drawPose(poseResults, sourceWidth, sourceHeight);
  drawGuideOverlay();
  if (isViSign32()) {
    if (assigned.left || assigned.right) {
      drawLetterboxedHands(assigned, sourceWidth, sourceHeight, false);
      noHandStreak = 0;
    } else {
      noHandStreak++;
      if (hasHand) drawLetterboxedHands({ left: validHands[0] }, sourceWidth, sourceHeight, false);
    }
    if (wordPhase === "awaiting-clear") {
      if (noHandStreak >= NO_HAND_RESET_FRAMES && !predicting) readyForNextWord();
      return;
    }
    if (wordPhase === "ready" && !(assigned.left || assigned.right)) return;
    if (wordPhase === "ready") {
      clearPrediction();
      wordPhase = "collecting";
    }
    const pose = poses ? encodePoseFrame(poseResults, sourceWidth, sourceHeight) : null;
    if (!appendViSign32Observation(frames, assigned, sourceWidth, sourceHeight, VISIGN_NATIVE_FRAME_COUNT, pose)) {
      if (!hasHand) setStatus("Đang tìm bàn tay...", true);
      return;
    }
    updateProgress();
    showCaptureDiagnostics();
    if (frames.length < VISIGN_NATIVE_FRAME_COUNT) {
      setStatus(`Đang thu dữ liệu: ${frames.length}/${VISIGN_NATIVE_FRAME_COUNT} mốc`, true);
      return;
    }
    wordPhase = "awaiting-clear";
    const prepared = nearestResampleFrames(frames, 32);
    const detectedCount = countViSign32Detected(prepared);
    if (detectedCount < 18) {
      clearPrediction("Quá ít mốc thấy tay để nhận diện từ này.");
      setStatus(`Thấy tay ${detectedCount}/32 mốc; cần ít nhất 18. Đưa tay ra hoặc bấm “Thử từ tiếp theo”.`, true);
      if (noHandStreak >= NO_HAND_RESET_FRAMES) readyForNextWord();
      return;
    }
    setStatus("Đang suy luận từ vựng...", true);
    void requestPrediction();
    return;
  }
  if (!hasHand) {
    if (acceptsTwoHands() && wordPhase === "ready") return;
    ambiguousHandStreak = 0;
    noHandStreak++;
    if (acceptsTwoHands() && wordPhase === "awaiting-clear" && noHandStreak >= NO_HAND_RESET_FRAMES) {
      if (!predicting) readyForNextWord();
      return;
    }
    if (noHandStreak === NO_HAND_RESET_FRAMES) {
      sentenceComposer.nextGesture();
      generation++;
      frames = [];
      lastPredictAt = 0;
      updateProgress();
      clearPrediction();
      setStatus("Không thấy tay trong khung hình", true);
    }
    return;
  }
  noHandStreak = 0;
  if (!assigned.left && !assigned.right) {
    if (cameraUsesTasks) {
      drawLetterboxedHands({ left: validHands[0] }, sourceWidth, sourceHeight, false);
    } else {
      validHands.forEach((points) => drawHand(points, "#a9b9c7"));
    }
    ambiguousHandStreak++;
    if (ambiguousHandStreak === 1) setStatus("Chưa xác định rõ tay trái/phải", true);
    if (ambiguousHandStreak === NO_HAND_RESET_FRAMES) {
      generation++;
      frames = [];
      lastPredictAt = 0;
      updateProgress();
      clearPrediction();
      setStatus("Không phân biệt được tay trái/phải, đang chờ tay tách ra", true);
    }
    return;
  }
  ambiguousHandStreak = 0;
  if (cameraUsesTasks) drawLetterboxedHands(assigned, sourceWidth, sourceHeight, false);
  else {
    drawHand(assigned.left, "#55e2ca");
    drawHand(assigned.right, "#8db5ff");
  }
  if (acceptsTwoHands() && wordPhase === "awaiting-clear") return;
  if (acceptsTwoHands() && wordPhase === "ready") {
    clearPrediction();
    wordPhase = "collecting";
  }
  if (!acceptsTwoHands()) {
    if (assigned.left && assigned.right) {
      if (frames.length || activeHand) {
        generation++;
        resetWindow();
      }
      setStatus("Bảng chữ cái: chỉ đưa một tay vào khung hình", true);
      return;
    }
    const side = assigned.left ? "left" : "right";
    if (activeHand && activeHand !== side) {
      generation++;
      resetWindow();
    }
    activeHand = side;
  } else {
    activeHand = null;
  }
  const encoded = encodeCameraFrame(assigned,
    cameraUsesTasks ? sourceWidth : CAMERA_IDEAL_WIDTH,
    cameraUsesTasks ? sourceHeight : CAMERA_IDEAL_HEIGHT);
  frames.push(encoded);
  if (selectedScope() === "visign" && activeInputFrames === FRAME_COUNT) frames.push(encoded.slice());
  const captureCount = captureFrameCount();
  if (frames.length > captureCount) frames.splice(0, frames.length - captureCount);
  updateProgress();
  if (frames.length < captureCount) setStatus(`Đang thu dữ liệu: ${frames.length}/${captureCount} frame`, true);
  const now = performance.now();
  if (frames.length === captureCount && acceptsTwoHands()) {
    wordPhase = "awaiting-clear";
    setStatus("Đang suy luận từ vựng...", true);
    void requestPrediction();
  } else if (frames.length === captureCount && now - lastPredictAt >= PREDICT_INTERVAL_MS) {
    lastPredictAt = now;
    void requestPrediction();
  }
}

function scheduleCameraFrame() {
  if (!running) return;
  if (isViSign32() && typeof video.requestVideoFrameCallback === "function") {
    videoFrameCallbackActive = true;
    videoFrameCallbackId = video.requestVideoFrameCallback(cameraLoop);
  } else {
    videoFrameCallbackActive = false;
    rafId = requestAnimationFrame(cameraLoop);
  }
}

async function cameraLoop(timestamp, frameMetadata) {
  if (!running) return;
  if (cameraUsesTasks !== usesTaskLandmarks()) {
    await stopCamera();
    setStatus("Tiền xử lý camera đã đổi; bật lại camera cho mô hình mới.");
    return;
  }
  scheduleCameraFrame();
  if (frameMetadata && isViSign32()) {
    recentCameraFrames.push({ time: timestamp, presented: frameMetadata.presentedFrames });
    if (recentCameraFrames.length > 60) recentCameraFrames.shift();
  }
  const frameInterval = selectedScope() === "visign" ? VISIGN_FRAME_INTERVAL_MS : FRAME_INTERVAL_MS;
  if (sending || timestamp - lastFrameAt < frameInterval || video.readyState < 2) return;
  lastFrameAt = timestamp;
  sending = true;
  try {
    syncCameraGeometry();
    if (cameraUsesTasks) {
      // Detection and display share this exact native frame, avoiding overlay lag.
      cameraFrameContext.drawImage(video, 0, 0, sourceWidth, sourceHeight);
      const start = performance.now();
      const results = hands.detect(cameraFrame);
      const poseResults = poses ? poses.detect(cameraFrame) : null;
      const done = performance.now();
      if (isViSign32()) {
        recentFrameTimes.push(timestamp);
        recentDetectionMs.push(done - start);
        if (recentFrameTimes.length > 30) recentFrameTimes.shift();
        if (recentDetectionMs.length > 30) recentDetectionMs.shift();
      }
      onResults(results, poseResults);
    } else {
      // Preserve the VOYA alphabet camera's centered 16:9 cover crop.
      const crop = cameraCoverCrop(sourceWidth, sourceHeight,
        CAMERA_IDEAL_WIDTH, CAMERA_IDEAL_HEIGHT);
      cameraFrameContext.drawImage(video, crop.x, crop.y, crop.width, crop.height,
        0, 0, CAMERA_IDEAL_WIDTH, CAMERA_IDEAL_HEIGHT);
      await hands.send({ image: cameraFrame });
    }
  } catch (error) {
    showError(`MediaPipe không xử lý được camera: ${error.message || error}`);
    await stopCamera();
  } finally {
    sending = false;
  }
}

function syncCameraGeometry() {
  if (!stream) return;
  const settings = stream.getVideoTracks()[0]?.getSettings();
  const width = video.videoWidth || settings?.width || CAMERA_IDEAL_WIDTH;
  const height = video.videoHeight || settings?.height || CAMERA_IDEAL_HEIGHT;
  if (sourceWidth !== width || sourceHeight !== height) {
    sourceWidth = width;
    sourceHeight = height;
    if (cameraUsesTasks) {
      cameraFrame.width = width;
      cameraFrame.height = height;
    }
    if (running) {
      generation++;
      resetWindow();
    }
  }
  if (canvas.width !== CAMERA_IDEAL_WIDTH || canvas.height !== CAMERA_IDEAL_HEIGHT) {
    canvas.width = CAMERA_IDEAL_WIDTH;
    canvas.height = CAMERA_IDEAL_HEIGHT;
  }
  el("cameraResolution").textContent = `${CAMERA_IDEAL_WIDTH} × ${CAMERA_IDEAL_HEIGHT}`;
}

video.addEventListener("resize", syncCameraGeometry);

async function startCamera() {
  clearError();
  const useTasks = usesTaskLandmarks();
  if (!useTasks && typeof window.Hands !== "function") {
    showError("Không tải được MediaPipe Hands. Kiểm tra gói @mediapipe/hands của VOYA.");
    return;
  }
  cameraButton.disabled = true;
  setStatus("Đang yêu cầu quyền camera...");
  try {
    releaseUploadedVideo();
    video.autoplay = true;
    stream = await navigator.mediaDevices.getUserMedia({
      video: {
        width: { ideal: CAMERA_IDEAL_WIDTH },
        height: { ideal: CAMERA_IDEAL_HEIGHT },
        aspectRatio: { ideal: CAMERA_IDEAL_WIDTH / CAMERA_IDEAL_HEIGHT },
        facingMode: "user",
      },
      audio: false,
    });
    video.srcObject = stream;
    await video.play();
    syncCameraGeometry();
    setStatus("Đang khởi tạo MediaPipe...");
    if (useTasks) {
      hands = await createTasksHandDetector(publicUrl("mediapipe-tasks/"));
      if (usesPose()) poses = await createTasksPoseDetector(publicUrl("mediapipe-tasks/"));
    } else {
      hands = new window.Hands({ locateFile: (file) => publicUrl(`vendor/${file}`) });
      hands.setOptions({ maxNumHands: 2, modelComplexity: 1, refineLandmarks: true,
        minDetectionConfidence: 0.5, minTrackingConfidence: 0.5 });
      hands.onResults(onResults);
    }
    cameraUsesTasks = useTasks;
    cameraFrame.width = useTasks ? sourceWidth : CAMERA_IDEAL_WIDTH;
    cameraFrame.height = useTasks ? sourceHeight : CAMERA_IDEAL_HEIGHT;
    video.parentElement.classList.toggle("native-letterbox", useTasks);
    running = true;
    generation++;
    resetWindow();
    lastFrameAt = 0;
    nextWordButton.disabled = !acceptsTwoHands();
    el("cameraPlaceholder").hidden = true;
    cameraButton.textContent = "Tắt camera";
    setStatus("Đang tìm bàn tay...", true);
    scheduleCameraFrame();
  } catch (error) {
    showError(`Không bật được camera: ${error.message || error}. Hãy cho phép camera trong trình duyệt.`);
    await stopCamera();
  } finally {
    cameraButton.disabled = false;
  }
}

async function stopCamera() {
  running = false;
  generation++;
  cancelAnimationFrame(rafId);
  if (videoFrameCallbackActive && typeof video.cancelVideoFrameCallback === "function") {
    video.cancelVideoFrameCallback(videoFrameCallbackId);
  }
  videoFrameCallbackActive = false;
  if (stream) stream.getTracks().forEach((track) => track.stop());
  stream = null;
  sourceWidth = 0;
  sourceHeight = 0;
  video.srcObject = null;
  el("cameraResolution").textContent = "—";
  if (hands) {
    try { await hands.close(); } catch { /* send may still be ending */ }
  }
  hands = null;
  if (poses) {
    try { await poses.close(); } catch { /* Ignore cleanup errors. */ }
  }
  poses = null;
  cameraUsesTasks = false;
  video.parentElement.classList.remove("native-letterbox");
  context.clearRect(0, 0, canvas.width, canvas.height);
  el("cameraPlaceholder").hidden = false;
  cameraButton.textContent = "Bật camera";
  resetWindow();
  nextWordButton.disabled = true;
  setStatus("Sẵn sàng bật camera");
}

runSelect.addEventListener("change", () => selectRun(runSelect.value));
modelSelect.addEventListener("change", () => {
  stopGuide();
  cancelUpload();
  generation++;
  resetWindow();
  setModelMeta();
  void loadSelectedModel();
});
cameraTab.addEventListener("click", () => switchView("camera"));
guideTab.addEventListener("click", () => switchView("guide"));
guideSearch.addEventListener("input", renderGuideClasses);
hideGuideButton.addEventListener("click", stopGuide);
sentenceToggle.addEventListener("change", () => {
  sentenceComposer.setEnabled(sentenceToggle.checked);
  renderSentence();
});
clearSentenceButton.addEventListener("click", () => {
  sentenceComposer.clear();
  renderSentence();
});
cameraButton.addEventListener("click", () => {
  if (running) void stopCamera();
  else void startCamera();
});
nextWordButton.addEventListener("click", () => {
  if (!running || !acceptsTwoHands()) return;
  generation++;
  resetWindow();
  setStatus("Đang thu từ mới", true);
});
videoFile.addEventListener("change", () => {
  uploadButton.disabled = !activeModel || !videoFile.files?.length || Boolean(uploadJob);
  el("uploadStatus").textContent = videoFile.files?.length
    ? `Đã chọn: ${videoFile.files[0].name}` : "Chọn model và một file video để bắt đầu.";
});
uploadButton.addEventListener("click", () => {
  const file = videoFile.files?.[0];
  if (!file || !activeModel || uploadJob) return;
  uploadJob = analyzeUploadedVideo(file).finally(() => {
    uploadJob = null;
    cameraButton.disabled = !activeModel;
    uploadButton.disabled = !activeModel || !videoFile.files?.length;
  });
});
window.addEventListener("pagehide", () => {
  cancelUpload();
  if (running) void stopCamera();
  else releaseUploadedVideo();
});
cameraButton.disabled = true;
uploadButton.disabled = true;
renderSentence();
if (typeof window.Hands !== "function") {
  showError("MediaPipe Hands chưa tải được từ gói VOYA. Kiểm tra đường dẫn /vendor/hands.js.");
}
void loadModels();
setInterval(() => { void loadModels(); }, MODEL_REFRESH_MS);
