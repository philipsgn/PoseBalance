const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

const source = fs.readFileSync("web/static/app.js", "utf8");
const html = fs.readFileSync("web/static/index.html", "utf8");
const selectors = new Map();
const node = (selector) => {
  if (!selectors.has(selector)) {
    assert.ok(html.includes(`id="${selector.slice(1)}"`), selector);
    const classes = new Set(["is-hidden"]);
    selectors.set(selector, { classList: {
      add: (name) => classes.add(name), remove: (name) => classes.delete(name),
      contains: (name) => classes.has(name),
    } });
  }
  return selectors.get(selector);
};
const context = vm.createContext({
  $: node, $$: () => [], state: { t1Evidence: [1, 2, 3, 4] },
  renderTab1Evidence() { assert.equal(context.state.t1Evidence.length, 4); },
  updateFooterDockVisibility() {}, playChime() {}, speakGuide() {}, stopTab1Cam() {},
  refreshProfile: async () => {},
});
const prescreenStart = source.indexOf("const PRE_SCREEN_STEPS = ");
vm.runInContext(`${source.slice(prescreenStart, source.indexOf("const preScreenState", prescreenStart))}
  globalThis.prescreenSteps = PRE_SCREEN_STEPS;`, context);
assert.match(context.prescreenSteps[0].cue, /phía trước/);
assert.match(context.prescreenSteps[0].video_url, /step1_frontal/);
assert.match(context.prescreenSteps[1].cue, /Quay lưng/);
assert.equal(context.prescreenSteps.length, 6);
const guidanceStart = source.indexOf("function liveCameraCue(");
vm.runInContext(source.slice(guidanceStart, source.indexOf("function applyTab1GuidanceUi(", guidanceStart)), context);
assert.match(context.computeLiveGuidance(null, {}, 5, 0, "WAITING_FOR_START").text, /Bắt đầu thu dáng đi.*Bỏ qua/);
assert.match(context.computeLiveGuidance({ accepted: true }, {}, 5, 120, "NO_WALKING_MOTION").text, /Chưa phát hiện chuyển động đi bộ/);
const start = source.indexOf("const TAB1_POS_VS_REST_SPEC90_THR = ");
vm.runInContext(source.slice(start, source.indexOf("function resetTab1ScanUi(", start)), context);
const standing = { shd_norm: { value: .02 }, phd_norm: { value: .01 },
  knee_height_diff_norm: { value: .018 }, pelvis_to_ankles_offset_norm: { value: .03 },
  trunk_tilt: { value: 2 }, sample_frames: 70, stability_ok: true };
const fsm = { posture_outputs: [standing, standing,
  { craniovertebral_angle_deg: 72, sample_frames: 70, stability_ok: true },
  { side_forward_bend_angle_deg: 90, sample_frames: 70, stability_ok: true }] };
context.finishTab1Scan(fsm, { gait_status: "SKIPPED_SPACE", predicted_class: null }, { run_id: "test" });
assert.equal(node("#t1ScanSummaryPanel").classList.contains("is-hidden"), false);
assert.equal(node("#t1KpiStrip").classList.contains("is-hidden"), true);
assert.equal(node("#t1SummaryPdfBtn").disabled, false);
assert.match(node("#t1SumGaitLabel").textContent, /Chưa thực hiện/);
assert.equal(node("#t1SumGaitConf").classList.contains("is-hidden"), true);
assert.equal(node("#t1SumRearShd").textContent, "0.020");
assert.equal(node("#t1SumBend").textContent, "90.0°");
assert.match(node("#t1SumStability").textContent, /Bước 4: 70 khung ổn định/);
assert.match(node("#t1SumAlignment").textContent, /Mặt trước.*0\.018.*0\.030.*Mặt sau/);

// Point 3 binary Positive-vs-Rest UI checks (validation-locked Spec >= 90% threshold, no "nguy cơ cao", assumed PPV + UNVERIFIED note)
context.renderTab1Summary(fsm, {
  gait_status: "CLASSIFIED",
  predicted_class: "Positive",
  probabilities: { Negative: 0.2, Neutral: 0.35, Positive: 0.45 },
  positive_probability: 0.45,
  positive_vs_rest_threshold: 0.365628,
  screening_signal: "SIGNAL_CHECK",
  screening_signal_vi: "Tín hiệu cần kiểm tra",
  selective_prediction: { accepted: true, confidence: 0.45 },
});
assert.match(node("#t1SumGaitLabel").textContent, /Positive-vs-Rest.*Tín hiệu cần kiểm tra/);
assert.doesNotMatch(node("#t1SumGaitLabel").textContent, /nguy cơ cao|Âm tính|Trung tính|Dương tính/i);
assert.match(node("#t1SumAdvice").textContent, /PPV minh họa.*UNVERIFIED/);
assert.doesNotMatch(node("#t1SumAdvice").textContent, /nguy cơ cao/i);
context.renderTab1Summary(fsm, {
  gait_status: "CLASSIFIED",
  predicted_class: "Neutral",
  probabilities: { Negative: 0.4, Neutral: 0.45, Positive: 0.15 },
  positive_probability: 0.15,
  positive_vs_rest_threshold: 0.365628,
  screening_signal: "NO_SIGNAL",
  screening_signal_vi: "Chưa ghi nhận tín hiệu bất thường rõ",
  selective_prediction: { accepted: true, confidence: 0.45 },
});
assert.match(node("#t1SumGaitLabel").textContent, /Chưa ghi nhận tín hiệu bất thường rõ/);
assert.doesNotMatch(node("#t1SumGaitLabel").textContent, /nguy cơ cao|Trung tính/i);
assert.doesNotMatch(node("#t1SumGaitConf").textContent, /%/);

// Codex P0 abstention regression: accepted=false with stale positive_probability MUST fail closed (never show normal)
const abstainedSig = context.tab1BinarySignal({
  selective_prediction: { accepted: false },
  positive_probability: 0.34,
  screening_signal: null,
});
assert.equal(abstainedSig.isAvailable, false);
assert.equal(abstainedSig.isAbstained, true);
assert.equal(abstainedSig.posProb, null);
context.renderTab1Summary(fsm, {
  selective_prediction: { accepted: false },
  positive_probability: 0.34,
  screening_signal: null,
});
assert.doesNotMatch(node("#t1SumGaitLabel").textContent, /Chưa ghi nhận tín hiệu bất thường rõ/);
assert.match(node("#t1SumGaitLabel").textContent, /Chưa đủ độ tin cậy/);
assert.match(node("#t1SumAdvice").textContent, /quay lại/);
assert.equal(node("#t1SumGaitConf").classList.contains("is-hidden"), true);

const timingSource = source.slice(source.indexOf("const TAB1_RENDER_AB_ORDER"),
  source.indexOf("async function startTab1Cam("));
const downloads = [];
let time = 90;
Object.assign(context, {
  location: { search: "?debug=1" }, URLSearchParams, navigator: { userAgent: "fixture" },
  tab1VietnameseVoice: null, performance: { now: () => (time += 10) },
  document: { hidden: false, createElement: () => ({ click() {} }) },
  requestAnimationFrame: (callback) => callback(), setTimeout: (callback) => callback(),
  Blob: class { constructor(parts) { this.text = parts.join(""); } },
  URL: { createObjectURL: (blob) => downloads.push(JSON.parse(blob.text)), revokeObjectURL() {} },
});
context.state.t1Evidence = [{ caption: "Bước 1" }];
vm.runInContext(timingSource, context);
assert.equal(context.tab1RenderAbBlock(1000, 999), null);
assert.equal(context.tab1RenderAbBlock(1000, 1899).warmup, true);
assert.equal(context.tab1RenderAbBlock(1000, 1900).warmup, false);
assert.equal(context.tab1RenderAbBlock(1000, 6000).arm, "optimized");
assert.equal(context.tab1RenderAbBlock(1000, 36000).index, 7);
assert.equal(context.tab1RenderAbBlock(1000, 41000), null);
const cadenceOrder = [34, 55, 55, 34, 55, 34, 34, 55];
assert.deepEqual(cadenceOrder.map((_, i) => context.tab1RenderAbBlock(1000, 1900 + i * 5000, cadenceOrder).arm), cadenceOrder);
const probe = context.createTab1TimingProbe({ videoWidth: 1280, videoHeight: 720, srcObject: {
  getVideoTracks: () => [{ getSettings: () => ({ width: 1280, height: 720, frameRate: 20, deviceId: "private-device" }) }],
} });
assert.equal(node("#t1TimingDownloadLive").disabled, true);
probe.record(30, 40, 90, {
  fsm, step: 5, latency_ms: 35, gait_motion_status: "NO_WALKING_MOTION",
  gait_buffer_frames: 120, quality_gate: { accepted: true },
  stage_ms: { decode: 1, pose: 28, rules: 6, pose_prepare: 2, pose_inference: 24, pose_post: 2 },
  session_token: "must not enter report",
});
assert.equal(node("#t1TimingDownloadLive").disabled, false);
node("#t1TimingDownloadLive").onclick();
assert.equal(downloads[0].scan_completed, false);
assert.equal(downloads[0].stationary_warning_frames, 1);
assert.equal(downloads[0].max_gait_buffer_frames, 120);
assert.equal(downloads[0].slowest_five_percent.pose_ms.p95_ms, 28);
assert.equal(downloads[0].capture_to_paint_proxy.mean_ms, 90);
assert.equal(downloads[0].quality_accepted_proxy.n, 1);
assert.equal(downloads[0].camera_settings.fps, 20);
assert.equal(downloads[0].camera_settings.deviceId, undefined);
assert.equal(downloads[0].capture_interval.n, 0);
assert.equal(downloads[0].stages.pose_inference_ms.p95_ms, 24);
assert.equal(downloads[0].stages.paint_first_raf_ms.p95_ms, 10);
assert.equal(downloads[0].stages.paint_second_raf_gap_ms.p95_ms, 10);
assert.ok(!JSON.stringify(downloads[0]).includes("must not enter report"));
probe.finish({ fsm, gait_result: { gait_status: "SKIPPED_SPACE" } });
const timingSummary = JSON.parse(node("#t1TimingReport").textContent);
assert.equal(timingSummary.captured_frames, 1);
assert.equal(timingSummary.rows, undefined);
node("#t1TimingDownloadFinal").onclick();
assert.equal(downloads[1].scan_completed, true);
assert.equal(downloads[1].gait_status, "SKIPPED_SPACE");
assert.equal(downloads[1].rows.length, 1);

const lines = [];
const arcs = [];
const canvasContext = {
  beginPath() {}, stroke() {}, fillRect() {}, fillText() {},
  moveTo(x, y) { this.from = [x, y]; },
  lineTo(x, y) { lines.push([this.strokeStyle, this.from, [x, y]]); },
  arc(x, y, radius, startAngle, endAngle) { arcs.push({ center: [x, y], sweep: endAngle - startAngle }); },
};
context.drawPoseFrame = (ctx, width, height, frame, pose, options) => {
  assert.equal(width, 640);
  assert.equal(height, 360);
  assert.equal(typeof options.mirror, "boolean");
};
context.document.createElement = () => ({
  getContext: () => canvasContext, toDataURL: () => "fixture",
});
const evidenceStart = source.indexOf("function captureTab1Evidence(");
vm.runInContext(source.slice(evidenceStart, source.indexOf("function renderTab1Evidence(", evidenceStart)), context);
const poseFromPixels = (points) => ({
  keypoints: Object.entries(points).map(([name, [x, y]]) => ({ name, x_norm: x / 640, y_norm: y / 360 })),
});
const standingPose = poseFromPixels({
  left_shoulder: [224, 90], right_shoulder: [416, 108], left_hip: [260, 198], right_hip: [400, 210],
  left_knee: [250, 245], right_knee: [390, 257], left_ankle: [240, 326], right_ankle: [360, 326],
});
const frame = { width: 640, height: 360 };
const roundPoint = (point) => point.map(Math.round);
for (const mirror of [false, true]) {
  lines.length = 0;
  context.captureTab1Evidence(frame, standingPose, 2, standing, null, mirror);
  const x = (value) => mirror ? 640 - value : value;
  assert.deepEqual(lines.map(([color, a, b]) => [color, roundPoint(a), roundPoint(b)]), [
    ["#22d3ee", [x(224), 90], [x(416), 108]],
    ["#f472b6", [x(260), 198], [x(400), 210]],
    ["#facc15", [x(320), 99], [x(330), 204]],
    ["#fff", [x(330), 99], [x(330), 204]],
    ["#a7f3d0", [x(250), 245], [x(390), 257]],
    ["#a7f3d0", [x(300), 326], [x(300), 204]],
    ["#a7f3d0", [x(300), 204], [x(330), 204]],
  ]);
}
const bendPose = poseFromPixels({ right_shoulder: [120, 180], right_hip: [300, 180], right_knee: [300, 270] });
context.captureTab1Evidence(frame, bendPose, 4, { side_forward_bend_angle_deg: 90 }, "right", true);
assert.deepEqual(roundPoint(arcs.at(-1).center), [340, 180]);
assert.ok(Math.abs(Math.abs(arcs.at(-1).sweep) - Math.PI / 2) < 1e-6);
const voiceStart = source.indexOf("let tab1VietnameseVoice");
const voiceEvents = [];
const voice = { name: "Giọng Việt fixture", lang: "vi-VN" };
Object.assign(context, {
  window: { location: { search: "" }, speechSynthesis: {
    getVoices: () => [voice], addEventListener() {}, cancel() {},
    speak(utterance) {
      assert.equal(utterance.lang, "vi-VN");
      assert.equal(utterance.voice, voice);
      utterance.onstart();
      utterance.onend();
    },
  } },
  SpeechSynthesisUtterance: class { constructor(text) { this.text = text; } },
});
context.state.t1VoiceEnabled = true;
delete context.tab1VietnameseVoice;
vm.runInContext(source.slice(voiceStart, source.indexOf("function playChime(", voiceStart)), context);
assert.match(node("#t1AudioStatus").textContent, /Giọng Việt fixture/);
context.speakGuide("Thử", { force: true, onPlayback: (event) => voiceEvents.push(event) });
assert.deepEqual(voiceEvents, ["started", "ended"]);
{
  const synth = context.window.speechSynthesis;
  const natural = { name: "Microsoft Hoài My", lang: "vi-VN" };
  const spoken = [], sounds = [];
  synth.getVoices = () => [voice, natural];
  context.refreshTab1Voice();
  synth.speak = u => { assert.equal(u.voice, natural); spoken.push(u.text); };
  context.playChime = type => sounds.push(type);
  for (const [reason, cue] of [["LOW_LIGHTING", /ánh sáng/], ["PARTIAL_BODY_CLIPPED", /Lùi/], ["UNKNOWN", /giữa/]]) {
    for (const step of [1, 2, 3, 4, 5]) {
      const g = context.computeLiveGuidance({ accepted: false, rejection_reasons: [reason],
        user_prompt_vi: "Hãy chụp lại: lỗi" }, {}, step);
      assert.match(g.text, cue);
      assert.doesNotMatch(g.text + g.speech, /chụp lại/i);
    }
  }
  context.announceStep(1, true);
  assert.match(spoken[0], /Bước 1.*chính diện/);
  synth.speaking = true;
  context.state.t1LastSpokenAt = 0;
  context.speakGuide("Không xếp hàng");
  assert.equal(spoken.length, 1);
  synth.speaking = false;
  const guide = (step, fields) => context.announceGuide(context.computeLiveGuidance({accepted:true}, fields, step));
  for (let step = 1; step <= 4; step++) {
    const before = spoken.length;
    for (const hold_elapsed_s of [.55, 1.4, 2.7]) guide(step, {hold_elapsed_s});
    assert.equal(spoken.length, before + 1);
    assert.equal(spoken.at(-1), "Đã khớp khung hình, giữ yên 3 giây.");
    guide(step, {hold_status: step % 2 ? "MOVING" : "UNSTABLE"});
    assert.equal(spoken.at(-1), "Vui lòng đứng yên để đếm lại 3 giây.");
    guide(step, {hold_elapsed_s: .6});
    assert.equal(spoken.length, before + 3);
    context.announceStep(step + 1);
    context.announceStep(step + 1);
    context.state.t1LastSpokenAt = 0;
    guide(step + 1, {cooldown_remaining_s: .5});
    assert.equal(spoken.length, before + 4);
    assert.match(spoken.at(-1), new RegExp("Hoàn thành bước " + step + ".*Tiếp theo bước " + (step + 1)));
  }
  node("#t1ScanSummaryPanel").classList.add("is-hidden");
  context.finishTab1Scan(fsm, { gait_status: "SKIPPED_SPACE", predicted_class: null }, { run_id: "test" });
  assert.match(spoken.at(-1), /Hoàn tất lượt sàng lọc/);
  assert.deepEqual(sounds, ["step", "step", "step", "step", "done"]);
  context.window.location.search = "?debug=1&t1audio=beep";
  context.refreshTab1Voice();
  context.announceStep(1, true);
  assert.equal(sounds.at(-1), "step");
  assert.match(spoken.at(-1), /Hoàn tất lượt sàng lọc/);
}
console.log("Tab 1 skip/PDF, timing report and mirrored evidence geometry passed");

{
  const drawStart = source.indexOf("function drawPoseFrame(");
  const drawing = vm.createContext({});
  vm.runInContext(`${source.slice(0, source.indexOf("const TAB1_LOOPS"))}
    ${source.slice(drawStart, source.indexOf("function drawAngleBadge(", drawStart))}`, drawing);
  const pose = { keypoints: Array.from({ length: 17 }, (_, i) => ({
    name: String(i), x_norm: .1 + i * .04, y_norm: .2 + i * .03, confidence: i === 7 ? .2 : .9,
  })) };
  const trace = (batchStandingOverlay) => {
    const segments = [], points = [];
    let start;
    const ctx = {
      fillRect() {}, beginPath() {}, stroke() {}, fill() {},
      moveTo(x, y) { start = [x, y]; },
      lineTo(x, y) { segments.push([start, [x, y], this.strokeStyle, this.lineWidth]); },
      arc(x, y, radius) { points.push([x, y, radius, this.fillStyle]); },
    };
    drawing.drawPoseFrame(ctx, 640, 480, null, pose, { mirror: true, batchStandingOverlay });
    return { segments, points };
  };
  assert.ok(trace(false).segments.length > 0);
  assert.deepEqual(trace(false), trace(true));
  console.log("Batched overlay preserves mirrored segments, confidence filtering and points");
}

async function checkWebcamJpegCapture() {
  const jpeg = { type: "image/jpeg" };
  const drawSizes = [];
  const canvas = {
    getContext: () => ({ drawImage: (_, x, y, width, height) => drawSizes.push([x, y, width, height]) }),
    toBlob(callback, type, quality) {
      assert.equal(type, "image/jpeg");
      assert.equal(quality, 0.78);
      callback(jpeg);
    },
  };
  let worker, mode = "respond";
  const fixture = vm.createContext({
    document: { createElement: () => canvas },
    performance, setTimeout, clearTimeout,
    OffscreenCanvas: class {},
    createImageBitmap: async () => ({ close() {} }),
    Worker: class {
      constructor() {
        worker = this;
        queueMicrotask(() => this.onmessage({ data: { ready: true } }));
      }
      terminate() { this.closed = true; }
      postMessage(bitmap, transfer) {
        assert.equal(bitmap, transfer[0]);
        if (mode === "respond") this.onmessage({ data: { blob: jpeg, jpeg_ms: 2, worker_draw_ms: 1 } });
        if (mode === "fail") this.onerror();
      }
    },
  });
  const begin = source.indexOf("function createWebcamJpegCapture(");
  vm.runInContext(source.slice(begin, source.indexOf("// ==================== TAB 1 HANDLERS", begin)), fixture);
  const video = { videoWidth: 1280, videoHeight: 720 };
  const capture = fixture.createWebcamJpegCapture(video, true);
  const result = await capture.capture();
  assert.equal(result.blob, jpeg);
  assert.equal(result.profile.jpeg_path, "worker");
  assert.deepEqual(drawSizes[0], [0, 0, 640, 360]);
  mode = "fail";
  const failed = await capture.capture();
  assert.equal(failed.profile.jpeg_path, "fallback");
  assert.equal(failed.profile.jpeg_fallback_reason, "worker_runtime_error");
  assert.equal(worker.closed, true);
  mode = "respond";
  assert.equal((await capture.capture()).profile.jpeg_path, "worker");
  mode = "pending";
  const interrupted = fixture.createWebcamJpegCapture(video, true);
  const pending = interrupted.capture();
  await Promise.resolve();
  interrupted.close();
  assert.equal(await pending, null);
  assert.equal(worker.closed, true);
  let onVideoFrame, cancelled;
  const fresh = fixture.createWebcamJpegCapture({
    ...video,
    requestVideoFrameCallback(callback) { onVideoFrame = callback; return 7; },
    cancelVideoFrameCallback(id) { cancelled = id; },
  }, false, true);
  onVideoFrame(0, { presentedFrames: 8 });
  assert.equal(fresh.hasFreshFrame(), true);
  assert.equal((await fresh.capture()).profile.presented_frame, 8);
  assert.equal(fresh.hasFreshFrame(), false);
  onVideoFrame(0, { presentedFrames: 9 });
  assert.equal(fresh.hasFreshFrame(), true);
  fresh.close();
  assert.equal(cancelled, 7);
  console.log("Webcam worker capture, 640 px cap, JPEG fallback and cleanup passed");
}

checkWebcamJpegCapture().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
