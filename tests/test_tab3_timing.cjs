// Run the actual Tab 3 report and message handler with controlled callback order.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const src = fs.readFileSync(require.resolve("../web/static/app.js"), "utf8");
function section(from, to) {
  const a = src.indexOf(from, src.indexOf("async function startTab3Cam"));
  const b = src.indexOf(to, a);
  assert(a > 0 && b > a);
  return src.slice(a, b);
}
const ws = {}, state = { t3Ws: ws, t3Busy: true };
const callbacks = [], repDownload = { disabled: true };
const ctx = vm.createContext({
  ws, state, repDownload, debug: true, v: { videoWidth: 640, videoHeight: 480 },
  navigator: {}, capturePeriod: 55, document: { hidden: false }, jpegCapture: {},
  performance, requestAnimationFrame: cb => callbacks.push(cb),
  $: () => ({ value: "2", getContext() {}, classList: { toggle() {} }, closest() {} }),
  drawPoseFrame() {}, liveCameraCue() {}, friendlyFsm() {},
});
vm.runInContext(section("const repEvents = []", '$("#t3RepCounter").textContent') +
  section("ws.onmessage =", "ws.onclose =") +
  "this.report = buildTab3Report; this.send = () => { state.t3Busy = true; pendingTiming = {sampledAt: 1, sentAt: 2}; };", ctx);
const emit = msg => ws.onmessage({ data: JSON.stringify(msg) });
(async () => {
  ctx.send();
  await emit({ type: "config_ack" });
  assert.equal(state.t3Busy, true);
  const frame = { type: "tab3_frame", quality_gate: { accepted: false } };
  await emit(frame);
  assert.equal(repDownload.disabled, false);
  assert.equal(ctx.report().rows.length, 1);
  assert.equal(ctx.report().rep_events.length, 0);
  assert.equal(ctx.report().capture_to_paint_proxy.n, 0);
  Object.assign(frame, { quality_gate: { accepted: true }, pose_frame: {}, coach: { total_reps: 0 } });
  ctx.send();
  await emit({ ...frame, coaching_paused_for_ack: true });
  ctx.send();
  await emit({ ...frame, stage_ms: { calib: 0 }, angles_deg: Array(9).fill(1) });
  while (callbacks.length) callbacks.shift()();
  state.t3Ws = {};
  state.t3Busy = true;
  await emit(frame);
  assert.equal(state.t3Busy, true);
  const r = ctx.report();
  assert.equal(r.capture_to_paint_proxy.n, 3);
  assert.equal(r.quality_accepted_proxy.n, 2);
  assert.equal(r.full_path_proxy.n, 1);
  assert.equal(r.frame_counts.paused_for_ack, 1);
  console.log("Tab 3 timing PASS");
})().catch(err => { console.error(err); process.exitCode = 1; });
