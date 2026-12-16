// Served only by the local Branch 5C replay harness.
const replay = new URLSearchParams(location.search);
const exercise = replay.get("exercise") === "6";
const run = Number(replay.get("run") || 1);
const compareBuild = replay.has("abBuild");
const compareRaf = replay.has("abRaf");
const recording = document.createElement("video");
recording.src = "/__replay/squats.mp4";
recording.muted = true;
recording.preload = "auto";

function once(element, event) {
  return new Promise((resolve, reject) => {
    element.addEventListener(event, resolve, { once: true });
    element.addEventListener("error", reject, { once: true });
  });
}

Object.defineProperty(navigator.mediaDevices, "getUserMedia", { value: async () => {
  if (recording.readyState < 2) await once(recording, "loadeddata");
  recording.currentTime = 3;
  await once(recording, "seeked");
  const canvas = document.createElement("canvas");
  canvas.width = 640;
  canvas.height = 480;
  const context = canvas.getContext("2d", { alpha: false });
  const draw = () => context.drawImage(recording, 40, 0, 1440, 1080, 0, 0, 640, 480);
  draw();
  const stream = canvas.captureStream(20);
  const track = stream.getVideoTracks()[0];
  const tick = setInterval(() => {
    if (track.readyState === "ended") { clearInterval(tick); return; }
    if (exercise && recording.currentTime >= 24.3) recording.pause();
    draw();
  }, 50);
  return stream;
} });

let saved = false;
const createObjectURL = URL.createObjectURL.bind(URL);
URL.createObjectURL = (blob) => {
  if (blob.type === "application/json" && !saved) {
    saved = true;
    fetch(`/__replay/save?run=${run}&exercise=${exercise ? 6 : 0}&cadence=${replay.get("t3Cadence") || 0}&compare_build=${compareBuild}&compare_raf=${compareRaf}`, {
      method: "POST", body: blob,
    }).then(async (response) => {
      if (!response.ok) throw Error(await response.text());
      document.title = `Edge replay ${run} saved`;
      if (!exercise && run < 3) {
        replay.set("run", String(run + 1));
        if (compareBuild) replay.set("abBuild", String(run + 1));
        if (compareRaf) replay.set("abRaf", String(run + 1));
        location.search = replay;
      }
      else if (compareBuild || compareRaf) document.querySelector("#btnBrandHome").click();
      else if (!exercise || replay.get("t3Cadence") === "34") {
        replay.set("exercise", "6");
        replay.set("t3Cadence", exercise ? "55" : "34");
        location.search = replay;
      } else document.querySelector('[data-t3-step="setup"]').click();
    }).catch((error) => { document.title = `Replay save error: ${error.message}`; });
  }
  return createObjectURL(blob);
};

addEventListener("DOMContentLoaded", () => {
  if (!exercise) {
    document.querySelector("#btnHeroStartAi").click();
    return;
  }
  document.querySelector('[data-launch-tab="tab3"]').click();
  const select = document.querySelector("#t3ExerciseSelect");
  select.value = "6";
  select.dispatchEvent(new Event("change"));
  const download = document.querySelector("#t3DebugRepDownload");
  const warmup = setInterval(async () => {
    if (download.disabled || download.classList.contains("is-hidden")) return;
    clearInterval(warmup);
    await recording.play();
    const finish = setInterval(() => {
      if (recording.currentTime < 24.3) return;
      clearInterval(finish);
      setTimeout(() => download.click(), 700);
    }, 200);
  }, 150);
  document.querySelector("#btnT3StartMirror").click();
});
