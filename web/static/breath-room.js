/* Academy call room. All timing comes from the guide's shared phase data. */
// Compare clothing movement only. A matching period alone says nothing about phase.
export class GuideTiming {
  constructor(phases) {
    this.inhale = phases[0].seconds;
    this.exhale = phases[2].seconds;
    this.cycle = phases.reduce((sum, p) => sum + p.seconds, 0);
    this.reset();
  }
  reset() {
    this.samples = [];
    this.band = null;
  }
  compare(seconds, motion) {
    if (motion.band !== this.band || seconds - this.samples.at(-1)?.time > 5) this.reset();
    this.band = motion.band;
    const t = seconds % this.cycle;
    const out = this.cycle - this.exhale;
    // Ignore transitions, including the lag of median optical flow.
    const expected = t >= 1 && t < this.inhale - .3 ? 1 :
      t >= out + 1 && t < this.cycle - .3 ? -1 : 0;
    if (expected && Math.abs(motion.trend) === 1) {
      this.samples.push({time:seconds, expected, aligned:motion.trend === expected});
    }
    this.samples = this.samples.filter(s => seconds - s.time < this.cycle);
    const sides = [1,-1].map(sign => this.samples.filter(s => s.expected === sign));
    if (sides.some(s => s.length < 4 || s.at(-1).time - s[0].time < .7)) return "close";
    const ratio = sides.map(s => s.filter(v => v.aligned).length / s.length);
    if (ratio.every(r => r >= .8)) return "aligned";
    if (ratio.every(r => r <= .2)) return "opposite";
    return "close";
  }
}

export function openRoom({phases, createMirror, getVoice, staticPages}) {
  const room = document.querySelector("#breathingRoom");
  if (room.open || document.hidden) return;
  const find = id => room.querySelector("#room" + id);
  const model = find("Model"), mirror = find("Mirror"), play = find("Play");
  const camera = find("Camera"), watch = find("Watch"), voice = find("Voice");
  const feedback = find("Feedback"), reduce = matchMedia("(prefers-reduced-motion: reduce)");
  const avatar = createMirror(find("Rig"),find("Mode"),reduce);
  const local = !staticPages && ["localhost","127.0.0.1","[::1]"].includes(location.hostname);
  const lifetime = new AbortController();
  const listen = (target,name,fn) => target.addEventListener(name,fn,{signal:lifetime.signal});
  const cycle = phases.reduce((n,p) => n + p.seconds, 0);
  const timing = new GuideTiming(phases);
  const observation = find("Observation"), signal = find("Signal"), tip = find("Tip");
  const paceTips = {
    fast: "Chuyển động nhanh hơn mẫu. Nếu thoải mái, thử thở ra nhẹ và chậm hơn.",
    slow: "Chuyển động chậm hơn mẫu. Bạn cứ giữ nhịp dễ chịu của mình.",
    close: "Thời gian mỗi chu kỳ gần với mẫu. Chưa rõ chuyển động có cùng pha hay không.",
    aligned: "Chuyển động trên áo đang cùng nhịp với mẫu. Cứ giữ vai thư giãn.",
    opposite: "Chuyển động trên áo đang ngược nhịp mẫu. Bạn có thể nghỉ và bắt đầu lại khi thấy thoải mái."
  };
  const paceVoice = {
    fast: "Nhanh hơn mẫu. Thở ra nhẹ thôi.",
    slow: "Cứ giữ nhịp thoải mái nhé.",
    aligned: "Gần nhịp mẫu. Thả lỏng vai nhé.",
    opposite: "Cứ thở tự nhiên, không cần cố."
  };
  const cues = {
    frame:"Lùi lại để camera thấy mặt và cả hai vai.",
    light:"Chưa đủ rõ. Hãy điều chỉnh ánh sáng.",
    moving:"Bạn vừa đổi vị trí. Hãy ngồi yên một chút.",
    settle:"Thả lỏng vai để lấy mốc ban đầu.",
    visible:"Đang thấy hai vai",
    raised:"Hai vai đang cao hơn lúc đầu. Bạn thử thả lỏng vai nhé."
  };
  let start = null, elapsed = 0, phase = -1, tickTimer, muted = false;
  let stream, socket, captureTimer, timeout, cameraVersion = 0, lastCue = "", lastSpoken = -Infinity;
  let ownSpeech = null, phaseDeadline = 0, stablePace = "", consecutive = 0;
  let spokenPace = "", lastMotionAt = 0;
  const setLabel = (node, value) => { if (node.textContent !== value) node.textContent = value; };
  function clearPace() {
    timing.reset();
    observation.hidden = true;
    stablePace = spokenPace = "";
    consecutive = lastMotionAt = 0;
    setLabel(signal, "");
    setLabel(tip, "");
  }
  function showMotion(motion, capturedAt) {
    const now = performance.now();
    observation.hidden = false;
    let label = "Đang tìm chuyển động lặp lại…";
    let hint = "Cứ thở tự nhiên. Cần vài chu kỳ để so sánh.";
    let prompt = "";
    if (motion?.state === "tracking" && Number.isFinite(motion.period) && motion.period > 0) {
      const {period, band} = motion;
      const seconds = elapsed + (capturedAt-start)/1000;
      const pace = period < cycle*.85 ? "fast" : period > cycle*1.15 ? "slow" :
        timing.compare(seconds, motion);
      if (pace === "fast" || pace === "slow") timing.reset();
      if (pace !== stablePace || now-lastMotionAt > 3500) {
        stablePace = pace;
        consecutive = 0;
      }
      lastMotionAt = now;
      consecutive++;
      if (consecutive >= 4) {
        label = (band === "abdomen" ? "Vùng bụng" : "Vùng ngực") + " · khoảng " +
          period.toFixed(1).replace(".", ",") + " giây / chu kỳ";
        hint = paceTips[pace];
        if (pace !== spokenPace) prompt = paceVoice[pace];
      }
    } else if (motion?.state === "weak" || motion?.state === "unstable") {
      timing.reset();
      stablePace = "";
      consecutive = 0;
      label = "Chưa đủ tín hiệu để so sánh";
      hint = "Giữ máy cố định và để cả thân trên trong khung. Bạn vẫn có thể tập theo lời dẫn.";
    } else if (motion?.state === "quiet") {
      label = "Chuyển động chưa rõ";
      hint = "Cứ thở thoải mái, không cần cố theo đồng hồ.";
    } else {
      timing.reset();
      consecutive = 0;
    }
    setLabel(signal,label);
    setLabel(tip,hint);
    // Keep exhalation advice out of the inhale and hold phases.
    if (prompt && phase === 2 && !muted && !ownSpeech &&
        now-lastSpoken > 14000 && phaseDeadline-now > 3500) {
      say(prompt);
      lastSpoken = now;
      spokenPace = stablePace;
    }
  }
  const audio = new Audio();
  const clips = new Map([
    ...phases.map((p,i)=>[p.label,["inhale","hold","exhale"][i]]),
    ...Object.entries(paceVoice).map(([key,text])=>[text,key]),
    ...["raised","frame","moving","light"].map(key=>[cues[key],key])
  ]);
  let watchdog, useClips = false;
  function silence() {
    clearTimeout(watchdog);
    const old=ownSpeech;
    ownSpeech=null;
    room.classList.remove("talking");
    if (old === audio) audio.pause();
    else if (old) window.speechSynthesis?.cancel();
  }
  function say(text) {
    if (muted || !room.open) return;
    silence();
    function finish(line) {
      if (ownSpeech !== line) return;
      clearTimeout(watchdog);
      ownSpeech=null;
      room.classList.remove("talking");
    }
    function fallback() {
      silence();
      useClips=true;
      ownSpeech=audio;
      audio.src=new URL("./assets/room-vi/"+(clips.get(text)||"hello")+".wav",import.meta.url).href;
      audio.onplaying=()=>{ if(ownSpeech===audio) room.classList.add("talking"); };
      audio.onended=()=>finish(audio);
      audio.play().catch(e=>{
        if(ownSpeech!==audio || e.name==="AbortError") return;
        finish(audio);
        voice.textContent="Thử lại âm thanh";
      });
    }
    if (useClips || !getVoice() || !window.speechSynthesis || !window.SpeechSynthesisUtterance) return fallback();
    const line = new SpeechSynthesisUtterance(text);
    line.voice = getVoice();
    line.lang = "vi-VN";
    line.onstart = () => {
      if (ownSpeech !== line) return;
      clearTimeout(watchdog);
      room.classList.add("talking");
    };
    line.onend = () => finish(line);
    line.onerror = () => { if (ownSpeech === line) fallback(); };
    ownSpeech = line;
    watchdog=setTimeout(()=>{if(ownSpeech===line) fallback();},1000);
    try { speechSynthesis.speak(line); } catch { fallback(); }
  }
  function voiceLabel() {
    voice.textContent = muted ? "Bật giọng Việt" : "Tắt giọng Việt";
    voice.title = useClips || !getVoice() ? "Giọng Việt dự phòng trên máy" : getVoice().name;
    voice.setAttribute("aria-pressed", String(!muted));
  }
  let videoSuspended = false;
  function draw() {
    const seconds = (elapsed + (performance.now()-start)/1000) % cycle;
    let i = 0, t = seconds;
    while (i < phases.length-1 && t >= phases[i].seconds) t -= phases[i++].seconds;
    const p = phases[i];
    phaseDeadline = performance.now() + (p.seconds-t)*1000;
    if (i !== phase) {
      phase = i;
      find("Phase").textContent = p.label;
      find("Cue").textContent = p.cue;
      say(p.label);
    }
    const left = Math.ceil(p.seconds-t) + " giây";
    if (find("Clock").textContent !== left) find("Clock").textContent = left;
    if (!reduce.matches) {
      const fraction = i === 0 ? t/p.seconds : i === 1 ? 1 : 1-t/p.seconds;
      room.style.setProperty("--air", String((1-Math.cos(Math.PI*fraction))/2));
      room.style.setProperty("--progress", String(seconds/cycle));
      if (!find("Rig").hidden) {
        if (!model.paused) model.pause();
        videoSuspended = true;
      } else if (model.readyState >= 2) {
        if (Math.abs(model.currentTime-seconds) > .22) model.currentTime = seconds;
        if (videoSuspended) model.play().catch(() => {});
        videoSuspended = false;
      }
    }
    tickTimer = setTimeout(draw, reduce.matches ? Math.max(20, Math.ceil((1-t%1)*1000)) : 80);
  }
  function pause() {
    if (start !== null) {
      elapsed = (elapsed + (performance.now()-start)/1000)%cycle;
      start = null;
      play.textContent = "Tiếp tục";
      find("Phase").textContent = "Đã tạm dừng";
      find("Cue").textContent = "Bạn cứ thở tự nhiên.";
      find("Clock").textContent = "";
    }
    if (socket) stopWatch("Đã dừng quan sát · chỉ xem gương");
    clearTimeout(tickTimer);
    model.pause();
    silence();
  }
  listen(play,"click", () => {
    if (start !== null) return pause();
    start = performance.now();
    phase = -1;
    play.textContent = "Tạm dừng";
    if (!reduce.matches) model.play().catch(() => {});
    draw();
  });
  listen(reduce,"change",pause);
  listen(voice,"click", () => {
    if (voice.textContent === "Thử lại âm thanh") muted = false;
    else muted = !muted;
    voiceLabel();
    if (muted) silence();
    else say(start === null ? "Bạn có thể tập theo nhịp riêng." : phases[phase].label);
  });
  if (window.speechSynthesis) listen(speechSynthesis,"voiceschanged",voiceLabel);

  function stopWatch(message) {
    clearTimeout(timeout);
    clearTimeout(captureTimer);
    const old = socket;
    socket = null;
    old?.close();
    avatar.reset();
    clearPace();
    lastCue = "";
    watch.setAttribute("aria-pressed","false");
    watch.textContent = "Theo dõi chuyển động";
    lastSpoken = -Infinity;
    feedback.textContent = message;
  }
  function cameraLabel(text) {
    camera.title = text;
    camera.setAttribute("aria-label",text);
  }
  function stopCamera() {
    cameraVersion++;
    stopWatch("Camera đang tắt");
    stream?.getTracks().forEach(track => track.stop());
    stream = null;
    mirror.srcObject = null;
    mirror.hidden = true;
    find("Invite").hidden = false;
    watch.hidden = true;
    cameraLabel("Bật camera");
    camera.setAttribute("aria-pressed","false");
  }
  listen(camera,"click", async () => {
    if (stream || camera.getAttribute("aria-pressed") === "true") return stopCamera();
    const version = ++cameraVersion;
    cameraLabel("Hủy yêu cầu");
    camera.setAttribute("aria-pressed","true");
    feedback.textContent = "Đang chờ quyền camera…";
    try {
      const media = await navigator.mediaDevices.getUserMedia({
        audio:false, video:{facingMode:"user",width:{ideal:640},height:{ideal:480},frameRate:{ideal:20}}
      });
      if (version !== cameraVersion || !room.open || document.hidden) {
        media.getTracks().forEach(track => track.stop());
        return;
      }
      stream = media;
      listen(stream.getVideoTracks()[0],"ended",stopCamera);
      mirror.srcObject = stream;
      mirror.hidden = false;
      find("Invite").hidden = true;
      await mirror.play();
      if (version !== cameraVersion) return;
      cameraLabel("Tắt camera");
      watch.hidden = !local;
      feedback.textContent = "Chỉ xem gương · chưa phân tích";
    } catch {
      if (version !== cameraVersion) return;
      stopCamera();
      feedback.textContent = "Không mở được camera. Bạn vẫn có thể tập theo lời dẫn.";
    }
  });
  listen(watch,"click", () => {
    if (socket) return stopWatch("Đã dừng quan sát · chỉ xem gương");
    if (!local || !stream || document.hidden) return;
    const ws = new WebSocket((location.protocol === "https:" ? "wss://" : "ws://") + location.host + "/ws/academy/shoulders");
    socket = ws;
    watch.setAttribute("aria-pressed","true");
    watch.textContent = "Dừng quan sát";
    feedback.textContent = "Đang kết nối trên máy…";
    if (start === null) play.click();
    const canvas = document.createElement("canvas");
    canvas.width = 384; canvas.height = 288;
    const ctx = canvas.getContext("2d",{willReadFrequently:true});
    const failed = () => { if (socket === ws) stopWatch("Chưa thể theo dõi chuyển động · chỉ xem gương"); };
    timeout = setTimeout(failed, 8000);
    let capturedAt;
    function send() {
      if (socket !== ws || !stream || ws.readyState !== WebSocket.OPEN) return;
      if (mirror.readyState < 2 || document.hidden) return failed();
      const w = mirror.videoWidth, h = mirror.videoHeight;
      const scale = Math.min(384/w,288/h);
      capturedAt = performance.now();
      ctx.clearRect(0,0,384,288);
      ctx.drawImage(mirror,(384-w*scale)/2,(288-h*scale)/2,w*scale,h*scale);
      ws.send(ctx.getImageData(0,0,384,288).data.buffer);
      clearTimeout(timeout);
      // Allow for cold loading of MediaPipe only on the very first frame.
      if (!lastCue) feedback.textContent = "Đang kết nối · khởi động bộ theo dõi…";
      timeout = setTimeout(failed, lastCue ? 5000 : 60000);
    }
    ws.onopen = send;
    ws.onclose = ws.onerror = failed;
    ws.onmessage = event => {
      if (ws !== socket) return;
      clearTimeout(timeout);
      const {cue, motion, rig} = JSON.parse(event.data);
      if (!Object.hasOwn(cues,cue)) return failed();
      avatar.update(performance.now()-capturedAt < 900 ? rig : null);
      if (cue !== lastCue) feedback.textContent = cues[cue];
      lastCue = cue;
      if (cue === "visible" && motion && performance.now()-capturedAt < 1000) showMotion(motion,capturedAt);
      else clearPace();
      if (start !== null && ["raised","light","frame"].includes(cue) &&
          performance.now()-lastSpoken > 14000 && !ownSpeech && phaseDeadline-performance.now() > 2500) {
        say(cues[cue]);
        lastSpoken = performance.now();
      }
      captureTimer = setTimeout(send, 200);
    };
  });

  function leave() {
    lifetime.abort();
    pause();
    stopCamera();
    if (room.open) room.close();
    audio.removeAttribute("src");
    audio.load();
    model.removeAttribute("src");
    model.load();
  }
  listen(find("Exit"),"click",leave);
  listen(room,"cancel", e => { e.preventDefault(); leave(); });
  listen(room,"close",leave);
  listen(window,"pagehide",leave);
  listen(window,"hashchange",leave);
  listen(document,"visibilitychange", () => {
    if (document.hidden) { pause(); stopCamera(); }
  });
  find("Privacy").textContent = local
    ? "Bật theo dõi để Coach mô phỏng thân trên và quan sát chuyển động áo tại máy. Không ghi hình, không dùng mic. Không xác nhận kỹ thuật thở."
    : "Chỉ xem gương và tập theo mẫu. Theo dõi chuyển động cần chạy PoseBalance trên localhost. Không ghi hình, không dùng mic.";
  model.src = model.dataset.source;
  model.currentTime = 0;
  play.textContent = "Bắt đầu thở";
  find("Phase").textContent = "Sẵn sàng";
  find("Clock").textContent = "";
  find("Cue").textContent = "Ngồi thoải mái, thả lỏng vai. Bạn có thể thở theo nhịp riêng.";
  room.style.setProperty("--air","0");
  room.style.setProperty("--progress","0");
  voiceLabel();
  clearPace();
  room.showModal();
  say("Mình sẽ thở cùng bạn.");
}
