const IS_STATIC_PAGES = typeof window !== "undefined" && Boolean(window.POSEBALANCE_STATIC_PAGES);
const STATIC_BACKEND_NOTE_VI =
  "philipsgn.github.io/PoseBalance đang chạy Cổng Kiến thức & Khảo sát Sàng lọc ở chế độ tĩnh. Sàng lọc AI thời gian thực (MediaPipe, ST-GCN-lite, HRNet-W18, Residual MLP) cần chạy cục bộ qua start_local.bat hoặc lệnh: uvicorn web.app:app --port 8765.";

const COCO_EDGES = [
  [5, 6], [5, 7], [7, 9], [6, 8], [8, 10],
  [5, 11], [6, 12], [11, 12], [11, 13], [13, 15], [12, 14], [14, 16]
];

const TAB1_LOOPS = {
  1: { path: "/assets/anatomy_loops/tab1_step1_frontal.webm", deg: "Chính diện · 0°", hint: "Đứng thẳng, thả lỏng vai và nhìn vào camera." },
  2: { path: null, deg: "Quay lưng · 180°", hint: "Quay lưng hẳn về camera và đứng thẳng, thả lỏng vai." },
  3: { path: "/assets/anatomy_loops/tab1_step2_sagittal.webm", deg: "Quay ngang", hint: "Đứng thẳng, xoay cả vai và hông sang ngang." },
  4: { path: "/assets/anatomy_loops/tab1_step3_bend90.webm", deg: "Cúi vừa phải · Nhìn nghiêng 90°", hint: "Giữ gối thẳng, cúi thân gần ngang bàn. Dừng nếu khó chịu." },
  5: { path: "/assets/anatomy_loops/tab1_step4_gait.webm", deg: "Đi bộ tự nhiên", hint: "Đi thẳng trong vùng camera đủ rộng." }
};

const TAB3_EXERCISES = {
  1: { name: "Arm Abduction", path: "/assets/training/rehab60v1/01-arm-abduction.mp4", deg: "0° Chính diện" },
  2: { name: "Arm V-W", path: "/assets/training/rehab60v1/02-arm-vw.mp4", deg: "0° Chính diện" },
  3: { name: "Elevated Push-ups", path: "/assets/training/rehab60v1/03-elevated-pushup.mp4", deg: "90° Nghiêng bên" },
  4: { name: "Leg Abduction", path: "/assets/training/rehab60v1/04-leg-abduction.mp4", deg: "0° Chính diện" },
  5: { name: "Leg Lunge", path: "/assets/training/rehab60v1/05-leg-lunge.mp4", deg: "0° Chính diện" },
  6: { name: "Squats", path: "/assets/training/rehab60v1/06-squat.mp4", deg: "0° Chính diện" }
};

const FSM_LABELS = {
  IDLE: "Sẵn sàng",
  STEP1_FRONTAL_HOLD: "Bước 1 · Chính diện",
  STEP2_REAR_HOLD: "Bước 2 · Đứng quay lưng",
  STEP3_SIDE_90_HOLD: "Bước 3 · Nghiêng 90°",
  STEP4_SIDE_BEND_90: "Bước 4 · Cúi gập 90°",
  READY_FOR_STEP5: "Bước 5 · Dáng đi",
  REP_ACTIVE: "Đang tập",
  COOLDOWN: "Hoàn thành nhịp"
};

const SCOPE_LABELS = {
  FULL_SPINE_OK: "Toàn trục đạt chuẩn",
  CHEST_INCOMPLETE: "Thiếu vùng cột sống",
  PARTIAL_REGIONAL_ONLY: "Phim tách vùng (tham khảo)",
  QUALITY_REJECTED: "Ảnh chưa đạt chuẩn"
};

const RECON_LABELS = {
  NOT_COMPARABLE: "Cần đủ 2 bước",
  CONSISTENT: "Đồng thuận kỹ thuật",
  AGREE: "Đồng thuận kỹ thuật",
  MATCH: "Đồng thuận kỹ thuật",
  DISCORDANT: "Có chênh lệch giữa 2 nguồn",
  MISMATCH: "Có chênh lệch giữa 2 nguồn"
};

const state = {
  sessionToken: localStorage.getItem("pb_session_token") || "",
  profileId: localStorage.getItem("pb_profile_id") || "",
  email: localStorage.getItem("pb_email") || "",
  cobbMaxDeg: null,
  cobbUncertaintyDeg: null,
  cobbAdvisoryAcknowledged: false,
  filmScopeStatus: "FULL_SPINE_OK",
  manualBoxes: [],
  lastXray: null,
  xrayRevision: 0,
  profileRevision: 0,
  portalData: null,
  activeCategory: "Tất cả",
  articlePage: 1,
  articlesPerPage: 3,
  activeArticleTab: "tab1",
  t1Mode: "scan",
  t1FacingMode: "user",
  t1Starting: false,
  t1Stream: null,
  t1Ws: null,
  t1Busy: false,
  t1Timer: null,
  t1CancelAdmission: null,
  t1Capture: null,
  t1VoiceEnabled: true,
  t1LastSpoken: "",
  t1LastSpokenAt: 0,
  t1LastAutoStep: 1,
  t1AudioCtx: null,
  lastTab1Result: null,
  t3Step: "setup",
  t3FacingMode: "user",
  t3Starting: false,
  t3Stream: null,
  t3Ws: null,
  t3Busy: false,
  t3Timer: null,
  t3Capture: null,
  hasCompletedScan: false,
  waveformChart: null,
  tempoChart: null
};

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

function authHeaders() {
  return state.sessionToken ? { "X-Session-Token": state.sessionToken } : {};
}

function wsUrl(path) {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${location.host}${path}`;
}

function friendlyFsm(code) {
  return FSM_LABELS[code] || code || "Sẵn sàng";
}

function friendlyScope(code) {
  return SCOPE_LABELS[code] || code || "--";
}

function friendlyRecon(code) {
  return RECON_LABELS[code] || code || "Cần đủ 2 bước";
}

// ==================== TWO-SPACE SWITCHER ====================
function isWorkspaceVisible() {
  const ws = $("#workspaceView");
  return Boolean(ws && !ws.classList.contains("is-hidden"));
}

function scrollBehavior() {
  return window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "instant" : "smooth";
}

function closeWsMenu() {
  const dd = $("#wsMenuDropdown");
  const btn = $("#btnWsMenuToggle");
  if (dd) dd.classList.add("is-hidden");
  if (btn) btn.setAttribute("aria-expanded", "false");
}

function activateTab(tabId) {
  const target = tabId || "tab1";
  if (target !== "tab1") stopTab1Cam();
  if (target !== "tab3") stopTab3Cam();
  let activeLabel = "1. Sàng lọc tư thế";
  $$(".tab-btn").forEach((b) => {
    const on = b.dataset.tab === target;
    b.tabIndex = on ? 0 : -1;
    b.classList.toggle("is-active", on);
    b.setAttribute("aria-selected", String(on));
    if (on) activeLabel = b.querySelector("span")?.textContent?.trim() || activeLabel;
  });
  const labelEl = $("#wsActiveTabLabel");
  if (labelEl) labelEl.textContent = activeLabel;
  $("#btnWsMenuToggle").setAttribute("aria-label", `Chuyển công cụ. Đang chọn ${activeLabel}`);
  closeWsMenu();
  $$(".tab-panel").forEach((p) => p.classList.toggle("is-active", p.id === target));
  if (isWorkspaceVisible()) {
    if (target === "tab1" && state.t1Mode === "scan") startTab1Cam();
    if (target === "tab3" && state.t3Step === "mirror") startTab3Cam();
  }
}

function ensureStaticPagesBanner() {
  if (!IS_STATIC_PAGES) return;
  const host = $("#workspaceView .workspace");
  if (!host || $("#staticPagesWorkspaceBanner")) return;
  const banner = document.createElement("div");
  banner.id = "staticPagesWorkspaceBanner";
  banner.className = "static-pages-banner";
  banner.setAttribute("role", "status");
  banner.innerHTML =
    "<strong>Chế độ xem tĩnh (GitHub Pages):</strong> <code>philipsgn.github.io/PoseBalance</code> lưu trữ " +
    "Cổng Kiến thức &amp; Khảo sát Sàng lọc. Công cụ sàng lọc AI trực tiếp " +
    "(MediaPipe + ST-GCN-lite + HRNet-W18 + Residual MLP) chạy cục bộ bằng <code>start_local.bat</code> " +
    "hoặc <code>uvicorn web.app:app --port 8765</code>.";
  host.prepend(banner);
}

function openWorkspace(tabId = "tab1") {
  pauseBreathing();
  ensureStaticPagesBanner();
  document.body.classList.add("in-workspace");
  $("#portalView")?.classList.add("is-hidden");
  $("#portalFooter")?.classList.add("is-hidden");
  $("#preScreenVisual video")?.pause();
  $("#preScreenView")?.classList.add("is-hidden");
  $("#portalNav")?.classList.add("is-hidden");
  $("#btnEnterWorkspaceTop")?.classList.add("is-hidden");
  $("#workspaceActions")?.classList.remove("is-hidden");
  $("#workspaceView")?.classList.remove("is-hidden");
  $("#workspaceNav")?.classList.remove("is-hidden");
  activateTab(tabId);
  window.scrollTo({ top: 0, behavior: scrollBehavior() });
}

function openPortal(anchorId = null) {
  stopTab1Cam();
  stopTab3Cam();
  document.body.classList.remove("in-workspace");
  $("#workspaceView")?.classList.add("is-hidden");
  $("#preScreenVisual video")?.pause();
  $("#preScreenView")?.classList.add("is-hidden");
  $("#workspaceNav")?.classList.add("is-hidden");
  $("#workspaceActions")?.classList.add("is-hidden");
  $("#portalView")?.classList.remove("is-hidden");
  $("#portalFooter")?.classList.remove("is-hidden");
  $("#portalNav")?.classList.remove("is-hidden");
  $("#btnEnterWorkspaceTop")?.classList.remove("is-hidden");
  if (anchorId) {
    const target = document.getElementById(anchorId);
    if (target) target.scrollIntoView({ behavior: scrollBehavior() });
  } else {
    window.scrollTo({ top: 0, behavior: scrollBehavior() });
  }
}

// ==================== PRE-SCREENING VISUAL ORIENTATION WIZARD ====================
const PRE_SCREEN_STEPS = [
  {
    key: "shoulders",
    cue: "Đứng thẳng tự nhiên · Quan sát từ phía trước",
    question: "Hai bên vai có bên cao bên thấp rõ rệt không?",
    yesLabel: "Có",
    noLabel: "Không",
    image_url: "/assets/prescreen_1_shoulders.webp",
    alt: "Quan sát độ cao hai vai",
    video_url: "/assets/anatomy_loops/tab1_step1_frontal.webm"
  },
  {
    key: "scapula",
    cue: "Quay lưng, thả lỏng hai tay · Quan sát vùng lưng trên",
    question: "Một bên xương bả vai có nhô ra hoặc nổi rõ hơn bên còn lại không?",
    yesLabel: "Có",
    noLabel: "Không",
    image_url: "/assets/prescreen_2_scapula.webp",
    alt: "Minh họa 3D lâm sàng vùng lưng trên chỉ rõ một bên xương bả vai nhô nổi rõ hơn bên còn lại"
  },
  {
    key: "waist",
    cue: "Đứng cân trên hai chân · Quan sát vùng eo hông",
    question: "Hai nếp eo hoặc mực hông trái – phải có bị lệch không đều nhau?",
    yesLabel: "Có",
    noLabel: "Không",
    image_url: "/assets/prescreen_3_waist.webp",
    alt: "Minh họa 3D lâm sàng vùng eo hông với mũi tên chỉ nếp eo lệch sâu hơn và đường mực hông nghiêng"
  },
  {
    key: "curve",
    cue: "Quan sát dọc theo cột sống lưng khi đứng thẳng",
    question: "Khi nhìn dọc sống lưng, có thấy đường cong chữ C hoặc chữ S lộ rõ không?",
    yesLabel: "Có",
    noLabel: "Không",
    image_url: "/assets/prescreen_4_curve.webp",
    alt: "Minh họa 3D lâm sàng dọc cột sống lưng cho thấy đường cong chữ S lệch khỏi trục thẳng đứng"
  },
  {
    key: "forward_bend",
    cue: "Cúi gập người về trước 90° · Hai tay buông tự nhiên",
    question: "Một bên khung sườn hoặc thắt lưng có gồ cao hơn hẳn bên kia khi cúi gập không?",
    yesLabel: "Có",
    noLabel: "Không",
    image_url: "/assets/prescreen_5_forward_bend.webp",
    alt: "Minh họa 3D lâm sàng tư thế cúi gập người về trước 90 độ lộ phần khung sườn gồ cao hơn ở một bên"
  },
  {
    key: "has_xray",
    cue: "Định hướng công cụ AI phù hợp trên máy tính",
    question: "Bạn hiện có sẵn ảnh phim X-Quang cột sống toàn trục gần đây không?",
    yesLabel: "Đã có phim X-Quang",
    noLabel: "Chưa có phim",
    image_url: "/assets/prescreen_6_xray.webp",
    alt: "Minh họa 3D phim X-Quang cột sống toàn trục có 4 thanh che thông tin cá nhân ở viền và đường đo góc Cobb"
  }
];

const preScreenState = { stepIdx: 0, answers: {}, direction: "next" };

function triggerStageAnim(node, dir = "next") {
  if (!node) return;
  node.classList.remove("anim-next", "anim-prev");
  void node.offsetWidth;
  node.classList.add(dir === "prev" ? "anim-prev" : "anim-next");
}

function openPreScreen() {
  stopTab1Cam();
  stopTab3Cam();
  document.body.classList.remove("in-workspace");
  preScreenState.stepIdx = 0;
  preScreenState.answers = {};
  preScreenState.direction = "next";
  PRE_SCREEN_STEPS.forEach((s) => {
    if (!s.image_url) return;
    const preload = new Image();
    preload.src = s.image_url;
  });
  pauseBreathing();
  $("#portalView")?.classList.add("is-hidden");
  $("#portalFooter")?.classList.add("is-hidden");
  $("#workspaceView")?.classList.add("is-hidden");
  $("#portalNav")?.classList.add("is-hidden");
  $("#workspaceNav")?.classList.add("is-hidden");
  $("#workspaceActions")?.classList.add("is-hidden");
  $("#btnEnterWorkspaceTop")?.classList.add("is-hidden");
  $("#preScreenView")?.classList.remove("is-hidden");
  renderPreScreenStep();
  window.scrollTo({ top: 0, behavior: scrollBehavior() });
}

function renderPreScreenStep() {
  const idx = preScreenState.stepIdx;
  const total = PRE_SCREEN_STEPS.length;
  const step = PRE_SCREEN_STEPS[idx];
  const stepCard = $("#preScreenStepCard");
  $("#preScreenResult")?.classList.add("is-hidden");
  stepCard?.classList.remove("is-hidden");

  const progText = $("#preScreenProgressText");
  if (progText) progText.textContent = `Bước ${idx + 1} / ${total}`;
  const progFill = $("#preScreenProgressFill");
  if (progFill) progFill.style.width = `${((idx + 1) / total) * 100}%`;

  const cue = $("#preScreenPostureCue");
  if (cue) cue.textContent = step.cue;
  const qEl = $("#preScreenQuestion");
  if (qEl) qEl.textContent = step.question;
  const vis = $("#preScreenVisual");
  if (vis) {
    if (step.video_url && !window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      const video = el("video", "prescreen-img");
      video.src = step.video_url;
      video.muted = true;
      video.playsInline = true;
      video.loop = true;
      video.autoplay = !window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      vis.replaceChildren(video);
    } else {
      const img = el("img", "prescreen-img");
      img.src = step.image_url;
      img.alt = step.alt;
      img.loading = "eager";
      img.decoding = "async";
      vis.replaceChildren(img);
    }
  }

  const choices = $("#preScreenChoices");
  if (choices) {
    choices.innerHTML = "";
    const curVal = preScreenState.answers[step.key];
    [
      { val: true, label: step.yesLabel },
      { val: false, label: step.noLabel }
    ].forEach((opt) => {
      const b = el("button", "prescreen-choice-btn", opt.label);
      b.type = "button";
      if (curVal === opt.val) b.classList.add("is-selected");
      b.addEventListener("click", () => {
        preScreenState.answers[step.key] = opt.val;
        preScreenState.direction = "next";
        if (idx + 1 < total) {
          preScreenState.stepIdx = idx + 1;
          renderPreScreenStep();
        } else {
          renderPreScreenResult();
        }
      });
      choices.append(b);
    });
  }
  $("#btnPreScreenPrev")?.classList.toggle("is-hidden", idx === 0);
  triggerStageAnim(stepCard, preScreenState.direction);
}

function renderPreScreenResult() {
  $("#preScreenStepCard")?.classList.add("is-hidden");
  const resultCard = $("#preScreenResult");
  resultCard?.classList.remove("is-hidden");
  const progText = $("#preScreenProgressText");
  if (progText) progText.textContent = "Hoàn tất 6 / 6";
  const progFill = $("#preScreenProgressFill");
  if (progFill) progFill.style.width = "100%";

  const signKeys = ["shoulders", "scapula", "waist", "curve", "forward_bend"];
  const signsCount = signKeys.filter((k) => preScreenState.answers[k] === true).length;
  const hasXray = preScreenState.answers.has_xray === true;

  let tierTitle = "Chưa ghi nhận dấu hiệu lệch rõ qua quan sát";
  let tierColor = "#059669";
  let needleDeg = -60;
  if (signsCount >= 3) {
    tierTitle = `Ghi nhận ${signsCount}/5 dấu hiệu cần kiểm tra kỹ hơn`;
    tierColor = "#DC2626";
    needleDeg = 60;
  } else if (signsCount >= 1) {
    tierTitle = `Ghi nhận ${signsCount}/5 dấu hiệu lệch nhẹ nên theo dõi`;
    tierColor = "#D97706";
    needleDeg = 0;
  }

  let targetTab = "tab1";
  let launchLabel = "Vào Sàng lọc Camera & Ảnh đứng (Tab 1) →";
  let summary = "Bạn chưa có phim X-Quang: hãy dùng Tab 1 để đo tỷ lệ lệch vai (SHD), lệch hông (PHD) và dáng đi không xâm lấn trên camera hoặc ảnh chụp.";
  let showAltTab1 = false;

  if (hasXray) {
    targetTab = "tab2";
    launchLabel = "Vào Công cụ Soi phim X-Quang (Tab 2) →";
    summary = "Bạn đã có phim X-Quang: hệ thống sẽ tự che thông tin 4 viền (PII), kiểm tra phim toàn trục và ước lượng góc Cobb tham khảo trước khi gặp bác sĩ.";
  } else if (signsCount === 0) {
    targetTab = "tab3";
    launchLabel = "Vào Gương tập Phục hồi Đối xứng (Tab 3) →";
    summary = "Chưa thấy dấu hiệu lệch rõ khi quan sát: bạn có thể bắt đầu các bài vận động đối xứng giữ trục cột sống hoặc đo kiểm chứng qua camera ở Tab 1.";
    showAltTab1 = true;
  }

  const gauge = $("#preScreenGauge");
  if (gauge) {
    gauge.innerHTML = `
      <svg viewBox="0 0 220 125" fill="none" xmlns="http://www.w3.org/2000/svg">
        <path d="M26 105 A84 84 0 0 1 78 30" stroke="#059669" stroke-width="14" stroke-linecap="round"/>
        <path d="M86 27 A84 84 0 0 1 134 27" stroke="#D97706" stroke-width="14" stroke-linecap="round"/>
        <path d="M142 30 A84 84 0 0 1 194 105" stroke="#DC2626" stroke-width="14" stroke-linecap="round"/>
        <g transform="translate(110 105)">
          <g id="preScreenNeedle" class="prescreen-gauge-needle" style="transform: rotate(-84deg);">
            <path d="M-4 0 L0 -66 L4 0 Z" fill="${tierColor}"/>
            <circle cx="0" cy="0" r="8" fill="#0F2942"/>
          </g>
        </g>
      </svg>`;
    requestAnimationFrame(() => {
      requestAnimationFrame(() => {
        const needle = $("#preScreenNeedle");
        if (needle) needle.style.transform = `rotate(${needleDeg}deg)`;
      });
    });
  }
  const lvl = $("#preScreenLevel");
  if (lvl) {
    lvl.textContent = tierTitle;
    lvl.style.color = tierColor;
  }
  const sumEl = $("#preScreenSummaryText");
  if (sumEl) sumEl.textContent = summary;

  const launchBtn = $("#btnPreScreenLaunch");
  if (launchBtn) {
    launchBtn.textContent = launchLabel;
    launchBtn.onclick = () => openWorkspace(targetTab);
  }
  const altBtn = $("#btnPreScreenAltTab1");
  if (altBtn) {
    altBtn.classList.toggle("is-hidden", !showAltTab1);
    altBtn.onclick = () => openWorkspace("tab1");
  }
  triggerStageAnim(resultCard, "next");
}

$("#btnPreScreenPrev")?.addEventListener("click", () => {
  if (preScreenState.stepIdx > 0) {
    preScreenState.stepIdx -= 1;
    preScreenState.direction = "prev";
    renderPreScreenStep();
  }
});
$("#btnPreScreenBackHome")?.addEventListener("click", () => openPortal());
$("#btnPreScreenSkip")?.addEventListener("click", () => openWorkspace("tab1"));
$("#btnPreScreenRestart")?.addEventListener("click", () => openPreScreen());

$("#btnEnterWorkspaceTop")?.addEventListener("click", () => openPreScreen());
$("#btnHeroStartAi")?.addEventListener("click", () => openWorkspace("tab1"));
$("#btnReferralLaunchTab2")?.addEventListener("click", () => openWorkspace("tab2"));
$("#btnBackToPortal")?.addEventListener("click", () => {
  closeWsMenu();
  openPortal();
});
$("#btnBrandHome")?.addEventListener("click", () => openPortal());
$("#btnWsMenuToggle")?.addEventListener("click", (e) => {
  e.stopPropagation();
  const dd = $("#wsMenuDropdown");
  const btn = $("#btnWsMenuToggle");
  if (!dd || !btn) return;
  const opening = dd.classList.contains("is-hidden");
  dd.classList.toggle("is-hidden", !opening);
  btn.setAttribute("aria-expanded", String(opening));
  if (opening) dd.querySelector('[aria-selected="true"]')?.focus();
});
$("#wsMenuDropdown").addEventListener("keydown", (event) => {
  const tabs = $$("#wsMenuDropdown [role=tab]");
  const index = tabs.indexOf(event.target);
  if (index < 0) return;
  const destinations = { ArrowDown: index + 1, ArrowUp: index - 1, Home: 0, End: tabs.length - 1 };
  if (!Object.hasOwn(destinations, event.key)) return;
  event.preventDefault();
  // Only Enter/Space activates a tool, so browsing never starts a webcam.
  tabs[(destinations[event.key] + tabs.length) % tabs.length].focus();
});
$("#workspaceNav").addEventListener("focusout", (event) => {
  if (!event.currentTarget.contains(event.relatedTarget)) closeWsMenu();
});
document.addEventListener("click", (e) => {
  const nav = $("#workspaceNav");
  const dd = $("#wsMenuDropdown");
  if (!nav || !dd || dd.classList.contains("is-hidden")) return;
  if (!nav.contains(e.target)) closeWsMenu();
});
$$("[data-launch-tab]").forEach((btn) => {
  btn.addEventListener("click", () => openWorkspace(btn.dataset.launchTab));
});

$$(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    activateTab(btn.dataset.tab);
    $("#btnWsMenuToggle").focus({ preventScroll: true });
  });
});

// ==================== PORTAL CONTENT & READER ====================
const FALLBACK_EXPLORE_ARTICLES = [
  {
    id: "tam-quan-trong-cot-song",
    category: "Kiến thức nền",
    title: "Vì sao cột sống khỏe mạnh quyết định chất lượng cuộc sống người trẻ?",
    summary: "Cột sống là trục nâng đỡ lồng ngực, bảo vệ tủy sống và giữ thăng bằng đầu – vai – khung chậu trong mọi hoạt động mỗi ngày.",
    read_time_min: 4,
    updated_at: "2026-12-15",
    source_label: "Cẩm nang PoseBalance",
    source_url: "https://medlineplus.gov/scoliosis.html",
    source_url_label: "Nguồn tham khảo chính thống: MedlinePlus (NIH Hoa Kỳ) ↗",
    image_url: "/assets/photo_student_posture_standing.webp",
    target_tab: "tab1",
    is_external: false,
    key_takeaways: [
      "Trục cột sống cân bằng giúp lồng ngực giãn nở thuận lợi cho hô hấp và giảm mỏi cơ lưng – cổ.",
      "Đa số vẹo cột sống tự phát tuổi dậy thì ít đau sớm, nên theo dõi sớm rất có giá trị."
    ],
    sections: [
      {
        heading: "Chủ động bảo vệ cột sống mỗi ngày",
        body: "Giữ tư thế cân bằng khi học tập, tránh đeo cặp lệch một bên và đi khám chuyên khoa Chấn thương Chỉnh hình khi thấy lệch vai rõ."
      }
    ]
  },
  {
    id: "5-sai-lam-cong-dong-viet-nam",
    category: "Khảo sát cộng đồng",
    title: "5 sai lầm phổ biến khi tự kiểm tra cột sống và tập theo video trên mạng",
    summary: "Xem video tự vặn lưng ở nhà, nhờ cộng đồng đoán ảnh lưng qua mắt thường hay đăng nguyên phim X-Quang lên mạng đều tiềm ẩn rủi ro.",
    read_time_min: 6,
    updated_at: "2026-12-14",
    source_label: "Scoliosis Support & Research (SSR)",
    source_url: "https://ssr.org.uk/",
    source_url_label: "Nguồn tham khảo cộng đồng: Scoliosis Support & Research (SSR) ↗",
    image_url: "/assets/photo_student_phone_twist.webp",
    is_external: false,
    key_takeaways: [
      "Tự bẻ lưng theo video ngắn dễ gây căng đau khớp đốt sống.",
      "Luôn che họ tên, ngày sinh và mã hồ sơ ở 4 góc phim trước khi chia sẻ.",
      "Phim phổi (CHEST) không thay thế phim toàn trục T1–L5 để đo góc Cobb."
    ],
    sections: [
      {
        heading: "An toàn trước lời khuyên truyền miệng",
        body: "Không tự ý tập Yoga vặn xoắn sâu hoặc nắn chỉnh cột sống khi chưa có ý kiến từ bác sĩ chuyên khoa Chấn thương Chỉnh hình."
      }
    ]
  },
  {
    id: "pickleball-the-thao-cot-song",
    category: "Thể thao & Cột sống",
    title: "Những tư thế không ngờ tới dễ gây hại cột sống khi chơi Pickleball",
    summary: "Cúi gập người với bóng thấp kết hợp xoay hông đột ngột trên sân dễ tạo lực xé lớn lên thắt lưng nếu bỏ qua kỹ thuật hạ trọng tâm.",
    read_time_min: 6,
    updated_at: "2026-12-12",
    source_label: "Harvard Health & Chỉnh hình Thể thao",
    source_url: "https://www.health.harvard.edu/staying-healthy/preserving-your-back-while-playing-sports",
    source_url_label: "Nguồn tham khảo bảo vệ lưng khi chơi thể thao (Harvard Health) ↗",
    image_url: "/assets/photo_pickleball_posture.webp",
    is_external: false,
    key_takeaways: [
      "Luôn khuỵu gối hạ trọng tâm thay vì khóa gối rồi gập tròn thắt lưng với bóng thấp.",
      "Khởi động kỹ khớp hông, vai và cơ cốt lõi 8–10 phút trước khi thi đấu."
    ],
    sections: [
      {
        heading: "Chơi thể thao đối xứng và kiểm soát tư thế cúi với bóng",
        body: "Di chuyển bước chân nhỏ áp sát bóng thay vì với xa và vặn xoắn thắt lưng bất ngờ."
      }
    ]
  }
];

function createMinimalArrowIcon() {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("width", "18");
  svg.setAttribute("height", "18");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("fill", "none");
  svg.setAttribute("stroke", "currentColor");
  svg.setAttribute("stroke-width", "1.8");
  svg.setAttribute("aria-hidden", "true");
  const path = document.createElementNS(ns, "path");
  path.setAttribute("d", "M5 12h13m0 0-4.5-4.5M18 12l-4.5 4.5");
  path.setAttribute("stroke-linecap", "round");
  path.setAttribute("stroke-linejoin", "round");
  svg.append(path);
  return svg;
}

function renderArticleGrid() {
  const rawArticles = state.portalData?.articles?.length ? state.portalData.articles : FALLBACK_EXPLORE_ARTICLES;
  const sorted = [...rawArticles].sort((a, b) =>
    String(b.updated_at || "").localeCompare(String(a.updated_at || ""))
  );
  const perPage = state.articlesPerPage || 3;
  const totalPages = Math.max(1, Math.ceil(sorted.length / perPage));
  if (state.articlePage > totalPages) state.articlePage = totalPages;
  if (state.articlePage < 1) state.articlePage = 1;

  const start = (state.articlePage - 1) * perPage;
  const pageItems = sorted.slice(start, start + perPage);

  const countMeta = $("#articlesCountMeta");
  if (countMeta) {
    countMeta.textContent = `Mới nhất đến cũ nhất · Trang ${state.articlePage}/${totalPages} (${sorted.length} bài)`;
  }

  const grid = $("#articlesGrid");
  if (!grid) return;
  grid.innerHTML = "";
  for (const art of pageItems) {
    const col = el("article", "article-col");
    const top = el("div");
    if (art.image_url) {
      const thumb = el("img", "article-thumb-img");
      thumb.loading = "lazy";
      thumb.src = art.image_url;
      thumb.alt = art.title;
      thumb.addEventListener("click", () => openArticleModal(art));
      top.append(thumb);
    }
    const meta = el("div", "article-meta");
    meta.append(el("span", "article-cat", art.category || "Cộng đồng"));
    const h3 = el("h3", null, art.title);
    h3.addEventListener("click", () => openArticleModal(art));
    const p = el("p", null, art.summary);
    top.append(meta, h3, p);

    const foot = el("div", "article-foot");
    foot.append(el("span", null, art.updated_at || ""));
    const arrowBtn = el("button", "icon-arrow-btn");
    arrowBtn.type = "button";
    arrowBtn.setAttribute("aria-label", `Đọc bài: ${art.title}`);
    arrowBtn.title = "Đọc bài viết";
    arrowBtn.append(createMinimalArrowIcon());
    arrowBtn.addEventListener("click", () => openArticleModal(art));
    foot.append(arrowBtn);

    col.append(top, foot);
    grid.append(col);
  }

  renderArticlesPagination(totalPages);
}

function renderArticlesPagination(totalPages) {
  const nav = $("#articlesPagination");
  if (!nav) return;
  nav.innerHTML = "";
  if (totalPages <= 1) {
    nav.classList.add("is-hidden");
    return;
  }
  nav.classList.remove("is-hidden");

  const goPage = (p) => {
    state.articlePage = p;
    renderArticleGrid();
    $("#community")?.scrollIntoView({ behavior: scrollBehavior(), block: "nearest" });
  };

  const prev = el("button", "page-btn", "← Trước");
  prev.type = "button";
  prev.disabled = state.articlePage <= 1;
  prev.addEventListener("click", () => goPage(state.articlePage - 1));
  nav.append(prev);

  for (let p = 1; p <= totalPages; p++) {
    const btn = el("button", `page-btn${p === state.articlePage ? " is-active" : ""}`, String(p));
    btn.type = "button";
    btn.setAttribute("aria-label", `Trang ${p}`);
    if (p === state.articlePage) btn.setAttribute("aria-current", "page");
    btn.addEventListener("click", () => goPage(p));
    nav.append(btn);
  }

  const next = el("button", "page-btn", "Sau →");
  next.type = "button";
  next.disabled = state.articlePage >= totalPages;
  next.addEventListener("click", () => goPage(state.articlePage + 1));
  nav.append(next);
}

function renderFilterPills() {
  const wrap = $("#articleFilterPills");
  if (!wrap) return;
  const cats = state.portalData?.categories || ["Tất cả"];
  wrap.innerHTML = "";
  for (const cat of cats) {
    const btn = el("button", `filter-tab${cat === state.activeCategory ? " is-active" : ""}`, cat);
    btn.type = "button";
    btn.addEventListener("click", () => {
      state.activeCategory = cat;
      renderFilterPills();
      renderArticleGrid();
    });
    wrap.append(btn);
  }
}

function openArticleModal(art) {
  $("#artModalCat").textContent = art.category || "Kiến thức";
  $("#artModalTitle").textContent = art.title;

  const meta = $("#artModalMeta");
  meta.innerHTML = "";
  meta.append(
    el("span", null, art.source_label || art.source || "Biên tập PoseBalance"),
    el("span", null, `Cập nhật: ${art.updated_at || art.published || "2026-12-15"}`)
  );

  const modalImg = $("#artModalImg");
  if (modalImg) {
    if (art.image_url) {
      modalImg.src = art.image_url;
      modalImg.alt = art.title;
      modalImg.classList.remove("is-hidden");
    } else {
      modalImg.classList.add("is-hidden");
    }
  }

  const tk = $("#artModalTakeaways");
  tk.innerHTML = "";
  for (const line of art.key_takeaways || []) {
    tk.append(el("li", null, line));
  }

  const secs = $("#artModalSections");
  secs.innerHTML = "";
  const sectionList = art.sections?.length
    ? art.sections
    : (art.summary ? [{ heading: "Nội dung tóm tắt", body: art.summary }] : []);
  for (const sec of sectionList) {
    const box = el("div", "article-sec");
    box.append(el("h3", null, sec.heading));
    if (sec.image_url) {
      const fig = el("figure", "article-sec-figure");
      const secImg = el("img", "article-sec-img");
      secImg.src = sec.image_url;
      secImg.alt = sec.image_caption || sec.heading;
      secImg.loading = "lazy";
      fig.append(secImg);
      if (sec.image_caption) {
        fig.append(el("figcaption", "article-sec-caption", sec.image_caption));
      }
      box.append(fig);
    }
    box.append(el("p", null, sec.body));
    secs.append(box);
  }

  const srcBox = $("#artModalSourceBox");
  const srcLink = $("#artModalSourceLink");
  const verifyUrl = art.source_url || art.url || "";
  if (srcBox && srcLink) {
    if (verifyUrl) {
      srcLink.href = verifyUrl;
      srcLink.textContent = art.source_url_label || "Xem nguồn chính thống để kiểm chứng ↗";
      srcBox.classList.remove("is-hidden");
    } else {
      srcBox.classList.add("is-hidden");
    }
  }

  const launchBtn = $("#artModalLaunchBtn");
  if (launchBtn) {
    state.activeArticleTab = art.target_tab || "tab1";
    launchBtn.textContent = "Xem phần Trải nghiệm Demo AI ở cuối trang ↓";
  }
  $("#articleModal")?.showModal();
}

$("#btnCloseArticleModal")?.addEventListener("click", () => $("#articleModal")?.close());
$("#articleModal")?.addEventListener("click", (e) => {
  if (e.target && e.target.id === "articleModal") $("#articleModal")?.close();
});

function renderResearch() {
  const items = state.portalData?.research || [];
  const grid = $("#researchGrid");
  const pills = [...$("#journalFilter").children];
  pills.forEach((button,i) => {
    button.setAttribute("aria-pressed", String(i === 0));
    button.onclick = () => {
      pills.forEach(p=>p.setAttribute("aria-pressed", String(p===button)));
      for (const card of grid.children) card.hidden = i !== 0 && +card.dataset.topic !== i;
      $("#researchDialog").scrollTop = 0;
    };
  });
  grid.innerHTML = "";
  items.forEach((item, idx) => {
    const row = el("article", "research-item");
    row.dataset.topic = String(idx < 3 ? 1 : idx < 5 ? 2 : 3);
    const top = el("div", "research-top");
    const num = String(idx + 1).padStart(2, "0");
    top.append(el("span", null, `${num} · ${item.venue}`));
    const doi = el("a", "text-link", "Xem DOI →");
    doi.href = item.doi;
    doi.target = "_blank";
    doi.rel = "noopener noreferrer";
    top.append(doi);

    row.append(
      top,
      el("h3", null, item.title),
      el("p", "research-authors", `${item.authors} (${item.year})`),
      el("p", "research-role", item.role_in_posebalance)
    );
    grid.append(row);
  });
}

function renderFaqs() {
  const items = state.portalData?.faqs || [];
  const list = $("#faqList");
  if (!list) return;
  list.innerHTML = "";
  items.forEach((faq, idx) => {
    const item = el("div", "faq-item");
    const isOpen = false;
    if (isOpen) item.classList.add("is-open");

    const trigger = el("button", "faq-trigger");
    trigger.type = "button";
    trigger.setAttribute("aria-expanded", String(isOpen));
    trigger.append(el("span", "faq-q", faq.question), el("span", "faq-toggle", "+"));

    const panel = el("div", "faq-panel");
    const inner = el("div", "faq-panel-inner");
    inner.append(el("p", null, faq.answer));
    panel.append(inner);

    trigger.addEventListener("click", () => {
      const opening = !item.classList.contains("is-open");
      list.querySelectorAll(".faq-item").forEach((other) => {
        other.classList.remove("is-open");
        other.querySelector(".faq-trigger")?.setAttribute("aria-expanded", "false");
      });
      if (opening) {
        item.classList.add("is-open");
        trigger.setAttribute("aria-expanded", "true");
      }
    });

    item.append(trigger, panel);
    if (idx >= 3) item.hidden = true;
    list.append(item);
  });
  const btnToggle = $("#btnFaqToggleAll");
  const syncToggle = (expanded) => {
    if (!btnToggle) return;
    btnToggle.setAttribute("aria-expanded", String(expanded));
    btnToggle.setAttribute("aria-label", expanded ? "Thu gọn về 3 câu hỏi" : "Xem thêm câu hỏi");
    btnToggle.title = expanded ? "Thu gọn về 3 câu hỏi" : "Xem thêm câu hỏi";
  };
  let showingAll = false;
  if (btnToggle) {
    btnToggle.onclick = () => {
      showingAll = !showingAll;
      list.querySelectorAll(".faq-item").forEach((it, i) => {
        if (i >= 3) {
          it.hidden = !showingAll;
          if (!showingAll) {
            it.classList.remove("is-open");
            it.querySelector(".faq-trigger")?.setAttribute("aria-expanded", "false");
          }
        }
      });
      syncToggle(showingAll);
    };
  }
  syncToggle(false);
}

async function loadScoliosisNews() {
  try {
    const newsUrl = IS_STATIC_PAGES ? "./api/content/news.json" : "/api/content/news";
    const res = await fetch(newsUrl, IS_STATIC_PAGES ? undefined : { cache: "no-store" });
    if (!res.ok) return;
    const data = await res.json();
    const disc = $("#newsDisclaimer");
    if (disc && data.disclaimer_vi) disc.textContent = data.disclaimer_vi;

    const grid = $("#newsGrid");
    if (!grid) return;
    grid.innerHTML = "";
    for (const item of data.items || []) {
      const openNews = () =>
        openArticleModal({
          category: item.category || "Tin tức Cột sống",
          title: item.title,
          summary: item.summary,
          source_label: item.source,
          updated_at: item.published,
          source_url: item.url,
          source_url_label: item.source_url_label || "Xem tài liệu gốc để kiểm chứng ↗",
          key_takeaways: item.key_takeaways || [],
          sections: item.sections || [],
          target_tab: "tab1"
        });
      const card = el("article", "news-item");
      const top = el("div", "news-item-top");
      top.append(el("span", null, item.source), el("span", null, item.published));
      const h4 = el("h4", null, item.title);
      h4.addEventListener("click", openNews);
      const foot = el("div", "news-item-foot");
      const arrowBtn = el("button", "icon-arrow-btn");
      arrowBtn.type = "button";
      arrowBtn.setAttribute("aria-label", `Đọc bản tin: ${item.title}`);
      arrowBtn.title = "Xem tóm tắt";
      arrowBtn.append(createMinimalArrowIcon());
      arrowBtn.addEventListener("click", openNews);
      foot.append(arrowBtn);
      card.append(top, h4, el("p", null, item.summary), foot);
      grid.append(card);
    }
  } catch {
    /* ignore */
  }
}

let pauseBreathing = () => {};

// Coordinates are illustrative, registered to the original 720 × 960 plates.
const plates = {
  spine_symmetry: "M360 172V573 M215 259H505 M233 493H487",
  breath_360: "M186 520Q364 584 542 520",
  ex1_arm_abduction: "M115 280L261 269V411 M186 275A75 75 0 0 0 261 344",
  ex2_arm_vw: "M557 75L518 202L454 276 M540 132A73 73 0 0 0 470 257",
  ex3_elevated_pushup: "M300 368L333 489L262 559 M316 424A66 66 0 0 0 286 535",
  ex4_leg_abduction: "M282 388V693 M282 472L129 700 M282 580A108 108 0 0 1 222 562",
  ex5_leg_lunge: "M354 577L211 616L207 795 M283 596A75 75 0 0 1 209 691",
  ex6_squat: "M241 551L320 630L251 812 M272 582A68 68 0 0 0 296 694",
  pose_front: "M360 180V535 M211 245H509 M236 481H484",
  pose_side: "M369 126V886 M369 242H465 M369 273H400V242",
  pose_bend: "M211 837V274H563 M211 358A84 84 0 0 0 295 274 M170 303Q363 136 546 233",
  pose_gait: "M350 205V486L203 777 M350 486L492 764 M311 565Q350 587 390 565"
};

function plate(name, alt, eager = false) {
  const holder = el("div", "plate");
  const plane = el("div", "plane");
  const img = new Image(720, 960);
  img.loading = eager ? "eager" : "lazy";
  img.alt = alt;
  const exercise = /^ex([1-6])_/.exec(name);
  const plateKey = exercise ? "m" + exercise[1] + "-0" :
    ({breath_360:"breath-front",pose_front:"front",pose_side:"side",pose_bend:"bend",pose_gait:"gait"})[name];
  img.src = plateKey ? `/assets/atlas_m9/${plateKey}.webp?v=20261222_m96` : `/assets/mannequin_3d/${name}_3d.webp`;
  if (plateKey) {
    plane.append(img);
    holder.append(plane);
    holder.classList.add("monograph-study");
    return holder;
  }
  plane.innerHTML = `<svg viewBox="0 0 720 960" aria-hidden="true">
    <path class="joint-arc" pathLength="1" d="${plates[name]}"/>
  </svg>`;
  plane.prepend(img);
  holder.append(plane);
  const canTilt = matchMedia("(hover:hover) and (pointer:fine) and (prefers-reduced-motion:no-preference)");
  holder.onpointermove = e => {
    if (!canTilt.matches || e.pointerType === "touch") return;
    const rect = holder.getBoundingClientRect();
    plane.style.transform = `rotateY(${(e.clientX-rect.left)/rect.width*12-6}deg) rotateX(${4-(e.clientY-rect.top)/rect.height*8}deg)`;
  };
  holder.onpointerleave = () => { plane.style.transform = ""; };
  return holder;
}

function initBreathGuide({title, phases, note, alt_vi}) {
  const panel = $("#academyBreath");
  const cross = $("#breathSection");
  const video = $("#breathVideo") || panel.querySelector("video.plate-video");
  const BREATH_CLIPS = {
    front: {
      mp4: "/assets/training/breath60v1/01-breath-front.mp4",
      webp: "/assets/training/breath60v1/01-breath-front.webp",
    },
    side: {
      mp4: "/assets/training/breath60v1/02-breath-side.mp4",
      webp: "/assets/training/breath60v1/02-breath-side.webp",
    },
  };
  let currentView = "front";
  const applyBreathView = (viewKey, preserveTime = false) => {
    const key = viewKey === "side" ? "side" : "front";
    currentView = key;
    cross.dataset.view = key;
    if (!video || !video.classList.contains("breath-video")) return;
    const clip = BREATH_CLIPS[key];
    const targetTime = preserveTime ? ((elapsed + (started === null ? 0 : (performance.now() - started) * rate)) % cycle) / 1000 : 0;
    const shouldPlay = started !== null && !reduced.matches && !document.hidden;
    video.poster = clip.webp;
    if (!video.getAttribute("src") || !video.getAttribute("src").endsWith(clip.mp4)) {
      video.src = clip.mp4;
      video.load();
    }
    video.playbackRate = rate;
    const seekAndPlay = () => {
      if (Math.abs(video.currentTime - targetTime) > 0.05 && Number.isFinite(targetTime)) {
        try { video.currentTime = targetTime; } catch {}
      }
      if (shouldPlay) video.play().catch(() => {});
    };
    if (video.readyState >= 1) seekAndPlay();
    else video.addEventListener("loadedmetadata", seekAndPlay, {once: true});
  };
  $("#enterRoom").onclick = async () => {
    pauseBreathing();
    const [{ openRoom }, { createMirror }] = await Promise.all([
      import("./breath-room.js?v=20261222_m96"), import("./coach-mirror.js?v=breath60v1")
    ]);
    if ($("#training").open && !$("#breathGuide").hidden) {
      $("#roomRig").dataset.view = currentView;
      openRoom({ phases, createMirror, initialPlate: null, getVoice: () => tab1VietnameseVoice, staticPages: IS_STATIC_PAGES });
    }
  };
  const views = $("#breathGuide .breath-views");
  views.onclick = e => {
    const viewKey = e.target.dataset.view;
    if (!viewKey) return;
    for (const btn of views.children) btn.setAttribute("aria-pressed", btn === e.target);
    applyBreathView(viewKey, true);
  };
  const ensureBreathMedia = () => {
    if (video && video.classList.contains("breath-video")) applyBreathView(currentView, true);
  };
  if (video && video.classList.contains("breath-video")) {
    video.src = BREATH_CLIPS.front.mp4;
    video.poster = BREATH_CLIPS.front.webp;
  }
  const toggle = $("#breathToggle");
  $("#breathTitle").textContent = title;
  $("#breathNote").textContent = note;
  const inhaleMs = (phases[0]?.seconds ?? 4) * 1000;
  const holdEndMs = inhaleMs + (phases[1]?.seconds ?? 2) * 1000;
  const exhaleMs = (phases[2]?.seconds ?? 6) * 1000;
  const cycle = phases.reduce((n, phase) => n + phase.seconds * 1000, 0);
  const cycleSec = cycle / 1000;
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  let started = null, elapsed = 0, frame, timer, rate = 1;
  const scrub = $("#breathScrub"), speed = $("#breathSpeed");
  speed.onclick = () => {
    const resume = started !== null;
    pauseBreathing();
    rate = rate === 1 ? .5 : 1;
    speed.setAttribute("aria-pressed", rate === .5);
    speed.textContent = rate === .5 ? "1×" : "0.5×";
    if (video) video.playbackRate = rate;
    if (resume) toggle.click();
  };
  scrub.oninput = () => {
    const desired = +scrub.value;
    pauseBreathing();
    elapsed = desired;
    draw();
  };
  function syncVideoToTime(targetTime) {
    if (!video || reduced.matches) {
      if (video && !video.paused) video.pause();
      panel.classList.remove("is-live");
      return;
    }
    if (video.readyState >= 2) {
      video.classList.add("is-ready");
      panel.classList.add("is-live");
    }
    if (started === null) {
      if (!video.paused) video.pause();
      if (video.readyState >= 1 && Math.abs(video.currentTime - targetTime) > 0.05) {
        video.currentTime = targetTime;
      }
      return;
    }
    if (video.readyState >= 2) {
      if (video.paused) video.play().catch(() => {});
      const diff = Math.abs(video.currentTime - targetTime);
      const cyclicDiff = Math.min(diff, Math.abs(cycleSec - diff));
      if (cyclicDiff > 0.15) video.currentTime = targetTime;
    }
  }
  function breathExpansionAt(t) {
    if (t < inhaleMs) return (1 - Math.cos(Math.PI * (t / inhaleMs))) / 2;
    if (t < holdEndMs) return 1;
    return (1 - Math.cos(Math.PI * ((cycle - t) / exhaleMs))) / 2;
  }
  function draw() {
    const t = (elapsed + (started === null ? 0 : (performance.now() - started) * rate)) % cycle;
    scrub.value = Math.round(t);
    let offset = t;
    for (const phase of phases) {
      const duration = phase.seconds * 1000;
      if (offset < duration) {
        if ($("#breathPhase").textContent !== phase.label) {
          $("#breathPhase").textContent = phase.label;
          $("#breathCue").textContent = phase.cue;
        }
        const left = Math.ceil((duration-offset)/1000) + " giây";
        if ($("#breathSeconds").textContent !== left) $("#breathSeconds").textContent = left;
        break;
      }
      offset -= duration;
    }
    if (!reduced.matches) {
      const expansion = breathExpansionAt(t);
      cross.style.setProperty("--air", String(expansion));
    }
    syncVideoToTime(t / 1000);
    if (started !== null) {
      if (reduced.matches) timer = setTimeout(draw, Math.ceil((1000-offset%1000)/rate));
      else frame = requestAnimationFrame(draw);
    }
  }
  if (video) {
    video.addEventListener("loadeddata", () => {
      if (reduced.matches) return;
      video.classList.add("is-ready");
      panel.classList.add("is-live");
      const nowT = (elapsed + (started === null ? 0 : (performance.now() - started) * rate)) % cycle;
      syncVideoToTime(nowT / 1000);
    });
  }
  reduced.addEventListener?.("change", () => {
    cancelAnimationFrame(frame);
    clearTimeout(timer);
    if (reduced.matches) {
      if (video && !video.paused) video.pause();
      panel.classList.remove("is-live");
      video?.classList.remove("is-ready");
      draw();
    } else {
      draw();
    }
  });
  pauseBreathing = () => {
    if (video && !video.paused) video.pause();
    if (started === null) return;
    elapsed = (elapsed + (performance.now() - started) * rate) % cycle;
    started = null;
    cancelAnimationFrame(frame);
    clearTimeout(timer);
    toggle.textContent = "Tiếp tục";
    draw();
  };
  toggle.onclick = () => {
    if (started !== null) return pauseBreathing();
    started = performance.now();
    toggle.textContent = "Tạm dừng";
    if (video && !reduced.matches) video.play().catch(() => {});
    draw();
  };
  $("#breathReset").onclick = () => {
    pauseBreathing();
    elapsed = 0;
    toggle.textContent = "Bắt đầu";
    if (video && video.readyState >= 1) video.currentTime = 0;
    draw();
  };
  new IntersectionObserver(([entry]) => {
    if (!entry.isIntersecting) pauseBreathing();
    else {
      ensureBreathMedia();
      if (!reduced.matches && !document.hidden && started === null && !elapsed && !$("#breathingRoom").open) toggle.click();
    }
  }).observe($("#breathGuide .breath-study"));
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) pauseBreathing();
    else if ($("#training").open && !$("#breathGuide").hidden) ensureBreathMedia();
  });
  document.addEventListener("freeze", pauseBreathing);
  window.addEventListener("pagehide", pauseBreathing);
  draw();
}

let spineAtlas = null;
let spineVertebraeList = null;
let spineLoadPromise = null;
let studioOpener = null;
let academyLoaded = false;

async function ensureSpineAtlas() {
  if (spineAtlas) return spineAtlas;
  if (!spineLoadPromise) {
    spineLoadPromise = import("./spine3d.js?v=20261222_m96").then(({ createSpineAtlas, SPINE_VERTEBRAE }) => {
      spineVertebraeList = SPINE_VERTEBRAE;
      if ($("#spineGallery")) {
        spineAtlas = createSpineAtlas($("#spineGallery"), {
          onSelect: (v) => {
            if (location.hash.startsWith("#spine")) {
              history.replaceState(null, "", `#spine/${v.id}`);
            }
          },
        });
      }
      return spineAtlas;
    });
  }
  return spineLoadPromise;
}

function closeStudioModal() {
  const studio = $("#studio");
  if (!studio) return;
  const fromHero = studioOpener?.id === "heroSpineTrigger";
  const fromTraining = studioOpener?.classList.contains("all-moves");
  const returnTo = fromTraining ? "#training/"+$("#training").dataset.group :
    fromHero ? "#portalView" : "#secExplore";
  history.replaceState(null, "", location.pathname + location.search + returnTo);
  studio.close();
  spineAtlas?.setActive(false);
  if (fromTraining) routeTraining();
  studioOpener?.focus({ preventScroll: true });
  studioOpener = null;
  if (!fromTraining && !fromHero) $("#secExplore")?.scrollIntoView();
}

function routeStudioHash() {
  const studio = $("#studio");
  if (!studio) return;
  const match = location.hash.match(/^#(spine(?:\/([A-Za-z0-9-]+))?|postures|exercises(?:\/([1-6]))?)$/);
  if (!match) {
    studio.close();
    spineAtlas?.setActive(false);
    return;
  }
  if (document.body.classList.contains("in-workspace")) openPortal();
  const mode = match[1];
  const isSpine = mode === "spine" || mode.startsWith("spine/");
  if (!isSpine && !academyLoaded) return;
  pauseBreathing();
  $("#spineGallery").hidden = !isSpine;
  $("#exerciseGallery").hidden = isSpine || mode === "postures";
  $("#poseGallery").hidden = isSpine || mode !== "postures";
  if (isSpine) {
    $("#studioTitle").textContent = "Giải phẫu Cột sống 3D · 68 mốc";
    if (!studio.open) studio.showModal();
    studio.scrollTop = 0;
    const requestedVertebra = match[2];
    ensureSpineAtlas().then((atlas) => {
      if (!atlas || !studio.open || !location.hash.startsWith("#spine")) return;
      if (requestedVertebra) atlas.select(requestedVertebra);
      atlas.setActive(true);
    });
    return;
  }
  spineAtlas?.setActive(false);
  const exercise = mode !== "postures";
  $("#studioTitle").textContent = exercise ? "Thư viện bài tập" : "Tư thế sàng lọc";
  if (exercise) studioSelectExercise(Number(match[3] || 1));
  if (!studio.open) studio.showModal();
  studio.scrollTop = 0;
}

let studioSelectExercise = () => {};

function initHeroSpineTrigger() {
  const heroTrigger = $("#heroSpineTrigger");
  const studio = $("#studio");
  if (!heroTrigger || !studio) return;
  const openSpine = () => {
    studioOpener = heroTrigger;
    if (location.hash.startsWith("#spine")) routeStudioHash();
    else location.hash = "#spine";
  };
  heroTrigger.addEventListener("click", openSpine);
  heroTrigger.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      openSpine();
    }
  });
  $("#studioBack")?.addEventListener("click", closeStudioModal);
  studio.addEventListener("cancel", (e) => {
    e.preventDefault();
    closeStudioModal();
  });
  studio.addEventListener("keydown", (e) => {
    if (!$("#spineGallery").hidden && ["ArrowUp", "ArrowDown"].includes(e.key) && e.target?.type !== "range") {
      if (!spineAtlas || !spineVertebraeList) return;
      e.preventDefault();
      const cur = spineAtlas.getSelected();
      if (!cur) return;
      const nextIdx = Math.max(0, Math.min(spineVertebraeList.length - 1, cur.index + (e.key === "ArrowUp" ? -1 : 1)));
      spineAtlas.select(spineVertebraeList[nextIdx].id);
    }
  });
  window.addEventListener("hashchange", routeStudioHash);
  if (location.hash.startsWith("#spine")) routeStudioHash();
}

function renderAcademy(data, museum) {
  const root = $("#academy");
  if (!data || root?.getAttribute("aria-busy") !== "true") return;
  museum.mountPlate($("#academyPosture"));
  // The portal is populated asynchronously, after the browser resolves hashes.
  // Align direct links once the font and all buttons have their final metrics.
  const anchor = $("#anatomy");
  const header = $(".topbar");
  const updateInset = () => anchor.style.setProperty("--atlas-top", Math.ceil(header.getBoundingClientRect().height + 28) + "px");
  updateInset();
  new ResizeObserver(updateInset).observe(header);
  document.fonts.ready.then(() => requestAnimationFrame(() => {
    if (["#anatomy","#secExplore"].includes(location.hash)) {
      updateInset();
      anchor.scrollIntoView({behavior:"instant",block:"start"});
    }
  }));

  for (const item of data.spine) {
    const row = el("details");
    row.setAttribute("name","atlas-questions");
    row.append(el("summary", null, item.title), el("p", null, item.body));
    $("#academySpine").append(row);
  }
  initBreathGuide(data.breathing);
  initTraining(data.exercises, museum);
  const studio = $("#studio");
  const menu = $("#academyMoves");
  const stage = $("#exerciseStage");
  const names = ["Dang tay ngang", "Nâng tay V–W", "Chống đẩy cao", "Dang chân", "Chùng chân", "Squat"];
  const groups = ["Vai · Bụng chéo", "Vai · Lưng trên", "Ngực · Tay sau", "Hông · Mông bên", "Đùi · Mông", "Đùi · Cơ lõi"];
  const art = ["ex1_arm_abduction", "ex2_arm_vw", "ex3_elevated_pushup", "ex4_leg_abduction", "ex5_leg_lunge", "ex6_squat"];
  const poses = ["pose_front", "pose_side", "pose_bend", "pose_gait"];
  const hints = ["Quan sát đường vai và hông", "Nghiêng 90° · Tai, vai, hông, cổ chân", "Cúi 90° · Quan sát đường lưng", "Đi đều, thả lỏng hai tay"];
  let selected = 0;
  function select(id) {
    selected = id;
    Array.from(menu.children).forEach((button, i) => {
      button.setAttribute("aria-pressed", String(i+1 === id));
      stage.children[i].hidden = i+1 !== id;
    });
    history.replaceState(null, "", "#exercises/" + id);
  }
  studioSelectExercise = select;
  for (const move of data.exercises) {
    const i = move.id - 1;
    const pick = el("button");
    pick.append(el("strong", null, names[i]), el("small", null, groups[i]));
    pick.setAttribute("aria-label", names[i] + " · " + groups[i]);
    pick.onclick = () => select(move.id);
    pick.onpointermove = e => {
      if (selected !== move.id && e.pointerType === "mouse" && (e.movementX || e.movementY) && matchMedia("(hover:hover)").matches) select(move.id);
    };
    menu.append(pick);
    const scene = el("section", "exercise-scene");
    const caption = el("div", "exercise-caption");
    caption.append(el("h2", null, move.title), el("p", null, move.focus), el("p", "breath-hint", move.breath));
    const orbitLink = el("a", "gate-link", "Xoay và tua động tác ↗");
    orbitLink.href = "#training/balance/" + move.id;
    caption.append(orbitLink);
    scene.append(plate(art[i], move.title), caption);
    stage.append(scene);
  }
  $("#academySafety").textContent = data.safety;
  data.screening.forEach((item, i) => {
    const figure = el("figure");
    figure.append(plate(poses[i], item.title), el("figcaption", null, item.title), el("p", null, hints[i]));
    $("#academySteps").append(figure);
  });
  $("#postureStart").onclick = () => { closeStudioModal(); openWorkspace("tab1"); };
  studio.addEventListener("keydown", e => {
    if ($("#exerciseGallery").hidden || !["ArrowUp","ArrowLeft","ArrowRight","ArrowDown"].includes(e.key)) return;
    e.preventDefault();
    select((selected + (["ArrowLeft","ArrowUp"].includes(e.key) ? 4 : 6)) % 6 + 1);
    menu.children[selected-1].focus({preventScroll:true});
  });
  for (const link of root.querySelectorAll(".gate-link")) {
    link.onclick = () => { studioOpener = link; };
  }
  academyLoaded = true;
  root.setAttribute("aria-busy", "false");
  routeStudioHash();
  routeTraining();
}

async function initPortalContent(resetPage = false) {
  if (resetPage) state.articlePage = 1;
  renderArticleGrid();
  const exploreBadge = $("#exploreSourceBadge");
  const exploreDot = $("#exploreDot");
  try {
    const portalUrl = IS_STATIC_PAGES ? "./api/content/portal.json" : "/api/content/portal";
    const res = await fetch(portalUrl, IS_STATIC_PAGES ? undefined : { cache: "no-store" });
    if (res.ok) {
      state.portalData = await res.json();
      renderAcademy(state.portalData.academy, await import("./museum.js?v=gym60v1"));
      const isLive = state.portalData.explore_source_type === "hybrid_live_rss";
      if (exploreBadge) {
        exploreBadge.textContent = state.portalData.explore_source_label || "Cẩm nang Cột sống PoseBalance (Sẵn sàng)";
      }
      if (exploreDot) exploreDot.className = "dot dot-ok";
      renderFilterPills();
      renderArticleGrid();
      renderResearch();
      renderFaqs();
    } else if (exploreBadge) {
      exploreBadge.textContent = "Cẩm nang Cột sống PoseBalance (Sẵn sàng)";
    }
  } catch {
    if (exploreBadge) exploreBadge.textContent = "Cẩm nang Cột sống PoseBalance (Offline)";
  }
  await loadScoliosisNews();
}

$("#btnRefreshExplore")?.addEventListener("click", () => initPortalContent(true));
$("#btnRefreshNews")?.addEventListener("click", loadScoliosisNews);

// ==================== SESSION & PROFILE ====================
async function fetchWithTimeout(url, options = {}, timeoutMs = 20000) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, { ...options, signal: controller.signal });
  } finally {
    clearTimeout(timer);
  }
}

function showInlineStatus(message, { isError = false, showRetry = false } = {}) {
  const banner = $("#globalStatusBanner");
  const text = $("#globalStatusText");
  const retryBtn = $("#btnRetrySession");
  if (!banner || !text) return;
  text.textContent = message;
  banner.classList.toggle("is-error", Boolean(isError));
  banner.classList.remove("is-hidden");
  if (retryBtn) retryBtn.classList.toggle("is-hidden", !showRetry);
}

function clearInlineStatus() {
  const banner = $("#globalStatusBanner");
  if (banner) banner.classList.add("is-hidden");
}

function handleSessionExpired(message = "Phiên làm việc đã hết hiệu lực. Hãy đăng nhập lại hoặc tạo phiên khách mới.") {
  stopTab1Cam();
  stopTab3Cam();
  const feedback = $("#authFeedback");
  if (feedback) feedback.textContent = message;
  const freshBtn = $("#btnFreshGuest");
  if (freshBtn) freshBtn.hidden = false;
  const modal = $("#authModal");
  if (modal && !modal.open) modal.showModal();
}

function friendlyHttpError(res, data, fallback) {
  if (res.status === 401) return "Phiên làm việc đã hết hạn. Vui lòng đăng nhập lại hoặc tạo phiên khách mới.";
  if (res.status === 413) return data?.detail || "Tệp vượt quá giới hạn dung lượng cho phép.";
  if (res.status >= 500) return "Máy chủ đang gặp sự cố tạm thời. Vui lòng thử lại sau.";
  return data?.detail || fallback;
}

function isAbortError(err) {
  return err?.name === "AbortError";
}

async function initSession() {
  if (IS_STATIC_PAGES) {
    const pill = $("#sessionPill");
    if (pill) pill.textContent = "Chế độ tĩnh · Portal";
    updateFooterDockVisibility(false, false);
    return;
  }
  try {
    if (!state.sessionToken) {
      const res = await fetchWithTimeout("/api/auth/guest", { method: "POST" }, 15000);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      saveSession(data);
    }
    clearInlineStatus();
    await refreshProfile();
  } catch (err) {
    showInlineStatus(
      isAbortError(err)
        ? "Kết nối máy chủ PoseBalance quá thời gian chờ. Hãy kiểm tra server cục bộ rồi thử lại."
        : "Không kết nối được máy chủ PoseBalance. Kiểm tra server cục bộ rồi thử lại.",
      { isError: true, showRetry: true }
    );
  }
}

function saveSession(data) {
  state.sessionToken = data.session_token || state.sessionToken;
  state.profileId = data.profile_id || state.profileId;
  state.email = data.email || "";
  localStorage.setItem("pb_session_token", state.sessionToken);
  localStorage.setItem("pb_profile_id", state.profileId);
  localStorage.setItem("pb_email", state.email);
  $("#sessionPill").textContent = state.email ? state.email : "Phiên cá nhân";
  $("#btnFreshGuest").hidden = true;
  const logoutBtn = $("#btnLogout");
  if (logoutBtn) logoutBtn.hidden = !state.email;
}

// Discard old canvases, camera state and pending requests across open tabs.
window.addEventListener("storage", (event) => {
  if (event.key === "pb_session_token" && event.newValue !== state.sessionToken) location.reload();
});

function updateFooterDockVisibility(hasT1 = false, hasT2 = false) {
  $$('[data-dock="tab1"]').forEach((elNode) => elNode.classList.toggle("is-hidden", !hasT1));
  $$('[data-dock="tab2"]').forEach((elNode) => elNode.classList.toggle("is-hidden", !hasT2));
  $$('[data-dock="recon"]').forEach((elNode) => elNode.classList.toggle("is-hidden", !(hasT1 && hasT2)));
  const showDock = Boolean(hasT1 || hasT2 || state.hasCompletedScan);
  $("#workspaceFooterDock")?.classList.toggle("is-hidden", !showDock);
}

function setTab1Kpi(key, valueText) {
  const ids = { shd: "#t1Shd", phd: "#t1Phd", tilt: "#t1Tilt", cva: "#t1Cva" };
  const valEl = $(ids[key]);
  const cell = document.querySelector(`[data-kpi="${key}"]`);
  if (!valEl || !cell || !valueText) return;
  valEl.textContent = valueText;
  cell.classList.remove("is-hidden");
  $("#t1KpiStrip")?.classList.remove("is-hidden");
}

function fullSpineCobb(result) {
  if (result.film_scope_status !== "FULL_SPINE_OK") return null;
  if ("forward_to_tab3" in result && result.forward_to_tab3 !== true) return null;
  const angle = "cobb_max_deg" in result ? result.cobb_max_deg : result.cobb_angles_deg?.cobb_max;
  return Number.isFinite(angle) ? angle : null;
}

function applyXraySafety(result, newFilm = false) {
  if (result.film_scope_status === "QUALITY_REJECTED") return;
  const scope = result.film_scope_status || "UNKNOWN";
  const cobb = fullSpineCobb(result);
  if (newFilm || scope !== state.filmScopeStatus || cobb !== state.cobbMaxDeg) {
    stopTab3Cam();
    state.cobbAdvisoryAcknowledged = false;
    state.t3SafetyStop = null;
  }
  state.filmScopeStatus = scope;
  state.cobbMaxDeg = cobb;
  const unc = result.cobb_uncertainty_deg;
  const value = unc?.tta_cobb_1_96_std_deg ?? unc?.tta_cobb_std_deg ?? unc?.main_cobb_1_96_std_deg ?? unc;
  state.cobbUncertaintyDeg = cobb == null ? null : (Number.isFinite(value) ? value : 14.15);
  updateTab3SafetyBanner();
}

async function refreshProfile() {
  const revision = ++state.profileRevision;
  if (IS_STATIC_PAGES) {
    updateFooterDockVisibility(false, false);
    return;
  }
  if (!state.profileId && !state.sessionToken) {
    updateFooterDockVisibility(false, false);
    return;
  }
  const res = await fetchWithTimeout("/api/profile", { headers: authHeaders(), cache: "no-store" }, 15000);
  if (revision !== state.profileRevision) return;
  if (res.status === 401) {
    handleSessionExpired();
    return;
  }
  if (!res.ok) return;
  const bundle = await res.json();
  if (revision !== state.profileRevision) return;
  const prof = bundle.profile || {};
  const t1 = prof.tab1_screening;
  const t2 = prof.tab2_xray;
  const rec = prof.tab1_tab2_reconciliation || {};

  if (t1) {
    const bits = [];
    const bin = tab1BinarySignal({
      gait_status: t1.gait_status,
      selective_prediction: t1.selective_prediction,
      predicted_class: t1.gait_class,
      screening_signal: t1.screening_signal,
      screening_signal_vi: t1.screening_signal_vi,
      positive_probability: t1.positive_probability,
    });
    if (bin.isAvailable || bin.isAbstained) bits.push(bin.labelVi);
    if (t1.shd_norm != null) bits.push(`Vai ${Number(t1.shd_norm).toFixed(3)}`);
    if (t1.trunk_tilt_deg != null) bits.push(`Nghiêng ${Number(t1.trunk_tilt_deg).toFixed(1)}°`);
    $("#profTab1Summary").textContent = bits.join(" · ") || "Đã đo";
  }
  if (t2) {
    const cobb = fullSpineCobb(t2);
    applyXraySafety(t2);
    $("#profTab2Summary").textContent = cobb != null
      ? `${cobb}° · p90 |AE| 14,15° (${t2.convexity_direction || ""})`
      : friendlyScope(t2.film_scope_status);
  }
  $("#profReconState").textContent = friendlyRecon(rec.agreement_state);
  if (rec.software_note_vi) $("#profReconNote").textContent = rec.software_note_vi;
  updateFooterDockVisibility(Boolean(t1), Boolean(t2));
}

function tab3Blocked() {
  return Boolean(state.t3SafetyStop) || state.filmScopeStatus === "CHEST_INCOMPLETE";
}

function tab3NeedsAck() {
  return !tab3Blocked() && state.cobbMaxDeg != null && state.cobbMaxDeg >= 20 && !state.cobbAdvisoryAcknowledged;
}

function updateTab3SafetyBanner() {
  const banner = $("#t3SafetyBanner");
  const lockOverlay = $("#t3LockedOverlay");
  const blocked = tab3Blocked();
  const needsAck = tab3NeedsAck();
  banner.className = "safety-banner";
  lockOverlay.classList.toggle("is-hidden", !blocked);
  $("#t3CamToggle").disabled = blocked || needsAck;
  $("#btnT3StartMirror").textContent = blocked
    ? "Xem thông báo phạm vi phim"
    : needsAck
      ? "Xác nhận đã đọc để mở Gương →"
      : "Mở Gương tập ngay →";
  $("#btnT3StartMirror").disabled = needsAck;
  if (blocked || needsAck) stopTab3Cam();
  if (blocked) {
    const reason = state.t3SafetyStop
      || "Phim ngực chưa đủ toàn trục cột sống. Cần đánh giá phim toàn trục trước khi tập.";
    banner.classList.add("safety-unscreened");
    banner.textContent = "Chặn phim chưa đủ phạm vi · " + reason;
    lockOverlay.querySelector("p").textContent = reason;
    return;
  }
  if (state.filmScopeStatus === "PARTIAL_REGIONAL_ONLY") {
    banner.classList.add("safety-advisory");
    banner.textContent = "Phim chỉ đo được từng vùng. Chưa có góc Cobb toàn trục. Tránh Yoga vặn xoắn sâu.";
    return;
  }
  if (state.cobbMaxDeg == null) {
    banner.classList.add("safety-unscreened");
    banner.innerHTML = `<strong>Chưa có phim X-quang toàn trục:</strong> Đang chạy chế độ hỗ trợ bình thường kèm khuyến cáo sàng lọc chuyên khoa và <strong>tránh tự ý tập Yoga vặn xoắn sâu</strong>.`;
  } else if (state.cobbMaxDeg >= 20) {
    const cobbStr = Number(state.cobbMaxDeg).toFixed(1);
    const severeNote = state.cobbMaxDeg >= 40
      ? " (lưu ý mốc ≥ 40° cần khám Chuyên khoa Chấn thương Chỉnh hình sớm)"
      : "";
    banner.classList.add("safety-advisory");
    banner.innerHTML = `
      <div class="safety-advisory-body">
        <p style="margin:0 0 8px;">
          <strong>Khuyến nghị chuyển khám (mốc tham khảo AAFP ≥ 20°):</strong>
          Góc Cobb ước lượng <strong>${cobbStr}°</strong> (phân vị lỗi p90 |AE| trên 97 ảnh holdout: 14,15°; có thể lệch một bậc AAFP, lệch &gt;= 2 bậc 2/97 ca)${severeNote}.
          Hệ thống không tự khóa bài tập; hãy mang phim gốc tới bác sĩ chuyên khoa để xác nhận trực tiếp.
        </p>
        <label class="ack-check-row" for="t3AdvisoryAckCheck">
          <input id="t3AdvisoryAckCheck" type="checkbox" ${state.cobbAdvisoryAcknowledged ? "checked" : ""}>
          <span>Tôi đã đọc ước lượng Cobb, lưu ý phân vị lỗi p90 |AE| (có thể lệch một bậc) và khuyến nghị khám chuyên khoa trước khi tập.</span>
        </label>
      </div>`;
    $("#t3AdvisoryAckCheck")?.addEventListener("change", (ev) => {
      state.cobbAdvisoryAcknowledged = Boolean(ev.target.checked);
      updateTab3SafetyBanner();
      syncTab3Config();
    });
  } else {
    const cobbStr = Number(state.cobbMaxDeg).toFixed(1);
    banner.classList.add("safety-normal");
    banner.innerHTML = `<strong>Mức theo dõi nhẹ (Cobb ước lượng ${cobbStr}° &lt; mốc chuyển khám AAFP 20° · p90 |AE| 14,15°; có thể lệch một bậc, lệch &gt;= 2 bậc 2/97 ca):</strong> Cho phép luyện tập các bài đối xứng REHAB24-6 trong ngưỡng thoải mái.`;
  }
}

// ==================== DRAG & DROP UPLOAD HELPERS ====================
function wireDropzone(zoneSel, inputSel, metaSel, thumbSel = null) {
  const zone = $(zoneSel);
  const input = $(inputSel);
  const meta = $(metaSel);
  const thumb = thumbSel ? $(thumbSel) : null;
  if (!zone || !input || !meta) return;

  const updateMeta = (file) => {
    if (!file) return;
    const kb = Math.round(file.size / 1024);
    const sizeText = kb >= 1024 ? `${(kb / 1024).toFixed(1)} MB` : `${kb} KB`;
    meta.textContent = `Đã chọn: ${file.name} (${sizeText})`;
    if (thumb && file.type.startsWith("image/")) {
      const reader = new FileReader();
      reader.onload = () => {
        thumb.src = reader.result;
        thumb.classList.remove("is-hidden");
      };
      reader.readAsDataURL(file);
    }
  };

  input.addEventListener("change", () => updateMeta(input.files?.[0]));

  ["dragenter", "dragover"].forEach((evt) => {
    zone.addEventListener(evt, (e) => {
      e.preventDefault();
      zone.classList.add("is-dragover");
    });
  });
  ["dragleave", "drop"].forEach((evt) => {
    zone.addEventListener(evt, (e) => {
      e.preventDefault();
      zone.classList.remove("is-dragover");
    });
  });
  zone.addEventListener("drop", (e) => {
    if (input.disabled) return;
    const file = e.dataTransfer?.files?.[0];
    if (!file) return;
    const dt = new DataTransfer();
    dt.items.add(file);
    input.files = dt.files;
    input.dispatchEvent(new Event("change", { bubbles: true }));
  });
}

wireDropzone("#t1PhotoDropzone", "#t1PhotoInput", "#t1PhotoDropMeta", "#t1PhotoThumb");
wireDropzone("#t1ClipDropzone", "#t1ClipInput", "#t1ClipDropMeta");
wireDropzone("#t2XrayDropzone", "#t2XrayInput", "#t2XrayDropMeta");

// ==================== CANVAS POSE & JPEG CAPTURE ====================
function syncCanvasToVideo(canvas, videoEl, stageEl = null) {
  if (!canvas || !videoEl) return;
  const vw = videoEl.videoWidth || 640;
  const vh = videoEl.videoHeight || 480;
  if (canvas.width !== vw || canvas.height !== vh) {
    canvas.width = vw;
    canvas.height = vh;
  }
  if (stageEl && vw > 0 && vh > 0) {
    stageEl.style.setProperty("--cam-ar", String(vw / vh));
    stageEl.closest(".scan-split-grid")?.style.setProperty("--feed-ratio", String(vw / vh));
  }
}

async function acquireCameraStream(facingMode = "user") {
  if (!navigator.mediaDevices?.getUserMedia) {
    throw new Error("Trình duyệt chưa hỗ trợ truy cập Camera.");
  }
  try {
    return await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: facingMode }, width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 20, max: 30 } },
      audio: false
    });
  } catch (err) {
    if (err?.name === "OverconstrainedError" || err?.name === "NotFoundError") {
      return await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
    }
    throw err;
  }
}

function updateFlipLabel(btnSel, facingMode) {
  const span = $(`${btnSel} span`);
  if (span) span.textContent = facingMode === "environment" ? "Cam sau" : "Cam trước";
}

async function updateCameraFlipAvailability() {
  try {
    const devices = await navigator.mediaDevices?.enumerateDevices?.();
    const videoInputs = (devices || []).filter((d) => d.kind === "videoinput");
    const hideFlip = videoInputs.length < 2;
    $("#t1FlipCamBtn")?.classList.toggle("is-hidden", hideFlip);
    $("#t3FlipCamBtn")?.classList.toggle("is-hidden", hideFlip);
  } catch {
    $("#t1FlipCamBtn")?.classList.add("is-hidden");
    $("#t3FlipCamBtn")?.classList.add("is-hidden");
  }
}

function drawPoseFrame(ctx, w, h, videoEl, poseFrame, options = {}) {
  const mirror = Boolean(options.mirror);
  const px = (kp) => (mirror ? (1 - kp.x_norm) : kp.x_norm) * w;
  if (videoEl && (videoEl instanceof HTMLCanvasElement || videoEl.readyState >= 2)) {
    if (mirror) {
      ctx.save();
      ctx.translate(w, 0);
      ctx.scale(-1, 1);
      ctx.drawImage(videoEl, 0, 0, w, h);
      ctx.restore();
    } else {
      ctx.drawImage(videoEl, 0, 0, w, h);
    }
  } else {
    ctx.fillStyle = "#0B1220";
    ctx.fillRect(0, 0, w, h);
  }
  if (!poseFrame || !Array.isArray(poseFrame.keypoints)) return;
  const kps = poseFrame.keypoints;
  if (options.batchStandingOverlay) {
    ctx.strokeStyle = "#10B981";
    ctx.lineWidth = 3.5;
    ctx.beginPath();
    for (const [a, b] of COCO_EDGES) {
      const ka = kps[a], kb = kps[b];
      if (!ka || !kb || ka.confidence < 0.3 || kb.confidence < 0.3) continue;
      ctx.moveTo(px(ka), ka.y_norm * h);
      ctx.lineTo(px(kb), kb.y_norm * h);
    }
    ctx.stroke();
    ctx.fillStyle = "#22D3EE";
    ctx.beginPath();
    for (const kp of kps) {
      if (kp.confidence < 0.3) continue;
      const x = px(kp), y = kp.y_norm * h;
      ctx.moveTo(x + 4.5, y);
      ctx.arc(x, y, 4.5, 0, Math.PI * 2);
    }
    ctx.fill();
    return;
  }
  const byName = Object.fromEntries(kps.map((k) => [k.name, k]));
  const errJoints = new Set(options.errorJoints || []);

  for (const [a, b] of COCO_EDGES) {
    const ka = kps[a], kb = kps[b];
    if (!ka || !kb || ka.confidence < 0.3 || kb.confidence < 0.3) continue;
    const isErr = errJoints.has(ka.name) || errJoints.has(kb.name) || options.anyError;
    ctx.strokeStyle = isErr ? "#EF4444" : "#10B981";
    ctx.lineWidth = 3.5;
    ctx.beginPath();
    ctx.moveTo(px(ka), ka.y_norm * h);
    ctx.lineTo(px(kb), kb.y_norm * h);
    ctx.stroke();
  }

  for (const kp of kps) {
    if (kp.confidence < 0.3) continue;
    ctx.fillStyle = "#22D3EE";
    ctx.beginPath();
    ctx.arc(px(kp), kp.y_norm * h, 4.5, 0, Math.PI * 2);
    ctx.fill();
  }

  if (options.displayJoints) {
    const { left_joint, left_deg, right_joint, right_deg } = options.displayJoints;
    drawAngleBadge(ctx, byName[left_joint], `${left_deg}°`, w, h, mirror);
    drawAngleBadge(ctx, byName[right_joint], `${right_deg}°`, w, h, mirror);
  }

  if (options.gestureProgress > 0 && options.gestureSide) {
    const wrist = byName[`${options.gestureSide}_wrist`];
    if (wrist) {
      const cx = px(wrist), cy = wrist.y_norm * h;
      ctx.strokeStyle = "#22D3EE";
      ctx.lineWidth = 5;
      ctx.beginPath();
      ctx.arc(cx, cy, 24, -Math.PI / 2, -Math.PI / 2 + Math.PI * 2 * options.gestureProgress);
      ctx.stroke();
    }
  }
}

function drawAngleBadge(ctx, kp, label, w, h, mirror = false) {
  if (!kp || kp.confidence < 0.3) return;
  const kx = (mirror ? (1 - kp.x_norm) : kp.x_norm) * w;
  const x = Math.min(w - 64, Math.max(8, kx + 10));
  const y = Math.min(h - 24, Math.max(24, kp.y_norm * h - 10));
  ctx.fillStyle = "rgba(15, 23, 42, 0.88)";
  ctx.fillRect(x, y - 18, 52, 22);
  ctx.strokeStyle = "#22D3EE";
  ctx.lineWidth = 1;
  ctx.strokeRect(x, y - 18, 52, 22);
  ctx.fillStyle = "#FFFFFF";
  ctx.font = "bold 12px monospace";
  ctx.fillText(label, x + 7, y - 3);
}

function createWebcamJpegCapture(video, useWorker, useFreshFrames = false) {
  const canvas = document.createElement("canvas");
  const context = canvas.getContext("2d", useWorker ? { alpha: false } : undefined);
  let worker, pending, closed = false, readyPending, readiness;
  let fallbackReason = "unsupported_worker_api", attempts = 0;
  let frameCallback, presentedFrame, lastCapturedFrame;
  if (useFreshFrames && typeof video.requestVideoFrameCallback === "function") {
    const trackFrame = (_, metadata) => {
      presentedFrame = metadata.presentedFrames;
      frameCallback = video.requestVideoFrameCallback(trackFrame);
    };
    frameCallback = video.requestVideoFrameCallback(trackFrame);
  }
  const closeWorker = (reason) => {
    fallbackReason = reason;
    worker?.terminate();
    worker = null;
    readyPending?.(false);
    pending?.(null);
  };
  const ready = () => {
    if (worker) return readiness;
    if (!useWorker || closed || attempts >= 2 || typeof OffscreenCanvas === "undefined"
      || typeof createImageBitmap !== "function") return Promise.resolve(false);
    attempts += 1;
    readiness = new Promise((resolve) => {
      const timer = setTimeout(() => closeWorker("worker_start_timeout"), 1500);
      readyPending = (value) => {
        clearTimeout(timer);
        readyPending = null;
        resolve(value);
      };
      try {
        worker = new Worker("/static/webcam-jpeg-worker.js?v=2");
        worker.onmessage = ({ data }) => {
          if (data?.ready === true) readyPending?.(true);
          else if (data?.ready === false) closeWorker("worker_canvas_unavailable");
          else if (data?.error) closeWorker(data.error);
          else pending?.(data);
        };
        worker.onerror = () => closeWorker(readyPending ? "worker_start_error" : "worker_runtime_error");
        worker.onmessageerror = () => closeWorker("worker_message_error");
      } catch {
        closeWorker("worker_creation_error");
      }
    });
    return readiness;
  };

  const capture = async () => {
    if (closed || !video.videoWidth || !video.videoHeight) return null;
    await ready();
    if (closed) return null;
    lastCapturedFrame = presentedFrame;
    const scale = Math.min(1, 640 / Math.max(video.videoWidth, video.videoHeight));
    const width = Math.max(1, Math.round(video.videoWidth * scale));
    const height = Math.max(1, Math.round(video.videoHeight * scale));
    const drawnAt = performance.now();
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    context.drawImage(video, 0, 0, width, height);
    const profile = { capture_draw_ms: performance.now() - drawnAt, presented_frame: lastCapturedFrame };
    if (worker) {
      const snapshotAt = performance.now();
      let bitmap;
      try {
        bitmap = await createImageBitmap(canvas);
        profile.capture_snapshot_ms = performance.now() - snapshotAt;
        if (closed) return null;
        const postedAt = performance.now();
        const result = await new Promise((resolve) => {
          const timeout = setTimeout(() => closeWorker("worker_frame_timeout"), 500);
          pending = (value) => {
            clearTimeout(timeout);
            pending = null;
            resolve(value);
          };
          try {
            worker.postMessage(bitmap, [bitmap]);
            bitmap = null;
          } catch {
            closeWorker("worker_transfer_error");
          }
        });
        if (result?.blob?.type === "image/jpeg") {
          return { blob: result.blob, profile: {
            ...profile, jpeg_path: "worker", jpeg_ms: result.jpeg_ms, worker_draw_ms: result.worker_draw_ms,
            worker_roundtrip_ms: performance.now() - postedAt,
          } };
        }
        if (worker) closeWorker("worker_invalid_jpeg");
      } catch {
        closeWorker("worker_snapshot_error");
      } finally {
        bitmap?.close();
      }
    }
    if (closed) return null;
    const encodedAt = performance.now();
    const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.78));
    return blob?.type === "image/jpeg" ? { blob, profile: {
      ...profile, jpeg_path: useWorker ? "fallback" : "canvas", jpeg_ms: performance.now() - encodedAt,
      ...(useWorker && { jpeg_fallback_reason: fallbackReason }),
    } } : null;
  };
  return { canvas, capture, ready,
    hasFreshFrame: () => presentedFrame === undefined || presentedFrame !== lastCapturedFrame,
    close() {
      closed = true;
      if (frameCallback !== undefined) video.cancelVideoFrameCallback(frameCallback);
      closeWorker("session_closed");
    },
  };
}

// ==================== TAB 1 HANDLERS ====================
const FSM_STATE_TO_STEP = {
  IDLE: 1,
  STEP1_FRONTAL_HOLD: 1,
  STEP2_REAR_HOLD: 2,
  STEP3_SIDE_90_HOLD: 3,
  STEP4_SIDE_BEND_90: 4,
  READY_FOR_STEP5: 5
};

let tab1VietnameseVoice = null;
function refreshTab1Voice() {
  const voices = window.speechSynthesis?.getVoices() || [];
  const lang = (voice) => voice.lang.toLowerCase().replaceAll("_", "-");
  const preferred = voice => /natural|online|google|hoai\s*my|nam\s*minh/i.test(
    voice.name.normalize("NFD").replace(/[\u0300-\u036f]/g, ""));
  tab1VietnameseVoice = voices.find(voice => lang(voice) === "vi-vn" && preferred(voice))
    || voices.find(voice => lang(voice) === "vi-vn")
    || voices.find((voice) => lang(voice) === "vi" || lang(voice).startsWith("vi-"))
    || null;
  const query = new URLSearchParams(window.location.search);
  if (query.get("debug") === "1" && query.get("t1audio") === "beep") tab1VietnameseVoice = null;
  const toggle = $("#t1VoiceToggle");
  if (toggle) toggle.title = tab1VietnameseVoice
    ? "Bật/tắt hướng dẫn bằng giọng Việt"
    : "Chưa có giọng Việt · hướng dẫn bằng chữ và tiếng bíp";
  const status = $("#t1AudioStatus");
  if (status) status.textContent = tab1VietnameseVoice
    ? `Có giọng tiếng Việt · ${tab1VietnameseVoice.name}`
    : "Trình duyệt chưa có giọng tiếng Việt. Có thể nghe tiếng bíp.";
}
window.speechSynthesis?.addEventListener("voiceschanged", refreshTab1Voice);
refreshTab1Voice();

function speakGuide(text, { force = false, onPlayback } = {}) {
  if (!state.t1VoiceEnabled || !text) return;
  const now = Date.now();
  if (force) window.speechSynthesis?.cancel();
  else {
    if (window.speechSynthesis?.speaking || window.speechSynthesis?.pending) return;
    if (text === state.t1LastSpoken && now - state.t1LastSpokenAt < 5000) return;
    if (now - state.t1LastSpokenAt < 2800) return;
  }
  state.t1LastSpoken = text;
  state.t1LastSpokenAt = now;
  if (!tab1VietnameseVoice || typeof SpeechSynthesisUtterance === "undefined") {
    if (!force) playChime("cue");
    return;
  }
  try {
    const utter = new SpeechSynthesisUtterance(text);
    utter.lang = tab1VietnameseVoice.lang;
    utter.voice = tab1VietnameseVoice;
    utter.rate = 1.0;
    utter.onstart = () => onPlayback?.("started");
    utter.onend = () => onPlayback?.("ended");
    utter.onerror = (event) => {
      const interrupted = ["canceled", "interrupted"].includes(event.error);
      if (!interrupted) playChime("cue");
      onPlayback?.(interrupted ? "interrupted" : "error");
    };
    window.speechSynthesis.speak(utter);
  } catch {
    playChime("cue");
    onPlayback?.("error");
  }
}

const poseInstructions = [
  "",
  "Bước 1, đứng thẳng chính diện, thả lỏng hai vai và nhìn thẳng camera.",
  "Bước 2, mời bạn quay lưng về phía camera và đứng thẳng.",
  "Bước 3, xoay ngang 90 độ, đứng thẳng và nhìn về một bên.",
  "Bước 4, giữ góc ngang và cúi người vừa phải về phía trước.",
  "Bước 5, chọn Bắt đầu thu dáng đi hoặc Bỏ qua."
];
const transitions = [
  "",
  "Hoàn thành bước 1 chính diện. Tiếp theo bước 2, mời bạn quay lưng về phía camera.",
  "Hoàn thành bước 2 mặt sau. Tiếp theo bước 3, xoay cả người sang ngang 90 độ.",
  "Hoàn thành bước 3 nhìn ngang. Tiếp theo bước 4, giữ góc ngang và cúi người về phía trước.",
  "Hoàn thành bước 4 cúi người. Tiếp theo bước 5, chọn Bắt đầu thu dáng đi hoặc Bỏ qua."
];

function announceStep(step, initial = false) {
  if (!initial && step <= state.t1LastAutoStep) return;
  state.t1LastAutoStep = step;
  state.t1Holding = false;
  if (!initial || !tab1VietnameseVoice) playChime("step");
  speakGuide(initial ? poseInstructions[step] : transitions[step-1], { force: true });
}

function announceGuide(guide) {
  const wasHolding = state.t1Holding;
  state.t1Holding = guide.status === "locked";
  if (state.t1Holding) {
    if (!wasHolding) {
      if (!tab1VietnameseVoice) playChime("cue");
      speakGuide("Đã khớp khung hình, giữ yên 3 giây.", { force: true });
    }
  } else if (guide.speech) {
    if (wasHolding && guide.interrupted) {
      if (!tab1VietnameseVoice) playChime("cue");
      speakGuide(guide.speech, { force: true });
    } else speakGuide(guide.speech);
  }
}

function playChime(type = "step") {
  if (!state.t1VoiceEnabled || typeof window === "undefined") return;
  const Ctx = window.AudioContext || window.webkitAudioContext;
  if (!Ctx) return;
  try {
    if (!state.t1AudioCtx) state.t1AudioCtx = new Ctx();
    const ctx = state.t1AudioCtx;
    if (ctx.state === "suspended") ctx.resume().catch(() => {});
    const notes = type === "warning" ? [440, 330] : type === "done" ? [523.25, 659.25, 783.99] : type === "cue" ? [659.25] : [523.25, 659.25];
    const base = ctx.currentTime;
    notes.forEach((freq, i) => {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = "sine";
      osc.frequency.setValueAtTime(freq, base + i * 0.11);
      gain.gain.setValueAtTime(0.001, base + i * 0.11);
      gain.gain.exponentialRampToValueAtTime(0.07, base + i * 0.11 + 0.02);
      gain.gain.exponentialRampToValueAtTime(0.0001, base + i * 0.11 + 0.20);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(base + i * 0.11);
      osc.stop(base + i * 0.11 + 0.22);
    });
  } catch {}
}

function setTab1StepUi(step) {
  const s = Number(step) || 1;
  $$("[data-t1-step]").forEach((c) => c.classList.toggle("is-active", Number(c.dataset.t1Step) === s));
  $("#t1GaitActions")?.classList.toggle("is-hidden", s !== 5);
  const loop = TAB1_LOOPS[s];
  if (loop) {
    const video = $("#t1AnatomyVideo");
    const ref = $("#t1PoseStill");
    const plate = ["", "front", "back", "side", "bend", "gait"][s];
    ref.src = `/assets/atlas_m9/${plate}.webp?v=20261222_m96`;
    ref.alt = loop.deg;
    video.pause();
    $("#t1RearReference")?.classList.toggle("is-hidden", Boolean(loop.path));

    if ($("#t1CamDegBadge")) $("#t1CamDegBadge").textContent = loop.deg;
    if ($("#t1AnatomyHint")) $("#t1AnatomyHint").textContent = loop.hint;
  }
}

function liveCameraCue(qg) {
  const reasons = (qg?.rejection_reasons || qg?.reasons || []).join(" ");
  const issue = reasons || qg?.user_prompt_vi || "";
  if (/LOW_LIGHTING|BLURRY_IMAGE|thiếu sáng|tối|mờ/i.test(issue))
    return "Tăng ánh sáng phía trước và đứng yên trong khung hình.";
  if (/OVEREXPOSED|quá sáng/i.test(issue)) return "Giảm ánh sáng chiếu trực tiếp vào camera.";
  if (/PARTIAL_BODY_CLIPPED|INSUFFICIENT_JOINT_VISIBILITY|khớp|toàn thân/i.test(issue))
    return "Lùi ra sau một chút để thấy trọn vai, hông, gối và cổ chân.";
  return "Di chuyển vào chính giữa khung hình.";
}

function computeLiveGuidance(qg, fsm, activeStep, gaitFrames = 0, motionStatus) {
  if (fsm?.cooldown_remaining_s > 0) {
    const cue = activeStep === 5 ? "Chọn Bắt đầu thu dáng đi hoặc Bỏ qua" : "Chuyển sang tư thế mẫu";
    return { status: "adjust", text: cue, speech: "", progress: 0 };
  }
  if (activeStep === 5) {
    if (motionStatus === "WAITING_FOR_START") {
      const cue = "Chọn Bắt đầu thu dáng đi hoặc Bỏ qua";
      return { status: "adjust", text: cue, speech: cue, progress: 0 };
    }
    if (motionStatus === "NO_WALKING_MOTION") {
      const cue = "Chưa phát hiện chuyển động đi bộ";
      return { status: "adjust", text: cue, speech: cue, progress: 0 };
    }
    const count = Math.min(120, Math.max(0, Number(gaitFrames) || 0));
    const pct = Math.min(100, (count / 120) * 100);
    if (!qg?.accepted) {
      const cue = liveCameraCue(qg);
      return { status: "adjust", text: cue, speech: cue, progress: pct };
    }
    return { status: "gait", text: `Đi bộ tự nhiên · Đã thu ${count}/120 khung`, speech: count < 12 ? "Hãy đi bộ tự nhiên thẳng trục" : "", progress: pct };
  }

  if (!qg?.accepted) {
    const cue = liveCameraCue(qg);
    return { status: "adjust", text: cue, speech: cue, progress: 0 };
  }
  if (["MOVING", "UNSTABLE"].includes(fsm?.hold_status)) {
    const cue = "Vui lòng đứng yên để đếm lại 3 giây.";
    return { interrupted: true, status: "adjust", text: cue, speech: cue, progress: 0 };
  }

  const holdS = Number(fsm?.hold_elapsed_s || 0);
  if (holdS > 0) {
    const remain = Math.max(0.1, 3.0 - holdS).toFixed(1);
    const pct = Math.min(100, (holdS / 3.0) * 100);
    return { status: "locked", text: `Đã khớp · Giữ yên ${remain}s`, speech: "", progress: pct };
  }

  const alignPrompts = {
    1: "Đứng thẳng chính diện, thả lỏng vai",
    2: "Quay lưng 180° rồi đứng thẳng",
    3: "Quay cả người sang ngang. Đứng thẳng, thả lỏng vai và nhìn về một bên",
    4: "Giữ góc nhìn ngang, để thấy vai–hông–gối–cổ chân gần camera và cúi người về trước"
  };
  const cue = alignPrompts[activeStep] || "Điều chỉnh đúng góc tư thế mẫu";
  return { status: "adjust", text: cue, speech: cue, progress: 0 };
}

function applyTab1GuidanceUi(guide, legacy = false) {
  const banner = $("#t1GuideBanner");
  const textEl = $("#t1GuideText");
  const fill = $("#t1HoldFill");
  const stage = $("#t1CamStage");
  if (banner) {
    banner.classList.toggle("is-adjust", guide.status === "adjust");
    banner.classList.toggle("is-locked", guide.status === "locked");
    banner.classList.toggle("is-gait", guide.status === "gait");
  }
  if (textEl && (legacy || textEl.textContent !== guide.text)) textEl.textContent = guide.text;
  if (fill) {
    const progress = Math.round(Math.min(100, Math.max(0, guide.progress || 0)));
    if (legacy) {
      fill.style.width = `${progress}%`;
    } else if (fill.dataset.progress !== String(progress)) {
      fill.dataset.progress = String(progress);
      fill.style.transform = `scaleX(${progress / 100})`;
    }
  }
  if (stage) {
    stage.classList.toggle("is-locked", guide.status === "locked");
    stage.classList.toggle("is-gait", guide.status === "gait");
  }
  announceGuide(guide);
}

function captureTab1Evidence(source, pose, step, output, side, mirror) {
  if (!pose || !output || !source.width) return;
  const canvas = document.createElement("canvas");
  canvas.width = source.width;
  const footerHeight = step <= 2 ? 78 : 56;
  canvas.height = source.height + footerHeight;
  const ctx = canvas.getContext("2d");
  drawPoseFrame(ctx, source.width, source.height, source, pose, { mirror });
  const points = Object.fromEntries(pose.keypoints.map((k) =>
    [k.name, [(mirror ? 1 - k.x_norm : k.x_norm) * source.width, k.y_norm * source.height]]));
  const line = (a, b, color) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(...a);
    ctx.lineTo(...b);
    ctx.stroke();
  };
  const arc = (a, b, c) => {
    const start = Math.atan2(a[1] - b[1], a[0] - b[0]);
    const end = Math.atan2(c[1] - b[1], c[0] - b[0]);
    const sweep = Math.atan2(Math.sin(end - start), Math.cos(end - start));
    ctx.strokeStyle = "#facc15";
    ctx.beginPath();
    ctx.arc(...b, 20, start, start + sweep, sweep < 0);
    ctx.stroke();
  };
  const midpoint = (a, b) => a.map((value, index) => (value + b[index]) / 2);
  const degrees = (value) => `${Number(value).toFixed(1)}°`;
  let caption;
  if (step === 1 || step === 2) {
    const { left_shoulder: ls, right_shoulder: rs, left_hip: lh, right_hip: rh } = points;
    line(ls, rs, "#22d3ee");
    line(lh, rh, "#f472b6");
    const hip = midpoint(lh, rh);
    const shoulder = midpoint(ls, rs);
    const vertical = [hip[0], shoulder[1]];
    line(shoulder, hip, "#facc15");
    line(vertical, hip, "#fff");
    arc(shoulder, hip, vertical);
    const { left_knee: lk, right_knee: rk, left_ankle: la, right_ankle: ra } = points;
    if (lk && rk && la && ra) {
      line(lk, rk, "#a7f3d0");
      const ankle = midpoint(la, ra);
      line(ankle, [ankle[0], hip[1]], "#a7f3d0");
      line([ankle[0], hip[1]], hip, "#a7f3d0");
    }
    caption = `SHD ${output.shd_norm.value.toFixed(3)} · PHD ${output.phd_norm.value.toFixed(3)} · Nghiêng thân ${degrees(output.trunk_tilt.value)}`;
  } else if (step === 3 || step === 4) {
    const shoulder = points[`${side}_shoulder`];
    const vertex = step === 3 ? shoulder : points[`${side}_hip`];
    const first = step === 3 ? points[`${side}_ear`] : shoulder;
    const second = step === 3
      ? [vertex[0] + (first[0] >= vertex[0] ? 1 : -1) * 55, vertex[1]]
      : points[`${side}_knee`];
    line(first, vertex, "#22d3ee");
    line(second, vertex, "#fff");
    arc(first, vertex, second);
    caption = step === 3 ? `CVA ${degrees(output.craniovertebral_angle_deg)}`
      : `Góc vai–hông–gối ${degrees(output.side_forward_bend_angle_deg)}`;
  } else {
    const sig = tab1BinarySignal(output);
    caption = `Dáng đi · ${sig.isAvailable ? sig.labelVi : "Không phân loại"}`;
  }
  ctx.fillStyle = "#0b1220";
  ctx.fillRect(0, source.height, canvas.width, footerHeight);
  ctx.fillStyle = "#fff";
  ctx.font = "bold 21px system-ui";
  ctx.fillText(step < 5 ? "Số đo tại khung ảnh" : "Kết quả đoạn đi bộ", 12, source.height + 23);
  ctx.font = "bold 18px system-ui";
  if (step <= 2) {
    const split = caption.lastIndexOf(" · ");
    ctx.fillText(caption.slice(0, split), 12, source.height + 46);
    ctx.fillText(caption.slice(split + 3), 12, source.height + 68);
  } else {
    ctx.fillText(caption, 12, source.height + 46);
  }
  state.t1Evidence[step - 1] = { src: canvas.toDataURL("image/jpeg", 0.85), caption, step };
}

function renderTab1Evidence() {
  const gallery = $("#t1EvidenceGallery");
  const dialog = $("#t1EvidenceDialog");
  gallery.replaceChildren();
  for (const evidence of state.t1Evidence || []) {
    if (!evidence) continue;
    const label = `Bước ${evidence.step} · ${evidence.caption}`;
    const button = document.createElement("button");
    button.type = "button";
    button.className = "t1-evidence-card";
    const image = new Image();
    image.src = evidence.src;
    image.alt = "";
    const caption = document.createElement("span");
    caption.textContent = label;
    button.append(image, caption);
    gallery.append(button);
    button.addEventListener("click", () => {
      const preview = dialog.querySelector("img");
      preview.src = evidence.src;
      preview.alt = label;
      dialog.showModal();
    });
  }
}
$("#t1EvidenceDialog")?.addEventListener("close", (event) => {
  event.currentTarget.querySelector("img").removeAttribute("src");
});

const TAB1_POS_VS_REST_SPEC90_THR = 0.7740661849134934;
const TAB1_PPV_ASSUMED_NOTE = "Lưu ý: công cụ chỉ hỗ trợ sàng lọc ban đầu và có thể bỏ sót khoảng một nửa ca dương tính (độ nhạy ~0,52), nên kết quả bình thường không thay thế khám bác sĩ. (Chi tiết kỹ thuật: hai mức theo ngưỡng VAL refit 0,7741, không hiển thị xác suất %; đặc hiệu TEST 0,9242 với 38% Neutral trong nhóm Rest; PPV minh họa giả định 2% → 0,123, 3% → 0,176, 5% → 0,266, 10% → 0,434; nguồn prevalence thật: UNVERIFIED.)";

function tab1BinarySignal(gaitResult) {
  const thrRaw = gaitResult?.positive_vs_rest_threshold;
  const thr = thrRaw != null && Number.isFinite(Number(thrRaw)) ? Number(thrRaw) : TAB1_POS_VS_REST_SPEC90_THR;
  const status = String(gaitResult?.gait_status || "").trim().toUpperCase();
  const selAccepted = gaitResult?.selective_prediction?.accepted;
  if (status === "SKIPPED_SPACE") {
    return {
      isAvailable: false,
      isAbstained: false,
      isSkipped: true,
      isCheck: false,
      posProb: null,
      threshold: thr,
      labelVi: "Chưa thực hiện (không gian hẹp)",
      ppvNote: TAB1_PPV_ASSUMED_NOTE,
    };
  }
  if (selAccepted === false || status === "ABSTAINED") {
    return {
      isAvailable: false,
      isAbstained: true,
      isSkipped: false,
      isCheck: false,
      posProb: null,
      threshold: thr,
      labelVi: "Chưa đủ độ tin cậy — cần quay lại đoạn đi bộ",
      ppvNote: TAB1_PPV_ASSUMED_NOTE,
    };
  }
  const posRaw = gaitResult?.positive_probability ?? gaitResult?.probabilities?.Positive;
  const posProb = posRaw != null && Number.isFinite(Number(posRaw)) ? Number(posRaw) : null;
  const sig = gaitResult?.screening_signal;
  const pred = String(gaitResult?.predicted_class || "").trim().toLowerCase();
  const isAvailable = Boolean(sig || posProb != null || pred);
  const isCheck = sig
    ? sig === "SIGNAL_CHECK"
    : (posProb != null ? posProb >= thr : pred === "positive");
  return {
    isAvailable,
    isAbstained: false,
    isSkipped: false,
    isCheck,
    posProb,
    threshold: thr,
    labelVi: isCheck ? "Tín hiệu cần kiểm tra" : "Chưa ghi nhận tín hiệu bất thường rõ",
    ppvNote: TAB1_PPV_ASSUMED_NOTE,
  };
}

function renderTab1Summary(fsm, gaitResult) {
  const outputs = Array.isArray(fsm?.posture_outputs) ? fsm.posture_outputs : [];
  const front = outputs[0] || {};
  const rear = outputs[1] || {};
  const side = outputs[2] || {};
  const bend = outputs[3] || {};
  const show = (id, value, digits, suffix = "") => {
    $(id).textContent = value == null ? "—" : `${value.toFixed(digits)}${suffix}`;
  };
  show("#t1SumRearShd", rear.shd_norm?.value, 3);
  show("#t1SumRearPhd", rear.phd_norm?.value, 3);
  show("#t1SumRearTilt", rear.trunk_tilt?.value, 1, "°");
  show("#t1SumBend", bend.side_forward_bend_angle_deg, 1, "°");
  const alignment = $("#t1SumAlignment");
  if (alignment) alignment.textContent = [[front, "Mặt trước"], [rear, "Mặt sau"]]
    .filter(([output]) => output.knee_height_diff_norm && output.pelvis_to_ankles_offset_norm)
    .map(([output, label]) => `${label} · chênh gối ${output.knee_height_diff_norm.value.toFixed(3)}, lệch tâm hông so với tâm cổ chân ${output.pelvis_to_ankles_offset_norm.value.toFixed(3)} (tỷ lệ chiều dài thân)`)
    .join(" · ");
  $("#t1SumStability").textContent = outputs.map((output, index) => output?.stability_ok
    ? `Bước ${index + 1}: ${output.sample_frames} khung ổn định` : "").filter(Boolean).join(" · ");
  const tiltMetric = front.trunk_tilt || front.trunk_tilt_deg;

  const shdVal = front.shd_norm?.value;
  const phdVal = front.phd_norm?.value;
  const tiltVal = tiltMetric?.value;
  const cvaVal = side.craniovertebral_angle_deg;

  if ($("#t1SumShd")) $("#t1SumShd").textContent = shdVal != null ? Number(shdVal).toFixed(3) : "--";
  if ($("#t1SumPhd")) $("#t1SumPhd").textContent = phdVal != null ? Number(phdVal).toFixed(3) : "--";
  if ($("#t1SumTilt")) $("#t1SumTilt").textContent = tiltVal != null ? `${Number(tiltVal).toFixed(1)}°` : "--°";
  if ($("#t1SumCva")) $("#t1SumCva").textContent = cvaVal != null ? `${Number(cvaVal).toFixed(1)}°` : "--°";

  const sig = tab1BinarySignal(gaitResult);
  const sel = gaitResult?.selective_prediction || {};
  let label = "Chưa đủ độ tin cậy phân loại";
  let advice = "Hãy thử quét lại trong không gian đủ sáng và đi bộ tự nhiên 5–10 giây. Kết quả chỉ hỗ trợ sàng lọc, không thay thế khám bác sĩ.";
  if (sig.isSkipped) {
    label = "Chưa thực hiện (không gian hẹp — có thể tải clip 5–10s sau)";
    advice = "";
  } else if (sig.isAbstained) {
    label = "Sàng lọc dáng đi · Chưa đủ độ tin cậy";
    advice = gaitResult?.user_prompt_vi || "Độ tin cậy dáng đi chưa đủ để kết luận — hãy quay lại đoạn đi bộ rõ toàn thân (5–10 giây).";
  } else if (sig.isAvailable) {
    label = `Sàng lọc dáng đi (Positive-vs-Rest) · ${sig.labelVi}`;
    advice = sig.isCheck
      ? `Khuyên bạn đối chiếu thêm phim X-Quang toàn trục ở Tab 2 hoặc đặt lịch khám chuyên khoa Chấn thương Chỉnh hình để bác sĩ xác nhận. ${sig.ppvNote}`
      : `Duy trì tư thế cân bằng khi học tập và tập các bài phục hồi đối xứng ở Tab 3. Nếu còn băn khoăn, bạn có thể đối chiếu thêm phim X-Quang ở Tab 2. ${sig.ppvNote}`;
  }
  if ($("#t1SumGaitLabel")) $("#t1SumGaitLabel").textContent = label;
  const confEl = $("#t1SumGaitConf");
  if (confEl) {
    if (sig.isAvailable) {
      confEl.textContent = "Hai mức theo ngưỡng tham chiếu (không hiển thị phần trăm · độ nhạy ~0,52)";
      confEl.title = sig.ppvNote;
      confEl.classList.remove("is-hidden");
    } else {
      confEl.textContent = "";
      confEl.classList.add("is-hidden");
    }
  }
  if ($("#t1SumAdvice")) $("#t1SumAdvice").textContent = advice;
}

function finishTab1Scan(fsm, gaitResult, saved) {
  if (!gaitResult) return;
  const summaryPanel = $("#t1ScanSummaryPanel");
  const alreadyOpen = summaryPanel && !summaryPanel.classList.contains("is-hidden");
  if (alreadyOpen) return;

  $$("[data-t1-step]").forEach((c) => {
    if (Number(c.dataset.t1Step) === 5 && gaitResult.gait_status !== "SKIPPED_SPACE") c.classList.add("is-done");
  });
  state.lastTab1Result = { fsm, gait: gaitResult };
  $("#t1SummaryPdfBtn").disabled = !saved;
  $("#t1SaveNotice").textContent = saved ? "" : "Chưa lưu vào hồ sơ. PDF của lượt quét này chưa sẵn sàng.";
  state.hasCompletedScan = true;
  renderTab1Summary(fsm, gaitResult);
  renderTab1Evidence();
  $("#t1KpiStrip")?.classList.add("is-hidden");
  const frontShd = fsm.posture_outputs?.[0]?.shd_norm?.value;
  if (frontShd != null) {
    $("#profTab1Summary").textContent = `Vai ${frontShd.toFixed(3)}`;
  }
  updateFooterDockVisibility(true, Boolean(state.lastXray));
  stopTab1Cam();
  playChime("done");
  speakGuide("Hoàn tất lượt sàng lọc. Mời bạn xem bảng kết quả tổng hợp.", { force: true });
  $("#t1GaitActions")?.classList.add("is-hidden");
  $("#t1ScanGrid")?.classList.add("is-hidden");
  summaryPanel?.classList.remove("is-hidden");
  refreshProfile().catch(() => {});
}

function resetTab1ScanUi() {
  stopTab1Cam();
  state.t1Evidence = [];
  $("#t1EvidenceGallery")?.replaceChildren();
  $("#t1KpiStrip")?.classList.add("is-hidden");
  state.t1LastAutoStep = 1;
  state.t1LastSpoken = "";
  state.t1LastSpokenAt = 0;
  $$("[data-t1-step]").forEach((c) => c.classList.remove("is-done"));
  $("#t1ScanSummaryPanel")?.classList.add("is-hidden");
  $("#t1ScanGrid")?.classList.remove("is-hidden");
  setTab1StepUi(1);
  applyTab1GuidanceUi({ status: "adjust", text: "Đưa toàn thân vào khung hình", speech: "", progress: 0 });
  if (isWorkspaceVisible() && $("#tab1")?.classList.contains("is-active") && state.t1Mode === "scan") {
    startTab1Cam();
  }
}

function setTab1Mode(mode = "scan") {
  const norm = mode === "webcam" ? "scan" : mode;
  state.t1Mode = norm;
  if (norm !== "scan") stopTab1Cam();
  $$("[data-t1-mode]").forEach((btn) => {
    const on = btn.dataset.t1Mode === norm;
    btn.classList.toggle("is-active", on);
    btn.setAttribute("aria-selected", String(on));
  });
  $("#t1ModeWebcam")?.classList.toggle("is-hidden", norm !== "scan");
  $("#t1ModeUpload")?.classList.toggle("is-hidden", norm !== "upload");
  if (norm === "scan" && isWorkspaceVisible() && $("#tab1")?.classList.contains("is-active")) {
    startTab1Cam();
  }
}

function setTab1UploadKind(kind = "photo") {
  $$("[data-t1-upload]").forEach((btn) => {
    const on = btn.dataset.t1Upload === kind;
    btn.classList.toggle("is-active", on);
    btn.setAttribute("aria-selected", String(on));
  });
  $("#t1UploadPhotoPane")?.classList.toggle("is-hidden", kind !== "photo");
  $("#t1UploadClipPane")?.classList.toggle("is-hidden", kind !== "clip");
  $("#t1GuidePhoto")?.classList.toggle("is-hidden", kind !== "photo");
  $("#t1GuideClip")?.classList.toggle("is-hidden", kind !== "clip");
}

function wireRefToggle(gridSel, closeBtnSel, openBtnSel) {
  const grid = $(gridSel);
  const closeBtn = $(closeBtnSel);
  const openBtn = $(openBtnSel);
  if (!grid || !closeBtn || !openBtn) return;
  closeBtn.addEventListener("click", () => grid.classList.add("is-ref-closed"));
  openBtn.addEventListener("click", () => grid.classList.remove("is-ref-closed"));
}

$$("[data-t1-mode]").forEach((btn) => {
  btn.addEventListener("click", () => setTab1Mode(btn.dataset.t1Mode));
});
$$("[data-t1-upload]").forEach((btn) => {
  btn.addEventListener("click", () => setTab1UploadKind(btn.dataset.t1Upload));
});
wireRefToggle("#t1ScanGrid", "#t1RefCloseBtn", "#t1RefOpenBtn");
wireRefToggle("#t3MirrorGrid", "#t3RefCloseBtn", "#t3RefOpenBtn");

const TAB1_RENDER_AB_ORDER = ["legacy", "optimized", "optimized", "legacy",
  "optimized", "legacy", "legacy", "optimized"];
const TAB1_CADENCE_AB_ORDER = [34, 55, 55, 34, 55, 34, 34, 55];
const TAB1_BUILD_AB_ORDERS = [
  ["old34", "new34", "old55", "new55", "new34", "old34", "new55", "old55"],
  ["new55", "old55", "new34", "old34", "old55", "new55", "old34", "new34"],
  ["old55", "new55", "old34", "new34", "new55", "old55", "new34", "old34"],
];
const TAB1_RENDER_AB_BLOCK_MS = 5000;
const TAB1_RENDER_AB_WARMUP_MS = 900;

function tab1RenderAbBlock(startedAt, sampledAt, order = TAB1_RENDER_AB_ORDER) {
  const elapsed = sampledAt - startedAt;
  if (elapsed < 0 || !Number.isFinite(elapsed)) return null;
  const index = Math.floor(elapsed / TAB1_RENDER_AB_BLOCK_MS);
  if (index >= order.length) return null;
  return {
    index, arm: order[index],
    warmup: elapsed % TAB1_RENDER_AB_BLOCK_MS < TAB1_RENDER_AB_WARMUP_MS,
  };
}

function createTab1TimingProbe(video, renderAb = null) {
  if (new URLSearchParams(location.search).get("debug") !== "1") return null;
  const rows = [];
  let lastMessage;
  let lastSampledAt;
  const liveDownload = $("#t1TimingDownloadLive");
  liveDownload.disabled = true;
  liveDownload.classList.remove("is-hidden");
  const stats = (values) => {
    if (!values.length) return { n: 0 };
    const sorted = [...values].sort((a, b) => a - b);
    const median = (sorted[Math.floor((sorted.length - 1) / 2)] + sorted[Math.floor(sorted.length / 2)]) / 2;
    const mean = sorted.reduce((sum, value) => sum + value, 0) / sorted.length;
    return { n: sorted.length, median_ms: median, mean_ms: mean, p95_ms: sorted[Math.ceil(.95 * sorted.length) - 1] };
  };
  const resolution = [video.videoWidth, video.videoHeight];
  const trackSettings = video.srcObject?.getVideoTracks?.()[0]?.getSettings?.() || {};
  const buildReport = (message, completed) => {
    const pass1 = rows.filter((item) => !item.gait_score);
    const stageKeys = ["encode_ms", "capture_admission_ms", "capture_draw_ms", "capture_snapshot_ms", "worker_roundtrip_ms",
      "worker_draw_ms", "jpeg_ms", "wire_and_server_ms", "decode_ms", "pose_ms",
      "pose_prepare_ms", "pose_inference_ms", "pose_post_ms",
      "rules_ms", "browser_ui_ms", "paint_wait_ms", "paint_first_raf_ms", "paint_second_raf_gap_ms"];
    const measure = (key, frames = pass1) => stats(frames.map((item) => item[key]).filter(Number.isFinite));
    const tail = pass1.filter((item) => Number.isFinite(item.capture_to_paint_proxy_ms))
      .sort((a, b) => b.capture_to_paint_proxy_ms - a.capture_to_paint_proxy_ms)
      .slice(0, Math.ceil(pass1.length * .05));
    return {
      browser: navigator.userAgent, resolution,
      camera_settings: { width: trackSettings.width, height: trackSettings.height, fps: trackSettings.frameRate },
      audio: tab1VietnameseVoice?.lang || "beep",
      scan_completed: completed,
      measurement: "Before webcam canvas sampling to second animation-frame callback after UI update",
      capture_to_paint_proxy: measure("capture_to_paint_proxy_ms"),
      capture_interval: measure("capture_interval_ms"),
      server: measure("server_ms"),
      quality_accepted_proxy: measure("capture_to_paint_proxy_ms",
        pass1.filter((item) => item.accepted)),
      stages: Object.fromEntries(stageKeys.map((key) => [key, measure(key)])),
      slowest_five_percent: Object.fromEntries(stageKeys.map((key) => [key, measure(key, tail)])),
      gait_status: message.gait_result?.gait_status,
      max_gait_buffer_frames: rows.reduce((max, item) => Math.max(max, item.gait_buffer_frames || 0), 0),
      stationary_warning_frames: rows.filter((item) => item.motion_status === "NO_WALKING_MOTION").length,
      gait_scoring_frame: rows.find((item) => item.gait_score),
      posture_outputs: message.fsm.posture_outputs,
      evidence_captions: state.t1Evidence.filter(Boolean).map((item) => item.caption),
      ...(renderAb && { render_ab: {
        completed: renderAb.completed,
        block_ms: TAB1_RENDER_AB_BLOCK_MS, warmup_ms: TAB1_RENDER_AB_WARMUP_MS,
        order: renderAb.order || TAB1_RENDER_AB_ORDER,
        factor: renderAb.factor || "renderer",
      } }),
      rows,
    };
  };
  const download = (report) => {
    const file = URL.createObjectURL(new Blob([JSON.stringify(report, null, 2)], { type: "application/json" }));
    const link = document.createElement("a");
    link.href = file;
    const timestamp = new Date().toISOString().replaceAll(":", "-");
    const status = report.render_ab?.completed && ["capture_period_ms", "build_and_capture_period_ms", "capture_schedule_and_period_ms"].includes(report.render_ab.factor)
      ? "cadence-ab" : report.scan_completed ? "completed" : "partial";
    link.download = `posebalance-tab1-${status}-${timestamp}.json`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(file), 1000);
  };
  liveDownload.onclick = () => {
    if (lastMessage) download(buildReport(lastMessage, false));
  };
  const finish = (message) => {
    const report = buildReport(message, true);
    liveDownload.classList.add("is-hidden");
    const { rows: measurements, ...summary } = report;
    $("#t1TimingReport").textContent = JSON.stringify({
      ...summary, captured_frames: measurements.length,
    }, null, 2);
    $("#t1TimingDownloadFinal").onclick = () => download(report);
    $("#t1TimingDetails").classList.remove("is-hidden");
  };
  const record = (sampledAt, sentAt, receivedAt, message, block, captureProfile) => {
    if (!Number.isFinite(sampledAt) || document.hidden) return;
    const { fsm, quality_gate: quality, step, latency_ms: serverMs } = message;
    const drawnAt = performance.now();
    const row = { ...captureProfile, step: fsm.completed_step || step, server_ms: serverMs,
      capture_interval_ms: Number.isFinite(lastSampledAt) ? sampledAt - lastSampledAt : undefined,
      encode_ms: sentAt - sampledAt, wire_and_server_ms: receivedAt - sentAt,
      browser_ui_ms: drawnAt - receivedAt, decode_ms: message.stage_ms?.decode,
      pose_ms: message.stage_ms?.pose, rules_ms: message.stage_ms?.rules,
      pose_prepare_ms: message.stage_ms?.pose_prepare, pose_inference_ms: message.stage_ms?.pose_inference,
      pose_post_ms: message.stage_ms?.pose_post, accepted: quality?.accepted === true,
      reuse_rgb_buffer: message.stage_ms?.reuse_rgb_buffer,
      completed_step: fsm.completed_step || null, gait_score: Boolean(message.gait_evidence_frame),
      motion_status: message.gait_motion_status, gait_buffer_frames: message.gait_buffer_frames,
      ...(block && { render_block: block.index, render_arm: block.arm,
        render_warmup: block.warmup, capture_epoch_ms: performance.timeOrigin + sampledAt }),
      cooldown_s: fsm.cooldown_remaining_s, hold_s: fsm.hold_elapsed_s,
      hold_status: fsm.hold_status || null, reasons: quality?.rejection_reasons || [] };
    lastSampledAt = sampledAt;
    requestAnimationFrame(() => {
      const firstRafAt = performance.now();
      requestAnimationFrame(() => {
        if (document.hidden) return;
        const paintedAt = performance.now();
        row.capture_to_paint_proxy_ms = paintedAt - sampledAt;
        row.paint_wait_ms = paintedAt - drawnAt;
        row.paint_first_raf_ms = firstRafAt - drawnAt;
        row.paint_second_raf_gap_ms = paintedAt - firstRafAt;
        rows.push(row);
        if (!lastMessage) liveDownload.disabled = false;
        lastMessage = message;
        if (message.gait_result) finish(message);
      });
    });
  };
  return { record, finish, downloadSnapshot: liveDownload.onclick };

}

async function startTab1Cam() {
  if (IS_STATIC_PAGES) {
    ensureStaticPagesBanner();
    $("#t1CamOverlay")?.classList.remove("is-hidden");
    const fsmEl = $("#t1FsmState");
    const hintEl = $("#t1HintText");
    if (fsmEl) fsmEl.textContent = "Chế độ tĩnh GitHub Pages";
    if (hintEl) hintEl.textContent = STATIC_BACKEND_NOTE_VI;
    return;
  }
  if (state.t1Starting || state.t1Ws) return;
  if ($("#t1ScanSummaryPanel") && !$("#t1ScanSummaryPanel").classList.contains("is-hidden")) return;
  state.t1Starting = true;
  $("#t1CamOverlay")?.classList.add("is-hidden");
  try {
    if (!state.sessionToken) await initSession();
    state.t1Stream = await acquireCameraStream(state.t1FacingMode);
    await updateCameraFlipAvailability();
    const v = $("#t1WebcamVideo");
    v.srcObject = state.t1Stream;
    await v.play();
    let c = $("#t1OverlayCanvas");
    const stage = $("#t1CamStage");
    let overlayContext = c.getContext("2d", { alpha: false });
    const latencyHud = $("#t1LatencyHud");
    const stageHud = $("#t1FsmState");
    syncCanvasToVideo(c, v, stage);
    drawPoseFrame(overlayContext, c.width, c.height, v, null, { mirror: state.t1FacingMode === "user" });

    state.t1Evidence = [];
    $("#t1TimingDetails")?.classList.add("is-hidden");
    const params = new URLSearchParams(location.search);
    const debug = params.get("debug") === "1";
    const jpegCapture = createWebcamJpegCapture(v, debug && params.get("jpeg") === "worker", debug && params.get("fresh") === "1");
    state.t1Capture = jpegCapture;
    await jpegCapture.ready();
    if (state.t1Capture !== jpegCapture) return;
    const sentFrame = jpegCapture.canvas;
    const buildOrder = debug ? TAB1_BUILD_AB_ORDERS[Number(params.get("abBuild")) - 1] : null;
    const phaseOrder = !buildOrder && debug ? TAB1_BUILD_AB_ORDERS[Number(params.get("abRaf")) - 1] : null;
    const comparisonOrder = buildOrder || phaseOrder;
    const cadenceAb = Boolean(comparisonOrder) || (debug && params.get("abCadence") === "1");
    const renderAb = cadenceAb || (params.get("debug") === "1" && params.get("abRender") === "1")
      ? { startedAt: null, completed: false, renderedArm: "optimized",
        factor: buildOrder ? "build_and_capture_period_ms" : phaseOrder ? "capture_schedule_and_period_ms"
          : cadenceAb ? "capture_period_ms" : "renderer",
        order: comparisonOrder || (cadenceAb ? TAB1_CADENCE_AB_ORDER : TAB1_RENDER_AB_ORDER) } : null;
    const renderAbStatus = $("#t1RenderAbStatus");
    if (renderAbStatus) {
      renderAbStatus.classList.toggle("is-hidden", !renderAb);
      renderAbStatus.textContent = renderAb ? "A/B · Đứng chính diện, giữ nguyên tư thế đến khi hoàn tất." : "";
    }
    stage.classList.remove("tab1-render-legacy");
    const recordTiming = createTab1TimingProbe(v, renderAb);
    $("#t1StartGait").disabled = false;
    let sampledAt, sentAt, renderBlock, captureProfile;
    let rgbBufferEnabled = false;
    const stepButtons = $$("[data-t1-step]");
    setTab1StepUi(1);
    $$("[data-t1-step]").forEach((btn) => { btn.disabled = true; btn.classList.remove("is-done"); });
    state.t1LastAutoStep = 1;
    const ws = new WebSocket(wsUrl("/ws/tab1/posture"));
    state.t1Ws = ws;
    ws.onopen = () => {
      if (state.t1Ws !== ws) return;
      ws.send(JSON.stringify({ type: "config", session_token: state.sessionToken, debug_timing: Boolean(recordTiming) }));
      if (!renderAb) announceStep(1, true);
    };
    ws.onmessage = (ev) => {
      if (state.t1Ws !== ws) return;
      const receivedAt = recordTiming ? performance.now() : 0;
      const msg = JSON.parse(ev.data);
      if (msg.type === "error" && msg.code === "AUTH_REQUIRED") {
        handleSessionExpired(msg.detail);
        return;
      }
      if (msg.type === "config_ack") {
        $("#t1StartGait").disabled = msg.gait_motion_status !== "WAITING_FOR_START";
        if (msg.gait_result) {
          finishTab1Scan(msg.fsm, msg.gait_result, msg.saved);
          if (recordTiming) requestAnimationFrame(() => requestAnimationFrame(() => recordTiming.finish(msg)));
        }
        return;
      }
      state.t1Busy = false;
      if (msg.type !== "tab1_frame") return;
      if (renderAb && renderAb.startedAt === null && msg.fsm?.completed_step === 1) {
        renderAb.startedAt = performance.now() + 2250;
      }
      if (!cadenceAb && renderBlock && renderAb.renderedArm !== renderBlock.arm) {
        renderAb.renderedArm = renderBlock.arm;
        const legacy = renderBlock.arm === "legacy";
        stage.classList.toggle("tab1-render-legacy", legacy);
        const fill = $("#t1HoldFill");
        fill.style.width = "";
        fill.style.transform = "";
        delete fill.dataset.progress;
        const replacement = c.cloneNode(false);
        c.replaceWith(replacement);
        c = replacement;
        overlayContext = legacy ? c.getContext("2d") : c.getContext("2d", { alpha: false });
      }
      if (renderBlock) {
        const status = `A/B · Giữ nguyên chính diện · Khối ${renderBlock.index + 1}/${TAB1_RENDER_AB_ORDER.length}`;
        if (renderAbStatus.textContent !== status) renderAbStatus.textContent = status;
      }
      const canvas = c;
      if (canvas.width !== sentFrame.width || canvas.height !== sentFrame.height) {
        canvas.width = sentFrame.width;
        canvas.height = sentFrame.height;
      }
      const qg = msg.quality_gate || {};
      const fsm = msg.fsm || {};
      const cps = Array.isArray(fsm.checkpoints) ? fsm.checkpoints : [];
      const candidate = Boolean(buildOrder && renderBlock?.arm.startsWith("new"));
      (candidate ? stepButtons : $$("[data-t1-step]")).forEach((btn) => {
        const num = Number(btn.dataset.t1Step);
        const passed = cps.some((cp) => Number(cp.number) === num && cp.status === "PASS");
        if (passed && (!candidate || !btn.classList.contains("is-done"))) btn.classList.add("is-done");
      });

      const autoStep = FSM_STATE_TO_STEP[fsm.state] || Number($("[data-t1-step].is-active")?.dataset.t1Step || 1);
      if (autoStep > state.t1LastAutoStep) {
        setTab1StepUi(autoStep);
        if (!renderAb) announceStep(autoStep);
        else state.t1LastAutoStep = autoStep;
      }

      const mirror = state.t1FacingMode === "user";
      const legacy = renderBlock?.arm === "legacy";
      drawPoseFrame(legacy ? canvas.getContext("2d") : overlayContext,
        canvas.width, canvas.height, sentFrame, msg.pose_frame, { mirror, batchStandingOverlay: candidate });
      const guide = computeLiveGuidance(qg, fsm, autoStep, msg.gait_buffer_frames, msg.gait_motion_status);
      if (renderAb && autoStep >= 2) {
        guide.status = "adjust";
        guide.text = "Giữ nguyên chính diện để đo A/B";
        guide.speech = "";
      }
      applyTab1GuidanceUi(guide, legacy);

      if (legacy || !latencyHud.classList.contains("is-hidden")) latencyHud.textContent = `${msg.latency_ms} ms`;
      const stateLabel = friendlyFsm(fsm.state);
      if (legacy || stageHud.textContent !== stateLabel) stageHud.textContent = stateLabel;
      if (fsm.completed_step) {
        captureTab1Evidence(sentFrame, msg.pose_frame, fsm.completed_step,
          fsm.measurement_frame, fsm.measurement_side, mirror);
      }
      if (msg.gait_evidence_frame) {
        captureTab1Evidence(sentFrame, msg.pose_frame, 5, msg.gait_result, null, mirror);
      }
      const po = fsm.posture_output || {};
      const kpiStrip = $("#t1KpiStrip");
      if (!candidate || !kpiStrip?.classList.contains("is-hidden")) kpiStrip?.classList.add("is-hidden");
      if ((autoStep === 1 || autoStep === 2) && po.shd_norm?.value != null) {
        setTab1Kpi("shd", Number(po.shd_norm.value).toFixed(3));
        setTab1Kpi("phd", Number(po.phd_norm.value).toFixed(3));
        setTab1Kpi("tilt", `${Number(po.trunk_tilt.value).toFixed(1)}°`);
        setTab1Kpi("cva", "—");
      }
      if (autoStep === 3 && po.craniovertebral_angle_deg != null) {
        for (const key of ["shd", "phd", "tilt"]) setTab1Kpi(key, "—");
        setTab1Kpi("cva", `${Number(po.craniovertebral_angle_deg).toFixed(1)}°`);
      }
      const debugView = $("#t1EvidenceJson");
      if (recordTiming && (msg.gait_result || fsm.completed_step || debugView.closest("details")?.open)) {
        debugView.textContent = JSON.stringify(msg.gait_result || fsm, null, 2);
      }
      if (msg.gait_result) {
        finishTab1Scan(fsm, msg.gait_result, msg.saved);
      }
      recordTiming?.record(sampledAt, sentAt, receivedAt, msg, renderBlock, captureProfile);
    };
    ws.onerror = () => {
      if (state.t1Ws !== ws) return;
      state.t1Busy = false;
      showInlineStatus("Kết nối camera Tab 1 bị gián đoạn. Vui lòng thử bật lại camera.", { isError: true });
    };
    ws.onclose = () => { if (state.t1Ws === ws) stopTab1Cam(); };
    const captureTick = async () => {
      if (!state.t1Ws || state.t1Ws.readyState !== WebSocket.OPEN || state.t1Busy) return;
      if (recordTiming) sampledAt = performance.now();
      if (renderAb && renderAb.startedAt !== null) {
        if (sampledAt - renderAb.startedAt >= renderAb.order.length * TAB1_RENDER_AB_BLOCK_MS) {
          renderAb.completed = true;
          renderAbStatus.textContent = "A/B đã hoàn tất · Tải số đo để đối chiếu.";
          stopTab1Cam();
          if (cadenceAb) requestAnimationFrame(() => requestAnimationFrame(recordTiming.downloadSnapshot));
          return;
        }
        renderBlock = tab1RenderAbBlock(renderAb.startedAt, sampledAt, renderAb.order);
      }
      if (!jpegCapture.hasFreshFrame()) return;
      state.t1Busy = true;
      const rafAdmission = Boolean(phaseOrder && renderBlock?.arm.startsWith("new"));
      let admissionWaitMs = 0;
      if (rafAdmission) {
        // sampledAt stays at the original timer tick for the latency gate.
        const admitted = await new Promise((resolve) => {
          const handle = requestAnimationFrame(() => {
            state.t1CancelAdmission = null;
            resolve(true);
          });
          state.t1CancelAdmission = () => {
            cancelAnimationFrame(handle);
            resolve(false);
          };
        });
        if (!admitted || state.t1Ws !== ws) return;
        admissionWaitMs = performance.now() - sampledAt;
      }
      const captured = await jpegCapture.capture().catch(() => null);
      if (state.t1Ws !== ws) return;
      if (captured && ws.readyState === WebSocket.OPEN) {
        captureProfile = { ...captured.profile, capture_admission_ms: admissionWaitMs,
          capture_scheduler: rafAdmission ? "raf" : "timer" };
        const reuseRgb = Boolean(buildOrder && renderBlock?.arm.startsWith("new"));
        if (reuseRgb !== rgbBufferEnabled) {
          ws.send(JSON.stringify({ type: "config", debug_timing: true, reuse_rgb_buffer: reuseRgb }));
          rgbBufferEnabled = reuseRgb;
        }
        if (recordTiming) sentAt = performance.now();
        ws.send(captured.blob);
      } else state.t1Busy = false;
    };
    if (cadenceAb) {
      let interval = 34;
      const cadenceTick = () => {
        void captureTick();
        if (state.t1Ws !== ws || !renderBlock) return;
        const nextInterval = comparisonOrder ? Number(renderBlock.arm.slice(3)) : renderBlock.arm;
        if (nextInterval === interval) return;
        interval = nextInterval;
        clearInterval(state.t1Timer);
        state.t1Timer = setInterval(cadenceTick, interval);
      };
      state.t1Timer = setInterval(cadenceTick, interval);
    } else {
      state.t1Timer = setInterval(captureTick, 55);
    }
  } catch (err) {
    stopTab1Cam();
    const msgEl = $("#t1CamOverlayMsg");
    if (msgEl) {
      msgEl.textContent = err?.name === "NotAllowedError"
        ? "Trình duyệt đang chặn quyền Camera. Hãy cho phép quyền rồi bấm Bật Camera."
        : "Chưa kết nối được Camera. Kiểm tra thiết bị rồi bấm Bật Camera.";
    }
    $("#t1CamOverlay")?.classList.remove("is-hidden");
  } finally {
    state.t1Starting = false;
  }
}

function stopTab1Cam() {
  if (state.t1Ws) window.speechSynthesis?.cancel();
  state.t1Holding = false;
  clearInterval(state.t1Timer);
  state.t1Timer = null;
  state.t1CancelAdmission?.();
  state.t1CancelAdmission = null;
  state.t1Capture?.close();
  state.t1Capture = null;
  state.t1Busy = false;
  if (state.t1Ws) {
    const ws = state.t1Ws;
    state.t1Ws = null;
    ws.onclose = null;
    ws.close();
  }
  if (state.t1Stream) {
    state.t1Stream.getTracks().forEach((t) => t.stop());
    state.t1Stream = null;
  }
  $("#t1CamOverlay")?.classList.remove("is-hidden");
}

$("#t1CamToggle")?.addEventListener("click", () => startTab1Cam());
$("#t1FlipCamBtn")?.addEventListener("click", async () => {
  stopTab1Cam();
  state.t1FacingMode = state.t1FacingMode === "user" ? "environment" : "user";
  updateFlipLabel("#t1FlipCamBtn", state.t1FacingMode);
  await startTab1Cam();
});

for (const toggle of $$("#t1VoiceToggle, #t3VoiceToggle")) toggle.addEventListener("click", () => {
  state.t1VoiceEnabled = !state.t1VoiceEnabled;
  for (const btn of $$("#t1VoiceToggle, #t3VoiceToggle")) {
    btn.setAttribute("aria-pressed", String(state.t1VoiceEnabled));
    btn.classList.toggle("is-muted", !state.t1VoiceEnabled);
    if (btn.id === "t3VoiceToggle") btn.textContent = state.t1VoiceEnabled ? "Âm báo bật" : "Âm báo tắt";
  }
  if (!state.t1VoiceEnabled && "speechSynthesis" in window) {
    try { window.speechSynthesis.cancel(); } catch {}
  }
});

$("#t1TestAudio")?.addEventListener("click", () => {
  refreshTab1Voice();
  const status = $("#t1AudioStatus");
  if (!state.t1VoiceEnabled) {
    status.textContent = "Bật loa hướng dẫn để nghe thử.";
  } else if (tab1VietnameseVoice && typeof SpeechSynthesisUtterance !== "undefined") {
    const name = tab1VietnameseVoice.name;
    const labels = {
      started: "Đang phát câu tiếng Việt",
      ended: "Đã phát xong câu tiếng Việt",
      interrupted: "Đã dừng câu thử",
      error: "Lỗi phát giọng Việt · dùng tiếng bíp",
    };
    status.textContent = `Đang chuẩn bị phát · ${name}`;
    speakGuide("Đây là giọng hướng dẫn tiếng Việt của PoseBalance.", {
      force: true,
      onPlayback: (event) => { status.textContent = `${labels[event]} · ${name}`; },
    });
  } else {
    playChime("cue");
    status.textContent = "Đã gửi tiếng bíp thử.";
  }
});

$("#t1StartGait")?.addEventListener("click", () => {
  if (state.t1Ws?.readyState !== WebSocket.OPEN) return;
  $("#t1StartGait").disabled = true;
  state.t1Ws.send(JSON.stringify({ type: "start_gait" }));
});

$("#t1SkipGait")?.addEventListener("click", () => {
  if (state.t1Ws?.readyState === WebSocket.OPEN) state.t1Ws.send(JSON.stringify({ type: "skip_gait" }));
});
for (const selector of ["#t1GoClip", "#t1SummaryGoClip"]) {
  $(selector)?.addEventListener("click", () => {
    setTab1Mode("upload");
    setTab1UploadKind("clip");
  });
}
function previewTab1RearBend(file) {
  const preview = $("#t1RearBendPreview");
  const resultEl = $("#t1RearBendResult");
  if (!preview) return;
  if (preview.hasAttribute("src") && preview.src.startsWith("blob:")) URL.revokeObjectURL(preview.src);
  preview.removeAttribute("src");
  preview.onclick = null;
  preview.classList.toggle("is-hidden", !file);
  if (!file) {
    if (resultEl) {
      resultEl.textContent = "";
      resultEl.classList.add("is-hidden");
    }
    return;
  }
  const localUrl = URL.createObjectURL(file);
  preview.src = localUrl;
  resultEl.textContent = "Bấm hai điểm trên cùng một đường ngang thật, ví dụ cạnh bàn đã cân bằng. Không dùng đường vai hoặc lưng.";
  resultEl.classList.remove("is-hidden");
  let firstPoint;
  preview.onclick = (event) => {
    const rect = preview.getBoundingClientRect();
    const point = { x: event.clientX - rect.left, y: event.clientY - rect.top };
    if (!firstPoint) {
      firstPoint = point;
      resultEl.textContent = "Chọn điểm thứ hai trên cùng đường ngang, cách điểm đầu ít nhất 1/4 bề rộng ảnh.";
      return;
    }
    const dx = point.x - firstPoint.x;
    const dy = point.y - firstPoint.y;
    firstPoint = null;
    if (Math.abs(dx) < rect.width / 4) {
      resultEl.textContent = "Hai điểm quá gần. Hãy chọn lại hai điểm xa hơn trên cùng đường ngang.";
      return;
    }
    const roll = Math.atan(dy / dx) * 180 / Math.PI;
    analyzeTab1RearBend(file, localUrl, preview, resultEl, roll);
  };
}

async function analyzeTab1RearBend(file, localUrl, preview, resultEl, roll) {
  if (IS_STATIC_PAGES) {
    if (resultEl) resultEl.textContent = STATIC_BACKEND_NOTE_VI;
    return;
  }
  resultEl.textContent = "Đang kiểm tra đường chuẩn và đường viền ảnh...";
  try {
    const res = await fetchWithTimeout(`/api/tab1/rear-bend?level_roll_deg=${encodeURIComponent(roll)}`, {
      method: "POST",
      body: file,
      headers: { "Content-Type": file.type || "application/octet-stream", ...authHeaders() },
    }, 30000);
    let data = {};
    try { data = await res.json(); } catch (_) {}
    if (preview.getAttribute("src") !== localUrl) return;
    if (res.status === 401) {
      if (resultEl) resultEl.textContent = friendlyHttpError(res, data, "Phiên làm việc đã hết hạn.");
      handleSessionExpired();
      return;
    }
    if (!res.ok) {
      if (resultEl) resultEl.textContent = friendlyHttpError(res, data, "Không thể phân tích ảnh lưng 2D.");
      return;
    }
    if (data.accepted) {
      preview.onclick = null;
      if (data.annotated_preview_data_url) {
        if (preview.src.startsWith("blob:")) URL.revokeObjectURL(preview.src);
        preview.src = data.annotated_preview_data_url;
      }
      if (resultEl) {
        const tilt = data.back_contour_tilt_deg != null ? `${Number(data.back_contour_tilt_deg).toFixed(1)}°` : "--°";
        const ratio = data.back_height_asym_ratio != null ? Number(data.back_height_asym_ratio).toFixed(3) : "--";
        const sideLabel = data.higher_side_label_vi || "";
        resultEl.textContent = `Đường viền trên ảnh (thử nghiệm): ${tilt} · Tỷ lệ chênh cao: ${ratio} · ${sideLabel}`;
      }
    } else if (resultEl) {
      resultEl.textContent = data.user_prompt_vi || "Chưa tách được đường viền lưng rõ nét; hãy thử ảnh nền sáng gọn hơn.";
    }
  } catch {
    if (resultEl && preview.getAttribute("src") === localUrl) {
      resultEl.textContent = "Chưa kết nối được máy chủ để đo đường viền lưng 2D.";
    }
  }
}

$("#t1RearBendPhoto")?.addEventListener("change", (event) =>
  previewTab1RearBend(event.currentTarget.files[0]));
$("#t1RescanBtn")?.addEventListener("click", () => {
  const photo = $("#t1RearBendPhoto");
  if (photo) photo.value = "";
  previewTab1RearBend(null);
  resetTab1ScanUi();
});
$("#t1GotoXrayBtn")?.addEventListener("click", () => activateTab("tab2"));
async function downloadProfilePdf(event) {
  if (IS_STATIC_PAGES) { ensureStaticPagesBanner(); return; }
  const button = event.currentTarget;
  const origLabel = button.textContent;
  const token = state.sessionToken;
  button.disabled = true;
  button.textContent = "Đang tạo PDF...";
  try {
    const response = await fetchWithTimeout("/api/profile/report.pdf", { headers: authHeaders(), cache: "no-store" }, 25000);
    if (response.status === 401) {
      if (token === state.sessionToken) {
        showInlineStatus("Phiên làm việc đã hết hạn. Vui lòng đăng nhập lại để xuất PDF.", { isError: true });
        handleSessionExpired();
      }
      return;
    }
    if (!response.ok || !response.headers.get("content-type")?.startsWith("application/pdf")) {
      throw new Error(`HTTP ${response.status}`);
    }
    const blob = await response.blob();
    if (token !== state.sessionToken) return;
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = "PoseBalance.pdf";
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 30000);
    showInlineStatus("Đã xuất báo cáo PoseBalance.pdf.", { isError: false });
  } catch (err) {
    if (token === state.sessionToken) {
      showInlineStatus(
        isAbortError(err)
          ? "Xuất PDF quá thời gian chờ. Vui lòng thử lại sau."
          : "Không tải được PDF. Hãy kiểm tra phiên đăng nhập và kết nối.",
        { isError: true }
      );
    }
  } finally {
    button.disabled = false;
    button.textContent = origLabel;
  }
}
$("#t1SummaryPdfBtn")?.addEventListener("click", downloadProfilePdf);

$("#t1PhotoForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  if (IS_STATIC_PAGES) { $("#t1PhotoResult").textContent = STATIC_BACKEND_NOTE_VI; return; }
  const file = $("#t1PhotoInput").files[0];
  if (!file) { $("#t1PhotoResult").textContent = "Vui lòng chọn hoặc kéo thả một bức ảnh trước."; return; }
  const submitBtn = e.currentTarget.querySelector('button[type="submit"]');
  const fd = new FormData();
  fd.append("file", file);
  fd.append("view_mode", $("#t1PhotoView").value);
  fd.append("profile_id", state.profileId);
  if (submitBtn) submitBtn.disabled = true;
  $("#t1PhotoResult").textContent = "Đang đo cân bằng tư thế từ ảnh...";
  try {
    const res = await fetchWithTimeout("/api/tab1/photo", { method: "POST", body: fd, headers: authHeaders() }, 30000);
    let data = {};
    try { data = await res.json(); } catch (_) {}
    if (res.status === 401) {
      $("#t1PhotoResult").textContent = friendlyHttpError(res, data, "Phiên làm việc đã hết hạn.");
      handleSessionExpired();
      return;
    }
    if (!res.ok) {
      $("#t1PhotoResult").textContent = friendlyHttpError(res, data, `Lỗi máy chủ (HTTP ${res.status}). Vui lòng thử lại.`);
      return;
    }
    if (data.accepted && data.posture_output) {
      const po = data.posture_output;
      const tiltMetric = po.trunk_tilt || po.trunk_tilt_deg;
      const tiltText = tiltMetric?.value != null ? Number(tiltMetric.value).toFixed(1) : "--";
      setTab1Kpi("shd", Number(po.shd_norm.value).toFixed(3));
      setTab1Kpi("phd", Number(po.phd_norm.value).toFixed(3));
      setTab1Kpi("tilt", `${tiltText}°`);
      state.hasCompletedScan = true;
      $("#t1PhotoResult").textContent = `Đạt chuẩn · Cân bằng vai: ${po.shd_norm.value.toFixed(3)}, Hông: ${po.phd_norm.value.toFixed(3)}, Nghiêng thân: ${tiltText}°`;
      await refreshProfile();
    } else {
      $("#t1PhotoResult").textContent = data.user_prompt_vi || "Hãy chụp lại ảnh toàn thân rõ nét hơn.";
    }
    $("#t1EvidenceJson").textContent = JSON.stringify(data, null, 2);
  } catch (err) {
    $("#t1PhotoResult").textContent = `Không thể kết nối máy chủ để phân tích ảnh. Vui lòng kiểm tra mạng và thử lại.`;
  } finally {
    if (submitBtn) submitBtn.disabled = false;
  }
});

$("#t1ClipForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  if (IS_STATIC_PAGES) { $("#t1ClipResult").textContent = STATIC_BACKEND_NOTE_VI; return; }
  const file = $("#t1ClipInput").files[0];
  if (!file) { $("#t1ClipResult").textContent = "Vui lòng chọn hoặc kéo thả một video đi bộ trước."; return; }
  const submitBtn = e.currentTarget.querySelector('button[type="submit"]');
  const fd = new FormData();
  fd.append("file", file);
  fd.append("profile_id", state.profileId);
  if (submitBtn) submitBtn.disabled = true;
  $("#t1ClipResult").textContent = "Đang phân tích dáng đi từ clip...";
  try {
    const res = await fetchWithTimeout("/api/tab1/clip", { method: "POST", body: fd, headers: authHeaders() }, 45000);
    let data = {};
    try { data = await res.json(); } catch (_) {}
    if (res.status === 401) {
      state.hasCompletedScan = false;
      $("#t1ClipResult").textContent = friendlyHttpError(res, data, "Phiên làm việc đã hết hạn.");
      handleSessionExpired();
      return;
    }
    if (!res.ok) {
      state.hasCompletedScan = false;
      $("#t1ClipResult").textContent = friendlyHttpError(res, data, `Lỗi máy chủ (HTTP ${res.status}). Vui lòng thử lại với clip khác.`);
      return;
    }
    const gs = data.gait_screening || {};
    const sig = tab1BinarySignal(gs);
    state.hasCompletedScan = Boolean(sig.isAvailable);
    $("#t1ClipResult").textContent = sig.isAvailable
      ? `Kết quả Positive-vs-Rest: ${sig.labelVi} (ngưỡng Spec ≥ 90% khóa trên validation; chỉ tham khảo, bác sĩ xác nhận). ${sig.ppvNote}`
      : (gs.user_prompt_vi || (sig.isAbstained ? "Độ tin cậy dáng đi chưa đủ để kết luận — hãy quay lại đoạn đi bộ rõ toàn thân (5–10 giây)." : "Không đủ chất lượng khung hình để chấm clip."));
    $("#t1EvidenceJson").textContent = JSON.stringify(data, null, 2);
    await refreshProfile();
  } catch (err) {
    state.hasCompletedScan = false;
    $("#t1ClipResult").textContent = "Không thể kết nối máy chủ để phân tích clip. Vui lòng kiểm tra mạng và thử lại.";
  } finally {
    if (submitBtn) submitBtn.disabled = false;
  }
});

// ==================== TAB 2 X-RAY & MANUAL PII BRUSH ====================
function setTab2Step(step = "upload") {
  if (step === "result" && !state.lastXray) step = "upload";
  $$("[data-t2-step]").forEach((btn) => {
    const on = btn.dataset.t2Step === step;
    btn.classList.toggle("is-active", on);
    btn.setAttribute("aria-selected", String(on));
  });
  $("#t2StepUpload")?.classList.toggle("is-hidden", step !== "upload");
  $("#t2StepResult")?.classList.toggle("is-hidden", step !== "result");
}

$$("[data-t2-step]").forEach((btn) => {
  btn.addEventListener("click", () => setTab2Step(btn.dataset.t2Step));
});
$("#btnT2BackUpload")?.addEventListener("click", () => setTab2Step("upload"));
$("#btnT2Reanalyze")?.addEventListener("click", () => {
  if (!$("#t2XrayInput")?.files?.[0]) {
    setTab2Step("upload");
    $("#t2UploadStatus").textContent = "Vui lòng chọn phim X-Quang ở Bước 1 trước khi phân tích.";
    return;
  }
  $("#t2XrayForm")?.requestSubmit();
});

(function setupXrayBrush() {
  const canvas = $("#t2XrayCanvas");
  let dragging = false, sx = 0, sy = 0;
  canvas.addEventListener("mousedown", (e) => {
    if (!state.lastXray?.image_width) return;
    const rect = canvas.getBoundingClientRect();
    sx = (e.clientX - rect.left) / rect.width;
    sy = (e.clientY - rect.top) / rect.height;
    dragging = state.lastXray;
  });
  canvas.addEventListener("mouseup", (e) => {
    if (!dragging || dragging !== state.lastXray) return;
    dragging = false;
    const rect = canvas.getBoundingClientRect();
    const ex = (e.clientX - rect.left) / rect.width;
    const ey = (e.clientY - rect.top) / rect.height;
    const iw = state.lastXray.image_width, ih = state.lastXray.image_height;
    const x = Math.round(Math.min(sx, ex) * iw);
    const y = Math.round(Math.min(sy, ey) * ih);
    const w = Math.max(8, Math.round(Math.abs(ex - sx) * iw));
    const h = Math.max(8, Math.round(Math.abs(ey - sy) * ih));
    state.manualBoxes.push([x, y, w, h]);
    $("#t2ManualCount").textContent = String(state.manualBoxes.length);
    renderXrayOverlay(state.lastXray);
  });
  $("#t2ClearBoxes").addEventListener("click", () => {
    state.manualBoxes = [];
    $("#t2ManualCount").textContent = "0";
    if (state.lastXray) renderXrayOverlay(state.lastXray);
  });
})();

function renderXrayOverlay(data) {
  const canvas = $("#t2XrayCanvas");
  const ctx = canvas.getContext("2d");
  if (!data.redacted_preview_data_url) return;
  const img = new Image();
  img.onload = () => {
    if (state.lastXray !== data) return;
    canvas.width = img.naturalWidth;
    canvas.height = img.naturalHeight;
    ctx.drawImage(img, 0, 0);

    ctx.strokeStyle = "#F59E0B";
    ctx.lineWidth = 2;
    for (const [x, y, w, h] of state.manualBoxes) ctx.strokeRect(x, y, w, h);

    if (typeof data.csvl_x_norm === "number") {
      const cx = data.csvl_x_norm * canvas.width;
      ctx.save();
      ctx.strokeStyle = "rgba(226, 232, 240, 0.85)";
      ctx.lineWidth = 1.5;
      ctx.setLineDash([6, 5]);
      ctx.beginPath();
      ctx.moveTo(cx, 12);
      ctx.lineTo(cx, canvas.height - 12);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = "rgba(226, 232, 240, 0.92)";
      ctx.font = "600 12px sans-serif";
      ctx.fillText("CSVL (L5)", Math.min(canvas.width - 70, cx + 6), 24);
      ctx.restore();
    }

    const endplates = data.endplate_lines_norm;
    if (endplates?.utv && endplates?.ltv) {
      const drawMidline = (seg, label) => {
        const [x0, y0, x1, y1] = [seg[0] * canvas.width, seg[1] * canvas.height, seg[2] * canvas.width, seg[3] * canvas.height];
        const dx = x1 - x0;
        const dy = y1 - y0;
        const pad = 0.65;
        ctx.save();
        ctx.strokeStyle = "#F59E0B";
        ctx.lineWidth = 3;
        ctx.beginPath();
        ctx.moveTo(x0 - dx * pad, y0 - dy * pad);
        ctx.lineTo(x1 + dx * pad, y1 + dy * pad);
        ctx.stroke();
        ctx.fillStyle = "#F59E0B";
        ctx.font = "bold 13px sans-serif";
        const tx = Math.min(canvas.width - 76, Math.max(8, x1 + dx * pad + 6));
        const ty = Math.min(canvas.height - 8, Math.max(16, y1 + dy * pad));
        ctx.fillText(label, tx, ty);
        ctx.restore();
      };
      drawMidline(endplates.utv, data.utv_label ? `Trục giữa UTV (${data.utv_label})` : "Trục giữa UTV");
      drawMidline(endplates.ltv, data.ltv_label ? `Trục giữa LTV (${data.ltv_label})` : "Trục giữa LTV");
    }

    if (Array.isArray(data.landmarks_norm)) {
      for (let i = 0; i < data.landmarks_norm.length; i++) {
        const [xn, yn, conf] = data.landmarks_norm[i];
        ctx.fillStyle = conf >= 0.7 ? "#22D3EE" : "#EF4444";
        ctx.beginPath();
        ctx.arc(xn * canvas.width, yn * canvas.height, 4, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    const vec = data.convexity_arrow_vector;
    if (vec?.start_xy && vec?.end_xy) {
      const [x1, y1] = [vec.start_xy[0] * canvas.width, vec.start_xy[1] * canvas.height];
      const [x2, y2] = [vec.end_xy[0] * canvas.width, vec.end_xy[1] * canvas.height];
      ctx.strokeStyle = "#10B981";
      ctx.lineWidth = 4;
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
      ctx.fillStyle = "#10B981";
      ctx.font = "bold 16px sans-serif";
      const apexTag = data.apex_label ? `${data.convexity_direction || ""} (${data.apex_label})` : (data.convexity_direction || "");
      ctx.fillText(apexTag, Math.min(canvas.width - 130, Math.max(12, x2 + 8)), y2);
    }
  };
  img.src = data.redacted_preview_data_url;
}

function resetXrayView() {
  // Invalidate pending image/advisor callbacks, not Tab 3 safety state.
  state.xrayRevision++;
  state.lastXray = null;
  for (const id of ["ScopeBadge", "VertebraeCount", "CobbMax", "Convexity"]) {
    $("#t2" + id).textContent = "--";
  }
  for (const id of ["PiiMeta", "EvidenceJson", "AdvisorText", "NoticeBox", "UploadStatus"]) {
    $("#t2" + id).textContent = "";
  }
  $("#t2NoticeBox").classList.add("is-hidden");
  const canvas = $("#t2XrayCanvas");
  canvas.getContext("2d").clearRect(0, 0, canvas.width, canvas.height);
  $$('[data-t2-step="upload"]').forEach(b => b.classList.remove("is-complete"));
  setTab2Step("upload");
}

$("#t2XrayInput").addEventListener("change", () => {
  state.manualBoxes = [];
  $("#t2ManualCount").textContent = "0";
  resetXrayView();
});

$("#t2XrayForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const status = $("#t2UploadStatus");
  const submit = $("#t2XrayForm button[type=submit]");
  if (submit.disabled) return;
  if (IS_STATIC_PAGES) { status.textContent = STATIC_BACKEND_NOTE_VI; return; }
  const file = $("#t2XrayInput").files[0];
  if (!file) { status.textContent = "Vui lòng chọn phim X-Quang trước khi phân tích."; return; }
  resetXrayView();
  const revision = state.xrayRevision;
  const autoPii = $("#t2PiiToggle").checked;
  if (!autoPii && state.manualBoxes.length) {
    status.textContent = "Hãy bật Auto-PII để áp dụng các vùng che đã chọn.";
    return;
  }
  const fd = new FormData();
  fd.append("file", file);
  fd.append("apply_pii_redaction", String(autoPii));
  fd.append("apply_clahe", String($("#t2ClaheToggle").checked));
  fd.append("manual_boxes", JSON.stringify(state.manualBoxes));
  fd.append("profile_id", state.profileId);

  const controls = [submit, $("#t2XrayInput"), $("#t2PiiToggle"), $("#t2ClaheToggle"), $("#btnT2Reanalyze")];
  controls.forEach(el => { el.disabled = true; });
  status.textContent = "Đang phân tích phim…";
  let data;
  try {
    const res = await fetchWithTimeout("/api/tab2/xray", { method: "POST", body: fd, headers: authHeaders() }, 30000);
    if (res.status === 401) {
      status.textContent = "Phiên làm việc đã hết hạn. Vui lòng đăng nhập lại hoặc tạo phiên khách mới.";
      handleSessionExpired();
      return;
    }
    if (!res.ok) {
      let errData = {};
      try { errData = await res.json(); } catch (_) {}
      status.textContent = res.status === 400 ? "Không đọc được phim. Hãy kiểm tra tệp ảnh."
        : friendlyHttpError(res, errData, `Phân tích thất bại (HTTP ${res.status}). Vui lòng thử lại.`);
      return;
    }
    data = await res.json();
    if (data?.schema !== "XRayCobbOutput" || !data.film_scope_status) {
      status.textContent = "Phản hồi không hợp lệ. Vui lòng thử lại.";
      return;
    }
  } catch {
    status.textContent = "Không nhận được kết quả. Kiểm tra kết nối rồi thử lại.";
    return;
  } finally {
    controls.forEach(el => { el.disabled = false; });
  }
  if (revision !== state.xrayRevision) return;
  state.xrayRevision++;
  status.textContent = "";
  state.lastXray = data;
  const rejected = data.film_scope_status === "QUALITY_REJECTED";
  // Apply the safety context before waiting for the asynchronous advisor.
  applyXraySafety(data, true);
  $("#t2ScopeBadge").textContent = friendlyScope(data.film_scope_status);
  $("#t2VertebraeCount").textContent = rejected ? "--" : `${data.detected_vertebrae_count ?? 0}/17`;
  const cobbMax = fullSpineCobb(data);
  $("#t2CobbMax").textContent = cobbMax != null
    ? `${Number(cobbMax).toFixed(1)}°`
    : (data.regional_tilt_deg != null ? `Nghiêng vùng ${Number(data.regional_tilt_deg).toFixed(1)}°` : "--");
  $("#t2Convexity").textContent = cobbMax != null ? data.convexity_direction || "--" : "--";
  const piiBase = data.pii_redaction_applied ? `Đã che ${data.redacted_regions_count} vùng PII`
    : autoPii ? "Auto-PII đang bật · Chưa che vùng nào. Hãy kiểm tra lại phim." : "Auto-PII đang tắt";
  const confMeta = data.mean_landmark_confidence != null ? ` · Độ tin cậy mốc ${(Number(data.mean_landmark_confidence) * 100).toFixed(1)}%` : "";
  const ttaStd = data.cobb_uncertainty_deg?.tta_cobb_std_deg;
  const ttaMeta = ttaStd !== null && ttaStd !== undefined && ttaStd !== "" && Number.isFinite(Number(ttaStd))
    ? ` · Độ phân tán TTA (SD) ${Number(ttaStd).toFixed(1)}°`
    : "";
  $("#t2PiiMeta").textContent = `${piiBase}${confMeta}${ttaMeta}`;

  const notice = $("#t2NoticeBox");
  if (data.film_scope_status !== "FULL_SPINE_OK") {
    notice.classList.remove("is-hidden");
    notice.textContent = data.user_prompt_vi || (data.warnings || []).join(" · ") || "Phim không đủ toàn trục cột sống.";
  } else {
    notice.classList.add("is-hidden");
  }
  renderXrayOverlay(data);
  if (!rejected) state.hasCompletedScan = true;
  setTab2Step("result");
  $$('[data-t2-step="upload"]').forEach((b) => b.classList.add("is-complete"));
  $("#t2EvidenceJson").textContent = JSON.stringify({ ...data, redacted_preview_data_url: "[omitted-base64]" }, null, 2);

  if (rejected) {
    $("#t2AdvisorText").textContent = "Chưa đo được góc Cobb. Lượt này không thay đổi kết quả trong hồ sơ.";
    return;
  }
  refreshProfile().catch(() => {});
  const { redacted_preview_data_url, landmarks_norm, ...metrics } = data;
  const advisor = $("#t2AdvisorText");
  advisor.textContent = "Đang tải hướng dẫn…";
  try {
    const advRes = await fetchWithTimeout("/api/advisor/summarize", {
      method: "POST",
      headers: { "Content-Type": "application/json", ...authHeaders() },
      body: JSON.stringify({ source_tab: "tab2_xray", payload: metrics })
    }, 20000);
    if (advRes.status === 401) {
      handleSessionExpired();
      return;
    }
    const adv = advRes.ok ? await advRes.json() : null;
    if (!adv?.advisor_summary_vi) throw new Error("Missing advisor summary");
    if (state.lastXray === data) advisor.textContent = adv.advisor_summary_vi;
  } catch {
    if (state.lastXray === data) advisor.textContent = "Chưa tải được hướng dẫn. Kết quả phim vẫn hiển thị ở trên.";
  }
});

// ==================== TAB 3 SMART MIRROR ====================
function setTab3Step(step = "setup") {
  state.t3Step = step;
  if (step !== "mirror") stopTab3Cam();
  $$("[data-t3-step]").forEach((btn) => {
    const on = btn.dataset.t3Step === step;
    btn.classList.toggle("is-active", on);
    btn.setAttribute("aria-selected", String(on));
  });
  $("#t3StepSetup")?.classList.toggle("is-hidden", step !== "setup");
  $("#t3StepMirror")?.classList.toggle("is-hidden", step !== "mirror");
  if (step === "mirror" && isWorkspaceVisible() && $("#tab3")?.classList.contains("is-active")) {
    startTab3Cam();
  }
}

$$("[data-t3-step]").forEach((btn) => {
  btn.addEventListener("click", () => setTab3Step(btn.dataset.t3Step));
});
$("#btnT3StartMirror")?.addEventListener("click", () => {
  $$('[data-t3-step="setup"]').forEach((b) => b.classList.add("is-complete"));
  setTab3Step("mirror");
});
$("#btnT3BackSetup")?.addEventListener("click", () => setTab3Step("setup"));

// The reference clip belongs to the visible mirror, never to the landing page.
const referenceClip = $("#t3AnatomyVideo");
let referenceVisible = false;
function refreshReferenceClip() {
  if (!referenceVisible || document.hidden) {
    referenceClip.pause();
    return;
  }
  const src = TAB3_EXERCISES[Number($("#t3ExerciseSelect").value)].path;
  if (referenceClip.getAttribute("src") !== src) referenceClip.src = src;
  if (referenceClip.paused) referenceClip.play().catch(() => {});
}
new IntersectionObserver(([entry]) => {
  referenceVisible = entry.isIntersecting;
  refreshReferenceClip();
}).observe(referenceClip);
document.addEventListener("visibilitychange", refreshReferenceClip);

function syncTab3Config() {
  const exId = Number($("#t3ExerciseSelect").value);
  const ex = TAB3_EXERCISES[exId];
  $("#t3ExerciseName").textContent = $("#t3ExerciseSelect").selectedOptions[0].textContent;
  refreshReferenceClip();
  $("#t3CamDegBadge").textContent = ex.deg;
  const useCalib = $("#t3CalibToggle").checked;
  $("#t3CalibLabel").textContent = useCalib ? "Hiệu chỉnh góc 2D→3D" : "Chỉ góc 2D gốc";
  $("#t3ModeBadge").textContent = useCalib ? "Hiệu chỉnh 2D→3D" : "Góc 2D gốc";

  if (state.t3Ws?.readyState === WebSocket.OPEN) {
    state.t3Ws.send(JSON.stringify({
      type: "config",
      session_token: state.sessionToken,
      exercise_id: exId,
      target_reps: 10,
      cobb_deg: state.cobbMaxDeg,
      cobb_uncertainty_deg: state.cobbUncertaintyDeg,
      film_scope_status: state.filmScopeStatus,
      use_calibrator: useCalib,
      advisory_acknowledged: Boolean(state.cobbAdvisoryAcknowledged),
      debug_timing: new URLSearchParams(location.search).get("debug") === "1"
    }));
  }
}

$("#t3ExerciseSelect").addEventListener("change", syncTab3Config);
$("#t3CalibToggle").addEventListener("change", syncTab3Config);
syncTab3Config();

async function startTab3Cam() {
  if (tab3Blocked() || tab3NeedsAck()) { updateTab3SafetyBanner(); return; }
  if (IS_STATIC_PAGES) {
    ensureStaticPagesBanner();
    $("#t3CamOverlay")?.classList.remove("is-hidden");
    const cueEl = $("#t3CueText");
    if (cueEl) cueEl.textContent = STATIC_BACKEND_NOTE_VI;
    return;
  }
  if (state.t3Starting || state.t3Ws) return;
  state.t3Starting = true;
  $("#t3CamOverlay")?.classList.add("is-hidden");
  try {
    if (tab3Blocked()) return;
    state.t3Stream = await acquireCameraStream(state.t3FacingMode);
    if (tab3Blocked() || tab3NeedsAck() || state.t3Step !== "mirror" || !$("#tab3").classList.contains("is-active") || !isWorkspaceVisible()) {
      stopTab3Cam();
      return;
    }
    await updateCameraFlipAvailability();
    if (!state.t3Stream || tab3Blocked() || tab3NeedsAck()) return;
    const v = $("#t3WebcamVideo");
    v.srcObject = state.t3Stream;
    await v.play();
    if (tab3Blocked() || tab3NeedsAck() || !state.t3Stream) return;
    const c = $("#t3OverlayCanvas");
    const stage = $("#t3CamStage");
    syncCanvasToVideo(c, v, stage);
    drawPoseFrame(c.getContext("2d"), c.width, c.height, v, null, { mirror: state.t3FacingMode === "user" });

    const params = new URLSearchParams(location.search);
    const debug = params.get("debug") === "1";
    const capturePeriod = debug && params.get("t3Cadence") === "34" ? 34 : 55;
    const useWorker = debug && params.get("jpeg") === "worker";
    const jpegCapture = createWebcamJpegCapture(v, useWorker, debug && params.get("fresh") === "1");
    state.t3Capture = jpegCapture;
    await jpegCapture.ready();
    if (state.t3Capture !== jpegCapture || tab3Blocked() || tab3NeedsAck()) return;
    const repDownload = $("#t3DebugRepDownload");
    repDownload.classList.toggle("is-hidden", !debug);
    repDownload.disabled = true;
    const repEvents = [];
    const timingRows = [];
    let pendingTiming = null;
    let lastSampledAt;
    let lastBadge = null;
    let repCaptureProfile;
    const jpegPaths = {};
    const fallbackReasons = {};
    let checkpointSignature = "";
    const evidence = $("#t3EvidenceJson");
    let lastRep, soundedTotal = 0, soundedWrong = 0;
    const stats = (values) => {
      if (!values.length) return { n: 0 };
      const sorted = [...values].sort((a, b) => a - b);
      const median = (sorted[Math.floor((sorted.length - 1) / 2)] + sorted[Math.floor(sorted.length / 2)]) / 2;
      const mean = sorted.reduce((sum, value) => sum + value, 0) / sorted.length;
      return { n: sorted.length, median_ms: median, mean_ms: mean, p95_ms: sorted[Math.ceil(0.95 * sorted.length) - 1] };
    };
    const trackSettings = v.srcObject?.getVideoTracks?.()[0]?.getSettings?.() || {};
    const dimensions = [v.videoWidth, v.videoHeight];
    const exerciseId = Number($("#t3ExerciseSelect").value);
    const buildTab3Report = () => {
      const stageKeys = [
        "encode_ms", "capture_admission_ms", "capture_draw_ms", "capture_snapshot_ms",
        "worker_roundtrip_ms", "worker_draw_ms", "jpeg_ms", "wire_and_server_ms",
        "decode_ms", "pose_ms", "pose_prepare_ms", "pose_inference_ms", "pose_post_ms",
        "calib_ms", "rules_ms", "browser_ui_ms", "paint_wait_ms", "paint_first_raf_ms", "paint_second_raf_gap_ms",
      ];
      const measure = (key, frames = timingRows) => stats(frames.map((item) => item[key]).filter(Number.isFinite));
      const tail = timingRows.filter((item) => Number.isFinite(item.capture_to_paint_proxy_ms))
        .sort((a, b) => b.capture_to_paint_proxy_ms - a.capture_to_paint_proxy_ms)
        .slice(0, Math.ceil(timingRows.length * 0.05));
      const accepted = timingRows.filter(item => item.accepted);
      const fullPathFrames = accepted.filter(item => item.full_path);
      return {
        browser: navigator.userAgent,
        exercise_id: exerciseId,
        baseline_badge: lastBadge,
        capture_period_ms: capturePeriod,
        dimensions,
        camera_settings: { width: trackSettings.width, height: trackSettings.height, fps: trackSettings.frameRate },
        jpeg_paths: Object.keys(jpegPaths),
        jpeg_path_counts: jpegPaths,
        jpeg_fallback_reasons: fallbackReasons,
        measurement: "Before webcam canvas sampling to second animation-frame callback after Tab 3 UI update",
        frame_counts: {
          total: timingRows.length,
          pose_detected: timingRows.filter((item) => item.pose_detected).length,
          quality_accepted: timingRows.filter((item) => item.accepted).length,
          paused_for_ack: timingRows.filter((item) => item.paused_for_ack).length,
          full_path_frames: fullPathFrames.length,
        },
        capture_to_paint_proxy: measure("capture_to_paint_proxy_ms"),
        quality_accepted_proxy: measure("capture_to_paint_proxy_ms", accepted),
        full_path_proxy: measure("capture_to_paint_proxy_ms", fullPathFrames),
        capture_interval: measure("capture_interval_ms"),
        server: measure("server_ms"),
        stages: Object.fromEntries(stageKeys.map((key) => [key, measure(key)])),
        slowest_five_percent: Object.fromEntries(stageKeys.map((key) => [key, measure(key, tail)])),
        rep_events: repEvents,
        rows: timingRows,
      };
    };
    $("#t3RepCounter").textContent = "Rep 0/10 · đúng 0 · sai 0";
    repDownload.onclick = () => {
      const report = buildTab3Report();
      const url = URL.createObjectURL(new Blob([JSON.stringify(report, null, 2)], { type: "application/json" }));
      const link = document.createElement("a");
      link.href = url;
      const exId = report.exercise_id;
      link.download = `posebalance-tab3-ex${exId}-${new Date().toISOString().replaceAll(":", "-")}.json`;
      link.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    };
    const ws = new WebSocket(wsUrl("/ws/tab3/coach"));
    state.t3Ws = ws;
    ws.onopen = () => { if (state.t3Ws !== ws) return; syncTab3Config(); $("#t3FinishSetBtn").disabled = false; };
    ws.onmessage = async (ev) => {
      if (state.t3Ws !== ws) return;
      const receivedAt = performance.now();
      const msg = JSON.parse(ev.data);
      if (msg.type === "error") {
        pendingTiming = null;
        state.t3Busy = false;
        if (msg.code === "AUTH_REQUIRED") {
          handleSessionExpired(msg.detail);
        }
        return;
      }
      if (msg.type === "set_summary" && msg.set_summary) {
        stopTab3Cam();
        await showSetSummary(msg.set_summary);
        return;
      }
      if (msg.type !== "tab3_frame") return;
      state.t3Busy = false;
      const timingSample = debug ? pendingTiming : null;
      pendingTiming = null;
      lastBadge = msg.baseline_badge || lastBadge;
      const safety = [msg.safety, msg.coach].find(s => s?.exercise_locked || s?.forward_blocked);
      if (safety) {
        state.t3SafetyStop = safety.notice || "Đã dừng hướng dẫn vì điều kiện an toàn. Hãy kiểm tra lại hồ sơ.";
        updateTab3SafetyBanner();
        return;
      }
      const canvas = $("#t3OverlayCanvas");
      const qg = msg.quality_gate || {};
      $("#t3RetakeBanner").classList.toggle("is-hidden", Boolean(qg.accepted));
      if (!qg.accepted) $("#t3RetakeBanner").textContent = liveCameraCue(qg);

      const cps = msg.checkpoints || [];
      const errJoints = msg.coach?.active_error_joints || [];
      drawPoseFrame(canvas.getContext("2d"), canvas.width, canvas.height, jpegCapture.canvas, msg.pose_frame, {
        mirror: state.t3FacingMode === "user",
        displayJoints: msg.display_joints,
        errorJoints: errJoints,
        anyError: cps.some((cp) => cp.status === "RED"),
        gestureProgress: msg.gesture_progress || 0,
        gestureSide: msg.gesture_side
      });
      $("#t3LatencyHud").textContent = `${msg.latency_ms} ms`;
      if (msg.coach) {
        $("#t3RepCounter").textContent = msg.coach.rep_label;
        if (msg.coach.total_reps > soundedTotal) {
          playChime(msg.coach.wrong_reps > soundedWrong ? "warning" : "step");
          soundedTotal = msg.coach.total_reps;
          soundedWrong = msg.coach.wrong_reps;
        }
        if (debug && msg.coach.total_reps !== lastRep) {
          lastRep = msg.coach.total_reps;
          repEvents.push({ timestamp_ms: Date.now(), total: lastRep, correct: msg.coach.correct_reps,
            wrong: msg.coach.wrong_reps, checkpoints: msg.coach.checkpoints, jpeg_path: repCaptureProfile?.jpeg_path });
        }
        $("#t3FsmBadge").textContent = friendlyFsm(msg.coach.fsm_state);
        $("#t3AngleReadout").textContent = `${Number(msg.coach.observable_2d_angle_deg).toFixed(1)}°`;
      }
      const nextSignature = cps.map((checkpoint) => `${checkpoint.number}:${checkpoint.name}:${checkpoint.status}`).join("|");
      if (cps.length && nextSignature !== checkpointSignature) {
        checkpointSignature = nextSignature;
        const list = $("#t3CheckpointList");
        list.innerHTML = "";
        for (const cp of cps) {
          const cls = cp.status === "GREEN" ? "cp-green" : cp.status === "RED" ? "cp-red" : "cp-gray";
          const li = el("li", `cp-item ${cls}`);
          li.append(el("span", "cp-num", cp.number), el("span", null, cp.name));
          list.append(li);
        }
      }
      if (debug && timingSample && Number.isFinite(timingSample.sampledAt) && !document.hidden) {
        const drawnAt = performance.now();
        const row = {
          ...timingSample.captureProfile,
          server_ms: msg.latency_ms,
          capture_interval_ms: Number.isFinite(lastSampledAt) ? timingSample.sampledAt - lastSampledAt : undefined,
          encode_ms: timingSample.sentAt - timingSample.sampledAt,
          wire_and_server_ms: receivedAt - timingSample.sentAt,
          browser_ui_ms: drawnAt - receivedAt,
          decode_ms: msg.stage_ms?.decode,
          pose_ms: msg.stage_ms?.pose,
          pose_prepare_ms: msg.stage_ms?.pose_prepare,
          pose_inference_ms: msg.stage_ms?.pose_inference,
          pose_post_ms: msg.stage_ms?.pose_post,
          calib_ms: msg.stage_ms?.calib,
          rules_ms: msg.stage_ms?.rules,
          accepted: qg.accepted === true,
          pose_detected: Boolean(msg.pose_frame),
          paused_for_ack: Boolean(msg.coaching_paused_for_ack),
          full_path: Boolean(qg.accepted === true && msg.pose_frame && msg.coach &&
            !msg.coaching_paused_for_ack && Number.isFinite(msg.stage_ms?.calib) &&
            Object.keys(msg.angles_deg || {}).length === 9),
          fsm_state: msg.coach?.fsm_state || null,
          total_reps: msg.coach?.total_reps ?? null,
          reasons: qg.rejection_reasons || [],
        };
        lastSampledAt = timingSample.sampledAt;
        timingRows.push(row);
        repDownload.disabled = false;
        requestAnimationFrame(() => {
          const firstRafAt = performance.now();
          requestAnimationFrame(() => {
            if (document.hidden) return;
            const paintedAt = performance.now();
            row.capture_to_paint_proxy_ms = paintedAt - timingSample.sampledAt;
            row.paint_wait_ms = paintedAt - drawnAt;
            row.paint_first_raf_ms = firstRafAt - drawnAt;
            row.paint_second_raf_gap_ms = paintedAt - firstRafAt;
          });
        });
      }
      if (evidence.closest("details")?.open) evidence.textContent = JSON.stringify(msg, null, 2);
      if (msg.trigger_finish && msg.set_summary) {
        stopTab3Cam();
        await showSetSummary(msg.set_summary);
      }
    };
    ws.onerror = () => {
      if (state.t3Ws !== ws) return;
      state.t3Busy = false;
      showInlineStatus("Kết nối Gương tập bị gián đoạn. Vui lòng thử bật lại camera.", { isError: true });
    };
    ws.onclose = () => { if (state.t3Ws === ws) stopTab3Cam(); };
    state.t3Timer = setInterval(async () => {
      if (state.t3Ws !== ws || ws.readyState !== WebSocket.OPEN || state.t3Busy || !jpegCapture.hasFreshFrame()) return;
      state.t3Busy = true;
      const sampledAt = performance.now();
      const captured = await jpegCapture.capture().catch(() => null);
      if (state.t3Ws !== ws) return;
      if (captured && ws.readyState === WebSocket.OPEN) {
        repCaptureProfile = captured.profile;
        if (debug) {
          const { jpeg_path: path, jpeg_fallback_reason: reason } = captured.profile;
          jpegPaths[path] = (jpegPaths[path] ?? 0) + 1;
          if (reason) fallbackReasons[reason] = (fallbackReasons[reason] ?? 0) + 1;
          pendingTiming = { sampledAt, sentAt: performance.now(), captureProfile: captured.profile };
        }
        ws.send(captured.blob);
      } else state.t3Busy = false;
    }, capturePeriod);
  } catch (err) {
    stopTab3Cam();
    const msgEl = $("#t3CamOverlayMsg");
    if (msgEl) {
      msgEl.textContent = err?.name === "NotAllowedError"
        ? "Trình duyệt đang chặn quyền Camera. Hãy cho phép quyền rồi bấm Bật Gương tập."
        : "Chưa kết nối được Camera. Kiểm tra thiết bị rồi bấm Bật Gương tập.";
    }
    $("#t3CamOverlay")?.classList.remove("is-hidden");
  } finally {
    state.t3Starting = false;
  }
}

function stopTab3Cam() {
  clearInterval(state.t3Timer);
  state.t3Timer = null;
  state.t3Capture?.close();
  state.t3Capture = null;
  state.t3Busy = false;
  if (state.t3Ws) {
    const ws = state.t3Ws;
    state.t3Ws = null;
    ws.onclose = null;
    ws.close();
  }
  if (state.t3Stream) {
    state.t3Stream.getTracks().forEach((t) => t.stop());
    state.t3Stream = null;
  }
  const fin = $("#t3FinishSetBtn");
  if (fin) fin.disabled = true;
  $("#t3CamOverlay")?.classList.remove("is-hidden");
}

$("#t3CamToggle")?.addEventListener("click", () => startTab3Cam());
$("#t3FlipCamBtn")?.addEventListener("click", async () => {
  stopTab3Cam();
  state.t3FacingMode = state.t3FacingMode === "user" ? "environment" : "user";
  updateFlipLabel("#t3FlipCamBtn", state.t3FacingMode);
  await startTab3Cam();
});

$("#t3FinishSetBtn").addEventListener("click", () => {
  if (state.t3Ws?.readyState === WebSocket.OPEN) state.t3Ws.send(JSON.stringify({ type: "finish_set" }));
});

async function showSetSummary(summary) {
  const download = $("#t3DebugRepDownload");
  const summaryDownload = $("#t3SummaryDownload");
  summaryDownload.classList.toggle("is-hidden", download.disabled || download.classList.contains("is-hidden"));
  summaryDownload.onclick = download.onclick;
  $("#sumReps").textContent = String(summary.total_reps ?? 0);
  $("#sumPeaks").textContent = `${Number(summary.peak_left_deg ?? 0).toFixed(1)}° / ${Number(summary.peak_right_deg ?? 0).toFixed(1)}°`;
  $("#sumAsym").textContent = `${Number(summary.asymmetry_pct ?? 0).toFixed(1)}%`;
  $("#sumTempo").textContent = `${Number(summary.avg_sec_per_rep ?? 0).toFixed(1)}s · ${Number(summary.fatigue_pct ?? 0).toFixed(0)}%`;
  $("#setSummaryModal").showModal();

  if (window.Chart) {
    if (state.waveformChart) state.waveformChart.destroy();
    if (state.tempoChart) state.tempoChart.destroy();
    const hist = summary.waveform_history || [];
    state.waveformChart = new window.Chart($("#waveformChart"), {
      type: "line",
      data: {
        labels: hist.map((p) => Number(p.t).toFixed(1) + "s"),
        datasets: [
          { label: "Trái (°)", data: hist.map((p) => p.l_deg), borderColor: "#0284C7", tension: 0.25, pointRadius: 0 },
          { label: "Phải (°)", data: hist.map((p) => p.r_deg), borderColor: "#10B981", tension: 0.25, pointRadius: 0 }
        ]
      },
      options: { animation: false, responsive: true }
    });
    const durs = summary.per_rep_duration_s || [];
    state.tempoChart = new window.Chart($("#tempoChart"), {
      type: "bar",
      data: {
        labels: durs.map((_, i) => `Rep ${i + 1}`),
        datasets: [{ label: "Giây/nhịp", data: durs, backgroundColor: "#0284C7" }]
      },
      options: { animation: false, responsive: true }
    });
  }

  try {
    const res = await fetchWithTimeout("/api/tab3/set-summary", {
      method: "POST",
      headers: { "Content-Type": "application/json", ...authHeaders() },
      body: JSON.stringify({ profile_id: state.profileId, set_summary: summary, cobb_max_deg: state.cobbMaxDeg })
    }, 20000);
    if (res.status === 401) {
      $("#sumAdvisorText").textContent = "Phiên làm việc đã hết hạn. Vui lòng đăng nhập lại để lưu hiệp tập.";
      handleSessionExpired();
      return;
    }
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const saved = await res.json();
    state.hasCompletedScan = true;
    $("#sumAdvisorText").textContent = saved.advisor?.advisor_summary_vi || summary.advisor_payload?.advisor_summary_vi || "";
    await refreshProfile();
  } catch (err) {
    $("#sumAdvisorText").textContent = summary.advisor_payload?.advisor_summary_vi
      || (isAbortError(err)
        ? "Lưu hiệp tập quá thời gian chờ. Kiểm tra kết nối rồi thử lại."
        : "Chưa lưu được hiệp tập lên hồ sơ. Hãy kiểm tra kết nối máy chủ.");
  }
}

$("#btnCloseSetModal").addEventListener("click", () => $("#setSummaryModal").close());

$("#t3QaForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  if (IS_STATIC_PAGES) { $("#t3QaAnswer").textContent = STATIC_BACKEND_NOTE_VI; return; }
  const q = $("#t3QaInput").value.trim();
  if (!q) return;
  const submitBtn = e.currentTarget.querySelector('button[type="submit"]');
  const origLabel = submitBtn?.textContent || "";
  if (submitBtn) {
    submitBtn.disabled = true;
    submitBtn.textContent = "Đang tổng hợp...";
  }
  $("#t3QaAnswer").textContent = "Đang kiểm tra an toàn và tổng hợp câu trả lời...";
  try {
    const res = await fetchWithTimeout("/api/advisor/qa", {
      method: "POST",
      headers: { "Content-Type": "application/json", ...authHeaders() },
      body: JSON.stringify({ question: q, cobb_max_deg: state.cobbMaxDeg })
    }, 20000);
    let data = {};
    try { data = await res.json(); } catch (_) {}
    if (res.status === 401) {
      $("#t3QaAnswer").textContent = friendlyHttpError(res, data, "Phiên làm việc đã hết hạn.");
      handleSessionExpired();
      return;
    }
    if (!res.ok) {
      $("#t3QaAnswer").textContent = friendlyHttpError(res, data, `Không tổng hợp được câu trả lời (HTTP ${res.status}).`);
      return;
    }
    $("#t3QaAnswer").textContent = data.advisor?.advisor_summary_vi || data.query_safety?.guidance_vi || "";
  } catch (err) {
    $("#t3QaAnswer").textContent = isAbortError(err)
      ? "Hỏi đáp quá thời gian chờ. Vui lòng thử lại."
      : "Không kết nối được máy chủ để trả lời câu hỏi. Vui lòng thử lại.";
  } finally {
    if (submitBtn) {
      submitBtn.disabled = false;
      submitBtn.textContent = origLabel;
    }
  }
});

// ==================== AUTH, PDF & ESCAPE KEY ====================
function _clearLocalSession() {
  for (const key of ["pb_profile_id", "pb_email", "pb_session_token"]) localStorage.removeItem(key);
}

function _setAuthBusy(busy) {
  for (const id of ["#btnLoginSubmit", "#btnRegisterSubmit", "#btnLogout", "#btnDeleteProfile", "#btnFreshGuest"]) {
    const el = $(id);
    if (el) el.disabled = busy;
  }
}

let _deleteConfirmTimer = null;
let _deleteConfirmArmed = false;

function _resetDeleteConfirm() {
  _deleteConfirmArmed = false;
  if (_deleteConfirmTimer) {
    clearTimeout(_deleteConfirmTimer);
    _deleteConfirmTimer = null;
  }
  const delBtn = $("#btnDeleteProfile");
  if (delBtn) delBtn.textContent = "Xóa hồ sơ này";
}

if ($("#btnLogout")) $("#btnLogout").hidden = !state.email;

$("#btnRetrySession")?.addEventListener("click", () => {
  initSession();
});
$("#btnDismissStatus")?.addEventListener("click", clearInlineStatus);

$("#btnOpenAuth").addEventListener("click", () => {
  _resetDeleteConfirm();
  const logoutBtn = $("#btnLogout");
  if (logoutBtn) logoutBtn.hidden = !state.email;
  $("#authModal").showModal();
});

$("#btnFreshGuest").addEventListener("click", async () => {
  if (state.sessionToken && !IS_STATIC_PAGES) {
    _setAuthBusy(true);
    try {
      await fetchWithTimeout("/api/auth/logout", { method: "POST", headers: authHeaders() }, 8000);
    } catch (_) {}
  }
  _clearLocalSession();
  location.reload();
});

$("#btnLogout")?.addEventListener("click", async () => {
  if (IS_STATIC_PAGES) { $("#authFeedback").textContent = STATIC_BACKEND_NOTE_VI; return; }
  _setAuthBusy(true);
  $("#authFeedback").textContent = "Đang đăng xuất...";
  try {
    await fetchWithTimeout("/api/auth/logout", { method: "POST", headers: authHeaders() }, 15000);
    _clearLocalSession();
    location.reload();
  } catch (err) {
    $("#authFeedback").textContent = isAbortError(err)
      ? "Đăng xuất quá thời gian chờ. Vui lòng thử lại."
      : "Không kết nối được máy chủ để đăng xuất. Vui lòng thử lại.";
    _setAuthBusy(false);
  }
});

$("#btnDeleteProfile")?.addEventListener("click", async () => {
  if (IS_STATIC_PAGES) { $("#authFeedback").textContent = STATIC_BACKEND_NOTE_VI; return; }
  const delBtn = $("#btnDeleteProfile");
  if (!_deleteConfirmArmed) {
    _deleteConfirmArmed = true;
    delBtn.textContent = "Bấm lần nữa để xác nhận xóa vĩnh viễn";
    $("#authFeedback").textContent = "Thao tác này sẽ xóa toàn bộ dữ liệu hồ sơ hiện tại trên máy chủ.";
    _deleteConfirmTimer = setTimeout(_resetDeleteConfirm, 6000);
    return;
  }
  _resetDeleteConfirm();
  _setAuthBusy(true);
  $("#authFeedback").textContent = "Đang xóa hồ sơ...";
  try {
    const res = await fetchWithTimeout("/api/profile", { method: "DELETE", headers: authHeaders() }, 20000);
    if (res.status === 401) {
      _clearLocalSession();
      location.reload();
      return;
    }
    if (!res.ok) {
      let data = {};
      try { data = await res.json(); } catch (_) {}
      $("#authFeedback").textContent = friendlyHttpError(res, data, "Không xóa được hồ sơ. Vui lòng thử lại.");
      return;
    }
    _clearLocalSession();
    location.reload();
  } catch (err) {
    $("#authFeedback").textContent = isAbortError(err)
      ? "Xóa hồ sơ quá thời gian chờ. Vui lòng thử lại."
      : "Không kết nối được máy chủ để xóa hồ sơ. Vui lòng thử lại.";
  } finally {
    _setAuthBusy(false);
  }
});

$("#btnCloseAuthModal").addEventListener("click", () => {
  _resetDeleteConfirm();
  $("#authModal").close();
});

$("#authForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  if (IS_STATIC_PAGES) { $("#authFeedback").textContent = STATIC_BACKEND_NOTE_VI; return; }
  _setAuthBusy(true);
  $("#authFeedback").textContent = "Đang xử lý đăng ký...";
  const payload = {
    email: $("#authEmail").value,
    password: $("#authPassword").value,
  };
  if (!state.email && state.profileId) {
    payload.guest_profile_id = state.profileId;
  }
  try {
    const res = await fetchWithTimeout("/api/auth/register", {
      method: "POST",
      headers: { "Content-Type": "application/json", ...authHeaders() },
      body: JSON.stringify(payload)
    }, 20000);
    let data = {};
    try { data = await res.json(); } catch (_) {}
    if (!res.ok) {
      $("#authFeedback").textContent = friendlyHttpError(res, data, "Lỗi đăng ký.");
      return;
    }
    saveSession(data);
    $("#authFeedback").textContent = "Đã đăng ký & đồng bộ phiên hiện tại.";
    await refreshProfile();
  } catch (err) {
    $("#authFeedback").textContent = isAbortError(err)
      ? "Đăng ký quá thời gian chờ. Vui lòng thử lại."
      : "Không kết nối được máy chủ để đăng ký. Vui lòng thử lại.";
  } finally {
    _setAuthBusy(false);
  }
});

$("#btnLoginSubmit").addEventListener("click", async () => {
  if (IS_STATIC_PAGES) { $("#authFeedback").textContent = STATIC_BACKEND_NOTE_VI; return; }
  _setAuthBusy(true);
  $("#authFeedback").textContent = "Đang đăng nhập...";
  try {
    const res = await fetchWithTimeout("/api/auth/login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ email: $("#authEmail").value, password: $("#authPassword").value })
    }, 20000);
    let data = {};
    try { data = await res.json(); } catch (_) {}
    if (!res.ok) {
      $("#authFeedback").textContent = friendlyHttpError(res, data, "Sai thông tin đăng nhập.");
      return;
    }
    const switched = state.profileId !== data.profile_id;
    saveSession(data);
    if (switched) {
      location.reload();
      return;
    }
    $("#authFeedback").textContent = "Đăng nhập thành công.";
    await refreshProfile();
  } catch (err) {
    $("#authFeedback").textContent = isAbortError(err)
      ? "Đăng nhập quá thời gian chờ. Vui lòng thử lại."
      : "Không kết nối được máy chủ để đăng nhập. Vui lòng thử lại.";
  } finally {
    _setAuthBusy(false);
  }
});

$("#btnExportPdf").addEventListener("click", downloadProfilePdf);

document.addEventListener("keydown", (e) => {
  if (e.key !== "Escape") return;
  if ($("#wsMenuDropdown").classList.contains("is-hidden")) return;
  closeWsMenu();
  $("#btnWsMenuToggle").focus();
});

const isDebugMode = new URLSearchParams(window.location.search).get("debug") === "1";
if (isDebugMode) {
  $$(".dev-only-evidence").forEach((elNode) => elNode.classList.remove("is-hidden"));
}

renderArticleGrid();
initHeroSpineTrigger();
initPortalContent();
initSession();

// Portal-only progressive enhancement. Leave content visible without observer support.
function revealPortalSections() {
  const portal = document.getElementById("portalView");
  if (!portal || !window.IntersectionObserver || !window.matchMedia) return;
  const motion = window.matchMedia("(prefers-reduced-motion: reduce)");
  if (motion.matches) return;
  const sections = portal.querySelectorAll("#community, #secNews, #secFaq, #secDemo, .spinal-node");
  const observer = new IntersectionObserver(entries => {
    for (const entry of entries) {
      if (!entry.isIntersecting) continue;
      entry.target.classList.add("is-visible");
      observer.unobserve(entry.target);
    }
  }, {threshold: 0.08});
  motion.addEventListener("change", () => {
    observer.disconnect();
    sections.forEach(section => section.classList.remove("reveal-ready", "is-visible"));
  }, {once: true});
  for (const section of sections) {
    observer.observe(section);
    section.classList.add("reveal-ready");
  }
}
revealPortalSections();

// Keep the HUD reachable on keyboard navigation and stationary during screening.

function initPortalHud() {
  const bar = $(".topbar");
  const portal = $("#portalView");
  if (!bar || !portal || !window.matchMedia || !window.IntersectionObserver) return;
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)");
  let anchor = window.scrollY;
  bar.classList.toggle("past-hero", anchor > 110);
  const show = () => bar.classList.remove("hud-away");
  window.addEventListener("scroll", () => {
    const y = window.scrollY;
    bar.classList.toggle("past-hero", y > 110);
    if (y < 130 || reduce.matches || portal.classList.contains("is-hidden")) show();
    else if (Math.abs(y - anchor) < 24) return;
    else bar.classList.toggle("hud-away", y > anchor);
    anchor = y;
  }, {passive:true});
  bar.addEventListener("focusin", show);
  reduce.addEventListener("change", show);
  document.addEventListener("pointermove", event => { if (event.clientY < 36 && bar.classList.contains("hud-away")) show(); }, {passive:true});
  const links = Array.from(document.querySelectorAll("#portalNav a[href^='#']"));
  const indicator = $("#navHairlineIndicator");
  const moveIndicator = (target) => {
    if (!indicator) return;
    if (!target || !target.offsetWidth) {
      indicator.style.opacity = "0";
      return;
    }
    indicator.style.width = `${target.offsetWidth}px`;
    indicator.style.transform = `translateX(${target.offsetLeft}px)`;
    indicator.style.opacity = "1";
  };
  const syncActiveIndicator = () => {
    const current = links.find(item => item.getAttribute("aria-current") === "location");
    moveIndicator(current || null);
  };
  const active = new IntersectionObserver(entries => {
    for (const entry of entries) {
      const link = links.find(item => item.hash === "#" + entry.target.id);
      if (entry.isIntersecting) link?.setAttribute("aria-current", "location");
      else link?.removeAttribute("aria-current");
    }
    syncActiveIndicator();
  }, {rootMargin:"-25% 0px -60% 0px"});
  // Only in-page sections participate in scroll tracking. Dialog routes use hashes too.
  for (const link of links) {
    const section = document.getElementById(link.hash.slice(1));
    if (section && portal.contains(section) && !section.closest("dialog")) active.observe(section);
    link.addEventListener("pointerenter", () => moveIndicator(link));
    link.addEventListener("focus", () => moveIndicator(link));
  }
  $("#portalNav")?.addEventListener("pointerleave", syncActiveIndicator);
  $("#portalNav")?.addEventListener("focusout", () => requestAnimationFrame(syncActiveIndicator));
  window.addEventListener("resize", syncActiveIndicator, { passive: true });
  document.fonts?.ready?.then(syncActiveIndicator);

  // Static section-adaptive topHUD surface via IntersectionObserver (0 scroll layout thrash).
  const surfaceSections = Array.from(document.querySelectorAll("#portalView > [data-hud-surface]"));
  const applySurface = (surface) => {
    if (portal.classList.contains("is-hidden")) {
      bar.classList.remove("on-dark");
      delete bar.dataset.hudSurface;
      return;
    }
    const next = surface || "daylight";
    bar.dataset.hudSurface = next;
    bar.classList.toggle("on-dark", next === "obsidian");
  };
  const syncInitialSurface = () => {
    if (portal.classList.contains("is-hidden")) {
      applySurface(null);
      return;
    }
    const barRect = bar.getBoundingClientRect();
    const probeY = Math.min(window.innerHeight * 0.35, barRect.bottom + 42);
    let activeSurface = "daylight";
    for (const sec of surfaceSections) {
      const r = sec.getBoundingClientRect();
      if (r.top <= probeY && r.bottom >= probeY) {
        activeSurface = sec.dataset.hudSurface || "daylight";
        break;
      }
    }
    applySurface(activeSurface);
  };
  if ("IntersectionObserver" in window && surfaceSections.length) {
    const surfaceIo = new IntersectionObserver((entries) => {
      if (portal.classList.contains("is-hidden")) {
        applySurface(null);
        return;
      }
      const visible = entries.filter((e) => e.isIntersecting);
      if (!visible.length) return;
      visible.sort((a, b) => b.intersectionRatio - a.intersectionRatio);
      applySurface(visible[0].target.dataset.hudSurface || "daylight");
    }, { rootMargin: "-14% 0px -78% 0px", threshold: 0 });
    surfaceSections.forEach((sec) => surfaceIo.observe(sec));
  }
  window.addEventListener("resize", syncInitialSurface, { passive: true });
  syncInitialSurface();
}
initPortalHud();

function initChapterRailAndSpotlight() {
  const portal = $("#portalView");
  const rail = $("#chapterRail");
  const progress = $("#chapterRailProgress");
  if (!portal || !rail) return;

  const buttons = Array.from(rail.querySelectorAll("button[data-snap-target]"));
  const sections = buttons.map(btn => document.getElementById(btn.dataset.snapTarget)).filter(Boolean);
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)");

  const setActive = (idx) => {
    buttons.forEach((btn, i) => btn.setAttribute("aria-current", i === idx ? "true" : "false"));
    if (progress && sections.length > 1) {
      progress.style.transform = `scaleY(${Math.max(0, Math.min(1, idx / (sections.length - 1)))})`;
    }
    const target = sections[idx];
    rail.classList.toggle("on-dark", Boolean(target && (target.id === "academy" || target.id === "secExplore")));
  };

  buttons.forEach((btn, idx) => {
    btn.addEventListener("click", () => {
      const target = sections[idx];
      if (!target) return;
      if (idx === 0) {
        window.scrollTo({ top: 0, behavior: reduce.matches ? "auto" : "smooth" });
      } else {
        target.scrollIntoView({ behavior: reduce.matches ? "auto" : "smooth", block: "start" });
      }
      setActive(idx);
    });
  });

  if ("IntersectionObserver" in window) {
    const io = new IntersectionObserver((entries) => {
      let bestIdx = -1;
      let bestRatio = 0;
      for (const entry of entries) {
        if (entry.isIntersecting) {
          entry.target.classList.add("chapter-in");
          if (entry.intersectionRatio > bestRatio) {
            bestRatio = entry.intersectionRatio;
            bestIdx = sections.indexOf(entry.target);
          }
        }
      }
      if (bestIdx >= 0) setActive(bestIdx);
    }, { threshold: [0.35, 0.55, 0.75] });
    sections.forEach(sec => io.observe(sec));
  }
  setActive(0);
}
initChapterRailAndSpotlight();

function initCommunityTabs() {
  const tabArticles = $("#tabBtnArticles");
  const tabNews = $("#tabBtnNews");
  const panelArticles = $("#panelArticles");
  const panelNews = $("#panelNews");
  if (!tabArticles || !tabNews || !panelArticles || !panelNews) return;

  const activate = (which) => {
    const isNews = which === "news";
    tabArticles.setAttribute("aria-selected", String(!isNews));
    tabNews.setAttribute("aria-selected", String(isNews));
    panelArticles.hidden = isNews;
    panelNews.hidden = !isNews;
  };
  tabArticles.addEventListener("click", () => activate("articles"));
  tabNews.addEventListener("click", () => activate("news"));
}
initCommunityTabs();

function initDemoDeckTabs() {
  const secDemo = $("#secDemo");
  const video = $("#selfcheckVideo");
  const poseLbl = $("#lblSelfcheckPose");
  const stepBtns = $$("#secDemo .selfcheck-step");
  const dotBtns = $$("#secDemo .selfcheck-dot");
  if (!secDemo && !video) return;

  const TARGETS = [0.6, 5.2, 8.6, 12.5];
  const LABELS = ["Chính diện", "Sau lưng", "Nghiêng", "Cúi 90°"];
  const SPEED = 1.65;
  const WRAP_END = 15.94;
  const reducedMotion = window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches ?? false;

  let activeStep = 0;
  let rafId = 0;
  let animToken = 0;
  let pendingStep = null;

  const cancelAnim = () => {
    animToken += 1;
    if (rafId) {
      cancelAnimationFrame(rafId);
      rafId = 0;
    }
  };

  const setActiveUi = (idx) => {
    activeStep = idx;
    stepBtns.forEach((btn, i) => {
      if (i === idx) btn.setAttribute("aria-current", "step");
      else btn.removeAttribute("aria-current");
    });
    dotBtns.forEach((dot, i) => {
      dot.setAttribute("aria-selected", String(i === idx));
    });
    if (poseLbl && LABELS[idx]) poseLbl.textContent = LABELS[idx];
  };

  const clampPose = (t) => {
    if (!video) return;
    try {
      video.pause();
      video.currentTime = t;
    } catch (_) {
      // Ignore before metadata ready
    }
  };

  const animateToStep = (targetIdx) => {
    const idx = Math.max(0, Math.min(TARGETS.length - 1, Number(targetIdx)));
    const target = TARGETS[idx];
    cancelAnim();
    setActiveUi(idx);
    if (!video) return;

    if (reducedMotion) {
      pendingStep = null;
      clampPose(target);
      return;
    }

    if (video.readyState < 1) {
      pendingStep = idx;
      video.load();
      return;
    }

    pendingStep = null;
    const curStart = Number.isFinite(video.currentTime) ? video.currentTime : TARGETS[0];
    if (Math.abs(target - curStart) < 0.08) {
      clampPose(target);
      return;
    }

    const token = animToken;

    // Wrap-forward naturally from Cúi 90° -> Chính diện (unroll + turn back through 15.96s -> 0.6s)
    if (curStart >= 11.0 && idx === 0) {
      let wrapped = false;
      video.playbackRate = SPEED;
      const p = video.play();
      if (p && typeof p.catch === "function") p.catch(() => {});
      const tickWrap = () => {
        if (token !== animToken) return;
        const ct = video.currentTime;
        if (!wrapped && (ct >= WRAP_END || video.ended)) {
          wrapped = true;
          try {
            video.currentTime = 0.0;
          } catch (_) {
            clampPose(target);
            return;
          }
          const p2 = video.play();
          if (p2 && typeof p2.catch === "function") p2.catch(() => {});
        } else if (wrapped && ct >= target - 0.03) {
          clampPose(target);
          return;
        }
        rafId = requestAnimationFrame(tickWrap);
      };
      rafId = requestAnimationFrame(tickWrap);
      return;
    }

    // Smooth forward playback to target posture
    if (target > curStart) {
      video.playbackRate = SPEED;
      const p = video.play();
      if (p && typeof p.catch === "function") p.catch(() => {});
      const tickFwd = () => {
        if (token !== animToken) return;
        if (video.currentTime >= target - 0.03 || video.ended) {
          clampPose(target);
          return;
        }
        rafId = requestAnimationFrame(tickFwd);
      };
      rafId = requestAnimationFrame(tickFwd);
      return;
    }

    // Smooth reverse scrub (quay lui) using rAF & keyframe-dense video
    video.pause();
    let virtTime = curStart;
    let lastTs = performance.now();
    const tickRev = (now) => {
      if (token !== animToken) return;
      const dt = Math.min(0.05, Math.max(0.0, (now - lastTs) / 1000));
      lastTs = now;
      virtTime = Math.max(target, virtTime - dt * SPEED);
      if (virtTime <= target + 0.03) {
        clampPose(target);
        return;
      }
      if (!video.seeking) {
        try {
          video.currentTime = virtTime;
        } catch (_) {
          clampPose(target);
          return;
        }
      }
      rafId = requestAnimationFrame(tickRev);
    };
    rafId = requestAnimationFrame(tickRev);
  };

  setActiveUi(0);

  if (video) {
    const onMeta = () => {
      if (pendingStep !== null) {
        const nextIdx = pendingStep;
        pendingStep = null;
        animateToStep(nextIdx);
      } else if (animToken === 0) {
        clampPose(TARGETS[activeStep]);
      }
    };
    if (video.readyState >= 1) onMeta();
    else video.addEventListener("loadedmetadata", onMeta, { once: true });
  }

  stepBtns.forEach((btn) => {
    btn.addEventListener("click", () => animateToStep(Number(btn.dataset.step ?? 0)));
  });
  dotBtns.forEach((dot) => {
    dot.addEventListener("click", () => animateToStep(Number(dot.dataset.step ?? 0)));
  });
}
initDemoDeckTabs();

function initPortalMobileMenu() {
  const trigger = $("#btnPortalMenuMobile");
  const menu = $("#portalMobileMenu");
  const closeBtn = $("#btnClosePortalMobileMenu");
  const startBtn = $("#btnMobileStartScreening");
  if (!trigger || !menu) return;

  const isOpen = () => menu.dataset.open === "true";
  const openMenu = () => {
    menu.inert = false;
    menu.setAttribute("aria-hidden", "false");
    trigger.setAttribute("aria-expanded", "true");
    requestAnimationFrame(() => {
      menu.dataset.open = "true";
      closeBtn?.focus({ preventScroll: true });
    });
  };
  const closeMenu = ({ restoreFocus = true } = {}) => {
    if (!isOpen()) return;
    menu.dataset.open = "false";
    menu.setAttribute("aria-hidden", "true");
    menu.inert = true;
    trigger.setAttribute("aria-expanded", "false");
    if (restoreFocus && !document.querySelector("dialog[open]") && !isWorkspaceVisible()) {
      trigger.focus({ preventScroll: true });
    }
  };

  trigger.addEventListener("click", () => (isOpen() ? closeMenu() : openMenu()));
  closeBtn?.addEventListener("click", () => closeMenu());
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && isOpen()) {
      e.preventDefault();
      closeMenu({ restoreFocus: true });
    }
  });
  startBtn?.addEventListener("click", () => {
    closeMenu({ restoreFocus: false });
    openPreScreen();
  });
  menu.querySelectorAll("a[href^='#']").forEach((link) => {
    link.addEventListener("click", () => closeMenu({ restoreFocus: false }));
  });
}
initPortalMobileMenu();

// A fragment navigation can move focus before showModal records its opener.
for (const [hash, dialog] of [["#training", $("#training")], ["#research", $("#researchDialog")]]) {
  let opener;
  $$('a[href="' + hash + '"]').forEach(link => {
    link.addEventListener("click", event => {
      if (!event.ctrlKey && !event.metaKey && !event.shiftKey && !event.altKey) {
        opener = link.closest("#portalMobileMenu") ? $("#btnPortalMenuMobile") : link;
      }
    });
  });
  dialog.addEventListener("close", () => {
    if (!isWorkspaceVisible() && !document.querySelector("dialog[open]")) {
      opener?.focus({ preventScroll: true });
    }
    opener = null;
  });
}

function routeResearch() {
  const dlg = $("#researchDialog");
  if (!dlg) return;
  if (location.hash === "#research") {
    if (isWorkspaceVisible()) openPortal();
    if (!dlg.open) dlg.showModal();
    dlg.scrollTop = 0;
  } else if (dlg.open) {
    dlg.close();
  }
}
$("#researchBack")?.addEventListener("click", () => {
  history.replaceState(null, "", location.pathname + location.search);
  routeResearch();
});
$("#researchDialog")?.addEventListener("cancel", (e) => {
  e.preventDefault();
  history.replaceState(null, "", location.pathname + location.search);
  routeResearch();
});
window.addEventListener("hashchange", routeResearch);
routeResearch();

function routeTraining() {
  const room = $("#training");
  if (!room || !academyLoaded) return;
  const match = /^#training(?:\/(gym|core|balance|breath)(?:\/(\d+))?)?$/.exec(location.hash);
  const legacy = { "#breathGuide":"breath", "#movement":"balance" }[location.hash];
  if (!match && !legacy) {
    if (room.open) {
      if ($("#breathingRoom").open) $("#roomExit").click();
      pauseBreathing();
      $("#trainingVideo").pause();
      room.close();
    }
    return;
  }
  if (isWorkspaceVisible()) openPortal();
  if (!room.open) room.showModal();
  chooseTraining(legacy || match[1] || "balance", Number(match?.[2]));
}

let chooseTraining = () => {};
function initTraining(moves, {mountPlate, catalog, describe}) {
  const atlas = $("#trainingAtlas");
  const showFigure = mountPlate(atlas, true);
  const room = $("#training"), video = $("#trainingVideo"), image = $("#trainingImage");
  const demo = $("#trainingDemo"), choices = $("#trainingChoices");
  const groups = {
    balance: [2, 1, 3, 4, 5, 6],
    core: [14, 13, 7, 8, 9, 11, 12, 15],
    gym: [16, 17, 18, 19, 20, 21, 22],
    breath: [],
  };
  const lessons = {
    balance: {
      title: "Mục đích & nguyên lý đối xứng (Tập phục hồi)",
      body: "Cân bằng lực hai bên vai, hông và chân qua biên độ chậm có kiểm soát. Ưu tiên chất lượng chuyển động hơn số lần lặp; tuyệt đối tránh vặn xoắn cột sống sâu.",
    },
    core: {
      title: "Mục đích & bảo vệ trục (Cơ lõi)",
      body: "Cơ lõi khỏe giữ cho vùng thắt lưng ổn định như một đai đỡ tự nhiên khi tay chân di chuyển. Luôn giữ ngực mở, thở đều và không để võng lưng dưới.",
    },
    gym: {
      title: "Mục đích & áo giáp cơ bên ngoài (Gym · tạ đơn nhẹ 5 kg)",
      body: "Dùng tạ đơn nhẹ độc lập hai tay (gợi ý 2–5 kg, minh họa 5 kg) kết hợp hít đất để củng cố cơ ngực, lưng trên, vai, mông và đùi sau bao bọc cột sống 360°. Luôn giữ lưng trung lập và biên độ hai bên bằng nhau; nếu góc Cobb ước lượng từ 20° trở lên, hỏi chuyên viên trước khi tăng tải.",
    },
  };
  const labels = {
    1: "Dang tay",
    2: "Tay V–W",
    3: "Chống đẩy cao",
    4: "Dang chân",
    5: "Chùng chân",
    6: "Squat",
  };
  const buttons = [...room.querySelectorAll("[data-style]")];
  let current, group;
  function still() {
    video.pause();
    video.hidden = true;
    image.hidden = false;
    demo.textContent = "Xem riêng video";
    if (video.hasAttribute("src")) {
      video.removeAttribute("src");
      video.load();
    }
    $("#trainingArt").hidden = true;
    atlas.hidden = false;
  }
  function pick(id) {
    current = moves.find(m => m.id === id) || {id, title:catalog[id][0], alt_vi:catalog[id][0]};
    current = {...current, media_url: `/assets/atlas_m9/m${id}-0.webm?v=20261222_m96`};
    demo.hidden = group === "core";
    $("#coreSequence").hidden = group !== "core";
    $("#trainingCoach").hidden = group !== "balance";
    describe(id, group);
    still();
    for (const button of choices.children) button.setAttribute("aria-pressed", String(+button.value === id));
    showFigure(id);
    image.src = atlas.querySelector(".atlas-poster").src;
    if (atlas.dataset.renderer === "core60v4" || atlas.dataset.renderer === "rehab60v1" || atlas.dataset.renderer === "gym60v1") current.media_url = image.src.replace(/\.webp$/, ".mp4");
    image.alt = current.alt_vi;
    video.setAttribute("aria-label", current.alt_vi);
    $("#trainingName").textContent = current.title;
    $("#trainingFocus").textContent = group === "core" ? "Cơ lõi · Giữ trục thân" :
      group === "gym" ? "Gym · Tạ đơn nhẹ 5 kg & sức mạnh cân đối" : "Tập phục hồi · Đối xứng hai bên";
    $("#trainingHint").textContent = current.focus || "";
    const lesson = lessons[group] || lessons.balance;
    const lt = $("#trainingLessonTitle"), lb = $("#trainingLessonBody");
    if (lt) lt.textContent = lesson.title;
    if (lb) lb.textContent = lesson.body;
  }
  chooseTraining = (key, id) => {
    pauseBreathing();
    still();
    group = key;
    const breathing = key === "breath";
    room.dataset.group = key;
    for (const b of buttons) {
      const selected = key === b.dataset.style;
      b.tabIndex = selected ? 0 : -1;
      b.setAttribute("aria-selected",String(selected));
      b.setAttribute("aria-pressed",String(selected));
    }
    $("#breathGuide").hidden = !breathing;
    $("#trainingExercise").hidden = breathing;
    choices.replaceChildren();
    for (const id of groups[key]) {
      const button = el("button",null,labels[id] || catalog[id][0]);
      button.value = id;
      button.onclick = () => pick(id);
      choices.append(button);
    }
    if (!breathing) pick(groups[key].includes(id) ? id : groups[key][0]);
    room.scrollTop = 0;
  };
  room.querySelector(".training-options").onkeydown = e => {
    const i = buttons.indexOf(e.target);
    const next = {ArrowLeft:i+3,ArrowUp:i+3,ArrowRight:i+1,ArrowDown:i+1,Home:0,End:3}[e.key];
    if (i < 0 || next === undefined) return;
    e.preventDefault();
    buttons[next % 4].focus();
    buttons[next % 4].click();
  };
  buttons.forEach(b => b.onclick = () => {
    if (group === b.dataset.style) return;
    history.replaceState(null,"","#training/"+b.dataset.style);
    chooseTraining(b.dataset.style);
  });
  demo.onclick = () => {
    if (!video.hidden) return still();
    // Pages already rewrites each URL relative to the project subdirectory.
    if (!video.hasAttribute("src")) video.src = current.media_url;
    const selected = current;
    video.play().catch(err => {
      if (err.name === "AbortError" || current !== selected) return;
      still();
      demo.textContent = "Thử phát lại";
    });
  };
  video.onplaying = () => {
    if (!room.open || group === "breath" || document.hidden) return still();
    image.hidden = true;
    atlas.hidden = true;
    $("#trainingArt").hidden = false;
    video.hidden = false;
    demo.textContent = "Về các góc nhìn";
  };
  video.onpause = () => { if (!video.hidden) still(); };
  document.addEventListener("visibilitychange",()=>{if(document.hidden) video.pause();});
  window.addEventListener("pagehide",()=>video.pause());
  function leave() {
    history.replaceState(null,"",location.pathname+location.search);
    routeTraining();
  }
  room.addEventListener("cancel",e=>{ e.preventDefault(); leave(); });
  $("#trainingBack").onclick = leave;
  room.querySelector(".all-moves").onclick = e => { studioOpener = e.currentTarget; };
  $("#trainingCoach").onclick = () => {
    if (group !== "balance" || !groups.balance.includes(current?.id)) return;
    leave();
    setTab3Step("setup");
    $("#t3ExerciseSelect").value = String(current.id);
    syncTab3Config();
    openWorkspace("tab3");
  };
  window.addEventListener("hashchange",routeTraining);
}
