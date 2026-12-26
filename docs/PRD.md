# Product Requirements Document (PRD) — PoseBalance

**Phase 5 · Học viện** — Người học có thể xem dấu hiệu sớm, tự điều khiển nhịp thở 4–2–6 và chọn một trong sáu bài ở Tab 3. Mở bài không tự bật camera. Phạm vi solo n = 1, Branch 5C OPEN.


## Benchmark status (2026-12-12)

*[Lịch sử — Snapshot Baseline v1 (2026-12-12..14); runtime hiện hành đã chuyển sang cấu hình đóng băng: Chặng 1 `Phase 8-Tab1` `A2` (`models/tab1_gait_a2_p8_v1.onnx`, `1` ORT thread, `TEST_SET AUROC = 0.8340`, ngưỡng `0.7740661849134934`), Chặng 2 `HRNet-W18 FP32` (`models/tab2_xray_68lm.onnx`, `4` ORT threads, `allow_spinning=0`), và Chặng 3 `FT-1` 2-session ONNX (`1` ORT thread mỗi session, `pad_mode="edge"`, `WebExerciseCoach` mặc định) — xem Mục 6 bên dưới và [Experiments and Metrics](EXPERIMENTS_AND_METRICS.md).]* Tab 1 dynamic gait scoring has sequence-level benchmark and stored-pose laptop evidence. Tab 2 uses the accepted HRNet-W18 FP32 model. Gate C is closed under the static-image latency budget (`p95 <= 1,000 ms`). Tab 3 calibration improved on the subject-held-out LOSO benchmark, with Cross-View acceptance still open (`BASELINE_FROZEN` as Baseline v1). On 2026-12-14, the team authorized Web-App-First Phase 5 execution on Baseline v1 (Tab 3 Web UI runs NB4 ONNX by default with a technical `Raw 2D / Calibrated` toggle and `"Baseline v1 · Cross-View đang tối ưu"` badge) before returning to the Finetune v2 Backlog. The camera-guided workflows are screening and coaching features. Deployment timing and volunteer technical validation remain Phase 5 deliverables. See [Experiments and Metrics](EXPERIMENTS_AND_METRICS.md).

## 1. Product Vision & Target Users

**PoseBalance** is a unified, CPU-friendly Web Platform (`ONNX Runtime` + laptop-verified pose extractor from `Gate B` with Two-Pass vision & Selective Prediction quality gating) built around **Spinal Health & Movement Biomechanics in Young Adults**. It connects non-invasive webcam/photo posture & gait screening (Tab 1), privacy-aware X-ray Cobb & convexity analysis (Tab 2), and cross-view 2D-to-3D-calibrated rehabilitation exercise coaching grounded in **`REHAB24-6`** with offline-rendered `480×480` `.webm` 3D Anatomy Motion Loops & a 3-column Smart Mirror UI (Tab 1 & Tab 3), unified via a local `SpineProfile`, Tab 1 ↔ Tab 2 reconciliation card, deterministic Vietnamese PDF report, and asynchronous AI advisor.

### User Personas
- **Young Adult Self-Screener:** Student or desk worker experiencing uneven shoulders, forward head posture, or mild back fatigue seeking structured home self-checks before visiting an orthopedist.
- **Pre-Clinic / Follow-Up X-Ray Uploader:** User holding a spinal radiograph (`AP view`) seeking objective Cobb estimates and convexity orientation without exposing private details online.
- **Home Exercise Practitioner:** User performing verified symmetrical physical-therapy exercises from `REHAB24-6` (`Arm V-W`, `Arm Abduction`, `Squats`, `Leg Lunge`, `Leg Abduction`, `Elevated Push-ups`) with real-time error feedback.

---

## 2. User Research Insights (Vietnamese Online Community Survey)

1. **Eye-Balling Rear-View Photos:** Users upload back photos and rely on visual guesses instead of quantitative torso-normalized ratios (`SHD_norm`, `PHD_norm`, `Trunk Tilt`).
2. **Medical PII Leakage:** Users post raw X-ray images showing patient names, birth years, medical record IDs, and hospitals.
3. **Misusing Chest Radiographs (`CHEST` X-Ray):** Users upload routine chest radiographs missing lumbar vertebrae (`L1–L5`) despite incomplete spinal coverage.
4. **Left/Right Anatomical Convexity Confusion:** Standard `AP` radiographs mirror the `L` marker relative to the viewer, confusing **`Lồi Trái`** vs **`Lồi Phải`**.
5. **Unverified Word-of-Mouth Exercises:** Users attempt deep `Yoga` spinal twists or unsafe asymmetric stretches without specialist guidance or screening context.

---

## 3. Functional Requirements

### 3.1. Tab 1 — Posture Guidance, Static Photo Check & Gait Risk Screening (`Scoliosis1K-Pose`)

| ID | Requirement | Rule Type | Acceptance Criteria |
| :--- | :--- | :--- | :--- |
| `FR-T1-01` | **Static Standing Photo Upload Mode:** Accept front/rear standing smartphone photos. | Rule-Based Geometry | Runs `QualityGate(domain="static_photo")` first (person check, upright alignment bounds, whole-body visibility, blur/luma thresholds provisional); computes `SHD_norm`, `PHD_norm`, and `Trunk Tilt` in normalized ratios/degrees (`never cm` or `mm`) with alignment overlays. |
| `FR-T1-02` | **5-Step Webcam Routine (Step 1 — Frontal Standing):** Hold frontal pose for 3s. | Rule-Based Geometry | Captures only above keypoint confidence threshold; ignores head tilt to prevent righting-reflex artifacts. |
| `FR-T1-07` | **Step 2 — Rear Standing (180°):** Measure rear shoulder/hip balance and trunk tilt. | Rule-Based Geometry | Hold the rear stance for 3s. Report the median and IQR per applicable metric. |
| `FR-T1-03` | **Step 3 — Sagittal Standing (`90°` Side Profile):** Side profile hold for 3s. | Rule-Based Geometry | Uses `COCO-17` `left_ear`/`right_ear` (`id 3/4`) and shoulder landmarks to measure **Craniovertebral Angle** (`Ear–Shoulder` vs horizontal) for forward-head awareness. |
| `FR-T1-04` | **Step 4 — `90° Side Forward Bend`:** Bend forward turned `90°` sideways. | Rule-Based Geometry | Prevents rear-view **self-occlusion**; measures `Shoulder–Hip–Knee` flexion within 70°–115° while the user bends comfortably. Rear standing adds a separate view. |
| `FR-T1-05` | **Step 5 — Dynamic Gait Screening:** Classify natural gait sequence (`Scoliosis1K-Pose`). | Deep Learning (`Gate A`) | Accepts live short webcam walking OR uploaded `5–10s` walking clip (`0°/180°` views); executes Pass 2 scoring + Selective Prediction quality check (`accepted=False` forces `ABSTAINED` re-record prompt in `src/tab1_gait/gait_inference.py:69-70`, `web/static/app.js:2205-2215,2276-2279,2949-2951`, and `src/advisor/pdf_report.py:76-80`); UI/PDF surface **2-level binary `Positive-vs-Rest` signal** (`"Tín hiệu cần kiểm tra"` vs `"Chưa ghi nhận tín hiệu bất thường rõ"`, zero `"nguy cơ cao"`, **no individual percentage `%` shown**) using `Phase 8-Tab1` `A2` (`models/tab1_gait_a2_p8_v1.onnx`, `T = 1.0`, `TEST_SET AUROC = 0.8340` replacing historical single-seed `0.8134`) with refit-`VAL`-locked `Spec >= 90%` threshold **`0.7740661849134934`** (SHA-256 bound; `Sens ~ 0.5227` — misses roughly half of positive sequences, disclosed in scan summary UI `web/static/app.js:2186,2282-2291` and PDF `src/advisor/pdf_report.py:100-103`; `0.365628` retained strictly as SHA-bound legacy fallback for `models/tab1_gait.onnx`) plus illustrative assumed-prevalence PPV (`2%–10%`) with real prevalence marked `UNVERIFIED`; internal 3-class probabilities logged for JSON compatibility; explicitly non-diagnostic. |
| `FR-T1-06` | **Optional Post-Week-1 Pilot (`Gate D`):** Monocular back-asymmetry proxy (`Depth Anything V2` specs `UNVERIFIED`, excluded from 7-day sprint). | Pretrained ONNX Pilot | Deferred strictly until core 3 tabs pass ONNX/CPU gates; requires a written **preregistration file** before volunteer data collection locking hypothesis, `ICC >= 0.75` (`95% CI`), inclinometer Bland–Altman + 3-level `Spearman` dose-response, and stop/kill-switch on `n ~ 10–15` with calibration pads; drops cleanly if failed. |

### 3.2. Tab 2 — Privacy-Aware Spinal X-Ray Cobb & Convexity Reader (`AASCE`)

| ID | Requirement | Rule Type | Acceptance Criteria |
| :--- | :--- | :--- | :--- |
| `FR-T2-01` | **Auto-PII Redaction:** Mask text metadata on image borders prior to display/saving. | Rule-Based OpenCV (Non-DL #4) | Uses deterministic OpenCV Morphological Top-Hat + Connected Components on outer border strips (`< 5 ms`) plus manual brush fallback without introducing a 4th deep learning model; verified on synthetic margin text headers. |
| `FR-T2-02` | **Film Scope Gatekeeper (`CHEST` Warning & Confidence-Gated Regional Tilt):** Enforce strict 3-state `film_scope_status` enum across detected `T1–L5` vertebrae. | Rule-Based Gate | Emits `FULL_SPINE_OK` (`>= 12` valid lumbar-reaching vertebrae), `PARTIAL_REGIONAL_ONLY` (`6..11` consecutive vertebrae `conf >= 0.70` -> displays local reference tilt with banner, NEVER forwarded to Tab 3), or `CHEST_INCOMPLETE` (`< 6` vertebrae or missing thoracic/lumbar chain -> triggers `QualityGate` `"Hãy chụp lại phim toàn trục cột sống"`). |
| `FR-T2-03` | **Primary Direct Upload & Phone-Captured Simulation (`CLAHE`):** Mitigate monitor glare/tilt/noise on secondary uploads. | `CLAHE` + Augmented DL | Treats direct digital radiograph upload as primary input; applies `CLAHE` + Selective Prediction quality rejection (`"Hãy chụp lại"`) on phone-captured scans and states phone-recapture performance is a **technical simulation**, NOT clinically validated. |
| `FR-T2-04` | **68-Landmark Localization & Clinical Cobb Formula:** Predict `68` corners (`17` vertebrae) via `Gate C` winner (`HRNet-W18` or `RTMPose-s/m`); compute Cobb algebraically. | Deep Learning + Clinical Formula | Computes unsigned PT, MT, TL/L angles from landmark endplates cleanly (never direct black-box Cobb regression). |
| `FR-T2-05` | **Anatomical Left/Right Convexity Output:** Derive signed apex shift vs `CSVL` under AP `L`-marker convention. | Radiological Convention | Outputs **`Lồi Trái`** or **`Lồi Phải`** + arrow overlay on radiograph. |

### 3.3. Tab 3 — AI-Coach-Medical (`REHAB24-6` Calibration & Exercise Supervision)

| ID | Requirement | Rule Type | Acceptance Criteria |
| :--- | :--- | :--- | :--- |
| `FR-T3-01` | **Causal 2D-to-3D Joint Angle Calibration (`REHAB24-6`):** Learn temporal residual over analytical 2D joint angles toward `3D MoCap` references. | Causal Temporal DL (No Transformer) | Predicts **2D-observable joint angles only** (never axial rotation) via compact `Residual MLP / 1D-CNN / TCN / small GRU`. |
| `FR-T3-02` | **Supervised `REHAB24-6` Symmetrical Exercises:** Guide and count reps on exercises backed by physiotherapist ground-truth labels (`1,072` reps, `10` subjects). | Rule-Based Geometry + Calibrated Angles | Supports all 6 `REHAB24-6` exercises (`Arm V-W`, `Arm Abduction`, `Squats`, `Leg Lunge`, `Leg Abduction`, `Elevated Push-ups`), featuring the 4 zero-equipment standing exercises (`Arm V-W`, `Arm Abduction`, `Squats`, `Leg Lunge`) as flagship webcam demos; verifies form thresholds and increments valid rep counter cleanly. |
| `FR-T3-03` | **Real-Time Smart Mirror 3-Column UI (`3D .webm` + `Live Tracking` + `Checkpoints ① ② ③`):** Left panel plays offline-rendered `480×480` `<video autoplay loop muted playsinline>` (`3–4s` `.webm` per step/exercise with `0°`/`90°` camera cue, zero real-time WebGL); Center panel renders COCO-17 skeleton, live angle pill-badges (`°`), red/green segments, arrows, and `Rep X/Y · đúng A · sai B`; Right panel shows numbered checkpoint cards `① ② ③` (`PASS/FAIL/PENDING`). | Real-Time UI (Tab 1 & Tab 3) | Instant form cues, numbered checkpoint feedback, and `<video>` anatomy loops without real-time WebGL load or stalling `< 35 ms/frame` CPU loop. |
| `FR-T3-04` | **Specialist-Referral Advisory & Film Scope Policy (`Safety Guardrails`):** Read active Tab 2 `cobb_max_deg` and holdout error percentile `p90 |AE|` (`cobb_uncertainty_deg`, default `14.15°`) (`FULL_SPINE_OK` only). | Safety Rule | Enforces clear fallback when unscreened (`cobb_max_deg = None` -> `UNSCREENED_NORMAL` allowing exercise with screening reminder & `Yoga` warning), `< 20°` `NORMAL`, and at `>= 20°` AAFP clinical referral milestone (including urgent specialist note at `>= 40°`) renders a **neutral specialist-referral advisory (`SPECIALIST_REFERRAL_ADVISORY`)** reporting estimated Cobb alongside holdout `p90 |AE|` (`cobb_uncertainty_deg`) and tier-shift notice (`"có thể lệch một bậc; lệch >= 2 bậc 2/97 ca"`, never `"± 6.94°"`) with mandatory user **`acknowledgement_required`** (`xác nhận đã đọc`) and zero red/yellow alarms or AI Cobb hard lock (because holdout AI Cobb MAE `~6.94°` risks false lock/unlock near `40°`, and AAFP `10° / 20° / 40°` are referral milestones); `CHEST_INCOMPLETE` continues to block forwarding. |
| `FR-T3-05` | **Community Q&A Guardrail Responses:** Provide safe rule-vetted answers to user exercise questions. | Safety Rule | Explicitly warns against unsupervised deep `Yoga` spinal twists and single-side asymmetric routines. |
| `FR-T3-06` | **Hands-Free Gesture & Post-Set Biomechanical Summary (`Smart Mirror`):** Detect intentional asymmetric `1`-hand-up + `1`-hand-down `2.0s` hold to finish/advance sets and generate a Post-Set Summary (`WorkoutSetTracker`). | Pure Math / NumPy + `Chart.js` | Runs `< 0.5 ms/frame` (zero new DL model); requires `wrist_y < nose_y - 0.12 * torso_len` paired with `other_wrist_y > mid_shoulder_y + 0.35 * torso_len` for `2.0s` (preventing `Arm V-W` / `Arm Abduction` false triggers); summarizes `10–15 Hz` Left vs Right waveform, `Asymmetry (%)`, `Tempo (sec/rep)`, per-rep lift speed, and `Fatigue (%)` into `SetSummaryPayload` for `Async AI Advisor` & `fpdf2` PDF. |

### 3.4. Asynchronous Vietnamese AI Advisor, `SpineProfile` & PDF Export

| ID | Requirement | Behavior | Acceptance Criteria |
| :--- | :--- | :--- | :--- |
| `FR-ADV-01` | **Structured Quantitative Grounding:** Summarize Tab 1/2/3 JSON metrics in clear Vietnamese with non-diagnostic notices. | Background Worker | Grounded strictly in verified JSON outputs; never fabricates diagnoses. |
| `FR-ADV-02` | **Non-Blocking Execution & Fallback:** Never stall CPU vision frames. | Async + Deterministic Fallback | Runs off the vision loop; defaults to offline deterministic Vietnamese **`template fallback`** and optional LLM enrichment. |
| `FR-ADV-03` | **`SpineProfile` Reconciliation & Offline PDF Report:** Persist local screening profile across Tab 1/2/3, render Tab 1 ↔ Tab 2 agreement/conflict note (software check only), and export deterministic Vietnamese PDF report. | Local Storage + `fpdf2` | Explains technical domain differences when Tab 1 vs Tab 2 outputs diverge without claiming clinical validity. |

---

## 4. Non-Functional Requirements & Boundaries

- **`NFR-01` (Real Laptop CPU Budget — Pass 1 vs Pass 2):** Pass 1 end-to-end pose extractor (`Gate B` winner) + filter + rules + overlay MUST sustain **median `< 35 ms/frame` AND mean `< 35 ms/frame` (`p95 < 45 ms/frame`, `>= 28–30 FPS`)** measured on a **real office laptop CPU** (desktop CPU figures excluded); Pass 2 post-capture scoring (`Gate A` gait / quality checks) runs offline within `1–3s`. Tab 2 static X-ray upload uses HRNet-W18 FP32 and must reach **p95 <= 1,000 ms/image** on the real four-logical-CPU laptop from local file read through result, including redaction and quality checks. Browser transport is measured in Phase 5.
- **`NFR-02` (Privacy & Data Redistribution Compliance):** Obey `Scoliosis1K` non-redistribution & frame cap rules; blur faces on `20–30` volunteer demos; run border PII masking before X-ray rendering.
- **`NFR-03` (Mandatory UI Disclaimers):** All three tabs explicitly state PoseBalance is a **screening / movement-support tool, NOT medical diagnosis**; Tab 2 explicitly marks phone-captured testing as technical simulation not yet validated in clinical trials.
- **`NFR-04` (Strict Unit Compliance):** All 2D skeletal indicators (`SHD_norm`, `PHD_norm`, `Trunk Tilt`) are strictly normalized torso ratios or degrees (`never cm` or `mm`).
- **`NFR-05` (Selective Prediction Quality Gate — Provisional Thresholds):** Initial quality/FSM thresholds (`blur`, `luma`, `visibility`, clipping) are explicitly marked **provisional** pending Phase 1/2 empirical calibration; low-confidence inputs MUST trigger abstention (`"Hãy chụp lại"`) evaluated via `Risk–Coverage` curves (`confidence quantile sweeps [0.5..1.0]`).

---

## 5. Web Platform Design System & UX Architecture (`Portal` & `Workspace`)

### 5.1. Visual Philosophy & Guardrails
- **Tone & Aesthetic DNA:** **Modern · Civilized · Friendly · International Clinical-Wellness Photorealism + Editorial Minimalist** (**Warm Humanist Editorial**). Transitions lifestyle & sports sections from cartoon characters to **authentic photography of real young adults / Asian & international students** set against seamless pure-white (`#FFFFFF`) or band-matched soft studio gradient backdrops (paired with translucent 3D crystal spinal graphics for anatomical/X-ray clarity) to maximize trust, empathy, and global professionalism while reducing diagnostic anxiety.
- **Anti-Slop Structural Discipline:** Eliminate decorative rounded boxes, heavy drop-shadows, and pill-badge clutter around readable prose. Separate content through full-bleed background color bands, editorial typography (`Plus Jakarta Sans` + `Noto Sans`), generous whitespace, and crisp `1px` structural hairlines.
- **Compliance & Single-Accent Constraints:** Maintain **zero self-report input forms**, **zero emoji icons**, the single primary accent **`#0891B2` (Teal)** anchored by **`#0F2942` (Deep Clinical Navy)** ink (reserving `#059669`, `#D97706`, `#DC2626` strictly for movement form & clinical Cobb safety alerts), and the fixed persistent disclaimer banner (`"Hỗ trợ sàng lọc, bác sĩ xác nhận kết quả cuối cùng. Công cụ KHÔNG thay thế chẩn đoán y khoa."`).

### 5.2. Two-Space Information Architecture
1. **Space 1 — Full-Bleed Knowledge-First Editorial Portal (`#portalView`, up to `1680px` width across `6` compact color-blocked sections; Demo CTAs isolated strictly to Top-Right Header `#btnEnterWorkspaceTop` & Bottom `#secDemo`):**
   - **Band 1 — Hero (`#FAF9F6` / `#E6F4F7` Full-Bleed Light Backdrop `visual_hero_backdrop.webp`):** Image-integrated knowledge hero centering strictly on **the importance of spinal health in young adults' daily life** (kicker `Sức khỏe cột sống người trẻ`, concise H2 `Cột sống vững, hơi thở sâu, cơ thể linh hoạt.` + lead + primary CTA `#secExplore` `"Đọc Cẩm nang cột sống"` on the left over clear negative space, translucent frosted-crystal 3D spine with cyan balance rings integrated seamlessly on the right), anchored across the **centered middle-lower band (`Middle`)** by `3` equal centered life-health pillars (`Hô hấp & Lồng ngực`, `Tư thế Học tập`, `Kỷ luật Vận động`), with zero Demo controls in Hero. While viewing Portal, topbar keeps a single clean row (`Brand · 4 Nav Links [Cẩm nang · Tin tức · Hỏi đáp · Nghiên cứu] · Top-Right #btnEnterWorkspaceTop ["Sàng lọc"]`), and `#workspaceActions` (`Phiên cá nhân`, `Lưu hồ sơ`, `Xuất PDF`) appear only inside `#workspaceView`.
   - **Band 2 — Cẩm nang Cột sống (`#secExplore`, `#FFFFFF` Crisp White — Standalone Knowledge Band):** Completely borderless, ultra-minimalist editorial layout (zero outer card frames, zero rounded pagination pill boxes, zero reading-time labels such as `"X phút đọc"`, zero source-label footer clutter; exterior cards show strictly `category` kicker, `title`, 2-line teaser, `updated_at`, and monochrome `→` arrow icon). Displays `6` student-relatable **narrative stories** supporting **multiple unique inline photographs per story** (`sections[].image_url` + `sections[].image_caption`) inside `#articleModal`, plus verified bottom source links (`MedlinePlus`, `SSR`, `Harvard Health`, or `[4][5][6]` DOIs), sorted newest-to-oldest (`updated_at` descending) with **3-per-page** underline pagination (`← Trước · 1 · 2 · Sau →`) and zero Demo CTAs inside articles.
   - **Band 3 — Tin tức Cột sống (`#secNews`, `#EDF4F6` Mist Teal — Standalone Minimalist News Band):** Split visual header (`visual_news_clinical.webp`) + 2-column curated Vietnamese research digest powered by `GET /api/content/news`, stripping editor status pill badges, refresh buttons, and verbose `"Đọc chi tiết →"` text buttons cleanly down to clickable headlines + monochrome `→` arrow buttons opening structured Vietnamese summaries (`key_takeaways`, `sections`) inside `#articleModal`.
   - **Band 4 — Hỏi đáp & Điều hướng Chuyên khoa (`#secFaq`, `#F4F1EA` Warm Stone — Placed Above Research):** Features a single unified **Minimalist Touch Accordion (`6` curated Vietnamese Q&A items, zero checkboxes, smooth CSS `grid-template-rows` expand/collapse animation)** covering diagnostic limits, no-login privacy, full-spine vs `CHEST` Cobb, AP `L/R` convexity + `Auto-PII Redaction`, Pickleball/Yoga twist precautions, and Tab 3 neutral AAFP referral advisory + uncertainty acknowledgement (`xác nhận đã đọc`) on the left, paired with **`Chuyên khoa Chấn thương Chỉnh hình / Phục hồi chức năng`** preparation checklist and minimalist clinical threshold art (`visual_referral_specialist.webp`) on the right.
   - **Band 5 — Nghiên cứu Khoa học Xác thực (`#secResearch`, `#0F2942` Deep Clinical Navy contrast band — Directly Above Demo AI):** Pairs frosted-crystal spinal visualization (`visual_research.webp`) with strictly the `6` verified papers **`[1]–[6]`** (`docs/CONTEXT.md`), styled cleanly on-screen with modern minimalist `01`–`06` editorial numbering (zero `[]` brackets in visible UI) and direct DOI links leading naturally into Demo AI.
   - **Band 6 — Trải nghiệm Demo Nền tảng AI (`#secDemo`, `#FFFFFF` Crisp White at Bottom):** Houses the `01 / 02 / 03` quick-entry tool rows (Tabs 1–3) and the bottom `#btnHeroStartAi` Demo workspace launch button (`Mở Không gian Demo AI`), keeping Bands 1–5 completely focused on spine health education & scientific transparency.
2. **Pre-Screening Visual Orientation Wizard (`#preScreenView`):**
   - Triggered cleanly by clicking top-right `#btnEnterWorkspaceTop` (`Sàng lọc`), displaying a `6`-step visual checklist (`5` observational posture cues + `1` recent X-ray film question) illustrated with **`6` realistic clinical 3D medical illustrations** (`web/static/assets/prescreen_1_shoulders.webp` .. `prescreen_6_xray.webp`, `4:3` WebP, zero garbled text) over a **pure-CSS ambient Aurora radial backdrop & clinical micro-dot grid** with directional step slide animations, glassmorphic image frame, and smooth semicircular needle gauge (`0` WebGL, CPU-safe, plus instant `"Bỏ qua, vào thẳng công cụ AI →"` button). Concludes with a 3-tier summary gauge and smart recommendation to **Tab 1**, **Tab 2**, or **Tab 3**; strictly for user orientation and NEVER written into ML model weights or `SpineProfile` diagnostic scores.
3. **Space 2 — Precision 30/70 Split AI Workspace (`#workspaceView` — Cool Clinical Lab + Mint):**
   - Accessed after `#preScreenView` or directly via bottom `#secDemo` `01/02/03` / `#btnHeroStartAi` controls (`#btnEnterWorkspaceTop` and `#portalFooter` stay hidden inside Workspace). Keeps an **ultra-minimal single-row TopHUD** (`Logo | ← Về Cổng kiến thức | 1. Sàng lọc tư thế · 2. Soi phim X-Quang · 3. Tập phục hồi`) and hides empty KPIs and the **Bottom Completion Dock** (`#workspaceFooterDock`: `Lưu hồ sơ`, `Xuất PDF`, real status chips) until at least one real scan or analysis produces valid `key:value` data.
   - **Cool Clinical Lab + Fresh Mint Color Identity (`#F4F7FA` / `#FFFFFF` / `#0284C7` / `#10B981`):** Distinct cool ice-slate clinical toolspace visually separated from the warm editorial Portal, reserving `#10B981` mint strictly for active states/completion and amber/red for Cobb & movement safety alerts.
   - **Zero-Black-Bars 30/70 Precision Split Architecture (Desktop Front & Mobile Front/Rear):**
     - **Tab 1 (`#t1ModeTabs` — `2`-Mode Icon-Only Segmented Switch: monochrome `Quét` | `Tải lên`, zero `.mode-dot`):** `Quét` (default, **auto-starts camera on permission** across a **Guided 5-Step Webcam Scan Pipeline** in a flush-left equal-height `.scan-split-grid`: Left `248px` **permanently docked 3D motion reference `#t1RefFrame`** matching `#t1CamStage` height via `align-items: stretch`, housing an equal-width 5-column `.ref-step-bar` `1 · 2 · 3 · 4 · 5` with `.is-done` completion indicators and deduplicated `#t1CamDegBadge` / `#t1AnatomyHint`; Right aspect-locked `.cam-scan-frame` `#t1CamStage` locked to `videoWidth / videoHeight` with `object-fit: cover` for zero black bars, corner ticks, **auto-detected multi-camera `#t1FlipCamBtn`** hidden on single-webcam PCs, **speaker mute/unmute `#t1VoiceToggle`** for optional throttled `vi-VN` voice + completion chime, **#t1GuideBanner + `#t1HoldBar` 3s countdown / 120-frame progress** delivering rule-based directional framing cues `lùi ra / tiến gần / xích trái-phải → Đã khớp · Giữ yên 3s` and automatic `1→2→3→4→5` transitions, permission overlay `#t1CamOverlay`, dynamic `key:value` `#t1KpiStrip` hidden until measured, and auto-opening **`#t1ScanSummaryPanel`** upon completing Step 5 motion-gated analysis or explicit skip with normalized ratios/degrees, gait screening summary, **optional rule-based 2D Rear Forward Bend contour asymmetry estimator `#t1RearBendPhoto` -> `POST /api/tab1/rear-bend` (`back_contour_tilt_deg`, `back_height_asym_ratio`, `higher_side`, annotated ridge preview with non-diagnostic Vietnamese guidance — zero raw `UNVERIFIED` badge on UI)**, and `Quét lại` / `Tab 2` / `Xuất PDF` actions) and `Tải lên` (`#t1ModeUpload`: 2-column `.upload-split-grid` pairing `.upload-guide-pane` with `Ảnh đứng tĩnh` | `Video đi bộ 5–10s`, zero `.mode-dot`), all inside a seamless Ice-Azure -> Mint gradient (`body.in-workspace`), compact top-right `☰` Menu pill (`#btnWsMenuToggle` -> `#wsMenuDropdown` with `← Trang chủ` and `Tab 1–3`), and dev JSON gated behind `/?debug=1`.
     - **Tab 2 (`#t2StepTabs` — `2`-Step Clinical X-Ray Flow):** Slim header + Step 1 (`Tải phim & Che PII`) → Step 2 (`Kết quả 68 mốc & Góc Cobb`, auto-advanced after upload with `#t2XrayCanvas` viewer & KPI/advice column).
     - **Tab 3 (`#t3StepTabs` — `2`-Step Setup → 30/70 Smart Mirror):** Step 1 (`Chọn bài tập`) → Step 2 (`Gương tập trực tiếp` **auto-start 30/70 Split Grid**: Left 30% `#t3AnatomyVideo` + stacked `① ② ③` checkpoints; Right 70% aspect-locked live skeleton stage with `#t3FlipCamBtn`, bottom-floating `#t3RetakeBanner` pill, `#t3RepCounter`, and compact safety banner).
   - Preserves dark `#0B1220` media stages strictly inside `.cam-scan-frame`, `.ref-3d-video`, and X-ray viewer canvas, with Drag & Drop dropzones, zero empty `--` clutter, and raw JSON inside `<details>`.

### 5.3. Visual Asset, Photography & Prompt Governance
- **Brand Mark:** Bespoke transparent-background emblem `posebalance-logo.png` (`192×192` RGBA, header & browser favicon) without boxed containers.
- **Zero-WebGL Editorial Photography & Seamless Surface Matching (`1:1` Unique Asset Rule):**
  - Replace cartoon lifestyle illustrations with high-trust **photorealistic youth/student photography** (`960×600` `16:10` WebP `< 65 KB` for cards/inline story beats; `1600×900` WebP for full-bleed Hero backdrop), preserving frosted-crystal 3D spine renders (`visual_hero_backdrop.webp`, `visual_xray.webp`, `visual_privacy_xray.webp`, `visual_research.webp`) solely for anatomical/X-ray clarity.
  - **Seamless Band-Matched Backdrops:** Assets placed inside `#FFFFFF` Explore/Demo bands MUST use pure seamless white (`#FFFFFF`) or ultra-soft neutral studio gradients fading cleanly to `#FFFFFF` edges; assets inside `#FAF9F6` / `#EDF4F6` / `#F4F1EA` MUST match those exact warm-linen / mist-teal / warm-stone daylight gradients so zero boxed borders appear.
  - **Strict `1:1` Uniqueness & Multi-Image Story Standard:** Every article cover AND every inline chapter photograph (`sections[].image_url`) MUST be strictly distinct (`zero` shared/repeated thumbnails across cards or story beats). Standard prompt template for generation: `(1) real young adult/student subject & authentic posture/expression + (2) exact spine/sport story beat (e.g., sitting hunched over desk, mimicking smartphone twist, asymmetrical pickleball lunge, neutral morning stretch) + (3) crisp soft daylight / studio lighting + (4) seamless #FFFFFF white or band-matched gradient studio background + (5) 16:9->16:10 framing, zero text/watermarks/logos`.
- **Artistic Iconography (`Duotone Editorial Organic SVG`):** Warm editorial duotone SVGs (`#0F2942` organic ink strokes layered with offset `#0891B2` Teal / muted sage tonal fills) for Workspace/Portal cues, paired with clean monochrome `#0F2942` arrows on minimal Explore cards (`0 ms` overhead, zero emojis).



### Phòng thở cùng bạn · 2026-12-19

From Tập luyện → Thở → Vào phòng thở, users may follow optional Vietnamese cues or captions without a camera. Bật camera opens only the mirrored preview with no microphone. On localhost, Theo dõi chuyển động starts same-machine analysis and Dừng quan sát returns to preview. Pausing pacing does not turn off the mirror. Switching away stops camera and pacing. Exit or Escape releases the session. Pages provides the guide and preview only. The illustrated lungs follow the timer, never the user. Do not score breathing, judge diaphragmatic function, or require breath holding. Stop if uncomfortable. No session recording or profile entry.

BR-2 · Starting observation also starts guidance. Pause stops observation and clears its history. Guidance compares visible movement against the example only, with optional voice and text. If visibility or consistency fails, withhold comparison and let users follow at their own pace.

BR-2 reference check — If the reference is lost or changing scale, suppress pace hints. Speak the short pace reminder only during guided exhalation so it cannot prompt an exhale during inhalation.

BR-2 timing — Similar-duration movement with insufficient directional evidence shows an uncertain message. Opposite movement invites a comfortable restart. No forced synchronization.

BR-2 mirror · The icon-only camera has a Vietnamese accessible name, tooltip and pressed state. Preview and tracking are separate. When tracking is on, the left avatar follows visible head, shoulders, elbows and wrists. Occluded limbs use a rest pose. Loss of pose restores the guide. Small portrait screens stack the two panes. Voice can be muted. A local Vietnamese greeting and fixed guidance clips cover browsers without a Vietnamese voice.

Training UI v1 · The home navigation is transparent over the hero. Sàng lọc remains in the header and the spine opens the atlas. Tập luyện opens a full-screen page with a left selector (above on mobile) and a light stage. Thở retains the optional camera room. Gym and Cơ lõi use the same two bodyweight movements with different cues. Đối xứng features bilateral arm movements. A new exercise calls for professional advice, with a visible stop-if-painful reminder. No personalized prescription.


---

## 6. Hành trình Sản phẩm 3 Chặng & Nguyên lý "AI Biết Khi Nào Nên Từ Chối" (`2026-12-20` Doc Lock)

Trong câu chuyện sản phẩm và báo cáo bảo vệ đồ án, **PoseBalance** được tổ chức thành một hành trình theo dõi sức khỏe cột sống liền mạch gồm **3 chặng** (các tên `Tab 1`, `Tab 2`, `Tab 3` chỉ giữ vai trò nhãn kỹ thuật nội bộ trong mã nguồn và API):

1. **Chặng 1 — Phát hiện (`Tab 1` nội bộ · Sàng lọc tư thế & dáng đi qua Webcam/Ảnh tĩnh):** Hỗ trợ người trưởng thành trẻ tự quan sát các tỷ số hình học chuẩn hóa theo chiều dài thân mình (`SHD_norm`, `PHD_norm`, `Trunk Tilt`, góc cổ–vai nghiêng và cúi nghiêng `90°`, tuyệt đối không dùng đơn vị độ dài vật lý trên ảnh 2D) kết hợp sàng lọc dáng đi động (`Phase 8-Tab1` `A2` ensemble 3 seed đóng băng, `T = 1.0`, ngưỡng `0.7740661849134934`).
   - *Khi nào AI từ chối & bằng chứng mã nguồn:* `QualityGate` chặn khung hình thiếu toàn thân, mờ, ngược sáng hoặc lệch trục; khi `Selective Prediction` trả `accepted = False` (`gait_status = "ABSTAINED"` tại `src/advisor/reconciliation.py:27-42`), hệ thống phát thông báo yêu cầu quay lại tại backend (`src/tab1_gait/gait_inference.py:69-70`), giao diện (`web/static/app.js:2205-2215, 2276-2279, 1358-1361, 2949-2951`) và báo cáo PDF (`src/advisor/pdf_report.py:76-80`). Khi có kết quả hợp lệ, bảng tổng kết quét (`web/static/app.js:2186, 2282-2291`) và PDF (`src/advisor/pdf_report.py:100-103`) đều ẩn xác suất `%` cá nhân và ghi rõ độ nhạy `~0,52` (bỏ sót khoảng một nửa ca dương tính trên `TEST_SET`; lưu ý: thẻ kết quả tải video clip lẻ tại `web/static/app.js:2950-2952` hiện mới hiển thị nhãn 2 mức hoặc yêu cầu quay lại, việc hiển thị trực tiếp câu chú thích `~0,52` ngay dưới ô tải clip lẻ là mục tiêu tài liệu).
2. **Chặng 2 — Xác nhận (`Tab 2` nội bộ · Đọc phim X-quang cột sống có bảo vệ quyền riêng tư):** Xóa thông tin định danh ở viền phim (`Auto-PII Redaction`), phát hiện 68 mốc đốt sống bằng `HRNet-W18 FP32` đóng băng (`4` luồng ORT) và tính góc Cobb cổ điển cùng hướng lồi giải phẫu (`Lồi Trái` / `Lồi Phải`).
   - *Khi nào AI từ chối:* `Film Scope Gatekeeper` (`src/tab2_xray/scope_gatekeeper.py:7,54`) chặn phim chụp thiếu vùng thắt lưng (`CHEST_INCOMPLETE`, `forward_blocked = True`) và không sinh góc Cobb giả tạo; với phim toàn trục hợp lệ (`FULL_SPINE_OK`) đạt mốc tham vấn chuyên khoa AAFP (`>= 20°`, lưu ý thăm khám sớm ở `>= 40°`), `evaluate_cobb_safety` (`src/tab3_coach/safety_guardrails.py:55-69`) phát khuyến nghị trung tính (`SPECIALIST_REFERRAL_ADVISORY`) kèm phân vị sai số tuyệt đối p90 (AE) `14.15°` và cảnh báo lệch bậc (`"có thể lệch một bậc; lệch >= 2 bậc 2/97 ca"`).
3. **Chặng 3 — Đồng hành (`Tab 3` nội bộ · Hướng dẫn vận động đối xứng `REHAB24-6` & điều hòa nhịp thở):** Huấn luyện 6 bài tập đối xứng đã kiểm chứng với hiệu chỉnh góc khớp 2D-sang-3D `FT-1` đóng băng (`1` luồng ORT) và máy trạng thái hữu hạn (`FSM`).
   - *Khi nào AI từ chối / tạm dừng an toàn:* Luồng WebSocket (`/ws/tab3/coach`, `web/routes_ws.py:350,368`) tạm dừng đếm nhịp (`paused_for_ack = True`, `AWAITING_ACK`) cho đến khi người dùng xác nhận tường minh (`acknowledged === true` kiểu boolean nghiêm ngặt) rằng đã đọc khuyến nghị tham vấn chuyên khoa khi góc Cobb ước lượng `>= 20°`; đồng thời chặn chuyển tiếp khi hồ sơ đang bị cờ `CHEST_INCOMPLETE` và luôn cảnh báo tránh các động tác vặn xoắn sâu cột sống (`Yoga` spinal twists) hoặc kéo giãn bất đối xứng tự phát.

### Ánh xạ Phân luồng Hành động Tham khảo 3 Mức (Ánh xạ mức tài liệu, chưa triển khai UI)

> **Trạng thái triển khai hiện tại:** Ba nhãn phân luồng dưới đây là **ánh xạ mức tài liệu dựa trên các trạng thái kỹ thuật có thật trong mã nguồn** (`QualityGate`, `ABSTAINED`, `NO_SIGNAL`, `SIGNAL_CHECK`, `CHEST_INCOMPLETE`, `FULL_SPINE_OK`, `UNSCREENED_NORMAL`, mã nội bộ `safety_tier="NORMAL"`, và `SPECIALIST_REFERRAL_ADVISORY`), **chưa triển khai thành nhãn UI trực tiếp** trong `web/static/*` hay `src/*`. Hàm `reconcile_tab1_tab2` (`src/advisor/reconciliation.py:118`) chỉ sinh thẻ ghi chú đối chiếu giao diện (`NOT_COMPARABLE` / `CONSISTENT` / `DIVERGENT`) và không đóng vai trò bộ kích hoạt phân luồng độc lập. Toàn bộ luồng này chỉ phục vụ hỗ trợ theo dõi tham khảo, không mang tính kết luận bệnh lý; bác sĩ chuyên khoa là người đưa ra quyết định y khoa cuối cùng.

| Mức phân luồng (Mức tài liệu) | Điều kiện kích hoạt từ trạng thái kỹ thuật hiện có | Thông điệp hành động & Giới hạn bắt buộc truyền đạt |
| :--- | :--- | :--- |
| **1. Tiếp tục theo dõi** | Chặng 1 đạt `QualityGate` + `accepted = True` với `NO_SIGNAL` (`src/tab1_gait/gait_inference.py:66`), **và** Chặng 2 chưa có phim (`UNSCREENED_NORMAL`, `safety_guardrails.py:49`) hoặc phim `FULL_SPINE_OK` có góc Cobb ước lượng **chưa vượt mốc tham vấn** (`< 20°`, mã kỹ thuật nội bộ `safety_tier="NORMAL"` tại `safety_guardrails.py:71`). | Duy trì thói quen vận động đối xứng và tư thế sinh hoạt cân bằng; nêu rõ hai giới hạn an toàn: (i) Chặng 1 có độ nhạy `~0.5227` (bỏ sót khoảng một nửa ca dương tính), và (ii) ngay cả khi góc Cobb ước lượng trên X-quang **chưa vượt mốc tham vấn (`< 20°`)**, **ước lượng vẫn có thể lệch (sai số tuyệt đối p90 (AE) = `14.15°`, lệch một bậc `30/97` ca, lệch `>= 2` bậc `2/97` ca) nên người dùng vẫn cần đi khám chuyên khoa nếu có triệu chứng đau, tê, mỏi bất thường hoặc lo ngại**. |
| **2. Nên đo lại (và cân nhắc đi khám nếu tín hiệu lặp lại)** | **(2a) Thu nhận chưa đạt chuẩn:** Chặng 1 bị `QualityGate` từ chối hoặc `Selective Prediction` trả `ABSTAINED` (`accepted = False`); Chặng 2 gặp `CHEST_INCOMPLETE` (`forward_blocked = True`) hoặc lỗi chất lượng ảnh; Chặng 3 thiếu khung hình toàn thân.<br>**(2b) Tín hiệu sàng lọc Chặng 1 (`SIGNAL_CHECK`):** Chặng 1 trả `SIGNAL_CHECK` (`"Tín hiệu cần kiểm tra"`, `prob >= 0.7740661849134934`, chưa có phim X-quang xác nhận). | Với **(2a)**: hướng dẫn chỉnh khoảng cách camera, ánh sáng, trang phục gọn hoặc dùng đúng phim X-quang toàn bộ cột sống (`AP` cổ–ngực–thắt lưng) để đo lại, không suy diễn kết quả.<br>Với **(2b) `SIGNAL_CHECK`**: **nên đo lại đúng tư thế/ánh sáng và cân nhắc đi khám chuyên khoa nếu tín hiệu lặp lại** (do ở tỷ lệ hiện mắc giả định `2%–10%` — tỷ lệ thực địa `UNVERIFIED` — giá trị tiên đoán dương minh họa `PPV` chỉ khoảng `12.3%–43.4%`, nên một lần vượt ngưỡng webcam chưa phải kết luận bệnh lý nhưng cần lưu ý nếu lặp lại). |
| **3. Nên đi khám** | Chặng 2 (`FULL_SPINE_OK`) kích hoạt `SPECIALIST_REFERRAL_ADVISORY` (`safety_guardrails.py:56`) tại mốc tham vấn AAFP `>= 20°` (kèm lưu ý thăm khám chuyên khoa sớm hơn khi `>= 40°`). | Khuyến nghị trung tính mang phim gốc gặp bác sĩ chuyên khoa Chấn thương Chỉnh hình / Phục hồi chức năng; hiển thị minh bạch sai số tuyệt đối p90 (AE) = `14.15°` và khả năng lệch bậc (`30/97` ca lệch một bậc, `2/97` ca lệch `>= 2` bậc trên `Holdout 97`); yêu cầu người dùng bấm `xác nhận đã đọc` (`acknowledged === true`) trước khi tập ở Chặng 3. |

### Định hướng Mở rộng Đối tượng & Liên kết Danh mục 14 Mã `UNVERIFIED` (`ĐỊNH HƯỚNG, UNVERIFIED`)
- Nhóm người dùng mục tiêu mà nền tảng hiện tại **được thiết kế cho** là **người trưởng thành trẻ (`>= 18` tuổi)**.
- Kịch bản mở rộng sang **thiếu niên cùng phụ huynh và cán bộ y tế học đường** chỉ được ghi nhận ở mức **`ĐỊNH HƯỚNG, UNVERIFIED`** cho giai đoạn nghiên cứu tiếp theo (`Phase 8-IRB` có hội đồng đạo đức và chấp thuận của cha mẹ/người giám hộ). Trong phạm vi đồ án SP27 hiện tại: **tuyệt đối không thu thập dữ liệu, không đo thử nghiệm và không tuyên bố hiệu năng trên trẻ vị thành niên**.
- Toàn bộ 14 hạng mục còn chưa xác minh / mở được theo dõi cố định bằng các mã: `UV-A1`, `UV-A2`, `UV-A3`, `UV-A4`, `UV-A5`, `UV-B1`, `UV-B2`, `UV-B3`, `UV-C1`, `UV-C2`, `UV-D1`, `UV-D2`, `UV-D3`, `UV-D4` (bảng chi tiết tại Mục 5.4 của [EXPERIMENTS_AND_METRICS.md](EXPERIMENTS_AND_METRICS.md)).

### Phạm vi công bố sau kiểm toán ML

Giữ ba chức năng và các giới hạn an toàn hiện hành. Khi giải thích kết quả sàng lọc, nêu rằng mô hình có thể bỏ sót và không thay thế đánh giá chuyên môn. Khả năng xếp hạng Positive tốt hơn trong nghiên cứu v2 đi kèm giảm nhận diện đúng Neutral. Không dùng AUROC CV xấp xỉ 0.90 làm cam kết hiệu quả sản phẩm, xác suất cá nhân hoặc bằng chứng trên người mới. TEST lịch sử đã được xem. Hiệu quả ngoài mẫu độc lập vẫn UNVERIFIED (UV-D1). [Bằng chứng CV và quyết định triển khai](EXPERIMENTS_AND_METRICS.md#đóng-nghiên-cứu-cv-và-giữ-nguyên-triển-khai).

### Cập nhật kiểm toán CV và quyết định giữ triển khai

- Tab 1 giữ A2 TEST 0.8340 theo hồ sơ cũ. LR hằng có dấu hiệu mất ổn định tối ưu, 100 epoch có dấu hiệu overfit. D-T1-07 ổn định qua chia lại CV nội bộ (3 split), chưa xác nhận độc lập và chưa thay model. Điểm cuối được chọn sau khi xem split 42.
- Trên hai split 42 và 2026, AUROC trung bình C0 → C3 tăng 0.8535 → 0.9053. A2 vẫn tốt hơn C3 về ECE và recall Neutral, trong khi C3 tốt hơn về NLL. Đối chứng chỉ hoán vị train cho AUROC 0.4577 và 0.4293, giá trị sau thấp hơn dải kỳ vọng, cả hai dưới mốc dừng 0.58. C0..C5 là phân tích hồi cứu. Chỉ đối chứng nhãn hoán vị train và kiểm T_OOF là tiền kiểm của vòng này theo `results/audit_bundle/prereg_stage3.json`. Điểm số là softmax P(lớp Positive) từ logit trung bình của 3 seed. Sens@Spec90 dùng ngưỡng theo OOF (oracle), không phải ngưỡng khóa từ VAL.
- Tab 2 giữ nguyên số epoch. Gate C đã so HRNet-W18 với RTMPose-s/m chính thức trên CV384. Không có bằng chứng cải thiện đáng kể khi tăng epoch với 1 seed. Kernel B dùng 10.47 T4-h compute so với dự toán 3.8 T4-h. Flip-TTA KHÁM PHÁ, CV-only, HOLD vì p95 ONNX CPU trên AC từ file đến Cobb là 1.151,99 ms, vượt 1.000 ms.
- Tab 3 HOLD. Sai số validation tăng sớm khi đổi góc máy c17 ↔ c18 trên 10 người, phù hợp với lệch miền. Chưa tách được tác động riêng của camera và người tập. Branch 5C OPEN, phiên AC người thật vẫn UNVERIFIED. CI ghép cặp theo người dùng 2.000 lượt bootstrap đã công bố. Mannequin và smoke test không được tính là bằng chứng trên người thật.

Không đổi thông điệp trên giao diện hoặc PDF. Phiên nội bộ chỉ đánh giá kỹ thuật.


### Tab 2 · Tách kiểm tra ảnh gốc khỏi mặt nạ PII

Ở lượt trước, 6 ảnh CV (index 6, 14, 15, 19, 21, 42) bị `BORDER_CLIPPED` trước ONNX do vùng che PII làm tăng tỷ lệ pixel bão hòa ở viền. API một lượt cũng gặp lỗi. WebApp kiểm chất lượng ảnh gốc trước khi che, giữ nguyên ngưỡng. Khi bật che PII, chỉ ảnh đã xử lý đi vào suy luận và bản xem trước.

Sau sửa, API một lượt qua TestClient và flip-TTA đều trả Cobb trên 40/40 ảnh CV. Đây là kiểm tra kỹ thuật trên ảnh phát triển, không đo độ chính xác. Flip-TTA KHÁM PHÁ vẫn HOLD. Phiên AC tuần tự từ file đến Cobb có mean 1.067,25 ms, median 982,84 ms và p95 1.474,36 ms trên 40 lượt sau 5 lượt làm nóng. Mẫu nhỏ, không so trực tiếp tốc độ với 34 lượt trước, không bao gồm HTTP. Branch 5C OPEN.

Nguồn cục bộ trong `results/branch5c/` gồm `quality_baseline.log`, `quality_after40.log` và `onnx_flip_ac_after.json` (rows, summary).

### Tab 2 · Cách ly kết quả giữa các lượt tải phim

Khi chọn hoặc thả phim mới, xóa ảnh xem trước, số đo và vùng che thủ công của phim trước. Giữ vùng che khi phân tích lại cùng phim. Phân biệt Auto-PII tắt với đã bật nhưng chưa che vùng nào. Lỗi tải phải hiện ngay ở bước tải và cho phép thử lại.

### Tab 2 · Phạm vi phim và chuyển hồ sơ

Phim vùng chỉ hiển thị độ nghiêng vùng. Khi chuyển hồ sơ, giao diện xóa tệp, ảnh và kết quả Tab 2 của hồ sơ trước cùng xác nhận của Tab 3. Khi xuất hiện yêu cầu xác nhận trong lúc mở camera, dừng camera cho đến khi người dùng xác nhận và mở lại.

### Phase 5 · Quyền truy cập hồ sơ và PDF

Hai nút PDF tải PoseBalance.pdf bằng phiên hiện tại. Khi đổi tài khoản, tải lại trang để loại bỏ kết quả, ảnh và trạng thái cũ. Nếu phiên không còn hiệu lực khi đọc hồ sơ, người dùng có thể đăng nhập hoặc chọn phiên khách mới. Phiên mới không chuyển dữ liệu cũ.

### Phase 5 · Điều hướng Astra và vùng chạm

Menu công cụ mở ở tab hiện tại. Dùng phím lên, xuống, Home hoặc End để chọn vị trí, Enter hoặc Space để mở và Escape để quay lại nút menu. Hộp thoại bài viết, hồ sơ và tổng kết hiệp dùng dialog gốc. Tôn trọng tùy chọn giảm chuyển động khi cuộn giữa các khu vực.


### Phase 5 · Gia cố Quyền riêng tư P0 và Trạng thái Lỗi UI P1

- Hộp thoại tài khoản bổ sung nút **Đăng xuất** (khi đang đăng nhập email) và **Xóa hồ sơ này** (xác nhận hai bước, xóa dữ liệu hồ sơ hiện tại trên server trước khi đổi người đo).
- Thay `window.alert` khi xuất PDF bằng banner thông báo inline có nút đóng và thử kết nối lại khi không liên lạc được máy chủ.
- Mọi biểu mẫu đăng nhập, đăng ký, hỏi đáp an toàn, tải ảnh/clip và X-quang đều khóa nút khi đang gửi, xử lý rõ lỗi `401`, `413` và quá thời gian chờ. Giữ nguyên mọi cảnh báo phi chẩn đoán, nhãn độ nhạy Tab 1 `~0.52`, không hiển thị phần trăm xác suất cá nhân.

### Phase 5 · Đồng bộ minh họa 60fps `rehab60v1` trong Phòng tập và Tab 3 (2026-12-23)

- `Tập phục hồi` (6 bài `REHAB24-6`) và `Gym` (`Trượt tay trên tường`) chuyển sang phát video `1280×720 · 60 fps` đồng bộ chất lượng với 5 bài `Cơ lõi` (`core60v4`), giúp người dùng quan sát rõ điểm cơ chuyển động và giữ bục tựa (`Chống đẩy tựa cao`) trên cùng nền sáng `#e8eceb`.
- Khung mẫu tham chiếu Tab 3 (`TAB3_EXERCISES`) đồng bộ 6 video `rehab60v1`; giữ nguyên 6 bài `REHAB24-6` phía server, mọi cảnh báo an toàn chuyển khám và ghi chú rằng video chỉ là hình minh họa giáo dục.

### Phase 5 · Kiểm toán & Mở rộng tab `Cơ lõi` (2026-12-24)

- Tab `Cơ lõi` trong `#training` nâng từ `5` lên `8` bài minh họa theo lộ trình nền tảng đến giải áp (`14` Nghiêng chậu nằm ngửa → `13` Mèo – Bò → `7` Dead Bug → `8` Bird-Dog → `9` Side Plank chống gối → `11` Cầu mông → `12` Plank cẳng tay → `15` Tư thế Em bé giãn lưng), đồng bộ chuẩn `1280×720 · 60 fps`.
- Giữ nguyên cảnh báo an toàn phi chẩn đoán, biên độ Mèo – Bò an toàn tránh ưỡn gắt thắt lưng (tay thẳng mềm, làm rõ cơ cạnh sống ở tư thế Bò), Nghiêng chậu nằm ngửa và Cầu mông đặt phẳng toàn bộ cánh tay/khuỷu tay xuống thảm, Tư thế Em bé giãn lưng đặt mu bàn chân phẳng tự nhiên, khuỷu tay gồ nhẹ rõ nét và bàn tay `5` ngón đầy đặn, tròn tự nhiên, đặt phẳng bám thảm trên mọi clip Core v5, hướng dẫn bằng nhịp thở và không sử dụng đơn vị `2D` bị cấm. Không mở rộng danh sách 6 bài `REHAB24-6` phía server ở Tab 3.

### Phase 5 · Mở rộng tab `Gym` chuyên biệt (`gym60v1`, 2026-12-24)

- Tab `Gym` trong `#training` chuyển từ 5 bài dùng lại không tạ sang **7 bài chuyên biệt (`16..22`)** gồm `Hít đất tiêu chuẩn` và 6 bài với tạ đơn nhẹ `2–5 kg` (minh họa chuẩn `5 kg`) củng cố hệ cơ bọc ngoài bảo vệ cột sống 360°: `Squat ôm tạ đơn`, `Chèo tạ đơn hai tay`, `Đẩy vai tạ đơn cân bằng` (mặt phẳng bả vai), `Romanian Deadlift tạ đơn`, `Nâng tạ ngang vai` và `Chùng chân cầm tạ đơn` (`Bên A` / `Bên B`).
- Nhấn mạnh lưng trung lập, đối xứng 1:1 hai tay độc lập, khuyến cáo người có góc Cobb ước lượng từ `20°` trở lên hỏi chuyên viên trước khi tăng tải và dừng ngay khi đau; tuyệt đối không dùng đơn vị `2D` bị cấm và không mở rộng 6 bài `REHAB24-6` phía server ở Tab 3.

### Phase 5 · Tối ưu trải nghiệm tab `Thở` & Phòng thở (2026-12-24)

- Tab `Thở` (`#breathGuide`) dùng nhân vật 3D ngồi xếp bằng trực quan (`Chính diện` / `Nhìn nghiêng`) đúng nhịp `4–2–6` không vẽ xương/phổi 2D gây rối mắt hay giật hình; ánh sáng ấm dịu chỉ phủ nhẹ vùng bụng–sườn dưới khi hít vào, vai giữ thư giãn.
- Cửa sổ `Phòng thở` (`#breathingRoom`) đồng bộ nền sáng `#e8eceb`, bỏ hẳn lớp X-quang ngực 2D, giữ nguyên theo dõi nghiêng vai qua webcam, giọng Việt dẫn nhịp và cảnh báo dừng ngay khi đau/chóng mặt.

### Phase 5 · Batch 1 Thảm tập 3D & Chuẩn hóa Tư thế Minh họa (2026-12-24)

- Bổ sung mặt **thảm tập 3D vát cạnh** xám xô lì (`studio_mat.py`) làm điểm chạm trực quan cho `6` bài ưu tiên (`Dang tay`, `Tay V-W`, `Chống đẩy cao`, `Dang chân ngang`, `Hít đất tiêu chuẩn`, `Tư thế Em bé giãn lưng`) trước khi nhân rộng sang `21` bài còn lại ở Batch 2 (sau khi duyệt).
- Chuẩn hóa hướng dẫn tư thế đúng chuẩn tập luyện: cẳng tay vuông góc `90°` với mặt chạm và cánh tay trên tạo góc `45°` so với thân ở cả hai bài hít đất; nâng biên độ `Dang chân ngang` vượt qua chiều cao đầu gối trụ (`64.8°`) kèm nhấn vùng mông nhỡ và dải sàn chậu–bụng dưới; làm gọn tỷ lệ tay–vai ở `Dang tay` / `Tay V-W`; và hiển thị rõ đường nét cơ vai–bả vai–cơ dựng sống ở `Tư thế Em bé giãn lưng`. Không dùng đơn vị `2D` bị cấm và không thay đổi `6` bài `REHAB24-6` phía server ở Tab 3.

### Phase 5 · Batch 2 Đồng bộ Thảm tập 3D toàn nền tảng `27/27` bài (2026-12-24)

- Nhân rộng **thảm tập 3D vát cạnh** xám xô lì lên toàn bộ **`21` bài/góc nhìn còn lại** ở cả 4 tab (`Tập phục hồi`: `Chùng chân`, `Squat`, `Trượt tay tường`; `Gym`: `Squat ôm tạ đơn` → `Chùng chân cầm tạ đơn` đối xứng 1:1; `Cơ lõi`: `Dead Bug`, `Bird-Dog`, `Side Plank` đối xứng 1:1, `Cầu mông`, `Plank`, `Plank kê chân` với bục 3D vát cạnh thật, `Mèo – Bò`, `Nghiêng chậu nằm ngửa`; `Thở`: `Chính diện`, `Nhìn nghiêng`).
- Giữ nguyên 100% trải nghiệm giáo dục phi chẩn đoán, tỷ lệ vai–tay gọn cân đối trên mọi bài giơ tay cao, không dùng đơn vị `2D` bị cấm và không thay đổi `6` bài `REHAB24-6` phía server ở Tab 3.

### Phase 5 · Hướng A Tinh chỉnh Độ chân thực Thị giác & Tab `Thở` Ngồi Thiền (2026-12-25)

- Chuẩn hóa bóng tiếp xúc elip mềm gọn trong lòng thảm, nổi rõ đường nét bó cơ đất sét đồng bộ trên toàn bộ **`27/27` bài**, và khóa đúng hướng đóng–mở khớp khuỷu (không lật/xoắn khuỷu tay hay nách) ở cả `Tập phục hồi`, `Gym` và `Cơ lõi` (kể cả `Dead Bug` và `Bird-Dog`).
- Nâng cấp tab `Thở` (`Chính diện` / `Nhìn nghiêng`) sang tư thế ngồi thiền xếp bằng gọn gàng: bàn tay 5 ngón đặt tự nhiên lên đầu gối, mí mắt khép hiền hòa, chuyển động nhịp nhàng theo chu kỳ `4–2–6` ở bụng–lồng ngực, vai–tay, đầu–cổ, cánh mũi và môi/hàm với ánh sáng ấm dịu hơn. Giữ nguyên nhãn giáo dục phi chẩn đoán, `6` bài `REHAB24-6` phía server ở Tab 3 và **Branch 5C OPEN**.

### Phase 5 · Sửa 4 lỗi Hình thể–Tiếp xúc trên toàn bộ `27/27` bài (2026-12-25)

- `Bird-Dog`, `Tư thế Em bé giãn lưng` và `Dead Bug` có điểm tựa tay/gối/ống chân/mu bàn chân/lưng bám sát mặt thảm (`02-bird-dog` hết treo chân sau, `08-childs-pose` cẳng chân và bàn tay đều chạm thảm, `01-dead-bug` lưng/chẩm tựa tự nhiên trên thảm).
- Cả hai bài hít đất (`Chống đẩy cao`, `Hít đất tiêu chuẩn`) hạ ngực sâu hơn rõ rệt với cẳng tay vuông góc `90°`, tay trên gập `~86°–90°` và khép `45°` so với thân; vùng mông tròn đều tự nhiên khi gập hông sâu (hết góc nhọn/móp); và bóng tiếp xúc 3 lớp đậm vừa, gọn trong lòng thảm giúp người tập cảm nhận trọng lượng chân thực. Giữ nguyên nhãn giáo dục phi chẩn đoán và **Branch 5C OPEN**.

### Phase 5 · Hướng A3 Liền mạch Cổ–Vai, Mượt `Dead Bug` & `Side Plank` Bám Sàn (2026-12-25)

- Các bài dang/nâng tay cao (`Dang tay`, `Tay V-W`, `Trượt tay tường`, `Đẩy vai tạ đơn`, `Nâng tạ ngang vai`) nối mượt từ cổ qua cơ thang sang cơ delta (không còn gờ vuông tách rời hai bên cổ).
- `Dead Bug` phát mượt liên tục `60 fps` (triệt tiêu giật nhảy do trùng bộ đệm khung hình) và `Side Plank chống gối` đặt phẳng bàn tay, hạ gối và bàn chân trụ bám sát mặt thảm. Giữ nguyên nhãn giáo dục phi chẩn đoán và **Branch 5C OPEN**.

### Phase 5 · Khóa Sát Thảm Đa Điểm Tựa trên cả `8` bài `Cơ lõi` (2026-12-25)

- Toàn bộ `8` bài tựa sàn (`Dead Bug`, `Bird-Dog`, `Side Plank` hai bên, `Cầu mông`, `Plank cẳng tay`, `Mèo – Bò`, `Nghiêng chậu nằm ngửa`) đảm bảo mọi điểm chịu lực (mông, lưng, đầu, gối, mu bàn chân, bàn tay, đầu ngón tay và cẳng tay) đều chạm phẳng trực quan vào mặt thảm, không còn cảm giác hở lơ lửng; riêng `Plank kê chân` giữ đúng tiếp xúc bục 3D. Giữ nguyên nhãn giáo dục phi chẩn đoán và **Branch 5C OPEN**.

- Tinh chỉnh bổ sung: đường đùi trước `Mèo – Bò` gọn tự nhiên khi cuộn hông (không bị đẩy vồng khỏi quần); `Plank cẳng tay` và `Plank kê chân` áp phẳng toàn bộ khuỷu, cẳng tay, cổ tay và lòng bàn tay xuống thảm (`PLANK_PLINTH_H = 0.1950`).

### Phase 5 · Hướng A4 Đường Vai AC Liền Mạch Khi Dang & Giơ Tay Cao (`5` clip, 2026-12-25)

- Ở `5` bài nâng/dang tay (`Dang tay`, `Tay V-W`, `Trượt tay tường`, `Đẩy vai tạ đơn`, `Nâng tạ ngang vai`), đường vai từ cổ qua cầu vai sang cơ delta giữ liền mạch khi tay nâng ngang `90°` đến quá đầu `160°` (xóa vết lún chữ V ở khớp cùng–đòn, hết cục gồ vuông hai bên cổ), đồng thời giữ nguyên dáng A-pose chuẩn khi tay buông nghỉ. Giữ nguyên nhãn giáo dục phi chẩn đoán và **Branch 5C OPEN**.

### Phase 5 · Đặc tả Thiết kế Tối giản & Kiến trúc Giải quyết Vấn đề Portal (`hud19b` Zero-Motion — `IMPLEMENTED & VERIFIED`, 2026-12-25)

- **Ma trận Giải quyết Vấn đề theo từng Section (mọi khung hình phục vụ đúng 1 câu hỏi thật của người dùng, không trang trí dư thừa):**
  - **Hero (`#portalTop`):** *"Mình có cần lo lắng hay cài ứng dụng phức tạp không?"* → Thông điệp 1 dòng + nút sàng lọc trực tiếp + dải biểu tượng tin cậy không cần chữ dài.
  - **Discovery (`#discovery`):** *"Mình thấy vai lệch / đang cầm phim X-quang / muốn tập, nên bắt đầu từ đâu?"* → 3 làn phân luồng vấn đề + ảnh giải phẫu lưng hòa tan viền trên/dưới vào nền.
  - **Giải phẫu & Phòng tập (`#secExplore`, `#academy`):** *"Cột sống vận hành ra sao và động tác nào an toàn?"* → Mô hình 3D tương tác + thư viện `27/27` clip cơ sinh học.
  - **Cẩm nang & Nghiên cứu (`#community`):** *"Thông tin này có bằng chứng khoa học hay chỉ là mẹo trên mạng?"* → Hợp nhất bài viết biên tập và bằng chứng đã kiểm chứng `[1]–[6]` gọn trong 1 khung hình.
  - **Hỏi đáp & Phân tầng đi khám (`#faq`):** *"Khi nào tự theo dõi được và khi nào phải gặp bác sĩ?"* → 3 câu hỏi thu gọn dạng accordion + cột checklist icon (AAFP `>= 20°`, `p90 |AE| = 14.15°`, `CHEST_INCOMPLETE`, dấu hiệu báo động).
  - **Cổng Sàng lọc (Section cuối):** *"Mình chọn công cụ nào ngay bây giờ?"* → 3 thẻ công cụ **bỏ đánh số `01/02/03`** (Tab 1 Tư thế & Dáng đi · Tab 2 X-Quang Cobb/PII · Tab 3 Gương tập Phục hồi).
- **5 Quy tắc Thiết kế Tối giản Bắt buộc (`hud19`):**
  1. **Nén chữ ưu tiên Icon (`Icon-First Copy Compression`):** thay nhãn lặp, số chỉ mục `01/02/03` và câu phụ dài bằng icon SVG sắc nét + tiêu đề ngắn (`<= 6–8` từ).
  2. **Thu gọn lề ngoài, giữ nhịp thở trong (`Zero-Clip 100svh`):** cắt khoảng trống thừa trên/dưới để mọi chapter (`#community`, `#faq`, cổng sàng lọc cuối) nằm trọn `100%` trong 1 màn hình `100svh`, không cắt nửa thẻ thứ 3 hay tách dòng đoạn văn.
  3. **Hòa tan viền ảnh hữu cơ (`Organic Edge-Dissolve`, sửa lỗi Hình 1–2):** dùng gradient alpha `mask-image` mờ dần trên và dưới để ảnh biên tập hòa vào nền section thay vì hiện mép chữ nhật cứng.
  4. **Nền `topHUD` thích ứng theo Section (`Section-Adaptive Surface`, sửa lỗi Hình 3):** bỏ ghi đè nền trắng cố định `#f8fcf6` ở `.topbar.past-hero`; `topHUD` giữ trong suốt hoặc chuyển mượt theo biến màu section đang hoạt động (kem ấm / kem đỏ đất / sương sáng / xanh rừng tối).
  5. **Bất biến An toàn & Tiếp cận:** giữ nguyên nhãn phi chẩn đoán tiếng Việt, vùng chạm `>= 44×44 px`, `0 px` tràn ngang và tôn trọng `prefers-reduced-motion: reduce`.

### Phase 5 · Định vị lại Section Giải phẫu Trực quan (`hud20` — Hướng 1, 2026-12-25)

- **Tiêu đề & kết nối 2 chiều:** đổi thành **`Cột sống chịu tải ra sao?`**, giải thích rõ **4 góc sàng lọc** (`Chính diện`: `SHD_norm / PHD_norm / Trunk Tilt`; `Sau lưng`: bả vai/eo–tay/rãnh sống lưng; `Nghiêng`: trục tai–vai–hông; `Cúi 90°`: gập `70°–115°` tránh tự che khuất 2D) đi đôi với **6 vùng cơ chịu tải** và cầu nối **`68 mốc` X-quang**.
- **Giao diện kính mờ tối giản (`Clinical Frosted Obsidian Glass`):** tái cấu trúc thẻ chi tiết thành 2 hàng ngắn (`CHỊU TẢI` / `CỘT SỐNG`) kèm 2 nút (`Xem động tác ↗` & `Soi góc này bằng Webcam →`), ẩn 3 FAQ trùng (`#academySpine hidden`). Giữ nguyên nhãn phi chẩn đoán và **Branch 5C OPEN**.
- **Tách riêng vai trò `hud21` (2026-12-25):** `#secExplore` chỉ hiển thị **hệ cơ chịu tải bám quanh cột sống** (mở thẳng ảnh écorché `region6.webp`, bỏ 4 tư thế đứng khỏi khung giải phẫu); `4` tư thế tự kiểm tra tại nhà (`Chính diện / Sau lưng / Nghiêng / Cúi 90°`) chuyển về tab **`4 Tư thế tự kiểm tra`** ngay trong `#secDemo`, gắn trực tiếp với CTA quét Webcam 4 bước.
