# Product Requirements Document (PRD) — PoseBalance

## Benchmark status (2026-12-12)

Tab 1 dynamic gait scoring has sequence-level benchmark and stored-pose laptop evidence. Tab 2 is pending Gate C. Tab 3 calibration improved on the subject-held-out LOSO benchmark, with Cross-View acceptance still open. The camera-guided workflows are screening and coaching features. Deployment timing and volunteer technical validation remain Phase 5 deliverables. See [Experiments and Metrics](EXPERIMENTS_AND_METRICS.md).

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
5. **Unverified Word-of-Mouth Exercises:** Users attempt deep `Yoga` spinal twists or unsafe asymmetric stretches without clinical screening lockouts.

---

## 3. Functional Requirements

### 3.1. Tab 1 — Posture Guidance, Static Photo Check & Gait Risk Screening (`Scoliosis1K-Pose`)

| ID | Requirement | Rule Type | Acceptance Criteria |
| :--- | :--- | :--- | :--- |
| `FR-T1-01` | **Static Standing Photo Upload Mode:** Accept front/rear standing smartphone photos. | Rule-Based Geometry | Runs `QualityGate(domain="static_photo")` first (person check, upright alignment bounds, whole-body visibility, blur/luma thresholds provisional); computes `SHD_norm`, `PHD_norm`, and `Trunk Tilt` in normalized ratios/degrees (`never cm` or `mm`) with alignment overlays. |
| `FR-T1-02` | **4-Step Webcam Routine (Step 1 — Frontal Standing):** Hold frontal pose for 3s. | Rule-Based Geometry | Captures only above keypoint confidence threshold; ignores head tilt to prevent righting-reflex artifacts. |
| `FR-T1-03` | **Step 2 — Sagittal Standing (`90°` Side Profile):** Side profile hold for 3s. | Rule-Based Geometry | Uses `COCO-17` `left_ear`/`right_ear` (`id 3/4`) and shoulder landmarks to measure **Craniovertebral Angle** (`Ear–Shoulder` vs horizontal) for forward-head awareness. |
| `FR-T1-04` | **Step 3 — `90° Side Forward Bend`:** Bend forward turned `90°` sideways. | Rule-Based Geometry | Prevents rear-view **self-occlusion**; measures `Shoulder–Hip–Knee` flexion and upper-back curvature asymmetry ratio. |
| `FR-T1-05` | **Step 4 — Dynamic Gait Screening:** Classify natural gait sequence (`Scoliosis1K-Pose`). | Deep Learning (`Gate A`) | Accepts live short webcam walking OR uploaded `5–10s` walking clip (`0°/180°` views); executes Pass 2 scoring + Selective Prediction quality check; outputs `Negative` / `Neutral` / `Positive` screening risk via selected `Gate A` ONNX model; explicitly non-diagnostic. |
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
| `FR-T3-04` | **Severe Cobb Policy (`Safety Guardrails`):** Read active Tab 2 `cobb_max_deg` context (`FULL_SPINE_OK` only). | Safety Rule | Enforces clear fallback when unscreened (`cobb_max_deg = None` -> `UNSCREENED_NORMAL` allowing exercise with persistent screening reminder & `Yoga` warning) and 3 screened tiers: `< 25°` `NORMAL`; across `25°–40°` prominent non-blocking red warning banner (`WARNING_BANNER`); at `>= 40°` hard lockout (`LOCKED`). |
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

- **`NFR-01` (Real Laptop CPU Budget — Pass 1 vs Pass 2):** Pass 1 end-to-end pose extractor (`Gate B` winner) + filter + rules + overlay MUST sustain **median `< 35 ms/frame` AND mean `< 35 ms/frame` (`p95 < 45 ms/frame`, `>= 28–30 FPS`)** measured on a **real office laptop CPU** (desktop CPU figures excluded); Pass 2 post-capture scoring (`Gate A` gait / quality checks) runs offline within `1–3s`.
- **`NFR-02` (Privacy & Data Redistribution Compliance):** Obey `Scoliosis1K` non-redistribution & frame cap rules; blur faces on `20–30` volunteer demos; run border PII masking before X-ray rendering.
- **`NFR-03` (Mandatory UI Disclaimers):** All three tabs explicitly state PoseBalance is a **screening / movement-support tool, NOT medical diagnosis**; Tab 2 explicitly marks phone-captured testing as technical simulation not yet validated in clinical trials.
- **`NFR-04` (Strict Unit Compliance):** All 2D skeletal indicators (`SHD_norm`, `PHD_norm`, `Trunk Tilt`) are strictly normalized torso ratios or degrees (`never cm` or `mm`).
- **`NFR-05` (Selective Prediction Quality Gate — Provisional Thresholds):** Initial quality/FSM thresholds (`blur`, `luma`, `visibility`, clipping) are explicitly marked **provisional** pending Phase 1/2 empirical calibration; low-confidence inputs MUST trigger abstention (`"Hãy chụp lại"`) evaluated via `Risk–Coverage` curves (`confidence quantile sweeps [0.5..1.0]`).
