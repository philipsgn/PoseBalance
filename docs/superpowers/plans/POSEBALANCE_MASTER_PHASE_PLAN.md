# PoseBalance — Canonical Master Phase Plan (`Phase 0 → Phase 5`)

> **Governance Contract (`AGENTS.md` Rule 9):** This file is the **single canonical execution plan** for PoseBalance.
> **Strict Rule:** Do **NOT** write feature, training, or UI code outside the active Phase/Branch. Before coding a Phase, verify its Entry Gate. After completing ANY code, script, split, or benchmark change, immediately update `docs/CONTEXT.md`, `docs/TECH_ARCHITECTURE.md`, `docs/EXPERIMENTS_AND_METRICS.md`, `docs/WORKFLOWS.md`, and this plan, then run `python scripts/verify_docs.py --stage all` + Phase tests.

---

## 0. Chronological Execution Map (`Phase` Order vs. `Gate` Naming)

`Gate A / B / C / D` name the **subsystems**, NOT chronological build order:
- **`Phase 0`** (`Gate 0` — `[DONE]`): Rules lock, `.venv` Python `3.12.10`, 3-Dataset Deep EDA, Frozen Splits, Baseline MediaPipe laptop CPU probe.
- **`Phase 1`** (**`Gate B` — `[DONE]`**): Shared Real-Time Vision Core (`src/core_vision/`) — Empirical head-to-head winner **`MediaPipe full_max640_p1`** for Pass 1 (`20.716 ms` mean, `20.032 ms` median, `28.347 ms` p95, `48.271 FPS`, lowest RMS jitter `0.001796 -> 0.000705`; `lite_max640_p1` `16.720 ms` fallback; `full_max640_p2` `32.995 ms` Pass 2; vs `RTMPose-t/s + YOLOX-tiny` `K=1` `80 ms` / `K=5` p95 `77–95 ms`) + `PersonTracker` + Unified `QualityGate` (`22/22` tests `[PASS]`).
- **`Phase 2`** (**`Gate A` — Code Complete / Kaggle GPU Pending**): Tab 1 (`src/tab1_gait/`) — Branch 2A (`Steps 1–3` Rules + Static Photo `[DONE]`) + Branch 2B (`gait_preprocessor.py`, `gait_inference.py`, `scripts/train_tab1_cloud.py`, `tests/test_tab1_onnx.py` `[CPU PASS]`; Kaggle T4 `models/tab1_gait.onnx` + `splits/gate_a_results.json` pending batch run).
- **`Phase 3`** (**`Gate C` — Code Complete / Kaggle GPU Pending**): Tab 2 (`src/tab2_xray/`) — Branch 3A (`pii_redactor.py` `6.439 ms` real `AASCE`, `scope_gatekeeper.py`, `cobb_solver.py` `[PASS]`) + Branch 3B (`landmark_inference.py`, `scripts/train_tab2_cloud.py --smoke-test PASS`, `tests/test_tab2_onnx.py` `[PASS]`; Kaggle T4 `models/tab2_xray_68lm.onnx` + `splits/gate_c_results.json` pending batch run).
- **`Phase 4`** (**`Tab 3 LOSO / Cross-View` — Code Complete / Kaggle GPU Pending**): Tab 3 (`src/tab3_coach/`) — Branch 4A (`angles_2d.py`, `scripts/extract_rehab24_gate_b.py --dry-run PASS`) + Branch 4B (`calibrator.py`, `scripts/train_tab3_cloud.py --smoke-test PASS`, zero Transformer, mask `15` erroneous) + Branch 4C (`exercise_fsm.py`, `safety_guardrails.py`, `set_analytics.py` `[PASS]`; Kaggle T4 `models/tab3_angle_calib.onnx` + `splits/tab3_calibration_results.json` pending batch run).
- **`Phase 5`** (**System Gate & Optional `Gate D`**): `src/advisor/` (`SpineProfile`, Tab 1 ↔ Tab 2 reconciliation, deterministic `fpdf2` Vietnamese PDF, async fallback), `web/` (FastAPI + WebSocket 3-Column UI + 10 pre-rendered `480×480` `.webm` 3D Anatomy Loops replacing real-time WebGL), `20–30` volunteer technical validation, and Optional Week 7–8 `Gate D` depth pilot only after Phases `0–5` core passes cleanly.

---

## 1. Phase 0 — Governance, Environment, Deep EDA & Frozen Splits (`DONE` — Gate 0 Verified)

- **Delivered & Verified Artifacts:**
  - `AGENTS.md` (Guardrails `1–9` including Doc-First Rule 9) & synced 5 core docs in `docs/`; older plans archived under `docs/superpowers/plans/archive/`.
  - `.venv/` (`Python 3.12.10`, `49` packages via `uv` matching `requirements.txt`, `mediapipe==1.3.0` Tasks API + `onnxruntime==1.32.0`); `4/4` unit tests passing in `tests/test_core_vision.py`.
  - `splits/Scoliosis1K_118.json` (`744` train = `74/74/596` exact `1:1:8`; `749` test = `419/126/204`; `0` overlap; `447,900` frames scanned `0` NaN/Inf; train class weights `[0.4161, 3.3514, 3.3514]`; `subject-disjointness` remains `UNVERIFIED`).
  - `splits/aasce_group_splits.json` (`481` scans across `248` patient prefixes → frozen `384` `5-Fold` / `97` holdout, `0` patient overlap; 0-based landmark index `63` `max_y_norm = 1.0245`; `Zenodo 4413665` matched `481/481` XML filenames while official/Zenodo licenses remain `UNVERIFIED`).
  - `splits/rehab24_splits.json` (`65` recordings, `10` subjects, `6` exercises, `1,072` reps = `568/504`; `30fps` CSV indexing `65/65`, `Camera18-30fps-transposed` `1080×1920`, `PM_002` `frame_diff = -1`, `15` `mocap_erroneous = 1` = `11` Ex3 + `4` Ex6).
  - `splits/gate_b_mediapipe_probe.json` (`MediaPipe Tasks 1.3.0` real 4-core CPU probe: `lite_w640` `14.99 ms` median / `66.72 FPS`; `full_w640` `18.82 ms` median / `25.30 ms` p95 / `53.13 FPS`, `100/100` det).
  - `scripts/verify_docs.py` upgraded to Stages `1–5` enforcing `8` valid JSON contracts (`never cm` or `mm` units) and zero stale files.

---

## 2. Phase 1 — Shared Vision Core & **`Gate B`** Decision (`DONE` — Head-to-Head Winner `MediaPipe full_max640_p1`)

- **Entry Gate:** Phase 0 `[PASS]`.
- **Owner:** `Member C` (`src/core_vision/`).
- **Delivered & Verified Artifacts:**
  - `src/core_vision/mediapipe_tasks_runner.py` (`PoseExtractorProtocol`, `PoseFrameCOCO17`, `MediaPipeTasksRunner` `VIDEO`/`IMAGE` modes, default `num_poses=1` for Pass 1), `src/core_vision/person_tracker.py` (`PersonTracker`, `landmarks_to_bbox`), `src/core_vision/rtmpose_onnx_runner.py` (`RTMPoseOnnxRunner` supporting `YOLOX-tiny` letterbox + `top_down_affine` SimCC + `detect_every_k`), `src/core_vision/quality_gate.py` (`QualityGate`, `QualityGateResult` provisional thresholds), and `src/core_vision/__init__.py`.
  - Audited Apache-2.0 OpenMMLab ONNX weights under `models/rtmpose/` (`det_yolox_tiny.onnx` `20.28 MB`, `pose_rtmpose_t.onnx` `13.35 MB`, `pose_rtmpose_s.onnx` `21.89 MB`, `models_manifest.json`).
  - `scripts/benchmark_gate_b_rtmpose.py` → **`splits/gate_b_comparison.json`** (`rtmpose_status = MEASURED`, 4 `REHAB24-6` slices `clean_camera17` `PM_032`, `transposed_camera18` `PM_000` portrait `360×640`, `extra_person=3` `PM_024`, `lights_on=0` `PM_001`; `65` consecutive frames drop `5` warmup, `max_side=640`, peak RSS `678.54 MB`):
    - **Pass 1 Winner (`mediapipe_full_max640_p1`, `num_poses=1`):** aggregate `20.716 ms` mean (`48.271 FPS`), `20.032 ms` median, `28.347 ms` max p95 (`< 45 ms`), `1.0` det (`240/240`), lowest RMS jitter `0.001796 -> 0.000705`, **`rubric_pass = true`**.
    - **`mediapipe_lite_max640_p1` (`num_poses=1`):** `16.720 ms` mean (`59.809 FPS`), `15.178 ms` median, `23.709 ms` max p95 (`rubric_pass = true`; lightweight fallback).
    - **Pass 2 Multi-Person Reference (`mediapipe_full_max640_p2`, `num_poses=2 + PersonTracker`):** `32.995 ms` mean / `32.728 ms` median / `42.679 ms` p95 (`30.307 FPS`, `rubric_pass = true`), reserved for post-capture / `extra_person=3` extraction.
    - **`RTMPose-t/s + YOLOX-tiny` (`onnxruntime==1.32.0`):** `K=1` failed latency (`rtmpose_t_det_k1` `80.050 ms` mean [`12.492 FPS`]; `rtmpose_s_det_k1` `80.211 ms` mean [`12.467 FPS`]); `K=5` cut averages (`rtmpose_t_det_k5` `22.700 ms` mean [`44.053 FPS`]; `rtmpose_s_det_k5` `25.582 ms` mean [`39.090 FPS`]) **but failed `p95 < 45 ms`** (`94.970 ms` p95 `-t`, `77.321 ms` p95 `-s`) with ~3.6× higher raw jitter (`0.00646–0.00731`).
  - Unit & integration verification: `tests/test_core_vision.py` + `tests/test_quality_gate.py` → **`PASS` (22/22 full suite passes including real OpenMMLab ONNX inference test)**.
- **Exit Gate (`DONE`):** Head-to-head real 4-core CPU `< 35 ms` Pass 1 verified, all 6 core docs & Master Plan synced (`verify_docs.py --stage all [PASS]`).

---

## 3. Phase 2 — Tab 1 Posture & Gait Screening & **`Gate A`** (`CODE COMPLETE — KAGGLE GPU PENDING`)

- **Entry Gate:** Phase 1 (`Gate B` locked: `MediaPipe full_max640_p1` Pass 1 / `full_max640_p2` Pass 2) `[PASS]`.
- **Owner:** `Member A` (`src/tab1_gait/`) + `Member C` (Rule Steps 1–3 UI helpers).
- **Branch 2A — Deterministic Rule Geometry (`Steps 1–3` & Static Photo — `[DONE]`):**
  - Permitted files: `src/tab1_gait/posture_fsm.py`, `src/tab1_gait/static_photo.py`, `tests/test_tab1_rules.py`.
  - **FSM Design:** `IDLE → STEP1_FRONTAL_HOLD (3.0s stable pose, ignore head roll) → STEP2_SIDE_90_HOLD (3.0s side profile -> Craniovertebral Angle) → STEP3_SIDE_BEND_90 (Shoulder–Hip–Knee angle avoiding rear self-occlusion) → READY_FOR_STEP4`.
  - Reuse `compute_static_posture_metrics()` from `src/core_vision/geometry_utils.py`. Enforce `QualityGate(domain="webcam_pose")` before accepting measurements. Output `StaticPostureOutput` using ONLY `normalized_ratio` & `degrees` (**never `cm` or `mm`**).
- **Branch 2B — Deep Learning `Gate A` + `Ablation 1` (`Step 4` Dynamic Gait):**
  - Permitted files: `requirements-cloud.txt`, `src/tab1_gait/__init__.py`, `src/tab1_gait/gait_preprocessor.py`, `src/tab1_gait/gait_inference.py`, `scripts/train_tab1_cloud.py`, `tests/test_tab1_onnx.py`, `models/tab1_gait.onnx`, `splits/gate_a_results.json`.
  - **Domain Alignment Note (from Phase 0 EDA):** `Scoliosis1K-Pose` coordinates span pixels `x in [-14.5, 780.6]`, `y in [-50.2, 715.7]`, `conf in [0.014, 1.064]`, whereas webcam `Gate B` outputs normalized `[0, 1]` coordinates with `conf in [0, 1]`. Both training (`train_tab1_cloud.py` with `requirements-cloud.txt` on Cloud T4) and ONNX runtime (`gait_preprocessor.py`) MUST pass identical **torso-centered, torso-length-normalized skeleton sequence tensors** + `[0, 1]` confidence clipping, plus Pass 2 `Skeleton Maps` & `PAV` descriptors cleanly.
  - **Cloud T4 Protocol & Stop Condition:** Train/compare **`DRF`** (default target) vs **`CTR-GCN-lite`** vs **`ST-GCN-lite`** strictly on `splits/Scoliosis1K_118.json` (`744` train / `749` test corresponding to paper's `745/748` description; discrepancy cause `UNVERIFIED`, weights `[0.4161, 3.3514, 3.3514]`, seed `42`). Switch from `DRF` ONLY if alternative beats `DRF` by `>= +1.0%` internal-validation `Macro-F1` (or ties within `0.5%` with `>= 25%` lower CPU ONNX latency). *Stop Condition (7-day sprint):* Export `DRF` baseline ONNX first for E2E demo; run full `CTR-GCN-lite` / `ST-GCN-lite` / `Ablation 1` sweeps in subsequent T4 sessions if Colab quota throttles.
  - **`Ablation 1` + `Risk–Coverage`:** Measure clean `749`-seq test vs injected keypoint Gaussian jitter, random joint/frame dropout (`10%–30%`), and simulated `ViTPose -> Gate B` domain shift (with vs without noise-aware augmentation during training), plus Selective Prediction `Risk–Coverage` (`Macro-F1` vs abstention on low-entropy/low-quality clips).
- **Exit Gate (`Gate A` Closed):**
  - `models/tab1_gait.onnx` (`opset >= 17`) passes numerical parity `max_abs_diff <= 1e-4` vs PyTorch on random seeded tensors AND Pass 2 single-clip inference runs `< 3s` (`< 200 ms` target) on this 4-core laptop CPU.
  - Unit purity tests (`never cm` or `mm`), schema validation (`GaitScreeningOutput`), `Gate A` + `Ablation 1` tables synced across all docs; `verify_docs.py` + `pytest` `[PASS]`.

---

## 4. Phase 3 — Tab 2 Spinal X-Ray Cobb & Convexity & **`Gate C`** (`RETRY REQUIRED — LOCAL PREFLIGHT VERIFIED; FULL GATE C INCOMPLETE`)

- **Entry Gate:** Phase 2 `[PASS]`.
- **Owner:** `Member B` (`src/tab2_xray/`).
- **Branch 3A — Rule Safeguards & Clinical Geometry (Zero 4th DL Model):**
  - Permitted files: `src/tab2_xray/__init__.py`, `src/tab2_xray/pii_redactor.py`, `src/tab2_xray/scope_gatekeeper.py`, `src/tab2_xray/cobb_solver.py`, `tests/test_tab2_rules.py`.
  - **`Auto-PII Redaction` (`< 5 ms`, Deterministic OpenCV):** Apply Morphological Top-Hat (`cv2.MORPH_TOPHAT`) + adaptive binarization + Connected Components aspect-ratio filtering strictly within outer border margins (`top 8%`, `bottom 6%`, `left 6%`, `right 6%`) to mask patient text/hospital annotations (`pii_redaction_applied`, `redacted_regions_count`), verified via synthetic-margin precision/recall unit test, plus manual brush refinement on UI.
  - **`Film Scope Gatekeeper` (Strict 3-State Enum):** Emit `FULL_SPINE_OK` (`>= 12` valid vertebrae reaching `L1–L5`), `PARTIAL_REGIONAL_ONLY` (`6..11` consecutive vertebrae at `conf >= 0.70` with plausible spacing → renders local non-diagnostic reference tilt warning, NEVER passed to Tab 3), or `CHEST_INCOMPLETE` (`< 6` vertebrae or missing thoracic/lumbar chain → triggers `QualityGate` `"Hãy chụp lại phim toàn trục cột sống"`).
  - **Algebraic Cobb + `CSVL` Solver:** Compute endplate vector slopes across the `17` predicted vertebral quads (`4` corners/vertebra = `68` points, `T1–L5` — no `S1`), derive exact unsigned `proximal_thoracic`, `main_thoracic`, `thoracolumbar_lumbar`, and `cobb_max` (never direct regression), construct `CSVL` plumb line anchored strictly on **`L5` bottom endplate / center midpoint [indices 64–67]**, and output anatomical **`Lồi Trái`** / **`Lồi Phải`** (`AP` `L`-marker radiological flip) + `convexity_arrow_vector`.
- **Branch 3B — Deep Learning `Gate C` + `Ablation 2` (`68` Landmarks):**
  - Permitted files: `src/tab2_xray/landmark_inference.py`, `scripts/train_tab2_cloud.py`, `tests/test_tab2_onnx.py`, `models/tab2_xray_68lm.onnx`, `splits/gate_c_results.json`.
  - **Pre-Train Audit & Stop Condition:** License for `Zenodo 10.5281/zenodo.4413665` is `None / UNVERIFIED` on Zenodo API → **DO NOT mix Zenodo labels into training loss** unless license confirmation succeeds (audit sensitivity only locally); retain `sunhl-1th-25-Jul-2016-49 A AP.jpg` and clamp landmark `63` (`max_y_norm = 1.0245`) normalized targets cleanly to `[0, 1]` (reporting clamp-vs-unclamped check).
  - **Cloud T4 Protocol (`384/97` Locked Primary + Optional `Ablation 2B`):** Because `aasce19.grand-challenge.org/Data/` returns `Forbidden` (join request pending since `2026-12-08`) and `spineweb.digitalimaginggroup.ca` is `NXDOMAIN`, lock `splits/aasce_group_splits.json` (`384` `5-Fold` CV / `97` untouched real holdout, `0` overlap) as the primary Tab 2 benchmark (`128` evaluated separately only if granted). Benchmark **`HRNet-W18`** (heatmap) vs **`RTMPose-s/m`** (`SimCC`) vs **`YOLO11n-Pose`** (baseline comparator ONLY), plus `Ablation 2` (`Phone-Captured Aug` + `CLAHE`) and `Risk–Coverage`. Optional post-baseline **Ablation 2B**: test `Spinal-AI2024` (`20,000` synthetic scans) pretraining -> `AASCE` fine-tuning strictly on the real `97` holdout (`UNVERIFIED` until run).
- **Exit Gate (`Gate C` Closed):**
  - `models/tab2_xray_68lm.onnx` passes parity `<= 1e-4`; PII redactor runs `< 5 ms` on synthetic border-text radiographs; `CHEST` gatekeeper & `Lồi Trái/Phải` unit tests pass.
  - Full `Gate C` + `Ablation 2` metrics synced across all docs; `verify_docs.py` + `pytest` `[PASS]`.

---

## 5. Phase 4 — Tab 3 Calibration & Exercise Coach on `REHAB24-6` (`CODE COMPLETE — KAGGLE GPU PENDING`)

- **Entry Gate:** Phase 1 (`Gate B`) + Phase 3 (`Tab 2` contract) `[PASS]`.
- **Owner:** `Member C` (`src/tab3_coach/`).
- **Branch 4A — Domain-Matched Extraction on `REHAB24-6`:**
  - Permitted files: `scripts/extract_rehab24_gate_b.py`, `src/tab3_coach/angles_2d.py`, `tests/test_rehab24_loader.py`.
  - **Verify Data Alignments First:**
    1. Confirm exact `exercise_id 1..6` name mapping (`Arm V-W`, `Arm Abduction`, `Squats`, `Leg Lunge`, `Leg Abduction`, `Elevated Push-ups`) directly from Zenodo `13305826` API + sample skeleton kinematics.
    2. Visual spot-check `2d_joints.zip` projected onto sample `Camera17-30fps.mp4` and `Camera18-30fps-transposed.mp4` `(1080×1920)` frames, truncate `PM_002` to `min(T_vid, T_2d, T_3d)` with `last_frame <= T - 1`, and use `person_tracker.py` on `extra_person=3` (`63` reps) so `Gate B` tracks the exercising subject.
    3. Map **2D-observable angles ONLY** cleanly between `REHAB24-6` 26-joint `3d_joints.zip` (`Hips, Spine, Spine1, Neck, Left/RightShoulder, Arm, ForeArm, UpLeg, Leg, Foot`) and `COCO-17` — **explicitly excluding axial rotation**.
  - **Extract Dataset Cache:** Run `Gate B` winner across all `130` `30fps` MP4s (`65` videos × `2` views) caching filtered `COCO-17` arrays under `dataset/REHAB24-6/cache_gate_b/` (uncommitted local cache); retain `2d_joints.zip` strictly for **Oracle-2D** ablation; mask all **`15` full `mocap_erroneous = 1` repetitions** (`11` in `Ex3`, `4` in `Ex6`, `[first_frame..last_frame]`) with `loss_weight = 0` from 3D calibration loss & MoCap metrics.
- **Branch 4B — Causal 2D→3D Calibrator & `Ablation 3` (Strictly NO Transformer):**
  - Permitted files: `src/tab3_coach/__init__.py`, `scripts/train_tab3_cloud.py`, `src/tab3_coach/calibrator.py`, `tests/test_tab3_onnx.py`, `models/tab3_angle_calib.onnx`, `splits/tab3_calibration_results.json`.
  - Architecture: Compact **causal sliding-window (`W = 15..30` frames = `0.5s–1.0s` lookback only, zero future lookahead)** residual model (`Residual MLP` vs `1D-CNN / TCN` vs `small GRU`; **explicitly NO Transformer**) predicting $\Delta\theta_t$ onto analytical 2D angles (`calibrated_3d_angle_deg` outputs calibrated **2D-observable angles** aligned to `3D MoCap` reference projections, never axial rotation).
  - Evaluation (`splits/rehab24_splits.json`): **`10`-subject `LOSO`** + **`Cross-View` (`c17 <-> c18`)** reporting `MAE` & `RMSE` (degrees) with `95% CI` (subject/video cluster bootstrap), comparing raw/One-Euro 2D vs Causal Calibrator (`Gate B` MP4) vs **Oracle-2D (`2d_joints.zip`)**.
- **Branch 4C — 6-Exercise FSM, Smart Mirror Set Analytics, `1,072`/`1,057`-Rep `F1` & Safety:**
  - Permitted files: `src/tab3_coach/exercise_fsm.py`, `src/tab3_coach/safety_guardrails.py`, `src/tab3_coach/set_analytics.py`, `tests/test_tab3_safety.py`, `tests/test_set_analytics.py`.
  - **Exercise FSM (`6` Exercises):** Implement biomechanical phase & symmetry checks across all `6` `REHAB24-6` exercises (`Arm V-W`, `Arm Abduction`, `Squats`, `Leg Lunge` flagship + `Leg Abduction`, `Elevated Push-ups`) + per-joint red/green flags (`active_error_joints`).
  - **Smart Mirror `WorkoutSetTracker` (`src/tab3_coach/set_analytics.py` — Pure NumPy `< 0.5 ms/frame`):**
    - `update_frame(...)`: downsample Left/Right joint angles to `10–15 Hz` (`[{"t", "l_deg", "r_deg"}]`) and run `check_finish_gesture(...)` requiring asymmetric `1` hand above head (`wrist_y < nose_y - 0.12 * torso_len`) + opposite hand down (`other_wrist_y > mid_shoulder_y + 0.35 * torso_len`) for `>= 2.0s` -> `gesture_progress [0..1]`, `trigger_finish = true`.
    - `generate_set_summary()`: compute `total_reps`, `peak_left_deg`, `peak_right_deg`, `asymmetry_pct`, `avg_sec_per_rep`, `per_rep_duration_s`, `fatigue_pct`, and emit `SetSummaryPayload`.
  - **Downstream Rep-Correctness Evaluation (`RQ3`):** Evaluate binary rep correctness **`F1`** across **both all `1,072` repetitions (`568/504`) and `1,057` clean-MoCap repetitions** comparing uncalibrated 2D angles vs ONNX-calibrated angles + Selective Prediction `Risk–Coverage`.
  - **Cobb Safety Policy (Unscreened Fallback + 3 Screened Tiers):**
    - `cobb_max_deg = None` (Tab 2 not run): `safety_tier = "UNSCREENED_NORMAL"`, `exercise_locked = false` + persistent specialist screening reminder & `Yoga` warning.
    - `< 25.0°`: `NORMAL`; `25.0°–40.0°`: `WARNING_BANNER` (non-blocking red warning banner); `>= 40.0°`: `LOCKED` (`exercise_locked = true`, `cobb_lock_threshold_deg = 40.0`).
- **Exit Gate (Tab 3 Closed):**
  - `models/tab3_angle_calib.onnx` passes parity `<= 1e-4`, CPU latency `< 2 ms` on laptop, `axial_rotation_predicted == false`, zero Transformer layers verified, `25°–40°` warning + `>= 40°` lockout unit tests pass.
  - Full `Ablation 3` + `1,072`-rep `F1` tables synced across all docs; `verify_docs.py` + `pytest` `[PASS]`.

---

## 6. Phase 5 — Unified Web Platform, Volunteer Validation & Optional `Gate D` (`PENDING`)

- **Entry Gate:** Phases `0–4` all `[PASS]` with `tab1_gait.onnx`, `tab2_xray_68lm.onnx`, and `tab3_angle_calib.onnx` passing `<= 1e-4` parity & CPU budgets.
- **Execution Order Inside Phase 5:**
  1. **Branch 5A (`src/advisor/`):**
     - Implement local JSON `SpineProfile` storage (`SpineProfilePayload`), Tab 1 ↔ Tab 2 technical reconciliation card (`COMPARABLE / CONSISTENT / DIVERGENT`, explaining projection/posture vs radiographic Cobb domain differences without claiming clinical validity), `fpdf2` deterministic Vietnamese PDF generator (with bundled DejaVu/Noto Unicode TTF font so Vietnamese diacritics render cleanly), and bounded non-blocking `asyncio.Queue` advisor defaulting to deterministic Vietnamese `template fallback`.
  2. **Branch 5B (`web/` FastAPI + WebSocket 3-Column UI + Smart Mirror Overlay + `Chart.js` + `.webm` 3D Anatomy Loops):**
     - Build FastAPI + WebSocket server (`web/app.py`, `web/routes_ws.py`, `web/templates/`, pinned static JS asset `web/static/vendor/chart.umd.min.js`, pre-rendered `web/static/assets/anatomy_loops/<id>.webm`, local `exports/` folder for `fpdf2` PDFs) executing Two-Pass loops (`Pass 1` median & mean `< 35 ms/frame`, `p95 < 45 ms`; `Pass 2` `1–3s`).
     - Replace real-time WebGL/`Three.js` with **10 offline pre-rendered `480×480` `3–4s` `.webm` 3D Anatomy Motion Loops** (`<video autoplay loop muted playsinline>` generated from `REHAB24-6` `3d_joints.zip` for Tab 3's 6 exercises and 3D skeleton keyframes for Tab 1's 4 steps — zero GPU/RAM overhead on 4-core CPU). Render the **3-Column layout** across Tab 1 & Tab 3: Left panel (`3D Anatomy Reference` `.webm` + `0°`/`90°` camera angle cue), Center panel (`Live Webcam Biomechanics`: `COCO-17` skeleton, calibrated angle pill-badges `°`, red/green form segments, arrows, `Rep X/Y · đúng A · sai B`, and `2.0s` asymmetric hand-hold arc), and Right panel (`Multi-Checkpoint Form Cards` `① ② ③` with `PASS/FAIL/PENDING` = `XANH/ĐỎ/XÁM`). Also render `Chart.js` Post-Set Summary Modal (`Reps`, `Peak Left/Right °`, `Asymmetry %`, `Tempo sec/rep`, `Lift speed` bars, `Fatigue %`, Left-vs-Right dual-line waveform, plus `Async AI Advisor` feedback).
     - Enforce all mandatory UI disclaimers (`NFR-03`) & Tab 2 phone-recapture simulation labels (`"Hỗ trợ sàng lọc, bác sĩ xác nhận kết quả cuối cùng"`).
  3. **Branch 5C (Real Laptop E2E RAM/Latency Probe & `20–30` Volunteer Study):**
     - Run `scripts/benchmark_e2e_web.py` measuring full WebSocket + `Gate B` + Filter + ONNX + FSM CPU latency AND total process RSS memory on this `7.71 GB` 4-core laptop (`Pass 1` median & mean `< 35 ms/frame`).
     - Coordinate with supervisor (`Nguyễn Trọng Tài`) on ethics/consent (`Informed Consent`, face blurring, zero X-rays) — human recruitment occurs post-Week-1 — and measure `CPU FPS`, `jitter reduction %`, `PAV` drift, `rep consistency %`.
  4. **Branch 5D (Optional Time-Boxed Post-Week-1 `Gate D` Pilot — Excluded from 7-Day Sprint):**
     - Deferred strictly until core `Phases 1–5C` pass. Requires a **written preregistration file BEFORE any volunteer data collection** specifying hypothesis, target (`ICC >= 0.75`), statistical analyses (`ICC`, `Bland–Altman` agreement vs inclinometer, `Spearman` dose-response across `3` trunk-rotation levels on `3` team members), and kill-switch rule. Any monocular depth candidate (`Depth Anything V2` variant, license `Apache-2.0` vs custom, `INT8` size, and CPU latency remain **`UNVERIFIED`** until audited locally) pairs with back-plane fitting and calibration pads (`n ~ 10–15`, noting low statistical power). Drops cleanly if failed without impacting thesis deliverables.

---

## 7. Multi-Agent Collaboration Protocol (`Antigravity` vs. `Codex`)

- **Shared Contract:** Both agents MUST read `AGENTS.md` + active Phase section in this file BEFORE editing any code and obey `Sync-After-Every-Change`.
- **Clean Ownership per Task:**
  - `Antigravity` handles Phase design lock, baseline scaffolding, EDA/audit harnesses, and doc verification (`verify_docs.py --stage all`).
  - `Codex` (when dispatched) handles targeted finetuning, bug-fix iterations, and adversarial test expansion within the SAME active Phase's permitted file list.
- **Zero Drift Handoff Rule:** Neither agent starts `Phase N+1` until `Phase N`'s Exit Gate, `docs/WORKFLOWS.md` Ledger update, and `verify_docs.py --stage all` pass cleanly.


### Targeted retraining repair (2026-12-11)
Authorized maintenance scope: repair Phase 2 Tab 1 training first, then audit/fix Phase 4 Tab 3 independently in this session; no new datasets/models. Entry: existing contracts and cached split files. Allowed files: scripts/train_tab1_cloud.py, tests/test_tab1_onnx.py, notebooks/02_tab1_gait_gate_a_gpu.ipynb; then scripts/train_tab3_cloud.py, tests/test_tab3_onnx.py, tests/test_tab3_rules.py, notebooks/04_tab3_calibrator_gpu.ipynb. Exit: forward/backward/shape checks in Python310, both smoke commands, four requested pytest files, verify_docs --stage all. No GPU metrics or readiness claim before evidence; subject identity mapping remains UNVERIFIED and must gate subject-disjoint training. Exclude old untracked ONNX/results and all dataset/.venv files from commit.


Retraining repair (2026-12-11, Phase 2): temporal-bin/velocity DRF research variant and real COCO-17 spatial graph + temporal convolutions replace flattened CNN comparators; these are compact research variants, not claimed reproductions of published architectures. Internal subject-grouped validation selects checkpoints/seeds and Gate A candidate; verified sequence-to-subject JSON is mandatory (absent locally: UNVERIFIED, Notebook 02 training blocked). Test cannot select seeds; test metrics only veto acceptance: mean Macro-F1 must exceed train-majority test baseline and every seed must have nonzero class recalls. Both Ablation 1 arms use all configured seeds (default three), with t-based 95% CI for three seeds. Normalization remains identical at training/inference. New GPU accuracy, ONNX parity and laptop latency remain UNVERIFIED until run.


Phase 4 targeted audit repair (2026-12-11): Notebook 04 resolves nested cache ZIPs and checks exact 65 c17 + 65 c18 recording names. Training excludes invalid cached frames as well as all 15 erroneous MoCap intervals; metrics report all/clean view-repetition F1 separately with abstentions. Cross-View now uses 10 held-subject folds in each direction (20 fits/seed), explicitly different from within-subject camera transfer. Validate subject/recording separation before every fit. Transfer only minibatches to GPU, release fold models and CUDA cache, reset eval after ONNX export. Local verification pending; GPU improvement, export parity and deployment latency UNVERIFIED. Full source-bundle host RAM and full 3-seed T4 runtime remain UNVERIFIED; no automatic Kaggle quota guarantee.


Local verification (2026-12-11): Python310 forward/backward/shape PASS for Tab1 DRF (427043 params), CTR-GCN-lite (440341), ST-GCN-lite (436915), and Tab3 residual_mlp (163418), causal_tcn (29961), small_gru (42825); Tab3 masked minibatch training PASS. Both .venv smoke commands PASS (Tab1 744/749; Tab3 1072/15/1057, Oracle MAE 11.191047668457031 degrees / RMSE 19.237756729125977 degrees). Requested pytest initially failed because tests/test_tab3_rules.py was absent; added deterministic boundary/locking regression tests. Latest four-file suite: 23 passed, 2 parity tests skipped (.venv lacks torch); --basetemp=.pytest_cache/tab13_tmp avoids restricted system-temp access. Notebook04 nested cache ZIP discovery + raw-folder ZIP staging tested with synthetic filenames, not the actual Kaggle cache contents. Repo/docs search reconfirms no verified Scoliosis1K subject map; README calls folders Identity but 1493 sequence IDs vs 1050 reported subjects cannot establish grouping. Notebook02 remains blocked until verified identities are supplied. New trained-model ONNX parity, CPU deployment latency, full T4 training runtime/results remain UNVERIFIED. Tab3 primary data/cache are checked before training; within-subject Cross-View numbers are not comparable with the new subject-disjoint protocol.

Historical verification limit (superseded by isolated TEMP verification below): Python310 lacked ONNX/ORT; attempts to install isolated export dependencies failed with filesystem PermissionError, so new-model numerical ONNX parity remains UNVERIFIED. No existing untracked trained artifact was overwritten or staged.


### Notebook 03 retry / Notebook 04 preflight repair plan (2026-12-11)
Entry: user reports Notebook 01/02/03 executed and Notebook 03 failed; latest Kaggle traceback and Gate C artifacts absent locally (failure cause UNVERIFIED). Existing code review reproduced rotated-image/unrotated-landmark supervision. Work sequentially: Phase 3 repair first, then Phase 4 preflight audit. Allowed Phase 3 files: scripts/train_tab2_cloud.py, tests/test_tab2_onnx.py, notebooks/03_tab2_xray_gate_c_gpu.ipynb; Phase 4 files: scripts/train_tab3_cloud.py, tests/test_tab3_onnx.py, notebooks/04_tab3_calibrator_gpu.ipynb. Sync the five governance docs. Fix affine image/label alignment and geometry-derived augmented Cobb targets, validate actual split membership/groups, prevent silent HRNet substitution, disclose custom SimCC comparators, verify real model loss/export before costly training, persist diagnostic output, and distinguish partial protocol from PASS. Phase 4: validate actual cache contents before training, not filenames alone; check loss masking, folds and export in preflight. Exit: smoke commands, real-data/synthetic regression tests, Python310 real-model forward/backward/export/decode parity, verify_docs --stage all; report GPU-only evidence as UNVERIFIED. User authorizes commit and git push to origin/main this batch; excluded data and old trained artifacts remain untracked.


Notebook03 repair in progress (2026-12-11): VERIFIED by reproducer: previous phone rotation changed pixels while leaving landmarks unchanged. Now apply the same affine to landmarks, reject rotations cropping labeled corners and derive augmented Cobb targets from transformed corners. Recompute split membership and frozen patient-prefix separation rather than trust manifest overlap flags. SMAPE now matches documented formula (no extra factor 2); NME uses original-pixel spine bounding-box diagonal. CV Cobb MAE selects candidate/seed, followed by 384-image refit before 97 holdout. Removed silent HRNet fallback; offline checks use real timm HRNet-W18 with pretrained=False, training requests pretrained=True and fails visibly on download errors. Legacy rtmpose_s/m identifiers are custom SimCC CNNs, not official RTMPose: architecture provenance disclosed, complete Gate C comparison UNVERIFIED, report must not claim full Gate PASS. New preflight exercises actual model loss/backward/export before full CV. Latest Kaggle failure traceback absent; exact historical failure cause UNVERIFIED. Training improvements and CUDA/T4 peak VRAM remain UNVERIFIED until rerun.


Notebook03/04 retry safeguards (2026-12-11): Notebook03 preflight reproduced HRNet raw-heatmap parity error 0.001068115234375 despite eval mode (random initialization after a training-mode forward; not the historical Kaggle checkpoint). Export now embeds the existing soft-argmax decoder and checks deployed normalized coordinates/confidences at unchanged 1e-4 tolerance, compatible with the existing direct-output ONNX runtime contract. Both notebook training cells stream and retain logs and write diagnostic ZIPs in finally, including current-run checkpoints/reports even on failure. Notebook04 preflight validates all cached arrays (required keys/shapes/finite values/binary valid_mask), exact 130 views, nonzero valid frames, all 10 subject folds/20 cross-view folds, erroneous-interval masking, plus three real model backward/export checks. Both notebooks reject CPU-only Kaggle training. Full training metrics, pretrained download availability, CUDA peak VRAM/runtime and actual Kaggle cache contents remain UNVERIFIED until their preflight/rerun executes.


Current verified evidence (2026-12-11): real timm HRNet-W18 (11145720 parameters), custom SimCC-s (537764), custom SimCC-m (1119188) each passed forward/backward and decoder-embedded ONNX export. Observed coordinate/confidence max-absolute parity errors: 2.4706125259399414e-05 / 1.7881393432617188e-07 / 1.4901161193847656e-07 (all <=1e-4; random initialization, not Kaggle checkpoints). Diagnostic 4-thread CPU export probes: HRNet 205.705 ms/image, SimCC-s 18.777 ms/image, SimCC-m 38.408 ms/image; these DO NOT establish the trained-model deployment budget, and HRNet/m exceed 35 ms in this probe. Official RTMPose architecture comparison and calibrated landmark confidence thresholds remain UNVERIFIED. Prior Python310 dependency limitation is superseded: isolated TEMP environment (torch 2.0.0+cpu / onnx 1.17.0 / ORT 1.20.1 / numpy 1.26.4) verified six Tab1/Tab3 test models at max parity 7.45e-8; 25/25 tests PASS. Real REHAB Oracle bundle: 130 views, 10 LOSO + 20 Cross-View subject/recording separation PASS, erroneous MoCap intervals weight zero PASS. Historical pre-download status, superseded by the actual artifact audit below: at that point neither log nor cache had been inspected.

Retry order: Notebook03 smoke -> actual-model preflight -> GPU training with diagnostics -> inspect JSON/ONNX -> Notebook04 cache+model preflight -> GPU LOSO/Cross-View. Notebook03 can produce only PARTIAL_EXPORTED while official RTMPose implementation is absent; it must not be represented as a completed Gate C comparison. No full-training or CUDA-memory success can be inferred from CPU tests.


Recovery path before spending T4 quota: if Notebook03 produced a compatible *_best.pt, run train_tab2_cloud.py --export-checkpoint /path/to/checkpoint.pt to re-export with embedded decoder; writes gate_c_export_recovery.json without overwriting CV metrics. Strict state loading rejects legacy/incompatible heads; those require retraining. Export recovery alone does not certify Gate C. Current partial comparison records selected_candidate but gate_c_winner=null (no false winner).


Final retry evidence (2026-12-11): expanded Python310 suite (Tab1/2/3 ONNX/rules, Tab3 safety, REHAB loader): 49 passed, 11 exporter warnings, zero skips (before adding two final metric/cleanup regressions). Notebook03/04 simulated training failure tests verified nonzero status propagation and diagnostic ZIP containing log + failure JSON. Compatible checkpoint recovery passed at 1.1920928955078125e-07 parity; incompatible state dict rejected. Tab3 oracle source+model preflight passed all 130 views/10 subjects/10 LOSO/20 Cross-View folds and all three model exports; diagnostic CPU step latencies 0.0314/0.0611/0.1113 ms on this 4-thread test (untrained weights, E2E and trained-model acceptance UNVERIFIED). YOLO cleanup now validates resolved temporary paths are strictly below repo models/. Latest Kaggle traceback and Gate-B cache bytes still missing locally; no unsupported VERIFIED claim is made for them.


| Retry item | Current evidence / status (2026-12-11) |
| :--- | :--- |
| Historical Notebook03 Kaggle failure | VERIFIED from download_6_52.txt: checkout eb28dbe; SimCC-s/m CUDA OOM, HRNet export parity 28.4388370513916. Corrected code still needs T4 rerun to prove resolution. |
| Image/landmark augmentation | Reproduced mismatch; affine image/landmark regression PASS after fix. |
| HRNet substitution | Silent fallback removed; actual timm HRNet loss/backward/export/runtime decode PASS. |
| ONNX parity | Decoder-embedded clinical outputs pass <=1e-4 on actual architectures with test weights; trained Kaggle checkpoint parity UNVERIFIED. |
| Notebook04 data | Actual Gate-B ZIP and Oracle preflight VERIFIED: 130 views/source; 2144 view-reps/source retained, 15 bad MoCap reps masked per view; exact tail clipping documented below. |
| Gate C architecture comparison | INCOMPLETE: legacy rtmpose_s/m code is custom SimCC CNN, not official RTMPose. No full Gate C winner/pass may be claimed. |
| Deployment latency / confidence | Diagnostic probes recorded; trained-model 35 ms acceptance and confidence calibration UNVERIFIED. |
| Recovery / failure evidence | Compatible checkpoint re-export PASS; incompatible state rejected. Both notebook failure/log/diagnostic ZIP tests PASS. |


Gate A final integrity check (2026-12-11): CLI acceptance now requires exactly three distinct seeds, and quality-floor acceptance requires all three seed records (a one-seed diagnostic cannot become PASS). Release the last loss graph before between-seed CUDA cleanup. Rechecked all six Tab1/Tab3 model shapes/backward/parameter counts with Python310; PASS with unchanged parameter counts. Latest expanded retry suite before this small guard change: 51 passed (11 export warnings), no skips. User explicitly re-authorized git commit and git push origin/main in chat; dataset/, .venv/, old models/tab1_gait.onnx and splits/gate_a_results.json excluded.

Release verification (2026-12-11, final current tree): Python310 expanded suite 52 passed, 11 exporter warnings, zero skips; requested .venv four-file suite 25 passed, 2 skips (torch unavailable there, covered in Python310). Six-model forward/backward/shape/parameter checks PASS; both Tab1/Tab3 --smoke-test commands PASS. verify_docs --stage all and git diff --check PASS. Full Kaggle training, actual attached Gate-B cache and subject identity mapping retain the UNVERIFIED limits above.


### Artifact-grounded acceptance-floor correction (2026-12-11)
Entry evidence: Kaggle Notebook02 report downloaded and hash-identical to old local FAIL report; requested test-majority Macro-F1 floor is 0.23915525114155253, while current code computes train-majority-only 0.14270724029380902. Authorized targeted Phase 2 maintenance: scripts/train_tab1_cloud.py, tests/test_tab1_onnx.py, five governance docs. Change only acceptance-reference reporting/floor: retain train-majority deployable baseline separately; use test-majority constant-class oracle solely as post-selection acceptance veto, never for seed/checkpoint/candidate selection. Exit: exact 204/126/419 baseline regression, 0.2243 model rejected despite nonzero class recalls, Tab1 tests, docs verifier. Data and old results remain unchanged. Mapping remains UNVERIFIED: seven local ZIP catalogs and official OpenGait source do not provide a participant mapping. Notebook01 actual cache audit now available; reconcile its six clipped repetition tails before certifying data preflight.


Verified downloaded-run audit (2026-12-11): Notebook02 phanphat/notebook09a04c66de checked out ad5d708; its gate_a_results.json is byte-identical to the old untracked local report. DRF Macro-F1 0.2243 +/- 0.0835 (old reported normal CI), CTR-GCN-lite 0.1427 (all Negative), ST-GCN-lite 0.1954 +/- 0.0231; this run fails the requested test-majority reference 0.23915525114155253 and nonzero-per-class-recall requirement. Corrected a residual acceptance-floor bug: previous repaired code used only train-majority 0.14270724029380902. Both baselines are now reported distinctly; test-majority is only a veto after validation-only selection. Historical Notebook03 log C:/Users/TanPhat/Downloads/download_6_52.txt confirms checkout eb28dbe, SimCC-s/m CUDA OOM (2.12/3.19 GiB allocation requests), HRNet 15 CV runs then export parity failure 28.4388370513916; these precede commits 6d14c3f and b8aee4c. Historical logged metrics remain subject to the old metric/augmentation bugs and are not comparable to corrected metrics. Mapping search: seven local ZIP catalogs, official OpenGait README and its four sequence partitions, and approved papers [1]/[2] reveal no participant table; folder 'Identity' is not proof of a 1493-sequence to 1050-participant mapping. Subject-disjointness remains UNVERIFIED; obtain anonymized IDs from dataset administrators, do not infer them from folder order or gait similarity.

Phase 4 actual-cache audit follow-up (2026-12-11): permitted scripts/train_tab3_cloud.py and tests/test_tab3_onnx.py. Extend preflight evidence only: assert every labeled repetition remains represented in both views and disclose clamped segment bounds. Keep existing min-stream-length slicing, masks and training architecture unchanged. Verify using actual downloaded cache and Oracle plus documentation gate.


### Downloaded Kaggle evidence, superseding pre-download uncertainty (2026-12-11)
Notebook01 output retrieved using the user-supplied kernel phanphat/notebook4dca1eb60d. Cache ZIP: 31855068 bytes, SHA256 7a72d16e478712f3ea3a1feb716a3b5b7cc1c1202daf8669745b070d65e11c15, CRC PASS; 130 NPZ = 65 c17 + 65 c18, exact expected recording IDs, all required shapes valid, zero NaN/Inf, binary masks, zero_valid=[]; 372980 decoded frames, 372769 valid. Manifest: 30fps, c18 extra rotation 0, 130 entries. Indexed alignment preflight against original 3D/segmentation PASSED both Gate-B and Oracle: 10 subjects, 10 LOSO + 20 subject-disjoint Cross-View folds, all 2144 view-reps (1072*2) retained including 2114 clean view-reps (1057*2); all 15 erroneous repetitions masked in both views. Gate-B clips 6 view-repetition tails: PM_117a rep9 (2 frames/camera), PM_045 rep8 and PM_103 rep24 (1 frame/camera). Oracle clips PM_117a rep9 by 1 frame/camera. Earlier zero-boundary-mismatch claims are superseded; min-length handling is verified, timestamp-level/clinical synchronization is not established by these checks. The nominal 373066 source-frame count must not be confused with decoded cache count. Actual cache/report audit files remain in ignored cache/TEMP, never dataset redistribution. Notebook04 has VERIFIED data preflight for this cache; GPU training outcomes and end-to-end latency remain UNVERIFIED. Mapping search failed to locate a real participant table in the seven local ZIP catalogs or four official OpenGait partitions (only TRAIN_SET/TEST_SET sequence lists); papers [1]/[2] confirm multiple sequences per participant. Notebook02 remains blocked for the locked subject-disjoint validation requirement; do not construct synthetic subject IDs.

Artifact-audit verification: relevant Python310 Tab1/Tab3 suite 28 passed, zero skips (4 exporter warnings); actual Gate-B+Oracle preflight confirms complete 2144 view-reps and masks, with reported tail clipping. Acceptance baseline and smoke/report text now consistently distinguish train-majority 0.142707 from test-majority oracle floor 0.239155. Stage-all documentation verification PASS. No new full GPU training has been executed.
