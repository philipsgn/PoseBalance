# Technical Architecture & Interface Contracts — PoseBalance

### Phase 3 local acceptance evidence (2026-12-12)

Local audit, Tab 2 rules and ONNX regressions passed 25/25 in the PyTorch/ONNX environment. The base environment passed 19 with six dependency-related skips.

NB3 `phanphat/11-12-nb3` still reported RUNNING at the final status check. Current-run artifact metrics and deployment acceptance remain UNVERIFIED.

The archived HRNet recovery export was profiled in ONNX Runtime 1.32.0 CPU, batch 1, four ORT threads and four OpenCV threads. Twelve AASCE development images outside the frozen holdout yielded 24 timed runs after three warmups. Diagnostic timings in ms/image (median / p95): border redaction 7.53 / 14.81, image quality 46.79 / 71.43, CLAHE and resize 15.48 / 19.27, ONNX 411.26 / 509.88, decode 0.11 / 0.17, film scope and Cobb 3.41 / 7.38, total 483.97 / 648.54. Inference was forced for profiling even on two quality-rejected calls. Disk and web were outside the timed scope. The recovered model exceeds the 35 ms budget in ONNX alone. This is a diagnostic reference for the older checkpoint. The synthetic border-redaction test and the whole-image laptop profile use different inputs.

Current Ablation 2 compares clean, simulated recapture and the same simulated recapture plus CLAHE using a single checkpoint trained with phone augmentation. The paired recapture comparison estimates the inference-time CLAHE effect in this technical simulation. The benefit of training with augmentation remains UNVERIFIED until a matched clean-training arm runs with the same split, architecture, seeds and evaluation inputs.

#### Official RTMPose comparator readiness

OpenMMLab RTMPose-s/m use CSPNeXt and RTMCCHead with SimCC. Use the official s/m COCO 256×192 configurations as provenance for the backbone and compatible pretrained weights. Replace the 17-keypoint head output with 68 AASCE landmarks and initialize its task-specific weights. Pin upstream config revision and checkpoint hash before training. Audit candidate-specific image sizing and coordinate normalization, run forward/backward at batch 1, and verify normalized coordinate/confidence export and runtime parity <=1e-4. Existing `rtmpose_s/m` report keys identify custom SimCC CNNs. Official integration, CV and laptop measurements are pending.

- [OpenMMLab RTMPose-s config](https://github.com/open-mmlab/mmpose/blob/main/configs/body_2d_keypoint/rtmpose/coco/rtmpose-s_8xb256-420e_coco-256x192.py)
- [OpenMMLab RTMPose-m config](https://github.com/open-mmlab/mmpose/blob/main/configs/body_2d_keypoint/rtmpose/coco/rtmpose-m_8xb256-420e_coco-256x192.py)

## Verified run status (2026-12-12)

**Phase 2 / Gate A: PASS for the frozen sequence benchmark and laptop Pass 2 scoring.** Kaggle NB2 `phanphat/11-12-nb2` at `4000ddc` selected ST-GCN-lite on internal validation. Test Macro-F1 was 0.4759 ± 0.0774 sample SD across three seeds on the 595 fit / 149 validation / 749 test split, above the 0.239155 acceptance floor, with positive recall for every class in every seed. Trained ONNX parity max absolute error was 3.815e-6. Local ORT 1.32.0 on the four-logical-core laptop measured 1.45 ms median, 3.42 ms p95 and 22.81 ms max per clip from stored keypoints to screening result (30 validation clips, 10 per class, 90 timed calls, 10 warmups, 4 ORT threads). Capture, extraction and web timing are Phase 5 measurements. Participant independence remains UNVERIFIED.

**Phase 3 / Gate C: open.** Kaggle reported `RUNNING` for `phanphat/11-12-nb3` on 2026-12-12. Current-run metrics are UNVERIFIED. The current script labels custom SimCC candidates and sets `architecture_protocol_complete=false`. A successful export may therefore be `PARTIAL_EXPORTED`. Inspect current-run diagnostics before deciding what to retrain.

**Phase 4 / Tab 3: GPU evidence collected, Cross-View unresolved.** NB1 `phanphat/notebook4dca1eb60d` has 130 validly structured cache files across 65 recordings and two views, with 372,769 valid of 372,980 decoded frames and zero empty views or nonfinite values. NB4 `phanphat/11-12-nb4` at `667ff40` exported Residual MLP (logged parity 3.815e-5, finite local ORT output). On Gate B inputs, LOSO MAE improved 18.14° → 9.30°, while Cross-View MAE was 18.14° → 18.19° and all-rep Macro-F1 fell 0.4973 → 0.4635. Cross-View gains and laptop calibrator latency are pending.

NB2 uses `skeleton (1,3,120,17) + pav (1,3) → logits (1,3)`. NB4 uses `input (1,21,24) → residual (1,9)`. The NB2 benchmark includes interpolation, torso normalization, inference and output postprocessing. Its component medians were 0.999 ms for preprocessing and 0.414 ms for ONNX-only inference. The NB4 export timing of 0.0429 ms/step came from the training environment. Measure the complete local calibrator path after Phase 3.

## Notebook02 Version5 actual failure and repair (2026-12-11)
Local log download (1).txt SHA25665fc5ad6ff3ac06ee82f59ac33a3efbe2059c5913d83dfca018e2fb796b27bbe identifies commit667ff40/PyTorch2.11.0+cu130/CUDA enabled. Training and export completed; CLI deliberately exited2 because Gate A quality failed, not a missing mapping/CUDA OOM/export-parity exception. Logged test Macro-F1 mean +/- sample SD: DRF0.3096+/-0.0712, CTR-GCN-lite0.2644+/-0.0527, ST-GCN-lite0.2204+/-0.0617. Validation selected CTR (mean0.3780); seed42 Neutral recall0 and seed44 Positive recall0 veto acceptance (winner=null). Final logged ONNX parity4.76837158203125e-7;1.094ms/clip is a Kaggle CPU probe, not office-laptop acceptance. Clean-training CTR ablation clean-test0.6179+/-0.0417 is diagnostic evidence, not a newly selected winner.
Verified preprocessing defect: raw joint dropout zeroed torso anchors before root/torso normalization, introducing image-origin-dependent geometry. Real local clip00000 translated by[1000,-500] under identical10% joint dropout yielded max tensor error13.840954780578613; repaired error1.9818544387817383e-6. Version torso_v2_missing_joint_interpolation interpolates confidence-zero xy within the full Pass2 clip, retains confidence zeros and handles unrecoverable torso/all-missing input conservatively. Interpolation uses full-clip context and is not claimed causal; Tab3 causal pipeline is unchanged. New GPU F1/robustness improvement UNVERIFIED; do not select the clean arm based on observed test results. Keep595/149/749,3seeds and validation-only selection.
Notebook02 now streams logs and always writes notebook02_diagnostics.zip. Per-run UUID tokens bind CLI reports to the current notebook run, avoiding stale-file acceptance and filesystem timestamp rounding. Fresh completed quality-fail exit2 is packaged with statusFAIL/winner=null/completion_statusTRAINING_COMPLETED_GATE_FAIL and explicit per-seed veto reasons; Kaggle execution may complete while scientific Gate remains FAIL. Other exit codes, missing/stale reports and runtime errors still raise. Old untracked FAIL JSON/ONNX remain untouched.
Version5 repair verification: Python310 Tab1/Tab3 suite37 passed, zero skips (4 exporter warnings); .venv34 passed/3 skipped (torch absent). Synthetic3-seed fit, numerical ONNX parity, zero-confidence geometry invariance, per-seed veto reasons and simulated fresh-GateFAIL/runtime-error/stale-report packaging PASS. Tab1 smoke595/149/749 and docs all5 stages PASS. No new cloud training performed.


Current Notebook03 execution mode (2026-12-11, user override): RUN_FULL_TRAINING=True by default; Save & Run All launches the full training sweep directly. Separate smoke/model-export/GPU-memory preflight calls are removed from the notebook. Keep GPU-required guard, training data assertions, diagnostics-on-failure and trained export parity. This supersedes historical preflight-only scheduling below. Notebook02 remains full training; Notebook04 training mode is unchanged. Architecture provenance and real-laptop latency acceptance are unchanged; a full run is not a promise of completed Gate C. Actual T4 execution/results remain UNVERIFIED.
Direct-full-run verification: Notebook03 cells compile, default True and --train present, no standalone preflight/smoke calls; diagnostics and parity assertion retained. Python310 Tab2 ONNX/rules22 passed (5 tracer warnings); docs stage-all PASS. No cloud training launched locally.


Tab1 reporting contract (2026-12-11): Notebook02 displays mean +/- sample SD (ddof1) across three optimization seeds for validation/test Macro-F1, Neutral recall and both Ablation1 training arms. JSON retains mean/ci95_half and adds sd/n/ci_method/uncertainty_note. For3 seeds the existing t(df2) CI describes the seed-run mean conditional on the fixed dataset/split/training recipe and independent seed runs; it is NOT a participant-clustered or population-generalization CI. With fewer than2 runs SD/CI are null, not zero-certainty estimates. Keep frozen595/149/749 and validation-only model selection unchanged. Participant independence and new GPU outcomes remain UNVERIFIED; these reporting changes do not resolve absent participant mapping.
Reporting verification: Python310 + isolated ONNX/ORT Tab1/Tab3 suite32 passed, zero skips (6 exporter warnings); .venv29 passed/3 skipped because torch absent. Known-value sample-SD/CI, non-estimable single-run statistics, notebook display execution and synthetic3-seed training report PASS. Tab1 smoke595/149/749 and five-stage docs verifier PASS; both frozen split files unchanged. No GPU retraining or new benchmark claim.


## Current Tab1 protocol — sequence-level evaluation (2026-12-11)
User accepts the released metadata as-is; no author email or external approval is required to run Notebook02. This supersedes historical subject-map training blockers below. Default `--validation-unit sequence`: official 744 TRAIN_SET -> frozen 595 fitting /149 validation (seed2026); keep official749 TEST_SET unchanged. Class counts (Negative/Neutral/Positive): fitting477/59/59, validation119/15/15, test204/126/419. Committed `splits/Scoliosis1K_sequence_validation.json` records IDs and official source SHA256; CLI rejects manifest drift before training. Checkpoints, seeds and candidate selection use internal validation only; all three seeds and quality-floor checks remain required. Genuine participant grouping is unavailable: participant independence remains UNVERIFIED / NOT_ESTABLISHED, an accepted limitation rather than a training prerequisite. Do not infer participant identity from sequence ID or pose similarity; do not claim clinical validation or generalization to unseen participants. Optional `--validation-unit subject --subject-map ...` still enforces real group separation. Training may proceed under the sequence-level research protocol; new GPU accuracy and trained-model laptop acceptance remain UNVERIFIED until measured.


## 1. CPU-Friendly Topology & Decision Gates (`< 35 ms/frame`)

Heavy training executes on **GPU Cloud (Colab / Kaggle T4)**. Deployment exports models via **`ONNX Runtime`** paired with the **`Gate B`** real-time webcam extractor (`MediaPipe` vs `RTMPose-t/s` benchmarked end-to-end including detector/tracker on a **real office laptop CPU**) targeting **`< 35 ms/frame`** (`>= 28–30 FPS`).

```mermaid
flowchart LR
    CAM["Webcam Stream / Clip / Static Photo"] --> CORE["Pass 1 Live & Pass 2 Post-Capture: Gate B (MediaPipe or RTMPose) -> COCO-17 + One-Euro Filter"]
    CORE --> QG["Unified QualityGate (Selective Prediction: Abstain -> Hãy chụp lại)"]
    QG --> T1["Tab 1: Steps 1-3 Rules + Gate A ONNX Gait Model (DRF / CTR-GCN-lite / ST-GCN-lite)"]
    XRAY["Uploaded Digital / Recapture X-Ray"] --> PII["Rule OpenCV Top-Hat Auto-PII (<5ms) + CLAHE + QualityGate"]
    PII --> T2["Tab 2: Gate C ONNX 68-Landmark Model (HRNet-W18 / RTMPose-s/m) + Film Scope Gatekeeper + Cobb/CSVL"]
    QG --> T3["Tab 3: Causal Residual Calibrator (Gate B MP4 2D -> 3D MoCap, No Transformer) + 6-Exercise FSM + .webm Loops"]
    T2 -. "3-Tier Cobb Gate (<25 / 25-40 Warn / >=40 Lock)" .-> T3
    T1 --> PROF["Local SpineProfile + Tab 1-2 Reconciliation + Async Queue"]
    T2 --> PROF
    T3 --> PROF
    PROF --> ADV["Deterministic Vietnamese fpdf2 PDF + Template Fallback Advisor"]
```

---

## 2. Canonical Repository Layout

```text
PoseBalance/
├── AGENTS.md                       # [BUILT] Guardrails 1-9 (including Doc-First Rule 9)
├── .venv/                          # [BUILT] Python 3.12.10 env (mediapipe==1.3.0, onnxruntime==1.32.0, opencv, fastapi, fpdf2)
├── docs/                           # [BUILT] Strictly 5 core docs + superpowers/plans/POSEBALANCE_MASTER_PHASE_PLAN.md
│   ├── CONTEXT.md
│   ├── PRD.md
│   ├── TECH_ARCHITECTURE.md
│   ├── EXPERIMENTS_AND_METRICS.md
│   └── WORKFLOWS.md
├── scripts/                        # [BUILT] Audit, verification, CPU benchmark, and Cloud T4 training scripts
│   ├── verify_docs.py              # [BUILT] Anti-drift docs/splits verifier (Stages 1-5)
│   ├── benchmark_cpu_env.py        # [BUILT] Host environment probe
│   ├── eda_audit_all.py            # [BUILT] Phase 0 3-dataset audit + frozen manifests
│   ├── benchmark_gate_b.py         # [BUILT] Phase 0 single-clip MediaPipe latency probe
│   ├── benchmark_gate_b_rtmpose.py # [BUILT Phase 1] 4-slice Pass 1/Pass 2 Gate B comparison harness
│   ├── train_tab1_cloud.py         # [BUILT Phase 2] Gate A + Ablation 1 Colab/Kaggle T4 trainer & ONNX exporter
│   ├── train_tab2_cloud.py         # [BUILT Phase 3] Gate C + Ablation 2 Colab/Kaggle T4 trainer (--smoke-test PASS)
│   ├── extract_rehab24_gate_b.py   # [BUILT Phase 4] REHAB24-6 130-video Gate B extractor (--dry-run PASS)
│   └── train_tab3_cloud.py         # [BUILT Phase 4] LOSO/Cross-View causal residual trainer (--smoke-test PASS)
├── splits/                         # [BUILT] Frozen JSON splits & verified Phase 0-1 reports
│   ├── Scoliosis1K_118.json        # [BUILT] Official OpenGait 744/749 split
│   ├── aasce_group_splits.json     # [BUILT] Patient-grouped 384/97 + 5-Fold split (0 patient leak)
│   ├── rehab24_splits.json         # [BUILT] 10-subject LOSO + Cross-View manifest (15 erroneous flagged)
│   ├── eda_summary.json            # [BUILT] Full disk audit output
│   ├── gate_b_mediapipe_probe.json # [BUILT Phase 0] First 4-core office laptop CPU probe
│   └── gate_b_comparison.json      # [BUILT Phase 1] 4-slice Gate B lock (MediaPipe full_max640_p1)
├── models/
│   ├── mediapipe/                  # [BUILT] pose_landmarker_lite.task & pose_landmarker_full.task
│   ├── rtmpose/                    # [BUILT] Apache-2.0 det_yolox_tiny.onnx, pose_rtmpose_t.onnx, pose_rtmpose_s.onnx + models_manifest.json
│   ├── tab1_gait.onnx              # [PENDING Kaggle Batch] Exported by train_tab1_cloud.py (Gate A)
│   ├── tab2_xray_68lm.onnx         # [PENDING Kaggle Batch] Exported by train_tab2_cloud.py (Gate C)
│   └── tab3_angle_calib.onnx       # [PENDING Kaggle Batch] Exported by train_tab3_cloud.py (Causal W=21, D=24)
├── src/
│   ├── core_vision/                # [BUILT Phase 1] mediapipe_coco17.py, one_euro.py, geometry_utils.py, mediapipe_tasks_runner.py, rtmpose_onnx_runner.py, person_tracker.py, quality_gate.py
│   ├── tab1_gait/                  # [BUILT Phase 2] posture_fsm.py, static_photo.py, gait_preprocessor.py, gait_inference.py
│   ├── tab2_xray/                  # [BUILT Phase 3] pii_redactor.py, scope_gatekeeper.py, cobb_solver.py, landmark_inference.py
│   ├── tab3_coach/                 # [BUILT Phase 4] angles_2d.py, exercise_fsm.py, safety_guardrails.py, set_analytics.py, calibrator.py
│   └── advisor/                    # [PLANNED Phase 5] SpineProfile, reconciliation card, fpdf2 PDF, async Vietnamese template fallback
├── web/                            # [PLANNED Phase 5] FastAPI + WebSocket 3-Column UI + pre-rendered 480x480 .webm loops (`static/assets/anatomy_loops/`)
└── tests/                          # [BUILT Phases 1-4] test_core_vision.py, test_quality_gate.py, test_tab1_{rules,onnx}.py, test_tab2_{rules,onnx}.py, test_rehab24_loader.py, test_tab3_{safety,onnx}.py, test_set_analytics.py
```

---

## 3. Subsystem Design & Locked Architecture Decisions

### 3.1. Shared Real-Time Vision Core (`src/core_vision/`) — **Gate B (`Phase 1` — `LOCKED`)**
- **Candidates & Empirical Head-to-Head Lock:** `MediaPipe` (`mediapipe==1.3.0` via `MediaPipeTasksRunner` wrapping `mp.tasks.vision.PoseLandmarker` in `VIDEO`/`IMAGE` modes on XNNPACK CPU → `COCO-17` with `left_ear=3` & `right_ear=4`) vs `RTMPose-t/s` (`RTMPoseOnnxRunner` running official OpenMMLab Apache-2.0 `det_yolox_tiny.onnx` + `pose_rtmpose_t.onnx` / `pose_rtmpose_s.onnx` on `onnxruntime==1.32.0` CPU with letterbox `416×416` + `top_down_affine` `192×256` SimCC). Under `splits/gate_b_comparison.json` across 4 `REHAB24-6` clips (`max_side=640`, `65` consecutive frames drop `5` warmup, peak RSS `678.54 MB`):
  - **Pass 1 Winner:** **`MediaPipeTasksRunner(model_variant="full", num_poses=1)`** (`20.716 ms` mean [`48.271 FPS`], `20.032 ms` median, `28.347 ms` max p95, `1.0` det, lowest RMS jitter `0.001796 -> 0.000705`, `rubric_pass = true`), with `model_variant="lite", num_poses=1` (`16.720 ms` / `59.809 FPS`) as high-headroom fallback and `model_variant="full", num_poses=2 + PersonTracker` (`32.995 ms` mean / `42.679 ms` p95 [`30.307 FPS`]) for Pass 2 `extra_person=3` isolation.
  - **`RTMPose-t/s + YOLOX-tiny` Result:** `K=1` detection failed (`80.050–80.211 ms` mean [`~12.5 FPS`]); `K=5` stride cut mean (`22.700 ms` `-t` / `25.582 ms` `-s`) **but failed `p95 < 45 ms`** (`94.970 ms` p95 `-t` / `77.321 ms` p95 `-s`) due to `YOLOX-tiny` frame spikes and higher raw jitter (`0.00646–0.00731`). Both apply **`Confidence-Weighted One-Euro Filter`**.
- **Primary-Person Tracking (`person_tracker.py`) & `QualityGate` (Provisional Thresholds):** Maintains target subject identity across `extra_person=3` frames via largest central bounding box + IoU association across consecutive frames (`landmarks_to_bbox` for visible landmarks + padding). Pass 1 targets **median `< 35 ms/frame` AND mean `< 35 ms/frame` (`p95 < 45 ms/frame`)**; Pass 2 runs post-capture (`1–3s`) with `QualityGate` (provisional Laplacian blur, `luma [55, 225]`, core joint visibility `>= 0.85`, margin clipping `[0.03, 0.97]` returning `"Hãy chụp lại"`).
- **Remaining Cross-Phase Checks:** Verify `PAV` alignment across `20–30` volunteers in Phase 5, full WebSocket E2E RAM/latency, and downstream `Macro-F1` sensitivity once Phase 2 `Gate A` trains.

### 3.2. Tab 1 — Static Rules & Dynamic Gait (`src/tab1_gait/`) — **Gate A (`Phase 2`)**
- **Static Rules (`Steps 1–3` + Static Photo):** Torso-normalized `SHD_norm`, `PHD_norm`, `Trunk Tilt` (`degrees`), `Craniovertebral Angle` (`Ear–Shoulder` using verified `COCO-17` `left_ear`/`right_ear`), and `90° Side Forward Bend` (`Shoulder–Hip–Knee`) avoiding rear-view self-occlusion (`never cm` or `mm`). Both webcam Steps 1–3 and static photo uploads run `QualityGate` before output.
- **Dynamic Gait (`Gate A` Candidates):** Step 4 accepts live short webcam walking or an uploaded `5–10s` walking clip (`0°/180°` views). Training (`train_tab1_cloud.py`) and ONNX runtime (`gait_preprocessor.py`) share identical **torso-centered, torso-length-normalized keypoint preprocessing** (eliminating raw pixel scale `[-50, 781]` vs `[0, 1]` webcam mismatch) + `[0, 1]` confidence clipping. Compares default **`DRF`** (`Skeleton Maps` + `PAV`) vs **`CTR-GCN-lite`** vs **`ST-GCN-lite`** on `splits/Scoliosis1K_118.json` (`744` train / `749` test corresponding to paper's `745/748` spec, weights `[0.4161, 3.3514, 3.3514]`, seed `42`). Robustness ablations target keypoint noise/dropout and `ViTPose -> Gate B` domain shift (`Ablation 1`).

### 3.3. Tab 2 — Spinal X-Ray Cobb & Convexity (`src/tab2_xray/`) — **Gate C (`Phase 3`)**
- **Backbone Candidates (`Gate C`) & Data Strategy:** **`HRNet-W18`** (heatmap) vs **`RTMPose-s/m`** (`SimCC`), evaluated under `5-Fold` CV on `384` real `AASCE` train scans and tested on the frozen patient-grouped holdout `splits/aasce_group_splits.json` (`97` untouched real scans from `481` local images, `0` patient overlap — locked primary benchmark since `aasce19.grand-challenge.org/Data/` returns `Forbidden` and `spineweb.digitalimaginggroup.ca` is `NXDOMAIN`; `128`-val evaluated separately only if granted). **`Spinal-AI2024`** (`20,000` synthetic/self-generated AP scans) is designated strictly as an **optional post-baseline pretraining ablation (`Ablation 2B`)** evaluated on the untouched `97` real clinical holdout (never replacing real `AASCE` evaluation). Audits landmark `63` (`max_y_norm = 1.0245`) clamped to `[0, 1]`; prohibits mixing `Zenodo 10.5281/zenodo.4413665` into training loss while its license remains `UNVERIFIED`. **`YOLO11n-Pose`** serves strictly as baseline comparator, NEVER primary.
- **Strictly Rule-Based Safeguards (No 4th DL Model):**
  - *`Auto-PII Redaction`:* Deterministic OpenCV Morphological Top-Hat + Connected Components text-region detector on outer margin border strips (`top 8%`, `bottom 6%`, `left 6%`, `right 6%`, `< 5 ms`, zero DL OCR) blurring names, DOBs, IDs, plus synthetic-margin precision/recall unit verification and manual brush refinement on UI.
  - *`CLAHE` + `Phone-Captured` Simulation + Clinical Cobb Formula:* Primary workflow accepts direct digital X-ray uploads (domain-matched to `AASCE`); secondary phone-captured uploads apply `CLAHE` + `QualityGate` abstention (`"Hãy chụp lại"`) paired with `Phone-Captured` augmentation (`±15°` tilt, glare, sensor noise). Algebraic Cobb computes endplate vector angles across top/bottom vertebra pairs partitioned into `PT`, `MT`, `TL/L` (never direct Cobb regression), plus `CSVL` plumb line anchored strictly on **`L5` bottom endplate / center midpoint [indices 64–67]** (since `68` `T1–L5` landmarks contain no `S1`) to determine **`Lồi Trái`** / **`Lồi Phải`** (`AP` `L`-marker convention) + `convexity_arrow_vector`.
  - *`Film Scope Gatekeeper` (Strict 3-State Enum):* Emits `FULL_SPINE_OK` (`>= 12` valid vertebrae with `L1–L5` coverage), `PARTIAL_REGIONAL_ONLY` (`6..11` consecutive vertebrae at `conf >= 0.70` with plausible spacing → renders local non-diagnostic tilt warning, NEVER passed to Tab 3), or `CHEST_INCOMPLETE` (`< 6` vertebrae or missing thoracic/lumbar chain → triggers `QualityGate` `"Hãy chụp lại phim toàn trục cột sống"`).

### 3.4. Tab 3 — Causal 2D-to-3D Calibration & `REHAB24-6` Coach (`src/tab3_coach/`)
- **Domain-Matched Training Data (`REHAB24-6`):** Extracts 2D `COCO-17` inputs directly from the `130` `30fps` MP4 videos (`Camera17-30fps.mp4` `1920×1080` and `Camera18-30fps-transposed.mp4` upright `1080×1920` [`0°` extra rotation, all `65/65` recordings matched with documented tail clipping, `373,066` total frames]) using **`MediaPipeTasksRunner(model_variant="full", num_poses=2)` + `PersonTracker`** when `extra_person==3` (`63` reps) — keeping `2d_joints.zip` strictly as **Oracle-2D** (`11.1910° MAE / 19.2378° RMSE` raw baseline across `126,808` clean frames) — aligned against `30fps` **`3D MoCap`**, masking all **`15` full repetitions marked `mocap_erroneous = 1`** (`11` in Ex3, `4` in Ex6 in `PM_113`/`PM_121`) via `loss_weight = 0` from calibration loss while reporting downstream rep-correctness `F1` across **`1,057` clean-MoCap reps**.
- **Causal Architecture Constraint:** Compact causal sliding-window (`W = 21`, `D = 24` `[9 angles/180, 9 vis confidences, 6 exercise one-hot]`, zero future lookahead) residual network (**`Residual MLP`** / `Causal TCN` / small unidirectional `GRU` — explicitly **NO Transformer**) predicting residual $\Delta\theta_t$ over the `9` strictly **2D-observable joint angles** (`left/right elbow, shoulder, hip, knee` + `trunk_tilt_deg`, zero axial rotation).
- **`Kinematic State-Machine`, `Smart Mirror 3-Column UX` (`WorkoutSetTracker`), `3D Anatomy .webm Loops` & `Safety Guardrails`:** Supports all `6` verified `REHAB24-6` exercises (`1: Arm Abduction`, `2: Arm V-W`, `3: Elevated Push-ups [90° profile]`, `4: Leg Abduction`, `5: Leg Lunge`, `6: Squats`). Instead of real-time WebGL (`Three.js` removed to protect CPU/RAM), Tab 1 (`4` steps) and Tab 3 (`6` exercises) render a **3-Column layout**: Left panel plays offline pre-rendered `480×480` `3–4s` `.webm` 3D Anatomy Motion Loops (`<video autoplay loop muted playsinline>` mapped via `web/static/assets/anatomy_loops/<id>.webm` from `REHAB24-6` `3d_joints.zip` and Tab 1 skeleton keyframes + `0°`/`90°` camera cues); Center panel renders live COCO-17 skeleton, angle pill-badges (`°`), corrective arrows, and `Rep X/Y · đúng A · sai B`; Right panel renders numbered `① ② ③` checkpoint cards (`XANH/ĐỎ/XÁM`). Runs `< 0.5 ms` `set_analytics.py` (`WorkoutSetTracker`: `10–15 Hz` Left/Right waveform, asymmetric `1`-hand-up/`1`-hand-down `2.0s` gesture, `Chart.js` Post-Set Summary); enforces unscreened fallback (`cobb_max_deg = null` -> `UNSCREENED_NORMAL` with persistent reminder) plus 3 screened Cobb tiers (`< 25°` `NORMAL`, `25°–40°` red warning banner `WARNING_BANNER`, `>= 40°` hard lockout `LOCKED` via **`cobb_lock_threshold_deg = 40.0`**), and warns against deep `Yoga` spinal twists / asymmetric routines.

### 3.5. Asynchronous Vietnamese AI Advisor, `SpineProfile` & Offline PDF (`src/advisor/`)
- Bounded background queue (`queue.Queue` / `asyncio.Queue`) off the vision thread; persists local `SpineProfile` records linking Tab 1 ↔ Tab 2 reconciliation (software-correctness check only), exports deterministic Vietnamese PDF reports via `fpdf2`, and defaults to deterministic Vietnamese **`template fallback`** grounded in Tab 1–3 JSON metrics and disclaimers.

### 3.6. Optional Non-Blocking Post-Week-1 Pilot (`Gate D` — Excluded from 7-Day Sprint)
- Strictly excluded from 7-day MVP sprint and non-blocking to core 3-Tab ONNX deliverables (`Phase 5 — Branch 5D`): optional pretrained monocular depth candidate (`Depth Anything V2` specs, `Apache-2.0` vs variant license, `INT8` size, and CPU latency remain **`UNVERIFIED`** until locally audited) paired with back-plane fitting and calibration pads (`n ~ 10–15`). Requires a **written preregistration file BEFORE any volunteer data collection** specifying hypothesis, threshold (`ICC >= 0.75`), statistical analyses (`ICC`, `Bland–Altman` vs inclinometer, and `Spearman` dose-response across `3` trunk-rotation levels on `3` team members), and stop/kill-switch (acknowledging low sample statistical power; drops cleanly back to core PoseBalance if failed).

---

## 4. Typed JSON Interface Contracts

### `PoseFrameCOCO17` (`src/core_vision/`)
```json
{
  "schema": "PoseFrameCOCO17",
  "extractor_backend": "gate_b_selected",
  "frame_index": 142,
  "timestamp_ms": 4733.2,
  "latency_ms": 22.8,
  "keypoints": [
    {
      "id": 5,
      "name": "left_shoulder",
      "x_norm": 0.421,
      "y_norm": 0.312,
      "confidence": 0.96
    }
  ],
  "filter_mode": "one_euro_confidence_weighted"
}
```

### `StaticPostureOutput` (`src/tab1_gait/` Steps 1–3 & Static Photo)
```json
{
  "schema": "StaticPostureOutput",
  "input_mode": "static_photo_rear",
  "shd_norm": {
    "value": 0.048,
    "unit": "normalized_ratio"
  },
  "phd_norm": {
    "value": 0.031,
    "unit": "normalized_ratio"
  },
  "trunk_tilt": {
    "value": 3.4,
    "unit": "degrees"
  },
  "craniovertebral_angle_deg": 48.5,
  "side_forward_bend_angle_deg": 86.2,
  "disclaimer": "Non-diagnostic geometric estimate; does not replace physician diagnosis."
}
```

### `GaitScreeningOutput` (`src/tab1_gait/` Step 4 Gate A ONNX)
```json
{
  "schema": "GaitScreeningOutput",
  "model": "tab1_gait.onnx",
  "backbone_candidate": "DRF",
  "sequence_frames": 120,
  "mean_shd_norm": 0.044,
  "mean_phd_norm": 0.029,
  "mean_trunk_tilt_deg": 2.9,
  "unit_policy": "normalized_ratio_and_degrees_only",
  "predicted_class": "Neutral",
  "probabilities": {
    "Negative": 0.24,
    "Neutral": 0.58,
    "Positive": 0.18
  },
  "disclaimer": "Non-invasive screening indicator only; clinical exam required for diagnosis."
}
```

### `XRayCobbOutput` (`src/tab2_xray/` Gate C ONNX + Rule Guards)
```json
{
  "schema": "XRayCobbOutput",
  "model": "tab2_xray_68lm.onnx",
  "pii_redaction_applied": true,
  "redacted_regions_count": 3,
  "film_scope_status": "FULL_SPINE_OK",
  "detected_vertebrae_count": 17,
  "landmarks_68_present": true,
  "cobb_angles_deg": {
    "proximal_thoracic": 8.1,
    "main_thoracic": 18.7,
    "thoracolumbar_lumbar": 11.4,
    "cobb_max": 18.7
  },
  "convexity_direction": "Lồi Phải",
  "csvl_apex_offset_norm": -0.142,
  "convexity_arrow_vector": {
    "start_xy": [0.51, 0.44],
    "end_xy": [0.62, 0.44]
  },
  "technical_simulation_notice": "Technical Cobb estimate only; phone-captured inputs not clinically validated."
}
```

### `ExerciseCoachOutput` (`src/tab3_coach/` Causal Residual + `REHAB24-6` FSM)
```json
{
  "schema": "ExerciseCoachOutput",
  "dataset_grounding": "REHAB24-6",
  "exercise": "Arm V-W",
  "cobb_warning_threshold_deg": 25.0,
  "cobb_lock_threshold_deg": 40.0,
  "safety_tier": "NORMAL",
  "exercise_locked": false,
  "observable_2d_angle_deg": 141.2,
  "calibrated_3d_angle_deg": 147.6,
  "axial_rotation_predicted": false,
  "fsm_state": "HOLD_PEAK",
  "valid_rep_count": 6,
  "active_error_joints": [],
  "safety_guardrail_flags": [],
  "latency_ms": 24.8
}
```

### `AdvisorPayload` (`src/advisor/` Background Worker)
```json
{
  "schema": "AdvisorPayload",
  "execution_mode": "asynchronous_background",
  "fallback_policy": "deterministic_vietnamese_template",
  "source_tab": "tab2_xray",
  "cobb_max_deg": 18.7,
  "convexity_direction": "Lồi Phải",
  "used_template_fallback": false,
  "advisor_summary_vi": "Góc Cobb ước lượng kỹ thuật là 18.7 độ (Lồi Phải). Kết quả chỉ mang tính tham khảo kỹ thuật, bạn cần mang phim gốc đến bác sĩ chuyên khoa Chấn thương Chỉnh hình để xác nhận.",
  "disclaimer_vi": "Công cụ sàng lọc và hỗ trợ vận động, không thay thế bác sĩ."
}
```

### `QualityGateResult` (`src/core_vision/quality_gate.py` — Selective Prediction)
```json
{
  "schema": "QualityGateResult",
  "domain": "webcam_pose",
  "accepted": false,
  "quality_score": 0.41,
  "blur_laplacian_var": 38.2,
  "mean_luma": 44.5,
  "visible_core_joints_ratio": 0.72,
  "rejection_reasons": ["LOW_LIGHTING", "PARTIAL_BODY_CLIPPED"],
  "user_prompt_vi": "Hãy chụp lại: thiếu sáng và hông/chân bị cắt khỏi khung hình.",
  "can_proceed_with_fallback": false
}
```

### `SpineProfilePayload` (`src/advisor/` Local Profile & Reconciliation)
```json
{
  "schema": "SpineProfilePayload",
  "profile_id": "local_session_001",
  "tab1_screening": {
    "gait_class": "Neutral",
    "shd_norm": 0.048,
    "phd_norm": 0.031
  },
  "tab2_xray": {
    "cobb_max_deg": 18.7,
    "convexity_direction": "Lồi Phải",
    "safety_tier": "NORMAL"
  },
  "tab1_tab2_reconciliation": {
    "comparable": true,
    "agreement_state": "CONSISTENT",
    "software_note_vi": "Hai kết quả cùng ở mức theo dõi nhẹ; thẻ đối chiếu chỉ kiểm tra đồng nhất giao diện và không khẳng định giá trị lâm sàng."
  },
  "pdf_report_path": "exports/spine_profile_local_session_001.pdf",
  "disclaimer_vi": "Hỗ trợ sàng lọc, bác sĩ xác nhận kết quả cuối cùng."
}
```

### `SetSummaryPayload` (`src/tab3_coach/set_analytics.py` — Smart Mirror Summary)
```json
{
  "schema": "SetSummaryPayload",
  "exercise": "Arm V-W",
  "total_reps": 8,
  "set_duration_s": 24.0,
  "avg_sec_per_rep": 3.0,
  "peak_left_deg": 164.0,
  "peak_right_deg": 168.0,
  "asymmetry_pct": 2.38,
  "fatigue_pct": 17.0,
  "per_rep_duration_s": [2.7, 2.8, 2.9, 3.0, 3.0, 3.1, 3.2, 3.3],
  "waveform_sample_hz": 12.0,
  "waveform_history": [
    {"t": 0.0, "l_deg": 18.2, "r_deg": 19.0}
  ],
  "common_form_errors": [],
  "gesture_trigger": "ASYMMETRIC_ONE_HAND_OVERHEAD_2S"
}
```


Retraining repair (2026-12-11, Phase 2): temporal-bin/velocity DRF research variant and real COCO-17 spatial graph + temporal convolutions replace flattened CNN comparators; these are compact research variants, not claimed reproductions of published architectures. Internal validation selects checkpoints/seeds and Gate A candidate; default internal validation is sequence-stratified under the current protocol; real participant grouping is optional and not established. Test cannot select seeds; test metrics only veto acceptance: mean Macro-F1 must exceed train-majority test baseline and every seed must have nonzero class recalls. Both Ablation 1 arms use all configured seeds (default three), with t-based 95% CI for three seeds. Normalization remains identical at training/inference. New GPU accuracy, ONNX parity and laptop latency remain UNVERIFIED until run.


Phase 4 targeted audit repair (2026-12-11): Notebook 04 resolves nested cache ZIPs and checks exact 65 c17 + 65 c18 recording names. Training excludes invalid cached frames as well as all 15 erroneous MoCap intervals; metrics report all/clean view-repetition F1 separately with abstentions. Cross-View now uses 10 held-subject folds in each direction (20 fits/seed), explicitly different from within-subject camera transfer. Validate subject/recording separation before every fit. Transfer only minibatches to GPU, release fold models and CUDA cache, reset eval after ONNX export. Local verification pending; GPU improvement, export parity and deployment latency UNVERIFIED. Full source-bundle host RAM and full 3-seed T4 runtime remain UNVERIFIED; no automatic Kaggle quota guarantee.


Local verification (2026-12-11): Python310 forward/backward/shape PASS for Tab1 DRF (427043 params), CTR-GCN-lite (440341), ST-GCN-lite (436915), and Tab3 residual_mlp (163418), causal_tcn (29961), small_gru (42825); Tab3 masked minibatch training PASS. Both .venv smoke commands PASS (Tab1 744/749; Tab3 1072/15/1057, Oracle MAE 11.191047668457031 degrees / RMSE 19.237756729125977 degrees). Requested pytest initially failed because tests/test_tab3_rules.py was absent; added deterministic boundary/locking regression tests. Latest four-file suite: 23 passed, 2 parity tests skipped (.venv lacks torch); --basetemp=.pytest_cache/tab13_tmp avoids restricted system-temp access. Notebook04 nested cache ZIP discovery + raw-folder ZIP staging tested with synthetic filenames, not the actual Kaggle cache contents. Repo/docs search reconfirms no verified Scoliosis1K subject map; README calls folders Identity but 1493 sequence IDs vs 1050 reported subjects cannot establish grouping. Historical subject-map blocker superseded by the current approved sequence-level protocol. New trained-model ONNX parity, CPU deployment latency, full T4 training runtime/results remain UNVERIFIED. Tab3 primary data/cache are checked before training; within-subject Cross-View numbers are not comparable with the new subject-disjoint protocol.

Historical verification limit (superseded by isolated TEMP verification below): Python310 lacked ONNX/ORT; attempts to install isolated export dependencies failed with filesystem PermissionError, so new-model numerical ONNX parity remains UNVERIFIED. No existing untracked trained artifact was overwritten or staged.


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


Verified downloaded-run audit (2026-12-11): Notebook02 phanphat/notebook09a04c66de checked out ad5d708; its gate_a_results.json is byte-identical to the old untracked local report. DRF Macro-F1 0.2243 +/- 0.0835 (old reported normal CI), CTR-GCN-lite 0.1427 (all Negative), ST-GCN-lite 0.1954 +/- 0.0231; this run fails the requested test-majority reference 0.23915525114155253 and nonzero-per-class-recall requirement. Corrected a residual acceptance-floor bug: previous repaired code used only train-majority 0.14270724029380902. Both baselines are now reported distinctly; test-majority is only a veto after validation-only selection. Historical Notebook03 log C:/Users/TanPhat/Downloads/download_6_52.txt confirms checkout eb28dbe, SimCC-s/m CUDA OOM (2.12/3.19 GiB allocation requests), HRNet 15 CV runs then export parity failure 28.4388370513916; these precede commits 6d14c3f and b8aee4c. Historical logged metrics remain subject to the old metric/augmentation bugs and are not comparable to corrected metrics. Mapping search: seven local ZIP catalogs, official OpenGait README and its four sequence partitions, and approved papers [1]/[2] reveal no participant table; folder 'Identity' is not proof of a 1493-sequence to 1050-participant mapping. Subject-disjointness remains UNVERIFIED; obtain anonymized IDs from dataset administrators, do not infer them from folder order or gait similarity.


### Downloaded Kaggle evidence, superseding pre-download uncertainty (2026-12-11)
Notebook01 output retrieved using the user-supplied kernel phanphat/notebook4dca1eb60d. Cache ZIP: 31855068 bytes, SHA256 7a72d16e478712f3ea3a1feb716a3b5b7cc1c1202daf8669745b070d65e11c15, CRC PASS; 130 NPZ = 65 c17 + 65 c18, exact expected recording IDs, all required shapes valid, zero NaN/Inf, binary masks, zero_valid=[]; 372980 decoded frames, 372769 valid. Manifest: 30fps, c18 extra rotation 0, 130 entries. Indexed alignment preflight against original 3D/segmentation PASSED both Gate-B and Oracle: 10 subjects, 10 LOSO + 20 subject-disjoint Cross-View folds, all 2144 view-reps (1072*2) retained including 2114 clean view-reps (1057*2); all 15 erroneous repetitions masked in both views. Gate-B clips 6 view-repetition tails: PM_117a rep9 (2 frames/camera), PM_045 rep8 and PM_103 rep24 (1 frame/camera). Oracle clips PM_117a rep9 by 1 frame/camera. Earlier zero-boundary-mismatch claims are superseded; min-length handling is verified, timestamp-level/clinical synchronization is not established by these checks. The nominal 373066 source-frame count must not be confused with decoded cache count. Actual cache/report audit files remain in ignored cache/TEMP, never dataset redistribution. Notebook04 has VERIFIED data preflight for this cache; GPU training outcomes and end-to-end latency remain UNVERIFIED. Mapping search failed to locate a real participant table in the seven local ZIP catalogs or four official OpenGait partitions (only TRAIN_SET/TEST_SET sequence lists); papers [1]/[2] confirm multiple sequences per participant. The former subject-disjoint training blocker is superseded by the current sequence-level protocol; do not construct synthetic subject IDs.

Artifact-audit verification: relevant Python310 Tab1/Tab3 suite 28 passed, zero skips (4 exporter warnings); actual Gate-B+Oracle preflight confirms complete 2144 view-reps and masks, with reported tail clipping. Acceptance baseline and smoke/report text now consistently distinguish train-majority 0.142707 from test-majority oracle floor 0.239155. Stage-all documentation verification PASS. No new full GPU training has been executed.


Action closure plan (2026-12-11): WORKFLOWS and Master Phase Plan now contain a prioritized resolution checklist with owner, next action, exit evidence and contingency; prepared anonymized-mapping request (draft only; no email sent), a proposed 2-working-day decision point after sending, and an explicitly unapproved sequence-level exploratory fallback. Subject-disjointness is not waived. Notebook03 identified as phanphat/notebook65a5cd1486; trained checkpoint output retrieval is in progress. Added --gpu-preflight and automatic Notebook03 two-step AdamW/AMP probe at batch8, recording allocated/reserved/total VRAM and device name to gate_c_gpu_preflight.json before full CV. CPU helper paths are explicitly labeled CPU-only; lack of CUDA cannot become GPU VERIFIED. No new cloud training has been launched by these changes. Official RTMPose integration and measured trained-model CPU acceptance remain owned implementation/measurement tasks, not passive audit flags.

GPU-probe refinement: count two successful AdamW updates, allowing at most ten AMP scale-adaptation attempts; record attempts/skips instead of treating normal GradScaler warmup overflow as an immediate model failure. CPU path must complete exactly two finite updates; actual VRAM is never inferred from the CPU test.


Trained-artifact recovery closed (2026-12-11): located actual HRNet checkpoint in Notebook03 phanphat/notebook65a5cd1486 output. Downloaded checkpoint 45454701 bytes, SHA256 5351c78693e356609facf94c26b7ef76dd0eaa3662c771825fd122a8ac4bcdb6. Strict compatible state load and current decoder-embedded export PASS: random-input max_abs_diff 1.1920928955078125e-06; three real train-image parity errors [1.3113021850585938e-05,1.2874603271484375e-05,2.467632293701172e-05], all <=1e-4. Recovery report/model live in results/historical/nb3-hrnet-recovery/, not committed or copied over final production artifact. This closes technical trained-checkpoint export recovery; old augmentation/metrics are still not corrected final training evidence. The recovered-model CPU diagnostic was 404.48444 ms/image at four ORT threads, which FAILS the 35 ms budget for this configuration; resolution/approved-backbone/quantization profiling is now an explicit action with CV accuracy checks, not a claim of acceptance. Do not repeat an expensive full HRNet sweep as a substitute for that latency decision. The top of WORKFLOWS and Master Phase Plan contains the current executable checklist and fallback approval path.

Notebook03 now defaults to RUN_FULL_TRAINING=False: Save & Run All collects CPU/export and actual two-step GPU memory evidence, then packages tab2_preflight_outputs.zip without launching full CV. The notebook labels this PREFLIGHT_ONLY; after the report and architecture/latency checklist are reviewed, explicitly set the flag True to run full training. This operational switch prevents spending the whole T4 session to discover a startup/memory issue. Syntax and no-training guard verified locally; T4 execution itself remains the next measured action.

Resolution-plan verification: two dedicated Python310 probe regressions PASS (CPU-only status/optimizer-state path and missing-CUDA rejection); Notebook03 cells compile and preflight-only mode verified not to launch full training. Documentation stage-all and diff whitespace checks PASS. No email sent, no fallback protocol applied, and no T4 job launched in this session. Those are explicit next actions/approval decisions in the checklist rather than implied completed work.


Sequence-protocol verification (2026-12-11): local frozen manifest matches official source SHA256 and indexed labels; 595 fit (477/59/59),149 validation (119/15/15),749 untouched test; zero sequence-ID overlap. Synthetic one-epoch DRF training completed all3 seeds and all4 stress evaluations without any subject map; selected seed matches validation argmax. Four-file Tab1/Tab3 suite: .venv27 passed/3 skipped (torch absent); Python310 with isolated ONNX/ORT30 passed/zero skips,6 exporter warnings. Tab1 smoke PASS; Notebook02 code-cell syntax PASS and explicit CUDA guard enabled. Documentation verifier all5 stages PASS. These checks verify implementation and sequence membership, not participant independence or new GPU accuracy. Notebook02 is ready for a sequence-level Kaggle GPU run; participant-level independence remains UNVERIFIED and no metadata email is planned.
