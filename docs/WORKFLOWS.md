# Agent Workflows & Adjusted 10-Week Execution Playbook — PoseBalance

All team tracks (**Member A**, **Member B**, **Member C**) and AI coding agents (**Antigravity** planning + first-baseline; **Codex** fixes/finetuning + testing) follow these gated workflows strictly under [AGENTS.md](../AGENTS.md) and the single canonical Phase plan [POSEBALANCE_MASTER_PHASE_PLAN.md](superpowers/plans/POSEBALANCE_MASTER_PHASE_PLAN.md).

---

## 0. Live Phase & Gate Status Ledger (Doc-First Rule 9)

**Execution Order (`Gate != Chronological Phase`):** `Phase 0` → `Phase 1 (Gate B)` → `Phase 2 (Tab 1 / Gate A)` → `Phase 3 (Tab 2 / Gate C)` → `Phase 4 (Tab 3)` → `Phase 5 (Platform & Optional Gate D)`. Work strictly one active Phase at a time; never write code before updating specs and never close a Phase without syncing all core docs and passing `verify_docs.py`.

| Phase | Track / Gate | Status | Key Verified Evidence / Exit Gate |
| :--- | :--- | :--- | :--- |
| **Phase 0** | Governance, `.venv` `3.12.10`, 3-Dataset Deep EDA & Frozen Splits | **`DONE` (EDA & Split Lock Verified — Zero Feature Code)** | `splits/Scoliosis1K_118.json` (`744/749`), `splits/aasce_group_splits.json` (`384/97`, `0` leak), `splits/rehab24_splits.json` (`10` LOSO, `30fps` sync), `splits/eda_summary.json` |
| **Phase 1** | Shared Vision Core (`src/core_vision/`) — **Gate B** | **`DONE` (`Gate B Locked`: `MediaPipe full_max640_p1` vs measured `RTMPose-t/s`)** | `splits/gate_b_comparison.json` (`full_p1`: `20.716 ms` mean, `28.347 ms` p95, `48.271 FPS`; vs `RTMPose-t/s` `K=1` `80 ms` / `K=5` p95 `77–95 ms`) + `person_tracker` + `QualityGate` + `RTMPoseOnnxRunner` (`22/22` pytest `[PASS]`) |
| **Phase 2** | Tab 1 Posture & Gait (`src/tab1_gait/`) — **Gate A** | **`CODE COMPLETE — Cloud GPU Pending`** (`Branch 2A + 2B` CPU Tests `PASS`) | Steps 1–3 FSM + Static Photo (`test_tab1_rules.py` `[PASS]`) + `gait_preprocessor.py` + `gait_inference.py` + `scripts/train_tab1_cloud.py` (`Gate A` / `Ablation 1` / ONNX export pending Kaggle T4 batch) |
| **Phase 3** | Tab 2 X-Ray Cobb (`src/tab2_xray/`) — **Gate C** | **`CODE COMPLETE — Cloud GPU Pending`** (`Branch 3A + 3B` CPU Tests `PASS`) | OpenCV Top-Hat PII (`6.439 ms` real `AASCE`), 3-state Gatekeeper, Cobb/`L5-CSVL` (`0.01°` match), `landmark_inference.py`, `scripts/train_tab2_cloud.py --smoke-test PASS` (`384/97`, `Gate C` / `Ablation 2` pending Kaggle T4 batch) |
| **Phase 4** | Tab 3 Calibrator & Coach (`src/tab3_coach/`) — **LOSO / Cross-View** | **`CODE COMPLETE — Cloud GPU Pending`** (`Branch 4A + 4B + 4C` CPU Tests `PASS`) | `angles_2d.py` (`9` 2D angles), `extract_rehab24_gate_b.py` (`--dry-run PASS`), `exercise_fsm.py` (`Ex1..6`), `safety_guardrails.py` (`40°` lock + Yoga), `set_analytics.py` (`< 0.5 ms`), `calibrator.py` (`W=21`, no Transformer, `< 2 ms`), `train_tab3_cloud.py --smoke-test PASS` (`Oracle-2D 11.1910° MAE`; Kaggle GPU batch pending) |
| **Phase 5** | Web Platform (`web/` + `src/advisor/`), `20–30` Volunteers & Optional **Gate D** | **`PENDING` (`Gate D` excluded from 7-day sprint)** | FastAPI + WebSocket 3-Column UI, `SpineProfile`, `480×480` `.webm` 3D Anatomy Loops (`10` clips), PDF report, `< 35 ms/frame` E2E; optional `Gate D` pilot strictly post-preregistration file |

**Pragmatic Sync Tiers (Rule 9):**
- **Tier 1 (Instant Mandatory Sync):** After finishing ANY Phase/Branch milestone, adding/changing a JSON schema contract, changing a frozen split/license status, or recording a Gate benchmark → immediately update `CONTEXT.md`, `TECH_ARCHITECTURE.md`, `EXPERIMENTS_AND_METRICS.md`, `WORKFLOWS.md`, and `POSEBALANCE_MASTER_PHASE_PLAN.md` in the same session → run `python scripts/verify_docs.py --stage all`.
- **Tier 2 (Fast Local Lab Iteration):** While iterating internal bugfixes or hyperparameters inside a single Phase's permitted files, pass unit tests cleanly and roll up the verified result to all 5 docs at Branch/Phase closure.

**Realistic 7-Day Sprint Split vs. Post-Week-1 Scientific Thesis Closure:**
- **Week 1 (7-Day MVP Target):** Complete `Phase 1 (Gate B)` + 3-Tab Web Platform Prototype (`FastAPI + WebSocket + Smart Mirror Chart.js + OpenCV PII + Rule FSMs + fpdf2 PDF`) + Colab/Kaggle T4 Training Scripts (`requirements-cloud.txt`) + 1 baseline ONNX export per tab for verified E2E demo.
- **Week 2+ (Scientific Validation & Capstone Defense):** Execute multi-backbone Gate `A/C` 5-Fold/10-Fold CVs & all 4 Ablations (`T4` runs), confirm external `Zenodo 4413665`/`AASCE` licenses & Grand Challenge `128` response, recruit & test `20–30` volunteers with `Informed Consent`, and optionally run `Gate D`.

---

## 1. Workflow A — Real Laptop Probe & Dataset Audit (`Phase 1 Done → Phase 2 Next`)

1. **Benchmark Real Office Laptop (`Phase 1 Gate B Locked`):**
   - `[DONE in Phase 0]` Provisioned isolated Python `3.12.10` `.venv` via `uv` (`49` packages) and ran initial single-clip `MediaPipe` probe (`splits/gate_b_mediapipe_probe.json`).
   - `[DONE in Phase 1]` Built `PersonTracker`, `MediaPipeTasksRunner`, `RTMPoseOnnxRunner` (`YOLOX-tiny` + `RTMPose-t/s` Apache-2.0 ONNX), and `QualityGate` (`22/22` pytest `[PASS]`); measured 4-slice head-to-head `REHAB24-6` benchmark (`splits/gate_b_comparison.json`, `max_side=640`, consecutive `65` frames drop `5` warmup): locked **`mediapipe_full_max640_p1`** for **Pass 1** (`20.716 ms` mean, `20.032 ms` median, `28.347 ms` max p95, `48.271 FPS`, `1.0` det, lowest RMS jitter `0.001796 -> 0.000705`, `lite_max640_p1` fallback `16.720 ms` / `59.809 FPS`) and **`mediapipe_full_max640_p2`** (`32.995 ms` mean / `30.307 FPS`) for **Pass 2** multi-person extraction, while `RTMPose-t/s + YOLOX-tiny` failed Pass 1 (`K=1`: `80.05–80.21 ms` mean; `K=5`: `77.32–94.97 ms` p95 spikes). Never report desktop CPU timings as deployment metrics.
2. **Tab 1 (`Member A` — `Scoliosis1K-Pose`):**
   - `[DONE]` Fetched official OpenGait partition `splits/Scoliosis1K_118.json` (`744` train = `74/74/596` exact `1:1:8`, `749` test = `419/126/204`, corresponding to paper's `745/748` description; `0` overlap, `447,900` frames verified `0` NaN/Inf; train class weights `[0.4161, 3.3514, 3.3514]`). Subject-disjointness remains `UNVERIFIED` (disclosed in report); strictly obey academic non-redistribution rules.
3. **Tab 2 (`Member B` — `AASCE` Primary + Optional `Spinal-AI2024` `Ablation 2B`):**
   - `[DONE]` Verified `481` local real `EOS` train scans across `248` patient prefixes (`68` landmarks, `[MT, PT, TL]` angles matching `cobb_solver.py` within `0.01°`), clamped landmark `63` (`1.0245 -> 1.0`), confirmed `Zenodo 10.5281/zenodo.4413665` matches `481/481` XMLs (excluded from loss), and froze patient-grouped `splits/aasce_group_splits.json` (`384` `5-Fold` / `97` holdout, `0` overlap) as the **locked primary Tab 2 protocol** after confirming Grand Challenge `/Data/` returns `Forbidden` and SpineWeb is `NXDOMAIN`. Optional post-baseline **Ablation 2B** uses `Spinal-AI2024` (`20,000` synthetic scans) for pretraining -> `AASCE` fine-tuning, scored strictly on the `97` real `AASCE` holdout. Pending Cloud/Week 2+: confirm `AASCE`/`Zenodo 4413665`/`Spinal-AI2024` licenses and run Kaggle T4 `Gate C`.
4. **Tab 3 (`Member C` — `REHAB24-6`):**
   - `[DONE]` Verified local `REHAB24-6` (`Zenodo 10.5281/zenodo.13305826`, academic non-commercial license; `65` videos, `10` subjects, `1,072` reps across `Arm V-W`, `Arm Abduction`, `Squats`, `Leg Lunge`, `Leg Abduction`, `Elevated Push-ups`), proved `30fps` CSV frame indexing (`65/65`), confirmed `Camera18-30fps-transposed.mp4` `(1080×1920)` pixel alignment, detected `PM_002` `frame_diff = -1` (`min(T_vid, T_2d)` guard), identified `15` `mocap_erroneous = 1` segments (`11` Ex3, `4` Ex6) + `extra_person_in_cam17=3` (`63` reps), and froze `splits/rehab24_splits.json`. Pending Phase 4A: run the `Gate B` winner across all `130` `30fps` MP4 videos (`2d_joints.zip` kept strictly as Oracle-2D ablation).

---

## 2. Workflow B — Decision Gates (`Phase 1 [Gate B] → Phase 2 [Gate A] → Phase 3 [Gate C]`) & ONNX Parity

1. **Execute strictly in chronological Phase order:** Lock **Gate B (`Phase 1` Pose Extractor)** first, then **Gate A (`Phase 2` Tab 1)**, then **Gate C (`Phase 3` Tab 2)**, then **Phase 4 (`Tab 3` LOSO / Cross-View)**, then **Phase 5 (`Web Platform & Optional Gate D`)** using frozen deterministic splits in `splits/`.
2. **ONNX Numerical Parity Gate:** Assert PyTorch vs `ONNX Runtime` CPU `max_abs_diff <= 1e-4` on random seeded inputs (`opset >= 17`).
3. **End-to-End CPU Budget Gate:** Verify selected `Gate B` extractor (`MediaPipe` or `RTMPose-t/s`) + `One-Euro Filter` + rule FSM + ONNX model ticks in **`< 35 ms/frame`** on real office laptop CPU.

---

## 3. Workflow C — Safety Guardrails, Units & Privacy Checks

- **2D Unit Purity Test:** Assert strictly `normalized_ratio` / `degrees` in `StaticPostureOutput` and `GaitScreeningOutput` payloads (never `cm` or `mm`).
- **Tab 2 Rule Guards (Non-DL #4):** Verify OpenCV Morphological border `Auto-PII Redaction` masks synthetic text headers (`< 5 ms`), `Film Scope Gatekeeper` flags cropped `CHEST` inputs (`< 12` lower-spine landmarks), Selective Prediction flags unreadable scans (`"Hãy chụp lại"`), and Cobb + `CSVL` computes `Lồi Trái` / `Lồi Phải` cleanly.
- **Tab 3 Calibration & Guardrails:** Verify zero Transformer layers, zero axial rotation outputs (`axial_rotation_predicted == false`), 3-tier Cobb safety policy (`25°–40°` non-blocking red warning banner; `cobb_max_deg >= 40°` hard lockout via `cobb_lock_threshold_deg = 40.0`), `Yoga` deep twist warnings, deterministic Vietnamese `template fallback` PDF report + local `SpineProfile` Tab 1 ↔ Tab 2 reconciliation consistency, and downstream F1 evaluation across `1,072` reps.

---

## 4. Workflow D — Doc & Proposal Sync Gate

Run after any structural edit, JSON contract update, or Phase transition:
```powershell
python scripts/verify_docs.py --stage all
```
*(Note: `verify_docs.py` enforces structural invariants, required/forbidden terms, banned `cm`/`mm` units, JSON syntax, and split file presence ONLY — it is NOT a semantic scientific or legal license audit; human/agent verification of dataset claims and licenses remains mandatory.)*

### Workflow E — Kaggle Execution & Quota-Safe Ordering (`Gate A` + `Gate C` + `Tab 3`)

Ready-to-import thin-wrapper notebooks live in `notebooks/` (`01_rehab24_extract_gate_b_cpu.ipynb`, `02_tab1_gait_gate_a_gpu.ipynb`, `03_tab2_xray_gate_c_gpu.ipynb`, `04_tab3_calibrator_gpu.ipynb`) invoking the tested scripts below directly via `subprocess.run(..., check=True)` with `/kaggle/input` auto-discovery.

All 4 scripts resolve `splits/` and `models/` relative to repository root (`REPO_ROOT`) and force legacy ONNX `opset=17` (`dynamo=False` when available on PyTorch 2.5+), failing loudly if export fails. To save GPU quota, run `extract_rehab24_gate_b.py` first on local CPU or a **free CPU-only Kaggle session** (`130` MP4s = `373,066` frames; `--resume` safe), then execute training cells sequentially in a **GPU T4** notebook (`--data-root` overrides default `dataset/` paths for `/kaggle/input/...`):
```bash
pip install -r requirements-cloud.txt
# Step 0 (CPU-only session or local CPU to save T4 GPU quota):
python scripts/extract_rehab24_gate_b.py --workers 4 --resume --data-root /kaggle/input/rehab24-6

# GPU T4 Session (run in independent cells per tab):
python scripts/train_tab1_cloud.py --subject-map /path/to/verified/scoliosis1k_subject_map.json --epochs 30 --batch-size 32 --data-root /kaggle/input/scoliosis1k-pose/Scoliosis1K-pose-pkl
python scripts/train_tab2_cloud.py --train --epochs 30 --batch-size 8 --data-root /kaggle/input/aasce
python scripts/train_tab3_cloud.py --train --source both --epochs 12 --batch-size 512 --data-root /kaggle/input/rehab24-6
```
*(Tip: For quick baseline triage within a single T4 session before the full `3-seed × 10-LOSO` sweep, pass `--seed 42` on `train_tab2_cloud.py`/`train_tab3_cloud.py` and `--source oracle_2d` or `--candidates residual_mlp small_gru` on `train_tab3_cloud.py`, then complete full `3-seed` runs cleanly.)* Download `models/tab1_gait.onnx`, `models/tab2_xray_68lm.onnx`, `models/tab3_angle_calib.onnx` and `splits/{gate_a_results,gate_c_results,tab3_calibration_results}.json` before starting `Phase 5`.

---

## 5. Adjusted 10-Week Schedule (Aligned to `Phase 0–5` & Gates `B → A → C → Optional D`)

| Timeline | Phase Alignment | Track Ownership & Deliverables | Exit Gate |
| :--- | :--- | :--- | :--- |
| **Week 1 – Week 2** | **Phase 0 `[DONE]` → Phase 1 (`Gate B` `[DONE]`)** | **Member A:** Finished Branch 2A Rules + Static Photo (`src/tab1_gait/`, Branch 2B next)<br>**Member B:** Prep `AASCE` (`384/97`) & OpenCV PII design (starts coding in Phase 3)<br>**Member C:** Completed **`Gate B` head-to-head (`MediaPipe full_max640_p1` won over `RTMPose-t/s + YOLOX-tiny`)** + `QualityGate` + `PersonTracker` (`22/22` pytest `[PASS]`) | **Phase 1 Exit `[PASS]`:** `Gate B` locked (`20.716 ms` mean, `28.347 ms` p95, `48.271 FPS`), `QualityGate` & `RTMPoseOnnxRunner` tests pass. |
| **Week 3 – Week 4** | **Phase 2 (`Gate A` Tab 1) → Phase 3 (`Gate C` Tab 2)** | **Member A:** Build Tab 1 Steps 1–3 FSM + Static Photo, run **Gate A** (`DRF` vs `CTR-GCN-lite` vs `ST-GCN-lite`) + `Ablation 1` on GPU Cloud → `tab1_gait.onnx`<br>**Member B:** Build OpenCV Morphological Top-Hat PII (`< 5 ms`), `Film Scope Gatekeeper`, Cobb/`CSVL`, run **Gate C** (`HRNet-W18` vs `RTMPose-s/m` vs `YOLO11n`) + `Ablation 2` → `tab2_xray_68lm.onnx` | **Phase 2 & 3 Exit:** ONNX parity `<= 1e-4`, `Gate A` & `Gate C` tables + `Risk–Coverage` synced in docs. |
| **Week 5 – Week 6** | **Phase 4 (`Tab 3` `REHAB24-6`)** | **Member C:** Run `Gate B` winner across `130` `REHAB24-6` `30fps` MP4s (mask `15` erroneous), train causal residual calibrator (no Transformer, `LOSO` & `Cross-View`) vs Oracle-2D (`Ablation 3`) → `tab3_angle_calib.onnx`, build `6`-exercise FSM + `1,072`-rep `F1` eval + 3-tier Cobb safety (`<25°/25°–40°/>=40°`) | **Phase 4 Exit:** ONNX parity `<= 1e-4`, `Rep F1` improvement verified, 40° lockout test passing. |
| **Week 7 – Week 8** | **Phase 5 (`Web Platform`, Volunteers & Optional `Gate D`)** | **Member C + Team:** FastAPI + WebSocket 3-Column UI, Two-Pass pipeline, `SpineProfile` + Tab 1 ↔ Tab 2 reconciliation, offline-rendered `480×480` `.webm` 3D Anatomy Loops (`<video autoplay loop muted playsinline>` replacing real-time WebGL), offline deterministic `fpdf2` Vietnamese PDF + async advisor fallback, `20–30` volunteer technical trial (`PAV` drift, jitter, CPU FPS, rep counts). Optional time-boxed `Gate D` depth pilot only after core green | **Phase 5 Exit:** `< 35 ms/frame` Pass 1 E2E web demo verified; volunteer tables + optional `Gate D` decision locked. |
| **Week 9 – Week 10** | **Consolidation & Defense** | **All Members (A, B, C):** Consolidate metrics with `95% CI`, finalize clinical disclaimers & `Scoliosis1K` compliance, finish thesis report & defense slides | `python scripts/verify_docs.py --stage all` + full `pytest` `[PASS]` by **Week 10**. |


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


Current verified evidence (2026-12-11): real timm HRNet-W18 (11145720 parameters), custom SimCC-s (537764), custom SimCC-m (1119188) each passed forward/backward and decoder-embedded ONNX export. Observed coordinate/confidence max-absolute parity errors: 2.4706125259399414e-05 / 1.7881393432617188e-07 / 1.4901161193847656e-07 (all <=1e-4; random initialization, not Kaggle checkpoints). Diagnostic 4-thread CPU export probes: HRNet 205.705 ms/image, SimCC-s 18.777 ms/image, SimCC-m 38.408 ms/image; these DO NOT establish the trained-model deployment budget, and HRNet/m exceed 35 ms in this probe. Official RTMPose architecture comparison and calibrated landmark confidence thresholds remain UNVERIFIED. Prior Python310 dependency limitation is superseded: isolated TEMP environment (torch 2.0.0+cpu / onnx 1.17.0 / ORT 1.20.1 / numpy 1.26.4) verified six Tab1/Tab3 test models at max parity 7.45e-8; 25/25 tests PASS. Real REHAB Oracle bundle: 130 views, 10 LOSO + 20 Cross-View subject/recording separation PASS, erroneous MoCap intervals weight zero PASS. Exact failed Kaggle run and actual Notebook01 cache are not present locally, so neither is marked VERIFIED by filename-only or user-reported completion.

Retry order: Notebook03 smoke -> actual-model preflight -> GPU training with diagnostics -> inspect JSON/ONNX -> Notebook04 cache+model preflight -> GPU LOSO/Cross-View. Notebook03 can produce only PARTIAL_EXPORTED while official RTMPose implementation is absent; it must not be represented as a completed Gate C comparison. No full-training or CUDA-memory success can be inferred from CPU tests.


Recovery path before spending T4 quota: if Notebook03 produced a compatible *_best.pt, run train_tab2_cloud.py --export-checkpoint /path/to/checkpoint.pt to re-export with embedded decoder; writes gate_c_export_recovery.json without overwriting CV metrics. Strict state loading rejects legacy/incompatible heads; those require retraining. Export recovery alone does not certify Gate C. Current partial comparison records selected_candidate but gate_c_winner=null (no false winner).


Final retry evidence (2026-12-11): expanded Python310 suite (Tab1/2/3 ONNX/rules, Tab3 safety, REHAB loader): 49 passed, 11 exporter warnings, zero skips (before adding two final metric/cleanup regressions). Notebook03/04 simulated training failure tests verified nonzero status propagation and diagnostic ZIP containing log + failure JSON. Compatible checkpoint recovery passed at 1.1920928955078125e-07 parity; incompatible state dict rejected. Tab3 oracle source+model preflight passed all 130 views/10 subjects/10 LOSO/20 Cross-View folds and all three model exports; diagnostic CPU step latencies 0.0314/0.0611/0.1113 ms on this 4-thread test (untrained weights, E2E and trained-model acceptance UNVERIFIED). YOLO cleanup now validates resolved temporary paths are strictly below repo models/. Latest Kaggle traceback and Gate-B cache bytes still missing locally; no unsupported VERIFIED claim is made for them.


| Retry item | Current evidence / status (2026-12-11) |
| :--- | :--- |
| Historical Notebook03 Kaggle failure | User-reported FAIL; whole-project artifact scan found only 5 existing model/result candidates (Tab1 + shared pose); all 4 notebook files have zero stored output blocks. No Gate C log/JSON/checkpoint exists outside ignored data/test caches. Exact historical cause UNVERIFIED. |
| Image/landmark augmentation | Reproduced mismatch; affine image/landmark regression PASS after fix. |
| HRNet substitution | Silent fallback removed; actual timm HRNet loss/backward/export/runtime decode PASS. |
| ONNX parity | Decoder-embedded clinical outputs pass <=1e-4 on actual architectures with test weights; trained Kaggle checkpoint parity UNVERIFIED. |
| Notebook04 data | Real Oracle 130 views, masks, 10 LOSO/20 Cross-View folds VERIFIED locally. Actual Gate-B cache not in project; Notebook04 preflight must verify attached bytes before training. |
| Gate C architecture comparison | INCOMPLETE: legacy rtmpose_s/m code is custom SimCC CNN, not official RTMPose. No full Gate C winner/pass may be claimed. |
| Deployment latency / confidence | Diagnostic probes recorded; trained-model 35 ms acceptance and confidence calibration UNVERIFIED. |
| Recovery / failure evidence | Compatible checkpoint re-export PASS; incompatible state rejected. Both notebook failure/log/diagnostic ZIP tests PASS. |


Gate A final integrity check (2026-12-11): CLI acceptance now requires exactly three distinct seeds, and quality-floor acceptance requires all three seed records (a one-seed diagnostic cannot become PASS). Release the last loss graph before between-seed CUDA cleanup. Rechecked all six Tab1/Tab3 model shapes/backward/parameter counts with Python310; PASS with unchanged parameter counts. Latest expanded retry suite before this small guard change: 51 passed (11 export warnings), no skips. User explicitly re-authorized git commit and git push origin/main in chat; dataset/, .venv/, old models/tab1_gait.onnx and splits/gate_a_results.json excluded.

Release verification (2026-12-11, final current tree): Python310 expanded suite 52 passed, 11 exporter warnings, zero skips; requested .venv four-file suite 25 passed, 2 skips (torch unavailable there, covered in Python310). Six-model forward/backward/shape/parameter checks PASS; both Tab1/Tab3 --smoke-test commands PASS. verify_docs --stage all and git diff --check PASS. Full Kaggle training, actual attached Gate-B cache and subject identity mapping retain the UNVERIFIED limits above.
