# PoseBalance Agent Docs & Master-Spec Proposal Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Create modular, agent-executable project markdown documentation (`AGENTS.md`, `docs/CONTEXT.md`, `docs/PRD.md`, `docs/TECH_ARCHITECTURE.md`, `docs/EXPERIMENTS_AND_METRICS.md`, `docs/WORKFLOWS.md`) grounded in the 8-principle Master Specification, and synchronize the 4 FPTU Capstone Proposal deliverables (`.docx` and `.tex` EN/VI) while preserving the `PoseBalance` name, registered student roster, and strict 5-table plain PDF template style.

**Architecture:** Documentation follows a single-source-of-truth hierarchy: `AGENTS.md` defines non-negotiable guardrails and execution gates, `docs/CONTEXT.md` holds datasets and team baseline, `docs/PRD.md` specifies the 3-Tab product features and user-research safeguards, `docs/TECH_ARCHITECTURE.md` locks typed JSON contracts and CPU ONNX/MediaPipe runtime boundaries, and `docs/EXPERIMENTS_AND_METRICS.md` + `docs/WORKFLOWS.md` specify metrics, ablations, and agent workflows. A lightweight pytest/Python verification suite (`scripts/verify_docs.py` plus the existing proposal verifier) verifies every guardrail, metric, schema field, DOI, and template constraint before completion.

**Tech Stack:** Markdown (GFM), Python 3.12 (`python-docx`, `Pillow`, `pytest` or stdlib `unittest`), LaTeX (`iftex`, `pdfLaTeX`/`XeLaTeX` compatible), ONNX Runtime + MediaPipe Pose architecture spec.

**Spec:** Master Specification (8 Principles, 2026-12-07 user prompt) + FPTU Template (`SP27AI28_Automated Fact-Checking..._TaiNT51.docx.pdf`) + Student Roster (`SP27AI28_PoseBalance_Capstone_Proposal.docx`).

## Global Constraints

- **Product Identity & Roster:** Keep product name `PoseBalance` (never `SpineSense`, `KINECAL`, or `UI-PRMD`); preserve Supervisor `Nguyễn Trọng Tài` (`0903346184`, `taint51@fe.edu.vn`) and registered students `Phan Tấn Phát (SE193390)`, `Lý Huỳnh Khánh (SE193800)`, `Nguyễn Đức Mạnh (SE180326)` in `SP27AI28_PoseBalance_Capstone_Proposal.docx` and `PoseBalance_Capstone_Proposal_EN.tex`.
- **1-Member-1-Model Risk Isolation (3 Members / 10 Weeks):** Strictly 3 independent AI models on 3 datasets (`Scoliosis1K-Pose`, `AASCE`, `UCOPhyRehab++`); no unapproved datasets or models.
- **CPU-Friendly Inference:** Train on GPU Cloud (Google Colab / Kaggle); deploy inference and Web Demo via `ONNX Runtime` and `MediaPipe Pose` (`COCO-17` + `Confidence-Weighted One-Euro Filter`) at `< 35 ms/frame` (`>= 28–30 FPS`) for the webcam vision loop on office laptops without discrete GPUs.
- **AI vs Rule-Based Separation:** Deep Learning ONLY for Tab 1 Step 4 gait (`Scoliosis1K-Pose`), Tab 2 68-landmark X-ray Cobb & convexity (`AASCE`), and Tab 3 2D-to-3D `OptiTrack` angle calibration (`UCOPhyRehab++`). Rule-based `Kinematic State-Machine` geometry ONLY for Tab 1 Steps 1–3 (+ static front/rear standing photo mode) and Tab 3's 4 symmetrical exercises (`Wall Angels`, `Bird-Dog`, `Cat-Cow`, `Seated Band / Machine Row`).
- **Measurement Units & Latency Isolation:** All 2D postural asymmetry indicators (`SHD_norm`, `PHD_norm`, `Trunk Tilt`) are normalized torso ratios or degrees — never `cm`/`mm` (`15 cm, 100 cm, 180 cm` allowed ONLY for `UCOPhyRehab++` physical camera mounting heights). The Vietnamese AI Advisor runs asynchronously in a background thread with deterministic template fallback so CPU vision stays `< 35 ms/frame`.
- **Local Volunteer Boundaries:** 20–30 Vietnamese volunteers (with `Informed Consent`, anonymized faces, zero reference X-rays) validate ONLY skeleton jitter reduction, real CPU FPS, and guidance/rep-counting consistency — never clinical diagnostic accuracy.
- **Verified References Only:** Exact 6 references `[1]–[6]` with verified DOIs (`10.1007/978-3-031-72086-4_27`, `10.1007/978-3-032-05169-1_45`, `10.1007/978-3-032-04978-0_62`, `10.1007/978-3-319-66182-7_15`, `10.1016/j.media.2019.101542`, `10.1038/s41597-026-07362-5`); zero `[7]`.
- **FPTU Proposal Formatting:** Strictly 5 tables (`banner`, `Profession` with `CV ☑`, `Supervisor`, `Students`, `Signature`), plain unbolded body text (`a)`, `b)`, `c)`, `d)` and bullets), zero formulas (`\begin{equation}` or algebraic `=`), zero inline `[1]–[6]` or `(1)–(3)` in body prose (`[1]–[6]` only in `Suggested References`).

## Review Focus

- **Unit leakage on 2D metrics:** Any occurrence of `cm` or `mm` near `SHD_norm`, `PHD_norm`, or `Trunk Tilt` in markdown docs or proposals must fail verification (pinned in Task 1 & Task 5).
- **Camera loop blocking by LLM Advisor:** `TECH_ARCHITECTURE.md` and `PRD.md` must enforce non-blocking async queuing + timeout template fallback rather than synchronous HTTP calls in the frame loop (pinned in Task 3).
- **Chest X-ray (`CHEST`) false full-spine Cobb output:** `PRD.md` and `TECH_ARCHITECTURE.md` must specify `Film Scope Gatekeeper` missing-lumbar warnings and `Auto-PII Redaction` border masking before landmark regression (pinned in Task 2 & Task 3).
- **AP X-ray Left/Right convexity reversal:** `PRD.md` and `TECH_ARCHITECTURE.md` must specify standard radiological AP convention (`L` marker / anatomical Left vs viewer right) + `CSVL` apex offset sign for `Lồi Trái` / `Lồi Phải` (pinned in Task 2 & Task 3).
- **Student roster loss or Word lock failure on `.docx`:** Proposal regeneration must read/preserve the 3 student rows (`Phan Tấn Phát`, `Lý Huỳnh Khánh`, `Nguyễn Đức Mạnh`) in `SP27AI28_PoseBalance_Capstone_Proposal.docx` and report cleanly if Word locks the target file (pinned in Task 5).

---

### Task 1: Verification Harness & Root Agent Contract (`AGENTS.md`, `docs/CONTEXT.md`)

**Files:**
- Create: `C:\Users\TanPhat\Documents\AI_E\PoseBalance\scripts\verify_docs.py`
- Create: `C:\Users\TanPhat\Documents\AI_E\PoseBalance\AGENTS.md`
- Create: `C:\Users\TanPhat\Documents\AI_E\PoseBalance\docs\CONTEXT.md`

**Interfaces:**
- Produces:
  - `AGENTS.md` (root execution contract read by all coding/research agents)
  - `docs/CONTEXT.md` (team roster, dataset inventory, 8-principle summary, reference table `[1]–[6]`)
  - `verify_docs.py` CLI (`python scripts/verify_docs.py --stage <1..5|all>`)

- [x] **Step 1: Write the failing test in `scripts/verify_docs.py` (Stage 1 checks)**

Create `scripts/verify_docs.py` with stage-selectable checks. Stage 1 asserts that `AGENTS.md` and `docs/CONTEXT.md` exist, contain zero forbidden strings (`SpineSense`, `KINECAL`, `UI-PRMD`), enforce zero `cm`/`mm` outside camera heights (`15 cm`, `100 cm`, `180 cm`), list all 3 datasets (`Scoliosis1K-Pose`, `AASCE`, `UCOPhyRehab++`), all 3 registered student codes (`SE193390`, `SE193800`, `SE180326`), `< 35 ms/frame`, and all 6 verified DOIs.

- [x] **Step 2: Run Stage 1 verifier to verify it fails**

Run: `python C:\Users\TanPhat\Documents\AI_E\PoseBalance\scripts\verify_docs.py --stage 1`
Expected: FAIL with `FileNotFoundError` or `AssertionError: missing AGENTS.md`.

- [x] **Step 3: Write `AGENTS.md` and `docs/CONTEXT.md`**

`AGENTS.md` must specify:
- Navigation index pointing agents to `docs/CONTEXT.md`, `docs/PRD.md`, `docs/TECH_ARCHITECTURE.md`, `docs/EXPERIMENTS_AND_METRICS.md`, `docs/WORKFLOWS.md`.
- The 8 non-negotiable engineering guardrails (CPU-friendly ONNX/MediaPipe `< 35 ms/frame`, Deep Learning vs Kinematic State-Machine boundary, normalized units only, async advisor, local volunteer scope limit, verified DOIs).
- Coding & PR gates (must run unit tests + `scripts/verify_docs.py` before claiming completion).

`docs/CONTEXT.md` must specify:
- Project overview, team roster (`Phan Tấn Phát`, `Lý Huỳnh Khánh`, `Nguyễn Đức Mạnh`, Supervisor `Nguyễn Trọng Tài`), and 3-member-3-model isolation (`Member A`, `Member B`, `Member C` mapping slots).
- Dataset inventory with exact counts (`Scoliosis1K-Pose`: `1,493` sequences, `~449,000` frames, `1,050` subjects = `176` Positive / `82` Neutral / `792` Negative, academic-only no-redistribution rule; `AASCE`: `609` AP X-rays, `68` landmarks / `17` T1–L5 vertebrae; `UCOPhyRehab++`: selective Zenodo `10.5281/zenodo.17935737` files `dataset_3d_with_angles.json`, `ucophyrehab_data.jsonl`, `samples`, 4 standing exercises across 5 views and `15 cm, 100 cm, 180 cm` heights).
- Verified References `[1]–[6]` with exact DOIs.

- [x] **Step 4: Run Stage 1 verifier to verify it passes**

Run: `python C:\Users\TanPhat\Documents\AI_E\PoseBalance\scripts\verify_docs.py --stage 1`
Expected: `[PASS] Stage 1: AGENTS.md and docs/CONTEXT.md verified`.

---

### Task 2: Product Requirements Document (`docs/PRD.md`)

**Files:**
- Modify: `C:\Users\TanPhat\Documents\AI_E\PoseBalance\scripts\verify_docs.py` (enable Stage 2 assertions)
- Create: `C:\Users\TanPhat\Documents\AI_E\PoseBalance\docs\PRD.md`

**Interfaces:**
- Consumes: `AGENTS.md`, `docs/CONTEXT.md`
- Produces: Functional & safety requirements IDs (`FR-T1-01..05`, `FR-T2-01..05`, `FR-T3-01..05`, `FR-ADV-01..02`, `NFR-01..04`) referenced by `docs/TECH_ARCHITECTURE.md`.

- [x] **Step 1: Add Stage 2 failing assertions to `scripts/verify_docs.py`**

Assert `docs/PRD.md` exists and contains: all 5 Vietnamese user-research risks, `FR-T1` static front/rear standing photo upload + 4-step webcam (`90° Side Forward Bend` self-occlusion rationale), `FR-T2` `Auto-PII Redaction`, `Film Scope Gatekeeper` (`CHEST` detection/warning), `Lồi Trái` / `Lồi Phải` anatomical convexity direction with arrow, `FR-T3` 4 exercises (`Wall Angels`, `Bird-Dog`, `Cat-Cow`, `Seated Band / Machine Row`), `Safety Guardrails` locking exercises at `Cobb > 25°–40°` and answering deep Yoga spinal twist / asymmetric advice queries, `FR-ADV` asynchronous advisor + template fallback, and per-tab non-diagnostic medical disclaimers.

- [x] **Step 2: Run Stage 2 verifier to verify it fails**

Run: `python C:\Users\TanPhat\Documents\AI_E\PoseBalance\scripts\verify_docs.py --stage 2`
Expected: FAIL with missing `docs/PRD.md`.

- [x] **Step 3: Write `docs/PRD.md`**

Author structured user personas, the 5 online community pain points, numbered functional requirements (`FR-T1-*`, `FR-T2-*`, `FR-T3-*`, `FR-ADV-*`), non-functional requirements (`NFR-01` `< 35 ms/frame` CPU inference, `NFR-02` privacy/in-memory PII redaction, `NFR-03` clinical disclaimer visibility, `NFR-04` deterministic fallback), acceptance criteria per requirement, and explicit out-of-scope boundaries.

- [x] **Step 4: Run Stage 2 verifier to verify it passes**

Run: `python C:\Users\TanPhat\Documents\AI_E\PoseBalance\scripts\verify_docs.py --stage 2`
Expected: `[PASS] Stage 2: docs/PRD.md verified`.

---

### Task 3: Technical Architecture & Typed JSON Contracts (`docs/TECH_ARCHITECTURE.md`)

**Files:**
- Modify: `C:\Users\TanPhat\Documents\AI_E\PoseBalance\scripts\verify_docs.py` (enable Stage 3 assertions)
- Create: `C:\Users\TanPhat\Documents\AI_E\PoseBalance\docs\TECH_ARCHITECTURE.md`

**Interfaces:**
- Consumes: `FR-*` and `NFR-*` IDs from `docs/PRD.md`
- Produces: Canonical module directory layout (`src/tab1_gait/`, `src/tab2_xray/`, `src/tab3_coach/`, `src/core_vision/`, `src/advisor/`, `web/`) and exact JSON payload schemas (`PoseFrameCOCO17`, `StaticPostureOutput`, `GaitScreeningOutput`, `XRayCobbOutput`, `ExerciseCoachOutput`, `AdvisorPayload`) plus latency/safety guard rules.

- [x] **Step 1: Add Stage 3 failing assertions to `scripts/verify_docs.py`**

Assert `docs/TECH_ARCHITECTURE.md` exists, parses all embedded ```json schema examples with `json.loads()` without error, forbids `cm`/`mm` in `StaticPostureOutput` / `GaitScreeningOutput` units, defines `ONNX Runtime`, `MediaPipe`, `COCO-17`, `One-Euro Filter`, `DRF + SHD_norm/PHD_norm/Trunk Tilt`, `Auto-PII Redaction` OCR border pass, `Film Scope Gatekeeper` lumbar range check, `CSVL` apex convexity calculation (`Left` / `Right`), `Temporal Residual MLP / 1D-CNN` cross-sensor calibration, `Kinematic State-Machine`, `cobb_lock_threshold_deg` (`> 25°–40°`), and asynchronous queue decoupling for the Vietnamese AI Advisor.

- [x] **Step 2: Run Stage 3 verifier to verify it fails**

Run: `python C:\Users\TanPhat\Documents\AI_E\PoseBalance\scripts\verify_docs.py --stage 3`
Expected: FAIL with missing `docs/TECH_ARCHITECTURE.md`.

- [x] **Step 3: Write `docs/TECH_ARCHITECTURE.md`**

Author:
- System architecture Mermaid diagram + CPU deployment topology (Cloud GPU training -> FP32/INT8 ONNX export -> local Web App + ONNX Runtime).
- Shared `core_vision` spec (`MediaPipe Pose` mapped to `COCO-17`, `Confidence-Weighted One-Euro Filter`, latency budget `< 35 ms/frame`).
- Tab 1 (`DRF` + `SHD_norm`, `PHD_norm`, `Trunk Tilt`, 4-step State-Machine + static image branch), Tab 2 (`CLAHE` + `Phone-Captured Augmentation`, `Auto-PII Redaction` lightweight OCR, `Film Scope Gatekeeper`, `YOLO11n-Pose / HRNet-W18` 68 landmarks, Cobb + `CSVL` AP mirrored `Lồi Trái` / `Lồi Phải` convexity sign), Tab 3 (`Temporal Residual MLP / 1D-CNN` trained on `UCOPhyRehab++` `dataset_3d_with_angles.json`, 4-exercise angle thresholds & error triggers, Cobb `> 25°–40°` lock gate).
- Valid JSON schema payloads (`PoseFrameCOCO17`, `StaticPostureOutput`, `GaitScreeningOutput`, `XRayCobbOutput`, `ExerciseCoachOutput`, `AdvisorPayload`) and async background worker queue behavior.

- [x] **Step 4: Run Stage 3 verifier to verify it passes**

Run: `python C:\Users\TanPhat\Documents\AI_E\PoseBalance\scripts\verify_docs.py --stage 3`
Expected: `[PASS] Stage 3: docs/TECH_ARCHITECTURE.md verified (all JSON blocks valid)`.

---

### Task 4: Experiments, Ablation Studies & Agent Execution Workflows (`docs/EXPERIMENTS_AND_METRICS.md`, `docs/WORKFLOWS.md`)

**Files:**
- Modify: `C:\Users\TanPhat\Documents\AI_E\PoseBalance\scripts\verify_docs.py` (enable Stage 4 assertions)
- Create: `C:\Users\TanPhat\Documents\AI_E\PoseBalance\docs\EXPERIMENTS_AND_METRICS.md`
- Create: `C:\Users\TanPhat\Documents\AI_E\PoseBalance\docs\WORKFLOWS.md`

**Interfaces:**
- Consumes: `docs/CONTEXT.md`, `docs/PRD.md`, `docs/TECH_ARCHITECTURE.md`
- Produces: Reproducible evaluation matrix (`Subject-Independent Split`, `5-Fold CV`, `Cross-Subject & Cross-View`), 3 Ablation designs, convexity accuracy metric, local volunteer study protocol (`20–30`), and step-by-step agent workflows (Dataset Prep -> Cloud Training -> ONNX Export/Parity -> Web Integration -> Verification Gate) across the 10-week schedule.

- [x] **Step 1: Add Stage 4 failing assertions to `scripts/verify_docs.py`**

Assert `docs/EXPERIMENTS_AND_METRICS.md` and `docs/WORKFLOWS.md` exist and contain: all 3 Ablation tables (`DRF vs DRF+Clinical`, `AASCE clean vs Phone-Captured+CLAHE`, `2D raw vs filtered vs Cross-Sensor Calibrated`), convexity classification accuracy (`Left/Right Convexity Accuracy %`), all core metrics (`Accuracy`, `Macro-F1`, `Precision`, `Recall`, `Sensitivity`, `AUROC`, `SMAPE`, `MAE`, `NME`, `RMSE`, `CPU FPS`, `ms/frame`, `Jitter Reduction %`, `Rep Counting Accuracy`), `20–30` volunteer scope limits, and explicit Week 1–10 workflow gates for Member A, Member B, and Member C.

- [x] **Step 2: Run Stage 4 verifier to verify it fails**

Run: `python C:\Users\TanPhat\Documents\AI_E\PoseBalance\scripts\verify_docs.py --stage 4`
Expected: FAIL with missing markdown files.

- [x] **Step 3: Write `docs/EXPERIMENTS_AND_METRICS.md` and `docs/WORKFLOWS.md`**

Author concrete split configurations, metric definitions, ablation hypotheses, local volunteer test protocol checklist, and step-by-step runnable workflow playbooks for coding agents (how to export ONNX, assert ONNX vs PyTorch parity, benchmark CPU `< 35 ms/frame`, and verify safety lock rules).

- [x] **Step 4: Run Stage 4 verifier to verify it passes**

Run: `python C:\Users\TanPhat\Documents\AI_E\PoseBalance\scripts\verify_docs.py --stage 4`
Expected: `[PASS] Stage 4: experiments and workflows docs verified`.

---

### Task 5: Synchronize 4 FPTU Capstone Proposal Deliverables (`.docx` & `.tex` EN/VI)

**Files:**
- Modify: `C:\Users\TanPhat\.gemini\antigravity\brain\6d8cf65e-2c4e-473f-a444-80be9b4b9296\scratch\generate_docx.py` (or promote canonical copy to `C:\Users\TanPhat\Documents\AI_E\PoseBalance\scripts\generate_proposals.py`)
- Modify: `C:\Users\TanPhat\.gemini\antigravity\brain\6d8cf65e-2c4e-473f-a444-80be9b4b9296\scratch\verify_outputs.py` (or promote canonical check into `scripts/verify_outputs.py`)
- Modify: `C:\Users\TanPhat\Documents\AI_E\PoseBalance\SP27AI28_PoseBalance_Capstone_Proposal.docx`
- Modify: `C:\Users\TanPhat\Documents\AI_E\PoseBalance\PoseBalance_De_Cuong_Khoa_Luan_VI.docx`
- Modify: `C:\Users\TanPhat\Documents\AI_E\PoseBalance\PoseBalance_Capstone_Proposal_EN.tex`
- Modify: `C:\Users\TanPhat\Documents\AI_E\PoseBalance\PoseBalance_De_Cuong_Khoa_Luan_VI.tex`

**Interfaces:**
- Consumes: Preserved Table 3 student roster in `SP27AI28_PoseBalance_Capstone_Proposal.docx` (`Phan Tấn Phát SE193390`, `Lý Huỳnh Khánh SE193800`, `Nguyễn Đức Mạnh SE180326`), `assets/qs_stars_logo.png`, `assets/fpt_university_logo.png`, plus updated Master Spec content from Tasks 1–4.
- Produces: All 4 synchronized proposals adhering to strict FPTU 5-table PDF template formatting.

- [x] **Step 1: Add Stage 5 checks in `verify_outputs.py` and run to confirm failure on new Master Spec terms**

Update `verify_outputs.py` to check:
- Target EN DOCX path `SP27AI28_PoseBalance_Capstone_Proposal.docx`, preserving Table 3 rows for `Phan Tấn Phát (SE193390)`, `Lý Huỳnh Khánh (SE193800)`, `Nguyễn Đức Mạnh (SE180326)` and Table 2 supervisor `Nguyễn Trọng Tài`.
- Strict `5` tables, plain unbolded body prose (`a)`, `b)`, `c)`, `d)`), zero formulas (`\begin{equation}` or algebraic `=`), zero inline `[1]–[6]` or `(1)–(3)` in prose, exact 6 DOIs.
- Presence of the new Master Spec additions (`ONNX`, `MediaPipe`, static standing photo mode, `Auto-PII Redaction`, `Film Scope Gatekeeper` / chest X-ray warning, anatomical Left/Right convexity + accuracy metric, and `Safety Guardrails` locking exercises above `25–40` degrees / Yoga spinal twist guidance).

Run: `python C:\Users\TanPhat\.gemini\antigravity\brain\6d8cf65e-2c4e-473f-a444-80be9b4b9296\scratch\verify_outputs.py`
Expected: FAIL on missing new Master Spec terms / updated EN DOCX path.

- [x] **Step 2: Update `generate_docx.py` (EN/VI builders) + `PoseBalance_Capstone_Proposal_EN.tex` + `PoseBalance_De_Cuong_Khoa_Luan_VI.tex`**

Incorporate the new Master Spec features (CPU/ONNX + MediaPipe deployment, Tab 1 static photo upload mode, Tab 2 Auto-PII Redaction + Film Scope Gatekeeper + Left/Right anatomical convexity direction & accuracy metric, Tab 3 Safety Guardrails locking at Cobb `> 25–40` degrees & deep Yoga twist warning) concisely in accessible English and academic Vietnamese, keeping `PoseBalance`, the preserved 3-student roster in both `.docx` files, 5 tables only, plain unbolded body text, zero formulas, zero inline citations, and exact 6 DOIs.

- [x] **Step 3: Run DOCX generator and full verification suite**

Run:
```powershell
python C:\Users\TanPhat\.gemini\antigravity\brain\6d8cf65e-2c4e-473f-a444-80be9b4b9296\scratch\generate_docx.py
python C:\Users\TanPhat\.gemini\antigravity\brain\6d8cf65e-2c4e-473f-a444-80be9b4b9296\scratch\verify_outputs.py
python C:\Users\TanPhat\Documents\AI_E\PoseBalance\scripts\verify_docs.py --stage all
```
Expected: Exit code `0`, `[PASS]` on all markdown project docs, both logos, `SP27AI28_PoseBalance_Capstone_Proposal.docx`, `PoseBalance_De_Cuong_Khoa_Luan_VI.docx`, `PoseBalance_Capstone_Proposal_EN.tex`, and `PoseBalance_De_Cuong_Khoa_Luan_VI.tex`, with zero locked/skipped files.
