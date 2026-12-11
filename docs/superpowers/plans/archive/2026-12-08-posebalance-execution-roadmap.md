# PoseBalance Master Execution Roadmap & Baseline Implementation Plan

> **For agentic workers:** Follow the user's explicit dual-agent workflow: **Antigravity** owns All Planning and First-Baseline Code; **Codex** owns Code Fixes/Updates, Hyperparameter/Ablation Finetuning, and All Automated Testing. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Maintain a strictly lean 6-file Agent knowledge base (`AGENTS.md` + 5 core files in `docs/`) and execute **PoseBalance: Vision-Based Scoliosis Screening and Exercise Coaching** using **`Scoliosis1K-Pose`**, **`AASCE` (`481/128`)**, and **`REHAB24-6` (`Zenodo 10.5281/zenodo.13305826`)** verified through **Decision Gates A, B, and C** (`< 35 ms/frame` on real office laptop CPU).

**Architecture:** Three independent DL models (`Scoliosis1K-Pose` gait, `AASCE` 68-landmark regression, `REHAB24-6` causal 2D->3D angle residual calibration) train on GPU Cloud (Colab/Kaggle) and deploy via `ONNX Runtime` alongside `Gate B`'s winning webcam extractor (`MediaPipe` or `RTMPose-t/s`), rule-based posture/exercise `Kinematic State-Machine` modules, rule-based Tab 2 privacy/scope guards (no 4th DL model), and an asynchronous Vietnamese AI Advisor.

**Tech Stack:** Python 3.12, PyTorch (Cloud training), `ONNX Runtime`, `MediaPipe` / `RTMPose`, `OpenCV` (`CLAHE`), lightweight border OCR (`Auto-PII Redaction`), `FastAPI` + lightweight HTML/JS Web UI, `pytest`.

**Spec:** [AGENTS.md](../../AGENTS.md), [docs/CONTEXT.md](../CONTEXT.md), [docs/PRD.md](../PRD.md), [docs/TECH_ARCHITECTURE.md](../TECH_ARCHITECTURE.md), [docs/EXPERIMENTS_AND_METRICS.md](../EXPERIMENTS_AND_METRICS.md), [docs/WORKFLOWS.md](../WORKFLOWS.md).

## Global Constraints

- **Strict Scientific Honesty:** Mark any unmeasured or unchecked metric, split detail, or license as `UNVERIFIED`.
- **Lean Document Control (Strictly 6 Core Docs):** Keep ONLY `AGENTS.md`, `docs/CONTEXT.md`, `docs/PRD.md`, `docs/TECH_ARCHITECTURE.md`, `docs/EXPERIMENTS_AND_METRICS.md`, and `docs/WORKFLOWS.md`.
- **Official Title (`Option 1`):** `PoseBalance: Vision-Based Scoliosis Screening and Exercise Coaching` / `PoseBalance: Hệ thống Thị giác Máy tính Sàng lọc Vẹo cột sống và Hỗ trợ Tập luyện`.
- **Dual-Agent Ownership:** **Antigravity** authors plans & first-baseline code; **Codex** fixes/updates code, finetunes ablations/hyperparameters, and owns automated testing (`pytest`, ONNX parity, real laptop CPU latency, privacy/safety gates).
- **Hard Model & Rule Boundaries:**
  - Tab 1: `Gate A` (`DRF` default vs `CTR-GCN-lite` vs `ST-GCN-lite`); primary metric `Macro-F1`; `Ablation 1` tests noise/dropout & `ViTPose` domain shift.
  - Tab 2: `AASCE` `481/128` (`5-Fold` on `481` train ONLY); `Gate C` (`HRNet-W18` vs `RTMPose-s/m` vs `YOLO11n-Pose` baseline only); algebraic Cobb formula from 68 landmarks; rule-based `Auto-PII Redaction` & `Film Scope Gatekeeper` (NO 4th DL model); recapture subset labeled technical simulation only.
  - Tab 3: `REHAB24-6` (`65` videos, `10` subjects, `1,072` reps, `Arm V-W`, `Arm Abduction`, `Squats`, `Leg Lunge`, `Leg Abduction`, `Elevated Push-ups`); causal residual temporal model (`Residual MLP / 1D-CNN / TCN / small GRU`, NO Transformer); **2D-observable angles only** (NO axial rotation); LOSO & Cross-View with confidence intervals.
  - Units & Latency: Normalized ratios/degrees (`never cm` or `mm`); `< 35 ms/frame` benchmarked on real office laptop CPU; Async Advisor fallback.

## Review Focus

- **Gate A/B/C verification:** Do not commit to `MediaPipe` vs `RTMPose`, `DRF` vs `CTR-GCN-lite`, or `HRNet-W18` vs `RTMPose-s/m` without recorded experimental numbers on identical splits & real laptop CPU.
- **Scoliosis1K split & compliance ambiguity:** Inspect `Scoliosis1K-pose-pkl.zip` before claiming `745/748` is subject-disjoint; strictly enforce non-redistribution & frame display caps.
- **Tab 3 `REHAB24-6` data integrity:** Enforce **Leave-One-Subject-Out (LOSO)** and zero axial rotation outputs (`axial_rotation_predicted == false`).
- **Tab 2 rule-based hygiene:** Confirm `Auto-PII Redaction` & `Film Scope Gatekeeper` remain deterministic rule/OCR logic (no 4th DL model) and Cobb derives algebraically from 68 corners.
- **Office laptop latency truth:** Never substitute desktop i7 timings for real laptop CPU `< 35 ms/frame` measurements (`Week 1` probe).

---

## 1. Feasibility Proof & Decision Gates

| Track / Subsystem | Grounded Evidence & `UNVERIFIED` Notes | First-Baseline (Antigravity — Dec 2026) | Gate / Finetuned Target (Codex — Dec 2026–2027) |
| :--- | :--- | :--- | :--- |
| **Core Vision (`Gate B`)** | Oxford benchmarks rank `RTMPose` most accurate, `MediaPipe` fastest; real laptop end-to-end speed is **`UNVERIFIED`** until tested in `Week 1`. | `src/core_vision/` supporting pluggable `MediaPipe` & `RTMPose` -> `COCO-17` + `One-Euro Filter` + CPU profiler | Run **`Gate B`** on real laptop CPU (`< 35 ms/frame`), measure `PAV` drift on `20–30` volunteers & `Macro-F1` drop under noise |
| **Tab 1 (`Scoliosis1K-Pose` — `Gate A`)** | Academic access granted (`1,493` sequences, `1,050` subjects, `745/748` split); `DRF` public OpenGait code (`Acc 86.0 / F1 80.8`); subject-disjointness **`UNVERIFIED`**. | Data audit (`745/748`), rule FSM (`90° Side Forward Bend`, static photo), `DRF` + `CTR-GCN-lite` / `ST-GCN-lite` baselines | Run **`Gate A`** (`Macro-F1` + `Neutral` recall), run **`Ablation 1`** (noise/dropout + extractor shift), ONNX `<= 1e-4` |
| **Tab 2 (`AASCE` — `Gate C`)** | `481` train / `128` val labeled (`98` unlabeled test); `AASCE` license **`UNVERIFIED`**; comparative `HRNet-W18` vs `RTMPose-s/m` **`UNVERIFIED`**. | Algebraic Cobb + `CSVL` `Lồi Trái`/`Lồi Phải`, rule OCR PII redactor & `CHEST` scope gate, `481` `5-Fold` baseline trainers | Run **`Gate C`** (`HRNet-W18` vs `RTMPose-s/m` vs `YOLO11n-Pose` baseline), **`Ablation 2`** (`Phone-Captured + CLAHE` on recapture set) |
| **Tab 3 (`REHAB24-6`)** | Zenodo `13305826`: `65` videos, `10` subjects, `2` RGB views + `16`-cam `3D MoCap`, `1,072` physio-labeled reps, academic non-commercial license verified. | Selective `REHAB24-6` aligner (`2`-view RGB + 3D angles), causal **`Residual MLP`** baseline (`NO Transformer`), 6-exercise FSM + `25°–40°` Cobb lock | Finetune **`Ablation 3`** (`Residual MLP / 1D-CNN / TCN / small GRU`), verify LOSO & Cross-View CIs, enforce zero axial rotation & `Yoga` warnings |
| **Async Advisor (`src/advisor/`)** | Deterministic Vietnamese templates work offline cleanly. | Bounded background queue + Vietnamese `template fallback` | Timeout/hallucination hardening + non-blocking CPU load tests |

---

## 2. Schedule, Milestones & Hard Deadlines

### A. This Week (`Dec 8 – Dec 14, 2026` — Week 1: Real Laptop Probe & Core Baseline)

| Date | Owner | Concrete Actions | Exit Gate / Deadline |
| :--- | :--- | :--- | :--- |
| **Dec 8 (Today)** | **Antigravity** | Lock Option 1 title, synchronize 6 core docs & proposals to **`REHAB24-6`** + Gates A/B/C, run real laptop CPU environment probe (`scripts/benchmark_cpu_env.py`), report `(a)`–`(d)`. | **EOD Dec 8:** All docs & 4 proposals pass verifiers; laptop CPU baseline specs logged. |
| **Dec 9 – Dec 10** | **Antigravity** | Scaffold `src/`, `web/`, `tests/`, `requirements.txt` and write **First-Baseline `src/core_vision/`** (`MediaPipe` + `RTMPose` adapter -> `COCO-17` + `One-Euro Filter` + timer). | **EOD Dec 10:** `PoseFrameCOCO17` JSON output verified cleanly. |
| **Dec 11 – Dec 12** | **Antigravity + Member C** | Start Zenodo **`REHAB24-6`** download; run real office laptop CPU latency test (**Gate B** part 1) for `MediaPipe` vs `RTMPose-t/s` end-to-end (`< 35 ms/frame`). Inspect `Scoliosis1K-pose-pkl.zip` (`745/748`). | **EOD Dec 12:** Real laptop FPS comparison recorded; `Scoliosis1K` split verified. |
| **Dec 13 – Dec 14** | **Codex** | Fix edge cases, write `pytest` suite (`tests/test_core_vision.py`, `normalized_ratio` / zero `cm` enforcement, `One-Euro` smoothing test), verify `< 35 ms/frame` Gate B latency. | **Dec 14, 23:59:** Week-1 `pytest` green; Gate B latency numbers verified on laptop. |

### B. This Month (`Dec 2026` — Weeks 1–4: All 3 Decision Gates & First-Baseline Complete)

| Week | Dates | Owner Focus | Hard Deadline |
| :--- | :--- | :--- | :--- |
| **Week 1** | **Dec 8 – 14** | Docs/Proposals synced to `REHAB24-6`; real laptop `Gate B` probe; `src/core_vision/` + `pytest` baseline | **Dec 14:** Real laptop CPU speed logged; `core_vision` passing |
| **Week 2** | **Dec 15 – 21** | **Antigravity:** Rule FSMs (Tab 1 Steps 1–3 + photo mode; Tab 3 `REHAB24-6` 6 exercises + `25°–40°` lock; Tab 2 algebraic Cobb + rule PII/scope) + dataset split manifests (`745/748`, `481/128`, `REHAB24-6` LOSO/Cross-View); **Codex:** unit & manifest integrity tests | **Dec 21:** All deterministic rules, `REHAB24-6` alignment & dataset manifests passing tests |
| **Week 3** | **Dec 22 – 28** | **Antigravity:** Colab training & ONNX export baselines for **Gate A** (`DRF` vs `CTR-GCN-lite`/`ST-GCN-lite`), **Gate C** (`HRNet-W18` vs `RTMPose-s/m` vs `YOLO11n-Pose`), and causal `REHAB24-6` `Residual MLP` | **Dec 28:** Baseline checkpoints trained on GPU Cloud & exported to `.onnx` |
| **Week 4** | **Dec 29 – 31** | **Codex:** Run comparative **Gates A & C**, enforce ONNX parity `<= 1e-4`, log `Macro-F1`/`SMAPE`/`MAE`/`NME`/`LOSO MAE`, assemble small phone-recapture stress set & test `CHEST`/Cobb lockouts | **Dec 31, 2026:** **Gates A, B, C** decision table filled with real measured data |

### C. Core Capstone Term (`Jan – Apr 2027` — Weeks 5–10)
- **Weeks 5–6 (`Jan 2027`):** Execute **Ablation 1** (noise/dropout + extractor shift), **Ablation 2** (`Phone-Captured + CLAHE` on recapture set), **Ablation 3** (`REHAB24-6` LOSO/Cross-View finetuning) -> Codex locks final ONNX models.
- **Weeks 7–8 (`Feb – Mar 2027`):** Full 3-Tab Web UI + Async Vietnamese Advisor + `20–30` Vietnamese volunteer validation (`PAV` drift, jitter reduction, real laptop CPU FPS, rep counting; no clinical diagnosis/X-rays).
- **Weeks 9–10 (`Mar – Apr 2027`):** Final CIs & ablations, thesis report & slides with explicit `Scoliosis1K` non-redistribution compliance and clinical disclaimers.
