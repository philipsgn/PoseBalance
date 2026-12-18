# PoseBalance — Agent Execution Contract

Welcome, coding/research agent. **PoseBalance** is an FPT University AI Capstone platform (SP27, Jan–Apr 2027) focused on **Spinal Health & Movement Biomechanics in Young Adults**, organized into three independent Web Tabs backed by three datasets (`Scoliosis1K-Pose`, `AASCE`, `REHAB24-6`) and a CPU-friendly deployment stack (`ONNX Runtime` + `MediaPipe` or `RTMPose` decided by Gate B).

**Strict Scientific Integrity Rule:** Never fabricate numbers or claim unmeasured performance. Any benchmark, split property, or license not yet verified locally MUST be marked explicitly as `UNVERIFIED`.

Before writing code, modifying configs, or running training/evaluation workflows, read the core documentation in order (keep strictly these 6 core project docs — never proliferate extra docs):

## 1. Documentation Map (Source of Truth)

| Document | Purpose | When to Read |
| :--- | :--- | :--- |
| [docs/CONTEXT.md](docs/CONTEXT.md) | Team roster, 8 Master Spec principles, verified dataset facts, Decision Gates A/B/C, DOIs | First, at session start |
| [docs/PRD.md](docs/PRD.md) | User research insights, functional specs (`FR-T1..T3`, `FR-ADV`), safety boundaries | Before designing UI or backend endpoints |
| [docs/TECH_ARCHITECTURE.md](docs/TECH_ARCHITECTURE.md) | CPU/GPU topology, ONNX specs, Decision Gates A/B/C candidates, module tree, JSON contracts | Before writing any module, schema, or API |
| [docs/EXPERIMENTS_AND_METRICS.md](docs/EXPERIMENTS_AND_METRICS.md) | Verified splits (`745/748`, `481/128`, LOSO/Cross-View), 3 Ablations, Gate A/B/C tables | Before training models or reporting results |
| [docs/WORKFLOWS.md](docs/WORKFLOWS.md) | Execution workflows, ONNX parity gates, real-laptop CPU probe, 10-week schedule | When running pipelines or coordinating tasks |

---

## 2. Non-Negotiable Guardrails

Every change must uphold these hard constraints. Violations fail `scripts/verify_docs.py`:

1. **Product Identity & Team Scope (3 Members / 10 Weeks):** Always use the project name **PoseBalance**. Never introduce unapproved datasets, legacy project names, or unverified literature beyond the six approved references. Exactly one independent Deep Learning model per member/tab (`Scoliosis1K-Pose`, `AASCE`, `REHAB24-6`).
2. **CPU-Friendly Deployment Topology & Gate Decisions:** Heavy training runs on GPU Cloud (Google Colab / Kaggle). Inference exports to **ONNX Runtime**. Webcam Pass 1 in Tabs 1 and 3 sustains median and mean `< 35 ms/frame` and `p95 < 45 ms/frame` on a real office laptop CPU. Tab 2 uses HRNet-W18 FP32 with `p95 <= 1,000 ms/image` for static X-rays from local file read through result, measured on the same four-logical-CPU laptop. Architecture choices resolve strictly via Decision Gates **Gate A** (Tab 1 backbone), **Gate B** (`MediaPipe` vs `RTMPose-t/s` end-to-end on real laptop), and **Gate C** (Tab 2 `HRNet-W18` vs `RTMPose-s/m` vs `YOLO11n-Pose` baseline).
3. **Strict Separation of Deep Learning vs. Rule-Based Geometry:**
   - *Data-driven Deep Learning ONLY:* Tab 1 Step 5 dynamic gait risk classification (`Scoliosis1K-Pose`), Tab 2 68-landmark X-ray detection (`AASCE`), and Tab 3 causal 2D-to-3D joint angle residual calibration (`REHAB24-6`). Never train direct Cobb angle regression without 68-landmark intermediate clinical geometry, never add a 4th DL model for OCR/PII/gatekeeper, and never use a Transformer for Tab 3.
   - *Rule-based Kinematic State-Machine / Geometric Rules ONLY:* Tab 1 Steps 1–4 webcam posture guidance + static standing photo upload, Tab 2 Cobb calculation + `Auto-PII Redaction` + `Film Scope Gatekeeper` + anatomical convexity direction, and Tab 3 exercise rep/form coaching on `REHAB24-6` exercises (`Arm V-W`, `Arm Abduction`, `Squats`, `Leg Lunge`, `Leg Abduction`, `Elevated Push-ups`).
4. **Anatomical & Geometric Scope Limits:**
   - Tab 1 Step 4 enforces a **90° side forward bend** to avoid 2D self-occlusion compared to the rear-view Adam test.
   - Tab 3 predicts ONLY **2D-observable joint angles** calibrated toward `REHAB24-6` `3D MoCap` references — never attempt to predict unobservable axial rotation.
5. **Mandatory User-Research Safeguards & Non-Clinical Labels:**
   - *Tab 1:* Webcam guidance (Steps 1–4) + static standing photo upload (front / rear views) + Step 5 live walking or short walking clip upload (`5–10s`); screen aid only, non-diagnostic.
   - *Tab 2:* Rule-based border `Auto-PII Redaction`, confidence/landmark-count `Film Scope Gatekeeper` (`CHEST` incomplete warning), anatomical convexity (`Lồi Trái` / `Lồi Phải`) with apex arrow, and explicit UI notice that phone-recapture testing is technical simulation, NOT clinical validation.
   - *Tab 3:* Enforce `Safety Guardrails` warning against deep `Yoga` spinal twists / asymmetric drills, replacing red/yellow AI Cobb alarms and Cobb-based hard locks with a **neutral specialist-referral advisory** displaying holdout error percentile (`p90 |AE| = 14.15°` via `cobb_uncertainty_deg`) and tier-shift notice (`"có thể lệch một bậc; lệch >= 2 bậc 2/97 ca"`, never `"± 6.94°"` confidence-interval wording) while requiring explicit user acknowledgement (`xác nhận đã đọc`) at AAFP referral milestones (`>= 20°`, with urgent specialist review noted at `>= 40°`) — because holdout AI Cobb MAE is `~6.94°` relative to `40°` and AAFP thresholds (`10° / 20° / 40°`) are referral milestones rather than automated lockout gates — while keeping `CHEST_INCOMPLETE` incomplete-film blocking intact.
6. **Measurement Units & Latency Isolation:** All 2D skeletal indicators (`SHD_norm`, `PHD_norm`, `Trunk Tilt`) MUST use **normalized torso-length ratios** or **degrees** — never `cm` or `mm`. The Vietnamese AI Advisor runs asynchronously off the vision thread with deterministic `template fallback`.
7. **Data Redistribution & Volunteer Ethics:** Comply strictly with `Scoliosis1K` academic non-redistribution rules and frame caps in reports. Local validation (`20–30` volunteers with `Informed Consent`, anonymized faces, zero X-rays) evaluates ONLY keypoint jitter, real CPU FPS, `PAV` extractor drift, and rep-counting consistency.
8. **Verified References Only:** Cite strictly `[1]–[6]` in `docs/CONTEXT.md`.
9. **Documentation-First, Zero Silent Drift & Strict Phase Order:**
   - **Execution Order vs. Gate Naming:** Gate labels (`A / B / C / D`) identify subsystems, NOT build order. Strictly execute **Phase 0 (Docs & EDA Lock)** → **Phase 1 (`Gate B` Shared Vision Core)** → **Phase 2 (Tab 1 / `Gate A`)** → **Phase 3 (Tab 2 / `Gate C`)** → **Phase 4 (Tab 3 / `REHAB24-6`)** → **Phase 5 (Web Platform, Volunteers & Optional `Gate D`)**.
   - **Doc-First Before Coding:** Never write feature or training code until the active Phase specification (Entry Gate, allowed files, Exit Gate, verification commands) is locked in `docs/superpowers/plans/POSEBALANCE_MASTER_PHASE_PLAN.md` and `docs/WORKFLOWS.md`. Work strictly one Phase/Branch at a time with zero cross-phase overlap.
   - **Sync-After-Every-Change:** After ANY code, script, split, or benchmark update, immediately update `docs/CONTEXT.md`, `docs/TECH_ARCHITECTURE.md`, `docs/EXPERIMENTS_AND_METRICS.md`, `docs/WORKFLOWS.md`, and `docs/superpowers/plans/POSEBALANCE_MASTER_PHASE_PLAN.md` in the same session, and run `python scripts/verify_docs.py --stage all` plus the Phase's tests before claiming completion.

---

## 3. Repository & Verification Gate

```powershell
python scripts/verify_docs.py --stage all
```
