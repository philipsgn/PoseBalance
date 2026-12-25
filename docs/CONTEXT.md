**Step 0 Claims Audit & Neutral Guardrail Refactor (2026-12-18, 0 GPU):**
1. **Guardrail & Repo Tracking (`AGENTS.md`, `PRD.md`, `.gitignore`, `verify_docs.py`, `safety_guardrails.py`, `src/advisor/*`, `web/*`):** Removed `/AGENTS.md` & `/docs/` blanket ignores (ignoring only untracked draft/archive files so clean `AGENTS.md` and `docs/` are tracked in Git). Replaced red/yellow AI Cobb warning banners (`25°–40°`) and automated AI Cobb hard lockouts (`>= 40°`) with a **neutral specialist-referral advisory** (`SPECIALIST_REFERRAL_ADVISORY`) displaying holdout error percentile `p90 |AE|` (`cobb_uncertainty_deg` default `14.15°`) and tier-shift notice (`"có thể lệch một bậc; lệch >= 2 bậc 2/97 ca"` — never `"± 6.94°"` confidence-interval wording in UI/PDF) plus mandatory user acknowledgement (`xác nhận đã đọc`) at AAFP milestones (`>= 20°`, with urgent specialist review noted at `>= 40°`). Kept `CHEST_INCOMPLETE` (`forward_blocked`), `Yoga` twist guard, and `6/6` Phase 4 SHA-256 locks intact.
2. **Step 0 v3 Claims Audit (`scripts/audit_step0_claims_table.py`, `scripts/audit_tab2_solver_cv384.py`, `results/2026-12-18/step0_claims_audit/` — *[Historical Step 0 baseline snapshot on legacy single-seed `models/tab1_gait.onnx` (`685860d0` / fallback `43abec0a`); superseded in active runtime by frozen `Phase 8-Tab1` `A2` (`models/tab1_gait_a2_p8_v1.onnx`, `SHA-256: 253f04be3256ca0da93e3d768236f34230056a1c79267ef3db55a8f83b14c92f`, `TEST_SET AUROC = 0.8340`, threshold `0.7740661849134934`, no `%` shown in UI/PDF)]*):** (a) **Tab 1 (`Scoliosis1K-Pose`, historical Step 0 baseline):** Headline metric in Step 0 was binary **Positive-vs-Rest AUROC = `0.8134`** (**do NOT claim 3-class classification** because `Neutral OvR AUROC = 0.4914` was random-chance level on single-seed baseline; now superseded by `Phase 8-Tab1` `A2` `0.8340` / Neutral OvR `0.7478`); Tab 1 Web UI & PDF display **2-level `Positive-vs-Rest`** (`"Tín hiệu cần kiểm tra"` vs `"Chưa ghi nhận tín hiệu bất thường rõ"`, zero `"nguy cơ cao"`, historical Step 0 validation-locked `Spec >= 90%` threshold `0.365628` -> Test `Sens 0.5728 / Spec 0.8485`, now superseded in production by `Phase 8-Tab1` `A2` refit-`VAL` threshold `0.7740661849134934` -> Test `Sens 0.5227 / Spec 0.9242`) plus illustrative hypothetical-prevalence PPV with real field prevalence marked **`UNVERIFIED`**; deployed `0.5057` is seed 43 only vs 3-seed Macro-F1 `0.4759 ± 0.0774`, constant-Positive floor `0.2392`, `ECE-15 = 0.1598` (`T=1.0`, `TEST_SET n=749` shifted `55.94% Positive`); (b) **Tab 2 (`AASCE`):** Cobb solver on 68 GT landmarks (`97` holdout) achieves `0.0026°` MAE (`max 0.0137°`), 100% of `+17.3339°` bias in `10–20°` comes from HRNet-W18 landmark error (`+17.3329°`), end-to-end `p90 |AE| = 14.1511°`, off-by-1 `30/97`, off-by-2+ **`2/97`**; Gaussian NME noise simulation strictly on **`384` CV images** (`median 0.01186` / `mean 0.02585`, 3 seeds) reproduces the low-band positive bias (`<10° +21.06°/+55.68°`, `10–20° +18.19°/+50.89°`) under `baseline_raw_max`, while solver smoothing/spline variants (`savgol_angle_smooth` clean `1.97°` / median `6.81°`, `centerline_spline_inflection` clean `3.84°` / mean `6.49°`) are benchmarked strictly on `384` CV without touching holdout; (c) **Tab 3 (`REHAB24-6`):** Near-balanced clean Form labels (`52.79%` correct) give **3-seed random-permutation chance `0.5084 ± 0.0028`** (`majority 0.3455`) — raw `0.4983` and FT-1 `0.5432` MUST be compared against chance (`~0.5084`), not only vs raw. **Squats** (`0.3395 → 0.5062`) and **Leg Abduction** (`0.5029 → 0.5925`) were chosen post-hoc (`ước lượng lạc quan`); **Arm V-W** & **Arm Abduction** are labeled `chưa phát hiện khác biệt`; **Leg Lunge** (`-0.0469`) excluded from primary demo; per-exercise CIs unadjusted; never claim FT-1 improves Squat angle MAE (`26.30°` raw); `c17→c18` CI includes `0` (`chưa chứng minh lợi ích hiệu chỉnh`).
3. **Phase 8 Protocol Locked (Wait Notebook Review Before Kaggle Push):** Audit 5 folds on 744 TRAIN and select via separate 5-fold StratifiedGroupKFold on 595 FIT (`3` seeds, **printing exact class counts per fold**; logging **EVERY config tried**; **preregistered ablation: binary `Positive-vs-Rest` output head vs 3-class output head**; mirror + keypoint swap as *giả thuyết cần kiểm chứng*) → refit CV winner on **`595 FIT`** → calibrate on **`149 VAL`** → test ONCE on `749 TEST` (prior diagnostic use disclosed), reporting **`Positive-vs-Rest`** (`AUROC`, `Sens@Spec 80%/90%`, Val-locked threshold, hypothetical PPV) alongside `3-seed Macro-F1`.

Phase 5 Tab 1 uses rule-based framing, stillness and step transitions for the five-step webcam scan. Guided Scan v2 adds rear standing, median/IQR posture measurements and a webcam gait motion check with an explicit skip. The summary pairs completed posture measurements with local browser images. *[Historical Phase 5 note: "Model softmax is shown as a score" was superseded in `Phase 8-Tab1` — UI (`web/static/app.js:2288-2295`) and PDF (`src/advisor/pdf_report.py:100-103`) strictly hide individual percentage `%` probabilities and render only the 2-level thresholded signal or explicit `ABSTAINED` re-record notice.]* Live accuracy, volunteer repeatability and rear-bend clinical validity remain UNVERIFIED for this revision.

**Phase 7d · HOLD_VERIFIED (2026-12-17)** — Keep B0 + FT-1. Private Kaggle run `phanphat/17-12-phase7d`, 18/18 inner fits, Tesla T4 ×1, 529.0 s notebook measurement (0.147 T4-h before packaging). At 34 ms, Ex4 c17→c18 MAE 6.222 → 6.361 (3/9 people improved, 0/3 cadences improved). Ex5 pooled MAE 10.704 → 9.019 (6/8 improved) but extras 12.67 → 18.33 per seed and matched specificity 0.4803 → 0.4758. No isolated export, outer scoring, refit or runtime change. Branch 5C OPEN, solo n = 1, clinical validity and Tab 1 subject-disjointness UNVERIFIED.

Scope is a paired comparison on reused inner validation, with no claim of generalization. Local evidence in `results/phase7d/audit_17_12/report.html`.

**Phase 7c-2c · CPU DONE / HOLD B0** — Ex2 dwell and one-second win give identical matched FT-1 changes at all cadences. B0 → both form percentages 52.19 → 58.61 / 50.39 → 58.10 / 53.08 → 58.46 (native / 34 / 55 ms). FP 49 → 130 / 55 → 131 / 84 → 133, specificity 77.10 → 39.25 / 74.30 → 38.79 / 60.75 → 37.85. No event, IoU, C2/C3 or other exercise drift. No runtime edit. Phase 7d inner audit completed separately. Branch 5C OPEN, solo n = 1, subject generalization and clinical validity UNVERIFIED.

At 34 ms, 7/9 recorded people improved, one tied and one worsened. PM_110 fell from 54.55% to 20.45%. A positive is a rep marked correct.

**Phase 7c verification scope** — Root discovery included downloaded repositories and dependency suites under results/ (193 collection errors). Configure pytest.ini with testpaths = tests for the 32 project modules. Verify with python -m pytest --basetemp=.pytest_cache/phase7c. No downloaded files removed.

**Phase 7c · CPU ablations DONE / HOLD B0** — 130 views, 2114 clean view-reps per cadence, 3 streams, 1-thread ORT. At 34 ms, FT-1 Ex5 MAE 5.944 → 4.111 with deepest knee (5/8 people improve), but extras 25 → 39. Ex2 W minimum improves matched form 50.39% → 58.38% without reducing MAE (2.958). Combined E7c-1b + E7c-2a improves pooled MAE 2.992 → 2.738 and matched form 54.33% → 56.01%, yet extras increase 212 → 233. No promotion. Deployment refit, subject generalization and clinical validity UNVERIFIED. Solo n = 1, Branch 5C OPEN.

Arm V-W keeps the same counts. Changing the retained W frame changes temporal pairing, so a higher matched agreement does not prove better accuracy on identical repetitions.

**Phase 7b P0 · CPU attribution DONE, Phase 7 IN_PROGRESS** — At 34 ms (GT / MoCap / pixel / FT-1), Ex5 348 / 200 / 255 / 249, Ex4 420 / 378 / 326 / 354, Ex2 416 / 438 / 490 / 473. Replay of 130 views matches Sprint 0 FT-1 events at native, 34 and 55 ms. No retraining, threshold or runtime change. Solo n = 1, Branch 5C OPEN. Live and clinical validity remain UNVERIFIED.

Ex5 has 8 recorded participants, Ex4 and Ex2 have 9 each. At 34 ms FT-1 undercounts in 7/8 and 8/9 respectively and overcounts Ex2 in 8/9. Do not treat missing people as zero-error observations.

**Phase 7 · IN_PROGRESS (0-GPU diagnostics DONE; GPU finetunes pending)** — Local deployment replay, 130 views, 1-thread FT-1 edge. Native / 34 / 55 ms raw counts 2044 / 2045 / 2075 vs 2144 view-reps. After valid-mask filtering 2026 / 2027 / 2065. Clean GT 2114 (15 masked per camera), filtered MAE 3.000 / 2.992 / 2.731 reps per view. NB2 test NLL / ECE-15 / Macro-F1 at T=1: 0.9620 / 0.1598 / 0.5057. Keep raw. WebSocket Ex2 primary and fallback pass with mocked inference. Solo n = 1, Branch 5C OPEN. Live accuracy and participant independence UNVERIFIED.

Counts include two views of the same movements. Cadence agreement cannot establish accuracy. Refitted deployment weights saw these subjects. No clinical or unseen-subject inference.

**Baseline Lock & Phase 6–9 Roadmap (2026-12-17):** **`Phase 0–5`** are locked as the verified **Capstone Baseline (`0d8d278`)** (`237 passed, 0 failed, 9 skipped`, `6/6` Phase 4 FT-1 locks, Gate C `3/3` `p95 <= 1,000 ms/image`, `130`-view `FT-1` cross-cadence + `WebExerciseCoach` `Ex2` guard, Spine–Breathing–Core Mobility Academy + GitHub Pages `_site/`). **`Phase 6 → Phase 9 (Road to Production)`** are formally planned in `docs/superpowers/plans/POSEBALANCE_MASTER_PHASE_PLAN.md` Section 7 and `docs/WORKFLOWS.md`: `Phase 6` (`EXIT_GATE_PASSED` — Video/GIF-First Academy Hybrid 2027, reusing 10 existing `.webm` loops + generating `< 300 KB` offline loops with future `ai_video_slot` readiness), `Phase 7` (AI Finetune & Calibration v2), `Phase 8` (Hospital IRB Clinical Validation & HITL), and `Phase 9` (Cloud Deploy & Observability). Scope stays solo local `n = 1`, `Branch 5C OPEN`, and clinical/first-in-Vietnam claims `UNVERIFIED`.

**Phase 5 · Học viện** — Học viện hướng dẫn quan sát tư thế, thở cơ hoành và vận động hỗ trợ. Ước lượng Cobb từ webcam vẫn UNVERIFIED. Phạm vi solo n = 1, Branch 5C OPEN.

**Phase 6 · Exit Gate PASS (2026-12-17)** — `breath_360.webm` 279,719 bytes (12 s, 4–2–6) and `posture_levels.webm` 177,996 bytes (6 s), both 12 fps. Reused 10 anatomy loops, verified 12 static posters. Local Playwright on FastAPI and Pages at 375×812 and 1280×900 passed playback, pause, resume, reset, 6/6 exercise links and reduced motion (12/12 posters), zero 404 or horizontal overflow. Pytest 238 passed, 0 failed, 9 skipped (Torch unavailable). FT-1 6/6 MATCH. Solo n = 1, Branch 5C OPEN. Phase 6 committed at dac8aa5.


**Final Technical Acceptance & Scope Update (2026-12-17, solo local testing `n = 1`):** (1) **Gate C Tab 2 Latency Re-Verified (3/3 runs `<= 1,000 ms/image`):** On the 4-logical-CPU laptop with default 1-pass `enable_tta_uncertainty=False` (`models/tab2_xray_68lm.onnx`, SHA-256 `d5a7826d...`, `results/2026-12-17/final_acceptance/tab2_gate_c_recheck_run{1,2,3}.json`), `file_to_result_runtime` achieved `all` p95 `863.91 / 650.61 / 654.86 ms` (median `569.42 / 535.78 / 533.61 ms`) and `quality_accepted (n=22)` p95 `864.85 / 652.06 / 657.12 ms` (`402.16 / 402.63 / 402.30 MiB` Peak RSS). (2) **Tab 3 130-View `FT-1` Cross-Cadence Replay & `Ex2` Web Runtime Fix:** Auditing all `130` `REHAB24-6` views (`964,822` frames, `pad_mode="edge"`, 1-thread ORT) uncovered a latent defect in frozen `src/tab3_coach/exercise_fsm.py` line 77 (`Ex2 Arm V-W` sets `eccentric == ret == metric < 100`, firing `17,433 / 17,103 / 10,679` chatter reps across `24` views). Added `WebExerciseCoach` inside `src/tab3_coach/web_runtime.py` (keeping all `6/6` Phase 4 SHA-256 locks intact!) requiring `PEAK (> 145°)` before returning `< 100°` commits a rep: post-fix replay (`results/2026-12-17/final_acceptance/tab3_ft1_cross_cadence_130views.json`) cuts `Ex2` to `478 / 478 / 477` (`100.0%` exact `native vs 34ms`, `95.83%` within-1-rep `native vs 55ms`), and pooled `130` views to `2,044 / 2,045 / 2,075` reps (`native vs 34ms` `98.46%` exact / `99.23%` within-1-rep; `native vs 55ms` `70.00%` exact / `93.08%` within-1-rep; buffer-synced stepwise parity PASS on `PM_000/c17` `[7, 5, 2]` and `PM_003/c17` `[18, 7, 11]` after syncing `Ft1WebCoachAdapter` buffers with `WebExerciseCoach` resets — eliminating stale pre-rep leak that had skewed `PM_003/c17` to `[18, 15, 3]`, `max_abs_angle_diff_deg = 1.53e-5°`, `0.5434 / 0.5264 ms/frame`). (3) **GitHub Pages Bundle:** `scripts/build_gh_pages.py --out _site` exited `0`. (4) **Solo Testing Scope:** Local live validation is restricted to the author (`n = 1`); multi-volunteer (`20–30`) repeatability, clinical rear-bend accuracy, `Scoliosis1K` participant mapping, and `Branch 5C OPEN` webcam `< 35 ms` / `p95 < 45 ms` gate remain `UNVERIFIED` / `OPEN`.

**Direction 1+ Research & Reliability Extensions (2026-12-16, 0 GPU, 0 new DL models):** (1) **Tab 2 TTA Flip-Equivariance & Photometric Uncertainty (`src/tab2_xray/`):** Because frozen Gate C `models/tab2_xray_68lm.onnx` outputs post-sigmoid `confidences` saturated near `1.0` (`[1, 68]`, not 4D heatmaps), added deterministic `propagate_cobb_uncertainty` (2x2 covariance Cholesky Monte Carlo), `unflip_xray_landmarks`, `apply_gamma_xray`, 4D heatmap hook (`decode_outputs_with_uncertainty`), and opt-in 4-pass TTA (`estimate_xray_tta_uncertainty`, `enable_tta_uncertainty=False` default for one-pass WebApp upload). On `97` holdout scans (`results/2026-12-16/ai_reliability/tab2_risk_coverage_report.json`, `apply_clahe=True`), non-saturated `tta_cobb_std_deg` doubles Spearman vs Main Cobb error (`+0.3253` vs `+0.1639`) and lowers expected Main Cobb AURC (50–100%) to `5.1215°` (vs `5.2837°`), while `tta_flip_disagreement_norm` reaches Spearman `+0.4587` vs NME (`NME AURC = 0.021578`, `80%` Convexity `96.15%`); `cobb_mc_std_deg` (`median = 5.3841°`) covers `58.76%` within `±1.0σ` and `78.35%` within `±1.96σ` (3 extra TTA passes add `2,368.9 ms` mean / `4,243.01 ms` p95 when opted in); (2) **Tab 1 Prior-Shift Diagnosis (`scripts/analyze_tab1_prior_shift.py`, `results/2026-12-16/ai_reliability/tab1_prior_shift_analysis.json`):** Verified `FIT_SET`/`VALIDATION_SET` (`n=595`/`149`, ~`8:1:1` Negative-dominant) vs `TEST_SET` (`n=749`, `27.24%` Neg / `16.82%` Neu / `55.94%` Pos; `KL(test||val) = 0.752774 nats`, `JS = 0.15966 nats`). At T=1.0, source-prior sensitivity gives Macro-F1 0.0960 (empirical validation prior), 0.1427 (uniform), and 0.3618 (mean validation probabilities), compared with raw 0.5057. Inverse-frequency cross-entropy is a plausible mechanism for a source-posterior mismatch. These runs do not establish causality. The target-prior oracle improves NLL/ECE and lowers Macro-F1 to 0.3665. Runtime `temperature = 1.0` remains locked under `HOLD_RAW_T1_DUE_TO_PRIOR_SHIFT`. The output reports diagnostic 1.96 × SD as `main_cobb_1_96_std_deg` (MC, assuming independent landmarks) or `tta_cobb_1_96_std_deg` (SD across four views). The multipliers do not imply calibrated 95% coverage. Gate C acceptance uses its existing file-to-result benchmark. Branch 5C remains OPEN; volunteer repeatability, clinical rear-bend accuracy, and live cross-cadence Tab 3 equivalence remain UNVERIFIED.

Phase 4 deployment source locks protect the offline FT-1 recipe. Phase 5 edge padding, safety-preserving reset and connection-local history live in `src/tab3_coach/web_runtime.py`.

**Direction 1 audit repairs.** Tab 3 preserves the Cobb warning, lock and incomplete-film block on reset. NB4 fallback keeps causal history per socket, and FT-1 is reported as available after both ONNX sessions load. Tab 1 requires explicit promotion and the active ONNX SHA-256 before using a fitted temperature. Its current temperature is 1.0. Tab 2 draws the two midlines used by the Cobb solver. On the 97-image CLAHE holdout, full-coverage MAE is 6.9357° and convexity accuracy is 94.85%. Tie-aware AURC is 5.2837° with bounds 5.2834°–5.2841°. The near-saturated confidence is insufficient to establish a selection benefit. Branch 5C remains OPEN. Volunteer repeatability, clinical rear-bend accuracy and live cross-cadence equivalence remain UNVERIFIED.

On 2026-12-16, real Chrome webcam runs (`chrome_full_three_threads.json`, `chrome_full_three_threads_repeat.json`) completed Guided Scan v2 (`CLASSIFIED`), and a live Edge run (`edge_stationary_skip.json`, `edge_stationary_skip.pdf`) verified stationary warning, explicit skip, Vietnamese voice output and exported PDF. Latency tuning is frozen at `55 ms` capture pacing, `MediaPipe Full (3 threads)`, `640 px` max input (`Branch 5C OPEN` solely on the unmet `< 35 ms` / `p95 < 45 ms` webcam gate). Nhánh 1 minimalist UI + 5-flow product regression (`tests/test_product_regression.py`), Nhánh 3 `PM_008` `c18` `28→29` cold-start ONNX audit (`results/2026-12-16/tab1_v2_live/squats_c18_rep29_audit.json`, `tests/test_tab3_c18_cadence_regression.py`), and local server Peak RSS (`results/2026-12-16/tab1_v2_live/webapp_memory_probe.json`: `410.680 MB` working set / `576.523 MB` commit with `MediaPipe Full 3-thread VIDEO` + all 3 production ONNX models) are recorded.

Front and rear views report knee height difference and pelvis-to-ankle-midpoint offset in torso-length ratios. These projected measures are descriptive and leave the hold criteria intact. The shoulder-to-hip midpoint line estimates projected trunk inclination. The webcam geometry cannot measure vertebral curvature or rib prominence.

The local AASCE labels refer to X-rays and have no paired rear-bend RGB images in this release. REHAB24-6 provides exercise motion-capture markers and joints but no paired clinical rib-prominence or Cobb labels. These sources are insufficient to verify clinical outputs from the Tab 1 rear-bend photo.

Branch 5C audit reproduced false rear-bend contours on synthetic nuisance scenes and five frontal REHAB24-6 negative frames. The experimental estimator now requires a known horizontal reference and applies conservative contour rejection. Its photo route reads bounded raw image bodies in memory and does not add results to the profile or PDF. Rear-bend clinical accuracy remains UNVERIFIED.

Branch 5C cadence reports count only distinct, complete Edge sessions with recorded camera settings and all eight measured blocks. Partial JSON remains available for diagnosis.

Three complete 34/55 ms Edge comparisons were recorded at 640 × 480 and 20 FPS. Both arms missed the existing webcam latency gate in every session. Latency tuning was subsequently halted by decision, keeping `55 ms` pacing (`MediaPipe Full 3 threads`, `640 px` max input) frozen and Branch 5C `OPEN`; live Tab 3 cross-cadence repeatability and worker-only rep parity remain `UNVERIFIED`.

Branch 5C profiles an opt-in JPEG worker candidate on the same camera and vision configuration. Browser timing and live Squats results determine whether to promote it.

The latest Branch 5C technical replay uses only the existing REHAB24-6 recording on loopback. It checks the browser and inference pipeline without new participant capture.

Branch 5C compares the opt-in paint and RGB preparation candidate with the current build using the same local replay and the frozen latency endpoint.

The bounded capture-phase test compares current timer admission and rAF-aligned admission on the existing REHAB24-6 replay. The browser starts the latency clock at the original timer tick for both paths.

The browser timing report records whether the scan finished. Partial timing snapshots support engineering analysis of webcam stalls.

Tab 1 overlay projection has browser-script regression coverage in mirrored and unmirrored non-square frames. The anatomical limits of projected landmarks also apply to those overlay lines.

Both Tab 1 instructions and the webcam scan start with a frontal view before moving to rear observation.

The webcam waits for an explicit choice at the gait step. Users can begin gait capture or finish with posture results and an explicit skipped-gait status. A live Edge run verified the stationary warning, the skip status and the resulting PDF.

On the test laptop, Edge exposed Microsoft Hoài My Online as a Vietnamese browser voice and the operator confirmed hearing Vietnamese through the laptop speaker. Chrome used the beep fallback during the measured trial.

The four-logical-CPU replay audit retains the three-thread Tab 1 candidate: four threads did not consistently lower pose-stage p95.

Phase 5 Tab 1 uses a three-thread CPU configuration for its live MediaPipe Full extractor after the local paired replay. This configuration retains one pose. The real Chrome scans completed five steps (`chrome_full_three_threads.json`), the subsequent Edge run verified stationary warnings, skipped-gait status and PDF export (`edge_stationary_skip.pdf`), and all live sessions exceeded the unchanged webcam latency gate (`Branch 5C OPEN`).


Tab 1 hardware verification uses the local debug summary to collect capture-to-paint proxy timing and frame evidence captions.

A real Chrome session reached the side bend and displayed the joint visibility rejection. The side bend (now Step 4) checks one complete visible side, and subsequent five-step Chrome scans completed Step 4 end-to-end (`chrome_full_three_threads.json`). Cross-session live repeatability and clinical accuracy remain UNVERIFIED.

FT-1 deployment refit completed on private Kaggle: three locked fits (42/123/777), 5,952 steps and 3,042,756 samples each, 10 participants/130 views and 15 erroneous reps masked. Seed 42 ONNX parity passed at `2.2888e-5°`; 25° warning and 40° lockout passed. Laptop comparison selected one ORT thread (calibrator p95 `0.682/0.538/0.472 ms`; COCO17→FSM `0.841/0.598/0.549 ms`, 3 × 300 frames); two and four threads also passed. Phase 4 acceptance is CLOSED for the frozen FT-1 package. No outer labels were read/scored; the one-shot benchmark reuses rep-views and its c17→c18 paired CI includes zero. Phase 5 still owns webcam→UI measurement and WebApp default integration. [Deployment refit evidence](../results/2026-12-14/ft1_aspect_inner/deployment_refit/README.md)

FT-1 checkpoint fallback passed the fixed directional Cross-View point criteria on the reused outer benchmark. The FT-1 artifact is now verified for Phase 4 acceptance; the deployed WebApp default remains NB4 until Phase 5 integration. [FT-1 outer results](../results/2026-12-14/ft1_aspect_inner/outer_checkpoint_fallback/README.md)

FT-1 outer protocol is frozen for one confirmation. The existing 18 inner checkpoints and legacy NB4 outer weights cannot supply the pixel-metric outer fit roster. No outer score has been generated. [FT-1 outer protocol](../results/2026-12-14/ft1_aspect_inner/outer_checkpoint_fallback/README.md)

The opt-in FT-1 checkpoint runtime matched 6,432 frozen inner predictions and passed parity and three repeated laptop timing runs. Baseline v1 and Phase 4 OPEN stay in effect. [FT-1 runtime verification](../results/2026-12-14/ft1_aspect_inner/README.md#ft-1--runtime-onnx-và-ba-checkpoint-fsm)

The fixed three-checkpoint pixel fallback completed a zero-fit inner replay of 18 archived artifacts. Phase 4 is OPEN and Baseline v1 remains frozen. [FT-1 checkpoint replay](../results/2026-12-14/ft1_aspect_inner/README.md#ft-1--dùng-góc-pixel-ở-ba-checkpoint-cố-định)

FT-1 integrated residual remains an inner-only research candidate. Retain the geometry-only reference, Baseline v1, and the open Phase 4 gate. [Integrated inner rep audit](../results/2026-12-14/ft1_aspect_inner/README.md#audit-thất-bại-ở-inner-2-và-3)

Integrated FT-1 completed 18 inner fits on Tesla T4 using the same REHAB24-6 and NB1 source references as the prior FT-1. Baseline v1 and Phase 4 OPEN remain unchanged. [Integrated FT-1 verification](../results/2026-12-14/ft1_aspect_inner/README.md)

FT-1 integrated inner training is implemented and queued locally. Historical NB4 weights are used for CPU-only diagnostics because the archived inner parent does not contain checkpoints. [Integrated FT-1](../results/2026-12-14/ft1_aspect_inner/README.md)

FT-1 confirmed the frozen pixel-metric geometry in one replay across 60 Cross-View outer folds on reused rep-views. Baseline v1 remains frozen; Phase 4 stays OPEN for the integrated causal calibrator. [FT-1 one-shot verification](../results/2026-12-14/ft1_aspect_ratio/outer_once/README.md)

The ratio-aware FT-1 configuration is selected for a single future outer confirmation. Baseline v1 remains frozen and the outer test was not opened. [FT-1 inner follow-up](../results/2026-12-14/ft1_aspect_ratio/README.md#truy-nguyên-tập-inner-3-và-6)

FT-1 dimension-aware CPU replay beat raw and parent in 8/10 inner subsets. Baseline v1 remains frozen and Cross-View acceptance is OPEN. [FT-1 geometry replay](../results/2026-12-14/ft1_aspect_ratio/README.md)

The FT-1 c17-to-c18 rep audit identifies axis-wise normalization before angle computation in the archived Gate B cache. Freeze a zero-GPU pixel-metric replay proposal. Cross-View stays OPEN. [FT-1 rep audit and proposed protocol](../results/2026-12-14/ft1_rep_balance/README.md)

FT-1 diagnostic isolated 46 Leg Lunge knee-extension false negatives in c17→c18 at alpha=0.50. Baseline v1 remains frozen and Cross-View F1 remains open. [Leg Lunge audit](../results/2026-12-13/nb4_13_12/rep_flip_audit/README.md#leg-lunge--duỗi-gối-c17c18)



# Project Context — PoseBalance

FT-1 oracle checkpoint diagnosis completed on frozen inner validation. Oracle substitution improved pooled Macro-F1 but did not consistently improve each exercise. Cross-View remains OPEN. [FT-1 Oracle checkpoint audit](../results/2026-12-14/ft1_rep_balance/oracle_checkpoint_readout.md)

FT-1 rep-balance errors are traced to paired archived rep labels. Cross-View stays OPEN. [FT-1 rep-balance error audit](../results/2026-12-14/ft1_rep_balance/README.md)

FT-1 rep-duration balancing completed 18 inner fits. It passed 1/10 subsets and remained below raw. Cross-View stays OPEN. [FT-1 rep-balance validation](../results/2026-12-14/ft1_rep_balance/README.md)

The FT-1 margin-guard failure was attributed on paired archived rep labels. Cross-View stays OPEN. [FT-1 margin failure audit](../results/2026-12-14/ft1_limb_event/README.md)

FT-1 margin guard completed inner validation with zero new fits. It did not pass the locked selection criterion, and Cross-View stays OPEN. [FT-1 margin results](../results/2026-12-14/ft1_limb_event/README.md)

FT-1 limb-event rep audit found all ten inner subsets improved over the trained parent, with seven still below raw. Cross-View remains OPEN. [FT-1 limb-event rep audit](../results/2026-12-14/ft1_limb_event/README.md)

FT-1 limb-event weighting finished 18 inner fits. It passed 3/10 subsets and stayed below raw in the pooled comparison. Cross-View remains OPEN. [FT-1 limb-event validation](../results/2026-12-14/ft1_limb_event/README.md)

FT-1 one-way rep audit identifies opposing errors within the same permitted flip. Cross-View F1 remains OPEN. [FT-1 polarity audit](../results/2026-12-14/ft1_source_offset/README.md)

FT-1 one-way correction was evaluated on inner validation only. It missed the locked criterion overall, and Cross-View remains OPEN. [FT-1 one-way results](../results/2026-12-14/ft1_source_offset/README.md)

The FT-1 source-offset rep audit locates the main c17-to-c18 drops in Arm V-W and Arm Abduction. Cross-View remains OPEN. [FT-1 rep audit](../results/2026-12-14/ft1_source_offset/README.md)

FT-1 source-offset completed its 18 inner fits. The candidate failed inner validation and Cross-View stays OPEN. [FT-1 source-offset results](../results/2026-12-14/ft1_source_offset/README.md)

FT-1 exercise routing mostly retained raw for c17-to-c18. A matched source-view angular-offset augmentation is proposed; Cross-View remains OPEN. [FT-1 failure analysis](../results/2026-12-14/ft1_multiview/README.md)

FT-1 exercise routing was evaluated with zero new GPU fits. It passed the locked paired criterion in 2/10 inner subsets. Cross-View remains OPEN. [FT-1 cross-fit results](../results/2026-12-14/ft1_multiview/README.md)

FT-1 direction-specific attribution is available. Validation-only exercise routing is proposed, and Cross-View remains OPEN. [FT-1 rep audit](../results/2026-12-14/ft1_multiview/README.md)

FT-1 multi-view augmentation completed and beat the pooled inner-validation references, but passed the locked selection rule in only 5/10 subsets. Outer test stays closed and Cross-View F1 stays OPEN. [FT-1 multi-view results](../results/2026-12-14/ft1_multiview/README.md)

FT-1 follow-up traced the narrow gain from raw knee to an offsetting FN/FP trade-off in c17→c18. Cross-View remains OPEN. [FT-1 analysis and protocol](../results/2026-12-14/lunge_inner/README.md)

FT-1 completed 18 inner fits. The raw-knee candidate missed validation, so Cross-View F1 remains OPEN and Baseline v1 is unchanged. [FT-1 validation](../results/2026-12-14/lunge_inner/README.md)

### Baseline v1 Freeze & Phase 5 Web-App-First Decision (2026-12-14)
User approved freezing **Phases 0–4 as Baseline v1** (`Phase 0`: `DONE`, `Phase 1 / Gate B`: `DONE` `MediaPipe full_max640_p1`, `Phase 2 / Gate A`: `PASS` `ST-GCN-lite`, `Phase 3 / Gate C`: `CLOSED / PASS` `HRNet-W18 FP32` pooled p95 `478.42 ms` all / `481.58 ms` accepted, `Phase 4 / Tab 3`: **`BASELINE_FROZEN — Cross-View F1 OPEN`**) and entering **Phase 5 (Web App First — Local Baseline v1)** so live end-to-end laptop measurements guide a dedicated **Post-Baseline Finetune v2 Backlog (`FT-1..FT-4`)**. Tab 3 Web UI defaults to NB4 ONNX `Residual MLP` (`results/2026-12-12/nb4/PoseBalance/models/tab3_angle_calib.onnx`), exposes a technical `Raw 2D / Calibrated` toggle, and displays a fixed `"Baseline v1 · Cross-View đang tối ưu"` badge.

The fixed NB4 raw-trunk candidate was evaluated once on the archived folds. Phase 4 remains OPEN because Cross-View Macro-F1 is below raw. [Raw-trunk audit](../results/2026-12-13/nb4_13_12/raw_trunk_acceptance.md)

The NB4 rep flip audit identifies trunk-tilt threshold crossings as the only failing check in 49 Leg Abduction true-positive-to-false-negative rep–seed observations at alpha=0.50 in c17→c18. A fixed post-result follow-up is documented locally. Phase 4 remains open. [Rep flip audit](../results/2026-12-13/nb4_13_12/rep_flip_audit/README.md)

Phase 4 remains OPEN. The locked NB4 post-result study improved LOSO clean rep Macro-F1 from 0.4983 to 0.5187 with α=0.50, while pooled Cross-View clean rep Macro-F1 fell to 0.4794. The candidate is not promoted. [NB4 audit](../results/2026-12-13/nb4_13_12/README.md)

NB4 post-result study approved. One Gate B Residual MLP and fixed alpha=0.50 will be evaluated on the frozen folds. Phase 4 remains OPEN following the study results above.

Phase 4 acceptance audit found NB4 runtime and safety checks passed, with calibrator median 0.283 ms and p95 0.389 ms on 600 timed laptop frames, 22 tests passed, and archived trained-model parity 3.81e-5. Phase 4 remains OPEN because Gate B Cross-View all-rep Macro-F1 fell from 0.4973 to 0.4635 and clean Macro-F1 from 0.4983 to 0.4643. LOSO improved. The archive omits per-direction held-out predictions. Phase 5 awaits the Phase 4 Exit Gate. [Acceptance evidence](../results/2026-12-13/phase4_acceptance/README.md)

Gate C is CLOSED (PASS) under the approved post-result static budget. Production winner HRNet-W18 FP32, NB3 13-12-nb3, uses three ORT intra-op threads, one inter-op thread and intra-op spinning disabled. Three independent default-runtime sessions qualified, with pooled file-to-result p95 478.42 ms overall and 481.58 ms for quality-accepted requests. Trained parity 1.81e-5 and 34/34 Tab 2 and QualityGate tests passed. Phase 4 acceptance is now active. [Acceptance evidence](../results/2026-12-13/gate_c_tuning/README.md)

Acceptance replays on the approved HRNet-W18 FP32 artifact (2026-12-13) failed the static p95 budget across sessions. Baseline file-to-result p95 was 1247.19, 828.69 and 1734.97 ms. The 4-thread ORT configuration with intra-op spinning disabled recorded 658.02, 561.90 and 1364.99 ms, with pooled p95 1133.79 ms. Gate C remains OPEN on latency. Phase 4 awaits the Phase 3 Exit Gate. [Acceptance evidence](../results/2026-12-13/gate_c_acceptance/README.md)

Approved post-result decision (2026-12-13): HRNet-W18 FP32 from phanphat/13-12-nb3 is the Tab 2 deployment candidate. The static X-ray budget is p95 <= 1,000 ms/image on the four-logical-CPU laptop, timed from local file read through the application response including image guards and Cobb. Webcam Pass 1 uses median and mean < 35 ms/frame with p95 < 45 ms/frame. Preserve the results under the original budget in the historical audit. Gate C closure requires fresh acceptance evidence.

The 8304dd0 Kaggle log records setuptools 84.2.1 and MMEngine get_installed_path failing to import pkg_resources after Agg was active. NB3 pins setuptools 80.9.0 and checks pkg_resources during setup validation. The pretraining probe runs two optimizer steps per candidate and checks CPU ONNX Runtime decoding on one development image after those steps. Each candidate must report two steps and decoded parity at most 1e-4. The report preserves GPU allocator peaks if the export stage fails. This diagnostic uses probe weights. CUDA/AMP, VRAM and trained exports remain UNVERIFIED on Kaggle. Gate C remains OPEN.

Kaggle version 15 at d8b4d5a completed package installation and CUDA detection, then failed in MMPose registration because the worker inherited MPLBACKEND=module://matplotlib_inline.backend_inline. NB3 now passes MPLBACKEND=Agg to validation, GPU probe and training workers; the Tab 2 CLI also selects Agg before running. The import validation registers all MMPose modules before GPU probing. CPU regression reproduced missing-inline failure and verified the repaired CLI registry import. Full Kaggle three-model probe and training remain UNVERIFIED. Gate C is OPEN.

Kaggle run 1 failed during Torch dependency resolution: uv used the PyTorch CUDA index as its only index and could not resolve Triton required lit==15.0.7. NB3 setup now uses PyPI as the default index, the CUDA 11.8 PyTorch wheel index as a higher-priority index, and explicitly requests the Triton dependency lit. The remaining packages resolve from PyPI with the pinned Torch build. The run stopped before the CUDA/VRAM probe and before training. Retry outcome remains UNVERIFIED.

Kaggle retry at d7213c4 installed the pinned CUDA Torch and torchvision wheels, then failed because uv enforced binary-only wheels for lit==15.0.7. No runnable-code or model stage was reached. NB3 setup now installs this PyPI package separately without binary-only restriction, then applies binary-only installs to the remaining dependencies. CUDA probe and training remain unverified.

Kaggle run 2 again stopped during Torch dependency resolution. uv found lit on the PyTorch CUDA index before checking PyPI. NB3 now installs the pinned Torch and torchvision wheels from the CUDA index with --no-deps, then installs pinned Triton/lit and the remaining packages from PyPI. Kaggle retry, GPU probe and training results remain UNVERIFIED.

Current NB3 execution: Save & Run All runs a fresh CUDA/VRAM probe before training at the same configured batch size, default 8. HRNet-W18, RTMPose-s and RTMPose-m must each complete two AdamW/AMP optimizer steps. A failed subprocess, CUDA OOM or incomplete report stops the notebook before training. There is no automatic batch reduction. The successful report is included in the training diagnostics. Local control-flow checks do not require a GPU. Actual Kaggle CUDA/VRAM and training results remain UNVERIFIED. Gate C criteria and the paired 384/97 protocol remain fixed.

Notebook 03 now loads the official MMPose RTMPose-s/m configurations with 68-point heads. The new paired comparison is planned on 384 development / 97 holdout images, five patient-grouped folds and seeds 42/123/777. Existing NB3 measurements are historical. Gate C remains OPEN. [Local evidence](../results/2026-12-12/phase3_local/README.md)

The integrated NB3 CPU probe passed loss, backward and decoded ONNX parity for HRNet-W18 and official RTMPose-s/m. Maximum PyTorch/ONNX differences were 3.76e-5, 9.69e-8 and 8.20e-8 respectively. GPU training and trained laptop results remain UNVERIFIED. [Smoke evidence](../results/2026-12-12/phase3_local/nb3_integrated_preflight.json)

Phase 3 local check (2026-12-12): Tab 2 excludes geometrically invalid vertebrae from coverage and Cobb computation. The duplicate 68-landmark fixture returns CHEST_INCOMPLETE, empty Cobb values and forward_to_tab3=false. The archived NB3 HRNet-W18 replay on 12 development images (24 runs, four CPU threads) measured 506.62 ms median and 726.94 ms p95 from file to response. Gate C stays OPEN with PARTIAL_EXPORTED, pending a trained official comparison and laptop latency acceptance. Official MMPose v1.3.2 RTMPose-s/m configs adapted to 68 landmarks passed CPU forward/backward and ONNX decoded parity on one development image with random weights (coordinate error 0; max score error 5.15e-5 / 3.62e-5). Trained accuracy, export parity and end-to-end latency of the official comparators remain UNVERIFIED. [Local evidence](../results/2026-12-12/phase3_local/README.md)

### Phase 2 bounded Tab 1 confirmation (2026-12-12)

The locked 3-thread FFmpeg / 2-thread MediaPipe Full profile passed 18/18 file-ready runs across three laptop sessions, including controlled CPU load. Median 2.59 s, p95 2.67 s, max 2.74 s. All 60 frame indices, timestamps and stock 6 Hz responses matched. The targeted latency hold is cleared. Gate C criteria remain in force. [Evidence](../results/2026-12-12/tab1_bounded_confirmation/README.md)

### Pre-Phase 3 cross-tab review (2026-12-12)

The latest Tab 1 extra-person replay passed 1/3 and then 6/6 under the existing 3 s limit. The 30/30 archived result still describes its original sessions. Repeatability across sessions remains open. Gate C remains open for the official comparator sweep, NB3 laptop latency and the reproduced invalid-landmark forwarding case. [Review evidence](../results/2026-12-12/pre_phase3_review/README.md)

### Phase 2 MediaPipe Full two-pose CPU work (2026-12-12)

The local 6 Hz upload profile for the locked 10 s extra-person clip met the targeted latency requirement in 30/30 laptop runs. It keeps MediaPipe Full two-pose and the existing NB2 export. The targeted latency prerequisite for Phase 3 is satisfied. Keep the opt-in sampling profile and the existing Gate C criteria. [Laptop results](../results/2026-12-12/mediapipe_two_pose/README.md)

### Phase 2 two-person upload repeat (2026-12-12)

Phase 3 remains on hold after the dedicated 10 s, 6 Hz extra-person replay. Physical core partitioning improved the first sweep and passed 9/12 in separate qualification. Preserve the default full upload path and the archived gates. [Laptop results](../results/2026-12-12/latency_two_pose/README.md)

### Phase 1–2 latency root-cause and 6 Hz follow-up (2026-12-12)

The repeated Windows CPU replay points to concurrent CPU load as a contributor to the Gate B tail. The dedicated benchmark process passed with AboveNormal priority without changing MediaPipe Full. The existing project threshold and webcam-to-UI validation requirement still apply. The 6 Hz upload comparison uses the archived NB2 export. [Laptop evidence](../results/2026-12-12/latency_root_cause/README.md)

### Phase 1–2 laptop latency follow-up (2026-12-12)

Keep the historical MediaPipe Full and NB2 ST-GCN-lite selections. The laptop latency follow-up records Gate B stress replay and Tab 1 time from a ready file separately. Deployment and Phase 3 readiness follow the recorded outcomes. [Laptop follow-up](../results/2026-12-12/latency_followup/README.md)

Phase 3 remains on hold. Gate B Full passed the p95 threshold in 9/12 resize-to-pose runs with 1,800/1,800 detections. The sampled upload candidate met the file-ready budget on both 5-second configurations, but results from 10-second clips and the validation comparison do not support general promotion.

### Phase 0–2 readiness follow-up (2026-12-12)

Fresh EDA reproduced the locked 595/149/749 sequence partition, AASCE grouped split and REHAB24-6 fold membership. The local manifest records hashes and runtime versions. Phase 0 passed 104 tests and all five doc stages. Keep new Phase 3 implementation paused while the sequential technical review runs. Dataset identity mapping, timestamp-level cross-modal synchronization and permissions beyond the documented academic scope remain UNVERIFIED. [Phase 0 manifest](../results/2026-12-12/phase0_2_readiness/manifest.json)

Phase 1 stress tail-latency and Phase 2 file-ready Pass 2 remain deployment blockers. The separate T4 research run improved mean sequence test Macro-F1 to 0.5093 with higher seed variability. Keep historical NB2 as the project reference until runtime acceptance. [Readiness report](../results/2026-12-12/phase0_2_readiness/README.md)

### Archived pipeline verification (2026-12-12)

Seven ZIPs and the three trained ONNX exports were verified from NB1–NB4. Offline Python replay passes for the archived inputs. Gate C remains open because the official comparator sweep is incomplete and NB3 HRNet exceeds the current laptop budget. NB1 cache preflight and NB4 runtime checks are available while Phase 4 acceptance, live webcam and the web platform remain pending. [Artifact and runtime evidence](../results/2026-12-12/pipeline_verification/README.md)

### Latest evidence and approved scope (2026-12-12)

NB3 Kaggle completed and the local artifact audit returned `PARTIAL_EXPORTED`. The decoded HRNet export passes parity, but official RTMPose comparators and the current latency budget keep Gate C open. A separate Tab 1 research run will test the observed train/test class-prior shift with four locked arms and existing ST-GCN-lite. Participant mapping remains UNVERIFIED. Gate D is approved only as a two-day internal spike, with three written consents before recording. [Local evidence](../results/2026-12-12/research_review.md)

### Research evidence review (2026-12-12)

Local Scoliosis1K `_118` matches the OpenGait file byte for byte (744 train / 749 test). The DRF paper describes 745/748 and uses a different representation and training objective. The archived Gate A result supports the frozen sequence evaluation. Equivalence to the published baseline, clinical validation and participant-level independence remain UNVERIFIED. The 53 hypothetical clusters describe bone-ratio similarity. Gate D is an optional two-day pilot outside the critical path, pending approval before recording people. See the [local research review](../results/2026-12-12/research_review.md).

### Phase 3 local acceptance evidence (2026-12-12)

Local audit, Tab 2 rules and ONNX regressions passed 25/25 in the PyTorch/ONNX environment. The base environment passed 19 with six dependency-related skips.

NB3 `phanphat/11-12-nb3` completed after the historical recovery check. The current artifact is `PARTIAL_EXPORTED` and deployment acceptance remains open.

The archived HRNet recovery export was profiled in ONNX Runtime 1.32.0 CPU, batch 1, four ORT threads and four OpenCV threads. Twelve AASCE development images outside the frozen holdout yielded 24 timed runs after three warmups. Diagnostic timings in ms/image (median / p95): border redaction 7.53 / 14.81, image quality 46.79 / 71.43, CLAHE and resize 15.48 / 19.27, ONNX 411.26 / 509.88, decode 0.11 / 0.17, film scope and Cobb 3.41 / 7.38, total 483.97 / 648.54. Inference was forced for profiling even on two quality-rejected calls. Disk and web were outside the timed scope. The recovered model exceeds the 35 ms budget in ONNX alone. This is a diagnostic reference for the older checkpoint. The synthetic border-redaction test and the whole-image laptop profile use different inputs.

Current Ablation 2 compares clean, simulated recapture and the same simulated recapture plus CLAHE using a single checkpoint trained with phone augmentation. The paired recapture comparison estimates the inference-time CLAHE effect in this technical simulation. The benefit of training with augmentation remains UNVERIFIED until a matched clean-training arm runs with the same split, architecture, seeds and evaluation inputs.

## Verified run status (2026-12-12)

**Phase 2 / Gate A: PASS for the frozen sequence benchmark and laptop Pass 2 scoring.** Kaggle NB2 `phanphat/11-12-nb2` at `4000ddc` selected ST-GCN-lite on internal validation. Test Macro-F1 was 0.4759 ± 0.0774 sample SD across three seeds on the 595 fit / 149 validation / 749 test split, above the 0.239155 acceptance floor, with positive recall for every class in every seed. Trained ONNX parity max absolute error was 3.815e-6. Local ORT 1.32.0 on the four-logical-core laptop measured 1.45 ms median, 3.42 ms p95 and 22.81 ms max per clip from stored keypoints to screening result (30 validation clips, 10 per class, 90 timed calls, 10 warmups, 4 ORT threads). Offline file replay now measures pose extraction. Live capture and web timing are Phase 5 measurements. Participant independence remains UNVERIFIED.

**Phase 3 / Gate C: open.** Kaggle reported `COMPLETE` for `phanphat/11-12-nb3` on 2026-12-12. The local audit verified a `PARTIAL_EXPORTED` HRNet artifact with decoded parity passing. The two custom SimCC implementations leave the official architecture comparison incomplete. The trained HRNet exceeds the laptop latency budget.

**Phase 4 / Tab 3: GPU evidence collected, Cross-View unresolved.** NB1 `phanphat/notebook4dca1eb60d` has 130 validly structured cache files across 65 recordings and two views, with 372,769 valid of 372,980 decoded frames and zero empty views or nonfinite values. NB4 `phanphat/11-12-nb4` at `667ff40` exported Residual MLP (logged parity 3.815e-5, finite local ORT output). On Gate B inputs, LOSO MAE improved 18.14° → 9.30°, while Cross-View MAE was 18.14° → 18.19° and all-rep Macro-F1 fell 0.4973 → 0.4635. Calibrated effects by held-out camera direction remain UNVERIFIED. Real-laptop offline replay measured the calibrator stage at 0.29 ms median and 0.37 ms p95 per frame.

## Notebook02 Version5 actual failure and repair (2026-12-11)
Local log download (1).txt SHA25665fc5ad6ff3ac06ee82f59ac33a3efbe2059c5913d83dfca018e2fb796b27bbe identifies commit667ff40/PyTorch2.11.0+cu130/CUDA enabled. Training and export completed; CLI deliberately exited2 because Gate A quality failed, not a missing mapping/CUDA OOM/export-parity exception. Logged test Macro-F1 mean +/- sample SD: DRF0.3096+/-0.0712, CTR-GCN-lite0.2644+/-0.0527, ST-GCN-lite0.2204+/-0.0617. Validation selected CTR (mean0.3780); seed42 Neutral recall0 and seed44 Positive recall0 veto acceptance (winner=null). Final logged ONNX parity4.76837158203125e-7;1.094ms/clip is a Kaggle CPU probe, not office-laptop acceptance. Clean-training CTR ablation clean-test0.6179+/-0.0417 is diagnostic evidence, not a newly selected winner.
Verified preprocessing defect: raw joint dropout zeroed torso anchors before root/torso normalization, introducing image-origin-dependent geometry. Real local clip00000 translated by[1000,-500] under identical10% joint dropout yielded max tensor error13.840954780578613; repaired error1.9818544387817383e-6. Version torso_v2_missing_joint_interpolation interpolates confidence-zero xy within the full Pass2 clip, retains confidence zeros and handles unrecoverable torso/all-missing input conservatively. Interpolation uses full-clip context and is not claimed causal; Tab3 causal pipeline is unchanged. New GPU F1/robustness improvement UNVERIFIED; do not select the clean arm based on observed test results. Keep595/149/749,3seeds and validation-only selection.
Notebook02 now streams logs and always writes notebook02_diagnostics.zip. Per-run UUID tokens bind CLI reports to the current notebook run, avoiding stale-file acceptance and filesystem timestamp rounding. Fresh completed quality-fail exit2 is packaged with statusFAIL/winner=null/completion_statusTRAINING_COMPLETED_GATE_FAIL and explicit per-seed veto reasons; Kaggle execution may complete while scientific Gate remains FAIL. Other exit codes, missing/stale reports and runtime errors still raise. Old untracked FAIL JSON/ONNX remain untouched.
Version5 repair verification: Python310 Tab1/Tab3 suite37 passed, zero skips (4 exporter warnings); .venv34 passed/3 skipped (torch absent). Synthetic3-seed fit, numerical ONNX parity, zero-confidence geometry invariance, per-seed veto reasons and simulated fresh-GateFAIL/runtime-error/stale-report packaging PASS. Tab1 smoke595/149/749 and docs all5 stages PASS. No new cloud training performed.


Historical Notebook03 execution mode (2026-12-11, superseded by the automatic CUDA probe): RUN_FULL_TRAINING=True by default; Save & Run All launches the full training sweep directly. Separate smoke/model-export/GPU-memory preflight calls are removed from the notebook. Keep GPU-required guard, training data assertions, diagnostics-on-failure and trained export parity. This supersedes historical preflight-only scheduling below. Notebook02 remains full training; Notebook04 training mode is unchanged. Architecture provenance and real-laptop latency acceptance are unchanged; a full run is not a promise of completed Gate C. Actual T4 execution/results remain UNVERIFIED.
Direct-full-run verification: Notebook03 cells compile, default True and --train present, no standalone preflight/smoke calls; diagnostics and parity assertion retained. Python310 Tab2 ONNX/rules22 passed (5 tracer warnings); docs stage-all PASS. No cloud training launched locally.


Tab1 reporting contract (2026-12-11): Notebook02 displays mean +/- sample SD (ddof1) across three optimization seeds for validation/test Macro-F1, Neutral recall and both Ablation1 training arms. JSON retains mean/ci95_half and adds sd/n/ci_method/uncertainty_note. For3 seeds the existing t(df2) CI describes the seed-run mean conditional on the fixed dataset/split/training recipe and independent seed runs; it is NOT a participant-clustered or population-generalization CI. With fewer than2 runs SD/CI are null, not zero-certainty estimates. Keep frozen595/149/749 and validation-only model selection unchanged. Participant independence and new GPU outcomes remain UNVERIFIED; these reporting changes do not resolve absent participant mapping.
Reporting verification: Python310 + isolated ONNX/ORT Tab1/Tab3 suite32 passed, zero skips (6 exporter warnings); .venv29 passed/3 skipped because torch absent. Known-value sample-SD/CI, non-estimable single-run statistics, notebook display execution and synthetic3-seed training report PASS. Tab1 smoke595/149/749 and five-stage docs verifier PASS; both frozen split files unchanged. No GPU retraining or new benchmark claim.


## Current Tab1 protocol — sequence-level evaluation (2026-12-11)
User accepts the released metadata as-is; no author email or external approval is required to run Notebook02. This supersedes historical subject-map training blockers below. Default `--validation-unit sequence`: official 744 TRAIN_SET -> frozen 595 fitting /149 validation (seed2026); keep official749 TEST_SET unchanged. Class counts (Negative/Neutral/Positive): fitting477/59/59, validation119/15/15, test204/126/419. Committed `splits/Scoliosis1K_sequence_validation.json` records IDs and official source SHA256; CLI rejects manifest drift before training. Checkpoints, seeds and candidate selection use internal validation only; all three seeds and quality-floor checks remain required. Genuine participant grouping is unavailable: participant independence remains UNVERIFIED / NOT_ESTABLISHED, an accepted limitation rather than a training prerequisite. Do not infer participant identity from sequence ID or pose similarity; do not claim clinical validation or generalization to unseen participants. Optional `--validation-unit subject --subject-map ...` still enforces real group separation. Training may proceed under the sequence-level research protocol; new GPU accuracy and trained-model laptop acceptance remain UNVERIFIED until measured.


## 1. Identity, Academic Metadata & Team Roster

| Field | Value |
| :--- | :--- |
| **Product Name** | `PoseBalance` |
| **English Title** | *PoseBalance: Vision-Based Scoliosis Screening and Exercise Coaching* |
| **Vietnamese Title** | *PoseBalance: Hệ thống Thị giác Máy tính Sàng lọc Vẹo cột sống và Hỗ trợ Tập luyện* |
| **Program & Duration** | FPT University AI Capstone Project — Term SP27 (`01/2027` to `04/2027`, 10-week core build) |
| **Specialty** | Computer Vision (`CV`) |
| **Supervisor** | `Nguyễn Trọng Tài` — Phone: `0903346184` — Email: `taint51@fe.edu.vn` |

### Registered Students (`SP27AI28_PoseBalance_Capstone_Proposal.docx`)

| Slot | Full Name | Student Code | Phone | E-mail |
| :--- | :--- | :--- | :--- | :--- |
| **Student 1 (Leader)** | `Phan Tấn Phát` | `SE193390` | `0944724092` | `tanphat260705@gmail.com` |
| **Student 2 (Member)** | `Lý Huỳnh Khánh` | `SE193800` | `0856731280` | `lyhuynhkhanh625@gmail.com` |
| **Student 3 (Member)** | `Nguyễn Đức Mạnh` | `SE180326` | `0868379027` | `manhndse180326@fpt.edu.vn` |

### 1-Member-1-Model Execution Roles
- **Member A (Tab 1 — Gait Screening):** `Scoliosis1K-Pose` data audit (`splits/Scoliosis1K_118.json`: `744/749`), `Gate A` benchmark (`DRF` vs `CTR-GCN-lite` vs `ST-GCN-lite`), `Ablation 1` robustness testing (noise/dropout + `ViTPose -> Gate B` domain shift), `Risk–Coverage`, ONNX export (`models/tab1_gait.onnx`).
- **Member B (Tab 2 — Spinal X-Ray Cobb & Convexity):** `AASCE` frozen patient-grouped `384/97` (`5-Fold` CV + holdout, or `128` val if unlocked) + `Zenodo 10.5281/zenodo.4413665` curated-label audit (`Gate C`: `HRNet-W18` vs `RTMPose-s/m` vs `YOLO11n-Pose` baseline), clinical Cobb geometry formula, `Lồi Trái`/`Lồi Phải` convexity, rule-based OpenCV Morphological Top-Hat `Auto-PII Redaction` & `Film Scope Gatekeeper`, `Ablation 2`, ONNX export (`models/tab2_xray_68lm.onnx`).
- **Member C (Tab 3 — `REHAB24-6` Calibration, Pose Core & Web App):** `REHAB24-6` extraction via `Gate B` winner (`MediaPipe full_max640_p1` / `full_max640_p2`) on `130` MP4s (`Oracle-2D` `2d_joints.zip` kept as ablation), causal temporal angle residual model (`Residual MLP / 1D-CNN / TCN / small GRU`, no Transformer) + downstream `1,072`-rep `F1` (`Ablation 3`), `Gate B` end-to-end real laptop CPU benchmark (`MediaPipe` vs `RTMPose-t/s`), Two-Pass + Selective Prediction `QualityGate`, rule FSMs (`Steps 1–3` + `6` `REHAB24-6` exercises), `3-Tier Safety Guardrails` (`<25° / 25°–40° / >=40°`), `SpineProfile`, offline-rendered `480×480` `.webm` 3D Anatomy Motion Loops (`web/static/assets/anatomy_loops/`) + 3-column UI, deterministic `fpdf2` Vietnamese PDF + Async Advisor, `20–30` volunteer testing, and Optional Week 7–8 `Gate D` pilot.

---

## 2. Verified Dataset Facts & `UNVERIFIED` Audit Log

### 2.1. Scoliosis1K & Scoliosis1K-Pose (Tab 1 — Gait Screening)
- **Status:** Academic access granted (`Scoliosis1K-pose-pkl.zip`, `Scoliosis1K-pose-raw.zip`, `Scoliosis1K-sil-pkl.zip`, `Scoliosis1K-sil-raw.zip`). Strictly academic, zero redistribution, obey frame display caps in publications/demos.
- **Verified Facts:** Raw RGB videos are NOT released (silhouette only for privacy). `Scoliosis1K-Pose` consists of `ViTPose` pseudo-labeled `COCO-17` keypoints (meaning deployment domain shift against webcam `MediaPipe`/`RTMPose` is real and cannot be re-extracted from original RGB). Total dataset on disk: `1,493` sequence folders (`00000`–`01492`: `493` Positive / `200` Neutral / `800` Negative sequences, each `(300, 17, 3) float64`, `447,900` total frames) across `1,050` reported subjects (`176` Positive, `82` Neutral, `792` Negative). Official OpenGait partition `splits/Scoliosis1K_118.json` is the exact committed sequence split matching the MICCAI `1:1:8` ratio (`74 + 74 + 596 = 744` train vs paper text `745`, discrepancy cause `UNVERIFIED`; and `749` test = `419` Positive / `126` Neutral / `204` Negative vs paper text `748`) with `0` overlap, `0` missing, `0` NaN/Inf, `0` all-zero frames, `0` mismatches on 20 sampled raw JSON vs `.pkl` checks, pixel ranges `x in [-14.4959, 780.5884]`, `y in [-50.2027, 715.6592]`, `conf in [0.0143, 1.064]` (`15,485` entries `> 1.0`), `1` frame with mean conf `< 0.3`, and train inverse-frequency class weights `[neg=0.4161, neu=3.3514, pos=3.3514]`. Both `Scoliosis1K_118.json` and webcam `COCO-17` (`mediapipe_coco17.py`) retain `17` keypoints including `left_ear`/`right_ear`.
- **Known Overlap Note:** `DRF` (`arXiv:2509.00872`, `Acc 86.0 / Macro-F1 80.8`) already encodes `PAV` vertical/midline/angular shoulder-hip deviations, making extra `SHD_norm/PHD_norm` nearly redundant. Primary Tab 1 metric is `Macro-F1` + per-class `Recall`.
- **Marked `UNVERIFIED`:** Whether `splits/Scoliosis1K_118.json` (`744/749`) is strictly subject-disjoint (no subject-to-sequence ID table exists locally); any custom split cannot be claimed comparable to published MICCAI numbers.

### 2.2. AASCE Challenge Benchmark (Tab 2 — Spinal X-Ray Cobb)
- **Verified Facts:** Target benchmark has `609` labeled anterior-posterior scans (`481` train / `128` validation images annotated with `68` vertebral corner landmarks across strictly `17` `T1–L5` vertebrae — **no `S1` landmarks exist**, so `CSVL` anchors on **`L5` bottom endplate / center midpoint [indices 64–67]**) plus `98` separate test images with NO public ground-truth labels. Locally verified on disk (`splits/eda_summary.json` & Phase 3 verification): `481` grayscale `.jpg` training scans belonging to `248` unique patient prefixes (`121` multi-scan patients, up to `12` scans/patient), `481` `.jpg.mat` (`p2` `(68, 2)` pixel coords), `landmarks.csv`/`landmarks.mat` `(481, 136)` (`0` NaN, aligned within `0.0375 px`), and `angles.csv` `(481, 3)` (`0` NaN; exact headerless column order verified against `cobb_solver.py` with pixel `(width, height)` as **`[main_thoracic, proximal_thoracic, thoracolumbar_lumbar]`** matching down to `0.01°`; `cobb_max` min `5.75°`, median `36.88°`, max `156.39°`; buckets: `18` `<10°`, `107` `10°–25°`, `155` `25°–40°`, `201` `>=40°`). OpenCV border `redact_border_pii` verified on real `(2125, 755)` `AASCE` scan at **`6.439 ms` median** latency (`< 500 ms` limit). Landmark anomaly rule: retain `sunhl-1th-25-Jul-2016-49 A AP.jpg` (0-based landmark `63` `max_y_norm = 1.0245`) and clamp normalized `[0, 1]` targets cleanly during preprocessing while reporting clamp-vs-unclamped sensitivity. **Locked Primary Protocol (`384/97`):** Because `aasce19.grand-challenge.org/Data/` returns `Forbidden` (join request awaiting review since `2026-12-08`) and `spineweb.digitalimaginggroup.ca` is offline (`NXDOMAIN`), the frozen internal patient-grouped split `splits/aasce_group_splits.json` (`384` `5-Fold` CV / `97` untouched holdout across `248` patients, `0` overlap) on the `481` real clinical `AASCE` scans serves as our **locked primary benchmark** (explicitly non-comparable to published `128`-val numbers; `128` evaluated separately only if later granted). **Optional Synthetic Pretraining Ablation (`Ablation 2B` — `Spinal-AI2024`, `arXiv:2411.12604`):** `Spinal-AI2024` (`20,000` self-generated/synthetic AP X-rays with `68` corners + `3` Cobb labels) may be tested strictly as a pretraining source (`AASCE-only` vs `Spinal-AI2024-pretrained -> AASCE-finetuned`) evaluated exclusively on the real `97`-image `AASCE` holdout — never replacing real clinical scans (license and transfer gain `UNVERIFIED`). Curated annotation supplement `Zenodo 10.5281/zenodo.4413665` (`dataset/AASCE/curated_zenodo_4413665/`) matches `481/481` local XML filenames (`486` rows in `correction_train.csv`), and is strictly **excluded** from `train_tab2_cloud.py` training loss until license terms are confirmed. Source scans originate from `EOS` (Canada); Cobb angle is unsigned and `Lồi Trái` / `Lồi Phải` derives from `CSVL` offset.
- **Marked `UNVERIFIED`:** Official `AASCE` dataset redistribution/commercial license terms, `Zenodo 10.5281/zenodo.4413665` license (`access_right=open`, `license=None` unspecified on Zenodo API), `Spinal-AI2024` license & synthetic-to-real transfer gain (`Ablation 2B` optional post-baseline), plus Cloud T4 comparative benchmark numbers among `HRNet-W18`, `RTMPose-s/m`, and `YOLO11n-Pose` baseline (`train_tab2_cloud.py --smoke-test` verified locally; GPU `--train` pending single Kaggle batch).

### 2.3. REHAB24-6 (Tab 3 — Cross-Sensor 2D-to-3D Calibration & Exercise Coaching)
- **Why Selected Over Earlier Candidate:** The earlier Zenodo `17935737` release lacks RGB videos and spinal/home-rehab ground truth, whereas **`REHAB24-6`** (`Zenodo 10.5281/zenodo.13305826`, Černek et al., SISAP 2024) provides synchronized **`2`-view RGB videos** + **`16`-camera 3D MoCap**, `65` recordings (`10` subjects), and **`1,072` physiotherapist-labeled repetitions** (`568` correct / `504` mistake) across `6` exercises verified empirically from `3d_joints.zip` & `Segmentation.csv`: **`1: Arm Abduction`**, **`2: Arm V-W`**, **`3: Elevated Push-ups`** (`profile` view), **`4: Leg Abduction`**, **`5: Leg Lunge`**, and **`6: Squats`** under an **academic non-commercial license**. Locally verified (`splits/eda_summary.json`, `splits/rehab24_splits.json`, and Phase 4 audit): `26` joints (`joints_names.txt`), `130` 3D arrays (`30fps`/`120fps`, `(T, 26, 4) float64` in meters with `w = 1.0`), `260` 2D arrays (`0` NaN/Inf), and `130` `30fps` MP4s (`186,533` frames/camera = **`373,066` total frames**). Indexed 30fps alignment checked across all `65/65` recordings (timestamp-level synchronization remains UNVERIFIED): `Segmentation.csv` (`first_frame..last_frame`) indexes strictly **`30fps` frames** (`PM_117a` final rep needs 1-frame Oracle tail clipping per camera; see actual-cache audit below); `Camera17-30fps.mp4` (`1920×1080`) and `Camera18-30fps-transposed.mp4` (`1080×1920`, already upright, `0°` extra rotation needed) match `c17`/`c18` 2D pixels; `PM_002` truncates all streams cleanly to `min(T_vid, T_2d, T_3d)`. Raw `Oracle-2D` vs `3D` baseline (`train_tab3_cloud.py --smoke-test`) measured **`11.1910°` MAE / `19.2378°` RMSE** across `126,808` clean frames (`9` 2D-observable angles), with observed exercise peak foreshortening deltas (`21.4°` Ex1, `28.9°` Ex2, `52.0°` Ex6). The **`15` rows with `mocap_erroneous = 1`** (`11` in `Ex3`, `4` in `Ex6`, recordings `PM_113`/`PM_121`) are masked (`loss_weight = 0`) from 3D calibration training and MoCap `MAE/RMSE`, while rep-correctness `F1` reports both **all `1,072` reps** and **`1,057` clean-MoCap reps**. Also tracks `extra_person_in_cam17/18 = 3` (`num_poses=2 + PersonTracker`) and `lights_on = 0` (`308` reps).
- **Calibration Constraint:** Causal small temporal models predict ONLY **2D-observable joint angles** calibrated toward `3D MoCap` reference projections (never unobservable axial rotation) via residual offsets over analytical 2D angles.

### 2.4. Decision Gates (Strict Phase Order) & Deployment `UNVERIFIED` Items
Execution order is **Phase 1 (`Gate B`) → Phase 2 (`Gate A`) → Phase 3 (`Gate C`) → Phase 4 (Tab 3) → Phase 5 (System & Optional `Gate D`)**:
- **Gate B (`Phase 1` — Pose Extractor — `LOCKED: MediaPipe full_max640_p1`, Empirical Head-to-Head):** Measured 4-slice `REHAB24-6` CPU comparison (`splits/gate_b_comparison.json`, consecutive `65` `30fps` frames drop `5` warmup, `max_side=640`, across `clean_camera17` `PM_032`, `transposed_camera18` portrait `360×640` `PM_000`, `extra_person=3` `PM_024`, and `lights_on=0` `PM_001` on `4` logical cores; peak RSS `678.54 MB`):
  - **Pass 1 Winner (`mediapipe_full_max640_p1`, `num_poses=1`):** **`20.716 ms` mean [`48.271 FPS`], `20.032 ms` median, `28.347 ms` max p95 [`< 45 ms`], `1.0` detection [`240/240`], lowest RMS jitter `0.001796 -> 0.000705`, `rubric_pass = true`**. Sibling `mediapipe_lite_max640_p1` (`16.720 ms` mean / `15.178 ms` median / `23.709 ms` p95 / `59.809 FPS`, jitter `0.002458 -> 0.000779`, `rubric_pass = true`) serves as low-overhead fallback; `mediapipe_full_max640_p2` (`32.995 ms` mean / `32.728 ms` med / `42.679 ms` p95 [`30.307 FPS`], `num_poses=2 + PersonTracker`) handles Pass 2 multi-person `extra_person=3` extraction.
  - **Measured `RTMPose-t/s + YOLOX-tiny` (`onnxruntime==1.32.0`, Apache-2.0 official OpenMMLab ONNX weights `det_yolox_tiny.onnx` `20.28 MB`, `pose_rtmpose_t.onnx` `13.35 MB`, `pose_rtmpose_s.onnx` `21.89 MB`):** `K=1` detector stride failed (`rtmpose_t_det_k1`: `80.050 ms` mean [`12.492 FPS`]; `rtmpose_s_det_k1`: `80.211 ms` mean [`12.467 FPS`]); `K=5` stride reduced average (`rtmpose_t_det_k5`: `22.700 ms` mean / `10.596 ms` med [`44.053 FPS`]; `rtmpose_s_det_k5`: `25.582 ms` mean [`39.090 FPS`]) **but failed `p95 < 45 ms`** due to `YOLOX-tiny` detector-frame spikes (`94.970 ms` p95 for `-t`, `77.321 ms` p95 for `-s`) and ~3.6× higher raw jitter (`0.00646–0.00731`).
  - **Remaining `UNVERIFIED`:** Browser-renderer RAM & multi-hour soak (`webapp_memory_probe.json` measured server-side FastAPI+MediaPipe+3-ONNX peak working set `410.680 MB`), unmet webcam Pass 1 `< 35 / 45 ms` latency gate (`Branch 5C OPEN` under halted tuning), Phase 5 `PAV` volunteer drift/repeatability, rear-bend clinical accuracy, and Phase 2 `Macro-F1` domain shift.
- **Gate A (`Phase 2` — Tab 1):** ST-GCN-lite passed sequence-level quality and laptop Pass 2 requirements. See the latest run evidence above.
- **Gate C (`Phase 3` — Tab 2):** Gate open. See the current NB3 and comparator status above.

### 2.5. Finalized Architecture Upgrades (`Hướng A+ Hợp nhất`)
- **Two-Pass Vision & Selective Prediction (`RQ2`):** Pass 1 targets live interactive execution at median & mean `< 35.0 ms/frame` (`p95 < 45.0 ms/frame`); Pass 2 runs post-capture (`1–3s`) for high-accuracy scoring and quality checks. Provisional `QualityGate` thresholds trigger abstention (`"Hãy chụp lại"`) measured via `Risk–Coverage` curves across all 3 Tabs.
- **Tab 3 Domain-Matched Calibration (`RQ3`) & Pre-Rendered `.webm` Anatomy Guides:** Tab 3 trains on 2D keypoints extracted directly from the `130` `REHAB24-6` `30fps` MP4 videos using the `Gate B` winner (retaining `2d_joints.zip` strictly as an **Oracle-2D** ablation), reports downstream rep-correctness `F1` across `1,072` & `1,057` reps *with vs. without* calibrator, and displays offline-rendered `480×480` `3–4s` `.webm` 3D Anatomy Motion Loops (generated from `REHAB24-6` `3D MoCap` `3d_joints.zip` for Tab 3 and 3D skeleton keyframes for Tab 1 — avoiding real-time WebGL GPU/RAM overhead on CPU laptops).
- **Local `SpineProfile`, Cross-Tab Reconciliation & Offline PDF:** Local `SpineProfile` links Tab 1 ↔ Tab 2 results (software-correctness check only, non-clinical) and generates deterministic Vietnamese PDF reports via `template fallback`.
- **Optional Non-Blocking Post-Week-1 Pilot (`Gate D`):** Excluded from 7-day MVP sprint; evaluated strictly after core 3-Tab ONNX passes cleanly (`Phase 5 — Branch 5D`). Requires a **written preregistration file BEFORE any volunteer data collection** locking hypothesis, pass threshold (`ICC >= 0.75`), statistical protocol (`ICC`, `Bland–Altman` agreement vs inclinometer, and `Spearman` dose-response across `3` trunk-rotation levels on `3` team members), and stop/kill-switch rule. Candidate `Depth Anything V2 Metric-Indoor Small` (license, quantized `INT8` footprint, and CPU latency remain **`UNVERIFIED`** until checked locally) pairs with back-plane fitting and calibration pads (`n ~ 10–15` — statistical power constraints acknowledged in report). Failing `Gate D` drops cleanly back to core PoseBalance with zero impact on thesis deliverables.

---

## 3. Verified References (`[1]–[6]`)

1. **[1]** Zhou, Z., Liang, J., Peng, Z., Jin, D., Fan, C., An, F., & Yu, S. (2024). *Gait Patterns as Biomarkers: A Video-Based Approach for Classifying Scoliosis.* MICCAI 2024, Springer. DOI: `https://doi.org/10.1007/978-3-031-72086-4_27`
2. **[2]** Zhou, Z., Peng, Z., Jin, D., Fan, C., An, F., & Yu, S. (2025). *Pose as Clinical Prior: Learning Dual Representations for Scoliosis Screening.* MICCAI 2025, Springer. DOI: `https://doi.org/10.1007/978-3-032-05169-1_45`
3. **[3]** Li, H., Guo, Y., Jiang, F., Dang, T. M., Ma, H., Zhou, Q., Gao, J., & Huang, J. (2025). *Text-Guided Multi-Instance Learning for Scoliosis Screening via Gait Video Analysis.* MICCAI 2025, Springer. DOI: `https://doi.org/10.1007/978-3-032-04978-0_62`
4. **[4]** Wu, H., Bailey, C., Rasoulinejad, P., & Li, S. (2017). *Automatic Landmark Estimation for Adolescent Idiopathic Scoliosis Assessment Using BoostNet.* MICCAI 2017, Springer, 127–135. DOI: `https://doi.org/10.1007/978-3-319-66182-7_15`
5. **[5]** Wang, L., Xu, Q., Leung, S., Chung, J., Chen, B., & Li, S. (2019). *Accurate Automated Cobb Angles Estimation using Multi-View Extrapolation Net.* Medical Image Analysis, Volume 58, 101542. DOI: `https://doi.org/10.1016/j.media.2019.101542`
6. **[6]** Černek, A., Sedmidubsky, J., & Budíková, P. (2024). *REHAB24-6: Physical Therapy Dataset for Analyzing Pose Estimation Methods.* SISAP 2024, Springer; Zenodo (`10.5281/zenodo.13305826`). DOI: `https://doi.org/10.5281/zenodo.13305826`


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

**Editorial Daylight & Obsidian · 2026-12-17** — 12/12 supplied figures (234,556 bytes) identical in source and Pages. One public Academy with two focused galleries. B0, Phase 7d training and screening contracts unchanged. Branch 5C OPEN, solo n = 1, clinical validity and subject-disjoint Tab 1 evaluation UNVERIFIED.

### Phase 7e · CPU PREFLIGHT PASS · T4 and promotion UNVERIFIED (2026-12-17)
7d remains HOLD. At 34 ms, Ex5 outside events 37 → 54 across seeds (net +17, not unique reps). Replayed all 91 intervals in results/phase7e/pm042_c18_audit.json. In 32/37 control and 48/54 candidate intervals the observed MoCap knee minimum stayed ≥110°. PM_042/c18 frames 255–303, 315–336 and 1862–1961 show stance transitions with minima 132.6°, 139.3°, 129.6°. B0 allows return from ECCENTRIC without PEAK. No proof of missing lunges or ±60° causality.
scripts/train_tab3_phase7e_inner.py --smoke-test verified 6 LF locks, 18 matched controls, 130 views, 15 masked reps/camera, safety and representative native/34/55 ms CPU replays (seed 42, six group-direction pairs). Clean Ex5 windows by group per direction: 13,500 / 9,468 / 10,484. Frozen base, 12,425 trainable parameters gated at channel 22. Separate synthetic isolation checked all 18 bases. Opset 17 in-memory fixture only. Added isolated exporter scripts/export_tab3_phase7e_candidate.py and self-contained Kaggle notebook notebooks/06_tab3_phase7e_ex5_adapter_gpu.ipynb (CUDA_VISIBLE_DEVICES=0 pin, 24-file LF bundle, --preflight -> --probe-only --resume -> --resume). Tests: tests/test_tab3_phase7e.py and 7d 22 passed / 1 skipped (test_opset17_memory_only skips when onnx package is absent in bare Python310), deployment 4 passed. Next private T4 --probe-only then --resume via Notebook 06, no extra steps. No 7e GPU fit, promotion, deployment or outer scoring. Retain B0 + FT-1, solo n = 1, Branch 5C OPEN, clinical validity UNVERIFIED.

**Minimalist Editorial • 2026-12-17** — Portal gallery now shows six view-only exercise scenes without a Tab 3 shortcut. Previous transfer checks are historical. Graded 11 stills, preserving the breathing poster and 4–2–6 video. Twelve 720×960 WebP images total 217,272 bytes. Edge headless at 1280×900 and 375×812 on FastAPI and local Pages build passed six mappings, posture gallery and width checks with zero console errors or 404s on final run. Evidence in results/ui_polish/. Web and FT-1 deployment tests 14 passed. Screening, clinical limits, B0, 7e and Branch 5C OPEN unchanged.


### Phase 7e · 2026-12-18 · HOLD_VERIFIED · deploy: false
Phase 7e supersedes the preflight-only status. Keep deployed B0 + FT-1. No isolated export, refit or outer scoring. Stop adapter tuning on this reused inner split. Solo n = 1, Branch 5C OPEN, clinical validity UNVERIFIED.

Kaggle phanphat/17-12-phase7d delivered 7e. Tesla T4 ×1, Torch 2.11.0+cu130, two-step CUDA probe passed. Both probe and elapsed report 20,311,040 bytes (19.37 MiB PyTorch peak allocated, not whole-device VRAM). elapsed.json 337.662 s = 0.093795 T4-h, wrapper log 449.5 s. No observed NaN/Inf/OOM. 149 ZIP entries, six LF locks, 18/18 strict matched controls and 18/18 frozen-base candidates, 7,860 steps. CPU collect reproduced all 1,170 paired rows and gate.json exactly after LF normalization. Evidence: results/phase7e/kaggle_output_18_12/phase7e and results/phase7e/audit_18_12/{audit.json,gate_cpu.json,pm037_rep19.json,report.html}.

Isolation passed on 1,008 non-Ex5 pairs (Ex1 234, Ex2 216, Ex3 180, Ex4 216, Ex6 162). Bit-identical residuals, events and labels. Zero deltas in count MAE, extra, specificity, balanced accuracy and both F1s across all three cadences, directions and seeds. Ex5 count MAE improved at 3/3 cadences and for 6/8 participants at 34 ms. Reverse direction worst ΔMAE +0.037 ≤ 0.5. Only four failures: pooled and c17→c18 all/clean fixed-interval Macro-F1 at 55 ms. PM_037/c18 rep 19 (GT incorrect, clean), frame 2113: C2 knee maximum 143.459° → 145.226° (42), 144.066° → 145.255° (123) crossed the unchanged 145° rule. Both became false positives. Seed 777 remained below. No other fixed-interval flip at 55 ms. This is separate from out-of-segment events.

Ex5 control → candidate. Mean over 42/123/777 with sample SD for count MAE. RMSE averaged after per-seed calculation. Missed and extra are mean totals per seed. Inside means any GT overlap. Matched specificity/BA use common clean matches. F1 uses fixed GT segments. CI 95% uses 2,000 paired participant resamples, candidate minus control.


| Hướng | Nhịp | MAE ± SD | RMSE | Bias | Bỏ sót | Thừa trong GT | Thừa ngoài GT |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Gộp | native | 10.778±0.338 → 10.278±0.441 | 12.15 → 11.61 | -10.78 → -10.28 | 206.67 → 198.00 | 0.33 → 0.00 | 12.33 → 13.00 |
| Gộp | 34ms | 10.704±0.417 → 10.111±0.481 | 12.07 → 11.44 | -10.70 → -10.11 | 205.33 → 195.33 | 0.33 → 0.00 | 12.33 → 13.33 |
| Gộp | 55ms | 8.907±0.424 → 8.278±0.419 | 10.20 → 9.54 | -8.91 → -8.28 | 173.00 → 162.33 | 0.33 → 0.00 | 12.33 → 13.33 |
| c17→c18 | native | 14.407±0.740 → 13.444±0.770 | 15.29 → 14.41 | -14.41 → -13.44 | 135.00 → 127.00 | 0.00 → 0.00 | 5.33 → 6.00 |
| c17→c18 | 34ms | 14.296±0.841 → 13.259±0.841 | 15.17 → 14.23 | -14.30 → -13.26 | 134.00 → 125.67 | 0.00 → 0.00 | 5.33 → 6.33 |
| c17→c18 | 55ms | 11.444±0.676 → 10.148±0.651 | 12.55 → 11.47 | -11.44 → -10.15 | 108.33 → 97.67 | 0.00 → 0.00 | 5.33 → 6.33 |
| c18→c17 | native | 7.148±0.128 → 7.111±0.192 | 7.86 → 7.86 | -7.15 → -7.11 | 71.67 → 71.00 | 0.33 → 0.00 | 7.00 → 7.00 |
| c18→c17 | 34ms | 7.111±0.111 → 6.963±0.170 | 7.81 → 7.69 | -7.11 → -6.96 | 71.33 → 69.67 | 0.33 → 0.00 | 7.00 → 7.00 |
| c18→c17 | 55ms | 6.370±0.257 → 6.407±0.257 | 7.12 → 7.11 | -6.37 → -6.41 | 64.67 → 64.67 | 0.33 → 0.00 | 7.00 → 7.00 |

| Hướng | Nhịp | Specificity | Balanced accuracy | F1 all | F1 clean |
| --- | --- | --- | --- | --- | --- |
| Gộp | native | 0.4414 → 0.4453 | 0.5371 → 0.5391 | 0.4681 → 0.4711 | 0.4681 → 0.4711 |
| Gộp | 34ms | 0.4464 → 0.4502 | 0.5416 → 0.5436 | 0.4681 → 0.4702 | 0.4681 → 0.4702 |
| Gộp | 55ms | 0.3992 → 0.3992 | 0.5376 → 0.5400 | 0.4740 → 0.4721 | 0.4740 → 0.4721 |
| c17→c18 | native | 0.5555 → 0.5688 | 0.6561 → 0.6627 | 0.4767 → 0.4821 | 0.4767 → 0.4821 |
| c17→c18 | 34ms | 0.5488 → 0.5616 | 0.6566 → 0.6630 | 0.4767 → 0.4801 | 0.4767 → 0.4801 |
| c17→c18 | 55ms | 0.3915 → 0.3915 | 0.6139 → 0.6205 | 0.4877 → 0.4837 | 0.4877 → 0.4837 |
| c18→c17 | native | 0.4008 → 0.4008 | 0.4904 → 0.4904 | 0.4572 → 0.4572 | 0.4572 → 0.4572 |
| c18→c17 | 34ms | 0.4108 → 0.4108 | 0.4954 → 0.4954 | 0.4572 → 0.4572 | 0.4572 → 0.4572 |
| c18→c17 | 55ms | 0.4043 → 0.4043 | 0.4946 → 0.4946 | 0.4572 → 0.4572 | 0.4572 → 0.4572 |

| Hướng | Nhịp | CI ΔMAE | CI Δthừa trong GT | CI Δthừa ngoài GT | Tốt/hòa/kém |
| --- | --- | --- | --- | --- | --- |
| Gộp | native | [-0.896, -0.150] | [-1.000, 0.000] | [-0.667, 2.000] | 5/3/0 |
| Gộp | 34ms | [-0.938, -0.300] | [-1.000, 0.000] | [-0.333, 2.333] | 6/2/0 |
| Gộp | 55ms | [-1.574, 0.000] | [-1.000, 0.000] | [-1.333, 5.000] | 4/2/2 |
| c17→c18 | native | [-1.833, -0.266] | [0.000, 0.000] | [-0.667, 2.000] | 5/2/1 |
| c17→c18 | 34ms | [-1.792, -0.370] | [0.000, 0.000] | [-0.333, 2.333] | 5/2/1 |
| c17→c18 | 55ms | [-2.958, -0.208] | [0.000, 0.000] | [-1.333, 5.000] | 5/2/1 |
| c18→c17 | native | [-0.292, 0.200] | [-1.000, 0.000] | [0.000, 0.000] | 3/3/2 |
| c18→c17 | 34ms | [-0.370, 0.100] | [-1.000, 0.000] | [0.000, 0.000] | 5/2/1 |
| c18→c17 | 55ms | [-0.250, 0.333] | [-1.000, 0.000] | [0.000, 0.000] | 2/4/2 |

### Phase 7f · 2026-12-18 · Locked CPU preflight and private GPU protocol

Entry requires Phase 7e HOLD_VERIFIED and frozen NB3 split `splits/aasce_group_splits.json` (384 grouped CV / 97 held out). Only `scripts/train_tab2_phase7f_geo.py`, `notebooks/07_tab2_phase7f_hrnet_geo_gpu.ipynb`, `tests/test_tab2_phase7f.py`, these five documents and isolated results are in scope. Retain HRNet-W18, decoder and 68 corners. Add cosine plus Smooth L1 (beta 0.01) on normalized midline vectors to NB3 coordinate and KL loss, with lambda 0 vs 0.25. This is a normalized-space surrogate, not a pixel-angle measurement. No Cobb target for training.
Pair 5 folds × seeds 42/123/777 × 2 arms, same CLAHE, affine phone augmentation, batch 8 and 30 epochs. Require two successful AMP steps on one T4 before fitting. Average folds equally per seed, then average seeds. Require strictly lower Main MAE, non-increasing NME and non-decreasing convexity. Only on CV pass select candidate seed by lowest mean Main/PT/TL MAE as in NB3, refit 384 and score 97 once. This is a reused benchmark. Require Main < 6.9357°, convexity ≥ 94.85%, CPU parity ≤ 1e-4 and separate laptop file-to-result p95 ≤ 1,000 ms before proposing deployment. No automatic promotion.
CPU exit requires real split preflight, Python310 pytest test_tab2_phase7f, venv deployment/web tests, verify_docs --stage all, JS syntax and scan tests, Pages build and git diff --check. GPU metrics UNVERIFIED. Solo n=1 and Branch 5C OPEN remain unchanged.

**PREFLIGHT_VERIFIED / GPU_PENDING** · Local Python 3.10, torch 2.0.0+cpu, timm 1.0.30. Both source and unpacked Notebook 07 reproduced the same real training-image CPU backward check (random initialization, loss 42.423836, gradient norm 423.193665). Validation sizes 77/77/77/77/76. Split LF SHA-256 `a73cbea4cd1d584b6e4b55ea31bd744edb678987ce195a5b0ea854ce12af3d35`. No holdout scoring. Six Phase 7f tests passed. Evidence in `results/phase7f/preflight.json`. Run private Notebook 07 with one T4, Internet on and AASCE attached. Resume completed folds from the matching diagnostics archive only. Preserve the holdout marker across sessions. GPU probe, CV, candidate parity and laptop latency remain UNVERIFIED.

### Phase 7f · 2026-12-18 · HOLD_CV_VERIFIED · deploy: false

This result supersedes GPU_PENDING above. Private Kaggle run `phanphat/notebook505e52bb81` used one visible Tesla T4, torch 2.11.0+cu130 and timm 1.0.30. Final log timestamp 11,440.76 s (3 h 10 min 41 s, including notebook overhead). Preflight passed (loss 42.423836, gradient norm 421.443939). Two AMP probe updates passed, peak allocated 2,158,610,432 bytes (2.010 GiB) during probe only. Full training peak UNVERIFIED. All 900 epochs and 35,100 optimizer updates accounted for, no reported NaN, Inf or OOM.
Frozen split LF SHA-256 `a73cbea4cd1d584b6e4b55ea31bd744edb678987ce195a5b0ea854ce12af3d35`. Validated 384 grouped CV images (77/77/77/77/76 validation), 97 held out, no overlap under the filename grouping rule. Local image, label, source and solver digests match. The 30 fold JSON records match cv.json and all 30 checkpoint hashes, strict loads and tensor finiteness checks passed. Replayed decide(rows) on CPU from recorded metrics. Both runs returned passed=false, seed=null, deploy=false. All means match. Two seed SDs differ by 1.11e-16 from floating-point rounding. No independent retraining or inference rescoring.
ZIP integrity passed (64/64 entries). Full paired fold records and seed dispersions are local only.

Equal-weight fold mean per seed, then mean ± sample SD across 42/123/777. Changes are candidate minus control.

| Metric | Control 0 | Candidate 0.25 | Change |
|---|---:|---:|---:|
| Main_Cobb_MAE | 9.7519 ± 0.9376 | 10.5365 ± 0.6081 | +0.7846 |
| PT_Cobb_MAE | 8.9609 ± 0.8991 | 9.8286 ± 0.6545 | +0.8677 |
| TL_Cobb_MAE | 11.3461 ± 1.0917 | 11.3934 ± 0.1912 | +0.0474 |
| NME | 0.02244173 ± 0.00000441 | 0.02290161 ± 0.00035248 | +0.00045988 |
| SMAPE | 28.5635 ± 2.0317 | 29.1068 ± 0.8875 | +0.5433 |
| Convexity_Accuracy (%) | 91.9287 ± 0.2649 | 92.5393 ± 0.3983 | +0.6106 pp |

| Seed | Main MAE (°) | PT (°) | TL (°) | NME | SMAPE | Convexity (%) | Main wins |
|---|---:|---:|---:|---:|---:|---:|---:|
| 42 | 10.7741 → 11.1417 | 9.9122 → 10.4454 | 12.5896 → 11.2070 | 0.022437 → 0.022711 | 30.3901 → 29.1870 | 92.1941 → 92.4539 | 2/5 |
| 123 | 8.9320 → 10.5422 | 8.1250 → 9.8984 | 10.5453 → 11.5891 | 0.022443 → 0.023308 | 26.3752 → 29.9514 | 91.9275 → 92.1907 | 1/5 |
| 777 | 9.5496 → 9.9255 | 8.8456 → 9.1421 | 10.9034 → 11.3842 | 0.022445 → 0.022685 | 28.9251 → 28.1819 | 91.6644 → 92.9733 | 2/5 |

Paired changes for each zero-based fold. Each cell gives ΔMain (°) / ΔNME / ΔConvexity (percentage points).

| Fold | Seed 42 | Seed 123 | Seed 777 |
|---|---:|---:|---:|
| 0 | +1.7098 / +0.000272 / -1.299 | +2.7708 / +0.002418 / +1.299 | -1.3047 / +0.000879 / +0.000 |
| 1 | +1.8694 / +0.001597 / +0.000 | -1.2019 / -0.000350 / -1.299 | +0.8903 / -0.000559 / +2.597 |
| 2 | -1.9028 / +0.000093 / +2.597 | +1.8956 / +0.000644 / +1.299 | -1.3304 / +0.000959 / +1.299 |
| 3 | -1.7175 / -0.000697 / +0.000 | +1.8839 / +0.000136 / -1.299 | +1.2913 / -0.000218 / -1.299 |
| 4 | +1.8795 / +0.000108 / +0.000 | +2.7028 / +0.001477 / +1.316 | +2.3333 / +0.000142 / +3.947 |

Main worsened for all three seed means and 10/15 pairs. Fold 4 worsened for all seeds (+2.3052° mean), accounting for 58.8% of the net increase. NME worsened in 11/15 pairs. Convexity passed on average (7 wins, 4 ties, 4 losses). Improved direction classification alone cannot satisfy the joint gate. The loss constrains normalized vectors while evaluation uses pixel geometry. This mismatch is a hypothesis, not an established cause.
The log confirms CV HOLD. No candidate refit, holdout scoring, export, parity or laptop benchmark. Keep deployed HRNet-W18 FP32 SHA-256 `d5a7826d4a205917ca8a1d0c351d89b695d24c6452eecc3463203475f0b28b9d`. Evidence in `results/phase7f/audit_18_12/gate_cpu.json` and `results/phase7f/kaggle_output_18_12/`. Phase 7e HOLD_VERIFIED, Branch 5C OPEN, solo n=1 and clinical validity UNVERIFIED remain unchanged.

**Focus Studio · 2026-12-18** Workspace Focus Studio applies to all three tabs. Live cues are separate from photo retake prompts. Solo n=1, Branch 5C OPEN. Branch 5C OPEN. Physical webcam latency and speaker playback for this revision remain UNVERIFIED.

**Phase 8 pre-GPU audit (2026-12-18).** Audit the 744 TRAIN folds separately. Select A0–A5 on a fresh 595 FIT grouped CV with fixed epochs, then refit at the same epoch budget. Use 149 VAL only for post-hoc binary temperature scaling and the locked operating point of the winner. OOF operating points for other ablations are descriptive. Assumed clusters do not establish participant disjointness. Persist the candidate hash, thresholds and committed TEST logits for resume. Record NumPy and scikit-learn versions with the fold assignments. Tab 2 solver simulation decodes CV images only and uses historical NME to set noise magnitudes. UI, advisor and PDF display the holdout p90 absolute error of 14.15° separately from optional per-image uncertainty. GPU execution and Phase 8 performance remain UNVERIFIED.

**Mint UI · 2026-12-19** Portal-only scroll HUD, anatomical orbit, neutral FAQ photograph, reduced-motion shoulder still and three color-coded Focus Studio headers. Screening rules unchanged. Edge headless on FastAPI at 1280×900, 375×812 and 820×1040 (reduced motion) recorded 36 views with zero document overflow, HTTP or console errors (results/ui_polish/mint/verify.log). This checks layout only. Solo n=1, Branch 5C OPEN, physical webcam latency UNVERIFIED.

**Mint exploration · 2026-12-19** The borderless spine replaces the orbit. A transparent 25-view sprite and three close-ups use the existing illustrative atlas mesh. The C2/T1/L5 discovery quiz links into the atlas and does not affect screening. Edge headless Pages checks (1280×900, 375×812, 820×1040 reduced motion) passed all three questions, replay, incorrect-answer feedback and C2 detail navigation. Nine captures had zero horizontal overflow and no recorded console or HTTP errors (results/ui_polish/atlas/result.log). Web API 11 passed. Solo n=1, Branch 5C OPEN, physical webcam latency UNVERIFIED.

**Calm portal · 2026-12-19** Supersedes the orbit and quiz. The 57,204-byte static profile opens the atlas on demand. A reading guide links to posture, X-ray FAQ and breathing. Tab 1 uses mint, Tab 2 blue and Tab 3 plum/peach. FastAPI Edge headless recorded 21 views across 1280×900, 375×812 and reduced-motion 820×1040 with no document overflow or reported HTTP/console errors. Hover loaded neither spine3d.js nor WebM. Desktop reference clip playback and pause verified in the mirror. See results/ui_polish/calm/verify.log. Web API 11 passed. FPS gains and physical camera latency UNVERIFIED. Solo n=1, Branch 5C OPEN.


### Phòng thở cùng bạn · 2026-12-19

The Academy has an optional two-pane breathing room. The illustrated AI Coach follows the 4–2–6 guide. Webcam preview and local shoulder observation are separate opt-ins. This is a movement cue, not a breathing-quality test. No fourth DL model, new participant or new dataset. No change to Gates A/B/C, referral rules or Branch 5C OPEN. Solo n=1.

BR-2 · The guide compares repeated visible torso movement to a 12-second demonstration. It cannot verify diaphragm use. A new trained model is neither required for timing checks nor sufficient for clinical validation.

BR-2 reference check — A movement comparison requires a stable visual reference above the shoulders. Camera motion can otherwise imitate expansion.

BR-2 timing — The coach distinguishes similar duration from similar visible movement timing. Neither label validates breathing technique.

BR-2 mirror · The home page uses the original visual_hero_backdrop.webp. In the Academy room the local Coach mirrors upper-body landmarks after explicit observation opt-in. This illustrative avatar is not a physician or a measurement of internal anatomy.

Training UI v1 · The Tập luyện destination groups existing demonstrations by intent. The four views share existing assets and do not add an AI tab. Scoliosis suitability for an individual is UNVERIFIED.

**Stabilization Final · 2026-12-19** — CPU-only release check on d03ee4f plus working changes. Strict Tab 3 ACK, A2 calibration binding, historical NB06 integrity and mobile targets verified. No new model, holdout use or clinical evidence. Branch 5C OPEN, solo n = 1. Live device performance, audio, battery and multi-volunteer validation remain UNVERIFIED.

**Branch 5C · 2026-12-20** — AC confirmed by Windows at both ends. Tab 2 completed 30/30 file-to-Cobb requests on three development images. Both synthetic WS inputs were rejected by quality checks. Live webcam, speaker, unplugged battery and human rep checks remain UNVERIFIED. Branch 5C OPEN, solo n=1.

**Branch 5C OPEN · 2026-12-20 · RC1 CPU audit.** Web instrumentation verified only. Synthetic frames contain no person. No volunteer study or acceptance claim. Real webcam latency, live-session RAM, speaker audio, human rep count and unplugged performance remain UNVERIFIED.

**UI Polish v2 · 2026-12-20 · Branch 5C OPEN.** Portal anatomy, separate research dialog and four training options verified on Edge with synthetic video. Coach animation illustrates the pacing cue only.

**Archived portal typography v3 · 2026-12-20 · Branch 5C OPEN.** Portal display uses Playfair Display and body uses Be Vietnam Pro. Google Fonts availability offline is UNVERIFIED.

**Museum UI m4 · 2026-12-20 · Branch 5C OPEN.** The museum portal supersedes the typography v3 preview. Cormorant Garamond and Be Vietnam Pro are local. Educational movement examples include four groups. Tab 3 still evaluates only its six REHAB24-6 exercises. Anatomical views, breathing illustrations and the 68 sample points are illustrations. Clinical accuracy, user breathing correctness, live latency and audio remain UNVERIFIED.

**Atelier m5 · 2026-12-20 · Branch 5C OPEN.** The m5 anatomy viewer supersedes the m4 renderer. Seven educational regions, four training groups and one separate six-reference reading room. No changes to screening, the six coach exercises, measurement gates or training. The 68 points illustrate T1–L5. No Cobb measurement from a webcam. The breathing illustration follows the guide and may reflect shoulder tilt. Diaphragm technique, motion accuracy and clinical validity are UNVERIFIED.

**Atelier m6 · 2026-12-20.** The anatomy viewer uses a WebP first frame, Worker WebGL2, then main-thread WebGL2, independent CPU rasterization and finally stills. Training and the breathing room share a seated Canvas 2D illustration with frontal/lateral projections and a 4–2–6 clock. Camera shoulder tilt is illustrative only. Breathing correctness, physical camera timing, speaker output and prolonged memory stability are UNVERIFIED. Branch 5C remains OPEN.

Edge headless 159.0.4402.55 / local Uvicorn :8765, four logical CPUs, synthetic media. WebGL2 and forced CPU paths covered all four views at 1280×800 and 375×812. Zero horizontal overflow or console/HTTP errors in the captured runs. The 29 new WebP files total 869,862 bytes. Local evidence: exports/ui_resilient_20261220/.


### 2026-12-20 · Capstone Narrative, Model Freeze & Pre-Webcam Verification Lock (`DOC_LOCK`)
- **Hành trình 3 chặng & sợi chỉ "AI biết khi nào nên từ chối":** Toàn bộ báo cáo bảo vệ trình bày PoseBalance theo 3 chặng người dùng — **Chặng 1: Phát hiện** (`Tab 1`), **Chặng 2: Xác nhận** (`Tab 2`), **Chặng 3: Đồng hành** (`Tab 3`) — xuyên suốt bởi cơ chế từ chối/cảnh báo an toàn (`QualityGate`, `Selective Prediction` `ABSTAINED`, `CHEST_INCOMPLETE` `forward_blocked`, và `SPECIALIST_REFERRAL_ADVISORY` yêu cầu `acknowledged === true` kèm `p90 |AE| = 14.15°`). Ánh xạ phân luồng 3 mức (*Tiếp tục theo dõi* gồm `NO_SIGNAL` và X-quang chưa vượt mốc tham vấn `< 20°` kèm lưu ý sai số; *Nên đo lại* — với `SIGNAL_CHECK` là nên đo lại và cân nhắc đi khám nếu tín hiệu lặp lại; *Nên đi khám* khi `SPECIALIST_REFERRAL_ADVISORY` `>= 20°`) được ghi rõ là **ánh xạ mức tài liệu dựa trên trạng thái kỹ thuật hiện có, chưa triển khai nhãn UI**. Nền tảng hiện được thiết kế cho người trưởng thành trẻ (`>= 18` tuổi); định hướng mở rộng sang thiếu niên cùng phụ huynh và y tế học đường giữ nghiêm ngặt ở mức **`ĐỊNH HƯỚNG, UNVERIFIED`** (không đo thử nghiệm trên trẻ vị thành niên).
- **Quy ước tên gọi thống nhất `Phase 8-Tab1` / `Phase 8-IRB`:** Xuyên suốt 6 tài liệu gốc, **`Phase 8-Tab1`** chỉ nhánh nâng cấp mô hình sàng lọc dáng đi Chặng 1 (`A2` 3-seed ensemble, đã hoàn tất và đóng băng), còn **`Phase 8-IRB`** chỉ nhánh nghiên cứu đối chiếu lâm sàng tại bệnh viện có hội đồng đạo đức (`PLANNED / UNVERIFIED`).
- **Model Freeze & Headline Chặng 1 hiện hành:** Đóng băng tuyệt đối 3 mô hình ONNX đang triển khai (`models/tab1_gait_a2_p8_v1.onnx` SHA-256 prefix `253f04be`, `models/tab2_xray_68lm.onnx` SHA-256 prefix `d5a7826d`, `models/tab3_angle_calib.onnx` SHA-256 prefix `387c120e` cùng cặp `FT-1` prefix `99026ec5` / `9671b72c`). Không huấn luyện lại, không tinh chỉnh tham số trên `TEST_SET` (`749` chuỗi, *prior diagnostic use disclosed*), `Holdout 97` (đã mở niêm phong) hay `130-view outer`. Headline Chặng 1 hiện hành là **`Phase 8-Tab1` `A2` (`T = 1.0`, ngưỡng `VAL` `0.7740661849134934`, `TEST_SET Positive-vs-Rest AUROC = 0.8340`, `Sens = 0.5227`, `Spec = 0.9242`, `ECE-15 = 0.0504`)**, thay thế con số lịch sử `0.8134` (1 seed). Ghi rõ trên `OOF CV595` (bootstrap ghép cặp theo `32` cụm, `2,000` lượt, nguồn `results/phase8/oof_calibration_b/extra_cis.json` và `splits/tab1_calibration_config.json`), `A2` chưa chứng minh vượt trội xếp hạng so với `A0` 3-seed ensemble (`ΔAUROC = +0.0113 [-0.0228, +0.0461]`, chứa `0`), lợi ích chính nằm ở hiệu chỉnh xác suất (**`ΔECE-15 = -0.0714 [-0.0965, -0.0378]`**, **`ΔNLL3 = -0.1576 [-0.2259, -0.0857]`**), `Neutral recall` (`+0.3051 [0.0000, +0.5227]`) và độ ổn định 3-seed ensemble.
- **Tiêu chí Pass 1 (`server_ms`), bộ số `Gate B` chuẩn, Giao thức `n = 3` (`KHÁM PHÁ`) & 14 mã `UV-A1..UV-D4`:** Máy laptop mục tiêu vận hành cố định ở chế độ **cắm sạc AC** (`UV-B2` chạy pin nằm ngoài phạm vi cam kết và giữ `UNVERIFIED`). Tiêu chí nghiệm thu Pass 1 chính là **`server_ms`** (`median < 35 ms`, `mean < 35 ms`, `p95 < 45 ms`), còn `capture_to_paint_proxy_ms` chỉ báo cáo minh bạch kèm theo. Giữ nguyên `MediaPipe Pose Landmarker Full` làm cấu hình mặc định (theo `splits/gate_b_comparison.json` trên lát cắt `Gate B` offline 4 video `REHAB24-6`, `max_side=640`, `num_poses=1`, `240` frame sau `5` warmup/lát: `runs.mediapipe_full_max640_p1.aggregate` đạt `mean = 20.716 ms`, `median = 20.032 ms`, `p95 = 28.347 ms`, jitter lọc `0.000705` so với `runs.mediapipe_lite_max640_p1.aggregate` đạt `mean = 16.720 ms`, `median = 15.178 ms`, `p95 = 23.709 ms`, jitter lọc `0.000779`); chỉ chạy phép đo đối chứng quan sát `Full` vs `Lite` nếu `server_ms` người thật vượt `35 / 45 ms`. Phiên đo AC đóng thực nghiệm `UV-A1` (webcam latency), `UV-A2` (Peak RSS), `UV-A3` (loa tiếng Việt/bíp), `UV-A4` (quét Bước 1–5 + xuất PDF không `%`), `UV-A5` (đếm nhịp `Squats` và `Arm V-W`), `UV-B1` (tải 3 phim AASCE dev qua UI Edge `FT-3`), và **một phần `UV-C1`** qua giao thức lặp lại `n = 3` thành viên nhóm phát triển (`Informed Consent`, che mặt, `0` X-quang, **`>= 5` lượt/người bước ra khỏi khung hình rồi đứng lại**, báo cáo theo từng người kèm `SEM` từ `SD trong-người` — chỉ có tối thiểu `12` bậc tự do nên là ước lượng thô, `Bland–Altman`, `MDC95` của quy trình đo trên 3 người nhóm phát triển và `ICC` chỉ mô tả dưới nhãn `KHÁM PHÁ`); các mã giữ nguyên `UNVERIFIED` / `DEFERRED` gồm `UV-B2`, `UV-B3`, phần `20–30` người của `UV-C1`, `UV-C2`, `UV-D1`, `UV-D2`, `UV-D3`, `UV-D4`.

### 2026-12-21 · Medical Atlas Studio m7 · visual review

The anonymous m7 figure replaces the m6 interactive actor in the posture and training views. The same visual language is used for the seated breathing guide and call. All are illustrative. Breathing amplitude follows the 4–2–6 clock. The camera cannot confirm diaphragm technique. WebGL2 is optional for this gallery. The six server exercises, AI models, clinical safeguards and study scope are unchanged. Branch 5C OPEN. Real camera latency, physical audio, clinical accuracy and absence of long-term memory leaks remain UNVERIFIED.

### 2026-12-21 · Stage 1 CV-Only Epoch-Sweep Diagnostic Summary (`CHẾ ĐOÁN`, Model Freeze Intact)

- **Scope & Freeze:** Executed `phanphat/posebalance-cv-diag-tab1-tab3` on Kaggle Tesla T4 (`3,710.65 s` compute, `4,288.9 s` wall-clock, `0` errors/NaNs). Zero scoring of `TEST 749`, `Holdout 97`, or `130-view outer`. All `6/6` Phase 4 LF SHA-256 locks and `6/6` `models/models_manifest.json` ONNX hashes remain `MATCH`.
- **Tab 1 (`CV595`, `D-T1-01..12`):** Deployed `A2` refit is confirmed at `E = 12` (`scripts/train_tab1_phase8_cv.py:74,894-896`, `phase8_report.json`). **Headline Tab 1 remains `A2 TEST 0.8340`.** Verdict: **mất ổn định tối ưu ở LR hằng; 100 epoch overfit** (at `E = 60..100`, `NLL3 -> 0.8914`, `Neutral recall -> 0.1356`). `D-T1-07` (`Warmup(3)+Cosine+clip_grad_norm(1.0)`, `E = 30`: `AUROC = 0.9010`, `Sens@Spec90 = 0.6441`, `Macro-F1 = 0.5607`, `ECE-15 = 0.0417`, `NLL3 = 0.5240`, `SD_seed = 0.0108`) is tagged **`EXPLORATORY, CV-only, ổn định qua chia lại CV nội bộ ở Stage 2 và v2`**. Gate status remains `HOLD` (`Neutral recall = 0.3051 < 0.40`, `split_seed=777` not auto-triggered; parity note: `A2_BASELINE_E12` used `seed=s` / prob-mean `0.8260` vs Phase 8 `seed=s+1000*fold` / logit-mean `0.8464`). On `32` clusters, `MDE 80%` is `+0.0786` (`power at +0.015 = 7.7%`).
- **Tab 3 (`Phase 7d` `18`-fit inner split, `D-T3-01..06`):** Verdict: **`OVERFIT` on Cross-View (`c17 <-> c18`) from Epoch 1 onward** (`val MSE` rises `439.03 -> 501.54 -> 558.42 -> 655.15 deg²`, while `train MSE` drops `243.01 -> 49.58 deg²`; `D-T3-01` `501.54 deg²` matches local `0-GPU` recheck on `18` `ft1_aspect_inner` checkpoints `501.5378 deg²`). `NB4 LOSO MAE` `±0.0122°` (`tab3_calibration_results.json`) is seed-mean CI across `3` seeds; `10`-participant bootstrap `95% CI` is `9.3015° [8.5698°, 10.1592°]` (`cpu_report_local.json`).

### Đóng nghiên cứu ML · giữ nguyên ba mô hình

#### Trạng thái còn mở theo Tab

HOLD áp dụng cho việc thay mô hình hoặc phương pháp. UNVERIFIED chỉ phần chưa có bằng chứng đủ cho phạm vi nêu dưới đây. Branch 5C vẫn OPEN.

| Phạm vi | HOLD | UNVERIFIED và bằng chứng còn thiếu |
|---|---|---|
| Tab 1 · Tư thế và dáng đi | v2 chưa qua gate Neutral, giữ A2 E12 | UV-A4 quét đủ bước và PDF trên máy thật. UV-D1 danh tính giữa các split. UV-D2 tỷ lệ hiện mắc, PPV và khả năng tổng quát hóa. UV-D4 giá trị lâm sàng ảnh cúi. |
| Tab 2 · X-quang | Phase 7f và thay đổi lịch huấn luyện. Giữ HRNet-W18 FP32 với `baseline_raw_max` | UV-B1 phiên Edge AC trực tiếp gồm che PII và hiển thị kết quả. UV-B3 quyền thương mại. UV-D3 kiểm định spline độc lập. UV-D4 ảnh chụp lại phim. |
| Tab 3 · Hướng dẫn tập | Phase 7c-2c, 7d, 7e, Leg Lunge follow-up và kéo dài E30/E60. Giữ FT-1 E12 | UV-A5 đối chiếu rep Squats và Arm V-W. UV-D2 ngoài 10 người REHAB24-6. Chưa biết số lần fallback pixel trong chẩn đoán offline. |
| Liên Tab và Phòng thở | Chưa xác nhận phát hành đại trà | UV-A1/A2 webcam và RAM toàn ứng dụng, UV-A3 âm thanh thực tế, UV-C1 lặp lại đa người, UV-D4 sinh lý cơ hoành. UV-B2 pin ngoài phạm vi AC. UV-C2 điện thoại thật và cloud hoãn riêng. |

Xem [danh mục 14 mã và cách thu bằng chứng](EXPERIMENTS_AND_METRICS.md#uv-register). Các phép đo solo, kế hoạch nội bộ ba người và cohort độc lập là ba mức bằng chứng riêng.

**Tab 1 v2 hoàn thành nghiên cứu, HOLD thay thế.** Giữ A2 E12 và AUROC TEST lịch sử 0.8340, công khai việc đã xem TEST. Lợi ích của cosine với lớp Positive lặp lại trên CV595 nhưng recall Neutral giảm. 32 cụm nhân trắc không xác nhận danh tính người (UV-D1 UNVERIFIED). Giữ HRNet-W18 FP32 cho Tab 2 và FT-1 E12 cho Tab 3. Dừng các lượt tăng epoch. Branch 5C OPEN, chưa xác nhận phát hành. [Bằng chứng CV và quyết định triển khai](EXPERIMENTS_AND_METRICS.md#đóng-nghiên-cứu-cv-và-giữ-nguyên-triển-khai).

**Phase 6 · Core Stability v4** — `#training/core` uses seven M9.3 MP4 loops for five demonstrations (two Side Plank sides and floor/elevated plank), static WebP previews and a separate full sequence. Pages includes these eight MP4s only. Check playback, reduced motion and seeking after build. Default floor plank has a straight shoulder–hip–ankle axis inclined 8.59° in profile. The separate raised-foot illustration is horizontal (0°). These are rig measurements only. Clinical accuracy and target laptop performance remain UNVERIFIED.

### Cập nhật kiểm toán CV và quyết định giữ triển khai

- Tab 1 giữ A2 TEST 0.8340 theo hồ sơ cũ. LR hằng có dấu hiệu mất ổn định tối ưu, 100 epoch có dấu hiệu overfit. D-T1-07 ổn định qua chia lại CV nội bộ (3 split), chưa xác nhận độc lập và chưa thay model. Điểm cuối được chọn sau khi xem split 42.
- Trên hai split 42 và 2026, AUROC trung bình C0 → C3 tăng 0.8535 → 0.9053. A2 vẫn tốt hơn C3 về ECE và recall Neutral, trong khi C3 tốt hơn về NLL. Đối chứng chỉ hoán vị train cho AUROC 0.4577 và 0.4293, giá trị sau thấp hơn dải kỳ vọng, cả hai dưới mốc dừng 0.58. C0..C5 là phân tích hồi cứu. Chỉ đối chứng nhãn hoán vị train và kiểm T_OOF là tiền kiểm của vòng này theo `results/audit_bundle/prereg_stage3.json`. Điểm số là softmax P(lớp Positive) từ logit trung bình của 3 seed. Sens@Spec90 dùng ngưỡng theo OOF (oracle), không phải ngưỡng khóa từ VAL.
- Tab 2 giữ nguyên số epoch. Gate C đã so HRNet-W18 với RTMPose-s/m chính thức trên CV384. Không có bằng chứng cải thiện đáng kể khi tăng epoch với 1 seed. Kernel B dùng 10.47 T4-h compute so với dự toán 3.8 T4-h. Flip-TTA KHÁM PHÁ, CV-only, HOLD vì p95 ONNX CPU trên AC từ file đến Cobb là 1.151,99 ms, vượt 1.000 ms.
- Tab 3 HOLD. Sai số validation tăng sớm khi đổi góc máy c17 ↔ c18 trên 10 người, phù hợp với lệch miền. Chưa tách được tác động riêng của camera và người tập. Branch 5C OPEN, phiên AC người thật vẫn UNVERIFIED. CI ghép cặp theo người dùng 2.000 lượt bootstrap đã công bố. Mannequin và smoke test không được tính là bằng chứng trên người thật.

Các số CV và khác biệt giữa các đợt được lưu trong results/audit_bundle/.


### Tab 2 · Tách kiểm tra ảnh gốc khỏi mặt nạ PII

Ở lượt trước, 6 ảnh CV (index 6, 14, 15, 19, 21, 42) bị `BORDER_CLIPPED` trước ONNX do vùng che PII làm tăng tỷ lệ pixel bão hòa ở viền. API một lượt cũng gặp lỗi. WebApp kiểm chất lượng ảnh gốc trước khi che, giữ nguyên ngưỡng. Khi bật che PII, chỉ ảnh đã xử lý đi vào suy luận và bản xem trước.

Sau sửa, API một lượt qua TestClient và flip-TTA đều trả Cobb trên 40/40 ảnh CV. Đây là kiểm tra kỹ thuật trên ảnh phát triển, không đo độ chính xác. Flip-TTA KHÁM PHÁ vẫn HOLD. Phiên AC tuần tự từ file đến Cobb có mean 1.067,25 ms, median 982,84 ms và p95 1.474,36 ms trên 40 lượt sau 5 lượt làm nóng. Mẫu nhỏ, không so trực tiếp tốc độ với 34 lượt trước, không bao gồm HTTP. Branch 5C OPEN.

Nguồn cục bộ trong `results/branch5c/` gồm `quality_baseline.log`, `quality_after40.log` và `onnx_flip_ac_after.json` (rows, summary).

### Tab 2 · Cách ly kết quả giữa các lượt tải phim

Tab 2 phân biệt phim đang xem với kết quả đã lưu. Lần tải bị từ chối chất lượng không thay đổi cảnh báo chuyển khám hoặc trạng thái CHEST_INCOMPLETE trước đó.

### Tab 2 · Phạm vi phim và chuyển hồ sơ

Cobb toàn trục chỉ đi từ Tab 2 sang hồ sơ, Advisor, PDF và Tab 3 khi phim FULL_SPINE_OK có số đo hợp lệ. Cờ chuyển tiếp sai kiểu bị từ chối. Giữ tương thích với hồ sơ cũ không có trường này.

### Phase 5 · Quyền truy cập hồ sơ và PDF

Người dùng không cần tài khoản để sàng lọc. Phiên khách có token riêng. Mã hồ sơ không phải bằng chứng sở hữu. Đọc hồ sơ, xuất PDF, lưu kết quả và gắn hồ sơ khách khi đăng ký đều yêu cầu phiên phù hợp.

### Phase 5 · Điều hướng Astra và vùng chạm

Điều hướng trang chủ và ba công cụ hỗ trợ bàn phím. Di chuyển tiêu điểm trong menu không kích hoạt camera. Giữ nguyên các điều kiện xác nhận an toàn.

### Phase 5 · Gia cố Quyền riêng tư P0, UI Astra P1 và Chuẩn bị Branch 5C (2026-12-22)

- Phiên làm việc lưu bản băm SHA-256 của token kèm thời hạn TTL (mặc định 168 giờ), có thu hồi phía server (`POST /api/auth/logout`) và quyền xóa trọn hồ sơ (`DELETE /api/profile`).
- Kết nối WebSocket Tab 1 và Tab 3 yêu cầu token hợp lệ (trả `AUTH_REQUIRED` khi hết hạn/thu hồi); Tab 3 lấy `cobb_max_deg`, `cobb_uncertainty_deg` và `film_scope_status` trực tiếp từ `ProfileStore` trên server.
- Đã hoàn thiện công cụ chuẩn bị phiên đo AC `n=3` (`scripts/preflight_branch5c.py`, `scripts/ingest_branch5c_exports.py`); **Branch 5C vẫn OPEN** cho tới khi hoàn thành phiên đo người thật có đồng thuận. Không thay đổi ba mô hình ONNX đóng băng.

### Phase 5 · Đồng bộ minh họa chuyển động 60fps `rehab60v1` (2026-12-23)

- Xác thực **Base Mesh nguyên bản 100%** qua Blender 5.3.0 CLI (`.ruff_cache/studio/human-base-meshes-bundle-v1.4.1/human_base_meshes_bundle.blend`, đối tượng `GEO-body_male_realistic`, CC0) khớp `.ruff_cache/studio/raw.npz`: `(10582, 3)` đỉnh, SHA-256 prefix `38989292ed2dd123`, không chỉnh sửa `.blend`.
- Đã render 7 bài tập còn lại (`rehab60v1`: 6 bài `REHAB24-6` `Dang tay`, `Tay V–W`, `Chống đẩy tựa cao`, `Dang chân ngang`, `Chùng chân`, `Squat` + `Trượt tay trên tường` của `Gym`) ở chuẩn `1280×720`, `60 fps` H.264 `.mp4` + `.webp`, đồng bộ nền `#e8eceb` với `core60v4`.
- **Phạm vi khoa học:** Chỉ là minh họa chuyển động giáo dục 3D trong giao diện `#training` và khung mẫu Tab 3; KHÔNG mở rộng 6 bài server `REHAB24-6`, KHÔNG sửa `.onnx`/khóa Phase 4 và KHÔNG thay thế kiểm chứng người thật Branch 5C.

### Phase 5 · Kiểm toán & Mở rộng gói `Cơ lõi` Core v5 (2026-12-24)

- Giữ nguyên **100% Base Mesh gốc** (`GEO-body_male_realistic`, `(10582, 3)` đỉnh, SHA-256 prefix `38989292ed2dd123`, không chỉnh sửa `.blend`).
- Đã kiểm toán từng frame 7 clip `core60v4` cũ, sửa 5 clip (`03a`/`03b-side-plank` đối xứng gương 1:1, khuỷu trụ dưới vai, gối trụ cố định, tay hông gọn; `04-bridge` hạ phẳng toàn bộ cánh tay với khuỷu hướng xuống sàn; `05-plank`/`plank-level` bổ sung nhịp thở cơ hoành giữ tĩnh isometric và bục kê chân vát cạnh), bổ sung **3 bài Cơ lõi giáo dục mới** (`13` Mèo – Bò bàn 90°/90° + tay thẳng mềm + xoay chậu thật, `14` Nghiêng chậu nằm ngửa giữ chặt đầu–mông–chân–tay trên thảm, `15` Tư thế Em bé giãn lưng dựng lại `foot_rot()` hai trục đặt mu bàn chân phẳng trên thảm + ghim sát sàn), siết bản lề khuỷu tay (dải chuyển tiếp chuẩn hóa `0.044`) + mỏm khuỷu `accent_elbows()`, thay hậu xử lý tay bằng rig **xoay cứng 5 ngón độc lập quanh khớp MCP/CMC** kèm chỉnh đúng dấu góc gập hướng xuống thảm, hạ vòm lòng bàn tay, gỡ gập móc đầu ngón và bù độ đầy đặn mô mềm theo pháp tuyến mượt (giữ nguyên 100% Base Mesh gốc) ở chuẩn `1280×720 · 60 fps`.
- **Phạm vi khoa học:** Toàn bộ 8 bài `Cơ lõi` (`10` clip trong `web/static/assets/training/core60v4/`) chỉ là minh họa giáo dục 3D trong `#training`; KHÔNG mở rộng 6 bài server `REHAB24-6` của Tab 3, KHÔNG sửa `.onnx`/khóa Phase 4 và KHÔNG thay thế kiểm chứng người thật Branch 5C.

### Phase 5 · Gói `Gym` chuyên biệt tạ đơn nhẹ `5 kg` (`gym60v1`, 2026-12-24)

- Giữ nguyên **100% Base Mesh gốc** (`GEO-body_male_realistic`, `(10582, 3)` đỉnh, SHA-256 prefix `38989292ed2dd123`, không chỉnh sửa `.blend`).
- Thay thế toàn bộ 5 bài dùng lại trước đó ở tab `Gym` bằng **7 bài giáo dục riêng (`8` clip trong `web/static/assets/training/gym60v1/`, IDs `16..22`)**: `16` Hít đất tiêu chuẩn, `17` Squat ôm tạ đơn (`1×5 kg`), `18` Chèo tạ đơn hai tay (`2×5 kg`), `19` Đẩy vai tạ đơn cân bằng (`2×5 kg`), `20` Romanian Deadlift tạ đơn (`2×5 kg`), `21` Nâng tạ ngang vai (`2×5 kg`), và `22` Chùng chân cầm tạ đơn (`2×5 kg`, `Bên A` / `Bên B` đối xứng gương 1:1).
- Đạo cụ tạ đơn lục giác `5 kg` màu xám than lì và tay cầm thép mờ được dựng 3D thật trong cùng bộ z-buffer với cơ thể để bàn tay `5` ngón đầy đặn ôm/che khuất tự nhiên theo chiều sâu (`1280×720 · 60 fps`, tổng `2,800,686 B` / `2.67 MiB`, bàn chân đứng phẳng hoàn toàn bằng `standing_foot_rot()`/`pitched_foot_rot()`).
- **Phạm vi khoa học:** Chỉ là minh họa giáo dục 3D xây dựng nhóm cơ bọc ngoài bảo vệ cột sống (`#training`); KHÔNG mở rộng 6 bài server `REHAB24-6` của Tab 3, KHÔNG sửa `.onnx`/khóa Phase 4 và KHÔNG thay thế kiểm chứng người thật Branch 5C.

### Phase 5 · Tối ưu tab `Thở` (`breath60v1`) & Phòng thở bỏ X-quang 2D (2026-12-24)

- Gỡ bỏ hoàn toàn lớp vẽ X-quang lồng ngực/phổi/cơ hoành 2D trong `web/static/coach-mirror.js` (trước đó gây tụt FPS và mất tự nhiên), sửa lỗi xả cache WebP giữa chu kỳ và pre-render thảm ngồi offscreen trên nền studio `#e8eceb`.
- Bổ sung **2 video `1280×720 · 60 fps` (`12 s = 720` frame đúng nhịp 4–2–6)** trên **100% Base Mesh gốc** (`GEO-body_male_realistic`, `(10582, 3)` đỉnh, SHA-256 prefix `38989292ed2dd123`) tại `web/static/assets/training/breath60v1/` (`01-breath-front.mp4` + `02-breath-side.mp4`, tổng `291,065 B / 0.28 MiB`), thể hiện rõ bụng và sườn dưới nở đều 360° với vai giữ yên (`shoulder_max_dY = 0.00000`).
- **Phạm vi khoa học:** Chỉ là minh họa nhịp thở giáo dục trong `#training` và `#breathingRoom`; KHÔNG phải bằng chứng đo thở lâm sàng hay thay thế kiểm chứng người thật Branch 5C.

### Phase 5 · Batch 1 Thảm tập 3D & Tinh chỉnh Cơ sinh học (`6` clip, 2026-12-24)

- Triển khai **Batch 1 (Hướng A)** trên **100% Base Mesh gốc** (`GEO-body_male_realistic`, `(10582, 3)` đỉnh, SHA-256 prefix `38989292ed2dd123`) bằng helper offline dùng chung `exports/atlas_blender_archive/studio_mat.py`: mặt **thảm tập 3D vát cạnh** xám xô lì (`y_top = 0.0000`, `y_bot = -0.016`, viền tối hơn + bóng đổ tiếp xúc AO) cho `6` clip đầu tiên.
- Nâng cấp cơ sinh học và điêu khắc: `01-arm-abduction` / `02-arm-vw` (loại bỏ cục phồng nách/cơ tay sau bằng trọng số đơn điệu `shoulder >= elbow >= wrist` cho ống tay trên xoay cứng theo khớp vai), `03-elevated-pushup` (bục vát cạnh `0.52`, cẳng tay vuông góc `90.00°` với mặt bục, tay trên `45.00°` so với thân, bàn tay bám mặt bục `0.5203`, mũi chân `0.0000`), `04-leg-abduction` (nâng biên độ `64.80°`, đáy bàn chân `0.4616 >` đầu gối trụ `0.4535`, làm nổi bật cơ mông nhỡ/hông ngoài và dải ổn định sàn chậu–bụng dưới), `01-pushup` (biên độ `6.5° → 14.0°`, cẳng tay `90.00°`, tay trên `45.00°`, chạm thảm `0.0000`), và `08-childs-pose` (bỏ mờ `blur(3)` trên vai/lưng, bỏ phủ hồng loang, chỉ nhấn nhẹ hai dải cơ dựng sống + cơ xô dưới kèm tăng tương phản cục bộ trên da).
- **Tổng dung lượng MP4 hiện hành sau Batch 1:** `rehab60v1` (`7` clip) `2,119,931 B` (`2.02 MiB`); `gym60v1` (`8` clip) `2,575,600 B` (`2.46 MiB`); `core60v4` (`10` clip cá lẻ) `4,806,615 B` (`4.58 MiB`). Batch 2 (`21` clip còn lại) chờ duyệt trực quan từ người dùng.
- **Phạm vi khoa học:** Chỉ là minh họa giáo dục 3D trong `#training`; KHÔNG mở rộng `6` bài `REHAB24-6` phía server ở Tab 3, KHÔNG sửa `.onnx`/khóa Phase 4 và KHÔNG thay thế kiểm chứng người thật Branch 5C.

### Phase 5 · Batch 2 Hoàn tất Thảm tập 3D toàn bộ `27/27` clip (2026-12-24)

- Triển khai **Batch 2** áp mặt **thảm tập 3D vát cạnh** xám xô lì (`studio_mat.py` kèm cache bit-exact cho mặt thảm/bục tĩnh, `y_top = 0.0000`, `y_bot = -0.016`) lên **`21` clip còn lại**, đạt đồng bộ **`27/27`** clip trên **100% Base Mesh gốc** (`GEO-body_male_realistic`, `(10582, 3)` đỉnh, SHA-256 prefix `38989292ed2dd123`): `rehab60v1` (`05-leg-lunge`, `06-squat`, `10-wall-slide` giữ bóng tường nhẹ), `gym60v1` (`02..07b` kèm trọng số vai đơn điệu cho `04-overhead-press` / `06-lateral-raise`), `core60v4` (`01-dead-bug`, `02-bird-dog`, `03a/03b-side-plank` đối xứng gương 1:1, `04-bridge`, `05-plank`, `plank-level` nâng cấp bục vát cạnh 3D thật `height_y = 0.2067` với `gap = -0.0000`, `06-cat-cow`, `07-pelvic-tilt`) và `breath60v1` (`01-breath-front`, `02-breath-side`, giữ nguyên `shoulder_max_dY = 0.00000`).
- **Tổng dung lượng `27/27` MP4 cá lẻ:** `rehab60v1` (`7`) `2,286,199 B` (`2.18 MiB`); `core60v4` (`10`) `4,589,055 B` (`4.38 MiB`); `gym60v1` (`8`) `3,003,056 B` (`2.86 MiB`); `breath60v1` (`2`) `303,616 B` (`0.29 MiB`); **tổng `10,181,926 B` (`9.71 MiB`)**.
- **Phạm vi khoa học:** Toàn bộ `27` clip chỉ là minh họa giáo dục 3D trong `#training` / `#breathingRoom`; KHÔNG mở rộng `6` bài `REHAB24-6` phía server ở Tab 3, KHÔNG sửa `.onnx`/khóa Phase 4 và KHÔNG thay thế kiểm chứng người thật Branch 5C.

### Phase 5 · Hướng A Nâng cấp Bóng AO, Cơ Đất Sét, Khớp Khuỷu & Tab `Thở` Ngồi Thiền (`27/27` clip, 2026-12-25)

- Triển khai **Hướng A** đồng bộ trên toàn bộ **`27/27` clip** (`1280×720 · 60 fps`) trên **100% Base Mesh gốc** (`GEO-body_male_realistic`, `(10582, 3)` đỉnh, SHA-256 prefix `38989292ed2dd123`):
  1. **Bóng đổ elip AO sạch:** tính ở độ phân giải `1/2` (`float32`), nhân hai lớp Gaussian elip theo khoảng cách chiều cao và cắt chặt trong `mat_top_mask` — triệt tiêu hoàn toàn vệt bóng chữ nhật lem ra mép thảm.
  2. **Điêu khắc cơ đất sét sắc nét:** áp thống nhất `refine_skin_detail(0.22, 0.45)` (`08-childs-pose`: `0.24, 0.48`; `breath60v1`: `0.22, 0.44`) kèm lọc `sigma = 0.35` cho cả `27/27` clip.
  3. **Khóa khớp khuỷu 2 trục (`solve_arm_rotations`):** giới hạn xoắn xương cánh tay trên ở `±24° × alpha` (xử lý dứt điểm lỗi xoắn nách `-97.88°` trên `02-arm-vw`), đồng thời nâng `01-dead-bug` và `02-bird-dog` lên `dqs_skin()` có gờ khuỷu `accent_elbows()` và bàn tay 5 ngón `refine_hands()`.
  4. **Tái dựng Tab `Thở` ngồi thiền sống (`breath60v1`, `720f`, nhịp `4–2–6`):** tư thế `Sukhasana` gọn hơn `27%` (`x = [-0.346, 0.345]`, `min_y = [0.0000, 0.0000]`), hai bàn tay 5 ngón úp đặt tự nhiên lên đầu gối, cột sống vươn nhẹ, vai–tay nhún theo hơi thở, đầu/cổ nâng nhẹ (`head_dY = +0.0158`), mí mắt khép kín nước (khâu khít 20 đỉnh viền mí chung mỗi mắt, đẩy sâu `EYE_INTERIOR`), cánh mũi phập phồng khi hít (`nose_flare_dX = +0.00034`) và môi dưới/hàm thả lỏng khi thở ra.
- **Tổng dung lượng `27/27` MP4 cá lẻ sau Hướng A:** `rehab60v1` (`7`) `2,831,801 B` (`2.70 MiB`); `core60v4` (`10`) `5,479,822 B` (`5.23 MiB`); `gym60v1` (`8`) `3,835,908 B` (`3.66 MiB`); `breath60v1` (`2`) `900,596 B` (`0.86 MiB`); **tổng `13,048,127 B` (`12.44 MiB`)**, webp `497,304 B`.
- **Phạm vi khoa học:** Chỉ là minh họa giáo dục 3D trong `#training` / `#breathingRoom`; KHÔNG mở rộng `6` bài `REHAB24-6` phía server ở Tab 3, KHÔNG sửa `.onnx`/khóa Phase 4 và giữ nguyên **Branch 5C OPEN**.

### Phase 5 · Kiểm toán & Sửa gốc 4 lỗi Hình thể–Tiếp xúc (`27/27` clip, 2026-12-25)

- Xử lý triệt để **4 lỗi do người dùng chỉ ra** trên toàn bộ **`27/27` clip** (`1280×720 · 60 fps`, **100% Base Mesh gốc** `38989292ed2dd123`):
  1. **Chi trụ lơ lửng (`02-bird-dog`, `08-childs-pose`, `01-dead-bug`):** thay `g.motion(8, t)` bằng bộ giải tứ chi bám sàn `pose_bird_dog(t)` (`sup_hand = 0.0000`, `sup_foot = 0.0018`, `sup_knee = 0.0115–0.0117` — giảm từ `L_knee = 0.1364`, `L_foot = 0.2026`); hạ `08-childs-pose` (`shin = 0.0011`, `foot = 0.0021`, `hand = 0.0016`); đặt lưng và chẩm `01-dead-bug` sát thảm (`back = 0.0000`, `head = 0.0197`, `glute = 0.0118`).
  2. **Hít đất nông & khuỷu tay tù (`03-elevated-pushup`, `01-pushup`):** hạ `ELEV_ANG_BOT_DEG` `34.0° → 29.4°` (`elbow_int = 90.29°`, `forearm_from_vert = 0.00°`, `humerus_torso = 45.00°`, `chest_gap = 0.0634` từ `0.1415`, `palm_gap = 0.0024`) và `01-pushup` `6.5° → 3.8°` (`elbow_int = 86.28°`, `forearm_from_vert = 0.00°`, `humerus_torso = 45.00°`, `chest_gap = 0.1111` từ `0.1626`, `palm_gap = 0.0002`), khóa bằng assertion cứng.
  3. **Vùng mông móp/nhọn khi gập hông sâu:** thêm `sculpt_glute_volume()` (làm mượt Laplacian 6+2 pass, bồi đầy vòm mông hai bên + đường cong xương cùng, và làm phẳng đệm mông nằm ngửa cho `01-dead-bug`) vào cả 3 bộ skinning.
  4. **Bóng tiếp xúc mờ gây cảm giác lơ lửng:** nâng `apply_contact_shadow()` lên **3 lớp bóng vật lý elip** (`core 0.46`, `cast` lệch hướng ánh sáng `0.24`, `amb 0.12`, trần nhân `0.56`), cắt chặt trong `mat_top_mask`.
- **Tổng dung lượng `27/27` MP4 cá lẻ mới:** `rehab60v1` (`7`) `2,889,638 B` (`2.76 MiB`); `core60v4` (`10`) `5,562,472 B` (`5.30 MiB`); `gym60v1` (`8`) `3,885,637 B` (`3.71 MiB`); `breath60v1` (`2`) `904,090 B` (`0.86 MiB`); **tổng `13,241,837 B` (`12.63 MiB`)**, webp `498,596 B`. Giữ nguyên **Branch 5C OPEN**.

### Phase 5 · Hướng A3 Sửa Cầu Cổ–Vai, Đụng Cache `Dead Bug` & `Side Plank` Bám Sàn (`8` clip, 2026-12-25)

- Xử lý gốc **3 lỗi tiếp theo do người dùng chỉ ra** trên **`8` clip ảnh hưởng** (`1280×720 · 60 fps`, **100% Base Mesh gốc** `38989292ed2dd123`):
  1. **Khớp nối cổ–cơ thang–vai ngoài (`01-arm-abduction`, `02-arm-vw`, `10-wall-slide`, `04-overhead-press`, `06-lateral-raise`):** thêm `blend_trapezius_deltoid()` trong `studio_mat.py` làm mượt dải AC joint (`y >= 1.295`, `|x| >= 0.066`), hạ gờ vuông cơ thang và nối mượt từ chân cổ sang cơ delta.
  2. **`01-dead-bug` giật lag (23 đụng khóa cache):** thay khóa `memo` yếu ở cả 3 renderer bằng `frame_memo_key()` (`blake2b` trên `np.round(verts[::64], 4)` + `power` + `extra`) → `collisions = 0` (`460/480` khóa duy nhất), `max_diff` giảm mạnh **`1.439 → 0.342`** (`4.2×` mượt hơn, `big_jumps = 0`).
  3. **`03a/03b-side-plank` lơ lửng chân/gối trụ:** làm phẳng bàn tay chống (`Z - 0.01 * Y` thay vì chúi ngón `-0.14 * Y`) và cân lại `anchor y = 0.036`, `knee y = 0.030`, `A_off = +0.002` → `Rarm = 0.0000`, `Rkn = 0.0083–0.0184`, `Rft = 0.0015–0.0171` (từ `Rkn = 0.0330`, `Rft = 0.0314`).
- **Tổng dung lượng `27/27` MP4 cá lẻ mới:** `rehab60v1` (`7`) `2,887,160 B` (`2.75 MiB`); `core60v4` (`10`) `5,541,596 B` (`5.28 MiB`); `gym60v1` (`8`) `3,885,403 B` (`3.71 MiB`); `breath60v1` (`2`) `904,090 B` (`0.86 MiB`); **tổng `13,218,249 B` (`12.61 MiB`)**, webp `497,344 B`. Giữ nguyên **Branch 5C OPEN**.

### Phase 5 · Khóa Tiếp Xúc Đa Điểm Sàn `seat_floor_contacts` (`8` clip `core60v4`, 2026-12-25)

- Xử lý tận gốc lỗi hở điểm tựa do `verts[:, 1] -= verts[:, 1].min()` chỉ đặt 1 điểm thấp nhất xuống thảm trên toàn bộ **`8` clip tựa sàn `core60v4`** (`01-dead-bug`, `02-bird-dog`, `03a/03b-side-plank`, `04-bridge`, `05-plank`, `06-cat-cow`, `07-pelvic-tilt`) trên **100% Base Mesh gốc** (`38989292ed2dd123`).
- Bổ sung bộ cân mặt phẳng tiếp xúc 4 bước `seat_floor_contacts()` trong `studio_mat.py`: mọi điểm tựa (mông, lưng, chẩm đầu, gối, mu bàn chân, bàn tay, cẳng tay) đều bám sát **`0.0000–0.0020`** trên cả 4 mốc `t = 0.00, 0.25, 0.50, 0.75` (`01-dead-bug` mông/lưng/chẩm `0.0000`, `02-bird-dog` `0.0000`, `03a-side-plank` `0.0000–0.0003`, `06-cat-cow` `0.0000–0.0020`, `plank-level` giữ nguyên `plinth_gap = -0.0000`).
- **Tổng dung lượng `27/27` MP4 cá lẻ mới:** `rehab60v1` (`7`) `2,887,160 B` (`2.75 MiB`); `core60v4` (`10`) `5,536,501 B` (`5.28 MiB`); `gym60v1` (`8`) `3,885,403 B` (`3.71 MiB`); `breath60v1` (`2`) `904,090 B` (`0.86 MiB`); **tổng `13,213,154 B` (`12.60 MiB`)**, webp `497,374 B`. Giữ nguyên **Branch 5C OPEN**.

### Phase 5 · Tinh chỉnh Đùi trước `Cat-Cow` & Cẳng tay phẳng `Plank` (`3` clip, 2026-12-25)

- `06-cat-cow`: giới hạn `pelv_w` chỉ tác động lên khung chậu (`(~arm) & (~leg)` thay vì kéo theo đùi trước `y = 0.56..0.80`) kèm `3` pass làm mượt nếp gập hông trước → hết vồng đùi trước khỏi quần đen (`650,154 B`).
- `05-plank` & `plank-level`: bỏ chúi ngón tay `-0.153 * Y` sang nằm phẳng `W = E + FORE * unit(Z - 0.032 * Y)`, `F = W + HAND_LEN * unit(Z - 0.005 * Y)`, `palm_rot(s, Z - 0.005 * Y, -Y)` → khuỷu/cẳng tay/cổ tay/lòng bàn tay áp phẳng mặt thảm (`05-plank` `elbow = 0.0033`, `Lh = 0.0001`, `Rh/Lf/Rf = 0.0000`, `112,455 B`); cập nhật `PLANK_PLINTH_H = 0.1950` khớp đúng mũi chân `plank-level` (`116,335 B`).
- **Tổng dung lượng `27/27` MP4 cá lẻ mới:** `rehab60v1` (`7`) `2,887,160 B` (`2.75 MiB`); `core60v4` (`10`) `5,523,816 B` (`5.27 MiB`); `gym60v1` (`8`) `3,885,403 B` (`3.71 MiB`); `breath60v1` (`2`) `904,090 B` (`0.86 MiB`); **tổng `13,200,469 B` (`12.59 MiB`)**, webp `495,504 B`. Giữ nguyên **Branch 5C OPEN**.
