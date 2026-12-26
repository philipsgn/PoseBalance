# Technical Architecture & Interface Contracts — PoseBalance

**Phase 7d · HOLD_VERIFIED (2026-12-17)** — Keep B0 + FT-1. Private Kaggle run `phanphat/17-12-phase7d`, 18/18 inner fits, Tesla T4 ×1, 529.0 s notebook measurement (0.147 T4-h before packaging). At 34 ms, Ex4 c17→c18 MAE 6.222 → 6.361 (3/9 people improved, 0/3 cadences improved). Ex5 pooled MAE 10.704 → 9.019 (6/8 improved) but extras 12.67 → 18.33 per seed and matched specificity 0.4803 → 0.4758. No isolated export, outer scoring, refit or runtime change. Branch 5C OPEN, solo n = 1, clinical validity and Tab 1 subject-disjointness UNVERIFIED.

All six Phase 4 LF hashes, 18 matched control and 18 candidate checkpoints verified. 35,784 optimizer steps, 4,456,762 of 18,256,536 samples replaced, each batch within 25%. Probe peak allocated 23,517,696 bytes for two steps only. Whole-run peak VRAM UNVERIFIED. Safety reset checks passed for Cobb ≥40° and CHEST_INCOMPLETE.

**Phase 7c-2c · CPU DONE / HOLD B0** — Ex2 dwell and one-second win give identical matched FT-1 changes at all cadences. B0 → both form percentages 52.19 → 58.61 / 50.39 → 58.10 / 53.08 → 58.46 (native / 34 / 55 ms). FP 49 → 130 / 55 → 131 / 84 → 133, specificity 77.10 → 39.25 / 74.30 → 38.79 / 60.75 → 37.85. No event, IoU, C2/C3 or other exercise drift. No runtime edit. Phase 7d inner audit completed separately. Branch 5C OPEN, solo n = 1, subject generalization and clinical validity UNVERIFIED.

Offline scalar and 30/29/18-sample tracker read the unmodified post-frame B0 state. Only C1 uses the retained W minimum. Reset on aborted return, close, exercise change and lock. C3 stays pixel for FT-1.

**Phase 7c verification scope** — Root discovery included downloaded repositories and dependency suites under results/ (193 collection errors). Configure pytest.ini with testpaths = tests for the 32 project modules. Verify with python -m pytest --basetemp=.pytest_cache/phase7c. No downloaded files removed.

**Phase 7c · CPU ablations DONE / HOLD B0** — 130 views, 2114 clean view-reps per cadence, 3 streams, 1-thread ORT. At 34 ms, FT-1 Ex5 MAE 5.944 → 4.111 with deepest knee (5/8 people improve), but extras 25 → 39. Ex2 W minimum improves matched form 50.39% → 58.38% without reducing MAE (2.958). Combined E7c-1b + E7c-2a improves pooled MAE 2.992 → 2.738 and matched form 54.33% → 56.01%, yet extras increase 212 → 233. No promotion. Deployment refit, subject generalization and clinical validity UNVERIFIED. Solo n = 1, Branch 5C OPEN.

Script-only Trial retains paired pixel and integrated frames at the same W minimum. An aborted rise clears the candidate on exit and restarts the buffers on return. Entry and deepest-knee variants use the strict >155° return on one side. No default, threshold, model or Ex4 change.

**Phase 7b P0 · CPU attribution DONE, Phase 7 IN_PROGRESS** — At 34 ms (GT / MoCap / pixel / FT-1), Ex5 348 / 200 / 255 / 249, Ex4 420 / 378 / 326 / 354, Ex2 416 / 438 / 490 / 473. Replay of 130 views matches Sprint 0 FT-1 events at native, 34 and 55 ms. No retraining, threshold or runtime change. Solo n = 1, Branch 5C OPEN. Live and clinical validity remain UNVERIFIED.

Same filtered frame indices for all three paths, edge windows and one-thread CPU ORT. Continuous WebExerciseCoach, score_ft1_rep for integrated form, positive one-to-one temporal IoU. The frozen Ex4/5 can complete from ECCENTRIC without PEAK. Their return tests use the smaller bilateral angle. MoCap also shares timing and missing frames, pixel includes pose estimation errors.

**Phase 7 · IN_PROGRESS (0-GPU diagnostics DONE; GPU finetunes pending)** — Local deployment replay, 130 views, 1-thread FT-1 edge. Native / 34 / 55 ms raw counts 2044 / 2045 / 2075 vs 2144 view-reps. After valid-mask filtering 2026 / 2027 / 2065. Clean GT 2114 (15 masked per camera), filtered MAE 3.000 / 2.992 / 2.731 reps per view. NB2 test NLL / ECE-15 / Macro-F1 at T=1: 0.9620 / 0.1598 / 0.5057. Keep raw. WebSocket Ex2 primary and fallback pass with mocked inference. Solo n = 1, Branch 5C OPEN. Live accuracy and participant independence UNVERIFIED.

scripts/audit_tab3_rep_ground_truth.py uses cached valid_mask as a rejection proxy. Only the integration tests send JPEGs via /ws/tab3/coach. Rejected frames carry coach=null and preserve buffers. At Cobb >= 20° SPECIALIST_REFERRAL_ADVISORY requires user acknowledgement_required with exercise_locked=false, while CHEST_INCOMPLETE sets forward_blocked=true.

**Phase 6 `AcademyMediaSlot` Contract (Implemented after `0d8d278`):** Additive media fields on Academy items inside `PortalContentPayload` (`media_url` authored as `/assets/...` and rewritten to `./assets/...` by `scripts/build_gh_pages.py`, `poster_url`, `media_type` in `webm_loop | webp_anim | ai_video_slot`, `media_status` in `BUILT_IN_VERIFIED | EXTERNAL_AI_SLOT_OPTIONAL`, `alt_vi`). Client playback enforces `preload="none"`, `IntersectionObserver` viewport gating, `visibilitychange` auto-pause, and `prefers-reduced-motion` static poster fallback with identical behavior across FastAPI and GitHub Pages `_site/`. Zero edits to the 6 locked Phase 4 FT-1 files.

**Phase 5 · Học viện** — Trường academy của PortalContentPayload dùng chung cho API và Pages. Bộ đếm chạy ở trình duyệt, độc lập với luồng thị giác. Chọn bài qua bộ chọn Tab 3 hiện hữu. Phạm vi solo n = 1, Branch 5C OPEN.

**Phase 6 · Exit Gate PASS (2026-12-17)** — `breath_360.webm` 279,719 bytes (12 s, 4–2–6) and `posture_levels.webm` 177,996 bytes (6 s), both 12 fps. Reused 10 anatomy loops, verified 12 static posters. Local Playwright on FastAPI and Pages at 375×812 and 1280×900 passed playback, pause, resume, reset, 6/6 exercise links and reduced motion (12/12 posters), zero 404 or horizontal overflow. Pytest 238 passed, 0 failed, 9 skipped (Torch unavailable). FT-1 6/6 MATCH. Solo n = 1, Branch 5C OPEN. Phase 6 committed at dac8aa5.


**Tab 3 WebApp `WebExerciseCoach` Isolation (2026-12-17):** Added `WebExerciseCoach(ExerciseCoach)` in `src/tab3_coach/web_runtime.py` (used by `Ft1WebCoachAdapter` and `/ws/tab3/coach` in `web/routes_ws.py`, exported from `src/tab3_coach/__init__.py`) to prevent `Ex2 Arm V-W` bent-elbow rest chatter (`metric < 100°` toggling `ECCENTRIC → CONCENTRIC` every 2 frames in frozen `exercise_fsm.py` line 77) by requiring `PEAK (> 145°)` before returning `< 100°` commits a rep. All `6/6` Phase 4 FT-1 locked SHA-256 hashes (`locked_protocol.json`) remain untouched, `scripts/build_gh_pages.py --out _site` builds cleanly, and solo local testing scope (`n = 1` author) keeps multi-volunteer repeatability and clinical rear-bend validity `UNVERIFIED`.

Direction 1+ additive uncertainty extensions (`0` new DL models): `src/tab2_xray/cobb_solver.py` exposes `propagate_cobb_uncertainty(landmarks, spatial_cov_norm_68, width, height, ...)` (vectorized Monte Carlo with a 2×2 positive-semidefinite factor per landmark, zero spread for zero variances, and the solver's L5 requirement); `src/tab2_xray/landmark_inference.py` adds `apply_gamma_xray`, `unflip_xray_landmarks`, 4D-heatmap `decode_outputs_with_uncertainty` / `predict_with_uncertainty` hook, opt-in 4-pass `estimate_xray_tta_uncertainty` (`enable_tta_uncertainty=False` default on `analyze_xray` for one-pass upload), and additive `"cobb_uncertainty_deg"` / `"uncertainty_source"` fields consumed null-safely by `#t2PiiMeta` in `web/static/app.js`. The output reports diagnostic 1.96 × SD as `main_cobb_1_96_std_deg` (MC, assuming independent landmarks) or `tta_cobb_1_96_std_deg` (SD across four views). The multipliers do not imply calibrated 95% coverage. Flip uses continuous `[0, width]` coordinates matching the ONNX wrapper. The UI omits missing TTA SD. Gate C latency is based on file-to-result timing. At T=1.0, source-prior sensitivity gives Macro-F1 0.0960 (empirical validation prior), 0.1427 (uniform), and 0.3618 (mean validation probabilities), compared with raw 0.5057. Inverse-frequency cross-entropy is a plausible mechanism for a source-posterior mismatch. These runs do not establish causality. Branch 5C remains OPEN.

Tab 3 WebApp extensions live in `src/tab3_coach/web_runtime.py`. The runtime exports wrap the Phase 4 SHA-256-locked `calibrator.py` and `ft1_checkpoint_onnx.py`. A connection shares the inference session and owns its causal history. WebApp coaching uses edge padding. Direct Phase 4 imports retain zero padding.

Direction 1 audit repairs preserve FT-1 safety context at reset. Fallback WebSockets share the NB4 ONNX session and own their causal buffers. The registry caches failed FT-1 loads until restart and reports FT-1 ready only after both sessions load. Tab 1 uses a finite positive temperature only for explicit promotion with a matching model_sha256. Tab 2 endplate_lines_norm retains its field name and carries the two vertebral midlines used to compute Main Cobb. Confidence statistics are diagnostic. The 97-image holdout uses unrounded mean confidence, average ranks and uniform selection within tied groups.

Tab 1 Step 3 requests a side view and explains when the pose detector is missing the far-side landmarks. Step 4 guides the user to keep the near shoulder, hip, knee and ankle visible. The rear-bend upload uses two user-selected points on a known horizontal scene line. It rejects a missing reference or roll beyond 2° and corrects the projected contour for smaller measured roll. The contour checks reject suspicious border backgrounds, displaced regions and hair-like central peaks. Validation on rear-bend images of people remains UNVERIFIED.

The Tab 1 cadence diagnostic uses eight fixed five-second blocks across 34 and 55 ms. Both arms use the optimized renderer, MediaPipe Full with three threads, the 640 px input cap and the same two-animation-frame timing endpoint. It records actual capture spacing and excludes the first 900 ms of each block from the comparison. The standing comparison is narrower than full webcam acceptance.

The offline verifier groups capture-to-UI measurements by the armed block, reports pose-accepted frames separately and joins host CPU samples by capture epoch. Shared timestamps identify repeat exports from the same session.

The 34 and 55 ms settings are timer targets. In Edge sessions 2 and 3 the measured median capture intervals were about 68 ms at the 34 ms setting and 57 ms at the 55 ms setting. The one-in-flight guard protects the WebSocket path while effective capture cadence still depends on browser encode and completed inference.

With `debug=1&jpeg=worker`, a session-owned worker encodes the snapshot of the same 640 px-capped canvas used by Tab 1 evidence rendering. The JPEG quality stays at 0.78 and the socket sends a Blob. The report separates draw, snapshot, worker draw, worker JPEG time and main-thread worker round trip. Unsupported or failed workers use the canvas encoder, with each fallback tagged. The webcam closes the worker with the socket. Tab 3 uses a three-thread Full runner and can download technical rep counts and checkpoints in debug mode.

The JPEG worker reports readiness before the WebSocket starts; an error records its stage and permits at most one worker restart per session. `debug=1&fresh=1` admits new presented video frames at the same nominal cadence, reducing duplicate inference without changing the Full model. Tab 3 reuses the captured canvas for its overlay, refreshes checkpoint nodes on change, and renders the full JSON inspector only while open. Timing still ends on the second animation-frame callback.

`abBuild` selects an eight-block replay comparing current rendering with the candidate at both timer settings. The candidate batches the standing COCO-17 overlay paths, avoids rewriting completed step classes and lets the synchronous MediaPipe runner reuse the BGR-to-RGB destination array. The browser records the matched build for every sample and verifies the server-side buffer mode. The two paint sub-stages report time from drawn UI to the first animation callback and time between callbacks. These are browser callback timings.

`abRaf` uses the same timer and fresh-frame admission check in both arms. The candidate waits for the next animation-frame callback before capture and reserves the existing single-frame slot while waiting. `capture_admission_ms` is included in `encode_ms` and in the original timer-tick-to-second-render-callback latency. The capture admission callback is separate from the two render measurement callbacks.

The rear-bend endpoint accepts a raw image request body up to 8 MiB rather than a multipart file, avoiding upload spooling. The browser labels its result as experimental image-plane geometry and interprets side in image coordinates. It does not write any measurement to the profile. Tab 1 debug timings include negotiated camera width, height and FPS when available and the measured interval between capture requests without serializing device identifiers.

On the measured Chrome v2 run, the capture-to-UI proxy exceeded the webcam latency budget. The final gait scoring request is tracked separately from the regular frame distribution.

In debug mode, the Tab 1 WebSocket reports decode, pose and rules timing. The client tracks capture/encoding, elapsed send-to-response, UI update and the wait for two animation-frame callbacks. Pass 1 mirrors the exact captured frame with its own landmarks and uses the existing 640 px maximum input edge. Browser voice discovery selects a Vietnamese voice when exposed and otherwise uses the beep fallback.

Tab 1 reports pose preparation, inference and the remaining pose-wrapper time in debug mode. The browser splits paint wait at the first callback while keeping the second callback as the gate endpoint. The opaque canvas context, unblurred live HUD and transform-only hold progress simplify the live render path.

Debug JSON is generated directly from client timers, quality and motion states and posture summaries. Its completion flag distinguishes a mid-scan snapshot from a finished run. No captured image data or session token is serialized to the timing file.

The visible timing disclosure renders aggregate values and the frame count. The user downloads raw per-frame values separately, avoiding large text layouts in the results UI.

Debug timing retains the accepted gait-buffer count for each frame and the run maximum. This distinguishes incomplete collection from a completed motion check without changing when the gait model can run.

The preliminary visual checklist reuses the existing front-standing animation before the rear-facing questions. Browser reduced-motion preference controls its autoplay.

The Tab 1 WebSocket publishes `WAITING_FOR_START` before collecting gait frames. It accepts `start_gait` at step 5, and `skip_gait` while waiting or during capture before scoring. The pose thresholds and 120-frame decision window remain in force once armed.

The audio preview displays the selected voice and browser callbacks for start, finish, interruption and errors. Preview controls are outside the cropped camera frame so they remain reachable at desktop and narrow viewport sizes. The speech status distinguishes a browser playback result from a physical speaker check.

The Tab 1 live socket uses MediaPipe Full VIDEO, one pose and three inference threads. Tab 3 retains its existing runner configuration. This CPU option affects scheduling and keeps the pose and model contracts.

The paired replay with four threads matched output landmarks but did not consistently improve the pose-stage tail, so the live runner stays at three threads.

The completed instrumented scan identifies pose inference as the largest measured latency contributor. The browser timestamp ends at the second animation-frame callback after canvas and UI update. Treat that endpoint as a presentation proxy.


Guided Scan v2 covers front standing, rear standing, side standing, side bend, and optional gait. Use a 3 s continuous stable hold, median/IQR from accepted frames, and a 1.75 s transition. Rear standing uses subject-anatomical lateral labels from the unmirrored frame; side bend stays at 90° camera view with 70–115° projected flexion. The webcam gait Motion Gate requires alternating leg motion and pelvis displacement before the frozen ST-GCN-lite can score. Skip stores posture metrics with explicit skipped gait status, with browser-local photo evidence and PDF support. Phase 5 entry is the existing guided scan. Scope is Tab 1 geometry/FSM/motion gate, WebSocket, browser summary, report persistence/PDF and focused tests. Exit requires Node syntax, Tab 1/Web/Advisor pytest and verify_docs for all stages.


Tab 1 WebSocket owns scan progression. The FSM emits `completed_step`, `measurement_side`, `cooldown_remaining_s`, `hold_status` and `gait_ready`; a frame message carries `gait_evidence_frame` when scoring completes. The browser keeps the submitted frame until the response, stores four annotated JPEGs in session memory, and displays the frozen step values in summary. Trunk tilt is measured from image vertical, CVA uses the shoulder as a proxy for C7, and the bend is the projected shoulder–hip–knee angle. All angles account for the frame aspect ratio.

The optional `?debug=1` browser probe measures from immediately before sampling the webcam frame until the second animation-frame callback after the UI update. It records local timing and metadata in the scan summary. The scoring frame has separate timing. `&t1audio=beep` exercises the Vietnamese-voice fallback in this probe.

Step 4 uses the same visible shoulder–hip–knee–ankle chain for framing, stillness and the bend measurement. Bilateral ratios and CVA belong to their earlier measurement steps.

The FT-1 full-cohort deployment refit completed in private Kaggle. Its Residual MLP contract is `[B,21,24] -> [B,9]`, exported from preregistered seed 42 and connected to frozen pixel geometry plus the fixed three-checkpoint FSM policy. Kaggle/laptop ONNX parity passed at `2.2888e-5°` (`<=1e-4°`) and safety checks passed. The unchanged calibrator limit is `<2 ms/step`; ORT one-thread configuration had p95 `0.682/0.538/0.472 ms` over three 300-frame sessions (2/4 threads also passed (worst-session p95 `0.986/0.738 ms`)). Phase 4 FT-1 acceptance is closed. The candidate is not the WebApp default; Phase 5 owns webcam→UI timing and default integration. [Deployment refit evidence](../results/2026-12-14/ft1_aspect_inner/deployment_refit/README.md)

Sixty outer source-trained pixel-residual artifacts passed ORT 1.32.0 parity and laptop timing probes. Fold-specific exports are kept as benchmark artifacts. Baseline v1 deployment stays unchanged. [FT-1 outer results](../results/2026-12-14/ft1_aspect_inner/outer_checkpoint_fallback/README.md)

The outer FT-1 protocol locks the prior runtime and three checkpoint sources. The train notebook is fit-only; scoring is a separate single-use local entry point. [FT-1 outer protocol](../results/2026-12-14/ft1_aspect_inner/outer_checkpoint_fallback/README.md)

The opt-in FT-1 adapter connects pixel geometry, the 21-frame ONNX Residual MLP and the unchanged rep scorer using the locked three-checkpoint source policy. It accepts existing rep boundaries. The live WebApp is unchanged. [FT-1 runtime verification](../results/2026-12-14/ft1_aspect_inner/README.md#ft-1--runtime-onnx-và-ba-checkpoint-fsm)

The inner-only FT-1 experiment changes which angle stream feeds three existing checkpoint decisions. Residual weights, remaining checkpoint logic and deployed artifacts stay frozen. [FT-1 checkpoint replay](../results/2026-12-14/ft1_aspect_inner/README.md#ft-1--dùng-góc-pixel-ở-ba-checkpoint-cố-định)

The fixed half-limb pixel residual was audited under the original FSM. The candidate is archived without a deployment change. [Integrated inner rep audit](../results/2026-12-14/ft1_aspect_inner/README.md#audit-thất-bại-ở-inner-2-và-3)

Integrated FT-1 geometry plus causal Residual MLP reproduced all 6,432 inner T4 predictions in local ORT 1.32.0. Max output parity was 3.4332e-5 degrees and each fold p95 stayed below 0.930 ms/frame on the four-thread laptop probe. [Integrated FT-1 verification](../results/2026-12-14/ft1_aspect_inner/README.md)

The integrated FT-1 candidate uses matched pixel-metric 21-frame causal inputs and MoCap-minus-pixel residual targets. Confidence, raw pixel trunk, half limb residual and original FSM are preserved. [Integrated FT-1](../results/2026-12-14/ft1_aspect_inner/README.md)

One-shot FT-1 exported a standalone nine-angle geometry graph. ORT 1.32.0 CPU max parity was 3.815e-5 degrees and laptop p95 0.2411 ms/frame. This artifact evaluates a geometry stage outside the deployed Residual MLP. [FT-1 one-shot verification](../results/2026-12-14/ft1_aspect_ratio/outer_once/README.md)

The FT-1 candidate freeze refers to the archived nine-angle pixel-metric formula with the original FSM. No runtime change followed. [FT-1 inner follow-up](../results/2026-12-14/ft1_aspect_ratio/README.md#truy-nguyên-tập-inner-3-và-6)

The dimension-aware FT-1 offline replay verified upright metadata for 130 recordings and reused the cached COCO-17 points. Production inference and FSM stay frozen. [FT-1 geometry replay](../results/2026-12-14/ft1_aspect_ratio/README.md)

The FT-1 dimension-aware replay proposal restores equal units to normalized COCO-17 coordinates before angle calculation. The deployed artifact and FSM stay frozen. [FT-1 rep audit and proposed protocol](../results/2026-12-14/ft1_rep_balance/README.md)

FT-1 paired Gate B, Oracle-2D and clean MoCap by indexed frame under the unmodified FSM. No oracle or MoCap runtime deployment. [FT-1 Oracle checkpoint audit](../results/2026-12-14/ft1_rep_balance/oracle_checkpoint_readout.md)

The proposed FT-1 Oracle-2D substitution is a CPU-only checkpoint diagnostic under the frozen FSM. It does not change the runtime. [FT-1 rep-balance error audit](../results/2026-12-14/ft1_rep_balance/README.md)

FT-1 rep-duration balancing was evaluated offline and preserved training eligibility and per-exercise weight mass. No FSM or runtime changes. [FT-1 rep-balance validation](../results/2026-12-14/ft1_rep_balance/README.md)

Proposed FT-1 repetition-duration balancing changes only offline masked loss weights, using eligible inner-fit source frames. No model or FSM runtime change. [FT-1 margin failure audit](../results/2026-12-14/ft1_limb_event/README.md)

FT-1 raw-margin guard was measured offline, with no changes to production FSM or deployed model. [FT-1 margin results](../results/2026-12-14/ft1_limb_event/README.md)

FT-1 proposes an offline guard using raw FSM margin near its existing thresholds and archived limb-event decisions. Runtime remains unchanged. [FT-1 limb-event rep audit](../results/2026-12-14/ft1_limb_event/README.md)

FT-1 limb-event weighting was measured as an offline change to masked MSE. The nonzero training frame mask, MLP and runtime FSM were preserved. [FT-1 limb-event validation](../results/2026-12-14/ft1_limb_event/README.md)

Proposed FT-1 follow-up reweights existing masked angle MSE around source-training rep landmarks. The MLP and runtime FSM remain unchanged. [FT-1 polarity audit](../results/2026-12-14/ft1_source_offset/README.md)

FT-1 one-way label correction was measured offline from archived labels. The policy used the same direction-specific decision for both camera views and was not promoted. [FT-1 one-way results](../results/2026-12-14/ft1_source_offset/README.md)

The proposed FT-1 follow-up allows a one-way correction from the frozen source-offset output per exercise, with a shared direction policy. Runtime is unchanged. [FT-1 rep audit](../results/2026-12-14/ft1_source_offset/README.md)

The source-offset implementation applies paired source-camera Gate B minus Oracle-2D angles only within eligible synthetic inner-training windows. There was no runtime promotion. [FT-1 source-offset results](../results/2026-12-14/ft1_source_offset/README.md)

FT-1 next compares fixed-yaw projection plus a paired inner-fit source camera angular offset against existing controls. It uses existing REHAB24-6 2D and 3D annotations and no runtime change. [FT-1 failure analysis](../results/2026-12-14/ft1_multiview/README.md)

FT-1 exercise routing was checked offline, shared across both camera directions. No runtime routing was promoted. [FT-1 cross-fit results](../results/2026-12-14/ft1_multiview/README.md)

FT-1 proposes one exercise-level raw or augmented choice shared across camera directions. This uses archived scores for validation and is not a runtime update. [FT-1 rep audit](../results/2026-12-14/ft1_multiview/README.md)

The implemented augmentation replaces causal source-training angle windows at fixed yaw while retaining the original inputs, outputs and scoring rule. No deployed runtime change was made. [FT-1 multi-view results](../results/2026-12-14/ft1_multiview/README.md)

The proposed FT-1 augmentation constructs fixed-yaw projected angle windows from inner-fit 3D joints. It retains the existing MLP interface and downstream scorer. No runtime change. [FT-1 analysis and protocol](../results/2026-12-14/lunge_inner/README.md)

FT-1 validation has an opt-in raw-knee input for the existing Leg Lunge extension check. Runtime calls retain the original default.

The proposed Leg Lunge follow-up reads raw knee angles for the existing extension checkpoint only. The completed inner validation did not support promotion; no runtime change was made. [FT-1 validation](../results/2026-12-14/lunge_inner/README.md) [Leg Lunge audit](../results/2026-12-13/nb4_13_12/rep_flip_audit/README.md#leg-lunge--duỗi-gối-c17c18)

### Baseline v1 Artifact Lock & Web-App-First Architecture (2026-12-14)
*[Lịch sử — Snapshot kiến trúc Baseline v1 (2026-12-14); trong `web/model_registry.py` hiện hành đã được thay thế bởi cấu hình đóng băng: Chặng 1 `Phase 8-Tab1` `A2` (`models/tab1_gait_a2_p8_v1.onnx`, `intra_op=1`, SHA-bound `T=1.0`, ngưỡng `0.7740661849134934`; `models/tab1_gait.onnx` chỉ giữ làm dự phòng legacy), Chặng 2 `HRNet-W18 FP32` (`models/tab2_xray_68lm.onnx`, `intra_op=4`, `inter_op=1`, `allow_spinning=0`), và Chặng 3 `FT-1` 2-session ONNX (`tab3_ft1_geometry.onnx` + `tab3_ft1_residual.onnx`, `intra_op=1`, `pad_mode="edge"`, `WebExerciseCoach` mặc định) — xem mục `2026-12-20` cuối tài liệu.]* Baseline v1 Web App wires verified exports: Tab 1 (`ST-GCN-lite` `results/2026-12-12/nb2/PoseBalance/models/tab1_gait.onnx`), Tab 2 (`HRNet-W18 FP32` `models/tab2_xray_68lm.onnx`, `intra_op=3`, `inter_op=1`, spinning off), and Tab 3 (`Residual MLP` `results/2026-12-12/nb4/PoseBalance/models/tab3_angle_calib.onnx`). Because Phase 4 remains `BASELINE_FROZEN — Cross-View F1 OPEN`, Tab 3 Web UI exposes a technical `Raw 2D / Calibrated` toggle alongside `"Baseline v1 · Cross-View đang tối ưu"`. Phase 5 builds local-first in Branch 5A (`src/advisor/`: SQLite `DATABASE_URL` storage adapter upgradeable to PostgreSQL, `reconcile_tab1_tab2`, `fpdf2` Vietnamese PDF, offline-first `AsyncAdvisorWorker` with deterministic `template fallback`) and Branch 5B (`web/` FastAPI + Vanilla HTML/CSS/ES JS + `Chart.js` + `1-frame-in-flight` WebSocket + `10` offline `.webm` loops).

The offline raw-trunk replay used the original rep scorer and frozen inputs. This candidate was not promoted into the runtime. [Raw-trunk audit](../results/2026-12-13/nb4_13_12/raw_trunk_acceptance.md)

Proposed NB4 follow-up routes raw 2D trunk tilt to the rep FSM with fixed 0.50 residual for the other eight angles. No fit or deployment change was made. [Rep flip audit](../results/2026-12-13/nb4_13_12/rep_flip_audit/README.md)

The fixed α=0.50 NB4 study did not meet the Cross-View rep F1 requirement. The current Tab 3 ONNX stays a research artifact. Deployment acceptance and any new candidate runtime checks remain open. [NB4 audit](../results/2026-12-13/nb4_13_12/README.md)

The NB4 study archives one state dict and held-out pre-clamp residuals per fold. Offline CPU scoring uses clip(raw + alpha × residual, 0, 180) with fixed alpha=0.00/0.50/1.00. Existing ONNX and runtime remain the deployed contracts.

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

Notebook 03 integrates official CSPNeXt and RTMCCHead with upstream SimCC labels and loss. The comparator resizes the shared 1x3x512x256 input internally to 256x192, then exports normalized 1x68x2 coordinates and 1x68 bounded confidence with decoding embedded. Save each eligible refit ONNX for laptop comparison. Kaggle CUDA ABI and trained performance remain UNVERIFIED. [Local evidence](../results/2026-12-12/phase3_local/README.md)

The integrated NB3 CPU probe passed loss, backward and decoded ONNX parity for HRNet-W18 and official RTMPose-s/m. Maximum PyTorch/ONNX differences were 3.76e-5, 9.69e-8 and 8.20e-8 respectively. GPU training and trained laptop results remain UNVERIFIED. [Smoke evidence](../results/2026-12-12/phase3_local/nb3_integrated_preflight.json)

Phase 3 local check (2026-12-12): Tab 2 excludes geometrically invalid vertebrae from coverage and Cobb computation. The duplicate 68-landmark fixture returns CHEST_INCOMPLETE, empty Cobb values and forward_to_tab3=false. The archived NB3 HRNet-W18 replay on 12 development images (24 runs, four CPU threads) measured 506.62 ms median and 726.94 ms p95 from file to response. Gate C stays OPEN with PARTIAL_EXPORTED, pending a trained official comparison and laptop latency acceptance. Official MMPose v1.3.2 RTMPose-s/m configs adapted to 68 landmarks passed CPU forward/backward and ONNX decoded parity on one development image with random weights (coordinate error 0; max score error 5.15e-5 / 3.62e-5). Trained accuracy, export parity and end-to-end latency of the official comparators remain UNVERIFIED. [Local evidence](../results/2026-12-12/phase3_local/README.md)

### Phase 2 bounded Tab 1 confirmation (2026-12-12)

The locked 3-thread FFmpeg / 2-thread MediaPipe Full profile passed 18/18 file-ready runs across three laptop sessions, including controlled CPU load. Median 2.59 s, p95 2.67 s, max 2.74 s. All 60 frame indices, timestamps and stock 6 Hz responses matched. The targeted latency hold is cleared. Gate C criteria remain in force. [Evidence](../results/2026-12-12/tab1_bounded_confirmation/README.md) The opt-in 6 Hz, two-pose, two-pose-thread prefetched path defaults to three decoder threads when no explicit override is supplied. The dense default stays at one.

### Pre-Phase 3 cross-tab review (2026-12-12)

Synthetic fixtures reproduced a Tab 1 clip-quality gap, a Tab 2 invalid-landmark forwarding case and a Tab 3 input boundary that accepts regional or nonfinite Cobb as normal. Live `SpineProfile` integration is UNVERIFIED. The Tab 3 aspect-ratio finding spans cache extraction and angle inference, so reassess both together in Phase 4. [Review evidence](../results/2026-12-12/pre_phase3_review/README.md)

### Phase 2 MediaPipe Full two-pose CPU work (2026-12-12)

`score_uploaded_clip` accepts `pose_cpu_threads` as an opt-in setting for the unchanged Full MediaPipe CPU graph. The C bridge applies the thread count and XNNPACK only when this setting is supplied and the installed bridge exposes both options. The verified replay profile uses two pose threads, two FFmpeg threads, 6 Hz and bounded prefetch. The default upload route is dense. [Laptop results](../results/2026-12-12/mediapipe_two_pose/README.md)

### Phase 2 two-person upload repeat (2026-12-12)

A local probe used a four-slot shared-memory ring to isolate FFmpeg and MediaPipe on separate physical cores, still emitting the same 60 ordered frames and source timestamps. Process affinity, priority, HighQoS and unused standby graphs were benchmark settings only. The release path and default dense extraction are unchanged. [Laptop results](../results/2026-12-12/latency_two_pose/README.md)

### Phase 1–2 latency root-cause and 6 Hz follow-up (2026-12-12)

The Gate B harness can set an AboveNormal priority class on its own Windows process for measured replay. It leaves the MediaPipe Full model, sampling and thresholds intact. The Tab 1 file path can resize 6 Hz samples in a bounded decoder queue while the pose graph is starting and while the previous sample is processed. The queue propagates decoder failures and joins the producer on exit. Dense extraction remains the default, and the sampled path keeps original timestamps and both clip endpoints.

### Phase 1–2 laptop latency follow-up (2026-12-12)

The CPU file decoder can bound FFmpeg threads per clip. Tab 1 exposes a ready-file path that decodes all source frames, retrieves only the frames requested by the diagnostic sampling budget, passes decoder timestamps to the existing Full pose runner, and uses the unchanged NB2 classifier. A diagnostic one-frame prefetch overlaps decode and pose without dropping selected frames. Dense extraction is the default. The sampler and prefetch have explicit caller opt-ins. [Laptop follow-up](../results/2026-12-12/latency_followup/README.md)

### Phase 0–2 readiness follow-up (2026-12-12)

The MediaPipe video adapter rejects out-of-order, repeated or invalid timestamps before calling the backend. Tab 1 captured-clip inference checks timestamps and torso anchors before calling ONNX, returning a retake prompt with no class or probability vector on invalid captures. The capture boundary can pass a cached sequence of the exact extracted poses and frame dimensions to the same classifier. The file-upload path still decodes and extracts frames after the file is ready. [Readiness measurements](../results/2026-12-12/phase0_2_readiness/README.md)

The T4 study stores each completed arm/seed checkpoint with a matching study manifest. It freezes selection and the test tensor hash before scoring the selected arm, and stores completed test predictions per seed. Candidate parity is verified against the selected checkpoint. The private research export is kept separately from the historical NB2 runtime reference.

### Runtime contract corrections (2026-12-12)

Tab 1 webcam/photo posture and gait replay use image dimensions to convert normalized coordinates before distance and angle calculations. Output units remain ratios/degrees and pixel-space training input uses the existing path. Tab 2 partial films emit `regional_tilt_deg` using a valid consecutive segment, with whole-spine Cobb and convexity fields set to null and `forward_to_tab3=false`. Full-scope results can forward. Technical replay of the selected NB3 export uses an explicit artifact path. [Verification report](../results/2026-12-12/pipeline_verification/README.md)

### Follow-up boundaries (2026-12-12)

The prepared Tab 1 prior-balance notebook creates research-only checkpoints and predictions for the fixed sequence benchmark. It leaves the existing Gate A files, model and runtime contract in place. New NB3 output uses decoded HRNet with parity `1.4633e-5` and `PARTIAL_EXPORTED` status. The current budget still applies to the static X-ray export. The earlier laptop replay measured 636.67 ms median / 1137.36 ms p95. The latest verified replay is recorded above. Latency budgets for live frames and static images can be proposed separately through a documented post-result decision. [Earlier local evidence](../results/2026-12-12/research_review.md)

### Research audit constraints (2026-12-12)

For Tab 1, the frozen benchmark consumes ViTPose pixel coordinates. MediaPipe webcam frames carry width/height-normalized coordinates, so align coordinate units at the inference boundary before treating distances as isotropic. Accuracy after that correction remains UNVERIFIED. The audit changes no contract or runtime threshold. Tab 3 can export held-out repetition statistics via `--fold-evidence` for each seed and direction. Recovered HRNet and the archived video models have CPU replay evidence, while webcam capture, web transport and rendering are pending. See the [local research review](../results/2026-12-12/research_review.md).

### Phase 3 local acceptance evidence (2026-12-12)

Local audit, Tab 2 rules and ONNX regressions passed 25/25 in the PyTorch/ONNX environment. The base environment passed 19 with six dependency-related skips.

NB3 `phanphat/11-12-nb3` completed after the historical recovery check. The current artifact is `PARTIAL_EXPORTED` and deployment acceptance remains open.

The archived HRNet recovery export was profiled in ONNX Runtime 1.32.0 CPU, batch 1, four ORT threads and four OpenCV threads. Twelve AASCE development images outside the frozen holdout yielded 24 timed runs after three warmups. Diagnostic timings in ms/image (median / p95): border redaction 7.53 / 14.81, image quality 46.79 / 71.43, CLAHE and resize 15.48 / 19.27, ONNX 411.26 / 509.88, decode 0.11 / 0.17, film scope and Cobb 3.41 / 7.38, total 483.97 / 648.54. Inference was forced for profiling even on two quality-rejected calls. Disk and web were outside the timed scope. The recovered model exceeds the 35 ms budget in ONNX alone. This is a diagnostic reference for the older checkpoint. The synthetic border-redaction test and the whole-image laptop profile use different inputs.

Current Ablation 2 compares clean, simulated recapture and the same simulated recapture plus CLAHE using a single checkpoint trained with phone augmentation. The paired recapture comparison estimates the inference-time CLAHE effect in this technical simulation. The benefit of training with augmentation remains UNVERIFIED until a matched clean-training arm runs with the same split, architecture, seeds and evaluation inputs.

#### Official RTMPose comparator readiness

OpenMMLab RTMPose-s/m use CSPNeXt and RTMCCHead with SimCC. Use the official s/m COCO 256×192 configurations as provenance for the backbone and compatible pretrained weights. Replace the 17-keypoint head output with 68 AASCE landmarks and initialize its task-specific weights. Pin upstream config revision and checkpoint hash before training. Audit candidate-specific image sizing and coordinate normalization, run forward/backward at batch 1, and verify normalized coordinate/confidence export and runtime parity <=1e-4. Existing `rtmpose_s/m` report keys identify custom SimCC CNNs. Official integration, CV and laptop measurements are pending.

- [OpenMMLab RTMPose-s config](https://github.com/open-mmlab/mmpose/blob/main/configs/body_2d_keypoint/rtmpose/coco/rtmpose-s_8xb256-420e_coco-256x192.py)
- [OpenMMLab RTMPose-m config](https://github.com/open-mmlab/mmpose/blob/main/configs/body_2d_keypoint/rtmpose/coco/rtmpose-m_8xb256-420e_coco-256x192.py)

## Verified run status (2026-12-12)

**Phase 2 / Gate A: PASS for the frozen sequence benchmark and laptop Pass 2 scoring.** Kaggle NB2 `phanphat/11-12-nb2` at `4000ddc` selected ST-GCN-lite on internal validation. Test Macro-F1 was 0.4759 ± 0.0774 sample SD across three seeds on the 595 fit / 149 validation / 749 test split, above the 0.239155 acceptance floor, with positive recall for every class in every seed. Trained ONNX parity max absolute error was 3.815e-6. Local ORT 1.32.0 on the four-logical-core laptop measured 1.45 ms median, 3.42 ms p95 and 22.81 ms max per clip from stored keypoints to screening result (30 validation clips, 10 per class, 90 timed calls, 10 warmups, 4 ORT threads). Offline file replay now measures pose extraction. Live capture and web timing are Phase 5 measurements. Participant independence remains UNVERIFIED.

**Phase 3 / Gate C: open.** Kaggle reported `COMPLETE` for `phanphat/11-12-nb3` on 2026-12-12. The local audit verified a `PARTIAL_EXPORTED` HRNet artifact with decoded parity passing. The two custom SimCC implementations leave the official architecture comparison incomplete. The trained HRNet exceeds the laptop latency budget.

**Phase 4 / Tab 3: GPU evidence collected, Cross-View unresolved.** NB1 `phanphat/notebook4dca1eb60d` has 130 validly structured cache files across 65 recordings and two views, with 372,769 valid of 372,980 decoded frames and zero empty views or nonfinite values. NB4 `phanphat/11-12-nb4` at `667ff40` exported Residual MLP (logged parity 3.815e-5, finite local ORT output). On Gate B inputs, LOSO MAE improved 18.14° → 9.30°, while Cross-View MAE was 18.14° → 18.19° and all-rep Macro-F1 fell 0.4973 → 0.4635. Calibrated effects by held-out camera direction remain UNVERIFIED. Real-laptop offline replay measured the calibrator stage at 0.29 ms median and 0.37 ms p95 per frame.

NB2 uses `skeleton (1,3,120,17) + pav (1,3) → logits (1,3)`. NB4 uses `input (1,21,24) → residual (1,9)`. The NB2 benchmark includes interpolation, torso normalization, inference and output postprocessing. Its component medians were 0.999 ms for preprocessing and 0.414 ms for ONNX-only inference. The NB4 export timing of 0.0429 ms/step came from the training environment. Measure the complete local calibrator path after Phase 3.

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
│   └── advisor/                    # [BUILT Phase 5A] storage.py, reconciliation.py, advisor_worker.py, pdf_report.py
├── web/                            # [BUILT Phase 5B] FastAPI + WebSocket + Hybrid Portal & Flat Editorial UI
│   ├── app.py                      # HTTP routes (Auth/Profile/PDF, Tab1/2/3, /api/content/{portal,news})
│   ├── content_hub.py              # Curated Vietnamese articles, verified [1]-[6] DOIs & PubMed TTL cache/offline fallback
│   ├── model_registry.py           # Lazy ONNX Runtime (FT-1 + NB4 edge fallback + Tab1 calibration config) + SQLite + AsyncAdvisorWorker container
│   ├── routes_ws.py                # /ws/tab1/posture & /ws/tab3/coach (Ft1WebCoachAdapter + edge padding) real-time 1-frame-in-flight streams
│   └── static/                     # Zero-build Vanilla HTML/CSS/ES Modules + vendored Chart.js 4.4.7 + PNG/WebP/WebM assets
│       └── assets/                 # posebalance-logo.png, visual_{hero,posture,xray,research,rehab}.webp, anatomy_loops/*.webm
└── tests/                          # [BUILT Phases 1-5] test_core_vision.py, test_quality_gate.py, test_tab1-3_*.py, test_advisor.py, test_web_api.py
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
- **Static Rules (`Steps 1–4` + Static Photo):** Torso-normalized `SHD_norm`, `PHD_norm`, `Trunk Tilt` (`degrees`), `Craniovertebral Angle` (`Ear–Shoulder` using verified `COCO-17` `left_ear`/`right_ear`), and `90° Side Forward Bend` (`Shoulder–Hip–Knee`) avoiding rear-view self-occlusion (`never cm` or `mm`). Both webcam Steps 1–4 and static photo uploads run `QualityGate` before output.
- **Dynamic Gait (`Gate A` Candidates):** Step 5 accepts live short webcam walking or an uploaded `5–10s` walking clip (`0°/180°` views). Training (`train_tab1_cloud.py`) and ONNX runtime (`gait_preprocessor.py`) share identical **torso-centered, torso-length-normalized keypoint preprocessing** (eliminating raw pixel scale `[-50, 781]` vs `[0, 1]` webcam mismatch) + `[0, 1]` confidence clipping. Compares default **`DRF`** (`Skeleton Maps` + `PAV`) vs **`CTR-GCN-lite`** vs **`ST-GCN-lite`** on `splits/Scoliosis1K_118.json` (`744` train / `749` test corresponding to paper's `745/748` spec, weights `[0.4161, 3.3514, 3.3514]`, seed `42`). Robustness ablations target keypoint noise/dropout and `ViTPose -> Gate B` domain shift (`Ablation 1`).

### 3.3. Tab 2 — Spinal X-Ray Cobb & Convexity (`src/tab2_xray/`) — **Gate C (`Phase 3`)**
- **Backbone Candidates (`Gate C`) & Data Strategy:** **`HRNet-W18`** (heatmap) vs **`RTMPose-s/m`** (`SimCC`), evaluated under `5-Fold` CV on `384` real `AASCE` train scans and tested on the frozen patient-grouped holdout `splits/aasce_group_splits.json` (`97` untouched real scans from `481` local images, `0` patient overlap — locked primary benchmark since `aasce19.grand-challenge.org/Data/` returns `Forbidden` and `spineweb.digitalimaginggroup.ca` is `NXDOMAIN`; `128`-val evaluated separately only if granted). **`Spinal-AI2024`** (`20,000` synthetic/self-generated AP scans) is designated strictly as an **optional post-baseline pretraining ablation (`Ablation 2B`)** evaluated on the untouched `97` real clinical holdout (never replacing real `AASCE` evaluation). Audits landmark `63` (`max_y_norm = 1.0245`) clamped to `[0, 1]`; prohibits mixing `Zenodo 10.5281/zenodo.4413665` into training loss while its license remains `UNVERIFIED`. **`YOLO11n-Pose`** serves strictly as baseline comparator, NEVER primary.
- **Strictly Rule-Based Safeguards (No 4th DL Model):**
  - *`Auto-PII Redaction`:* Deterministic OpenCV Morphological Top-Hat + Connected Components text-region detector on outer margin border strips (`top 8%`, `bottom 6%`, `left 6%`, `right 6%`, `< 5 ms`, zero DL OCR) blurring names, DOBs, IDs, plus synthetic-margin precision/recall unit verification and manual brush refinement on UI.
  - *`CLAHE` + `Phone-Captured` Simulation + Clinical Cobb Formula:* Primary workflow accepts direct digital X-ray uploads (domain-matched to `AASCE`); secondary phone-captured uploads apply `CLAHE` + `QualityGate` abstention (`"Hãy chụp lại"`) paired with `Phone-Captured` augmentation (`±15°` tilt, glare, sensor noise). Algebraic Cobb computes endplate vector angles across top/bottom vertebra pairs partitioned into `PT`, `MT`, `TL/L` (never direct Cobb regression), plus `CSVL` plumb line anchored strictly on **`L5` bottom endplate / center midpoint [indices 64–67]** (since `68` `T1–L5` landmarks contain no `S1`) to determine **`Lồi Trái`** / **`Lồi Phải`** (`AP` `L`-marker convention) + `convexity_arrow_vector`.
  - *`Film Scope Gatekeeper` (Strict 3-State Enum):* Emits `FULL_SPINE_OK` (`>= 12` valid vertebrae with `L1–L5` coverage), `PARTIAL_REGIONAL_ONLY` (`6..11` consecutive vertebrae at `conf >= 0.70` with plausible spacing → renders local non-diagnostic tilt warning, NEVER passed to Tab 3), or `CHEST_INCOMPLETE` (`< 6` vertebrae or missing thoracic/lumbar chain → triggers `QualityGate` `"Hãy chụp lại phim toàn trục cột sống"`).

### 3.4. Tab 3 — Causal 2D-to-3D Calibration & `REHAB24-6` Coach (`src/tab3_coach/`)
- **Domain-Matched Training Data (`REHAB24-6`):** Extracts 2D `COCO-17` inputs directly from the `130` `30fps` MP4 videos (`Camera17-30fps.mp4` `1920×1080` and `Camera18-30fps-transposed.mp4` upright `1080×1920` [`0°` extra rotation, all `65/65` recordings matched with documented tail clipping, `373,066` total frames]) using **`MediaPipeTasksRunner(model_variant="full", num_poses=2)` + `PersonTracker`** when `extra_person==3` (`63` reps) — keeping `2d_joints.zip` strictly as **Oracle-2D** (`11.1910° MAE / 19.2378° RMSE` raw baseline across `126,808` clean frames) — aligned against `30fps` **`3D MoCap`**, masking all **`15` full repetitions marked `mocap_erroneous = 1`** (`11` in Ex3, `4` in Ex6 in `PM_113`/`PM_121`) via `loss_weight = 0` from calibration loss while reporting downstream rep-correctness `F1` across **`1,057` clean-MoCap reps**.
- **Causal Architecture Constraint:** Compact causal sliding-window (`W = 21`, `D = 24` `[9 angles/180, 9 vis confidences, 6 exercise one-hot]`, zero future lookahead) residual network (**`Residual MLP`** / `Causal TCN` / small unidirectional `GRU` — explicitly **NO Transformer**) predicting residual $\Delta\theta_t$ over the `9` strictly **2D-observable joint angles** (`left/right elbow, shoulder, hip, knee` + `trunk_tilt_deg`, zero axial rotation).
- **`Kinematic State-Machine`, `Smart Mirror 3-Column UX` (`WorkoutSetTracker`), `3D Anatomy .webm Loops` & `Safety Guardrails`:** Supports all `6` verified `REHAB24-6` exercises (`1: Arm Abduction`, `2: Arm V-W`, `3: Elevated Push-ups [90° profile]`, `4: Leg Abduction [Primary Demo, post-hoc]`, `5: Leg Lunge [Excluded from Primary Demo]`, `6: Squats [Primary Demo, post-hoc]`). Instead of real-time WebGL (`Three.js` removed to protect CPU/RAM), Tab 1 (`4` steps) and Tab 3 (`6` exercises) render a **3-Column layout**: Left panel plays offline pre-rendered `480×480` `3–4s` `.webm` 3D Anatomy Motion Loops (`<video autoplay loop muted playsinline>` mapped via `web/static/assets/anatomy_loops/<id>.webm` from `REHAB24-6` `3d_joints.zip` and Tab 1 skeleton keyframes + `0°`/`90°` camera cues); Center panel renders live COCO-17 skeleton, angle pill-badges (`°`), corrective arrows, and `Rep X/Y · đúng A · sai B`; Right panel renders numbered `① ② ③` checkpoint cards (`XANH/ĐỎ/XÁM`). Runs `< 0.5 ms` `set_analytics.py` (`WorkoutSetTracker`: `10–15 Hz` Left/Right waveform, asymmetric `1`-hand-up/`1`-hand-down `2.0s` gesture, `Chart.js` Post-Set Summary); enforces unscreened fallback (`cobb_max_deg = null` -> `UNSCREENED_NORMAL` with persistent reminder), `< 20°` `NORMAL`, and neutral specialist-referral advisory at AAFP referral milestones (`>= 20°` / urgent review note at `>= 40°` -> `SPECIALIST_REFERRAL_ADVISORY` displaying holdout `p90 |AE|` `cobb_uncertainty_deg` [`14.15°` default] and tier-shift notice [`"có thể lệch một bậc; lệch >= 2 bậc 2/97 ca"` — never `"± 6.94°"` confidence-interval wording] with `acknowledgement_required = true`, zero AI Cobb hard lock / red alarm because holdout MAE is `~6.94°`, keeping `CHEST_INCOMPLETE` `forward_blocked` intact), and warns against deep `Yoga` spinal twists / asymmetric routines.

### 3.5. Asynchronous Vietnamese AI Advisor, `SpineProfile` & Offline PDF (`src/advisor/`)
- Bounded background queue (`queue.Queue` / `asyncio.Queue`) off the vision thread; persists local `SpineProfile` records linking Tab 1 ↔ Tab 2 reconciliation (software-correctness check only), exports deterministic Vietnamese PDF reports via `fpdf2`, and defaults to deterministic Vietnamese **`template fallback`** grounded in Tab 1–3 JSON metrics and disclaimers.

### 3.6. Optional Non-Blocking Post-Week-1 Pilot (`Gate D` — Excluded from 7-Day Sprint)
- Strictly excluded from 7-day MVP sprint and non-blocking to core 3-Tab ONNX deliverables (`Phase 5 — Branch 5D`): optional pretrained monocular depth candidate (`Depth Anything V2` specs, `Apache-2.0` vs variant license, `INT8` size, and CPU latency remain **`UNVERIFIED`** until locally audited) paired with back-plane fitting and calibration pads (`n ~ 10–15`). Requires a **written preregistration file BEFORE any volunteer data collection** specifying hypothesis, threshold (`ICC >= 0.75`), statistical analyses (`ICC`, `Bland–Altman` vs inclinometer, and `Spearman` dose-response across `3` trunk-rotation levels on `3` team members), and stop/kill-switch (acknowledging low sample statistical power; drops cleanly back to core PoseBalance if failed).

### 3.7. Unified Web Platform Architecture (`web/`) & Visual Design System
- **Transport & Zero-Build Frontend (`web/app.py`, `web/routes_ws.py`, `web/static/`):** FastAPI serves static assets, vendored offline `Chart.js` (`4.4.7`), REST routes (`/api/health`, `/api/auth/{guest,register,login}`, `/api/profile`, `/api/profile/report.pdf`, `/api/tab1/{photo,clip,rear-bend}`, `/api/tab2/xray`, `/api/tab3/set-summary`, `/api/advisor/{summarize,qa}`, `/api/content/{portal,news}`), and real-time `1-frame-in-flight` JPEG (`max_side=640`) WebSockets (`/ws/tab1/posture`, `/ws/tab3/coach`). Vanilla HTML + CSS + ES Modules eliminate Node build overhead on 4-core/8GB laptops. `/api/tab1/rear-bend` invokes rule-based OpenCV `analyze_rear_bend_contour()` (`src/tab1_gait/rear_bend_contour.py`, `0` DL models) returning `RearBendContour2DOutput` (`back_contour_tilt_deg`, `back_height_asym_ratio`, `higher_side`, `normalized_ratio_and_degrees_only`, annotated ridge preview).
- **Curated Vietnamese Storytelling Hub, Grounded RAG Q&A & Photography Spec (`web/content_hub.py`, `/api/advisor/qa`):** Serves `6` curated Vietnamese narrative articles immediately (`< 1 ms`, zero Demo ads inside articles), `4` curated Vietnamese `Tin tức Cột sống` briefs (`fetch_scoliosis_news()`), and **`retrieve_grounded_knowledge(question, top_k=2)`** (pure-Python token-overlap retrieval over curated articles, FAQs, news briefs, and `[1]–[6]` verified research returning citations `{title, source, url}` and snippets with **zero extra DL models** to enrich `POST /api/advisor/qa` while keeping existing `answer`/`disclaimer`/`safety_flags`/`mode` fields intact). Schema omits reading-time badges (`read_time_min` unused on UI cards) and supports optional per-section inline media (`sections[].image_url`, `sections[].image_caption`) so each story renders multiple distinct `#FFFFFF`/gradient photorealistic student photos (`960×600` WebP, `1:1` unique asset rule), alongside `[1]–[6]` DOIs and `4` displayed safety FAQs.
- **Full-Bleed 6-Band Minimalist Editorial UI, Pre-Screening Wizard & Cool Clinical Lab Workspace (`#portalView`, `#preScreenView`, `#workspaceView`):** Separates `#portalView` (`6` compact full-bleed bands up to `1680px` with tighter `.band-inner` padding in flow order: Band 1 `#FAF9F6`/`visual_hero_backdrop.webp` Hero with single-row 4-link Topbar [`Cẩm nang · Tin tức · Hỏi đáp · Nghiên cứu`] + `#btnEnterWorkspaceTop` [`Sàng lọc`] top-right + centered 3-pillar middle strip; Band 2 `#secExplore` `#FFFFFF` standalone `Cẩm nang`; Band 3 `#secNews` `#EDF4F6` standalone minimalist `Tin tức Cột sống` using `visual_news_clinical.webp`, `#newsGrid`, zero status badge/refresh clutter, and monochrome `→` arrow icons; Band 4 `#secFaq` `#F4F1EA` moved above Research housing a single **Unified Minimalist Touch Accordion (`#faqList`, `6` Q&A items with zero checkboxes and smooth CSS `grid-template-rows` expand/collapse transitions)** + `visual_referral_specialist.webp`; Band 5 `#secResearch` `#0F2942` right above Demo AI displaying minimalist `01`–`06` numbering without `[]` brackets; Band 6 `#secDemo` `#FFFFFF` bottom direct Demo launcher while `#workspaceActions` stay inside `#workspaceView`) from **`#preScreenView`** (`6`-step Pre-Screening Visual Orientation Wizard opened by `#btnEnterWorkspaceTop` with `"Bỏ qua, vào thẳng công cụ AI →"`, rendering `6` **realistic clinical 3D medical illustrations** [`web/static/assets/prescreen_1_shoulders.webp`..`prescreen_6_xray.webp`, `800×600` `4:3` WebP] inside a glassmorphic stage over a pure-CSS ambient Aurora radial gradient & clinical micro-dot grid with directional `next`/`prev` slide transitions, progress shimmer, and animated semicircular summary gauge [0 WebGL] that strictly routes to `tab1`/`tab2`/`tab3` without writing self-reports into ML scores) and **`#workspaceView`** (**Cool Clinical Lab + Fresh Mint · Precision 30/70 Split Stage** scoped under `body.in-workspace`: seamless soft Ice-Azure -> Mint gradient `linear-gradient(160deg, #F8FBFF 0%, #F1F8FA 48%, #EEF9F5 100%)` without hard horizontal divider lines, `#FFFFFF` `1px solid #E2E8F0` panes, `#0F172A` ink, `#0284C7` azure + `#10B981` mint accents; ultra-minimal 1-row TopHUD with compact top-right **`☰` Menu pill** `#btnWsMenuToggle` -> `#wsMenuDropdown` [`#btnBackToPortal` `← Trang chủ`, `Tab 1–3`], `#portalFooter` hidden outside Portal, result-gated `#workspaceFooterDock` hidden until real scan/analysis completes before showing `Lưu hồ sơ` / `Xuất PDF` & active status chips; **Tab 1 `2`-mode Icon-Only Switch (`#t1ModeTabs`: monochrome SVG `Quét` | `Tải lên`, zero `.mode-dot`)** [`scan` auto-starting equal-height **Guided 4-Step Webcam Scan Pipeline** `.scan-split-grid` (`248px` flush-left permanently docked 3D motion loop `#t1RefFrame` stretched to match `#t1CamStage` height with top 4-column `.ref-step-bar` `1 · 2 · 3 · 4` + `.is-done` states + aspect-locked `.cam-scan-frame` dynamically sized to `videoWidth / videoHeight` with `object-fit: cover` & corner ticks + multi-cam `enumerateDevices()` `#t1FlipCamBtn` hidden on single-camera PCs + `#t1VoiceToggle` optional `vi-VN` voice/chime + `#t1GuideBanner` / `#t1HoldBar` directional framing cues `lùi ra / tiến gần / xích trái-phải` → `Đã khớp · Giữ yên 3s` → auto `1→2→3→4` → `#t1ScanSummaryPanel` on 120-frame gait completion + dynamic `key:value` `#t1KpiStrip` hidden until measured) | `upload` 2-column `.upload-split-grid` pairing `.upload-guide-pane` with `Ảnh đứng tĩnh` / `Video đi bộ 5–10s` switcher], **Tab 2 `2`-step flow** [`#t2StepTabs`: `Tải phim & Che PII` → `Kết quả 68 mốc & Góc Cobb`], **Tab 3 `2`-step flow** [`#t3StepTabs`: `Chọn bài tập` → equal-height `.scan-split-grid` with permanently docked Left `① ② ③` checkpoints/3D frame `#t3RefFrame` & Right aspect-locked live skeleton canvas `#t3CamStage` + multi-cam `#t3FlipCamBtn`], Drag & Drop `wireDropzone`, friendly Vietnamese labels, raw JSON tucked behind `/?debug=1` `.dev-only-evidence`). Renders transparent `posebalance-logo.png`, `0` cartoon assets (`photo_student_posture_standing.webp`, `photo_student_phone_twist.webp`, `photo_pickleball_posture.webp`, `photo_rehab_arm_vw.webp`, inline story photos `photo_park_stretch_break.webp` / `photo_park_arm_abduction.webp`, frosted 3D spine WebPs with zero real-time WebGL), `10` offline `480×480` `.webm` anatomy loops, and **Duotone Editorial Organic SVG** UI icons (`#0F2942` stroke + offset `#0891B2`/sage fill).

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

### `StaticPostureOutput` (`src/tab1_gait/` Steps 1–4 & Static Photo)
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

### `GaitScreeningOutput` (`src/tab1_gait/` Step 5 Gate A ONNX)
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
  "regional_tilt_deg": null,
  "forward_to_tab3": true,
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
  "referral_milestone_deg": 20.0,
  "cobb_warning_threshold_deg": 20.0,
  "cobb_uncertainty_deg": 14.15,
  "acknowledgement_required": false,
  "advisory_tone": "neutral",
  "cobb_lock_threshold_deg": null,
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
    "cobb_uncertainty_deg": 14.15,
    "acknowledgement_required": false,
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

**Editorial Daylight & Obsidian · 2026-12-17** — 12/12 supplied figures (234,556 bytes) identical in source and Pages. Full-screen native dialog with #exercises/1–6 and #postures, keyboard navigation and FT-1 setup routing. Body points are illustrative SVG registered to 720×960 WebP. Local font subsets with license notices in CSS. Existing Academy media JSON remains compatible with both origins. Branch 5C OPEN, solo n = 1, clinical validity and subject-disjoint Tab 1 evaluation UNVERIFIED.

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

**Focus Studio · 2026-12-18** Dark peripheral panels surround unblurred live overlays. Tab 1 prioritizes Vietnamese voices, suppresses queued adjustments and announces hold entry once per attempt. Tab 3 uses shared mute, rep feedback and camera guards for profile and socket locks. Branch 5C OPEN. Physical webcam latency and speaker playback for this revision remain UNVERIFIED.

**Phase 8 pre-GPU audit (2026-12-18).** Audit the 744 TRAIN folds separately. Select A0–A5 on a fresh 595 FIT grouped CV with fixed epochs, then refit at the same epoch budget. Use 149 VAL only for post-hoc binary temperature scaling and the locked operating point of the winner. OOF operating points for other ablations are descriptive. Assumed clusters do not establish participant disjointness. Persist the candidate hash, thresholds and committed TEST logits for resume. Record NumPy and scikit-learn versions with the fold assignments. Tab 2 solver simulation decodes CV images only and uses historical NME to set noise magnitudes. UI, advisor and PDF display the holdout p90 absolute error of 14.15° separately from optional per-image uncertainty. GPU execution and Phase 8 performance remain UNVERIFIED.

**Mint UI · 2026-12-19** Portal-only scroll HUD, anatomical orbit, neutral FAQ photograph, reduced-motion shoulder still and three color-coded Focus Studio headers. Screening rules unchanged. Edge headless on FastAPI at 1280×900, 375×812 and 820×1040 (reduced motion) recorded 36 views with zero document overflow, HTTP or console errors (results/ui_polish/mint/verify.log). This checks layout only. Solo n=1, Branch 5C OPEN, physical webcam latency UNVERIFIED.

**Mint exploration · 2026-12-19** The borderless spine replaces the orbit. A transparent 25-view sprite and three close-ups use the existing illustrative atlas mesh. The C2/T1/L5 discovery quiz links into the atlas and does not affect screening. Edge headless Pages checks (1280×900, 375×812, 820×1040 reduced motion) passed all three questions, replay, incorrect-answer feedback and C2 detail navigation. Nine captures had zero horizontal overflow and no recorded console or HTTP errors (results/ui_polish/atlas/result.log). Web API 11 passed. Solo n=1, Branch 5C OPEN, physical webcam latency UNVERIFIED.

**Calm portal · 2026-12-19** Supersedes the orbit and quiz. The 57,204-byte static profile opens the atlas on demand. A reading guide links to posture, X-ray FAQ and breathing. Tab 1 uses mint, Tab 2 blue and Tab 3 plum/peach. FastAPI Edge headless recorded 21 views across 1280×900, 375×812 and reduced-motion 820×1040 with no document overflow or reported HTTP/console errors. Hover loaded neither spine3d.js nor WebM. Desktop reference clip playback and pause verified in the mirror. See results/ui_polish/calm/verify.log. Web API 11 passed. FPS gains and physical camera latency UNVERIFIED. Solo n=1, Branch 5C OPEN.


### Phòng thở cùng bạn · 2026-12-19

web/static/app.js loads breath-room.js on demand. The model video and a 45,258-byte particle overlay animate with the Academy phases. Reduced motion retains text. Speech uses browser Vietnamese voices if available (online voices may synthesize predefined text remotely). Camera is video-only. After second consent a same-origin loopback WebSocket /ws/academy/shoulders receives 384×288 RGBA frames, one outstanding with 200 ms between response and next capture. A single worker per connection runs existing MediaPipe Full (3 threads) plus web/breathing.py. It returns a cue and optional motion state, region, direction and cycle duration. No audio, file or profile storage. Optical flow rejects large movements and measures bilateral expansion of clothing in upper and lower torso bands. A quiet interval establishes a relative baseline. No measured respiration phase, volume or rate is returned.

BR-2 · TorsoMotion uses forward/backward sparse LK in two bands anchored to shoulder width. MotionCycles requires five reversals and consistent periods. The UI compares estimated movement duration to the guide using a ±15% band and four confirmations. The mirror update supersedes the original 20 s startup allowance. Perspective, camera zoom and clothing motion can confound the estimate.

BR-2 reference check — An upper reference around nose height uses the same bilateral optical-flow estimator. Missing reference or absolute summed displacement > 0.003 shoulder spans over up to six samples clears both trackers. These are engineering heuristics. Pace speech requires the exhale phase with >3.5 s left.

BR-2 timing — GuideTiming uses the frame capture clock and signed median bilateral optical velocity. Ignore the hold, the first second and last 0.3 s of each active phase. Require four samples spanning at least 0.7 s in each active phase over one cycle, with both agreement fractions at least 0.8 or both at most 0.2. Otherwise report duration only. Discard responses aged one second or more. This is a heuristic, not respiratory phase estimation.

BR-2 mirror · coach-mirror.js draws an articulated Canvas avatar using seven mirrored points (nose, shoulders, elbows, wrists). The loopback socket returns rig or null alongside cue and optional movement. No frames or joints persisted. The client interpolates between samples, discards stale pose at 900 ms, and suspends the demonstration video while mirroring. Allow up to 60 s on first response only, then 5 s. Browser speech has an on-error or no-start fallback to fixed local WAV files synthesized offline with eSpeak NG (espeakng-loader 0.2.4). No synthesizer or extra DL model installed in the application.

Training UI v1 · Training uses a full-viewport native dialog with hash destinations #training, #training/gym, #training/core and #training/balance. Legacy #movement and #breathGuide are accepted. Media is user-started. When switching or leaving, pause the current media. Use the content URL as supplied by FastAPI or the relative Pages JSON. Tab 3 handoff selects the existing exercise and returns to setup without enabling the camera or bypassing safety.

**Stabilization Final · 2026-12-19** — WebSocket config and acknowledge_advisory accept only literal boolean true as consent to continue after the referral advisory. At 42° invalid ACKs paused rep counting without exercise lock. Non-legacy A2 requires promotion and valid finite temperature and threshold. Registered legacy fallback remains separate. NB06 is archived at 07c7ef0, pinned ZIP SHA-256 67cf6bf0f0b2983de2f145524c7b788e2923b2bf0ddbd0ebb4ce03417f3321da. Its two historical sources are checked against archived hashes.

**Branch 5C · 2026-12-20** — scripts/benchmark_e2e_web.py uses serial in-process TestClient. Timers cover pre-encoded JPEG send to decoded JSON, or local X-ray file read through multipart POST and decoded response. gate_pass is the numerical timing check only. Inspect full_path_observed, error counts and synthetic_input separately. rss_mb_peak samples the Python process after responses. process_peak_rss_mb is the lifetime high-water mark, including earlier endpoints. Neither includes the browser.

**Branch 5C OPEN · 2026-12-20 · RC1 CPU audit.** Only boolean true enables timing. Capture through double requestAnimationFrame is a proxy. Quality-accepted includes ACK pauses. Full path requires pose, nine angles, coach and calibration stage outside ACK. FT-1 calib includes joint conversion and integrated FSM. Pose sub-stages are nested. RSS sums working sets including shared pages and all Edge processes. Real webcam latency, live-session RAM, speaker audio, human rep count and unplugged performance remain UNVERIFIED.

**UI Polish v2 · 2026-12-20 · Branch 5C OPEN.** HUD observes only portal sections. Dialog hash routes stay independent. Workspace uses common Navy/Teal tokens. Reduced motion retains placement and camera transforms.

**Archived portal typography v3 · 2026-12-20 · Branch 5C OPEN.** Portal-scoped Playfair Display 700 / italic 600, 1.18 line height, -0.02em. Body Be Vietnam Pro, hero description 500. CSS version 20261220_type_v3.

**Museum UI m4 · 2026-12-20 · Branch 5C OPEN.** The m4 portal renders display text at 500 and italic 400, with 1.15 line height and −0.014em tracking. Self-hosted Latin and Vietnamese WOFF2 live under vendor/fonts. The Pages source uses /vendor/fonts/ directly so path rewriting happens once. museum.js mounts atlas-worker.js on visibility. figure.js uses CPU depth rasterization, joint transforms and synthetic fibre shading. The attributed Écorché adaptation in assets/atlas has 106,049 triangles at rest and 37,352 during movement. When the surface disappears or Workspace opens, the worker terminates and atlas canvases reset to 1×1. Training-only moves are never sent to Tab 3. The breathing illustration reuses the pacing signal and can follow shoulder tilt.

**Atelier m5 · 2026-12-20 · Branch 5C OPEN.** museum.js uses one disposable worker per visible plate, with one outstanding frame. figure.js replaces m4 linear blending with dual quaternions, eight trunk/head pivots, limb chains, local hip and shoulder corrections, normal recomputation and a perspective WebGL2 surface. The lightweight surface uses 27,036 triangles (atelier.bin.gz, 268,522 bytes). A separate static dissection uses 117,386 triangles (dissection.bin.gz, 947,270 bytes). Attribution is in web/static/assets/atlas/credits.txt. Deep neck flexors and the diaphragm/pelvic floor have regional cues only. Fibre directions and examples of form errors are stylized. coach-mirror.js projects illustrative paired rib arcs and a dome from the pacing signal. No respiratory inference. The live camera is independent of the atlas worker.

**Atelier m5 preview path.** When the WebGL2 renderer is software-based or two animated frames take over 32 ms to prepare, the worker bakes vertex colours from the same bind-space shader and depth-tests the moving surface on CPU with interpolated vertex shading. This is a rendering heuristic only. Detailed stationary frames and anatomical layers retain WebGL2. No AI gate uses this value.

**Atelier m6 · 2026-12-20.** The anatomy viewer uses a WebP first frame, Worker WebGL2, then main-thread WebGL2, independent CPU rasterization and finally stills. Training and the breathing room share a seated Canvas 2D illustration with frontal/lateral projections and a 4–2–6 clock. Camera shoulder tilt is illustrative only. Breathing correctness, physical camera timing, speaker output and prolonged memory stability are UNVERIFIED. Branch 5C remains OPEN.

Edge headless 159.0.4402.55 / local Uvicorn :8765, four logical CPUs, synthetic media. WebGL2 and forced CPU paths covered all four views at 1280×800 and 375×812. Zero horizontal overflow or console/HTTP errors in the captured runs. The 29 new WebP files total 869,862 bytes. Local evidence: exports/ui_resilient_20261220/. The museum host records renderer, transport and rendererReason. Intersection, dialog and visibility changes suspend drawing, terminate workers and release offscreen buffers. The visible frozen image persists on pause. On exit the backing stores shrink to 1×1. coach-mirror.js owns thorax, projected lung and diaphragm motion in the same body coordinates.


### 2026-12-20 · Three-Stage Refusal Architecture, Frozen ONNX Contracts & Conditional MediaPipe Rule (`DOC_LOCK`)
- **Ánh xạ Kiến trúc 3 Chặng & Các Cổng Từ Chối (`Refusal Gates`):**
  1. **Chặng 1 — Phát hiện (`Tab 1` · `Phase 8-Tab1`):** `QualityGate` kiểm tra toàn thân/độ nét/độ sáng trước khi đo tỷ số hình học chuẩn hóa thân mình; ở Bước 5, `ModelRegistry` ràng buộc cứng SHA-256 của `models/tab1_gait_a2_p8_v1.onnx` (prefix `253f04be`, `1` luồng ORT) với `T = 1.0` và ngưỡng `0.7740661849134934` theo cơ chế **fail-closed** (`ValueError` nếu lệch cấu hình/SHA, không rơi âm thầm về ngưỡng cũ `0.365628` vốn chỉ dành riêng cho file dự phòng `models/tab1_gait.onnx` prefix `43abec0a`). Khi `Selective Prediction` trả `accepted = False`, backend (`src/tab1_gait/gait_inference.py:69-70`), `SpineProfile` (`src/advisor/reconciliation.py:27-42`), giao diện (`web/static/app.js:2205-2215, 2276-2279, 2949-2951`) và PDF (`src/advisor/pdf_report.py:76-80`) đồng nhất xuất `ABSTAINED` yêu cầu quay lại và ẩn mọi xác suất `%`.
  2. **Chặng 2 — Xác nhận (`Tab 2`):** `Auto-PII Redaction` che vùng biên chữ trước khi qua `HRNet-W18 FP32` (`models/tab2_xray_68lm.onnx`, `4` luồng ORT, `allow_spinning=0`); `Film Scope Gatekeeper` (`src/tab2_xray/scope_gatekeeper.py:7,54`) chặn phim thiếu đốt sống thắt lưng (`CHEST_INCOMPLETE`, `forward_blocked = True`). Phim `FULL_SPINE_OK` dưới mốc `20°` được mô tả ở mức tài liệu là **chưa vượt mốc tham vấn** (mã nội bộ `safety_tier="NORMAL"` tại `src/tab3_coach/safety_guardrails.py:71`). Solver sản xuất mặc định giữ đóng băng `baseline_raw_max` (góc Cobb cổ điển); `cobb_solver_v2.py` (`centerline_spline_inflection w=7, p=3`) chỉ lưu ở trạng thái **product candidate opt-in, chưa xác nhận độc lập** (`UV-D3`), không bật mặc định.
  3. **Chặng 3 — Đồng hành (`Tab 3`):** `WebExerciseCoach` chạy cặp ONNX `FT-1` đóng băng (`tab3_ft1_geometry.onnx` + `tab3_ft1_residual.onnx`, `1` luồng ORT mỗi session, `pad_mode="edge"`). Khi hồ sơ có `SPECIALIST_REFERRAL_ADVISORY` (`>= 20°`), `/ws/tab3/coach` (`web/routes_ws.py:350,368`) cưỡng bức kiểm tra kiểu dữ liệu boolean nghiêm ngặt (`acknowledged === True`), giữ trạng thái `AWAITING_ACK` (`0` nhịp, `0` góc huấn luyện) trước mọi chuỗi `"true"`/`"false"` hoặc gói tin thiếu trường. Hàm `reconcile_tab1_tab2` (`src/advisor/reconciliation.py:118`) chỉ cung cấp thẻ đối chiếu phần mềm (`NOT_COMPARABLE` / `CONSISTENT` / `DIVERGENT`), không tự động kích hoạt chuyển khám. Ba nhãn phân luồng hành động (*Tiếp tục theo dõi / Nên đo lại / Nên đi khám*) hiện là **ánh xạ mức tài liệu trên các cờ trạng thái trên, chưa triển khai nhãn UI**. Nhánh đối chiếu lâm sàng tương lai được định danh thống nhất là **`Phase 8-IRB`** (`PLANNED / UNVERIFIED`).
- **Phân tách Tiêu chí Pass 1 (`server_ms`), Bộ số `Gate B` Chuẩn & Danh mục 14 Mã `UNVERIFIED`:**
  - **Tiêu chí nghiệm thu Pass 1 chính** trên laptop 4 CPU logic cắm sạc AC là **`server_ms`** (`median < 35 ms`, `mean < 35 ms`, `p95 < 45 ms`) trên các khung hình người thật đi hết full-path (`quality_accepted_frames > 0`, `UV-A1`). Chỉ số **`capture_to_paint_proxy_ms`** phía trình duyệt (gồm thời gian chờ lập lịch và 2 callback `requestAnimationFrame`) **chỉ báo cáo minh bạch kèm theo**.
  - Cấu hình sản xuất giữ cố định **`MediaPipe Pose Landmarker Full`**. Theo đúng file khóa [splits/gate_b_comparison.json](file:///c:/Users/TanPhat/Documents/AI_E/PoseBalance/splits/gate_b_comparison.json) trên **lát cắt `Gate B` offline 4 video `REHAB24-6` (`clean_camera17`, `transposed_camera18`, `extra_person_camera17`, `lights_off_camera17`; `max_side=640`, Pass 1 `num_poses=1`, `4 × 60 = 240` frame đo sau `5` warmup/lát)**: trường `runs.mediapipe_full_max640_p1.aggregate` đạt **`mean_ms = 20.716`**, **`median_ms = 20.032`**, **`p95_ms = 28.347`** (`48.271 FPS`, `rms_jitter_raw = 0.001796`, `rms_jitter_filtered = 0.000705`), còn trường `runs.mediapipe_lite_max640_p1.aggregate` đạt **`mean_ms = 16.720`**, **`median_ms = 15.178`**, **`p95_ms = 23.709`** (`59.809 FPS`, `rms_jitter_raw = 0.002458`, `rms_jitter_filtered = 0.000779`). Vì bộ trích đặc trưng `PAV` Chặng 1 và bộ hiệu chỉnh góc `FT-1` Chặng 3 được khớp trên mốc tọa độ của `Full`, nhóm chỉ kích hoạt lượt đo đối chứng quan sát `Full` vs `Lite` nếu `server_ms` người thật trên AC vượt `35 / 45 ms`, và không tự ý đổi cấu hình mặc định.
  - Quản trị công cụ đo và kiểm toán tuân thủ thống nhất đủ 14 mã cố định: `UV-A1` (latency webcam thật), `UV-A2` (RAM qua `monitor_branch5c_ram.py --output-json`), `UV-A3` (loa tiếng Việt/bíp), `UV-A4` (Bước 1–5 + PDF không `%`), `UV-A5` (đếm rep `Squats` và `Arm V-W`), `UV-B1` (UI Edge X-quang `FT-3`), `UV-B2` (rút sạc chạy pin `OUT OF SCOPE`), `UV-B3` (giấy phép thương mại/dữ liệu), `UV-C1` (`n = 3` khám phá vs `20–30` deferred), `UV-C2` (Cloud/điện thoại thật/`Gate D`), `UV-D1` (subject-disjointness `Scoliosis1K`), `UV-D2` (prevalence/tổng quát hóa ngoài tập hiện có), `UV-D3` (xác nhận độc lập `cobb_solver_v2`), và `UV-D4` (lâm sàng/`Phase 8-IRB`).

### 2026-12-21 · Medical Atlas Studio m7 · visual review

Medical Atlas m7 supersedes the previous live skinning path. CPU tooling in scripts/atlas_form.py, atlas_pose.py and render_medical_atlas.py poses lofted surfaces and fibre bundles, tests triangle depth and bakes light, mat, support and contact shadows. scripts/atlas_regions.py derives the 27 branch plates from the credited Écorché mesh. See web/static/assets/atlas/credits.txt. Regions 9 and 26 are locators and 14 uses the available unilateral structures. The 68 illustrated dots are schematic.

web/static/museum.js uses native muted VP9 video with WebP stills, discrete exercise angles, a whole-body turntable, scrubbing and half speed. No atlas WebGL worker starts. Visibility, modal and workspace transitions unload video. scripts/atlas_seated.py builds two separate seated views. coach-mirror.js combines the baked silhouette and Canvas 2D anatomical drawing. The guide hands the decoded illustration to the call and releases the inactive canvas. Paced redraws target at most 30 Hz independently of the 4–2–6 clock. No change to webcam overlays or model inference.

### 2026-12-21 · Stage 1 CV Diagnostic Tooling & Patch Note (`CHẾ ĐOÁN`)

- Added `scripts/diagnose_cv_epochs_tab1_tab3.py`, `tests/test_cv_epoch_diagnostics.py`, and self-contained private Kaggle T4 notebook `notebooks/09_cv_epoch_diagnostics_tab1_tab3_gpu.ipynb` (embedded `33`-file bundle, SHA-256 `caad43e80879bc69e7706199e72f6383d779ea077fedf90ebc28c7733a7b7b8b`, zero edits to `models/*.onnx`, the `6` Phase 4 locked files, or `web/static/*`).
- Enforces RNG-isolated full-epoch evaluation (`preserve_rng_state()`), full-epoch mean losses only (never last-batch MSE), zero `SD_fold / SD_seed` ratios, and `Nested-ES -> Retrain-100%` (`E*` selected on group/subject-disjoint `80/20` inner split, then fresh `Fixed(E*)` retrain on `100% fold_train` before scoring `fold_eval_val`).
- Post-run patch (`0-GPU` verified): `_tab3_eval_clean_split` now reconstructs calibrated angles on `rec["pixel"]` when available (matching `prepare_recording` targets), and `audit_nb4_loso_participant_bootstrap` reads `sources.gate_b.candidates.residual_mlp.loso`. Verified on the `18` archived `ft1_aspect_inner` checkpoints (`mean_job_val_eval_mse_deg2 = 501.5378`, `MF1_ft1 = 0.5432`, `MF1_parent = 0.5316`). Runtime deployment topology and ONNX artifacts are unchanged.

### Ranh giới giữa nghiên cứu và runtime

- Registry tiếp tục ràng buộc SHA-256 theo `models/models_manifest.json`. A2 E12 dùng `tab1_gait_a2_p8_v1.onnx`, T=1.0, ngưỡng Positive-vs-Rest 0.7740661849134934. Không nạp logits, nhiệt độ Option B hay ngưỡng từ ứng viên v2 vào runtime.
- Tab 2 giữ HRNet-W18 FP32 và tính Cobb qua 68 mốc. Tab 3 giữ FT-1 E12. Không thay graph, guardrail, cấu hình fallback hoặc hợp đồng WebSocket.
- Trong đánh giá offline, `scripts/diagnose_cv_epochs_tab1_tab3.py:947` dùng `rec["raw"]` nếu `pixel` thiếu hoặc null. Trường `angle_base` mô tả đường ưu tiên. Số lần fallback thực tế UNVERIFIED. Đề xuất kiểm đếm theo fit trong đợt kỹ thuật sau. [Bằng chứng CV và quyết định triển khai](EXPERIMENTS_AND_METRICS.md#đóng-nghiên-cứu-cv-và-giữ-nguyên-triển-khai).

**Phase 6 · Core Stability v4** — `#training/core` uses seven M9.3 MP4 loops for five demonstrations (two Side Plank sides and floor/elevated plank), static WebP previews and a separate full sequence. Pages includes these eight MP4s only. Check playback, reduced motion and seeking after build. Default floor plank has a straight shoulder–hip–ankle axis inclined 8.59° in profile. The separate raised-foot illustration is horizontal (0°). These are rig measurements only. Clinical accuracy and target laptop performance remain UNVERIFIED.

### Cập nhật kiểm toán CV và quyết định giữ triển khai

- Tab 1 giữ A2 TEST 0.8340 theo hồ sơ cũ. LR hằng có dấu hiệu mất ổn định tối ưu, 100 epoch có dấu hiệu overfit. D-T1-07 ổn định qua chia lại CV nội bộ (3 split), chưa xác nhận độc lập và chưa thay model. Điểm cuối được chọn sau khi xem split 42.
- Trên hai split 42 và 2026, AUROC trung bình C0 → C3 tăng 0.8535 → 0.9053. A2 vẫn tốt hơn C3 về ECE và recall Neutral, trong khi C3 tốt hơn về NLL. Đối chứng chỉ hoán vị train cho AUROC 0.4577 và 0.4293, giá trị sau thấp hơn dải kỳ vọng, cả hai dưới mốc dừng 0.58. C0..C5 là phân tích hồi cứu. Chỉ đối chứng nhãn hoán vị train và kiểm T_OOF là tiền kiểm của vòng này theo `results/audit_bundle/prereg_stage3.json`. Điểm số là softmax P(lớp Positive) từ logit trung bình của 3 seed. Sens@Spec90 dùng ngưỡng theo OOF (oracle), không phải ngưỡng khóa từ VAL.
- Tab 2 giữ nguyên số epoch. Gate C đã so HRNet-W18 với RTMPose-s/m chính thức trên CV384. Không có bằng chứng cải thiện đáng kể khi tăng epoch với 1 seed. Kernel B dùng 10.47 T4-h compute so với dự toán 3.8 T4-h. Flip-TTA KHÁM PHÁ, CV-only, HOLD vì p95 ONNX CPU trên AC từ file đến Cobb là 1.151,99 ms, vượt 1.000 ms.
- Tab 3 HOLD. Sai số validation tăng sớm khi đổi góc máy c17 ↔ c18 trên 10 người, phù hợp với lệch miền. Chưa tách được tác động riêng của camera và người tập. Branch 5C OPEN, phiên AC người thật vẫn UNVERIFIED. CI ghép cặp theo người dùng 2.000 lượt bootstrap đã công bố. Mannequin và smoke test không được tính là bằng chứng trên người thật.

Gate B là đường webcam. Kết quả RTMPose với YOLOX-tiny không dùng để kết luận về X-quang.


### Tab 2 · Tách kiểm tra ảnh gốc khỏi mặt nạ PII

Ở lượt trước, 6 ảnh CV (index 6, 14, 15, 19, 21, 42) bị `BORDER_CLIPPED` trước ONNX do vùng che PII làm tăng tỷ lệ pixel bão hòa ở viền. API một lượt cũng gặp lỗi. WebApp kiểm chất lượng ảnh gốc trước khi che, giữ nguyên ngưỡng. Khi bật che PII, chỉ ảnh đã xử lý đi vào suy luận và bản xem trước.

Sau sửa, API một lượt qua TestClient và flip-TTA đều trả Cobb trên 40/40 ảnh CV. Đây là kiểm tra kỹ thuật trên ảnh phát triển, không đo độ chính xác. Flip-TTA KHÁM PHÁ vẫn HOLD. Phiên AC tuần tự từ file đến Cobb có mean 1.067,25 ms, median 982,84 ms và p95 1.474,36 ms trên 40 lượt sau 5 lượt làm nóng. Mẫu nhỏ, không so trực tiếp tốc độ với 34 lượt trước, không bao gồm HTTP. Branch 5C OPEN.

Nguồn cục bộ trong `results/branch5c/` gồm `quality_baseline.log`, `quality_after40.log` và `onnx_flip_ac_after.json` (rows, summary).

Dùng `src/tab2_xray/runtime.py::analyze_upload` cho WebApp và replay. Hàm cấp thấp trong notebook 07 giữ nguyên phiên bản đóng băng.

### Tab 2 · Cách ly kết quả giữa các lượt tải phim

Tab 2 chỉ gửi một yêu cầu phân tích tại một thời điểm. Giao diện kiểm tra phiên kết quả trước khi cập nhật từ ảnh, hồ sơ và Advisor. Payload Advisor bỏ ảnh xem trước và landmarks_norm. ProfileStore lưu QUALITY_REJECTED vào screening_runs nhưng không thay tab2_json. CHEST_INCOMPLETE vẫn cập nhật trạng thái chặn.

### Tab 2 · Phạm vi phim và chuyển hồ sơ

Hồ sơ, Advisor Tab 2 và PDF dùng extract_tab2_summary. Khi có forward_to_tab3, chỉ boolean true được phép truyền Cobb trên phim FULL_SPINE_OK. Trên web, fullSpineCobb áp dụng cùng điều kiện cho số đo JSON, applyXraySafety cập nhật trước Advisor. Phản hồi hồ sơ cũ bị bỏ qua theo profileRevision.

### Phase 5 · Quyền truy cập hồ sơ và PDF

POST /api/auth/guest cấp X-Session-Token (giá trị session_token trong JSON). Các API hồ sơ, PDF, ảnh, clip, phim và lưu hiệp yêu cầu header này. Thiếu hoặc sai phiên trả 401, profile_id khác phiên trả 403. Đăng ký có guest_profile_id kiểm tra chủ sở hữu khách trong cùng giao dịch cập nhật. WebSocket Tab 1 kiểm tra phiên lúc lưu. API hồ sơ và PDF trả private, no-store. PDF được đọc từ thư mục tạm riêng rồi dọn trước khi trả. Token vẫn lưu ở localStorage.

### Phase 5 · Điều hướng Astra và vùng chạm

web/static/app.js điều phối tablist dọc với kích hoạt thủ công và khôi phục tiêu điểm cho liên kết #training, #research sau khi đóng dialog. CSS đặt vùng chạm tối thiểu cao 44 px cho liên kết điều hướng, nút chuyển tab và liên kết nghiên cứu. Cache giao diện astra-nav1.


### Phase 5 · Hợp đồng Bảo mật P0 và API/WS

- `src/advisor/storage.py`: lưu `session_token` dạng `sha256:<hex>` kèm `session_expires_at` (env `POSEBALANCE_SESSION_TTL_HOURS`, mặc định `168`); tự nâng cấp lược đồ DB cũ qua `PRAGMA table_info` + `ALTER TABLE`; bổ sung `logout_session()` (xoay sang `revoked:<hex>`) và `delete_profile()` xóa giao dịch `screening_runs`, `workout_sets`, `spine_profiles`, `users`.
- `web/app.py`: thêm `POST /api/auth/logout`, `DELETE /api/profile`; gắn `Cache-Control: private, no-store` cho mọi endpoint auth/profile/PDF; bắt buộc `_resolve_profile` (`401`) trên `/api/tab1/rear-bend`, `/api/advisor/summarize`, `/api/advisor/qa`; giới hạn upload `413` (`10 MiB` ảnh Tab 1, `15 MiB` X-quang Tab 2, `25 MiB` clip Tab 1, `8 MiB` ảnh lưng 2D).
- `web/routes_ws.py`: `/ws/tab1/posture` và `/ws/tab3/coach` xác thực `session_token` ở `config` và kiểm tra thu hồi giữa phiên, trả `{"type": "error", "code": "AUTH_REQUIRED"}` khi thiếu/hết hạn/bị thu hồi; `/ws/tab3/coach` ghi đè `cobb_deg`, `cobb_uncertainty_deg`, `film_scope_status` từ `ProfileStore.get_profile_bundle()`.
- `web/static/app.js`: bổ sung `fetchWithTimeout`, `showInlineStatus`, `handleSessionExpired`, bỏ gửi `guest_profile_id` khi đã đăng nhập email, truyền `session_token` vào `syncTab3Config()`, truyền `authHeaders()` tới `rear-bend`/`advisor/summarize`/`advisor/qa`.

### Phase 5 · Pipeline Offline `rehab60v1` & Tích hợp Frontend (2026-12-23)

- Script offline lưu ngoài Git tại `exports/atlas_blender_archive/render_rehab60v1.py`, dùng lại `scripts/atlas_m93.py`, `scripts/atlas_pose.py`, `exports/atlas_blender_archive/atlas_m93_motion.py` và `exports/atlas_blender_archive/atlas_m94_studio.py` với `numba 0.68.1` + `imageio_ffmpeg 0.8.2` cục bộ (`.ruff_cache/m7/tools`).
- Base Mesh `GEO-body_male_realistic` (CC0, `human_base_meshes_bundle.blend`) được kiểm chứng bằng Blender 5.3.0 CLI: `(10582, 3)` đỉnh, SHA-256 prefix `38989292ed2dd123`.
- Đầu ra `web/static/assets/training/rehab60v1/`: 7 cặp `.mp4` (`1280×720`, `60 fps`, `libx264`, `yuv420p`, `-crf 18`, `+faststart`) + `.webp` (`quality=92`); tổng 7 MP4 là `1,889,513` byte (đã chuẩn hóa tư thế tay chống hông đối xứng cho `m4`/`m5` trong wrapper của `render_rehab60v1.py`, giữ nguyên `scripts/atlas_m93.py`).
- `web/static/museum.js`: bổ sung `rehabClips` (`1..6, 10`) và `rehabAsset()`, đặt `data-renderer="rehab60v1"`; `web/static/app.js`: trỏ `TAB3_EXERCISES` (`1..6`) sang `/assets/training/rehab60v1/*.mp4` (giữ nguyên `/assets/anatomy_loops/*.webm`); `scripts/build_gh_pages.py`: allow-list copy 7 file MP4 `rehab60v1` cạnh `core60v4`.

### Phase 5 · Pipeline Offline Core v5 & Mở rộng `core60v4/` (2026-12-24)

- Script offline lưu ngoài Git tại `exports/atlas_blender_archive/render_core60v5.py`, kiểm chứng cứng `assert np.array_equal(rest, g.raw["v"][:, [0, 2, 1]] * [1, 1, -1])` (SHA-256 prefix `38989292ed2dd123`), DQS `g.weights`, `hinge()` cứng (`max_bone_err ≤ 4.44e-16`), `min_y = 0.0000`, nền `#e8eceb`, mã hóa `1280×720 · 60 fps · libx264 · yuv420p · -crf 18 · +faststart` kèm `.webp` (`quality=92`).
- Sửa 5 clip tại `web/static/assets/training/core60v4/`: `03b-side-plank` đảo chiều tam giác `RF[:, [0, 2, 1]]` kèm camera `yaw = -30°` đối xứng 1:1 với `03a-side-plank` (khuỷu trụ `x=0.425`, gối trụ cố định `y=0.048`, cổ tay trên mượt); `04-bridge` và `07-pelvic-tilt` đảo pole khuỷu tay `-Y + 0.22*s*X` hạ phẳng toàn bộ cánh tay/khuỷu xuống thảm; `05-plank` và `plank-level` thêm nhịp thở lồng ngực giữ tĩnh isometric (bục kê chân vát cạnh + bóng tiếp xúc mũi chân trên mặt trên). Thêm 3 clip mới: `06-cat-cow` (`B_neut=1.40` cho tay thẳng mềm `159°–174°`, xoay vùng chậu `B_pelv` thật, làm rõ dải cơ cạnh sống ở pha Bò, `WEIGHTS_TIGHT_WRIST`), `07-pelvic-tilt` (khóa `_bridge_frame(0.0)`, cuộn chậu tại chỗ quanh xương cùng + hạ phẳng thắt lưng), `08-childs-pose` (`foot_rot()` hai trục đặt mu bàn chân phẳng trên sàn, mở rộng tay ôm đầu, `elbow=0.0025`, `palm=0.0000`, `knee=0.0099`, góc quay `82°/6°`). Bổ sung `WEIGHTS_CRISP_ARM` (bản lề khuỷu chuẩn hóa `0.044`), `accent_elbows()` tạo gồ mỏm khuỷu chuẩn hóa (`0.0050→0.0082`) đúng hướng phân giác/`R_upper@-Z`, và rig `5` ngón MCP/CMC (`_build_finger_rig()` + `_vertex_normals()` trong `refine_hands()`: sửa dấu gập `+b` xuống thảm `5.2°`/`-9.5°` gỡ móc PIP, hạ vòm lòng bàn tay chuẩn hóa `0.013`, bù độ đầy đặn mô mềm dọc pháp tuyến hướng ra ngoài `0.0023→0.0029` cho ngón và `0.0032` cho mu/lòng bàn tay kèm `BASE_RF`, khâu mượt `0.22` tại cổ tay, không sửa `rest`).
- `web/static/museum.js`: nối `coreClips` (`13, 14, 15`) và `catalog` tiếng Việt; `web/static/app.js`: cập nhật `groups.core = [14, 13, 7, 8, 9, 11, 12, 15]` và cache-buster `museum.js?v=core60v5`; `web/static/index.html`: `app.js?v=astra-hud21`; `scripts/build_gh_pages.py` và `tests/test_web_api.py`: mở rộng allow-list lên `10` clip cá lẻ (`+ PoseBalance-Core-v4.mp4`).

### Phase 5 · Pipeline Offline `gym60v1` & Tạ đơn 3D chung Z-Buffer (2026-12-24)

- Script offline lưu ngoài Git tại `exports/atlas_blender_archive/render_gym60v1.py`, kiểm chứng cứng `assert np.array_equal(rest, g.raw["v"][:, [0, 2, 1]] * [1, 1, -1])` (SHA-256 prefix `38989292ed2dd123`), kế thừa `WEIGHTS_CRISP_ARM`, `accent_elbows()`, `_build_finger_rig()` và `_vertex_normals(out, BASE_RF)` kèm thêm 2 chế độ bàn tay `"grip"` (khóa cứng MCP `62°` / PIP `74°` / DIP `48°` + ngón cái đối diện) và `"goblet"` (`28°` / `30°` / `16°`), cùng `standing_foot_rot()` / `pitched_foot_rot()` giữ phẳng hoàn toàn lòng bàn chân đứng (`heel_y=0.0000`, `toe_y=0.0029`) và khớp cao độ hai bàn chân ở `07a/07b-dumbbell-lunge`.
- Lưới tạ đơn lục giác `5 kg` (`_make_hex_dumbbell()`: `268` đỉnh, `256` tam giác, thể tích có dấu `0.001154`) mở rộng ngay trong bộ raster nội bộ `_build_gym_raster()` (không chỉnh `atlas_m9.py`) với `uint8` `cloth` (`0` da sứ lì, `1` quần đen, `2` đầu tạ lục giác xám than lì vát cạnh tách pháp tuyến, `3` thanh cầm thép mờ) ghép chung mảng z-buffer với cơ thể để ngón tay che khuất thanh cầm đúng chiều sâu.
- `web/static/museum.js`: thêm `gymClips` (`16..22`, riêng `22` đối xứng gương `07a`/`07b-dumbbell-lunge`), `gymAsset()`, `data-renderer="gym60v1"` và mục từ `catalog` tiếng Việt; `web/static/app.js`: `groups.gym = [16, 17, 18, 19, 20, 21, 22]`, cập nhật `lessons.gym` và `museum.js?v=gym60v1`; `web/static/index.html`: `app.js?v=astra-gym1`; `scripts/build_gh_pages.py` và `tests/test_web_api.py`: allow-list và kiểm thử toàn vẹn `8` clip `gym60v1`.

### Phase 5 · Pipeline `breath60v1` & Tối ưu `coach-mirror.js` (2026-12-24)

- Script offline lưu ngoài Git tại `exports/atlas_blender_archive/render_breath60v1.py`, kiểm chứng cứng `assert np.array_equal(rest, g.raw["v"][:, [0, 2, 1]] * [1, 1, -1])` (SHA-256 prefix `38989292ed2dd123`), bắt đầu từ tư thế ngồi `g.rig(12, 0)`, áp biên độ nhịp thở `4–2–6` (`720` frame / `12 s`) chỉ trên vùng bụng trước và sườn dưới (xoay cung sườn đối xứng + nở ngang + bù lưng dưới, khóa cứng vai không nhún), xuất `1280×720 · 60 fps · libx264 · yuv420p · -crf 18 · +faststart` + `.webp`.
- `web/static/index.html` & `web/static/app.js`: chuyển `#breathGuide` sang `<video id="breathVideo">` giải mã phần cứng (nút `Chính diện`/`Nhìn nghiêng` đổi `src`/`poster`, đồng bộ `#breathScrub`, `0.5×`, `reduced-motion`), ngừng chạy canvas 2D trên tab `Thở`, bump `styles.css?v=20261224_breath60v1` và `app.js?v=astra-breath60v1`.
- `web/static/coach-mirror.js`: xóa sạch `drawThorax()`, `bronchialPaths()`, `vertebrae()`, `lateral()` và mặt nạ `source-atop`; giữ cố định cache `5` ảnh WebP của góc nhìn đang mở, pre-render thảm ngồi offscreen (`matCache`), phủ đúng `1` `radialGradient` ấm nhẹ trên nền `#e8eceb` (`#breathingRoom .coach-pane`), giữ nguyên API `shoulderTilt`/`createMirror`.
- `scripts/build_gh_pages.py` & `tests/test_web_api.py`: allow-list `2` clip `breath60v1` và kiểm thử khẳng định `drawThorax`/`bronchialPaths` không còn trong `coach-mirror.js`.

### Phase 5 · Helper Thảm tập 3D `studio_mat.py` & Batch 1 (`6` clip, 2026-12-24)

- Bổ sung module offline dùng chung ngoài Git `exports/atlas_blender_archive/studio_mat.py`: sinh lưới **thảm tập 3D bo góc vát cạnh** (`make_studio_mat()`, mặt trên `y = 0.0000`, đáy `y = -0.016`, tách pháp tuyến mặt phẳng/vát cạnh, kiểm tra thể tích có dấu dương), **bục kiến trúc 3D vát cạnh** (`make_studio_plinth()`, dùng cho `03-elevated-pushup` cao `0.52`), raster đa vật liệu dùng chung (`build_studio_raster()` với ID `4` mặt thảm xám xô lì, `5` viền thảm tối, `6` mặt bục, `7` thân bục), bóng đổ tiếp xúc (`apply_contact_shadow()`) và tăng tương phản cục bộ chỉ trong vùng da (`refine_skin_detail()`).
- `render_rehab60v1.py` (`m=1..4`): thay skinning trực tiếp bằng `dqs_skin_rehab()` kèm `WEIGHTS_REHAB_ARM` (ràng buộc đơn điệu `shoulder >= elbow >= wrist`, cho ống tay trên xoay cứng theo khớp vai), `accent_elbows()`, `refine_hands()` `5` ngón, bộ giải đóng `_solve_elevated_pushup_constants()` (`height_y = 0.52`, cẳng tay `90.00°`, tay trên `45.00°`) và `pose_leg_abduction()` (`64.80°`, `excursion((2*t)%1)`).
- `render_gym60v1.py` (`01-pushup`): tích hợp `PUSHUP_MAT` (`width_x = 1.00`, `length_z = 2.08`) và bộ giải đóng `_solve_floor_pushup_constants()` (`6.5° → 14.0°`, `90.00°` / `45.00°`, `ank_y = 0.189`).
- `render_core60v5.py` (`08-childs-pose`): tích hợp `CHILDS_POSE_MAT` (`width_x = 0.86`, `length_z = 2.08`, `cz = 0.095`), `WEIGHTS_CHILD_ARM`, chỉ giữ `g.blur(out, 1)` cục bộ ở nếp bẹn/hông, thu gọn highlight hai dải cơ dựng sống–cơ xô dưới, áp `refine_skin_detail(0.24, 0.48)` và lọc làm mịn cuối `sigma = 0.35`. Không sửa `scripts/atlas_m93.py`, `atlas_m9.py`, `.onnx` hay khóa Phase 4.

### Phase 5 · Batch 2 Cache Thảm tĩnh & Đồng bộ `27/27` clip (2026-12-24)

- `studio_mat.py`: bổ sung `_MAT_LAYER_CACHE` và `_PLINTH_LAYER_CACHE` khóa bit-exact theo `(w, h, n, bg0, pts, rot_cam)` (tối đa `6` / `4` mục), loại bỏ việc raster lại mặt thảm và bục tĩnh ở các frame `1..N-1` trong từng clip.
- `render_rehab60v1.py` (`m=5, 6, 10`): thêm `pose_leg_lunge()`, `pose_squat()`, `pose_wall_slide()` (giữ bóng tường nhẹ trên nền thảm 3D) qua `dqs_skin_rehab()`.
- `render_gym60v1.py` (`02..07b`): cập nhật `_build_arm_weights()` sang công thức đơn điệu `shoulder >= elbow >= wrist`, bổ sung `GYM_MATS` cho cả `8` clip (đối xứng 1:1 cho `07a`/`07b-dumbbell-lunge`, pitch `6.0°–6.5°`).
- `render_core60v5.py` (`01..07`, `plank-level`): thêm `01-dead-bug` / `02-bird-dog` từ `g.rig(7/8, t)` (`pad_x = 0.78`), `CORE_MATS` đo sát biên từng bài (đối xứng 1:1 cho `03a`/`03b-side-plank`), và thay `_draw_slate_plinth` ở `plank-level` bằng bục 3D vát cạnh `make_studio_plinth(0.58, 0.40, 0.2067, cz=-0.72)`.
- `render_breath60v1.py`: tích hợp `BREATH_MAT` (`1.28 × 0.88`, `cz = 0.145`, pitch `7.0°`) qua `build_studio_raster()`. Không sửa `scripts/atlas_m93.py`, `atlas_m9.py`, `.onnx` hay khóa Phase 4.

### Phase 5 · Hướng A Pipeline Bóng AO Elip, Khóa Khuỷu 2 Trục & `breath60v1` v2 (2026-12-25)

- `studio_mat.py`: `render_mat_backdrop()` trả về cặp `(out, mat_top_mask)` (chỉ giữ mặt phẳng `y > -0.0005` bên trong viền vát); `apply_contact_shadow()` chuyển sang bản đồ AO elip **`1/2-res float32`** 2 tầng Gaussian theo độ cao (`cv2.MORPH_ELLIPSE`, `np.maximum.at`) bị cắt chặt bởi `clip_mask`; bổ sung `solve_arm_rotations()` khóa bản lề khuỷu 2 trục và kẹp xoắn xương cánh tay trên ở `±24° × alpha`.
- `render_rehab60v1.py`, `render_gym60v1.py`, `render_core60v5.py`: nối `solve_arm_rotations()` vào chuỗi tay của mọi clip, truyền `clip_mask = mat_top_mask` vào `apply_contact_shadow()`, bật thống nhất `refine_skin_detail(layer, 0.22, 0.45)` (`08-childs-pose`: `0.24, 0.48`) + `sigma = 0.35`. Riêng `01-dead-bug` và `02-bird-dog` chuyển từ `g.rig` sang `dqs_skin()` với `WEIGHTS_CRISP_ARM`, `accent_elbows()` và bàn tay 5 ngón `refine_hands()`.
- `render_breath60v1.py`: dựng lại `Sukhasana` gọn (`BREATH_MAT` `1.08 × 0.88`, `cz = 0.09`, `x = [-0.346, 0.345]`), lòng bàn tay đặt lên đầu gối (`W_y = 0.146 + 0.007 * air`), khâu kín nước 20 đỉnh viền mí chung mỗi mắt (`EYE_RIM_L/R` nối `HEAD_SKIN` region `17` với `EYE_BALLS` regions `2/3`, đẩy sâu `EYE_INTERIOR` `-0.0120` theo `Z`, làm mượt riêng từng bên mắt), thêm biến dạng `NOSE_ALAE_MASK`, `LOWER_LIP_MASK`, `JAW_MASK`, `BROW_MASK`, nâng nhẹ cổ `[0, 1.445, 0.005]`, `refine_skin_detail(0.22, 0.44)`, `sigma = 0.35` và làm dịu `power = 0.06 + 0.30 * air`. Không sửa `scripts/atlas_m93.py`, `atlas_m9.py`, `.onnx` hay khóa Phase 4.

### Phase 5 · Pipeline Sửa gốc 4 lỗi (`studio_mat.py`, `core60v5`, `rehab60v1`, `gym60v1`, 2026-12-25)

- `studio_mat.py`: nâng `apply_contact_shadow()` lên 3 lớp nhân tính (`core` `dy/0.018` `0.46`, `cast` lệch `(+3,+2)*res_s` `dy/0.110` `0.24`, `amb` `dy/0.260` `0.12`, trần `0.56`, `1/2-res float32`, `cv2.MORPH_ELLIPSE`, cắt bởi `clip_mask`); thêm `sculpt_glute_volume()` (6 pass làm mượt Laplacian + vòm mông hai bên `amp = 0.032` + `mid_fill = 0.45` + 2 pass hoàn thiện + `supine_floor_y` đệm mông nằm ngửa) gắn vào `dqs_skin()`, `dqs_skin_rehab()` và `dqs_skin_tr()`.
- `render_core60v5.py`: thêm `pose_bird_dog(t)` bám sàn (`B = rot_axis(X, 1.46)`, `K_sup[1] = 0.022`, `A_sup[1] = 0.036`, `W_sup[1] = 0.048`, mu bàn chân úp phẳng `foot_rot(s, -Z, Y)`), hạ `pose_childs_pose(t)` (`K_y = 0.024`, `A_y = 0.028`, `W_y = 0.046`), truyền `supine_floor_y = 0.0` và hạ chẩm nhẹ cho `01-dead-bug`.
- `render_rehab60v1.py` & `render_gym60v1.py`: khóa assertion cứng cho `fa_deg <= 1.0°`, `44° <= hu_deg <= 46°`, `85° <= el_int_deg <= 95°` (`ELEV_ANG_BOT_DEG = 29.4°`, `ang_bot = 3.8°`, `palm_y = 0.026`, `ank_y = 0.187`). Không sửa `scripts/atlas_m93.py`, `atlas_m9.py`, `.onnx` hay khóa Phase 4.

### Phase 5 · Hướng A3 `frame_memo_key`, `blend_trapezius_deltoid` & `pose_side_plank` (2026-12-25)

- `studio_mat.py`: bổ sung `frame_memo_key()` (`blake2b` `8 B` trên `np.round(verts[::64], 4)` + `power` + `extra`) thay thế toàn bộ khóa cache rút gọn dễ trùng trong `render_core60v5.py`, `render_rehab60v1.py` và `render_gym60v1.py`; bổ sung `blend_trapezius_deltoid()` (chỉnh dốc cơ thang trên xuống đường nối cổ–mỏm cùng vai khi nâng tay `> 28°` + `10` pass Laplacian cầu nối trong dải `y >= 1.295`, `|x| >= 0.066`, không chạm cột cổ hay hố nách).
- `render_core60v5.py` (`pose_side_plank`): bỏ chúi ngón tay `-0.14 * Y` sang phẳng `Z - 0.01 * Y`, cân lại `anchor y = 0.036`, `knee y = 0.030`, `A_off = +0.002`. Không sửa `scripts/atlas_m93.py`, `atlas_m9.py`, `.onnx` hay khóa Phase 4.

### Phase 5 · Helper `seat_floor_contacts()` Cân Mặt Phẳng Sàn Đa Điểm (2026-12-25)

- `studio_mat.py`: thêm `seat_floor_contacts(verts, zones, *, rigid_pair=None, cushion_masks=None, max_tilt_rad=0.09, cushion_h=0.008)` gồm 4 bước (xoay cứng Rodrigues cân 2 điểm tựa chính → hạ mượt từng vùng tựa phụ theo falloff dọc chi/thân → nén đệm mô mềm phẳng tại `[0, cushion_h]` → kẹp `y >= 0.0`).
- `render_core60v5.py`: định nghĩa mặt nạ vùng chạm/falloff `_FC_*` / `_BW_*` và nối vào `01-dead-bug`, `02-bird-dog`, `03a/03b-side-plank`, `04-bridge`, `05-plank` (`elevated=False`), `06-cat-cow`, `07-pelvic-tilt` (giữ nguyên `plank-level` ở `0.2067`). Không sửa `scripts/atlas_m93.py`, `atlas_m9.py`, `.onnx` hay khóa Phase 4.

- Tinh chỉnh `pose_cat_cow` (thu hẹp `pelv_w` sang `(~arm) & (~leg)` + `3` pass fairing nếp gập hông trước) và `_make_plank_targets` (tay phẳng `Z - 0.005 * Y`, `W = E + FORE * unit(Z - 0.032 * Y)`, cập nhật `PLANK_PLINTH_H = 0.1950`).

### Phase 5 · Hướng A4 `blend_trapezius_deltoid()` Hai Chiều & `WEIGHTS_ELEV_ARM` (2026-12-25)

- `studio_mat.py` (`blend_trapezius_deltoid(..., *, sh_shifts=None)`): thêm thang nâng xương đòn bổ trợ `W_sh` (`|x| ∈ [0.064, 0.180]`), đo thực tế `neck_ref_y` & `delt_top_y` theo `posed x`, nâng đáy hõm AC hai chiều (`dh_up * 0.88`, `dh_dn * 0.35`, nhả kẹp ngang `out_push * 0.012`), dải kích hoạt `elev = (elev_deg - 23) / 55`, giữ `oh_keep = 0.55 + 0.45 * oh_fade` cho `> 105°` và giảm blur xuống `4` pass (`0.38`) hoặc `6` pass (`0.45`) khi quá đầu.
- `render_rehab60v1.py` (`dqs_skin_rehab`, `pose_arm_drill`, `pose_wall_slide`) & `render_gym60v1.py` (`dqs_skin_tr`, `pose_overhead_press`, `pose_lateral_raise`): thêm `scapula_rhythm: bool = False` (nâng root vai `+0.014` lên / `-0.004` vào theo đơn vị chuẩn hóa mesh khi `elev_deg > 28°`, truyền `sh_shifts` vào `blend_trapezius_deltoid`) và bộ trọng số riêng `WEIGHTS_ELEV_ARM` (`ramp((a - 0.140) / 0.060)` / `ramp((1.225 - y) / 0.050)` + `2` pass blur cột `[0, 1, 7]` ở `y > 1.230`). Không đụng `22` clip còn lại, `scripts/atlas_m93.py`, `atlas_m9.py`, `.onnx` hay khóa Phase 4.

### Phase 5 · Kiến trúc Design Pattern & Bản đồ Port Fragma-UI cho Portal (`hud19` Spec, 2026-12-25)

- **Nguyên nhân gốc đã kiểm chứng trên mã nguồn từ 7 ảnh phản hồi:**
  - **Hình 3 (`topHUD` kẹt nền trắng trên `#discovery`):** `web/static/styles.css:3417` khai báo `.topbar.past-hero { background: linear-gradient(#f8fcf6 35%, #f8fcf6ee 85%, transparent); }`, ghi đè ý định HUD trong suốt/thích ứng trong `web/static/app.js:4310`.
  - **Hình 1–2 (`#discovery` bị cắt mép ngang cứng trên/dưới):** `discovery_start_editorial.webp` chưa có CSS `mask-image` chuyển alpha theo phương dọc nên trông như dán ảnh rời lên nền kem.
  - **Hình 4–7 (tràn `100svh` & rối thị giác):** đệm trên/dưới lớn kết hợp mô hình đốt sống trôi nổi và các thẻ đánh số `01/02/03` làm tràn khung `100svh` (cắt mất thẻ thứ 3 và chia đôi câu hỏi đáp).
- **5 Design Pattern đối chiếu từ `tools/fragma-ui/src/pieces/` (MIT, port sang vanilla HTML/CSS/JS — 0 React/bundler):**
  1. `LucentHeader` / `AlpineHeader` → `topHUD` thích ứng theo thuộc tính `data-hud-surface` (`cream`, `terracotta-cream`, `mist`, `forest-dark`) điều khiển qua CSS custom properties + `IntersectionObserver`.
  2. `ArchiveLens` / `TideLens` → khung phân luồng vấn đề `#discovery` kết hợp mặt nạ hòa tan `mask-image: linear-gradient(to bottom, transparent 0%, #000 14%, #000 84%, transparent 100%)`.
  3. `FolioStack` + `DriftTabs` → bộ chuyển `Bài viết / Tin nghiên cứu` gọn 1 hàng trong `100svh` với thanh trượt lò xo `--fg-curve-spring` và tab icon-first.
  4. `PaperIndex` + `HarborSheet` → accordion `3` câu hỏi gọn + checklist icon đi khám nằm trọn `100svh`; kho câu hỏi đầy đủ mở bằng spring sheet (`Escape` đóng & trả focus).
  5. `CommandDeck` / `LiquidDock` → cổng sàng lọc `3` công cụ **không đánh số** (Tab 1 / Tab 2 / Tab 3) với icon-first micro-copy và 1 dải icon tin cậy duy nhất.
- **Trạng thái (`hud19b` Zero-Motion `IMPLEMENTED & VERIFIED`, 2026-12-25):** triển khai **Hướng B** trên `web/static/{index.html,styles.css,app.js}` (`?v=20261225_hud19b`, `?v=astra-hud19b`) tối ưu FPS tuyệt đối cho Portal: `scroll-snap-type: none`, gỡ toàn bộ `backdrop-filter: blur` và `transition` trên `.topbar`/`.quick-row` (dùng nền đặc `#f2e8e0`, `#0a1a1d`, `#f2f8f5`, `#fafcfb`), tắt toàn bộ animation vô hạn và `chapterArrive` trong `#portalView`, gỡ listener `pointermove` 3D tilt/spotlight, chuyển `initPortalHud()` sang `IntersectionObserver` trên `#portalView > [data-hud-surface]` (`rootMargin: -14% 0px -78% 0px`), giữ nguyên `mask-image` hòa tan ảnh, bố cục 3 cột `.guide-paths a` và `>=44×44 px`. Edge audit `HUD19_EDGE_AUDIT_OK`, `snapType=none`, `barBlur=none`, `discAnim=none`, `CONSOLE_ERRORS=0`.
- **Giải phẫu Trực quan `hud20` (`IMPLEMENTED & VERIFIED`, 2026-12-25):** trên `web/static/{index.html,museum.js,styles.css}` (`?v=20261225_hud20`, `?v=astra-hud20`), thêm `angleCues` trong `museum.js`, đánh dấu `dataset.kind="xray"` cho nút `68 mốc`, render `.atlas-row` (`CHỊU TẢI` / `CỘT SỐNG`), ẩn `#academySpine`, giữ nguyên DOM `.specimen/.orbit/.legend .pace` và chỉ áp dụng `backdrop-filter: blur(10px) saturate(1.22)` tĩnh lên duy nhất thẻ `.study-card` (không ảnh hưởng `topHUD barBlur=none` hay `scroll-snap=none`).
- **Tách Giải phẫu & Tự Kiểm Tra `hud21` (`IMPLEMENTED & VERIFIED`, 2026-12-25):** trong `museum.js` (`!training`), ẩn `.angles` và `.orbit` và khởi tạo `showRegion(0, true)`; trong `index.html` / `app.js` / `styles.css` (`?v=20261225_hud21`, `?v=astra-hud21`), thêm `initDemoDeckTabs()` điều khiển 2 tab `#demoTabTools` / `#demoTabPostures` trên `#secDemo`, hiển thị lưới `2×2` `.selfcheck-grid` (`front/back/side/bend.webp`) + CTA `data-launch-tab="tab1"`, nối `#btnAtlasToSelfCheck` nhảy thẳng sang `#demoTabPostures`. Phòng tập `#training` (`training=true`) không đổi.
