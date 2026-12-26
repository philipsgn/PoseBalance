# Agent Workflows & Adjusted 10-Week Execution Playbook — PoseBalance

**Phase 7d · HOLD_VERIFIED (2026-12-17)** — Keep B0 + FT-1. Private Kaggle run `phanphat/17-12-phase7d`, 18/18 inner fits, Tesla T4 ×1, 529.0 s notebook measurement (0.147 T4-h before packaging). At 34 ms, Ex4 c17→c18 MAE 6.222 → 6.361 (3/9 people improved, 0/3 cadences improved). Ex5 pooled MAE 10.704 → 9.019 (6/8 improved) but extras 12.67 → 18.33 per seed and matched specificity 0.4803 → 0.4758. No isolated export, outer scoring, refit or runtime change. Branch 5C OPEN, solo n = 1, clinical validity and Tab 1 subject-disjointness UNVERIFIED.

Downloaded `results/phase7d/kaggle_output_17_12/`. ZIP CRC and all 149 members match. Audit uses reference(), controls(), collect() on CPU. All 1,170 rows and every number match gate.json, SHA-256 after LF normalization `01c29c3216360bbcfc63db63381f09086fd02a14ba1129d4749952370a50f67e`. Keep `results/phase7d/audit_17_12/` private. Stop at HOLD.

**Phase 7c-2c · CPU DONE / HOLD B0** — Ex2 dwell and one-second win give identical matched FT-1 changes at all cadences. B0 → both form percentages 52.19 → 58.61 / 50.39 → 58.10 / 53.08 → 58.46 (native / 34 / 55 ms). FP 49 → 130 / 55 → 131 / 84 → 133, specificity 77.10 → 39.25 / 74.30 → 38.79 / 60.75 → 37.85. No event, IoU, C2/C3 or other exercise drift. No runtime edit. Phase 7d inner audit completed separately. Branch 5C OPEN, solo n = 1, subject generalization and clinical validity UNVERIFIED.

Run scripts/evaluate_tab3_phase7c2_ex2_decoupled_w.py and inspect results/2026-12-17/phase7c/ex2_decoupled_w_ablation.json. Verify pytest --basetemp=.pytest_cache/phase7c2, six locks, Node, Pages, docs, diff. See Master Phase Plan for proposed Direction B, private T4 ×1, max 18 inner fits and 3 GPU-hours. No cloud execution approved here.

**Phase 7c-2c · Locked CPU protocol** — Entry 5305fb1. scripts/evaluate_tab3_phase7c2_ex2_decoupled_w.py, local JSON, tests/test_ai_reliability.py, existing governance docs. No runtime edit before all gates. Replay all three streams and cadences. Only C1 may change on frozen Ex2 intervals. Dwell uses contiguous W minimum, win uses nearest sampled second (30/29/18 frames). Require invariant events, pairing and controls, improved matched FT-1 form and majority non-regression by person at each cadence. With no approved FP allowance, require specificity not to deteriorate for automatic promotion. Report FP and balanced accuracy separately. Require safety and abort regressions. If held, specify 7d only. Verify locks, pytest, Node, Pages, docs and diff check.

**Phase 7c verification scope** — Root discovery included downloaded repositories and dependency suites under results/ (193 collection errors). Configure pytest.ini with testpaths = tests for the 32 project modules. Verify with python -m pytest --basetemp=.pytest_cache/phase7c. No downloaded files removed.

**Phase 7c · CPU ablations DONE / HOLD B0** — 130 views, 2114 clean view-reps per cadence, 3 streams, 1-thread ORT. At 34 ms, FT-1 Ex5 MAE 5.944 → 4.111 with deepest knee (5/8 people improve), but extras 25 → 39. Ex2 W minimum improves matched form 50.39% → 58.38% without reducing MAE (2.958). Combined E7c-1b + E7c-2a improves pooled MAE 2.992 → 2.738 and matched form 54.33% → 56.01%, yet extras increase 212 → 233. No promotion. Deployment refit, subject generalization and clinical validity UNVERIFIED. Solo n = 1, Branch 5C OPEN.

Run scripts/evaluate_tab3_phase7c_fsm_ablation.py using local Sprint 0 and P0 results. Inspect results/2026-12-17/phase7c/fsm_ablation_130views.json. PM identifiers denote recordings. Leave-one-out summaries omit one participant without refitting. Check pytest --basetemp=.pytest_cache/phase7c, six locks, Node, Pages, docs and git diff --check.

**Phase 7c · Locked protocol** — Entry 84e38c7. CPU-only scripts/evaluate_tab3_phase7c_fsm_ablation.py, local phase7c JSON, tests/test_ai_reliability.py and governance sync. Frozen B0 versus Ex5 entry/deepest knee and Ex2 W minimum. Reuse clean mask, one-to-one IoU and filtered cadence indices. Rank Ex5 variants by equal-cadence FT-1 target MAE, then form. Combine by exercise for diagnosis. Require strict MAE reduction and majority of recorded people improving on at least two cadences, no form regression or extra increase at any cadence, unchanged other exercises and safety regressions before any integration. Verify six locks, pytest, Node, Pages, docs and diff.

**Phase 7b P0 · CPU attribution DONE, Phase 7 IN_PROGRESS** — At 34 ms (GT / MoCap / pixel / FT-1), Ex5 348 / 200 / 255 / 249, Ex4 420 / 378 / 326 / 354, Ex2 416 / 438 / 490 / 473. Replay of 130 views matches Sprint 0 FT-1 events at native, 34 and 55 ms. No retraining, threshold or runtime change. Solo n = 1, Branch 5C OPEN. Live and clinical validity remain UNVERIFIED.

Run scripts/diagnose_tab3_rep_causes.py after the 130-view benchmark. Inspect results/2026-12-17/phase7_sprint0/tab3_rep_root_cause_p0.json for three cadences, camera and participant breakdowns, signed margins and paired form. Use pytest --basetemp=.pytest_cache/phase7b_tmp, docs, Node, Pages, LF locks and diff checks.

**Phase 7b P0 · Protocol** — Entry e0fdced, prior 130-view report. Allowed: scripts/diagnose_tab3_rep_causes.py, tests/test_ai_reliability.py, local JSON and governance sync. No training or runtime changes. Identical filtered frame indices across MoCap, pixel and FT-1. Retain continuous state, clean-mask scoring and one-to-one temporal IoU matching. Compare matched form and fixed GT intervals. Exit requires prior FT-1 parity, 130 views, 6 locks, docs, Node, Pages, full pytest and diff check.

**Phase 7 · IN_PROGRESS (0-GPU diagnostics DONE; GPU finetunes pending)** — Local deployment replay, 130 views, 1-thread FT-1 edge. Native / 34 / 55 ms raw counts 2044 / 2045 / 2075 vs 2144 view-reps. After valid-mask filtering 2026 / 2027 / 2065. Clean GT 2114 (15 masked per camera), filtered MAE 3.000 / 2.992 / 2.731 reps per view. NB2 test NLL / ECE-15 / Macro-F1 at T=1: 0.9620 / 0.1598 / 0.5057. Keep raw. WebSocket Ex2 primary and fallback pass with mocked inference. Solo n = 1, Branch 5C OPEN. Live accuracy and participant independence UNVERIFIED.

Run scripts/audit_tab3_rep_ground_truth.py and scripts/analyze_tab1_calibration_v2.py with the project Python. Outputs under results/2026-12-17/phase7_sprint0/. Recheck pytest with --basetemp=.pytest_cache/phase7_tmp, six LF locks, verify_docs --stage all, Node UI and Pages build.

**Phase 7 · Sprint 0-GPU protocol** — Entry dac8aa5. Only scripts/audit_tab3_rep_ground_truth.py, scripts/analyze_tab1_calibration_v2.py, tests/test_ai_reliability.py, local results and synced governance docs. Replay native/34/55 ms, all and clean (exclude events assigned to masked segments by maximal temporal overlap, one-to-one positive IoU for form, no label matching). Fit temperature and positive diagonal scales + bias (mean NLL + 0.01 times squared distance to identity) on validation only. Report 10/15-bin reliability and selective risk. No promotion, retraining or runtime edits. Exit checks: 130 views, WS primary/fallback, 6 locks, pytest, Node, Pages, verify_docs and git diff --check.

**Phase 6–9 Execution Pointer (2026-12-17):** `Phase 0–5` are **`BASELINE LOCKED` at `0d8d278`**. Completed phase is **`Phase 6` (`EXIT_GATE_PASSED` — Video/GIF-First Academy & Core Mobility UX, Hybrid 2027)** per `docs/superpowers/plans/POSEBALANCE_MASTER_PHASE_PLAN.md` Section 7: run `.venv\Scripts\python.exe scripts/generate_academy_loops.py`, update `web/content_hub.py` + `web/static/{index.html,app.js,styles.css}` + `tests/test_web_api.py` (keeping all 6 Phase 4 FT-1 locks untouched and `< 300 KB` per new animated loop), build `.venv\Scripts\python.exe scripts/build_gh_pages.py --out _site`, verify Playwright (`375×812` & `1280×900`, zero 404, reduced-motion poster), `node --check web/static/app.js`, `node tests/test_tab1_scan_ui.cjs`, `.venv\Scripts\python.exe scripts/verify_docs.py --stage all` (`5/5`), `.venv\Scripts\python.exe -m pytest tests/ -q --basetemp=.pytest_cache/phase6_tmp`, and `git diff --check`. `Phases 8–9` remain `PLANNED / UNVERIFIED`.

**Phase 5 · Học viện** — Chỉ mở rộng cổng kiến thức và kiểm thử API. Kiểm tra nhịp 4–2–6, liên kết 6 bài, chạy pytest, Node, build Pages, verify_docs và kiểm 6 khóa FT-1 trước bàn giao. Phạm vi solo n = 1, Branch 5C OPEN.

**Phase 6 · Exit Gate PASS (2026-12-17)** — `breath_360.webm` 279,719 bytes (12 s, 4–2–6) and `posture_levels.webm` 177,996 bytes (6 s), both 12 fps. Reused 10 anatomy loops, verified 12 static posters. Local Playwright on FastAPI and Pages at 375×812 and 1280×900 passed playback, pause, resume, reset, 6/6 exercise links and reduced motion (12/12 posters), zero 404 or horizontal overflow. Pytest 238 passed, 0 failed, 9 skipped (Torch unavailable). FT-1 6/6 MATCH. Solo n = 1, Branch 5C OPEN. Phase 6 committed at dac8aa5.


Final acceptance verification workflow (2026-12-17, solo local testing `n = 1` — multi-volunteer pilot dropped by author scope decision): reproduce Gate C Tab 2 3-run latency checks via `.venv\Scripts\python.exe scripts/audit_laptop_replay.py xray --model models/tab2_xray_68lm.onnx --output results/2026-12-17/final_acceptance/tab2_gate_c_recheck_run{1,2,3}.json`, 130-view `FT-1` (`pad_mode="edge"`, `WebExerciseCoach`) cross-cadence replay via `.venv\Scripts\python.exe scripts/audit_tab3_ft1_cross_cadence.py`, static GitHub Pages bundle via `.venv\Scripts\python.exe scripts/build_gh_pages.py --out _site`, `6/6` Phase 4 lock check against `results/2026-12-14/ft1_aspect_inner/outer_checkpoint_fallback/locked_protocol.json`, `verify_docs.py --stage all`, Node UI checks, and full 32-suite `pytest tests/`. Keep `Branch 5C OPEN`, rear-bend clinical validity, `Scoliosis1K` participant mapping, and multi-volunteer repeatability marked `UNVERIFIED` / `OPEN`.

Direction 1+ research reproduction workflow (`0` GPU): run `.venv\Scripts\python.exe scripts/evaluate_tab2_risk_coverage.py` to regenerate all 5 uncertainty comparators and empirical dispersion coverage on the 97 AASCE holdout images (`results/2026-12-16/ai_reliability/tab2_risk_coverage_report.json`), and `.venv\Scripts\python.exe scripts/analyze_tab1_prior_shift.py` to reproduce the prior-shift and unsupervised `saerens_em_adapt` diagnostic table (`results/2026-12-16/ai_reliability/tab1_prior_shift_analysis.json`, preserving `splits/tab1_calibration_config.json` at `temperature = 1.0` under `HOLD_RAW_T1_DUE_TO_PRIOR_SHIFT`). Live WebApp `analyze_xray` defaults to `enable_tta_uncertainty=False` with one inference pass. Gate C `p95 <= 1,000 ms/image` applies to file-to-result timing. Standalone MC timing does not reaccept that path. At T=1.0, source-prior sensitivity gives Macro-F1 0.0960 (empirical validation prior), 0.1427 (uniform), and 0.3618 (mean validation probabilities), compared with raw 0.5057. Inverse-frequency cross-entropy is a plausible mechanism for a source-posterior mismatch. These runs do not establish causality. Verify all changes via `verify_docs.py --stage all`, `node --check web/static/app.js`, `node tests/test_tab1_scan_ui.cjs`, and the 11-suite `pytest` regression run (`tests/test_ai_reliability.py`).

Direction 1+ audit fixes follow the Master Phase Plan scope. Run synthetic TTA, covariance, EM and tie-aware tests even on a clean checkout. Skip report checks when local ignored JSON is absent. Keep Branch 5C OPEN and retain the frozen models and ExerciseCoach thresholds.

For the Phase 5 Tab 3 runtime separation, verify all six LF-normalized hashes in the Phase 4 outer lock before running `tests/test_tab3_ft1_deployment.py` and the full `tests/` suite. Keep model binaries and both lock manifests frozen. Run the Node and docs checks before accepting the refactor.

Direction 1 audit repairs are scoped to Tab 3 safety reset, per-socket fallback state and FT-1 loading; Tab 1 hash-bound promotion; and Tab 2 geometry overlay and tie-aware holdout metrics. Re-run the 97-image CPU audit, the targeted regression suite, browser script checks and all documentation stages. Preserve existing model and gate decisions.

Validate Direction 1 with the reliability regression suite, Node checks and verify_docs. Reproduce Tab 1 calibration with scripts/calibrate_tab1_temperature.py and retain temperature 1.0 for the current HOLD config. The deployable config uses model_sha256. Re-run scripts/evaluate_tab2_risk_coverage.py on the same 97 AASCE holdout to generate the tie-aware JSON. Review the confidence tie counts, expected AURC 5.2837° and bounds 5.2834°–5.2841° together. ExerciseCoach thresholds and the archived PM_008 cold-start protocol remain fixed.

Branch 5C freeze & closed-loop regression playbook (2026-12-16): latency optimization is stopped with `55 ms` pacing, `MediaPipe Full (3 threads)`, and `640 px` max input frozen (`Branch 5C OPEN` on unchanged `< 35 ms` / `p95 < 45 ms` Pass 1 gate). Preserve `ExerciseCoach` thresholds and `AngleCalibratorOnnx` untouched while covering the audited regressions without live webcam: run `node --check web/static/app.js`, `node tests/test_tab1_scan_ui.cjs`, `.venv\Scripts\python.exe -m pytest tests/test_tab3_c18_cadence_regression.py tests/test_product_regression.py` (`PM_008` `c18` cold-start ONNX transient audit in `results/2026-12-16/tab1_v2_live/squats_c18_rep29_audit.json` plus 5-flow Tab 1/2/3 regression), and `.venv\Scripts\python.exe scripts/verify_docs.py --stage all`. Local server Peak RSS with `MediaPipe Full 3-thread VIDEO` + all 3 production ONNX models + REST endpoints (`410.680 MB` working set / `576.523 MB` commit) is logged in `results/2026-12-16/tab1_v2_live/webapp_memory_probe.json`; browser renderer RAM, real rear-bend clinical accuracy, live Tab 3 cross-cadence repeatability, and `20–30` volunteer trials remain `UNVERIFIED`.

Branch 5C runs one bounded capture-phase comparison. At each cadence the existing timer selects an eligible fresh frame. The opt-in rAF arm admits it on the next animation callback and includes the entire delay in the existing latency metric. Three local Edge replay sessions compare both arms at 34 and 55 ms. Report actual cadence, admission delay, callback waits, and MediaPipe latency within the slowest end-to-end frames before deciding whether to retain the candidate.

Run `python -m scripts.serve_edge_replay` and open `http://127.0.0.1:8767/__replay?debug=1&jpeg=worker&fresh=1&abRaf=1&run=1` for the three-session capture-phase study. All six pairs increased end-to-end p95 with rAF admission. Keep this study available for reproduction and stop tuning capture phase against the same gate unless a separate bottleneck or requirement is identified.

Branch 5C build comparison pairs the existing renderer and RGB conversion with a batched overlay and reusable RGB buffer on the same stationary replay. Use eight blocks balanced across the four build and cadence combinations per Edge session. Compare first callback wait, second callback gap, browser update, MediaPipe preparation/inference and the original second-callback gate across three sessions.

Start `python -m scripts.serve_edge_replay` and open `http://127.0.0.1:8767/__replay?debug=1&jpeg=worker&fresh=1&abBuild=1&run=1` in Edge. The harness advances the order on each of three runs. Audit raw `edge_replay_build_[1-3].json` with `scripts/audit_edge_cadence.py` and the host CPU samples. Reject a run missing an armed block or a matching server-side buffer flag. The measured candidate remains opt-in after missing the gate.

Branch 5C follow-up without new participants uses a local Edge replay of existing REHAB24-6 frames. The scope is worker readiness and failure reasons, duplicate decoded frame avoidance, overlay DOM work, and the replay harness. Keep the Full three-thread model, 640 px cap, one in-flight frame, timing endpoint, FSM and gate criteria. Mark replay evidence separately from camera capture acceptance.

Run `python -m scripts.serve_edge_replay` and open `http://127.0.0.1:8767/__replay?debug=1&abCadence=1&jpeg=worker&fresh=1&run=1` in foreground Edge. The harness serves only local data, saves three eight-block standing reports and then replays the same Squats excerpt at each timer setting. The completed replay failed the latency gate and counted all five annotated Squats reps in both arms through the worker.

Branch 5C capture work profiles canvas draw, bitmap snapshot, JPEG worker encoding and message handoff. The candidate keeps one frame in flight with JPEG quality 0.78 and is enabled for matched Edge retests through `?debug=1&abCadence=1&jpeg=worker`. Apply the same worker setting to both cadence arms. Record fallback frames, host load, and real Squats rep counts before considering promotion.

The three worker sessions passed report validation and failed webcam latency acceptance. For a live Squats count, select Squats in the same Edge origin with `?debug=1&jpeg=worker&t3Cadence=55`, run the planned set and download `Tải số đo rep`. A separate `t3Cadence=34` run uses the same worker and vision configuration when a direct rep comparison is required.

Branch 5C follow-up scopes rear-bend rejection, side-view guidance, and a debug cadence comparison using identical camera negotiation and renderer settings. Exercise and posture acceptance thresholds stay fixed. Before phase closure, require three foreground Edge repetitions and Tab 3 rep/checkpoint comparison on the same exercise trace.

For the standing cadence comparison, open `/?debug=1&abCadence=1` in Edge and hold a full-body frontal view through the first step and all eight timed blocks. Save the complete cadence JSON before restarting the scan. A valid comparison has measurements in every block after warm-up. A JSON containing only pre-block frames is retained as unscored evidence. Evaluate the Tab 3 cadence independently because the 55 ms replay changed the squat rep count on c18.

Use `scripts/audit_edge_cadence.py` to validate saved Edge JSON, identify duplicate exports and summarize per-arm latency, capture spacing, inference, paint wait and observed CPU load. This command reads telemetry only and does not replace the live measurement.

All three saved Edge comparisons failed the existing latency gate in both arms. Preserve the three reports and the observed CPU and pose acceptance imbalance when interpreting the latency difference. Keep Tab 3 cadence-sensitive rep validation separate from the standing Tab 1 latency result.

Branch 5C independent audit scope covers the camera and timing paths, rear-bend algorithm, endpoint, UI and focused regression tests. Fix raw-photo handling and misleading labels without changing the frozen webcam gate or adding clinical assumptions. Keep the photo estimator an experimental image-plane output, and require adversarial acceptance criteria before relying on its numbers.

Before recording three Branch 5C Edge sessions, confirm that the loaded build and report metadata show the tested camera mode and actual cadence. Measure Tab 1 through the posture, stationary and walk/skip states and Tab 3 with the same scripted rep sequence for all repeats. Preserve capture-to-UI thresholds, report dropped/quality-rejected frames and missed checkpoints, and distinguish the renderer A/B from a pacing A/B. Keep experimental rear-bend measurements out of production acceptance until wrong-view rejection, background/occlusion masking and camera-level controls pass adversarial checks.

Branch 5C Direction A reduces laptop CPU contention while preserving MediaPipe Full at three threads, 1-frame-in-flight WebSockets, QualityGate, PostureScreeningFSM, and original Pass 1 `< 35 ms` / `p95 < 45 ms` targets. Reduce `acquireCameraStream()` ideal camera capture to `640×480` (`frameRate: { ideal: 20, max: 30 }`) and set Tab 1 and Tab 3 WebSocket capture pacing from `34 ms` to `55 ms`. Defer any Live Web End-to-End budget decision until three repeat Edge browser runs are measured and reviewed. Tab 1 optional Rear Forward Bend photo estimation uses rule-based OpenCV `src/tab1_gait/rear_bend_contour.py` (`POST /api/tab1/rear-bend`, `0` DL models) producing geometric 2D ridge tilt/ratio (`normalized_ratio_and_degrees_only`) verified on `0°/5°/10°/15°` synthetic fixtures; clinical Scoliometer / 3D surface topography / paired Cobb validation remains `UNVERIFIED` pending paired volunteer data.

Tab 1 Edge renderer A/B uses the debug-only `abRender=1` mode on port 8765. In a single foreground camera session, hold frontal posture while eight alternating-order blocks compare legacy and optimized rendering. Discard the warm-up at each block boundary and log machine CPU during the run. The same server, JPEG path, MediaPipe Full at three threads, 640 px edge and two-animation-frame proxy apply to both arms. Report pooled and per-block latency without treating the static comparison as a full scan.

Tab 1 Edge follow-up profiles MediaPipe preparation, inference and postprocessing, and the first and second animation-frame waits. Preserve the two-callback capture-to-UI proxy for the original gate. Compare repeated Edge sessions with the same Full model, three threads, 640 px edge and posture/quality settings. Scope rendering changes to Tab 1.

For future rear-bend validation, define the endpoint before collecting data. For trunk rotation use same-session scoliometer readings with a trained observer, anatomical level and side. For rib-prominence height use calibrated 3D surface topography or direct reference measurements. For vertebral curvature use clinician Cobb measurements from clinically indicated radiographs paired to the same participant. Use approved consent, de-identification, independent participant splits, and a prespecified error and repeatability analysis before declaring any automated endpoint verified.

Phase 5 Tab 1 hardware follow-up keeps the existing gate and extractor. Scope is per-stage timing and removal of redundant browser work, front/rear projected landmarks, an optional rear-bend observation image, speaker diagnostics, and the existing skip/PDF verification. Exit checks include Node syntax, focused guided scan tests, docs verification and separate evidence from real webcam sessions.

Use `http://127.0.0.1:8765/?debug=1`, complete the four posture steps, stand still in step 5, then skip and export the PDF. Record the voice or beep actually heard and open the timing disclosure after the run. Compare the full capture-to-UI distribution with 35/45 ms and examine per-stage p95 on the slow frames.

Debug timing can be downloaded during an incomplete scan for bottleneck diagnosis. Only a completed run with `SKIPPED_SPACE`, stationary frames and a verified PDF can close that functional check. Downloaded telemetry excludes webcam images and session credentials.

Inspect the timing summary first, then download the JSON for frame-level analysis. If Chrome blocks repeated downloads, preserve the open result until its file can be saved.

Tab 1 may pin the existing MediaPipe Full live runner to three CPU threads using the same runtime control already used by clip upload. Keep the existing model, pose count, stages and latency gate. Compare the baseline and candidate on identical replay frames, then measure the real browser path separately.

The paired three-versus-four-thread replay is saved alongside the webcam results. Compare it as pose-stage evidence, using the full Edge run for the webcam gate.

The three-thread full scan is available as a local completed JSON report. Preserve it as classified-gait evidence. Run a separate stationary-then-skip trial and inspect its exported PDF for the skipped-gait label and four retained posture results.

Use a non-square fixture to verify projected shoulder, hip, knee and ankle lines in the browser with both camera mirror settings. Inspect the current and maximum accepted gait-buffer counts in debug reports when a stationary trial stays in the collecting state.

The preliminary visual checklist opens on front-facing shoulder observation, then moves to rear-facing observation. Keep all existing questions and answer keys.

At step 5, explicitly start gait capture or skip directly. The live check of the stationary warning starts capture while the participant is already standing in view. The operator then skips while the participant remains still. These controls keep positioning movements out of an unarmed gait buffer.

Test the sample audio independently of camera permission. Record the browser-provided voice name, playback outcome and what the operator actually hears. The live stationary warning, skip, and PDF checks have an Edge result under `results/2026-12-16/tab1_v2_live/`. The operator confirmed hearing the Edge Vietnamese output.

The 2026-12-16 live Chrome walk runs (`chrome_full_three_threads.json`, `chrome_full_three_threads_repeat.json`) completed on port 8765, and the subsequent live Edge trial (`edge_stationary_skip.json`, `edge_stationary_skip.pdf`) verified stationary warning, explicit skip, Vietnamese voice output and PDF export. Keep the unmet latency gate separate from repeatability and clinical validation (`Branch 5C OPEN`).


Guided Scan v2 covers front standing, rear standing, side standing, side bend, and optional gait. Use a 3 s continuous stable hold, median/IQR from accepted frames, and a 1.75 s transition. Rear standing uses subject-anatomical lateral labels from the unmirrored frame; side bend stays at 90° camera view with 70–115° projected flexion. The webcam gait Motion Gate requires alternating leg motion and pelvis displacement before the frozen ST-GCN-lite can score. Skip stores posture metrics with explicit skipped gait status, with browser-local photo evidence and PDF support. Phase 5 entry is the existing guided scan. Scope is Tab 1 geometry/FSM/motion gate, WebSocket, browser summary, report persistence/PDF and focused tests. Exit requires Node syntax, Tab 1/Web/Advisor pytest and verify_docs for all stages. Run `node tests/test_tab1_scan_ui.cjs` for the skip-summary and PDF action.


Phase 5 Tab 1 webcam reliability scope covers the existing QualityGate, posture geometry/FSM, gait runtime boundary, Tab 1 WebSocket and browser view, and their regression tests. Entry is the existing four-step scan and frozen Gate A/B artifacts. Exit checks cover continuous framing and stillness, ordered transitions, frame-matched evidence, Vietnamese audio fallback, Node syntax, Tab 1/Web pytest and all docs stages.

For the webcam check, try clipped ankles, an off-center stance, motion during the three-second hold and the 1.75 s transition window. Check all four thumbnails and zoom against the annotated joints, then retake to clear the images. On Chrome/Edge verify audio both with and without a Vietnamese voice. Record webcam-to-UI timing and repeatability separately.

Tab 1 hardware acceptance permits a debug-only browser probe, its summary readout, and local laptop replay evidence. Compare at least two scans across Chrome and Edge when both are available. Record the browser capture-to-UI repaint proxy separately from server processing and the Step 5 scoring frame. Test real microphone-free guidance and the silent-voice fallback using the existing browser audio path.

The side bend reliability fix is scoped to the QualityGate and posture FSM, plus a regression fixture. Validate the same visible side from shoulder through ankle and preserve framing, motion, angle and transition checks.

FT-1 deployment refit completed on private Kaggle using existing REHAB24-6 and NB1 cache. Three full-cohort fits (42/123/777), 12 epochs, batch 512, 10 people, 130 views, 15 masks/view and 253,563 eligible frames/fit passed ledger/hash audit; seed 42 was fixed for export. Parity and Cobb safety passed. ORT thread comparison passed 3 × 300 frames for 1/2/4 threads; select one thread (calibrator p95 `0.682/0.538/0.472 ms`; COCO17→FSM `0.841/0.598/0.549 ms`). Phase 4 FT-1 acceptance is CLOSED. No outer scoring. Phase 5 remains responsible for webcam→UI measurement and WebApp default integration. [Deployment refit evidence](../results/2026-12-14/ft1_aspect_inner/deployment_refit/README.md)

FT-1 deployment refit scope permits an all-subject private training-only notebook, an explicit local ONNX safety adapter, focused tests and laptop verification. Keep the existing full-cohort recipe, seeds 42/123/777, fixed deployment seed 42, 12 epochs, batch 512, both views and the 15-rep mask. Preserve the three fixed checkpoint sources and 25/40 Cobb safety logic. Verify the previously scored outer evidence by hash only. Publish local model artifacts only after parity, laptop latency and safety pass. Do not score outer again or switch the WebApp by default.

Completed the authorized 60 outer source-camera fits and one local scoring run. Verified all fit hashes and exact budgets, the one-shot marker, the original split and 15-rep mask. The benchmark meets the FT-1 Cross-View target. Deployment is unchanged. [FT-1 outer results](../results/2026-12-14/ft1_aspect_inner/outer_checkpoint_fallback/README.md)

The authorized private FT-1 outer notebook version 1 was uploaded with exactly the two previous Kaggle inputs. The outer evaluation remains unopened while Kaggle schedules the 60 fits. [FT-1 outer protocol](../results/2026-12-14/ft1_aspect_inner/outer_checkpoint_fallback/README.md)

FT-1 three-checkpoint outer scope locks one candidate before scoring. Refit the same pixel-metric Residual MLP in the 60 existing Cross-View folds at the existing three seeds; no use of held views for fitting or selection. Reuse the fixed checkpoint policy and original mask/FSM/gate. Verify artifact membership, ORT parity and laptop timing, then run one paired outer scoring pass against raw, pixel-only and unmodified integrated MLP. Record benchmark reuse and leave deployment unchanged.

FT-1 checkpoint runtime verified on the frozen inner ledger with three separate laptop processes and no outer scoring. Time started from cached COCO-17 and used the existing annotated rep boundaries. [FT-1 runtime verification](../results/2026-12-14/ft1_aspect_inner/README.md#ft-1--runtime-onnx-và-ba-checkpoint-fsm)

FT-1 checkpoint integration scope allows an explicit ONNX-to-repetition-FSM adapter, its verification script and focused tests. Keep the frozen 18 inner weights, three checkpoint sources, alpha, split, error mask, and all FSM rules. Compare full inner labels against the saved replay, verify numerical parity, and time sequential CPU frames including rep-finalization costs in separate laptop sessions. Baseline v1, web integration, and outer evaluation are out of scope.

The authorized zero-fit FT-1 checkpoint replay finished on the same 6,432 inner rows. Original split, 15-rep mask, FSM rules and gate apply. Outer scoring and deployment remain unchanged. [FT-1 checkpoint replay](../results/2026-12-14/ft1_aspect_inner/README.md#ft-1--dùng-góc-pixel-ở-ba-checkpoint-cố-định)

FT-1 checkpoint-fallback execution scope allows one offline CPU replay of the 18 archived inner artifacts. Substitute the pixel-only FSM decision for Arm V-W shoulder symmetry, Leg Lunge knee flexion depth and Squats knee symmetry. Reuse the existing FSM and gate; no fitting, threshold search, outer scoring or deployment change.

The FT-1 rep-level audit of subsets 2 and 3 is complete. Keep the archived inner candidate and the previous reference. No additional outer scoring or gate change. [Integrated inner rep audit](../results/2026-12-14/ft1_aspect_inner/README.md#audit-thất-bại-ở-inner-2-và-3)

Integrated FT-1 Kaggle COMPLETE. Verified 18 checkpoint hashes, 6,432 matched inner predictions, 35,784 optimizer steps, an unchanged 15-rep mask and ORT replay. Input source references matched the authorized plan. Full byte identity of remote mounted input is UNVERIFIED. [Integrated FT-1 verification](../results/2026-12-14/ft1_aspect_inner/README.md)

The authorized private notebook version 1 was uploaded to Kaggle using the two existing input references. The run is queued and has no artifacts yet. Keep matched raw, parent and pixel-only controls, and verify the 18 fresh checkpoints before interpreting candidate metrics. [Integrated FT-1](../results/2026-12-14/ft1_aspect_inner/README.md)

FT-1 integrated inner scope allows scripts/tab3_aspect_ratio_inner.py, offline verification, and one private T4 notebook. Train at most 18 matched inner fits with pixel-metric angles in histories and MoCap-minus-pixel targets. Keep the original Residual MLP, 12 epochs, batch 512, seeds 42/123/777, 50% limb residual and raw pixel trunk. Compare raw, archived parent and pixel-only control. Check the original mask, split, FSM and comparator budgets. Verify integrated ORT parity and laptop latency. Outer evaluation and deployment remain unchanged.

The authorized FT-1 outer-fold replay is consumed and archived. Preserve the recorded split, mask, frozen FSM, controls and one-shot evidence. Keep Baseline v1 and Phase 4 OPEN. The completed check applies to standalone geometry on ORT 1.32.0. [FT-1 one-shot verification](../results/2026-12-14/ft1_aspect_ratio/outer_once/README.md)

FT-1 outer confirmation authorized for one fixed replay. Scope scripts/tab3_aspect_ratio_outer.py and local evidence only. Validate the frozen geometry, grouped 60 outer fold archives and matched raw/parent before scoring. Preserve split, mask 15, FSM and full exit gate. Check same-formula ONNX parity <= 1e-4 and four-thread CPU latency < 2 ms/frame for the angle stage. Record benchmark reuse and retain Baseline v1 pending exit acceptance.

FT-1 inner failure attribution completed without outer scoring. Keep a single frozen dimension-aware candidate for a separately authorized confirmation under the existing split and gate. [FT-1 inner follow-up](../results/2026-12-14/ft1_aspect_ratio/README.md#truy-nguyên-tập-inner-3-và-6)

FT-1 dimension-aware replay completed on the frozen inner ledger. Verified raw/parent pairing, 15-rep mask, 130 video dimensions and 155 target-exercise label changes. No new fits or outer test. [FT-1 geometry replay](../results/2026-12-14/ft1_aspect_ratio/README.md)

FT-1 dimension-aware replay execution is limited to scripts/tab3_aspect_ratio_validation.py and local evidence in results. Entry requires the frozen inner ledger, NB1 cache and upright video metadata. Use the existing FSM and inner advancement rule. Verify raw and parent pairing, split, mask and documentation. No new fits or outer test.

FT-1 dimension-aware replay proposal. Reconstruct angles offline from archived COCO-17 and verified upright video dimensions on frozen inner rows only. Cap at zero fits, retain raw and parent controls, and apply the existing inner advancement rule. Preserve the 15-rep mask, FSM and Baseline v1. Outer test is closed. [FT-1 rep audit and proposed protocol](../results/2026-12-14/ft1_rep_balance/README.md)

FT-1 CPU Oracle-2D validation diagnosis is complete. Original raw labels, common support, split, 15-rep mask and gate were checked. No outer replay. [FT-1 Oracle checkpoint audit](../results/2026-12-14/ft1_rep_balance/oracle_checkpoint_readout.md)

FT-1 Oracle checkpoint audit execution. Authorized offline files scripts/tab3_oracle_checkpoint_audit.py and focused tests. Entry is the frozen inner rep-balance ledger; score only matched real inner rows with the original FSM. Use Gate B and Oracle-2D for all/clean and valid clean MoCap only for reference. Verify split, 15-rep mask, original raw labels, paired frame coverage and checkpoint transitions. Zero new GPU fits, no outer reuse, no runtime or Phase 5 change; original gate applies.

FT-1 proposes one zero-GPU Oracle-2D substitution audit on matched inner reps before committing more training. Preserve the split, mask, FSM and gate. [FT-1 rep-balance error audit](../results/2026-12-14/ft1_rep_balance/README.md)

Rep-balance execution verified 18 new fits, 6,432 matched inner rows, 35,784 optimizer steps and all per-exercise weight audits. No outer test. [FT-1 rep-balance validation](../results/2026-12-14/ft1_rep_balance/README.md)

FT-1 repetition-duration execution scope. Authorized offline files are scripts/tab3_rep_balance_validation.py and focused tests; reuse existing trainer and paired scorer. Run at most 18 private GPU inner fits with only source-training weight changes. Verify identical nonzero mask and optimizer budget, per-exercise mass and paired raw/parent comparisons. No outer test, runtime or Phase 5 change.

The proposed FT-1 rep-balanced source-only experiment caps new fits at 18, uses archived controls, and preserves the frozen split, mask, FSM and gate. [FT-1 margin failure audit](../results/2026-12-14/ft1_limb_event/README.md)

The FT-1 margin guard verified raw FSM labels on 2,144 rep-views and preserved frozen split, mask and gate. No outer replay. [FT-1 margin results](../results/2026-12-14/ft1_limb_event/README.md)

FT-1 margin-guard execution scope. Authorized files are scripts/tab3_margin_guard_validation.py and focused tests. Use archived inner predictions and Gate B cache only, with zero fits. Check the frozen split, mask and baseline labels before cross-fit. Keep the production FSM and existing advancement criterion. Outer test and Phase 5 are out of scope.

Proposed FT-1 margin-guard uses zero GPU fits and shared cutoff selection on inner peers only. Preserve the original gate, split and mask. [FT-1 limb-event rep audit](../results/2026-12-14/ft1_limb_event/README.md)

FT-1 limb-event execution verified 18 new fits, 6,432 paired predictions and 35,784 optimizer steps. All doubled frame counts matched the local preflight. Keep original split, mask and gate. [FT-1 limb-event validation](../results/2026-12-14/ft1_limb_event/README.md)

FT-1 limb-event weighting execution scope. Authorized offline code: scripts/tab3_limb_event_validation.py, the existing Tab 3 trainer and paired validation helpers, and focused tests. Run at most 18 private T4 inner fits. Double only eligible source-training loss weights near the preregistered MoCap markers. Verify unchanged split, mask, sample and optimizer-step counts against archived controls. Outer test and Phase 5 remain out of scope.

FT-1 limb-event weights are defined from inner-fit MoCap only and preserve nonzero training-frame eligibility. Use archived controls; outer test stays closed. [FT-1 polarity audit](../results/2026-12-14/ft1_source_offset/README.md)

The zero-GPU one-way evaluator verified the original split, per-view 15-rep mask and matching control rows. Keep the original gate and outer test closed. [FT-1 one-way results](../results/2026-12-14/ft1_source_offset/README.md)

FT-1 one-way correction execution scope. Authorized offline code: scripts/tab3_exercise_routing.py shared cross-fit runner, scripts/tab3_polarity_validation.py and focused tests. Use archived labels only with zero fits. Verify frozen split, 15-rep mask and paired inner metrics against four archived controls. Preserve the original gate. Outer test and Phase 5 remain out of scope.

FT-1 one-way correction is specified as an inner-cross-fit-only proposal on archived predictions, with the original split, mask and gate. [FT-1 rep audit](../results/2026-12-14/ft1_source_offset/README.md)

FT-1 source-offset output is verified: 18 new fits, 6,432 paired predictions, 35,784 optimizer steps and original split and mask. The outer test remains closed. [FT-1 source-offset results](../results/2026-12-14/ft1_source_offset/README.md)

FT-1 source-offset execution scope. Authorized offline files are scripts/tab3_source_offset_validation.py, shared multi-view validation helpers, and focused tests. Run at most 18 private GPU inner fits using aligned source-view Oracle-2D only. Validate against three archived controls on identical inner reps. Keep original split, mask, scoring and gate. Outer test and Phase 5 are out of scope.

Proposed FT-1 source-offset study caps new GPU training at 18 inner fits, reuses archived controls, and keeps outer test closed. [FT-1 failure analysis](../results/2026-12-14/ft1_multiview/README.md)

FT-1 exercise-routing evaluation is complete. It excluded the outer subject and the scored inner subject from routing selection. The gate, split and 15-rep mask were retained. [FT-1 cross-fit results](../results/2026-12-14/ft1_multiview/README.md)

FT-1 exercise-routing execution scope. Use scripts/tab3_exercise_routing.py, the paired-row loader in scripts/tab3_multiview_validation.py and focused tests. Cross-fit on the archived inner predictions with no GPU fits. Preserve frozen people, mask, scorer and advancement rule. Outer test and Phase 5 are out of scope. Verify the routing tests and documentation.

FT-1 follow-up plan uses cross-fitted validation-only exercise routing with zero new GPU fits. Keep the original gate and outer test closed. [FT-1 rep audit](../results/2026-12-14/ft1_multiview/README.md)

FT-1 multi-view results are verified locally. All 6,432 predictions were matched to archived controls with the split and mask unchanged. The 35,784 optimizer steps matched the original training budget. No outer replay. [FT-1 multi-view results](../results/2026-12-14/ft1_multiview/README.md)

FT-1 multi-view execution scope. Authorized offline files: scripts/train_tab3_cloud.py (optional batch transform), scripts/tab3_lunge_validation.py (shared validation runner), scripts/tab3_multiview_validation.py and focused tests. Run at most 18 new private GPU inner fits under the locked projection protocol. Reuse archived controls. Verify exact optimizer budgets, split, mask and paired inner rows before reporting. Outer test and Phase 5 are out of scope.

The FT-1 multi-view experiment specification freezes yaw, replacement budget and validation-only selection. Training was completed for the 18 inner fits recorded above. No Phase 5 work was performed. [FT-1 analysis and protocol](../results/2026-12-14/lunge_inner/README.md)

FT-1 Kaggle output is archived locally. The 18-fit ledger, original split, 15-rep mask and all/clean scores were verified. Retain the failed candidate as validation evidence. [FT-1 validation](../results/2026-12-14/lunge_inner/README.md)

FT-1 Leg Lunge inner validation execution. Authorized scope: scripts/tab3_lunge_validation.py, src/tab3_coach/exercise_fsm.py (opt-in checkpoint input), and tests/test_tab3_lunge_validation.py. Reuse frozen subject split and mask. Run 18 new private GPU fits from the saved plan, then verify fit ledger and F1 all/clean locally. Outer test and WebApp are out of scope. Original exit criteria apply.

FT-1 Leg Lunge diagnostic and validation protocol only. The frozen 90 fold results are unchanged. Phase 5 WebApp implementation remains with Antigravity. [Leg Lunge audit](../results/2026-12-13/nb4_13_12/rep_flip_audit/README.md#leg-lunge--duỗi-gối-c17c18)

### Phase 5 Web-App-First Activation & Baseline v1 Scope (2026-12-14)
User authorized freezing Phases 0–4 as **Baseline v1** (Phase 0 `DONE`, Gate B `DONE`, Gate A `PASS` `ST-GCN-lite`, Gate C `CLOSED / PASS` `HRNet-W18 FP32`, Phase 4 `BASELINE_FROZEN — Cross-View F1 OPEN`) and starting **Phase 5 (`Web App First`)** locally before running the **Finetune v2 Backlog (`FT-1..FT-4`)**. Allowed Phase 5 files: **Branch 5A** (`src/advisor/__init__.py`, `src/advisor/storage.py`, `src/advisor/reconciliation.py`, `src/advisor/advisor_worker.py`, `src/advisor/pdf_report.py`, `tests/test_advisor.py`) and **Branch 5B** (`web/*`, `scripts/generate_anatomy_loops.py`, `tests/test_web_api.py`). Phase 0–4 model/training scripts stay untouched during Phase 5 scaffolding; Tab 3 UI runs NB4 ONNX by default with a technical `Raw 2D / Calibrated` toggle and `"Baseline v1 · Cross-View đang tối ưu"` badge.

**Branch 5A + 5B Implementation & Photorealistic Portal Upgrade (2026-12-15):**
- **Verified Backend & Photorealistic Editorial Platform:** `src/advisor/` (`4/4` tests PASS), `web/content_hub.py` (`6` curated Vietnamese narrative stories with `0` reading-time badges & inline `sections[].image_url` photos + `4` curated Vietnamese `Tin tức Cột sống` briefs opening directly in `#articleModal` with bottom source verification links to `NIH MedlinePlus`/`SSR`/`Harvard Health`/`[1]–[6]` DOIs), `web/app.py`, `web/routes_ws.py`, `10` regenerated overlap-free `.webm` loops, `0` cartoons & `0` duplicate images across Portal & Workspace (`8` photorealistic student photos + distinct crystal spine & clinical threshold visuals), Drag & Drop zones, and **Duotone Editorial Organic SVG** icons (`10/10` Web & Advisor API tests PASS).
- **Doc-Locked Next Step (Minimalist Workspace & Guided 4-Step Webcam Scan Pipeline):** `#workspaceView` implements an **Equal-Height 3D + Aspect-Locked Scan Stage** (`body.in-workspace`: seamless soft Ice-Azure -> Mint gradient without hard horizontal divider lines, compact top-right `☰` Menu pill `#btnWsMenuToggle` -> `#wsMenuDropdown` with `← Trang chủ` and `Tab 1–3`, `#portalFooter` hidden outside Portal, result-gated `#workspaceFooterDock` hidden until real scan/analysis completes, dynamic `key:value` KPIs hidden until measured, **auto-start `getUserMedia`** with dynamic `videoWidth/videoHeight` aspect lock & `object-fit: cover`, **multi-cam `#t1FlipCamBtn`/`#t3FlipCamBtn`** auto-hidden on 1-camera laptops via `enumerateDevices()`, permanently docked equal-height `248px` 3D reference `#t1RefFrame`/`#t3RefFrame` with equal-width `1 · 2 · 3 · 4` `.ref-step-bar` + `.is-done`, Tab 1 **icon-only monochrome `Quét` | `Tải lên`** with dedicated `.upload-guide-pane`, **Guided 4-Step Live Scan Pipeline** [`#t1GuideBanner` + `#t1HoldBar` directional cues `lùi ra / tiến gần / xích trái-phải → Đã khớp · Giữ yên 3s → auto 1→2→3→4`, optional `#t1VoiceToggle` `vi-VN` speech + chime, and auto-opening **`#t1ScanSummaryPanel`** upon 120-frame gait completion], Tab 2 `2`-step Upload→Analysis, Tab 3 `2`-step Setup→Smart Mirror, dev JSON gated behind `/?debug=1`, and `?v=` cache-busting) verified with `node --check`, asset check (`0` duplicates), `pytest`, and `verify_docs.py` prior to **Branch 5C** live laptop/browser profiling.

Raw-trunk evaluation completed in one CPU pass over 90 folds. Cross-View F1 was below raw in both directions. Retain Phase 4 OPEN with the original Exit Gate. [Raw-trunk audit](../results/2026-12-13/nb4_13_12/raw_trunk_acceptance.md)

Phase 4 locked replay scope. Use the fixed raw-trunk/50%-limb vector for one CPU pass over the archived 90 folds. Authorized files are scripts/tab3_residual_study.py and tests/test_tab3_residual_study.py. Keep the frozen split, 15-rep mask and original scorer. Test with synthetic folds before the single real replay, then verify_docs. The original exit criteria apply.

The NB4 rep-flip audit is available. A single no-retraining candidate is specified. Preserve the split, 15-rep error mask and original acceptance criteria. Do not use held-out scores to select a follow-up configuration. [Rep flip audit](../results/2026-12-13/nb4_13_12/rep_flip_audit/README.md)

NB4 fixed residual study completed. Cross-View rep F1 remains below raw for both directions with α=0.50. Keep Phase 4 OPEN and retain the candidate as a measured negative result. The Kaggle package and offline audit are indexed locally. [NB4 audit](../results/2026-12-13/nb4_13_12/README.md)

### Phase 4 NB4 fixed residual study
Entry: Gate C closed, archived NB4 Cross-View regression reproduced. Scope: scripts/train_tab3_cloud.py, scripts/audit_tab3_strata.py, scripts/tab3_residual_study.py, notebooks/04_tab3_calibrator_gpu.ipynb and tests/test_tab3_residual_study.py. Keep the frozen split and original rep scorer. Run the targeted tests and verify_docs before Kaggle; after training, verify complete fold evidence and compare 0%, 50% and 100% on CPU. Phase 4 exit still requires the original gates, including fresh trained parity and laptop latency for any promoted candidate.

Phase 4 acceptance audit found NB4 runtime and safety checks passed, with calibrator median 0.283 ms and p95 0.389 ms on 600 timed laptop frames, 22 tests passed, and archived trained-model parity 3.81e-5. Phase 4 remains OPEN because Gate B Cross-View all-rep Macro-F1 fell from 0.4973 to 0.4635 and clean Macro-F1 from 0.4983 to 0.4643. LOSO improved. The archive omits per-direction held-out predictions. Phase 5 awaits the Phase 4 Exit Gate. [Acceptance evidence](../results/2026-12-13/phase4_acceptance/README.md)

Gate C is CLOSED (PASS) under the approved post-result static budget. Production winner HRNet-W18 FP32, NB3 13-12-nb3, uses three ORT intra-op threads, one inter-op thread and intra-op spinning disabled. Three independent default-runtime sessions qualified, with pooled file-to-result p95 478.42 ms overall and 481.58 ms for quality-accepted requests. Trained parity 1.81e-5 and 34/34 Tab 2 and QualityGate tests passed. Phase 4 acceptance is now active. [Acceptance evidence](../results/2026-12-13/gate_c_tuning/README.md)

Acceptance replays on the approved HRNet-W18 FP32 artifact (2026-12-13) failed the static p95 budget across sessions. Baseline file-to-result p95 was 1247.19, 828.69 and 1734.97 ms. The 4-thread ORT configuration with intra-op spinning disabled recorded 658.02, 561.90 and 1364.99 ms, with pooled p95 1133.79 ms. Gate C remains OPEN on latency. Phase 4 awaits the Phase 3 Exit Gate. [Acceptance evidence](../results/2026-12-13/gate_c_acceptance/README.md)


### Phase 4 NB4 acceptance audit

Gate C entry met. Verify archived NB4 identity and export parity, frozen NB1 cache coverage, LOSO/Cross-View and rep correctness reports, trained laptop calibrator budget, and safety/runtime tests. Preserve the held-subject and clean-MoCap protocol. Record deficiencies before any further training or Phase 5.

### Phase 3 production CPU tail tuning

User authorized FP32 CPU scheduling and exact X-ray preprocessing optimizations. Record limited historic timing attribution, screen explicit ORT/OpenCV profiles and verify paired behavior. Implement the chosen profile in the actual default Tab 2 runtime, then rerun three independent file-to-result sessions and report per-session and pooled p95 for all and quality-accepted requests. Preserve the 1,000 ms cap and required image checks. Run 34 Tab 2 and QualityGate tests plus the docs verifier. Phase 4 entry follows verified Gate C closure.
### Phase 3 Gate C acceptance after approved budget revision (2026-12-13)

The user approved HRNet-W18 FP32 and a separate static upload budget after inspecting NB3 results. Tab 2 acceptance is p95 <= 1,000 ms/image on the four-logical-CPU laptop, from file read and decode through the Python response. Time the production path including redaction, QualityGate, CLAHE, ONNX, scope and Cobb. Report all requests and QualityGate-accepted requests separately and require both p95 values to qualify in each of three sequential replay sessions. Session creation and browser transport are measured separately from this Phase 3 path. Webcam Pass 1 for Tabs 1 and 3 retains median and mean < 35 ms/frame and p95 < 45 ms/frame.

Archive the original NB3 result and frozen 384/97 protocol. Use the exact selected FP32 artifact from phanphat/13-12-nb3, audit its SHA, trained parity, official comparator coverage, and Ablation 2. Verify synthetic PII < 5 ms, Tab 2 rule and runtime tests and all docs stages. Record the post-result decision and local evidence before closing Gate C. Phase 4 then audits the frozen NB4/cache, held-out calibration and rep results, trained-artifact laptop latency/parity, and safety boundaries against the existing exit criteria.

### Phase 3 NB3 dependency and export probe (2026-12-13)

Kaggle 8304dd0 reached MMPose registration with Agg and failed in MMEngine because pkg_resources was absent. Pin its setuptools provider in the isolated runtime. Extend the existing three-model batch-8 probe to verify each candidate via CPU ONNX Runtime after two optimizer steps. Use the fixed export signature and 1e-4 decoded parity, preserve failure evidence by stage, and validate with the Tab 2 CPU suite. The paired training protocol and Gate C remain fixed.

### Phase 3 NB3 inherited plotting backend repair (2026-12-13)

The attached run at d8b4d5a completed dependency setup and CUDA detection, then MMPose registry import failed because the worker inherited Kaggle's inline Matplotlib backend. Scope is NB3 worker environment, the Tab 2 CLI startup and regression evidence. Set Agg before worker imports, verify MMPose registry imports before GPU allocation, preserve the three-model probe and stop-on-failure behavior, and test the inherited-backend case on CPU. No cloud run is launched by the agent. Gate C and 384/97, five folds, three seeds remain fixed.

### Phase 3 automatic NB3 CUDA probe (2026-12-12)

Entry: user approved the notebook-only change and will start Kaggle manually. Before the train cell, run the existing CUDA probe at the training batch size. Require a fresh successful report covering HRNet-W18 and RTMPose-s/m with two completed optimizer steps each. Stop on subprocess failure, OOM or incomplete evidence. Verify both branches by exercising notebook cells locally and run Tab 2 tests and the docs verifier. Keep split 384/97, five grouped folds, seeds 42/123/777, 30 epochs and the existing Gate C criteria.

The 8304dd0 Kaggle log records setuptools 84.2.1 and MMEngine get_installed_path failing to import pkg_resources after Agg was active. NB3 pins setuptools 80.9.0 and checks pkg_resources during setup validation. The pretraining probe runs two optimizer steps per candidate and checks CPU ONNX Runtime decoding on one development image after those steps. Each candidate must report two steps and decoded parity at most 1e-4. The report preserves GPU allocator peaks if the export stage fails. This diagnostic uses probe weights. CUDA/AMP, VRAM and trained exports remain UNVERIFIED on Kaggle. Gate C remains OPEN.

Kaggle version 15 at d8b4d5a completed package installation and CUDA detection, then failed in MMPose registration because the worker inherited MPLBACKEND=module://matplotlib_inline.backend_inline. NB3 now passes MPLBACKEND=Agg to validation, GPU probe and training workers; the Tab 2 CLI also selects Agg before running. The import validation registers all MMPose modules before GPU probing. CPU regression reproduced missing-inline failure and verified the repaired CLI registry import. Full Kaggle three-model probe and training remain UNVERIFIED. Gate C is OPEN.

Kaggle run 1 failed during Torch dependency resolution: uv used the PyTorch CUDA index as its only index and could not resolve Triton required lit==15.0.7. NB3 setup now uses PyPI as the default index, the CUDA 11.8 PyTorch wheel index as a higher-priority index, and explicitly requests the Triton dependency lit. The remaining packages resolve from PyPI with the pinned Torch build. The run stopped before the CUDA/VRAM probe and before training. Retry outcome remains UNVERIFIED.

Kaggle retry at d7213c4 installed the pinned CUDA Torch and torchvision wheels, then failed because uv enforced binary-only wheels for lit==15.0.7. No runnable-code or model stage was reached. NB3 setup now installs this PyPI package separately without binary-only restriction, then applies binary-only installs to the remaining dependencies. CUDA probe and training remain unverified.

Kaggle run 2 again stopped during Torch dependency resolution. uv found lit on the PyTorch CUDA index before checking PyPI. NB3 now installs the pinned Torch and torchvision wheels from the CUDA index with --no-deps, then installs pinned Triton/lit and the remaining packages from PyPI. Kaggle retry, GPU probe and training results remain UNVERIFIED.

Current NB3 execution: Save & Run All runs a fresh CUDA/VRAM probe before training at the same configured batch size, default 8. HRNet-W18, RTMPose-s and RTMPose-m must each complete two AdamW/AMP optimizer steps. A failed subprocess, CUDA OOM or incomplete report stops the notebook before training. There is no automatic batch reduction. The successful report is included in the training diagnostics. Local control-flow checks do not require a GPU. Actual Kaggle CUDA/VRAM and training results remain UNVERIFIED. Gate C criteria and the paired 384/97 protocol remain fixed.

### Phase 3 NB3 official comparator integration (2026-12-12)

Entry: local geometry and MMPose CPU structural preflight verified. Scope: NB3, Tab 2 trainer and focused tests, and the five governance docs. Load pinned official MMPose RTMPose-s/m, adapt the landmark head to 68, preserve the shared X-ray input and decoded ONNX interface, and keep the custom SimCC archive historical. Verify the real NB3 trainer on CPU, the frozen split, and notebook syntax without submitting any T4 run. Planned matched comparison: HRNet-W18 and official RTMPose-s/m use the same five patient-grouped folds over 384 development images, frozen 97 holdout, seeds 42/123/777, 30 epochs and common batch policy. Keep YOLO11n-Pose as a reference baseline. Freeze settings and CV decisions before holdout interpretation; record trained parity and four-thread laptop latency separately for every candidate. Gate C criteria and Phase 3 exit order stay fixed.


For the authorized future run, keep 30 epochs and the common batch target of 8 for the three eligible candidates, using the same fold membership, seed-specific augmentation and CLAHE. Keep the existing optimizer and scheduler. Record that initialization differs by architecture (timm HRNet and the upstream RTMPose backbone checkpoints). Compute per-seed CV means and sample SD across seeds, without treating the 15 correlated fold results as independent. Select each refit seed from the five-fold mean Cobb MAE on development, refit on 384 and score the fixed 97 once per refit. Preserve the three registered Gate C anatomy metrics and the 35 ms laptop budget. Retain YOLO11n-Pose as a fold-0, three-seed diagnostic baseline on the same holdout and exclude it from winner selection. Export each eligible model, retain its parity evidence and replay the same laptop inputs and four CPU threads. Candidate selection in NB3 is provisional until full Gate C evidence. For laptop replay, run `python scripts/audit_laptop_replay.py xray --model <candidate.onnx> --output <candidate_replay.json>` once per eligible export on the same development inputs and CPU settings. The frozen 97 images are a reused internal holdout from prior NB3 analysis. For the cloud step, use the revised repository checkout and notebook together. The isolated Linux CUDA stack, VRAM and trained outcomes are UNVERIFIED until that run is authorized.

### Phase 3 local geometry and official comparator preflight (2026-12-12)

Entry: Phase 2 laptop prerequisite satisfied and user approved local work. First harden Tab 2 runtime geometry eligibility, Cobb and forwarding. Keep Gate C confidence, coverage, split and historical CV formula. Scope: Tab 2 scope, solver and inference, focused tests, five governance docs and local CPU evidence for pinned official RTMPose-s/m. Retain eligible vertebral IDs and ignore invalid vertices outside the measured region. Test invalid, partial and full inputs. Profile archived NB3 on the laptop using development images. Attempt official architecture CPU preflight without T4. Mark any missing runtime evidence UNVERIFIED and leave Gate C OPEN while criteria are unmet. Run full pytest and verify_docs --stage all.

The integrated NB3 CPU probe passed loss, backward and decoded ONNX parity for HRNet-W18 and official RTMPose-s/m. Maximum PyTorch/ONNX differences were 3.76e-5, 9.69e-8 and 8.20e-8 respectively. GPU training and trained laptop results remain UNVERIFIED. [Smoke evidence](../results/2026-12-12/phase3_local/nb3_integrated_preflight.json)

Phase 3 local check (2026-12-12): Tab 2 excludes geometrically invalid vertebrae from coverage and Cobb computation. The duplicate 68-landmark fixture returns CHEST_INCOMPLETE, empty Cobb values and forward_to_tab3=false. The archived NB3 HRNet-W18 replay on 12 development images (24 runs, four CPU threads) measured 506.62 ms median and 726.94 ms p95 from file to response. Gate C stays OPEN with PARTIAL_EXPORTED, pending a trained official comparison and laptop latency acceptance. Official MMPose v1.3.2 RTMPose-s/m configs adapted to 68 landmarks passed CPU forward/backward and ONNX decoded parity on one development image with random weights (coordinate error 0; max score error 5.15e-5 / 3.62e-5). Trained accuracy, export parity and end-to-end latency of the official comparators remain UNVERIFIED. [Local evidence](../results/2026-12-12/phase3_local/README.md)

### Phase 2 bounded Tab 1 confirmation (2026-12-12)

The locked 3-thread FFmpeg / 2-thread MediaPipe Full profile passed 18/18 file-ready runs across three laptop sessions, including controlled CPU load. Median 2.59 s, p95 2.67 s, max 2.74 s. All 60 frame indices, timestamps and stock 6 Hz responses matched. The targeted latency hold is cleared. Gate C criteria remain in force. [Evidence](../results/2026-12-12/tab1_bounded_confirmation/README.md)

Entry: approved approach A and preserved prior replay evidence. Keep Full two poses, exactly 60 samples at 6 Hz, the same NB2 and strict ready-file <3 s limit. Run three independent sessions with a fresh dense reference, equal sampled outputs, and one controlled-load session. Allow upload timing instrumentation and local audit scripts. Select among FFmpeg 2/3/4 with two pose threads. Confirm one locked profile. If it misses, apply the same bounded confirmation to physical core separation with the same pose settings. Verify tests and docs. Transition only on full qualification, keep default dense behavior.

### Pre-Phase 3 cross-tab review (2026-12-12)

Three reviewers checked the tabs read-only. The coordinator reproduced interface failures and ran the laptop probes sequentially. Keep the Phase 3 handover on hold after mixed results against the original Tab 1 file-ready limit. Route the findings by phase ownership, beginning with the existing Tab 1 latency prerequisite. Gate C comparator coverage, latency and invalid-landmark forwarding remain open. [Review and reproduction commands](../results/2026-12-12/pre_phase3_review/README.md)

### Phase 2 MediaPipe Full two-pose CPU work (2026-12-12)

Outcome: the targeted Phase 2 latency blocker for the extra-person clip is closed with 30/30 qualifying runs on the laptop. Phase 3 work continues subject to the existing Gate C plan. Sampling remains opt-in and labeled-gait validity is UNVERIFIED. [Laptop results](../results/2026-12-12/mediapipe_two_pose/README.md)

Entry: the locked 10 s extra-person fixture, Full two-pose MediaPipe graph, fixed 60 source frames and NB2. Benchmark only this Phase 2 upload path. Profile the existing native invocation and Python overhead. Test the installed C option for CPU inference threads with the same delegate family and weights, and compare the resulting image-coordinate landmarks, tracking output and final NB2 result with the stock 6 Hz path and fresh dense replay. Keep native changes behind a local diagnostic until latency and parity qualify. Scoped code: upload replay harness and relevant pose adapter or tests if needed. Measure repeated ready-file latency including fresh decoder and graph. Use results/2026-12-12/mediapipe_two_pose/ for evidence, then run full pytest and verify_docs --stage all. Keep existing gate thresholds and defaults. Hold Phase 3 unless the original readiness conditions are met.

### Phase 2 two-person upload repeat (2026-12-12)

Outcome: Phase 3 remains on hold. The independently repeated 6 Hz extra-person test with CPU partitioning passed 9/12 while exact 6 Hz responses stayed identical. The three slow runs were dominated by MediaPipe work. Standby and HighQoS did not meet the threshold consistently. [Laptop results](../results/2026-12-12/latency_two_pose/README.md)

Entry: archived 1080p extra-person fixture, MediaPipe Full two-pose contract, NB2, and prior Phase 2 timings. Scope: local replay harness and Tab 1 upload internals only if evidence supports an exact optimization. First benchmark decoder and MediaPipe CPU partitioning with request-local worker state and bounded transfer. Preserve every scheduled frame, source timestamps, two-pose tracking order, NB2 thresholds, and the dense path. Compare a fresh dense replay with each sampled response and an exact 6 Hz baseline. Measure ready-file latency including fresh graph and file open in an independently repeated qualification. Describe worker startup outside measurement explicitly if testing an idle service worker. Record results in results/2026-12-12/latency_two_pose/. Exit: full pytest and verify_docs --stage all. Keep Phase 3 paused while the original upload threshold or sampling validity remains unresolved.

### Phase 1–2 latency root-cause and 6 Hz follow-up (2026-12-12)

Entry: the four unchanged 1080p fixtures, archived NB2 ONNX, MediaPipe Full selection and previous laptop report. Phase 1 permits Gate B audit instrumentation and narrowly scoped laptop replay settings. Capture paired per-frame wall and process CPU timings, contemporaneous laptop CPU load and repeat consistency, then compare controlled benchmarks if useful. Use the original decoded-frame resize-to-pose boundary and retain every scored frame. Phase 2 permits focused edits to shared file I/O, the Tab 1 upload path and audit, and the related tests. Preserve 60 sampled frames over 10 seconds, actual source timestamps, full MediaPipe weights, the configured pose count and NB2 thresholds. Compare the full path and exact paired 6 Hz outputs while measuring complete ready-file latency, including startup. Test any approximate decoder behavior separately from exact decoding. Save fresh repeated laptop evidence in results/2026-12-12/latency_root_cause/. Run full pytest and verify_docs --stage all. Phase 3 remains held while either established threshold or sampling validity remains unresolved.

Gate B repeated replay passed 20/20 runs with a dedicated Windows AboveNormal process, including eight runs with two independent CPU load workers. This is the runtime profile to verify again when integrating live capture. The upload audit separately accounts for decoder and pose setup. Preserve the dense default during diagnostic comparisons. [Laptop measurements](../results/2026-12-12/latency_root_cause/README.md)

### Phase 1–2 laptop latency follow-up (2026-12-12)

Entry: frozen Gate A/B selections and the Phase 0–2 readiness evidence. First profile Gate B Full Pass 1 on the same four replay scenes with bounded OpenCV/decoder threads, using repeated per-scene timing and retention/reference checks. Allowed Phase 1 files: shared video I/O, `scripts/audit_gate_b_readiness.py`, and focused tests. Record detection, mean/median, p95, and errors for every scene before Phase 2. Then compare the archived NB2 upload path with bounded decoding and uniform frame sampling using the existing Full extractor, one or two poses as specified, and the same NB2 export and classifier contract. Allowed Phase 2 files: `src/tab1_gait/clip_upload.py`, `scripts/audit_tab1_postcapture.py`, focused tests, and a validation-only sampling audit. Explain output agreements and disagreements before recommending runtime promotion. Exit: rerun existing phase tests, full pytest, and `scripts/verify_docs.py --stage all`; save laptop evidence under `results/2026-12-12/latency_followup/`. Keep all gate thresholds and decisions. Phase 3 implementation remains paused if a latency target is missed or the selected upload policy has unresolved validity.

Outcome: keep the Phase 3 readiness hold and the archived gates. Repeat the Full Pass 1 measurement at the original capture boundary under representative load and isolate native inference from CPU scheduling. For the 10 s upload, prioritize decoder and pose work. Keep sampling as a diagnostic until the locked latency target and valid screening behavior are supported. [Laptop timings, commands and test logs](../results/2026-12-12/latency_followup/README.md)

### Phase 0–2 readiness hold (2026-12-12)

Phase 0 EDA and tests reproduced. Phase 1 function checks passed; tail-latency remains outside the rubric on some stress slices, even with a one-frame queue. Phase 2 research and local capture diagnostics run independently of deployment approval. Keep Phase 3 paused while the stress and file-ready Pass 2 budgets remain unmet. [Readiness evidence](../results/2026-12-12/phase0_2_readiness/README.md)

The planned one-run T4 study completed with 12 valid arm/seed checkpoints and a validation-locked export. Local full pytest passed 106 tests, with zero skips. Preserve both NB2 and the separate research candidate. Phase 3 remains paused independently of the candidate's quality gain.

The user has paused new Phase 3 work and authorized the archived Phase 0–2 audit and one private T4 run. Work in order: Phase 0 lock hashes and rerun EDA to a fresh results directory, validate frozen splits and rerun full pytest with the isolated Torch/ONNX/MediaPipe environment. Phase 1 permits a dedicated benchmark and timestamp/missing-pose fixes in the shared vision runtime plus regression tests. Compare Full P1, Lite P1 and Full P2 on the same four existing clips; use sparse reference annotations from the local REHAB24-6 joint release to audit target alignment and a missing-frame fixture to measure reacquisition. No automatic Gate B switch. Phase 2 permits the existing 2×2 research runner and private notebook, additive gait clip validation, and post-capture replay/optimization tests. Save one validated checkpoint per arm and seed before validation-only selection, reject mismatched resume inputs, persist test predictions separately, then verify selected-artifact parity and laptop performance. Keep prior artifacts untouched. Write evidence and decisions below `results/2026-12-12/phase0_2_readiness/`. Exit requires the local checks and documented T4 status, with Phase 3 on hold while a prerequisite fails or remains unresolved. No new collection or gate criteria changes.

### Archived pipeline verification (2026-12-12)

Completed full local pytest (104 passed, zero skips) and verified the three offline replay paths with the locked exports. Keep Gate C open for official RTMPose-s/m and latency acceptance. Use the runtime fixture and parity evidence to preserve the current behavior in later phases. [Verification commands and results](../results/2026-12-12/pipeline_verification/README.md)

The same non-square-frame geometry defect affects Tab 1 static photo and Steps 1–3. Permit a focused correction in `geometry_utils.py` and its two Tab 1 callers with an aspect-ratio regression fixture. Framing thresholds still use normalized coordinates. Report metric units as torso ratios or degrees.

Phase 3 entry is the audited NB3 partial export. Use NB1–NB4 artifacts in `results/2026-12-12/`. First verify their hashes and contracts, run full pytest in the Torch/ONNX environment, then replay the new NB3 export explicitly on the laptop. A verified Tab 2 wiring defect allows partial films to emit whole-spine Cobb and convexity. Fix the scope-dependent output in `landmark_inference.py` and cover it with focused regression tests. Preserve Gate C comparator and budget rules. After the Phase 3 check, locally replay the archived Tab 1 and Tab 3 exports for integration evidence. For Tab 1, correct the observed normalized-to-pixel conversion at the video input boundary before torso normalization. Use the existing NB1 cache for fold and masking checks. This diagnostic replay does not close a pending phase. Save results under `results/2026-12-12/pipeline_verification/` and sync the governing docs.

### Approved Tab 1 T4 follow-up and Gate D spike (2026-12-12)

NB3 artifact downloaded and audited after Kaggle `COMPLETE`. It is `PARTIAL_EXPORTED`, with the verified HRNet export and no Gate C winner. Complete the official comparator and latency acceptance work before closing Phase 3. The Tab 1 study runner and local Kaggle notebook are prepared but the T4 study has not started. Check whether Phase 3 is closed before starting the follow-up. The Tab 3 demo decision needs held-out evidence by exercise and camera direction. [Notebook and current audit](../results/2026-12-12/research_review.md)

Plan a research-only run after the current Gate C review. Use ST-GCN-lite with the frozen `595/149/749` partition and seeds 42/43/44 for 30 epochs per arm. Cross clean/noise-aware augmentation with (1) shuffled samples plus existing inverse-frequency weighted CE or (2) balanced sampling with replacement plus unweighted CE. Use the same sample budget and optimizer; no additional logit adjustment. Choose epoch per seed and configuration on validation Macro-F1 only, with ties following the fixed order noise-aware/weighted, clean/weighted, noise-aware/balanced, clean/balanced. Lock one configuration, all three checkpoints and validation-derived coverage cutoffs before opening the test clips. Evaluate only that configuration on test once, keeping per-seed outputs local. The previously viewed sequence test remains a reused benchmark. Keep the eight-epoch diagnosis outside the Gate A table.

Report one-vs-rest sensitivity and specificity plus scenario PPV at 1%, 3% and 5% focal-class prevalence. For each PPV scenario, allocate the remaining prevalence equally to the two other classes, and calculate false-positive rates separately for those two classes. These are illustrative scenarios, conditional on stable per-class errors. Report seed SD separately from class-stratified sequence bootstrap CI. Do not estimate clinic or school PPV. Gate D is a two-day spike on the three members only, with preregistration and each person's written consent before recording. Keep artifacts local and leave outside-team recording pending faculty approval and signed consent. See the [review and spike protocol](../results/2026-12-12/research_review.md).

### Research follow-up (2026-12-12)

Archive short-run metrics, validation thresholds and held-out predictions under `results/`. Use the same three seeds and a locked validation rule for each planned Tab 1 comparison. Continue the official Gate C comparison after the NB3 output audit. At Phase 4, the optional `--fold-evidence` mode collects fold outputs for participant-level bootstrap while keeping the existing metric path. Replay latency uses existing videos and development images on the four-logical-core laptop. Live webcam and web measurements require the integrated path and the appropriate approval before recording people. Gate D is optional and capped at two days. [Local research review](../results/2026-12-12/research_review.md)

### Phase 3 local acceptance evidence (2026-12-12)

Local audit, Tab 2 rules and ONNX regressions passed 25/25 in the PyTorch/ONNX environment. The base environment passed 19 with six dependency-related skips.

NB3 `phanphat/11-12-nb3` completed after the historical recovery check. The current artifact is `PARTIAL_EXPORTED` and deployment acceptance remains open.

The archived HRNet recovery export was profiled in ONNX Runtime 1.32.0 CPU, batch 1, four ORT threads and four OpenCV threads. Twelve AASCE development images outside the frozen holdout yielded 24 timed runs after three warmups. Diagnostic timings in ms/image (median / p95): border redaction 7.53 / 14.81, image quality 46.79 / 71.43, CLAHE and resize 15.48 / 19.27, ONNX 411.26 / 509.88, decode 0.11 / 0.17, film scope and Cobb 3.41 / 7.38, total 483.97 / 648.54. Inference was forced for profiling even on two quality-rejected calls. Disk and web were outside the timed scope. The recovered model exceeds the 35 ms budget in ONNX alone. This is a diagnostic reference for the older checkpoint. The synthetic border-redaction test and the whole-image laptop profile use different inputs.

Current Ablation 2 compares clean, simulated recapture and the same simulated recapture plus CLAHE using a single checkpoint trained with phone augmentation. The paired recapture comparison estimates the inference-time CLAHE effect in this technical simulation. The benefit of training with augmentation remains UNVERIFIED until a matched clean-training arm runs with the same split, architecture, seeds and evaluation inputs.

#### NB3 output acceptance sequence

1. Download the completed notebook output into `results/<run-date>/<notebook>/`, using a new run directory for each rerun. The local `results/README.md` indexes the available exports, checkpoints and reports. Keep the Kaggle log, diagnostics ZIP, JSON, ONNX and available checkpoints. Run `python scripts/audit_tab2_local.py --archive <nb3-folder> --output <new-audit-json>`. The audit hashes package members and direct files, checks matching copies, and summarizes declared status, parity, metrics, candidates and seed/fold coverage. The historical NB3 report was inspected as INCOMPLETE with 15 HRNet fold runs and a logged export parity failure. The recovered ONNX is benchmarked separately.
2. For a valid current-run export, run the same tool with `--model <tab2_xray_68lm.onnx> --output <new-laptop-json>`. Compare its per-stage timings against the recovered-HRNet reference. Audit output is evidence for review. Phase acceptance requires the documented comparator, metric and runtime checks.
3. If the run fails, use the candidate errors and checkpoint list to choose the smallest rerun. If the run exports partially, record available results and complete only missing comparators. Compare augmentation training arms later under matching evaluation inputs.

## Verified run status (2026-12-12)

**Phase 2 / Gate A: PASS for the frozen sequence benchmark and laptop Pass 2 scoring.** Kaggle NB2 `phanphat/11-12-nb2` at `4000ddc` selected ST-GCN-lite on internal validation. Test Macro-F1 was 0.4759 ± 0.0774 sample SD across three seeds on the 595 fit / 149 validation / 749 test split, above the 0.239155 acceptance floor, with positive recall for every class in every seed. Trained ONNX parity max absolute error was 3.815e-6. Local ORT 1.32.0 on the four-logical-core laptop measured 1.45 ms median, 3.42 ms p95 and 22.81 ms max per clip from stored keypoints to screening result (30 validation clips, 10 per class, 90 timed calls, 10 warmups, 4 ORT threads). Offline file replay now measures pose extraction. Live capture and web timing are Phase 5 measurements. Participant independence remains UNVERIFIED.

**Phase 3 / Gate C: open.** Kaggle reported `COMPLETE` for `phanphat/11-12-nb3` on 2026-12-12. The local audit verified a `PARTIAL_EXPORTED` HRNet artifact with decoded parity passing. The two custom SimCC implementations leave the official architecture comparison incomplete. The trained HRNet exceeds the laptop latency budget.

**Phase 4 / Tab 3: GPU evidence collected, Cross-View unresolved.** NB1 `phanphat/notebook4dca1eb60d` has 130 validly structured cache files across 65 recordings and two views, with 372,769 valid of 372,980 decoded frames and zero empty views or nonfinite values. NB4 `phanphat/11-12-nb4` at `667ff40` exported Residual MLP (logged parity 3.815e-5, finite local ORT output). On Gate B inputs, LOSO MAE improved 18.14° → 9.30°, while Cross-View MAE was 18.14° → 18.19° and all-rep Macro-F1 fell 0.4973 → 0.4635. Calibrated effects by held-out camera direction remain UNVERIFIED. Real-laptop offline replay measured the calibrator stage at 0.29 ms median and 0.37 ms p95 per frame.

### Phase 3 local acceptance task (2026-12-12)

Entry: Phase 2 PASS and NB3 training in progress. Permitted changes: `scripts/audit_tab2_local.py`, its focused tests, and the five governance documents. Read archived run files and development images, write reports only to a separate local path, and preserve NB3 outputs. Exit: exercise recovered HRNet, missing/failed/partial artifact cases, record four-thread laptop stage timings, clarify Ablation 2, and pass Tab 2 tests plus `verify_docs.py --stage all`. Gate C acceptance remains based on the specified comparator and deployment criteria.

### Phase 2 post-gate research audit (2026-12-12)

Entry: user requested diagnostic re-evaluation of archived NB2 and explicitly retained the locked Gate A. Allowed files: `scripts/audit_tab1_research.py`, its tests, docs verifier's explicit rev-7 input allowance, and local governance docs. Write run outputs below `results/`. The short CPU run reuses existing ST-GCN-lite and compact DRF code. Full training stays on T4.

Freeze before measuring predictions: three seeds 42/43/44, eight epochs, existing 120-frame preprocessing, Gate A weighted cross-entropy and augmentations, AdamW 1e-3 with 1e-4 decay, batch size 32 and validation Macro-F1 checkpoint selection. Compare ST-GCN-lite and the local compact DRF on the official 595/149/749 partition. For the group sensitivity comparison use ST-GCN-lite, the same recipe, 3-fold GroupKFold outer predictions and inner 5-fold GroupKFold, selecting the first inner partition with all three classes on both sides without score-based search. The changed test composition and training size mean the delta is descriptive. No gate candidate or threshold changes.

Groups are hypothetical. For COCO-17 edges (5,6),(11,12),(5,11),(6,12),(5,7),(6,8),(7,9),(8,10),(11,13),(12,14),(13,15),(14,16), take the median 2D bone length over frames with both endpoint confidences >=0.5. Require >=30 frames per edge. Divide each median by the geometric mean across the 12 edges, then take logs. Use complete-linkage Euclidean distance divided by sqrt(12), cutoff log(1.06). Incomplete signatures are singletons. Freeze IDs/fold memberships before training. No class labels enter the grouping rule.

Risk–coverage uses five requested validation coverages 50/60/70/80/90%, plus a no-rejection reference. For each seed and setting, lock the corresponding confidence cutoff using validation order statistics before test inference. Separately apply the existing runtime thresholds (max probability >=0.45 and entropy <=1.05) as an unchanged reference. CI: 1,000 percentile bootstrap resamples with seed 2026. Official split uses class-stratified sequence bootstrap and suffixes the CI as descriptive; pooled group-fold estimates use whole-cluster bootstrap. Share bootstrap draws across seeds for each point and average seed metrics for each draw. Report sample SD across seeds separately.

Exit: 15 local samples checked, split hashes, three-seed matrices and curves, reference baselines, grouping diagnostics, test/docs verification. Proceed to read-only Tab 3 and latency evidence checks after Phase 2 audit. No collection from people or new models/data.

### Diagnostic evidence tasks (2026-12-12)

The user's audit permits measurement-only work alongside the model results. Phase 3 permits profiling the archived HRNet through the runtime entry point. Phase 4 permits raw REHAB24-6 strata and optional held-out rep evidence in `train_tab3_cloud.py`. The raw audit does not train or use the all-subject exported calibrator as validation evidence. Model training, fold selection, gates and deployment artifacts remain unchanged by the optional evidence path. CPU replay uses existing approved clips and does not capture webcam footage from people. Verify by known rep-statistics tests, Tab 2/3 runtime tests and docs verifier. Gate D remains optional and requires direct approval before collecting data from people.

## Active phase checklist (2026-12-12)

| Owner | State | Next action | Completion evidence |
| :--- | :--- | :--- | :--- |
| Member A | Phase 2 closed | Keep the verified NB2 export as the reference artifact. Review fixed runtime abstention settings during Phase 5. | Gate A quality PASS, parity 3.815e-6, Pass 2 laptop max 22.81 ms/clip, 22 Phase 2 tests passed. |
| Member B | Phase 3 active, NB3 partial output audited | Audit outstanding official comparators and use the archived 4-thread laptop benchmark to assess the trained export against the current deployment budget. | Approved comparator sweep with patient-grouped 384/97 protocol, parity <=1e-4, applicable latency requirements and redaction/gatekeeper tests. |
| Member B | Gate C comparator work pending | Audit existing NB3 output first. If it is partial, complete the official RTMPose-s/m comparator head and run only missing or affected candidates. Select on 384-pool CV, then evaluate on the frozen 97 holdout. | Provenance and comparable CV reports for the specified candidates, plus trained export and holdout evidence. |
| Member C | NB1 cache verified, NB4 diagnostic result available | After Phase 3 closes, verify calibrator laptop latency and safety. Rerun the locked NB4 protocol with fold outputs for c17→c18/c18→c17, subject, exercise and rep. Use paired subject bootstrap for uncertainty. | Direction and exercise diagnosis, 15-rep MoCap mask audit, all/clean rep F1, parity <=1e-4, laptop calibrator <2 ms/step and safety tests. |
| Member C | NB4 fine-tuning conditional | Make one targeted attempt after diagnosing the failure. Select using inner subject-held-out validation within the outer training split. Compare the result to raw on the same outer folds. Bring supported camera scope for team review if Cross-View MAE or rep F1 worsens again. | Paired Cross-View results and a recorded decision about supported camera settings. |
| Team | Phase 5 pending | Start platform integration after all phase exit gates close. | Measured end-to-end laptop <35 ms/frame and the planned technical volunteer checks. |

The dated retry and preflight sections below are historical. Use the active checklist for the next action.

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



- [x] Actual Notebook01 cache verified, tail clipping recorded, all repetitions retained.
- [x] Actual Notebook03 trained HRNet checkpoint recovered; export parity passes on random and real-image inputs.
- [x] Email route cancelled by user; sequence-level protocol enabled with explicit interpretation limits.
- [x] Short GPU training-memory probe implemented and wired before Notebook03 full training.
- [x] User accepted available metadata: freeze 595/149/749 sequence protocol; no synthetic subject mapping.
- [ ] Run the short probe on T4 and record peak VRAM; local CPU checks do not close this item.
- [ ] Complete official Gate C architecture/CPU acceptance, then enter Notebook04 training under the locked phase order.

## Historical training recovery checklist (2026-12-11)
This is the resolution plan, not a declaration that missing evidence is verified. Execute sequential maintenance: Phase 2 protocol decision, Phase 3 fixes/acceptance, Phase 4 training. Tab1 protocol is now enabled; no external metadata response is awaited.

| Priority / status | Item and owner | Next concrete action | Evidence that closes it | Contingency / decision point |
| :--- | :--- | :--- | :--- | :--- |
| P0 / protocol enabled | Tab1 sequence evaluation — Codex | Use frozen595/149/749 partition with validation-only selection; Notebook02 needs no subject mapping. | Manifest source hash, membership, class counts and no sequence-ID overlap verified locally. | Participant independence is not established; restrict thesis conclusions to sequence-level evaluation. No email request. |
| P0 / technical recovery complete | Recover Notebook03 HRNet — Codex | Identified phanphat/notebook65a5cd1486 from actual notebook source. Retrieved actual hrnet_w18_best.pt (45454701 bytes); strict-loaded and re-exported. Random parity 1.1920928955078125e-06, three real-image errors <=2.467632293701172e-05. Recovery report in ignored local cache. | Compatible trained state loaded; actual-checkpoint ONNX parity <=1e-4 on real image inputs; recovery report retained. | If checkpoint absent/incompatible, retrain corrected augmentation pipeline. Recovered old weights are for technical export recovery, not corrected final metrics. |
| P0 / implement now | Detect T4 OOM before full CV — Codex | Add --gpu-preflight: two complete AdamW steps at requested batch size, matching AMP, finite gradients and allocated/reserved peak VRAM; run automatically in Notebook03 before full training. | T4 test completes both steps and writes GPU model/batch/peak-memory report; no OOM. Local CPU-path checks are labeled CPU-only. | If batch8 fails, test batch4 then batch2 in the short probe and lock a common measured batch before full CV. Never rerun the whole sweep blindly. |
| P1 / implementation pending | Official Gate C comparators — Codex | Replace legacy custom SimCC comparators with source-audited official RTMPose-s/m implementations and a 68-point head; check architecture provenance, loss/backward and ONNX contract. | Actual official backbone/head configs verified and trained under frozen folds; no custom CNN represented as RTMPose. | If integration misses the agreed implementation slot, seek explicit team/GVHD approval for HRNet primary + YOLO baseline protocol; do not silently alter Gate C. |
| P1 / measured acceptance pending | CPU budget — Codex + actual office laptop | Benchmark trained export at 4 threads, batch1, including preprocessing/decoding. Profile approved candidate/input-size and INT8 options on train/CV data only. | Actual laptop meets specified latency with CV accuracy trade-off recorded; trained-checkpoint parity passes. | If no candidate passes, present measured accuracy/latency options for a scope decision; do not loosen 35 ms silently. |
| P1 / data complete, waiting phase entry | Notebook04 — Codex | Keep verified 130-view cache and documented tail clipping; after Phase3 Exit Gate, short GPU check then full three-seed LOSO/Cross-View run. | GPU report, calibrated-vs-raw MAE/RMSE, rep F1, exported trained parity and laptop latency. | Preserve per-run diagnostics/checkpoints; investigate failed short probe before restarting full training. |

### Approved sequence-level protocol
The user declined author contact and accepted the released metadata. Use the frozen split above without waiting for a mapping. Keep dataset and model scope unchanged. Report participant independence as an accepted limitation, never as verified.

### GPU probe implementation lock
Entry: current Phase3 model/data contracts and source audit already read. Allowed files: scripts/train_tab2_cloud.py, notebooks/03_tab2_xray_gate_c_gpu.ipynb, tests/test_tab2_onnx.py and the five governance docs. Probe uses existing candidate models only, optimizer-state allocation (two steps), no holdout selection, no full cloud run launched by this edit. Exit: CPU-path regression and no-CUDA guard tests, notebook syntax, docs verifier; actual T4 VRAM remains pending until probe runs on T4.



All team tracks (**Member A**, **Member B**, **Member C**) and AI coding agents (**Antigravity** planning + first-baseline; **Codex** fixes/finetuning + testing) follow these gated workflows strictly under [AGENTS.md](../AGENTS.md) and the single canonical Phase plan [POSEBALANCE_MASTER_PHASE_PLAN.md](superpowers/plans/POSEBALANCE_MASTER_PHASE_PLAN.md).

---

## 0. Live Phase & Gate Status Ledger (Doc-First Rule 9)

**Execution Order (`Gate != Chronological Phase`):** `Phase 0` → `Phase 1 (Gate B)` → `Phase 2 (Tab 1 / Gate A)` → `Phase 3 (Tab 2 / Gate C)` → `Phase 4 (Tab 3)` → `Phase 5 (Platform & Optional Gate D)`. Work strictly one active Phase at a time; never write code before updating specs and never close a Phase without syncing all core docs and passing `verify_docs.py`.

| Phase | Track / Gate | Status | Key Verified Evidence / Exit Gate |
| :--- | :--- | :--- | :--- |
| **Phase 0** | Governance, `.venv` `3.12.10`, 3-Dataset Deep EDA & Frozen Splits | **`DONE` (EDA & Split Lock Verified — Zero Feature Code)** | `splits/Scoliosis1K_118.json` (`744/749`), `splits/aasce_group_splits.json` (`384/97`, `0` leak), `splits/rehab24_splits.json` (`10` LOSO, `30fps` sync), `splits/eda_summary.json` |
| **Phase 1** | Shared Vision Core (`src/core_vision/`) — **Gate B** | **`DONE` (`Gate B Locked`: `MediaPipe full_max640_p1` vs measured `RTMPose-t/s`)** | `splits/gate_b_comparison.json` (`full_p1`: `20.716 ms` mean, `28.347 ms` p95, `48.271 FPS`; vs `RTMPose-t/s` `K=1` `80 ms` / `K=5` p95 `77–95 ms`) + `person_tracker` + `QualityGate` + `RTMPoseOnnxRunner` (`22/22` pytest `[PASS]`) |
| **Phase 2** | Tab 1 / Gate A | **PASS** | NB2 ST-GCN-lite, sequence quality PASS, laptop scoring and 22 Phase 2 tests PASS. |
| **Phase 3** | Tab 2 / Gate C | **CLOSED, PASS** | HRNet-W18 FP32. Approved static p95 budget verified in three sessions and pooled. |
| **Phase 4** | Tab 3 / LOSO and Cross-View | **`CLOSED` — FT-1 acceptance package** | Full-cohort refit seed 42 parity/safety PASS; one-thread calibrator p95 `< 0.682 ms` across three sessions; one-shot directional Cross-View target met with reused-rep/CI caveat. Phase 5 owns webcam→UI and WebApp default integration. |
| **Phase 5** | Web Platform (`web/` + `src/advisor/`), Academy & Solo Local `n = 1` (`20–30` deferred / `UNVERIFIED`) | **`BASELINE LOCKED` (`0d8d278`, `Branch 5C OPEN`)** | FastAPI + Vanilla JS + Academy 4-2-6 breathing pacer + 6 REHAB24-6 cards + GitHub Pages `_site/` (`237 passed, 0 failed, 9 skipped`, `6/6` Phase 4 locks); `Branch 5C` webcam `< 35 ms` gate remains `OPEN` |
| **Phase 6** | Video/GIF-First Academy & Core Mobility UX (`Hybrid 2027`) | **`EXIT_GATE_PASSED`** | Embedded existing 10 `.webm` loops + generated `< 300 KB` offline 360° breathing & early-sign loops (`AcademyMediaSlot` + `IntersectionObserver` + `prefers-reduced-motion` + `_site/` parity) |
| **Phase 7** | AI Model Finetune & Calibration v2 | **`IN_PROGRESS`** | Close `Branch 5C` latency, Tab 3 Cross-View/rep GT, Tab 1 domain/prior shift calibration, Tab 2 native heatmap-entropy ONNX |
| **Phase 8-Tab1** | Tab 1 Screening Upgrade (`A2` 3-Seed Ensemble & OOF Calibration) | **`CLOSED — MODEL FROZEN`** | Kaggle `A2_3class_balanced_sampler` (`595 FIT / 149 VAL / 749 TEST`), `T = 1.0`, SHA-bound `VAL` threshold `0.7740661849134934`, `TEST_SET AUROC = 0.8340` (replacing `0.8134`), binary UI/PDF without `%` (`models/tab1_gait_a2_p8_v1.onnx`) |
| **Phase 8-IRB** | Clinical Validation & Human-in-the-Loop IRB | **`PLANNED / UNVERIFIED`** | Hospital IRB paired RGB + Scoliometer + 3D surface + indicated X-ray study; Orthopedist-approved Core Mobility HITL loop & school-health orientation (`UV-D4`) |
| **Phase 9** | Production Cloud Deploy & Observability | **`PLANNED / UNVERIFIED`** | `Dockerfile`/`Caddyfile` auto-HTTPS, PostgreSQL (`DATABASE_URL`), RAM-only X-ray privacy, clean-checkout CI/CD |

**Pragmatic Sync Tiers (Rule 9):**
- **Tier 1 (Instant Mandatory Sync):** After finishing ANY Phase/Branch milestone, adding/changing a JSON schema contract, changing a frozen split/license status, or recording a Gate benchmark → immediately update `CONTEXT.md`, `TECH_ARCHITECTURE.md`, `EXPERIMENTS_AND_METRICS.md`, `WORKFLOWS.md`, and `POSEBALANCE_MASTER_PHASE_PLAN.md` in the same session → run `python scripts/verify_docs.py --stage all`.
- **Tier 2 (Fast Local Lab Iteration):** While iterating internal bugfixes or hyperparameters inside a single Phase's permitted files, pass unit tests cleanly and roll up the verified result to all 5 docs at Branch/Phase closure.

**Realistic 7-Day Sprint Split vs. Post-Week-1 Scientific Thesis Closure:**
- **Week 1 (7-Day MVP Target):** Complete `Phase 1 (Gate B)` + 3-Tab Web Platform Prototype (`FastAPI + WebSocket + Smart Mirror Chart.js + OpenCV PII + Rule FSMs + fpdf2 PDF`) + Colab/Kaggle T4 Training Scripts (`requirements-cloud.txt`) + 1 baseline ONNX export per tab for verified E2E demo.
- **Week 2+ (Scientific Validation & Capstone Defense):** Execute multi-backbone Gate `A/C` 5-Fold/10-Fold CVs & all 4 Ablations (`T4` runs), confirm external `Zenodo 4413665`/`AASCE` licenses & Grand Challenge `128` response, recruit & test `20–30` volunteers with `Informed Consent`, and optionally run `Gate D`.

---

## 1. Workflow A — Real Laptop Probe & Dataset Audit (Phase 1 evidence and Phase 2 acceptance)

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
- **Tab 3 Calibration & Guardrails:** Verify zero Transformer layers, zero axial rotation outputs (`axial_rotation_predicted == false`), neutral AAFP Cobb referral policy (unscreened `UNSCREENED_NORMAL`, `< 20°` `NORMAL`, `>= 20°` / urgent review note `>= 40°` `SPECIALIST_REFERRAL_ADVISORY` displaying holdout `p90 |AE|` `cobb_uncertainty_deg = 14.15°` and tier-shift notice `"có thể lệch một bậc; lệch >= 2 bậc 2/97 ca"`, never `"± 6.94°"` confidence-interval wording, with mandatory user `acknowledgement_required` and zero red/yellow alarms or AI Cobb hard lock — leaving `CHEST_INCOMPLETE` `forward_blocked` intact), `Yoga` deep twist warnings, deterministic Vietnamese `template fallback` PDF report + local `SpineProfile` Tab 1 ↔ Tab 2 reconciliation consistency, and downstream F1 evaluation across `1,072` reps.

---

## 4. Workflow D — Doc & Proposal Sync Gate

Run after any structural edit, JSON contract update, or Phase transition:
```powershell
python scripts/verify_docs.py --stage all
```
*(Note: `verify_docs.py` enforces structural invariants, required/forbidden terms, banned `cm`/`mm` units, JSON syntax, and split file presence ONLY — it is NOT a semantic scientific or legal license audit; human/agent verification of dataset claims and licenses remains mandatory.)*

### Workflow E — Kaggle Execution & Quota-Safe Ordering (`Gate A` + `Gate C` + `Tab 3`)

The commands below document reproducibility. Follow the active checklist for the run order. Reuse the archived NB1 cache and NB2 export. Review NB3 outputs before starting another run.

Ready-to-import thin-wrapper notebooks live in `notebooks/` (`01_rehab24_extract_gate_b_cpu.ipynb`, `02_tab1_gait_gate_a_gpu.ipynb`, `03_tab2_xray_gate_c_gpu.ipynb`, `04_tab3_calibrator_gpu.ipynb`) invoking the tested scripts below directly via `subprocess.run(..., check=True)` with `/kaggle/input` auto-discovery.

All 4 scripts resolve `splits/` and `models/` relative to repository root (`REPO_ROOT`) and force legacy ONNX `opset=17` (`dynamo=False` when available on PyTorch 2.5+), failing loudly if export fails. To save GPU quota, run `extract_rehab24_gate_b.py` first on local CPU or a **free CPU-only Kaggle session** (`130` MP4s = `373,066` frames; `--resume` safe), then execute training cells sequentially in a **GPU T4** notebook (`--data-root` overrides default `dataset/` paths for `/kaggle/input/...`):
```bash
pip install -r requirements-cloud.txt
# Step 0 (CPU-only session or local CPU to save T4 GPU quota):
python scripts/extract_rehab24_gate_b.py --workers 4 --resume --data-root /kaggle/input/rehab24-6

# GPU T4 Session (run in independent cells per tab):
python scripts/train_tab1_cloud.py --validation-unit sequence --epochs 30 --batch-size 32 --data-root /kaggle/input/scoliosis1k-pose/Scoliosis1K-pose-pkl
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
| **Week 5 – Week 6** | **Phase 4 (`Tab 3` `REHAB24-6`)** | **Member C:** Run `Gate B` winner across `130` `REHAB24-6` `30fps` MP4s (mask `15` erroneous), train causal residual calibrator (no Transformer, `LOSO` & `Cross-View`) vs Oracle-2D (`Ablation 3`) → `tab3_angle_calib.onnx`, build `6`-exercise FSM + `1,072`-rep `F1` eval + AAFP neutral referral guardrail | **Phase 4 Exit:** ONNX parity `<= 1e-4`, `Rep F1` benchmarked, AAFP referral + `CHEST_INCOMPLETE` safety tests passing. |
| **Week 7 – Week 8** | **Phase 5 (`Web Platform`, Volunteers, Optional `Gate D` & Final Cloud Deploy)** | **Member C + Team:** Build local product first (FastAPI + Vanilla HTML/CSS/ES JS + `Chart.js`, WebSocket `1-frame-in-flight` JPEG `640`, 3-Column UI, Two-Pass pipeline, Guest-first + optional login `SpineProfile` via `DATABASE_URL` SQLite→Postgres with zero raw X-rays stored, `10` offline `480×480` `.webm` Anatomy Loops, `fpdf2` Vietnamese PDF + offline-first `template fallback` / optional `GEMINI_API_KEY`), `20–30` volunteer technical trial, optional post-core `Gate D` pilot; **Final Step (Branch 5E):** containerize (`Dockerfile` + `Caddy` HTTPS) for **Oracle Cloud Always Free** (`ARM64` primary) / **Hugging Face Spaces** (zero-card fallback) + **Supabase/Neon** Postgres | **Phase 5 Exit:** `< 35 ms/frame` Pass 1 local laptop E2E demo verified + volunteer tables + optional `Gate D` locked; Docker Cloud deploy + `wss://` verified last (`UNVERIFIED` until deployed). |
| **Week 9 – Week 10** | **Consolidation & Defense** | **All Members (A, B, C):** Consolidate metrics with `95% CI`, finalize clinical disclaimers & `Scoliosis1K` compliance, finish thesis report & defense slides | `python scripts/verify_docs.py --stage all` + full `pytest` `[PASS]` by **Week 10**. |


### Targeted retraining repair (2026-12-11)
Authorized maintenance scope: repair Phase 2 Tab 1 training first, then audit/fix Phase 4 Tab 3 independently in this session; no new datasets/models. Entry: existing contracts and cached split files. Allowed files: scripts/train_tab1_cloud.py, tests/test_tab1_onnx.py, notebooks/02_tab1_gait_gate_a_gpu.ipynb; then scripts/train_tab3_cloud.py, tests/test_tab3_onnx.py, tests/test_tab3_rules.py, notebooks/04_tab3_calibrator_gpu.ipynb. Exit: forward/backward/shape checks in Python310, both smoke commands, four requested pytest files, verify_docs --stage all. No GPU metrics or readiness claim before evidence; subject identity mapping remains UNVERIFIED and must gate subject-disjoint training. Exclude old untracked ONNX/results and all dataset/.venv files from commit.


Retraining repair (2026-12-11, Phase 2): temporal-bin/velocity DRF research variant and real COCO-17 spatial graph + temporal convolutions replace flattened CNN comparators; these are compact research variants, not claimed reproductions of published architectures. Internal validation selects checkpoints/seeds and Gate A candidate; default internal validation is sequence-stratified under the current protocol; real participant grouping is optional and not established. Test cannot select seeds; test metrics only veto acceptance: mean Macro-F1 must exceed train-majority test baseline and every seed must have nonzero class recalls. Both Ablation 1 arms use all configured seeds (default three), with t-based 95% CI for three seeds. Normalization remains identical at training/inference. New GPU accuracy, ONNX parity and laptop latency remain UNVERIFIED until run.


Phase 4 targeted audit repair (2026-12-11): Notebook 04 resolves nested cache ZIPs and checks exact 65 c17 + 65 c18 recording names. Training excludes invalid cached frames as well as all 15 erroneous MoCap intervals; metrics report all/clean view-repetition F1 separately with abstentions. Cross-View now uses 10 held-subject folds in each direction (20 fits/seed), explicitly different from within-subject camera transfer. Validate subject/recording separation before every fit. Transfer only minibatches to GPU, release fold models and CUDA cache, reset eval after ONNX export. Local verification pending; GPU improvement, export parity and deployment latency UNVERIFIED. Full source-bundle host RAM and full 3-seed T4 runtime remain UNVERIFIED; no automatic Kaggle quota guarantee.


Local verification (2026-12-11): Python310 forward/backward/shape PASS for Tab1 DRF (427043 params), CTR-GCN-lite (440341), ST-GCN-lite (436915), and Tab3 residual_mlp (163418), causal_tcn (29961), small_gru (42825); Tab3 masked minibatch training PASS. Both .venv smoke commands PASS (Tab1 744/749; Tab3 1072/15/1057, Oracle MAE 11.191047668457031 degrees / RMSE 19.237756729125977 degrees). Requested pytest initially failed because tests/test_tab3_rules.py was absent; added deterministic boundary/locking regression tests. Latest four-file suite: 23 passed, 2 parity tests skipped (.venv lacks torch); --basetemp=.pytest_cache/tab13_tmp avoids restricted system-temp access. Notebook04 nested cache ZIP discovery + raw-folder ZIP staging tested with synthetic filenames, not the actual Kaggle cache contents. Repo/docs search reconfirms no verified Scoliosis1K subject map; README calls folders Identity but 1493 sequence IDs vs 1050 reported subjects cannot establish grouping. Historical subject-map blocker superseded by the current approved sequence-level protocol. New trained-model ONNX parity, CPU deployment latency, full T4 training runtime/results remain UNVERIFIED. Tab3 primary data/cache are checked before training; within-subject Cross-View numbers are not comparable with the new subject-disjoint protocol.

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
Notebook01 output retrieved using the user-supplied kernel phanphat/notebook4dca1eb60d. Cache ZIP: 31855068 bytes, SHA256 7a72d16e478712f3ea3a1feb716a3b5b7cc1c1202daf8669745b070d65e11c15, CRC PASS; 130 NPZ = 65 c17 + 65 c18, exact expected recording IDs, all required shapes valid, zero NaN/Inf, binary masks, zero_valid=[]; 372980 decoded frames, 372769 valid. Manifest: 30fps, c18 extra rotation 0, 130 entries. Indexed alignment preflight against original 3D/segmentation PASSED both Gate-B and Oracle: 10 subjects, 10 LOSO + 20 subject-disjoint Cross-View folds, all 2144 view-reps (1072*2) retained including 2114 clean view-reps (1057*2); all 15 erroneous repetitions masked in both views. Gate-B clips 6 view-repetition tails: PM_117a rep9 (2 frames/camera), PM_045 rep8 and PM_103 rep24 (1 frame/camera). Oracle clips PM_117a rep9 by 1 frame/camera. Earlier zero-boundary-mismatch claims are superseded; min-length handling is verified, timestamp-level/clinical synchronization is not established by these checks. The nominal 373066 source-frame count must not be confused with decoded cache count. Actual cache/report audit files remain in ignored cache/TEMP, never dataset redistribution. Notebook04 has VERIFIED data preflight for this cache; GPU training outcomes and end-to-end latency remain UNVERIFIED. Mapping search failed to locate a real participant table in the seven local ZIP catalogs or four official OpenGait partitions (only TRAIN_SET/TEST_SET sequence lists); papers [1]/[2] confirm multiple sequences per participant. The former subject-disjoint training blocker is superseded by the current sequence-level protocol; do not construct synthetic subject IDs.

Artifact-audit verification: relevant Python310 Tab1/Tab3 suite 28 passed, zero skips (4 exporter warnings); actual Gate-B+Oracle preflight confirms complete 2144 view-reps and masks, with reported tail clipping. Acceptance baseline and smoke/report text now consistently distinguish train-majority 0.142707 from test-majority oracle floor 0.239155. Stage-all documentation verification PASS. No new full GPU training has been executed.




Action closure plan (2026-12-11): WORKFLOWS and Master Phase Plan now contain a prioritized resolution checklist with owner, next action, exit evidence and contingency; prepared anonymized-mapping request (draft only; no email sent), a proposed 2-working-day decision point after sending, and an explicitly unapproved sequence-level exploratory fallback. Subject-disjointness is not waived. Notebook03 identified as phanphat/notebook65a5cd1486; trained checkpoint output retrieval is in progress. Added --gpu-preflight and automatic Notebook03 two-step AdamW/AMP probe at batch8, recording allocated/reserved/total VRAM and device name to gate_c_gpu_preflight.json before full CV. CPU helper paths are explicitly labeled CPU-only; lack of CUDA cannot become GPU VERIFIED. No new cloud training has been launched by these changes. Official RTMPose integration and measured trained-model CPU acceptance remain owned implementation/measurement tasks, not passive audit flags.

GPU-probe refinement: count two successful AdamW updates, allowing at most ten AMP scale-adaptation attempts; record attempts/skips instead of treating normal GradScaler warmup overflow as an immediate model failure. CPU path must complete exactly two finite updates; actual VRAM is never inferred from the CPU test.


Trained-artifact recovery closed (2026-12-11): located actual HRNet checkpoint in Notebook03 phanphat/notebook65a5cd1486 output. Downloaded checkpoint 45454701 bytes, SHA256 5351c78693e356609facf94c26b7ef76dd0eaa3662c771825fd122a8ac4bcdb6. Strict compatible state load and current decoder-embedded export PASS: random-input max_abs_diff 1.1920928955078125e-06; three real train-image parity errors [1.3113021850585938e-05,1.2874603271484375e-05,2.467632293701172e-05], all <=1e-4. Recovery report/model live in results/historical/nb3-hrnet-recovery/, not committed or copied over final production artifact. This closes technical trained-checkpoint export recovery; old augmentation/metrics are still not corrected final training evidence. The recovered-model CPU diagnostic was 404.48444 ms/image at four ORT threads, which FAILS the 35 ms budget for this configuration; resolution/approved-backbone/quantization profiling is now an explicit action with CV accuracy checks, not a claim of acceptance. Do not repeat an expensive full HRNet sweep as a substitute for that latency decision. The top of WORKFLOWS and Master Phase Plan contains the current executable checklist and fallback approval path.

Notebook03 now defaults to RUN_FULL_TRAINING=False: Save & Run All collects CPU/export and actual two-step GPU memory evidence, then packages tab2_preflight_outputs.zip without launching full CV. The notebook labels this PREFLIGHT_ONLY; after the report and architecture/latency checklist are reviewed, explicitly set the flag True to run full training. This operational switch prevents spending the whole T4 session to discover a startup/memory issue. Syntax and no-training guard verified locally; T4 execution itself remains the next measured action.

Resolution-plan verification: two dedicated Python310 probe regressions PASS (CPU-only status/optimizer-state path and missing-CUDA rejection); Notebook03 cells compile and preflight-only mode verified not to launch full training. Documentation stage-all and diff whitespace checks PASS. No email sent, no fallback protocol applied, and no T4 job launched in this session. Those are explicit next actions/approval decisions in the checklist rather than implied completed work.


### APPROVED CURRENT TAB1 PROTOCOL — sequence level (2026-12-11)
User explicitly accepts missing participant metadata and rejects email requests. Supersedes prior mandatory subject-map/fallback-wait instructions. No email will be sent. Phase2 allowed files: scripts/train_tab1_cloud.py, notebooks/02_tab1_gait_gate_a_gpu.ipynb, tests/test_tab1_onnx.py, splits/Scoliosis1K_sequence_validation.json, five governance docs. Keep official 744/749 sequence partition unchanged; stratify 20% of TRAIN_SET per class with fixed NumPy RNG seed2026 into 595 fitting /149 validation, leave749 test untouched. Freeze IDs/class counts in committed split metadata. Choose checkpoints/seeds/candidate by validation only, run all3 seeds/ablations and existing quality floor. Default evaluation unit is sequence; participant-independent/clinical generalization is NOT established, not a training blocker. Optional real-subject mode remains available when genuine metadata exists. Exit: deterministic split/coverage/no-ID-overlap tests, synthetic training without map, smoke test, notebook syntax and docs verifier. No dataset replacement or extra DL model.


Sequence-protocol verification (2026-12-11): local frozen manifest matches official source SHA256 and indexed labels; 595 fit (477/59/59),149 validation (119/15/15),749 untouched test; zero sequence-ID overlap. Synthetic one-epoch DRF training completed all3 seeds and all4 stress evaluations without any subject map; selected seed matches validation argmax. Four-file Tab1/Tab3 suite: .venv27 passed/3 skipped (torch absent); Python310 with isolated ONNX/ORT30 passed/zero skips,6 exporter warnings. Tab1 smoke PASS; Notebook02 code-cell syntax PASS and explicit CUDA guard enabled. Documentation verifier all5 stages PASS. These checks verify implementation and sequence membership, not participant independence or new GPU accuracy. Notebook02 is ready for a sequence-level Kaggle GPU run; participant-level independence remains UNVERIFIED and no metadata email is planned.


### Phase 2 reporting-only maintenance lock (2026-12-11)
Entry: user requests mean +/- sample SD and an explicit optimization-seed CI caveat for Notebook02. Allowed files: scripts/train_tab1_cloud.py, notebooks/02_tab1_gait_gate_a_gpu.ipynb, tests/test_tab1_onnx.py and five governance docs. Preserve frozen595/149/749 IDs/hash, seed2026 split, three training seeds, models, losses and validation-only selection. Extend existing summary dictionaries with sample SD (ddof1), n and CI interpretation while retaining mean/ci95_half keys. Notebook displays mean +/- SD and labels CI separately. Fewer than2 runs cannot estimate SD/CI. Exit: known-value statistics regression, synthetic training report checks, notebook display execution/syntax, Tab1/Tab3 tests, smoke and docs verifier. Do not overwrite/stage old FAIL results or trained ONNX. Commit/push reviewed code and docs only.


### Phase3 direct-full-run maintenance lock (2026-12-11)
User explicitly requests Save & Run All to launch full training without standalone preflight. Allowed files: notebooks/03_tab2_xray_gate_c_gpu.ipynb and five governance docs. Set RUN_FULL_TRAINING=True by default; remove separate smoke/model-export/GPU-memory probe calls. Retain GPU-required guard, in-training data validation, failure diagnostics and trained export parity. This overrides previous mandatory preflight-only scheduling, not architecture provenance/latency acceptance. No dataset/model/split change. Exit: notebook syntax/default-command checks, Tab2 tests and docs verifier; commit/push notebook/docs only. Full T4 success remains UNVERIFIED until executed.


### Phase2 Notebook02 Version5 repair lock (2026-12-11)
Entry: actual download (1).txt shows commit667ff40, completed GPU training/export and quality-veto exit2; no winner. Reproduced joint-dropout-before-centering bug: zeroed torso anchors treated as image-origin measurements, breaking translation invariance (real clip max tensor difference13.840954780578613 under translation alone). Allowed files: src/tab1_gait/gait_preprocessor.py, scripts/train_tab1_cloud.py, notebooks/02_tab1_gait_gate_a_gpu.ipynb, tests/test_tab1_onnx.py and five governance docs. Repair confidence-zero missing coordinate handling before torso normalization; preserve confidence channel and all-missing behavior. Keep595/149/749, three seeds, backbones, validation-only selection and strict quality veto unchanged. Notebook must stream training log, package diagnostics in finally, distinguish completed quality FAIL exit2 from runtime failure, and package report with explicit status (never print FAIL as PASS). Exit: corrupted-anchor translation regression, real-clip reproducer, synthetic3-seed/ONNX/rules tests, simulated exit2/runtime-failure packaging, smoke/docs. New GPU improvement UNVERIFIED; do not launch cloud training or stage old FAIL JSON/ONNX/data.

### Phase 7d · Direction B execution lock
Entry requires the six Phase 4 hashes and 18 exact aspect-inner controls. Allow only scripts/train_tab3_phase7d_inner.py, scripts/export_tab3_phase7d_candidate.py, splits/tab3_phase7d.json (reference hashes and inner metadata), notebooks/05_tab3_phase7d_crossview_gpu.ipynb, tests/test_tab3_phase7d.py, local results and the five coordination documents. Mount phanphat/posebalance-ft1-aspect-inner read-only beside REHAB and NB1 for controls. No outer evaluation or deployment. Exit for this task requires real CPU preflight, smoke, full pytest, verify_docs --stage all, Node syntax and scan UI, Pages build and git diff --check. GPU completed with HOLD_VERIFIED.

### Editorial Daylight & Obsidian · UI scope
Entry c007d86 with twelve supplied WebP figures. Edit only portal HTML/CSS/JS and web API tests, retaining the existing Academy JSON and static builder unless required. No screening workspace or inference changes. Exit requires both origins at 375×812 and 1280×900, six exercise transfers, postures, breath controls, motion preferences, SHA locks, pytest, Node, Pages, docs and diff checks.

**Editorial Daylight & Obsidian · 2026-12-17** — 12/12 supplied figures (234,556 bytes) identical in source and Pages. Keep all 12 WebP files when packaging. Test with python scripts/build_gh_pages.py --out _site, node --check web/static/app.js, node tests/test_tab1_scan_ui.cjs and python -m pytest --basetemp=.pytest_cache/ui_redesign. Local screenshots in results/studio/PoseBalance-Studio.zip. No changes to Academy endpoints. Branch 5C OPEN, solo n = 1, clinical validity and subject-disjoint Tab 1 evaluation UNVERIFIED.

### Phase 7e · 2026-12-17 · inner protocol locked before implementation
Entry: 7d HOLD, PM_042/c18 transition audit, six LF locks and 18 matched controls. Scope: scripts/train_tab3_phase7e_inner.py, tests/test_tab3_phase7e.py, local results/phase7e and five coordination docs. No outer scoring or deployment. Frozen FT-1 plus zero-final 378→32→9 residual gated by channel 22. Ex5 only, all 21 frames clean, fixed yaw −30/−15/+15/+30 per augmented window, at most one quarter per batch. AdamW 0.001, decay 0.01, clip norm 1, 10 epochs × batches of 256, AMP single T4, two probe steps included. Retain 7d inner grid and B0. Exit preflight: verify_docs all, CPU smoke, deployment and adapter tests, git diff --check. Promotion separately requires 18 finite fits, exact non-Ex5 outputs at all cadences, strict pooled Ex5 count MAE gain at 34 ms and ≥2/3 cadences, ≥5/8 people at 34 ms. Reverse MAE regression ≤0.5 per cadence. No Ex5 matched specificity, balanced accuracy or fixed all/clean F1 loss per direction and pooled at any cadence. Report inside/outside extras, sample SD across seeds and paired 2,000-person-resample 95% intervals.

### Phase 7e · CPU PREFLIGHT PASS · T4 and promotion UNVERIFIED (2026-12-17)
7d remains HOLD. At 34 ms, Ex5 outside events 37 → 54 across seeds (net +17, not unique reps). Replayed all 91 intervals in results/phase7e/pm042_c18_audit.json. In 32/37 control and 48/54 candidate intervals the observed MoCap knee minimum stayed ≥110°. PM_042/c18 frames 255–303, 315–336 and 1862–1961 show stance transitions with minima 132.6°, 139.3°, 129.6°. B0 allows return from ECCENTRIC without PEAK. No proof of missing lunges or ±60° causality.
scripts/train_tab3_phase7e_inner.py --smoke-test verified 6 LF locks, 18 matched controls, 130 views, 15 masked reps/camera, safety and representative native/34/55 ms CPU replays (seed 42, six group-direction pairs). Clean Ex5 windows by group per direction: 13,500 / 9,468 / 10,484. Frozen base, 12,425 trainable parameters gated at channel 22. Separate synthetic isolation checked all 18 bases. Opset 17 in-memory fixture only. Added isolated exporter scripts/export_tab3_phase7e_candidate.py and self-contained Kaggle notebook notebooks/06_tab3_phase7e_ex5_adapter_gpu.ipynb (CUDA_VISIBLE_DEVICES=0 pin, 24-file LF bundle, --preflight -> --probe-only --resume -> --resume). Tests: tests/test_tab3_phase7e.py and 7d 22 passed / 1 skipped (test_opset17_memory_only skips when onnx package is absent in bare Python310), deployment 4 passed. Next private T4 --probe-only then --resume via Notebook 06, no extra steps. No 7e GPU fit, promotion, deployment or outer scoring. Retain B0 + FT-1, solo n = 1, Branch 5C OPEN, clinical validity UNVERIFIED.

### Portal · Minimalist Editorial · 2026-12-17
Entry 07c7ef0. Scope: portal-only index.html, styles.css, app.js, existing mannequin stills and grading utility, tests/test_web_api.py and coordination docs. Supersedes the six gallery-to-Tab 3 shortcuts with a view-only exercise library. Preserve screening, safety, posture entry and 4–2–6 playback. Exit: desktop/mobile browser checks, six exercise mappings, Node, Pages without MP4, web and deployment tests, verify_docs all and git diff --check.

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

### Focus Studio · 2026-12-18 · Workspace presentation and Vietnamese prompts
Entry after Phase 7f HOLD_CV_VERIFIED. Scope limited to web/static/index.html, styles.css, app.js and tests/test_tab1_scan_ui.cjs plus governance sync. Preserve the backend, measurements and thresholds. No blur over live frames. Check live prompts, transitions, audio queue, 25° warning, 40° and CHEST_INCOMPLETE stops. Exit requires JS syntax, scan UI tests, Pages build, verify_docs --stage all, Web API and FT-1 deployment tests, git diff --check and desktop/mobile Playwright captures. Branch 5C OPEN.

**Focus Studio · 2026-12-18** Recheck with node tests/test_tab1_scan_ui.cjs and the Web API + FT-1 deployment suites. Arrays record overflow pixels, filtered live elements and simulated camera requests. Branch 5C OPEN. Physical webcam latency and speaker playback for this revision remain UNVERIFIED.

### Guardrail Refactor & Phase 8 Protocol (`2026-12-18`, Zero Kaggle Push Before Step 0 Review)
- **Guardrail & Tab 1 Binary UI (`AGENTS.md`, `PRD.md`, `.gitignore`, `gait_inference.py`, `safety_guardrails.py`, `src/advisor/*`, `web/*`):** Neutral specialist-referral advisory (`SPECIALIST_REFERRAL_ADVISORY`) + holdout `p90 |AE|` (`cobb_uncertainty_deg = 14.15°`) + tier-shift warning (`"có thể lệch một bậc; lệch >= 2 bậc 2/97 ca"`, never `"± 6.94°"`) + mandatory user `acknowledgement_required` (`xác nhận đã đọc`), zero AI Cobb red/yellow alarm or hard lockout (`CHEST_INCOMPLETE` `forward_blocked` preserved). Tab 1 UI displays 2-level binary `Positive-vs-Rest` (`"Tín hiệu cần kiểm tra"` vs `"Chưa ghi nhận tín hiệu bất thường rõ"`, zero `"nguy cơ cao"`) using validation-locked `Spec >= 90%` threshold (`0.365628`) + illustrative PPV (`real prevalence UNVERIFIED`).
- **Step 0 0-GPU Audits:** Run `.venv\Scripts\python.exe scripts/audit_tab2_solver_cv384.py` (`384` CV images only) and `.venv\Scripts\python.exe scripts/audit_step0_claims_table.py` -> outputs `results/2026-12-18/step0_claims_audit/{claims_audit.json,claims_table.md,tab2_solver_cv384.json,tab2_solver_cv384.md}` (including Tab 3 random-permutation chance `0.5084` / majority `0.3455` baselines and post-hoc optimism caveat).
- **Phase 8 (`Tab 1 · Scoliosis1K-Pose`) Locked Protocol (`scripts/train_tab1_phase8_cv.py` + `notebooks/08_tab1_phase8_screening_gpu.ipynb`):** Audit folds over 744 TRAIN and select configuration strictly on **5-fold StratifiedGroupKFold over 595 FIT sequences (grouped by assumed clusters, 3 seeds, printing exact class distribution per fold, logging EVERY configuration tried)** → **refit CV winner on `595 FIT`** → **calibrate post-hoc on `149 VAL`** → score winning model strictly ONCE on `TEST_SET (n=749)` (disclosing prior diagnostic evaluation), reporting **`Positive-vs-Rest`** (`AUROC`, `Sens@Spec 80%/90%`, Val-locked threshold, hypothetical PPV) alongside 3-seed Macro-F1. **Preregistered ablations (one variable per run, all logged in `experiment_ledger.json`):** (1) **Binary `Positive-vs-Rest` BCE output head vs 3-class CE output head**, (2) prior shift (`Balanced Sampler` / `Logit Adjustment`), (3) left–right mirror + keypoint swap (*giả thuyết cần kiểm chứng*), (4) jitter/crop, and (5) 3-seed ensemble ONNX. **Do NOT push/upload Notebook 08 to Kaggle until the user reviews the notebook.**

**Phase 8 pre-GPU audit (2026-12-18).** Audit the 744 TRAIN folds separately. Select A0–A5 on a fresh 595 FIT grouped CV with fixed epochs, then refit at the same epoch budget. Use 149 VAL only for post-hoc binary temperature scaling and the locked operating point of the winner. OOF operating points for other ablations are descriptive. Assumed clusters do not establish participant disjointness. Persist the candidate hash, thresholds and committed TEST logits for resume. Record NumPy and scikit-learn versions with the fold assignments. Tab 2 solver simulation decodes CV images only and uses historical NME to set noise magnitudes. UI, advisor and PDF display the holdout p90 absolute error of 14.15° separately from optional per-image uncertainty. GPU execution and Phase 8 performance remain UNVERIFIED.

### Portal & Focus Studio · 2026-12-19 · Mint
Entry — Existing portal, pre-screen and three workspaces. UI only in web/static/index.html, styles.css and app.js. Preserve model selection, thresholds, referrals, camera processing and live overlays.
Exit — Verify responsive navigation, motion preferences, studio and screening entry on desktop/mobile. Run node syntax + scan UI, Pages build, pytest web API, verify_docs --stage all and git diff --check. Solo n=1, Branch 5C OPEN. Live latency UNVERIFIED.

**Mint UI · 2026-12-19** Portal-only scroll HUD, anatomical orbit, neutral FAQ photograph, reduced-motion shoulder still and three color-coded Focus Studio headers. Screening rules unchanged. Edge headless on FastAPI at 1280×900, 375×812 and 820×1040 (reduced motion) recorded 36 views with zero document overflow, HTTP or console errors (results/ui_polish/mint/verify.log). This checks layout only. Solo n=1, Branch 5C OPEN, physical webcam latency UNVERIFIED.

### Mint exploration · 2026-12-19
Entry — Extend the Mint portal only. Use existing anatomical mesh for transparent hero views and an illustrated anatomy challenge under web/static. Preserve screening, atlas routes and reduced motion. Exit — check Pages, JS, Edge mobile/desktop, quiz, Web API, docs and diff. No model changes.

**Mint exploration · 2026-12-19** The borderless spine replaces the orbit. A transparent 25-view sprite and three close-ups use the existing illustrative atlas mesh. The C2/T1/L5 discovery quiz links into the atlas and does not affect screening. Edge headless Pages checks (1280×900, 375×812, 820×1040 reduced motion) passed all three questions, replay, incorrect-answer feedback and C2 detail navigation. Nine captures had zero horizontal overflow and no recorded console or HTTP errors (results/ui_polish/atlas/result.log). Web API 11 passed. Solo n=1, Branch 5C OPEN, physical webcam latency UNVERIFIED.

### Calm portal · 2026-12-19
Entry — Supersede Mint exploration. Static spine, explicit 3D launch, non-scored guidance and three workspace palettes in web/static only. Exit — Edge portal/network and tab checks, JS, Pages, Web API, docs and diff. Preserve clinical rules and camera cadence.

**Calm portal · 2026-12-19** Supersedes the orbit and quiz. The 57,204-byte static profile opens the atlas on demand. A reading guide links to posture, X-ray FAQ and breathing. Tab 1 uses mint, Tab 2 blue and Tab 3 plum/peach. FastAPI Edge headless recorded 21 views across 1280×900, 375×812 and reduced-motion 820×1040 with no document overflow or reported HTTP/console errors. Hover loaded neither spine3d.js nor WebM. Desktop reference clip playback and pause verified in the mirror. See results/ui_polish/calm/verify.log. Web API 11 passed. FPS gains and physical camera latency UNVERIFIED. Solo n=1, Branch 5C OPEN.

### Academy · Breathing Room · 2026-12-19 · approved A+C
Entry — Calm portal and existing guide, no new DL. Allowed web/static, web/routes_ws.py, web/breathing.py and tests. Two-pane coach, Vietnamese optional guidance, shared 4–2–6 content and voluntary camera. Preview locally, explicit consent before loopback-only pose/flow analysis, no recording/audio upload. Reject unreliable signals. No respiratory correctness or diagnosis. Exit — synthetic quality/pose/motion and WebSocket checks, browser lifecycle and Pages/mobile, node, Web API, docs and diff. Live human accuracy, audio playback and latency UNVERIFIED. Solo n=1, Branch 5C OPEN.


### Phòng thở cùng bạn · 2026-12-19

Run the existing local FastAPI app on 127.0.0.1, open Tập luyện and enter the breathing room. Verify preview without observation, second opt-in, loss of pose, stop and re-entry. Pages must not connect to the observation socket. Run pytest tests/test_web_api.py (room tests include synthetic motion, missing pose, raised shoulders, origin rejection and malformed frame), node --check for both modules, the scan suite, Pages build and verify_docs. No recording or human trial in this pass.

### BR-2 · 2026-12-19 · Motion-paced coaching
Entry — existing local room. Allowed web/breathing.py, web/routes_ws.py, room UI under web/static and tests. No new DL, training, external data, participant recording, gate or clinic changes. Implement optical expansion from two torso bands with quality abstention, compare recurring cycles to the guide independently, provide optional voice/text and quiet fallback. Pause clears tracking. Exit — synthetic faster / similar / slower and unreliable-motion controls, replay through local socket and browser, no camera acquisition before consent, Pages preview only, docs, JS, Web API and diff. BR-3 human reference validation requires separate approved paired evidence. No inference of correct diaphragm technique.

BR-2 · Run .venv/Scripts/python.exe -m pytest tests/test_breath_motion.py tests/test_web_api.py -q and test observation with a synthetic browser camera. Never interpret the motion cycle as a validated breath.

BR-2 reference check — Compare localized motion with whole-frame zoom using the same period. Check Edge with a generated canvas stream, real loopback and MediaPipe, and a voice stub asserting the current phase on spoken pace advice.
BR-2 timing check — Entry: existing BR-2 camera and 4–2–6 guide. Allowed: web/breathing.py, web/static/breath-room.js, tests and existing docs. Compare visible expansion directions in both guided motion phases at capture time. Exclude holds, ambiguous directions and stale observations. Exit: synthetic aligned, inverted and inconclusive checks, browser replay, API/JS and docs checks. No physiology inference or human capture.

BR-2 timing — Run node tests/test_breath_timing.mjs alongside the browser replay. Verify that same period with inverted clothing movement does not trigger an aligned cue.
BR-2 mirror upgrade · Entry: local BR-2. Scope: web/static (original static hero, accessible compact call UI, articulated upper body, Vietnamese speech and fixed audio fallback), web/routes_ws.py, web/breathing.py, tests, existing docs. No new DL or human capture. Pose only after observation consent, no persistence. Exit: synthetic mirror and loss, audio, responsive Edge and Pages, web/API, JS, Git and docs checks. No clinical or latency claims.

BR-2 mirror · Check the original hero, camera accessibility, Vietnamese audio playback, two opt-ins, loss of pose and cleanup. Run node tests/test_breath_timing.mjs, node tests/test_tab1_scan_ui.cjs, syntax checks for app.js, coach-mirror.js and breath-room.js, build_gh_pages.py --out _site and verify_docs.py --stage all. Include pytest tests/test_breath_motion.py tests/test_web_api.py tests/test_tab3_ft1_deployment.py tests/test_product_regression.py.
Training UI v1 · Entry: approved full-screen destination instead of modal cards or homepage library. Files: web/static/index.html, app.js, styles.css and web API tests. Transparent portal header, compact hero, four categories, existing Academy media and optional room. Do not auto-enable camera, change model or remove safety gates. Exit: desktop/mobile visual review, direct links, keyboard, one playback, Pages, JS, API tests and docs.

Training UI v1 · Review #training on FastAPI and Pages under a project prefix. Test 1280×900 and 375×812, switching groups, media pause, Escape, atlas, library return and Tab 3 setup. Run the web API, product and breathing tests, JS checks, static build, docs and whitespace validation.

**Stabilization Final · 2026-12-19 · Entry d03ee4f.** Limit changes to strict WebSocket acknowledgement, A2 binding, regression tests (including the historical NB06 bundle), mobile touch targets and governance docs. Exit requires direct ACK and binding fault checks, unchanged Phase 4 locks and ONNX, Edge 375×812, .venv pytest, Python310 Phase 7d/e/f pytest, Node scan and breathing tests, verify_docs --stage all and git diff --check. No training, holdout scoring or gate changes. Branch 5C remains OPEN.

**Stabilization Final · 2026-12-19** — Run .venv Python -m pytest --tb=short -q and Python310 -m pytest tests/test_tab3_phase7d.py tests/test_tab3_phase7e.py tests/test_tab2_phase7f.py -q with CUDA disabled. Observed 317/20 and 28/1 passed/skipped respectively, zero failures. Recheck test_opset17_memory_only with Torch, ONNX and ORT together before claiming export coverage. Keep physical audio, battery and webcam evidence separate.

**Branch 5C · 2026-12-20 · CPU harness entry.** Scope scripts/benchmark_e2e_web.py, tests/test_benchmark_e2e_web.py and governance docs only. Exit for the harness requires CPU TestClient AC run (100 measured frames after 10 warmups per WS, 30 file reads after 5 warmups for Tab 2), power and model provenance, response coverage, RSS, regression tests, frozen checks, verify_docs and git diff --check. Retain all gates. Live webcam, audio, battery and rep validation remain separate and UNVERIFIED.

**Branch 5C · 2026-12-20** — Run .venv/Scripts/python.exe scripts/benchmark_e2e_web.py --mode all --power-mode ac --frames 100 --warmup 10 --xray-runs 30 --xray-warmup 5. For the unplugged check use --mode tab2 --power-mode battery --xray-runs 30 --xray-warmup 5 and verify power_confirmed. Focus Studio ?debug=1 exports a Tab 1 paint proxy and Tab 3 rep events separately. Do not equate event counts with live timing.

### 2026-12-20 · Branch 5C OPEN — RC1 instrumentation audit
Entry: 02c7bcc. Scope: Tab 3 WebSocket timing, app.js, index.html, Windows RSS monitor and regression tests only. Exit for instrumentation: strict opt-in, aligned frame reports, local Edge smoke, PID checks, CPU pytest, JS, docs and lock checks. No gate changes. Physical acceptance remains separate.

**Branch 5C OPEN · 2026-12-20 · RC1 CPU audit.** Use scripts/monitor_branch5c_ram.py --server-pid <launcher PID> during Edge /?debug=1 to avoid unrelated servers. Export Tab 1 and Tab 3 JSON, note audio and manual reps. Stop monitor with Ctrl+C, then check Tab 2 unplugged. Validate with node tests/test_tab3_timing.cjs and pytest tests/test_monitor_branch5c_ram.py. Real webcam latency, live-session RAM, speaker audio, human rep count and unplugged performance remain UNVERIFIED.

### UI Polish v2 · 2026-12-20 · AC only
Entry RC1 + Branch 5C. Scope: static UI layout, routes and motion fixes only. Exit: live Edge 1280x800 and 375x812, CPU fixtures, JS, targeted pytest, docs and locks. No battery run or physical acceptance.

**UI Polish v2 · 2026-12-20 · Branch 5C OPEN.** Check research open/close from navigation, six recovery posters, breathing endpoints, both motion preferences and non-overlapping Tab 1 controls. For this session keep AC connected throughout.

**Archived portal typography v3 · 2026-12-20.** Entry UI v2. Only portal font loading, typography and text contrast. Exit: Edge DPR 1, Vietnamese glyph checks, mobile containment, JS, documentation and lock checks.

**Archived portal typography v3 · 2026-12-20 · Branch 5C OPEN.** Verify Google font ranges and actual rendered glyphs on AC at DPR 1. Compare normal and italic Hero screenshots with and without text over the same background.

**Museum edition · Branch 5C OPEN · 2026-12-20** — Entry RC1 + local UI. Static portal, training, breathing, local fonts and CPU-only visualization assets. Exit via Edge at four sizes, JS, targeted pytest, docs and frozen hashes. No model, data or acceptance changes.

**Museum UI m4 · 2026-12-20 · Branch 5C OPEN.** Keep AC connected. Run .venv/Scripts/python.exe -m uvicorn web.app:app --port 8765, open /?debug=1 in Edge, check the three angles, bend, scrub, training groups and breathing guide. Enter Tab 1 and Tab 3, confirm no atlas workers. Capture both debug exports in one session, record audible prompts and actual reps. Verify the Pages build from a nested project path with external requests blocked. Keep generated test output outside results/.

### 2026-12-20 · Atelier m5 · Locked UI scope
Entry is the uncommitted m4 portal on 02c7bcc. Only web/static museum, figure, atlas worker and assets, portal HTML/CSS/JS, research and breath illustration, plus five coordination documents. Preserve AI, safety, AC-only gates, six Phase 4 hashes and six model hashes. Exit requires four-size Edge/Uvicorn replay, visual review of four poses, playback, breathing, research and workspace isolation, JS and focused Python tests, docs verification and diff check. Physical webcam performance remains UNVERIFIED and Branch 5C OPEN.

**Atelier m5 · 2026-12-20 · Branch 5C OPEN.** On AC, run the local app on port 8765, open /?debug=1 in Edge, check automatic play, pause, half speed, angle and layer controls, seven regions, form comparison, the 4–2–6 guide and the 6/3/2/1 research filters. Verify reduced motion and no atlas worker in the two live workspaces. The viewer requires WebGL2, OffscreenCanvas and gzip decompression. Inspect exports/ui_atelier_20261220/index.html locally. Fake camera runs do not close the physical webcam gate.

**Atelier m5 · motion follow-up.** The first isolated software WebGL samples were slow. Within the same web/static scope, allow an alternate CPU shading path for moving figures in the existing worker. Keep all poses, DQ transforms, offline meshes, detailed stills and AI isolation unchanged. Compare output on the same Edge fixtures before retaining it.

### 2026-12-20 · Atelier m6 — resilient anatomy and guided breathing

Entry is the local m5 UI. Scope is web/static presentation, mesh posters, CPU fallback, seating illustration and lifecycle only. Preserve safety, AI files and all gates. Exit requires Edge/Uvicorn normal and blocked WebGL checks, desktop/mobile layout, CPU/RSS sampling, assets under 4 MB, JS and targeted pytest suites, verify_docs and both hash checks. Branch 5C remains OPEN.

**Atelier m6 · 2026-12-20.** The anatomy viewer uses a WebP first frame, Worker WebGL2, then main-thread WebGL2, independent CPU rasterization and finally stills. Training and the breathing room share a seated Canvas 2D illustration with frontal/lateral projections and a 4–2–6 clock. Camera shoulder tilt is illustrative only. Breathing correctness, physical camera timing, speaker output and prolonged memory stability are UNVERIFIED. Branch 5C remains OPEN.

Edge headless 159.0.4402.55 / local Uvicorn :8765, four logical CPUs, synthetic media. WebGL2 and forced CPU paths covered all four views at 1280×800 and 375×812. Zero horizontal overflow or console/HTTP errors in the captured runs. The 29 new WebP files total 869,862 bytes. Local evidence: exports/ui_resilient_20261220/. Recheck with WebGL2 blocked, Worker failure and unavailable decompression separately. Inspect the four views, training tabs, controls, credits and inactive frame counters. Run node --check on the modules, the three timing/UI JS tests, pytest test_web_api / test_breath_motion / test_monitor_branch5c_ram / test_tab1_a2_binding, Phase 4 and ONNX hashes, verify_docs --stage all and git diff --check.

### 2026-12-20 · Medical Atlas Studio m7
Entry is the uncommitted Atelier m6 UI. Scope is web/static presentation, illustration assets and offline CPU media tooling. Preserve all model weights, safety rules, gate thresholds, locked files and notebooks. Exit requires independent Edge QA of perspective, framing, contacts, anonymous forms, eight direction/phase states and training media at 1280×800, 1440×900 and 375×812 including disabled WebGL; report CPU, RSS, file sizes, JS suites, targeted pytest, both six-file hash sets, verify_docs and git diff checks. No commit or push. Branch 5C stays OPEN.


---

### 2026-12-20 · Runbook Phiên Thực nghiệm Vật lý AC (`Branch 5C` Closure & `n = 3` Exploratory Repeatability)

> **Ràng buộc trước khi chạy:** Ba mô hình ONNX đã **đóng băng tuyệt đối** (`Model Freeze`, `6/6` khóa Phase 4 và `6/6` hash `models/models_manifest.json` khớp). Máy laptop kiểm thử **luôn cắm sạc AC** (`power_confirmed = true`; chế độ chạy pin `UV-B2` nằm ngoài phạm vi cam kết và giữ `OUT OF SCOPE / UNVERIFIED`). Không chạm `Holdout 97`, không tinh chỉnh ngưỡng Chặng 1/2/3 sau khi đo.

1. **Bước 1 — Khởi động Server & Trình giám sát RAM theo đúng PID (`UV-A2`):**
   - *PowerShell 1 (Uvicorn):*
     ```powershell
     .venv\Scripts\python.exe -m uvicorn web.app:app --host 127.0.0.1 --port 8765
     ```
   - *PowerShell 2 (Mở Edge ở chế độ `?debug=1` và ghi JSON RAM tường minh qua `--output-json`, không đè lên file mặc định `ram_session.json`):*
     ```powershell
     $serverId = (Get-NetTCPConnection -LocalPort 8765 -State Listen).OwningProcess
     Start-Process msedge.exe "http://127.0.0.1:8765/?debug=1"
     .venv\Scripts\python.exe scripts/monitor_branch5c_ram.py --server-pid $serverId --output-json results/branch5c/ram_live_ac.json
     ```
2. **Bước 2 — Nghiệm thu Âm thanh (`UV-A3`), Luồng Quét Bước 1–5 + Xuất PDF (`UV-A4`), Độ trễ Pass 1 (`UV-A1`) & Độ lặp lại `n = 3` (một phần `UV-C1`):**
   - Xác nhận cả `3` thành viên nhóm phát triển (`ID-01..03`, `>= 18` tuổi) đã ký `Informed Consent`; bật ẩn danh/che mờ khuôn mặt khi lưu tư liệu; không sử dụng X-quang cá nhân.
   - Bấm kiểm tra âm thanh ở Chặng 1 và Phòng thở để xác nhận nghe rõ giọng hướng dẫn tiếng Việt (`TTS` / `WAV` fallback) và tiếng bíp trên loa vật lý (**`UV-A3`**).
   - Mỗi thành viên thực hiện **tối thiểu `>= 5` lượt quét Chặng 1 độc lập** dưới cùng vị trí đặt máy và ánh sáng (**giữa mỗi lượt bắt buộc bước hẳn ra khỏi khung hình rồi bước vào đứng lại từ đầu**): hoàn tất Bước 1–4 + Bước 5 (kiểm tra nhắc đứng yên `NO_WALKING_MOTION`, đi bộ hoặc bỏ qua `SKIPPED_SPACE`), lưu hồ sơ và **bấm xuất báo cáo PDF tiếng Việt** (mở file PDF xác nhận không chứa `%` xác suất cá nhân, có đủ lưu ý độ nhạy `~0,52` và cảnh báo — **`UV-A4`**), đồng thời bấm tải file JSON timing (`posebalance-tab1-*.json`) cho từng lượt (**`UV-A1`**, một phần **`UV-C1`**).
   - Điều kiện đạt cổng `UV-A1`: có khung hình người thật đi hết full-path (`quality_accepted_frames > 0`), và **tiêu chí chính `server_ms`** đạt `median < 35 ms`, `mean < 35 ms`, `p95 < 45 ms` (báo cáo kèm `capture_to_paint_proxy_ms`). *Chỉ khi `server_ms` người thật vượt `35 / 45 ms` mới chạy thêm 1 lượt đo đối chứng quan sát `MediaPipe Lite` (đối chiếu offline `splits/gate_b_comparison.json` 4 lát cắt `REHAB24-6`: `Full` `20.716 / 20.032 / 28.347 ms` vs `Lite` `16.720 / 15.178 / 23.709 ms`); giữ nguyên mặc định `Full`.*
3. **Bước 3 — Nghiệm thu Tải Phim X-quang Chặng 2 Trực tiếp trên UI Edge (`UV-B1` / `FT-3`):**
   - Ngay trên cửa sổ trình duyệt Edge đang mở thật, chuyển sang Chặng 2 và tải lên lần lượt **`3` ảnh X-quang toàn trục thuộc tập phát triển `AASCE`** (tuyệt đối không dùng ảnh `Holdout 97` hay ảnh X-quang cá nhân) để ghi nhận thời gian phản hồi thực tế qua giao diện trình duyệt (`<= 1,000 ms`, **`UV-B1`**) và xác nhận hiển thị xóa PII viền phim, hướng lồi giải phẫu cùng khuyến nghị trung tính `SPECIALIST_REFERRAL_ADVISORY` (`p90 |AE| = 14.15°`) hoặc trạng thái chưa vượt mốc tham vấn (`< 20°`).
   - *Ghi chú về `CHEST_INCOMPLETE`:* Do tập phát triển `dataset/AASCE/train/` chỉ gồm phim cột sống chuẩn hóa của AASCE (không có sẵn file X-quang ngực lẻ thực tế), nhánh chặn `CHEST_INCOMPLETE` (`forward_blocked = True`) được kiểm chứng tự động qua bộ test hồi quy `pytest` (`tests/test_product_regression.py`, `tests/test_tab2_onnx.py`) thay vì tải tay trong phiên này.
4. **Bước 4 — Nghiệm thu Độ trễ Pass 1 + `FT-1` (`UV-A1`) & Đối chiếu Đếm nhịp `Squats` + `Arm V-W` Chặng 3 (`UV-A5`):**
   - Chuyển sang Chặng 3 (xác nhận cơ chế chờ bấm `xác nhận đã đọc` hoạt động nếu hồ sơ trước đó có góc Cobb `>= 20°`), thực hiện **`1` hiệp `Squats`** và **`1` hiệp `Arm V-W`** (`8–10` nhịp tự đếm rõ ràng mỗi bài), kết thúc từng hiệp, ghi lại số nhịp tự đếm so với số nhịp `FSM` và bấm tải file JSON đo thời gian & số nhịp (`posebalance-tab3-*.json` — **`UV-A1`**, **`UV-A5`**).
5. **Bước 5 — Chốt Log RAM (`UV-A2`), Tính Thống kê `KHÁM PHÁ` (`n = 3`, một phần `UV-C1`) & Đồng bộ Tài liệu:**
   - Nhấn `Ctrl+C` ở *PowerShell 2* để lưu `results/branch5c/ram_live_ac.json` (**`UV-A2`**), tắt Uvicorn ở *PowerShell 1*.
   - Tính bảng kết quả theo từng cá nhân (`ID-01..03` qua `>= 5` lượt/người), `SEM` từ `SD trong-người` (ghi rõ `3` người × `>= 5` lượt chỉ có tối thiểu `12` bậc tự do, là ước lượng thô), `Bland–Altman`, `MDC95` (của quy trình đo trên 3 người nhóm phát triển) và `ICC` (chỉ mô tả) dưới nhãn **`KHÁM PHÁ — Độ lặp lại kỹ thuật nhóm phát triển`**.
   - Các mã giữ nguyên ngoài Runbook AC này (`OUT OF SCOPE / DEFERRED / UNVERIFIED`): `UV-B2` (chạy pin), `UV-B3` (giấy phép thương mại/dữ liệu), phần `20–30` người ngoài nhóm của `UV-C1`, `UV-C2` (Cloud HTTPS/điện thoại thật/`Gate D`), `UV-D1` (`Scoliosis1K` subject-disjointness), `UV-D2` (prevalence thực địa & tổng quát hóa), `UV-D3` (xác nhận độc lập `cobb_solver_v2`), và `UV-D4` (lâm sàng/`Phase 8-IRB`).
   - Cập nhật số đo thật vào 5 tài liệu gốc + `POSEBALANCE_MASTER_PHASE_PLAN.md` và chạy `python scripts/verify_docs.py --stage all` + bộ `pytest` đầy đủ trước khi khóa commit phát hành đồ án.

---

### 2026-12-21 · CV-Only Epoch-Sweep Diagnostic Protocol Lock (`CHẾ ĐỘ: CHẨN ĐOÁN` — Model Freeze Intact)

- **Entry Gate:** `6/6` khóa nguồn `Phase 4` SHA-256 LF khớp, `6/6` hash `models/models_manifest.json` khớp; **KHÔNG** chạm `TEST 749`, `Holdout 97`, `130-view outer`, `models/*.onnx`, hoặc `web/static/*`.
- **Allowed Files:** `scripts/diagnose_cv_epochs_tab1_tab3.py`, `tests/test_cv_epoch_diagnostics.py`, `notebooks/09_cv_epoch_diagnostics_tab1_tab3_gpu.ipynb`, `results/diagnostics_cv/*`, và đồng bộ `6` tài liệu quản trị.
- **Stage 1 (`D-T1-01..12` trên `CV595` + `D-T3-01..06` trên `Phase 7d` `18`-fit inner split):**
  - **Không** dùng tỷ số `SD_fold / SD_seed`; chỉ gán nhãn `UNDERFIT / OVERFIT / CHẠM TRẦN DỮ LIỆU` sau khi có đường cong `train` và `val` từng epoch; mọi loss đều là trung bình toàn epoch (không dùng last-batch MSE).
  - `A2` triển khai (`models/tab1_gait_a2_p8_v1.onnx`, SHA-256 `253f04be...`) được xác nhận refit trên `595 FIT` đúng **`E = 12` epoch** (`scripts/train_tab1_phase8_cv.py:74,894-896`, `phase8_report.json` `"refit_epochs": 12`).
  - `Nested-ES` (`80/20` theo cụm/chủ thể bên trong `fold_train`) **chỉ chọn `E*`**; sau đó **train lại `Fixed(E*)` trên `100% fold_train`** trước khi chấm `fold_eval_val`.
  - `Tab 1` ghi rõ độ phân giải `32` cụm (`MDE 80%`, công suất ở `ΔAUROC = +0.015`, `"không chứng minh được"` là kết quả hợp lệ) và optimism do `CV595` từng chọn `A2`; mọi ứng viên vượt ngưỡng phải xác nhận lại trên seed chia cụm thứ hai (`random_state=777`).
  - `Tab 3` ghi rõ `±0.0122°` trong `splits/tab3_calibration_results.json` là CI qua `3` seed mean; báo cáo bổ sung **10-participant bootstrap `95% CI`** từ dữ liệu `NB4 LOSO` và cho toàn bộ `D-T3-01..06`.
- **Stage 2 (`Tab 2`, `seed=42`, `5` fold, `{30, 60, 100}`, `~3.8 T4-h`):** Đã chạy đủ ba lịch trên CV384. Ước tính ban đầu không phải thời gian đo.
- **Exit Gate:** `tests/test_cv_epoch_diagnostics.py` xanh, `verify_docs.py --stage all` `5/5 PASS`, `git diff --check` exit `0`, đầy đủ `epoch_history.jsonl`, biểu đồ, phán đoán từng Tab, và khóa SHA-256 còn nguyên.

### 2026-12-21 · Medical Atlas Studio m7 · visual review

For the m7 teaching gallery, use the local CPU dependencies NumPy, SciPy, Numba, Pillow, OpenCV and imageio-ffmpeg. From the repository root run python scripts/render_medical_atlas.py, python scripts/atlas_regions.py and python scripts/atlas_seated.py. Inspect the anonymous figure, mat and support through the full cycle. Serve web.app:app on 8765, open /?debug=1 and compare all 16 states in each viewport with WebGL2 on/off. Use exports/medical_atlas_20261220/index.html for the reviewed gallery. assets.csv records the exact file sizes and hashes. tour.json and performance.json are local UI probes. Check AC before and during each measurement. See soak.json for the status of the longer run. Never substitute them for real webcam Pass 1.

---

### 2026-12-21 · Stage 1 Diagnostic Completion Ledger (`CHẾ ĐOÁN`)

- **Run Completed:** `phanphat/posebalance-cv-diag-tab1-tab3` (`Tesla T4`, `3,710.65 s` compute / `4,288.9 s` wall-clock), outputs archived in `results/diagnostics_cv/kaggle_output_tab1_tab3/`.
- **Verdicts Locked:** **Headline Tab 1 remains `A2 TEST 0.8340`.** Tab 1 = **mất ổn định tối ưu ở LR hằng; 100 epoch overfit** (`D-T1-07` `Warmup3+Cosine+Clip E=30` `AUROC = 0.9010` là **`EXPLORATORY, CV-only, ổn định qua chia lại CV nội bộ ở Stage 2 và v2`**, `HOLD`). Tab 3 = `OVERFIT` Cross-View from Epoch 1 (`val MSE 439.03 -> 655.15 deg²`, reject `E = 30/60`, keep `FT-1 E = 12`).
- **Cập nhật sau Stage 1** · Đã hoàn tất Stage 2 và kiểm toán v2 theo protocol thực chạy bên dưới.

### Đóng chẩn đoán CV · chuyển sang Branch 5C OPEN

**P0 · kiểm tra cục bộ một phần.** Trên working tree đã có thay đổi Web chưa đưa vào commit tài liệu, 18/18 case qua với CPU và TestClient. Phạm vi gồm `tests/test_tab1_a2_binding.py` (SHA, ngưỡng, abstention, PDF, ACK boolean), che PII và ba trạng thái phim trên fixture tổng hợp, lịch sử riêng từng WebSocket, cache lỗi FT-1 và advisor offline bất đồng bộ. Starlette cảnh báo tương thích TestClient/httpx. Cần chạy lại trên đúng bản release và kiểm tra rò rỉ tài nguyên khi đổi Tab. Không dùng số ca pass này để đóng [các mục UNVERIFIED](CONTEXT.md#trạng-thái-còn-mở-theo-tab).

Các đường dẫn notebook, script chẩn đoán, asset và kết quả mô tả môi trường nghiên cứu local. Commit tài liệu không đóng gói các tệp chưa theo dõi hoặc dữ liệu riêng. Checkout chỉ có tài liệu chưa đủ tái lập toàn bộ thí nghiệm.

**Dừng GPU, refit, chọn lại ngưỡng và export.** Không chạy lại TEST 749, Holdout 97 hoặc outer 130-view. Các đề xuất sweep trước đây đã kết thúc. [Bằng chứng CV và quyết định triển khai](EXPERIMENTS_AND_METRICS.md#đóng-nghiên-cứu-cv-và-giữ-nguyên-triển-khai).

Quy trình tái kiểm toán chỉ đọc từ `results/diagnostics_cv/`

1. Kiểm SHA-256 CSV Tab 1 theo bảng gốc, logits hữu hạn, epoch cuối, seed chạy và khóa duy nhất (config, split, seed, sequence). Kiểm tra mỗi ô đủ 595 chuỗi và mỗi cụm thuộc một fold trong từng split.
2. Nhóm theo config và split, căn đúng sequence trước khi trung bình logits ba seed. Tính metric với nhãn đánh giá đúng phép hoán vị. Đối chiếu từng seed với `nine_value_split_seed_auroc`, sau đó so bảng SGKF và INDEP riêng. Không nhân đôi SGKF42 khi đếm ô duy nhất.
3. Với JSONL Tab 2/3 chỉ tính dòng theo fit ở epoch cuối từng lịch. Tách summary, kiểm tra fold và seed. Đối chiếu số pooled với report, không thay bằng trung bình đều theo fit. So đồ thị PRE_PATCH và POST_PATCH đúng phiên bản.
4. Kiểm tra các cờ scored/exported hiện diện, đánh dấu thiếu nếu không có. Đối chiếu 6 SHA nguồn sau chuẩn hóa LF và 6 SHA ONNX theo byte. Chạy `python scripts/verify_docs.py --stage all` và `git diff --check`. Không gọi smoke có train.

Chỉ xem xét mở nghiên cứu mới khi có dữ liệu độc lập được phép dùng, khóa trước danh tính/split, endpoint và gate, rồi có phê duyệt mới. Không dùng lại tập đã lộ để chọn ứng viên. Việc tiếp theo là rà soát lỗi tích hợp và lập phiên AC theo [kế hoạch](superpowers/plans/POSEBALANCE_MASTER_PHASE_PLAN.md#đóng-chẩn-đoán-ml-và-lộ-trình-nghiệm-thu).

**Phase 6 · Core Stability v4** — `#training/core` uses seven M9.3 MP4 loops for five demonstrations (two Side Plank sides and floor/elevated plank), static WebP previews and a separate full sequence. Pages includes these eight MP4s only. Check playback, reduced motion and seeking after build. Default floor plank has a straight shoulder–hip–ankle axis inclined 8.59° in profile. The separate raised-foot illustration is horizontal (0°). These are rig measurements only. Clinical accuracy and target laptop performance remain UNVERIFIED.

### Cập nhật kiểm toán CV và quyết định giữ triển khai

- Tab 1 giữ A2 TEST 0.8340 theo hồ sơ cũ. LR hằng có dấu hiệu mất ổn định tối ưu, 100 epoch có dấu hiệu overfit. D-T1-07 ổn định qua chia lại CV nội bộ (3 split), chưa xác nhận độc lập và chưa thay model. Điểm cuối được chọn sau khi xem split 42.
- Trên hai split 42 và 2026, AUROC trung bình C0 → C3 tăng 0.8535 → 0.9053. A2 vẫn tốt hơn C3 về ECE và recall Neutral, trong khi C3 tốt hơn về NLL. Đối chứng chỉ hoán vị train cho AUROC 0.4577 và 0.4293, giá trị sau thấp hơn dải kỳ vọng, cả hai dưới mốc dừng 0.58. C0..C5 là phân tích hồi cứu. Chỉ đối chứng nhãn hoán vị train và kiểm T_OOF là tiền kiểm của vòng này theo `results/audit_bundle/prereg_stage3.json`. Điểm số là softmax P(lớp Positive) từ logit trung bình của 3 seed. Sens@Spec90 dùng ngưỡng theo OOF (oracle), không phải ngưỡng khóa từ VAL.
- Tab 2 giữ nguyên số epoch. Gate C đã so HRNet-W18 với RTMPose-s/m chính thức trên CV384. Không có bằng chứng cải thiện đáng kể khi tăng epoch với 1 seed. Kernel B dùng 10.47 T4-h compute so với dự toán 3.8 T4-h. Flip-TTA KHÁM PHÁ, CV-only, HOLD vì p95 ONNX CPU trên AC từ file đến Cobb là 1.151,99 ms, vượt 1.000 ms.
- Tab 3 HOLD. Sai số validation tăng sớm khi đổi góc máy c17 ↔ c18 trên 10 người, phù hợp với lệch miền. Chưa tách được tác động riêng của camera và người tập. Branch 5C OPEN, phiên AC người thật vẫn UNVERIFIED. CI ghép cặp theo người dùng 2.000 lượt bootstrap đã công bố. Mannequin và smoke test không được tính là bằng chứng trên người thật.

Dùng results/branch5c/session_pack/checklist.txt và scripts/analyze_branch5c_repeatability.py. Chốt commit giao diện trước khi đo. SYNTHETIC chỉ kiểm công thức.


### Tab 2 · Tách kiểm tra ảnh gốc khỏi mặt nạ PII

Ở lượt trước, 6 ảnh CV (index 6, 14, 15, 19, 21, 42) bị `BORDER_CLIPPED` trước ONNX do vùng che PII làm tăng tỷ lệ pixel bão hòa ở viền. API một lượt cũng gặp lỗi. WebApp kiểm chất lượng ảnh gốc trước khi che, giữ nguyên ngưỡng. Khi bật che PII, chỉ ảnh đã xử lý đi vào suy luận và bản xem trước.

Sau sửa, API một lượt qua TestClient và flip-TTA đều trả Cobb trên 40/40 ảnh CV. Đây là kiểm tra kỹ thuật trên ảnh phát triển, không đo độ chính xác. Flip-TTA KHÁM PHÁ vẫn HOLD. Phiên AC tuần tự từ file đến Cobb có mean 1.067,25 ms, median 982,84 ms và p95 1.474,36 ms trên 40 lượt sau 5 lượt làm nóng. Mẫu nhỏ, không so trực tiếp tốc độ với 34 lượt trước, không bao gồm HTTP. Branch 5C OPEN.

Nguồn cục bộ trong `results/branch5c/` gồm `quality_baseline.log`, `quality_after40.log` và `onnx_flip_ac_after.json` (rows, summary).

Kiểm tra hồi quy bằng `python -m pytest tests/test_tab2_upload_quality.py -q`. Khi cần đo lại trên Windows AC dùng `python scripts/benchmark_tab2_flip_ac.py`. Ghi riêng lý do từ chối, số lượt suy luận và phạm vi phim.

### Tab 2 · Cách ly kết quả giữa các lượt tải phim

Chạy pytest tests/test_web_api.py::test_tab1_photo_tab2_xray_and_pii_storage_isolation. Với Uvicorn web.app:app tại 127.0.0.1:8879 và Edge, chạy python tests/check_tab2_upload_ui.py bằng môi trường có Playwright. Kiểm thử trình duyệt dùng phản hồi giả lập, không tải phim thật.

### Tab 2 · Phạm vi phim và chuyển hồ sơ

Chạy pytest tests/test_advisor.py tests/test_web_api.py tests/test_tab3_safety.py rồi kiểm tra tests/check_tab2_upload_ui.py trên Edge. Xác minh phim vùng không chuyển Cobb, phim ngực còn chặn sau lần thử bị từ chối và đăng nhập hồ sơ khác xóa ảnh cũ.

### Phase 5 · Quyền truy cập hồ sơ và PDF

Khi chạy benchmark HTTP, khởi tạo phiên khách trước vòng đo rồi truyền X-Session-Token mỗi lượt. Chạy tests/test_web_api.py và tests/test_product_regression.py. Chỉ chạy tests/check_tab2_upload_ui.py trên Uvicorn cổng 8879 với POSEBALANCE_DB_PATH trỏ tới cơ sở dữ liệu thử riêng vì script tạo tài khoản thử và tải PDF.

### Phase 5 · Điều hướng Astra và vùng chạm

Dùng Uvicorn tại 127.0.0.1:8879 với DB thử và Python Playwright chạy tests/check_workspace_ui.py. Kiểm tra kích thước, lỗi JavaScript chưa xử lý, lỗi HTTP nội bộ, Escape, phím mũi tên và trả tiêu điểm. Dùng thêm tests/check_tab2_upload_ui.py cho hồ sơ và PDF.


### Phase 5 · Quy trình Preflight & Nạp Log Branch 5C (AC `n=3`)

1. Chạy `.venv\Scripts\python.exe scripts/preflight_branch5c.py --db-path exports/branch5c_live.db` để kiểm tra nguồn AC Online, `web/` sạch trong Git, DB cô lập trống, 3 ảnh AASCE dev CV không dính holdout 97 và cấu trúc CSV.
2. Khởi động server cô lập: `$env:POSEBALANCE_DB_PATH="exports/branch5c_live.db"; .venv\Scripts\python.exe -m uvicorn web.app:app --host 127.0.0.1 --port 8765`, tùy chọn kiểm tra `--check-server http://127.0.0.1:8765`.
3. Thực hiện đo `ID-01..03` có đồng thuận; giữa mỗi người bấm **Xóa hồ sơ này** trong modal tài khoản để xóa sạch dữ liệu demo.
4. Nạp các file JSON xuất từ trình duyệt bằng `scripts/ingest_branch5c_exports.py --input <json...> --participant <ID> --tab <1|3>` (bỏ `gait_score=true` ở Tab 1, giữ frame từ chối ở Tab 3, không tự điền `0` cho chỉ số thiếu), sau đó chạy `scripts/analyze_branch5c_repeatability.py results/branch5c/session_pack`.

### Phase 5 · Tái tạo tài sản `rehab60v1` Offline (2026-12-23)

1. Xác thực Base Mesh nguyên bản bằng Blender 5.3.0 CLI (không sửa `.blend`): đối chiếu `GEO-body_male_realistic` với `.ruff_cache/studio/raw.npz` (`(10582, 3)`, SHA-256 prefix `38989292ed2dd123`).
2. Chạy `.venv\Scripts\python.exe exports/atlas_blender_archive/render_rehab60v1.py --proof-only` để kiểm tra `exports/rehab60v1/proof_rehab60v1_only.jpg`, sau đó chạy không cờ để xuất 7 cặp `1280×720 · 60 fps` `.mp4` + `.webp` vào `web/static/assets/training/rehab60v1/` và bảng proof `exports/rehab60v1/proof_rehab60v1.jpg`.
3. Kiểm chứng: `node --check web/static/app.js`, `node --check web/static/museum.js`, `scripts/build_gh_pages.py`, `.venv\Scripts\python.exe -m pytest tests/test_web_api.py -q`, `scripts/verify_docs.py --stage all` và `tests/check_workspace_ui.py`.

### Phase 5 · Tái tạo tài sản Core v5 Offline (2026-12-24)

1. Xác thực Base Mesh nguyên bản (`GEO-body_male_realistic`, `(10582, 3)`, SHA-256 prefix `38989292ed2dd123`) bằng `assert np.array_equal` bên trong `exports/atlas_blender_archive/render_core60v5.py`.
2. Chạy `.venv\Scripts\python.exe exports/atlas_blender_archive/render_core60v5.py --proof-only` để soi 6 mốc/clip trước khi render đầy đủ; sửa ngay nếu có hở chân/lưng/tay hoặc mất đối xứng gương.
3. Chạy `.venv\Scripts\python.exe exports/atlas_blender_archive/render_core60v5.py` (hoặc `--clips ...` khi tinh chỉnh cục bộ) để xuất các cặp `.mp4` + `.webp` (`1280×720 · 60 fps`, kèm `WEIGHTS_CRISP_ARM`, `accent_elbows()`, rig xoay cứng `5` ngón MCP/CMC, `foot_rot()` hai trục cho `08-childs-pose` và `WEIGHTS_TIGHT_WRIST`) vào `web/static/assets/training/core60v4/`, sau đó chạy kiểm toán OpenCV 10 clip + zoom cận bàn tay/khuỷu tay, `node --check`, `scripts/build_gh_pages.py`, `scripts/verify_docs.py --stage all`, `pytest tests/test_web_api.py tests/test_atlas_motion.py -q`, kiểm tra Edge Playwright (`#training` Core) và `git diff --check`.

### Phase 5 · Tái tạo tài sản `Gym` `gym60v1` Offline (2026-12-24)

1. Xác thực Base Mesh nguyên bản (`GEO-body_male_realistic`, `(10582, 3)`, SHA-256 prefix `38989292ed2dd123`) bằng `assert np.array_equal` và kiểm tra thể tích có dấu dương của tạ đơn lục giác `5 kg` trong `exports/atlas_blender_archive/render_gym60v1.py`.
2. Chạy `.venv\Scripts\python.exe exports/atlas_blender_archive/render_gym60v1.py --proof-only` để soi 6 mốc/clip (`gym60v1_proof.jpg`) và ảnh zoom cận thế cầm tạ (`gym60v1_grip_zoom.jpg`); chỉnh góc nắm/che khuất/phân vùng cơ sáng đỏ trước khi render đầy đủ.
3. Chạy `.venv\Scripts\python.exe exports/atlas_blender_archive/render_gym60v1.py` để xuất `8` cặp `.mp4` + `.webp` (`1280×720 · 60 fps`) vào `web/static/assets/training/gym60v1/`, sau đó chạy kiểm toán OpenCV 8 clip, `node --check`, `scripts/build_gh_pages.py`, `scripts/verify_docs.py --stage all`, `pytest tests/test_web_api.py tests/test_atlas_motion.py -q`, kiểm tra Edge Playwright (`#training/gym/16..22`) và `git diff --check`.

### Phase 5 · Tái tạo tài sản `Thở` `breath60v1` Offline (2026-12-24)

1. Xác thực Base Mesh nguyên bản (`38989292ed2dd123`) bằng `assert np.array_equal` trong `exports/atlas_blender_archive/render_breath60v1.py`.
2. Chạy `--proof-only` kiểm tra `belly_dZ`, `lat_dX`, `shoulder_max_dY = 0.00000` và soi `breath60v1_proof.jpg` đủ 6 pha (`4–2–6`).
3. Render `2` cặp `.mp4` + `.webp` vào `web/static/assets/training/breath60v1/`, chạy `node --check`, `node tests/test_breath_timing.mjs`, `scripts/build_gh_pages.py`, `scripts/verify_docs.py --stage all`, `pytest tests/test_web_api.py tests/test_atlas_motion.py -q`, đo trực tiếp `dataset.renderMs` + chụp Edge (`#training/breath` và `#breathingRoom`) và `git diff --check`.

### Phase 5 · Quy trình Batch 1 Thảm tập 3D & Cơ sinh học (2026-12-24)

1. Kiểm tra trước hình học bằng `exports/atlas_blender_archive/studio_mat.py` (thể tích có dấu dương, `y_top = 0.0000`, `y_bot = -0.016`) và xác thực cứng Base Mesh gốc (`38989292ed2dd123`).
2. Chạy `scratch/audit_batch1_proof.py` tạo `batch1_polish_proof.jpg` và `batch1_detail_zoom.jpg`, kiểm tra định lượng `fore_to_plinth = 90.00°`, `hum_to_torso = 45.00°`, `abd_foot_y > stance_knee_y`, `min_y = 0.0000` và soi ảnh trước khi render đầy đủ.
3. Chạy `render_rehab60v1.py --moves 1 2 3 4`, `render_gym60v1.py --clips 01-pushup`, `render_core60v5.py --clips 08-childs-pose`, sau đó chạy `scripts/build_gh_pages.py`, `scripts/verify_docs.py --stage all`, `git diff --check`, `pytest tests/test_web_api.py tests/test_atlas_motion.py -q` và chụp Edge cho `6` bài đã cập nhật (`#training/balance/1..4`, `#training/gym/16`, `#training/core/15`). Chờ người dùng duyệt trước khi chạy Batch 2 (`21` clip còn lại) hoặc commit/push.

### Phase 5 · Quy trình Batch 2 Đồng bộ Thảm tập 3D `27/27` clip (2026-12-24)

1. Đo biên `(x, z)` thực tế của `21` clip còn lại và cao độ mũi chân `plank-level` (`0.2067`) qua `scratch/probe_batch2_bounds.py` trước khi định cỡ thảm và bục 3D vát cạnh.
2. Chạy `scratch/audit_batch2_proof.py` tạo proof sheet 7×3 `batch2_mat_proof.jpg`, xác nhận `min_y = 0.0000`, `plank-level` `gap = -0.0000`, `breath` `sh_dY = 0.00000` và soi trực quan toàn bộ `21` clip trước khi render.
3. Chạy tuần tự (tránh tranh chấp CPU/cache RAM) bằng `scratch/run_batch2_seq.py` kết hợp cache bit-exact trong `studio_mat.py`, sau đó chạy `scripts/build_gh_pages.py`, `scripts/verify_docs.py --stage all`, `git diff --check`, `pytest tests/test_web_api.py tests/test_atlas_motion.py -q` và chụp Edge kiểm toán đại diện cả 4 tab (`balance`, `gym`, `core`, `breath`). Chờ lệnh người dùng trước khi commit/push.

### Phase 5 · Quy trình Hướng A Làm sạch Bóng, Cơ Đất Sét, Khuỷu Tay & Tab `Thở` (`27/27` clip, 2026-12-25)

1. Chạy proof kiểm chứng trước khi render đầy đủ: `scratch/audit_hA_proof.py` (soi `hA_breath_proof.jpg`, `hA_quality_proof.jpg` — sửa xoắn nách `-97.88°` ở `02-arm-vw`, khâu kín nước 20 đỉnh viền mí mắt chung ở `render_breath60v1.py`, hạ lòng bàn tay lên đầu gối) và kiểm tra nhanh `8/8` clip gym (`scratch/hA_gym_proof.jpg`).
2. Render tuần tự toàn bộ `27/27` clip `1280×720 · 60 fps` (tránh tranh chấp CPU Numba+libx264) qua `scratch/run_hA_all27.py` (`breath60v1` → `rehab60v1` → `gym60v1` → `core60v5`; do server restart giữa `02-bird-dog`, tiếp nối đúng `9` clip còn lại bằng `--clips 02-bird-dog ... 08-childs-pose`).
3. Đối chiếu metadata `cv2` (`1280×720 · 60 fps`), dung lượng thực tế (`13,048,127 B` / `12.44 MiB`), đồng bộ `6` tài liệu lõi, chạy `scripts/build_gh_pages.py`, `scripts/verify_docs.py --stage all`, `git diff --check`, `pytest tests/test_web_api.py tests/test_atlas_motion.py -q` và chụp Edge trực tiếp các tab đại diện. Chờ lệnh người dùng trước khi commit/push.

### Phase 5 · Quy trình Kiểm toán & Sửa gốc 4 lỗi Hình thể–Tiếp xúc (2026-12-25)

1. Đo định lượng điểm tiếp xúc sàn, độ sâu hạ ngực và góc khuỷu/cẳng tay/tay trên trước khi sửa; khóa assertion cứng trong `render_rehab60v1.py` và `render_gym60v1.py` và chạy `scratch/audit_goal4_proof.py` tạo ảnh zoom `goal4_fix_proof.jpg` để soi trực quan cả 4 lỗi trước khi render toàn bộ.
2. Render tuần tự `27/27` clip qua `scratch/run_hA_all27.py` (`2,808.6 s`, exit `0`), xác nhận `cv2` `1280×720 · 60 fps` và dung lượng `13,241,837 B` (`12.63 MiB`).
3. Đồng bộ `6` tài liệu lõi, chạy `scripts/build_gh_pages.py`, `scripts/verify_docs.py --stage all`, `git diff --check`, `pytest tests/test_web_api.py tests/test_atlas_motion.py -q` và kiểm toán Edge Playwright (`audit_hA_edge.py`). Chờ lệnh người dùng trước khi commit/push.

### Phase 5 · Quy trình Hướng A3 Sửa `8` clip (2026-12-25)

1. Đo `frozen_frames`/`memo collisions` trên `01-dead-bug.mp4`, kiểm tọa độ AC joint và `03a-side-plank` (`Rkn`/`Rft`/`Rarm`).
2. Chạy `scratch/audit_hA3_proof.py` soi trực quan `hA3_fix_proof.jpg` (cầu cổ–cơ thang–vai ngoài ở `t=0.50`, `0` collision trên `01-dead-bug`, tiếp xúc phẳng `03a-side-plank`).
3. Render tuần tự đúng `8` clip qua `scratch/run_hA3_8clips.py` (`1,020.3 s`, exit `0`), xác nhận `max_diff` `01-dead-bug` giảm `1.439 → 0.342`, đồng bộ `6` tài liệu lõi, chạy `build_gh_pages.py`, `verify_docs.py --stage all`, `git diff --check`, `pytest` và kiểm toán Edge trực tiếp (`audit_hA3_edge.py`). Chờ lệnh người dùng trước khi commit/push.

### Phase 5 · Quy trình Khóa Sát Thảm Đa Điểm `seat_floor_contacts` (2026-12-25)

1. Chạy `scratch/audit_floor_contacts.py` kiểm định cứng `<= 0.0025` trên cả 4 mốc `t = 0.00, 0.25, 0.50, 0.75` của `8` bài tựa sàn + giữ nguyên `plank-level` (`plinth_gap = -0.0000`) và soi ảnh cực cận `floor_contacts_proof.jpg`.
2. Render tuần tự `8` clip qua `render_core60v5.py --clips 01-dead-bug ... 07-pelvic-tilt` (`947.7 s`, exit `0`), kiểm tra `cv2` `27/27` (`1280×720 · 60 fps`, `13,213,154 B`) và độ mượt `big_jumps = 0`.
3. Đồng bộ `6` tài liệu lõi, chạy `build_gh_pages.py`, `verify_docs.py --stage all`, `git diff --check`, `pytest` và kiểm toán Edge Playwright (`audit_floor_edge.py`). Chờ lệnh người dùng trước khi commit/push.

- Tinh chỉnh bổ sung (`05-plank`, `plank-level`, `06-cat-cow`): kiểm chứng `scratch/audit_catcow_plank.py` (`catcow_plank_proof.jpg`), render lại `3` clip (`210.5 s`, exit `0`), xác nhận `13,200,469 B` (`12.59 MiB`), chạy đủ cổng test và kiểm toán Edge (`core/12`, `core/13`).

### Phase 5 · Quy trình Hướng A4 Cầu Khớp AC & Nhịp Xương Đòn (`5` clip, 2026-12-25)

1. Nâng cấp `blend_trapezius_deltoid()` trong `studio_mat.py`, thêm `scapula_rhythm=True` và `WEIGHTS_ELEV_ARM` riêng cho `5` bài mở chuỗi (`render_rehab60v1.py`: `--moves 1 2 10`; `render_gym60v1.py`: `--clips 04-overhead-press 06-lateral-raise`).
2. Đo kiểm `min_valley` (`0° / 60° / 90° / 135°–160°`) + soi bảng Proof `6` khung `proof_hA_shoulder_ac.png` trước khi render hàng loạt (`404.6 s` rehab + `234.0 s` gym, exit `0`), kiểm tra `cv2` `27/27` (`13,204,180 B`, `big_jumps = 0`) và `gym60v1_grip_zoom.jpg`.
3. Đồng bộ `6` tài liệu lõi, chạy `build_gh_pages.py`, `verify_docs.py --stage all`, `git diff --check`, `pytest` và kiểm toán Edge Playwright (`audit_hA4_edge.py` trên `balance/1`, `balance/2`, `balance/10`, `gym/19`, `gym/21`). Chờ lệnh người dùng trước khi commit/push.

### Phase 5 · Quy trình Thiết kế & Kiểm định Portal Tối giản (`hud19`, 2026-12-25)

1. **Doc-First Lock (`DONE`):** ghi nhận ma trận giải quyết vấn đề, `5` quy tắc tối giản và `5` pattern Fragma-UI vào `PRD.md`, `TECH_ARCHITECTURE.md`, `WORKFLOWS.md`, `POSEBALANCE_MASTER_PHASE_PLAN.md`, `CONTEXT.md`.
2. **Triển khai (`DONE` — `hud19b` Zero-Motion):** gỡ `scroll-snap-type: y mandatory`, bỏ `backdrop-filter: blur`/transition trên `topHUD`/`.quick-row`, bỏ toàn bộ infinite animation và `pointermove` 3D tilt/spotlight; chuyển `topHUD` sang `IntersectionObserver` (`?v=20261225_hud19b`, `?v=astra-hud19b`).
3. **Kiểm định (`PASS`):** `node --check web/static/app.js` exit `0`, `build_gh_pages.py` exit `0`, `audit_hud19_edge.py` (`HUD19_EDGE_AUDIT_OK`, `CONSOLE_ERRORS=0`, `snapType=none`, `barBlur=none`, `discAnim=none`, `overflowX=0` ở `1280×800` & `375×812`, `pagBottom=697`, `asideBottom=705`, `maxRowBottom=633`, `quickNums=0`), `pytest` `30 passed`. Chưa commit/push.
4. **Giải phẫu Trực quan `hud20` (`PASS`):** `node --check web/static/museum.js` exit `0`, `build_gh_pages.py` exit `0`, `audit_hud20_edge.py` (`HUD20_EDGE_AUDIT_OK`, `CONSOLE_ERRORS=0`, `media=350×350`, `paceBottom=798`, `cardBottom=738`, `subnavBottom=790`, `spineHidden=True`, `hasXrayBtn=True`, `barBlur=none`, `snapType=none`, `overflowX=0`). Chưa commit/push.
5. **Tách Giải phẫu & Tự Kiểm Tra `hud21` (`PASS`):** `node --check web/static/{museum,app}.js` exit `0`, `build_gh_pages.py` exit `0`, `audit_hud21_edge.py` (`HUD21_EDGE_AUDIT_OK`, `CONSOLE_ERRORS=0`, `anglesHidden=True`, `orbitHidden=True`, `region6.webp 416×416`, `4/4` ảnh tự kiểm tra loaded, `ctaBottom=704`, `subnavBottom=790`, `overflowX=0` ở `1280×800` & `375×812`). Chưa commit/push.
6. **Sân khấu 3D Liên tục 2 Cột `#secDemo` (`hud22`, `PASS`):** render `web/static/assets/atlas_m9/selfcheck-4step.mp4` (`720×840 @ 60 fps`, `960 frames`, `16.0 s`, `778,104 B`, poster `selfcheck-4step.webp` `16,266 B`, `min_y=0.0000`, `raw_min_y=[-0.0055, +0.0004]`, `max_mad=2.16`, `big_jumps=0`, Base Mesh `38989292ed2dd123`) bằng `exports/atlas_blender_archive/render_selfcheck_4step.py` (Chính diện → 4 vi bước xoay 180° → Sau lưng → 2 vi bước xoay 90° → Nghiêng → Cúi gập 88° trong ngưỡng `70°–115°` → quay về Chính diện); đồng bộ tab mặc định `4 Tư thế tự kiểm tra` (trái: 1 `<video>` `mix-blend-mode: normal` hòa nền `#f2f8f5`, `IntersectionObserver` tự phát/dừng, `Tạm dừng`/`0.5×`, `prefers-reduced-motion`; phải: 4 nút đồng bộ `aria-current="step"` tua trực tiếp `currentTime` + CTA Webcam + `3 Công cụ AI` lưới 3 cột desktop). Allowlist trong `scripts/build_gh_pages.py` & `tests/test_web_api.py`. Kiểm định Edge `HUD22_EDGE_AUDIT_OK` (`CONSOLE_ERRORS=0`, `videoWidth=720`, `videoHeight=840`, `readyState=4`, `overflowX=0` desktop & mobile, `minBtnH=44`, `barBlur=none`, `snapType=none`). Chưa commit/push.
7. **Sửa Seek/Play & Tinh gọn UI Kính Phẳng 2027 (`hud23`, `DONE`):** đổi `preload="auto"`, thêm `pendingSeek` + `loadedmetadata`/`canplay` + tính `inView` đồng bộ + gọi `video.play()` trực tiếp trong sự kiện click cho 4 nút bước; bump `?v=20261225_hud23` / `?v=astra-hud23`; nền `#secDemo` phẳng `#f2f8f5` (tắt `::before`), thu gọn chữ/spacing, bỏ mốc `0–3s` bị cắt và nâng thẻ kính lỏng 2027 (giữ `barBlur=none`, `snapType=none`, không infinite animation). Chưa commit/push.
8. **Bento 3 Cột `#secDemo` (`hud24`, `DONE`):** gỡ thanh chuyển tab ẩn, bày đồng thời cả 3 cột kính lỏng 2027 (trái: nhân vật 3D `selfcheck-4step.mp4`; giữa: 4 tư thế tự kiểm tra + CTA `Quét bằng Webcam →`; phải: 3 công cụ AI `tab1..tab3`), thu gọn khoảng trống phải (`?v=20261225_hud24`, `?v=astra-hud24`), responsive `3 → 2 → 1` cột. Chưa commit/push.
9. **Kính Mỏng Trong Suốt `#secDemo` (`hud25`, `DONE`):** thay nền thẻ trắng đặc bằng kính mờ xanh-bạc trong nhẹ (`rgba(255,255,255,0.22..0.36)`, active gradient `rgba(206,240,231,0.54)`), bỏ viền ngang dưới kicker `3 Công cụ AI`, giữ nền `#f2f8f5`, `barBlur=none`, `snapType=none` (`?v=20261225_hud25`). Chưa commit/push.
10. **Bóng Kính VisionOS `#secDemo` (`hud26`, `DONE`):** nâng 2 cột kính và thanh điều khiển lên mặt kính bóng chéo (`linear-gradient(135deg, ...)` + double-rim specular bevel), gỡ hoàn toàn kiểu hộp lồng hộp (hàng nghỉ trong suốt phân tách đường mảnh, active/hover sáng bóng kính), bỏ khoảng trống dưới kicker `4 Tư thế tự kiểm tra`, giữ nền phẳng `#f2f8f5`, `barBlur=none`, `snapType=none` (`?v=20261225_hud26`). Chưa commit/push.
11. **Clinical Bio-Tech Light 1:1:1 & Motion Quay Tới/Lui (`hud27`, `DONE`):** re-encode `selfcheck-4step.mp4` `-g 4 -bf 0` (`2,477,517 B`, `720×840 @ 60 fps`, `960 frames`) hỗ trợ tua ngược mượt; bỏ auto-play, bỏ nút `Tạm dừng`/`0.5×`, chỉ giữ 4 chấm trạng thái & nhãn góc; bấm bước nào nhân vật tự xoay/cúi mượt tới (`playbackRate=1.65`) hoặc quay lui (`rAF` scrub) và dừng đúng tư thế; `#secDemo` neo sát đỉnh header (`justify-content: flex-start`, nền `#f4faf8`, 3 cột bằng nhau `1:1:1`, eyebrow công nghệ, `?v=20261226_hud27`, `?v=astra-hud27`). Chưa commit/push.
12. **Tối Giản Không Khung `#secDemo` (`hud28`, `DONE`):** bỏ toàn bộ 3 khung hộp bao ngoài (nhân vật 3D trơn & 2 cột trơn trực tiếp trên nền `#f2f8f5`), bỏ double `padding-top` (còn `clamp(20px, 2.8svh, 30px)` sát header), giữ 4 điểm nhấn gradient teal→cyan tinh tế (vạch dọc phân cột, chấm tiến trình 3D, thẻ bước đang chọn và nút `Quét bằng Webcam →`, `?v=20261226_hud28`). Chưa commit/push.
