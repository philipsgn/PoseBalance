# PoseBalance — Canonical Master Phase Plan (`Phase 0–5 Baseline` → `Phase 6–9 Road to Production`)

**Phase 7d · HOLD_VERIFIED (2026-12-17)** — Keep B0 + FT-1. Private Kaggle run `phanphat/17-12-phase7d`, 18/18 inner fits, Tesla T4 ×1, 529.0 s notebook measurement (0.147 T4-h before packaging). At 34 ms, Ex4 c17→c18 MAE 6.222 → 6.361 (3/9 people improved, 0/3 cadences improved). Ex5 pooled MAE 10.704 → 9.019 (6/8 improved) but extras 12.67 → 18.33 per seed and matched specificity 0.4803 → 0.4758. No isolated export, outer scoring, refit or runtime change. Branch 5C OPEN, solo n = 1, clinical validity and Tab 1 subject-disjointness UNVERIFIED.

All 18 inner jobs verified. Ex4 failed cadence and majority, Ex5 failed extra and matched form constraints. Keep the preregistered rule. Proposed next step only: CPU attribution of Ex5 extra events and missed intervals in both directions using saved predictions. No new fit or change to B0 authorized.

**Phase 7c-2c · CPU DONE / HOLD B0** — Ex2 dwell and one-second win give identical matched FT-1 changes at all cadences. B0 → both form percentages 52.19 → 58.61 / 50.39 → 58.10 / 53.08 → 58.46 (native / 34 / 55 ms). FP 49 → 130 / 55 → 131 / 84 → 133, specificity 77.10 → 39.25 / 74.30 → 38.79 / 60.75 → 37.85. No event, IoU, C2/C3 or other exercise drift. No runtime edit. Phase 7d inner audit completed separately. Branch 5C OPEN, solo n = 1, subject generalization and clinical validity UNVERIFIED.

See Phase 7d in Section 7 for the completed inner-only run. No model promotion.

**Phase 7c-2c · Locked CPU protocol** — Entry 5305fb1. scripts/evaluate_tab3_phase7c2_ex2_decoupled_w.py, local JSON, tests/test_ai_reliability.py, existing governance docs. No runtime edit before all gates. Replay all three streams and cadences. Only C1 may change on frozen Ex2 intervals. Dwell uses contiguous W minimum, win uses nearest sampled second (30/29/18 frames). Require invariant events, pairing and controls, improved matched FT-1 form and majority non-regression by person at each cadence. With no approved FP allowance, require specificity not to deteriorate for automatic promotion. Report FP and balanced accuracy separately. Require safety and abort regressions. If held, specify 7d only. Verify locks, pytest, Node, Pages, docs and diff check.

**Phase 7c verification scope** — Root discovery included downloaded repositories and dependency suites under results/ (193 collection errors). Configure pytest.ini with testpaths = tests for the 32 project modules. Verify with python -m pytest --basetemp=.pytest_cache/phase7c. No downloaded files removed.

**Phase 7c · CPU ablations DONE / HOLD B0** — 130 views, 2114 clean view-reps per cadence, 3 streams, 1-thread ORT. At 34 ms, FT-1 Ex5 MAE 5.944 → 4.111 with deepest knee (5/8 people improve), but extras 25 → 39. Ex2 W minimum improves matched form 50.39% → 58.38% without reducing MAE (2.958). Combined E7c-1b + E7c-2a improves pooled MAE 2.992 → 2.738 and matched form 54.33% → 56.01%, yet extras increase 212 → 233. No promotion. Deployment refit, subject generalization and clinical validity UNVERIFIED. Solo n = 1, Branch 5C OPEN.

All three variants and the combined replay failed promotion. Keep B0 frozen. A future validation-only experiment could decouple the retained W scoring frame from the event boundary. Ex4 c18 remains reserved for Phase 7d, no GPU use here.

**Phase 7c · Locked protocol** — Entry 84e38c7. CPU-only scripts/evaluate_tab3_phase7c_fsm_ablation.py, local phase7c JSON, tests/test_ai_reliability.py and governance sync. Frozen B0 versus Ex5 entry/deepest knee and Ex2 W minimum. Reuse clean mask, one-to-one IoU and filtered cadence indices. Rank Ex5 variants by equal-cadence FT-1 target MAE, then form. Combine by exercise for diagnosis. Require strict MAE reduction and majority of recorded people improving on at least two cadences, no form regression or extra increase at any cadence, unchanged other exercises and safety regressions before any integration. Verify six locks, pytest, Node, Pages, docs and diff.

**Phase 7b P0 · CPU attribution DONE, Phase 7 IN_PROGRESS** — At 34 ms (GT / MoCap / pixel / FT-1), Ex5 348 / 200 / 255 / 249, Ex4 420 / 378 / 326 / 354, Ex2 416 / 438 / 490 / 473. Replay of 130 views matches Sprint 0 FT-1 events at native, 34 and 55 ms. No retraining, threshold or runtime change. Solo n = 1, Branch 5C OPEN. Live and clinical validity remain UNVERIFIED.

Working hypotheses: Ex5 FSM return plus adverse residual, Ex4 c18 representation, Ex2 timing/annotation. Original P0 proposal: validate Ex5 return using the knee with the smallest angle observed so far in the rep at the unchanged >155° boundary on inner development folds. Compare misses, extra events, MAE and form before any change. No GPU required for this comparison.

**Phase 7b P0 · Protocol** — Entry e0fdced, prior 130-view report. Allowed: scripts/diagnose_tab3_rep_causes.py, tests/test_ai_reliability.py, local JSON and governance sync. No training or runtime changes. Identical filtered frame indices across MoCap, pixel and FT-1. Retain continuous state, clean-mask scoring and one-to-one temporal IoU matching. Compare matched form and fixed GT intervals. Exit requires prior FT-1 parity, 130 views, 6 locks, docs, Node, Pages, full pytest and diff check.

**Phase 7 · IN_PROGRESS (0-GPU diagnostics DONE; GPU finetunes pending)** — Local deployment replay, 130 views, 1-thread FT-1 edge. Native / 34 / 55 ms raw counts 2044 / 2045 / 2075 vs 2144 view-reps. After valid-mask filtering 2026 / 2027 / 2065. Clean GT 2114 (15 masked per camera), filtered MAE 3.000 / 2.992 / 2.731 reps per view. NB2 test NLL / ECE-15 / Macro-F1 at T=1: 0.9620 / 0.1598 / 0.5057. Keep raw. WebSocket Ex2 primary and fallback pass with mocked inference. Solo n = 1, Branch 5C OPEN. Live accuracy and participant independence UNVERIFIED.

Phase 7b P0 reviewed. Further inner validation pending. Evaluate Cross-View augmentation on inner validation before spending cloud quota on full fitting. HRNet heatmap re-export may use CPU from checkpoint, then check parity and Gate C. No promotion from reused test or cadence comparisons.

**Phase 7 · Sprint 0-GPU protocol** — Entry dac8aa5. Only scripts/audit_tab3_rep_ground_truth.py, scripts/analyze_tab1_calibration_v2.py, tests/test_ai_reliability.py, local results and synced governance docs. Replay native/34/55 ms, all and clean (exclude events assigned to masked segments by maximal temporal overlap, one-to-one positive IoU for form, no label matching). Fit temperature and positive diagonal scales + bias (mean NLL + 0.01 times squared distance to identity) on validation only. Report 10/15-bin reliability and selective risk. No promotion, retraining or runtime edits. Exit checks: 130 views, WS primary/fallback, 6 locks, pytest, Node, Pages, verify_docs and git diff --check.

**Baseline Lock & Road to Production Pointer (2026-12-17):** **`Phase 0–5 = BASELINE LOCKED`** at commit `0d8d278` (`237 passed, 0 failed, 9 skipped`, `6/6` Phase 4 FT-1 SHA-256 locks intact, Gate C `3/3` `p95 <= 1,000 ms/image`, `130`-view `FT-1` cross-cadence + `WebExerciseCoach` `Ex2` guard, Spine–Breathing–Core Mobility Academy + GitHub Pages `_site/`). **`Phase 6 → Phase 9 = ROAD TO PRODUCTION`** is formally specified in Section 7 below (`Phase 6 = EXIT_GATE_PASSED`, `Phases 8–9 = PLANNED / UNVERIFIED`). Keep all 6 core docs strictly synced; never create standalone markdown files in `docs/`.

**Phase 5 · Học viện** — Đầu vào là cổng kiến thức hiện có. Phạm vi gồm web/content_hub.py, web/static/{index.html,app.js,styles.css} và tests/test_web_api.py. Nghiệm thu bằng pytest, Node, build Pages, verify_docs và đối chiếu 6 khóa FT-1. Phạm vi solo n = 1, Branch 5C OPEN.

**Phase 6 · Exit Gate PASS (2026-12-17)** — `breath_360.webm` 279,719 bytes (12 s, 4–2–6) and `posture_levels.webm` 177,996 bytes (6 s), both 12 fps. Reused 10 anatomy loops, verified 12 static posters. Local Playwright on FastAPI and Pages at 375×812 and 1280×900 passed playback, pause, resume, reset, 6/6 exercise links and reduced motion (12/12 posters), zero 404 or horizontal overflow. Pytest 238 passed, 0 failed, 9 skipped (Torch unavailable). FT-1 6/6 MATCH. Solo n = 1, Branch 5C OPEN. Phase 6 committed at dac8aa5.


Final acceptance & solo-scope lock (2026-12-17): Gate C Tab 2 `file → result` latency re-verified `3/3` runs `<= 1,000 ms/image` (`all p95 = 863.91 / 650.61 / 654.86 ms`, `quality_accepted p95 = 864.85 / 652.06 / 657.12 ms`); `130`-view `FT-1` cross-cadence replay (`pad_mode="edge"`, `WebExerciseCoach` peak-gated `Ex2` fix in `src/tab3_coach/web_runtime.py`, preserving `6/6` Phase 4 locks) achieved `98.46%` exact / `99.23%` within-1-rep (`native vs 34ms`) and `70.00%` exact / `93.08%` within-1-rep (`native vs 55ms`, `Ex2` reduced from `17,433` chatter reps to `478 / 478 / 477`); static GitHub Pages bundle (`_site/`) built cleanly. Local live testing scope is restricted to the author (`n = 1`); multi-volunteer pilot is dropped by decision. `Branch 5C OPEN`, rear-bend clinical accuracy, `Scoliosis1K` participant mapping, and multi-volunteer repeatability remain explicitly `UNVERIFIED` / `OPEN`.

Direction 1+ research extensions (`0` GPU, `0` new DL models) complete Tab 2 TTA spatial/Cobb uncertainty propagation (`propagate_cobb_uncertainty`, `estimate_xray_tta_uncertainty`, `enable_tta_uncertainty=False` default retaining one-pass upload) and Tab 1 mechanistic prior-shift analysis (`scripts/analyze_tab1_prior_shift.py`, `results/2026-12-16/ai_reliability/tab1_prior_shift_analysis.json`): on `97` holdout images, `tta_cobb_std_deg` doubles Main Cobb error Spearman (`+0.3253` vs `+0.1639`, AURC `5.1215°`) and `tta_flip_disagreement_norm` lifts NME Spearman to `+0.4587` (`AURC = 0.021578`); on Tab 1 `TEST_SET` (`n=749`, `KL(test||val) = 0.752774 nats`), At T=1.0, source-prior sensitivity gives Macro-F1 0.0960 (empirical validation prior), 0.1427 (uniform), and 0.3618 (mean validation probabilities), compared with raw 0.5057. Inverse-frequency cross-entropy is a plausible mechanism for a source-posterior mismatch. These runs do not establish causality. Runtime remains at `temperature = 1.0` (`HOLD_RAW_T1_DUE_TO_PRIOR_SHIFT`). Branch 5C remains OPEN; volunteer, rear-bend clinical, and live cross-cadence validation remain UNVERIFIED.

Direction 1+ audit repair entry is the reproduced checkout dependency, ambiguous uncertainty label, unsupported causal claim and numerical/UI edge cases. Scope covers Tab 2 Cobb and TTA, the Tab 1 prior-shift report, the Tab 2 UI guard, reliability tests and the five governance docs. Exit requires passing docs and targeted Python/Node regression checks, explicit skips for absent local reports, and reproduction of the diagnostic reports. Gate C retains its existing static-image threshold. The MC microbenchmark does not reaccept the full upload path.

Phase 5 FT-1 runtime separation starts from the Phase 4 source-hash mismatch. Scope covers restoring the two frozen sources from `3455bae`, moving the WebApp adapter, padding and socket-local history into `src/tab3_coach/web_runtime.py`, and updating imports, tests and governance docs. Exit requires six matching Phase 4 source hashes, all deployment-lock tests, the full Python suite, both Node checks and all documentation stages. Branch 5C remains OPEN.

Direction 1 audit repair entry is the independently reproduced runtime and reporting defects. Allowed changes cover the affected adapters, registry, WebSocket, Cobb overlay, two calibration audit scripts, configuration, reports, and regression tests. Exit requires safety and state-isolation checks, a fail-closed temperature gate, overlay parity and the regenerated tie-aware holdout report. Branch 5C remains OPEN.

Direction 1 completes the three independently identified repair groups. Tab 3 reset preserves safety, fallback state is socket-local and readiness requires successful FT-1 session loading. Tab 1 promotion fails closed on invalid or unbound configuration. Tab 2 uses matching Cobb midlines and tie-aware holdout reporting. The 97-image result retains full-coverage MAE 6.9357° and convexity 94.85%. Expected AURC is 5.2837° with tie-order bounds 5.2834°–5.2841°. Branch 5C remains OPEN and volunteer, rear-bend clinical and live cross-cadence validation remain UNVERIFIED.

Branch 5C latency tuning is stopped by decision at `55 ms` pacing, `MediaPipe Full (3 threads)`, and `640 px` max input (`Branch 5C OPEN` solely on the unmet `< 35 ms` / `p95 < 45 ms` Pass 1 gate). Functional live webcam checks on port 8765 closed Chrome five-step scan completion (`chrome_full_three_threads.json`), Edge stationary-warning + skip + Vietnamese TTS + PDF export (`edge_stationary_skip.pdf`), Edge 10/10 fallback Squats rep count (`edge_squats_worker_live_55.json`), and 7-fixture rear-bend negative rejection (`branch5c_contour_negative_recheck.json`). Camera-free verification additionally closed Nhánh 1 minimalist UI + 5-flow product regression (`tests/test_product_regression.py`), Nhánh 3 `PM_008` `c18` `28→29` cold-start ONNX audit (`results/2026-12-16/tab1_v2_live/squats_c18_rep29_audit.json`, `tests/test_tab3_c18_cadence_regression.py`, preserving unmodified FSM/thresholds), and local server Peak RSS (`results/2026-12-16/tab1_v2_live/webapp_memory_probe.json`: `410.680 MB` working set / `576.523 MB` commit with `MediaPipe Full 3-thread VIDEO` + all 3 production ONNX models). Browser-renderer soak RAM, live Tab 3 cross-cadence/worker-only repeatability and form ground-truth, real rear-bend clinical accuracy, and volunteer repeatability remain `UNVERIFIED`.

Branch 5C capture-phase follow-up permits one rAF-aligned capture candidate and its paired replay instrumentation. Entry is the measured first-callback wait in the previous three sessions. Preserve the Full three-thread model, 640 px cap, one frame in flight, reference image alignment, the two-callback endpoint and the existing gate. Finish after three valid Edge comparisons. Keep the branch open when the unchanged gate is missed.

The bounded capture-phase comparison is complete. rAF raised the end-to-end p95 in all six pairs, and the timer arms still missed the unchanged gate. Keep the default timer and Branch 5C open. No further capture-phase iterations are required for this decision.

Branch 5C paint follow-up permits equivalent overlay batching, removal of redundant DOM updates and reuse of the MediaPipe RGB conversion buffer. Compare opt-in candidate and current build at 34 and 55 ms on the same local replay. Keep Full three threads, 640 px, image/pose pairing, gates and the second animation-frame endpoint. Exit requires focused parity checks, three balanced Edge comparisons and documentation verification.

Three complete, balanced build comparisons missed the gate in every arm. The second animation callback followed the first by a median 16.60 ms, while browser UI work p95 was 0.60 ms. Maintain the existing measurement endpoint and keep Branch 5C open.

Branch 5C replay entry is the proven MediaPipe/paint tail and the Tab 3 JPEG fallback. Permit only worker lifecycle, camera pacing, overlay rendering, local replay scripts and focused tests. Use three paired Edge replay sessions and direct Squats replay through the worker to check technical behavior. Require the unchanged webcam gate evidence for closure.

The completed local Edge replay confirms Squats rep parity for one five-rep excerpt at both cadence settings with the worker. All six standing arms remain above the latency gate. Keep Branch 5C open; the replay adds no new live webcam acceptance evidence.

Branch 5C capture optimization covers the webcam JPEG client, timing reports, Squats diagnostics, its WebSocket thread configuration and focused tests. Entry is the demonstrated capture/encode tail in Edge. Exit requires three foreground 34/55 ms comparisons and a live Squats check with Full three threads, the 640 px cap, one frame in flight and existing gate criteria. The worker candidate stays opt-in until verification.

All three worker comparisons missed the unchanged webcam gate in both arms. Keep Branch 5C open and keep the worker opt-in. A live Edge Squats set counted all ten participant-confirmed reps at nominal 55 ms with canvas fallback. Worker-only and cross-cadence live rep parity remain UNVERIFIED. An acceptable latency result is still needed before promotion.

Branch 5C follow-up allows conservative rear-bend input rejection, explicit side-view cues and matched debug 34/55 ms cadence measurements. The 640 px input, Full three-thread extractor, posture and motion requirements, Tab 3 safety and webcam latency gate remain fixed. Exit uses focused regressions, docs verification, and three real Edge repeats with rep evidence.

Branch 5C remains open. All three scored Edge A/B sessions missed the unchanged webcam latency gate in both arms. The web Tab 3 ONNX and FSM counted 28 squat reps on c18 at full rate and at both 34 ms offsets, and 29 at both 55 ms offsets. The cached replay establishes a regression for that clip and live Tab 3 repeatability remains UNVERIFIED. A shared pacing change requires passing latency and rep evidence.

Branch 5C permits an offline verifier for the existing Edge cadence JSON and host CPU samples. Verify the protocol and the measured rows before counting three distinct sessions toward exit.

Branch 5C independent audit authorizes scoped corrections to rear-bend in-memory transport and UI interpretation, plus evidence for the existing Direction A pacing. The same camera and gate parameters apply. Verify Node, the six requested Python modules, and all documentation stages before proposing the repeated Edge acceptance run.

Independent audit reproduced invalid contour acceptance and a cadence-related rep checkpoint flip on a synthetic angle trace. Keep Branch 5C open pending three foreground Edge sessions with actual camera negotiation, cadence, latency, RAM, and rep evidence. The rear-bend numeric output is experimental and its limitations remain UNVERIFIED on real rear-bend data.

Branch 5C Direction A scope keeps MediaPipe Full (three threads), 1-frame-in-flight streaming, QualityGate, PostureScreeningFSM, and original standalone `< 35 ms` / `p95 < 45 ms` Pass 1 gates unchanged. Update `web/static/app.js` camera capture to `640×480` (`frameRate: { ideal: 20, max: 30 }`) and Tab 1 / Tab 3 WebSocket capture pacing from `34 ms` to `55 ms`, implement rule-based 2D back-contour asymmetry estimation (`src/tab1_gait/rear_bend_contour.py`, `POST /api/tab1/rear-bend`, geometric `0°/5°/10°/15°` unit tests, clinical Scoliometer correlation `UNVERIFIED`), bump cache-busters in `web/static/index.html`, and verify Node syntax, docs, and tests before measuring three repeat Edge laptop sessions.

The Phase 5 Tab 1 Edge A/B is a debug-only, within-session comparison of the last two render paths. Entry is the elevated p95 in the instrumented runs. Keep the scan gates, model execution and measurement endpoint. Exit checks require per-arm and paired-block timings, posture quality and CPU-load accounting, plus Node and documentation verification.

Tab 1 Edge paint follow-up allows changes to runner timing, WebSocket instrumentation, Tab 1 browser rendering and related regression tests. Entry is the 81.80 ms live Edge p95. Exit requires regression tests, documentation verification and repeat Edge webcam timings with the original estimator and unchanged gate. Rear-bend clinical verification requires a separate paired reference protocol. The browser photo remains a local visual observation.

Two further Edge captures verified the expanded stage telemetry and both exceeded the original latency gate. Keep the phase gate open. The paired clinical rear-bend reference data remain unavailable.

Phase 5 Tab 1 follow-up permits instrumentation and targeted optimizations of the existing WebSocket and browser paths. Preserve the 35/45 ms budgets, motion gate, selected model and side-bend geometry. Additional front/rear features are projected measures from existing landmarks. An optional rear-bend photo is visual only. Verify Tab 1 regressions and docs, then distinguish measured webcam evidence from tests.

One real Chrome run completed Guided Scan v2 on port 8765. Median/p95 capture-to-UI proxy was 76.4/125.8 ms, above the existing webcam targets. A subsequent live Edge run (`edge_stationary_skip.json`, `edge_stationary_skip.pdf`) verified stationary rejection and skip/PDF export.

The candidate optimizes quality statistics and eliminates the browser Blob-to-ArrayBuffer copy. The motion, hold and latency gates continue to use the existing thresholds. The instrumented real scan remains the exit evidence for the latency and skipped-gait branches.

Allow local JSON timing downloads in debug mode during a scan and at its end. A partial report has diagnostic use and cannot establish a completed webcam run or a passed gate.

The active follow-up permits Tab 1-only CPU thread tuning of the existing live extractor after replay parity checks. The selected model, landmark schema, gait/hold rules and both latency budgets are locked.

Three threads are deployed locally after paired replay parity and complete Chrome scans. The measured webcam p95 still exceeds the locked limit. Subsequent Edge testing closed stationary rejection and skip/PDF (`edge_stationary_skip.pdf`).

The remaining Tab 1 diagnostics cover overlay geometry on non-square mirrored frames and gait-buffer evidence. Both checks preserve the model, motion threshold and scan gates.

Align the preliminary visual checklist with the webcam order by using the existing frontal pose illustration first and rear observations after it.

Require explicit user arming at step 5 after the posture sequence. Allow skip while waiting or armed. Keep the 120-frame motion gate, scoring model, frame quality criteria and latency budget.

The existing sound preview reports the selected browser voice and synthesis lifecycle so voice discovery, completed playback and physical audibility can be verified separately.

The live Edge trial closed the stationary warning and exported skipped-gait PDF checks. The operator confirmed hearing Vietnamese on the laptop in Edge. The measured 81.80 ms p95 remains above the locked webcam budget.

A four-thread replay candidate did not show a consistent improvement on identical inputs. Keep the three-thread production candidate and the existing webcam budget.


Guided Scan v2 covers front standing, rear standing, side standing, side bend, and optional gait. Use a 3 s continuous stable hold, median/IQR from accepted frames, and a 1.75 s transition. Rear standing uses subject-anatomical lateral labels from the unmirrored frame; side bend stays at 90° camera view with 70–115° projected flexion. The webcam gait Motion Gate requires alternating leg motion and pelvis displacement before the frozen ST-GCN-lite can score. Skip stores posture metrics with explicit skipped gait status, with browser-local photo evidence and PDF support. Phase 5 entry is the existing guided scan. Scope is Tab 1 geometry/FSM/motion gate, WebSocket, browser summary, report persistence/PDF and focused tests. Exit requires Node syntax, Tab 1/Web/Advisor pytest and verify_docs for all stages.


Phase 4 FT-1 acceptance is closed after private Kaggle full-cohort refit, seed-42 ONNX parity, three-session 1/2/4-thread laptop comparison and Cobb safety checks. One ORT thread was selected. Outer scoring/tuning remained disabled for the refit. The one-shot directional Cross-View benchmark reused rep-views, and c17→c18 paired CI includes zero. Phase 5 owns webcam→UI measurement and WebApp default integration; no WebApp code/default was changed here. [Execution evidence](../../results/2026-12-14/ft1_aspect_inner/deployment_refit/README.md)

FT-1 deployment refit scope permits an all-subject private training-only notebook, an explicit local ONNX safety adapter, focused tests and laptop verification. Keep the existing full-cohort recipe, seeds 42/123/777, fixed deployment seed 42, 12 epochs, batch 512, both views and the 15-rep mask. Preserve the three fixed checkpoint sources and 25/40 Cobb safety logic. Verify the previously scored outer evidence by hash only. Publish local model artifacts only after parity, laptop latency and safety pass. Do not score outer again or switch the WebApp by default.

FT-1 meets the directional Cross-View point targets on a single reused-benchmark outer replay. Deployment artifact, parity, laptop latency and safety checks subsequently passed. Preserve the rep-reuse and c17→c18 CI caveat in claims. [FT-1 outer results](../../../results/2026-12-14/ft1_aspect_inner/outer_checkpoint_fallback/README.md)

FT-1 outer candidate and gate are frozen. Preflight validated the fold and rep-view identities. Matching outer pixel-metric checkpoints are pending and Phase 4 remains OPEN. [FT-1 outer protocol](../../../results/2026-12-14/ft1_aspect_inner/outer_checkpoint_fallback/README.md)

FT-1 three-checkpoint outer scope locks one candidate before scoring. Refit the same pixel-metric Residual MLP in the 60 existing Cross-View folds at the existing three seeds; no use of held views for fitting or selection. Reuse the fixed checkpoint policy and original mask/FSM/gate. Verify artifact membership, ORT parity and laptop timing, then run one paired outer scoring pass against raw, pixel-only and unmodified integrated MLP. Record benchmark reuse and leave deployment unchanged.

The opt-in FT-1 checkpoint adapter has matched inner labels and passed numerical and laptop p95 verification. Retain Baseline v1 and Phase 4 OPEN. No outer evaluation or WebApp deployment was performed. [FT-1 runtime verification](../../../results/2026-12-14/ft1_aspect_inner/README.md#ft-1--runtime-onnx-và-ba-checkpoint-fsm)

FT-1 checkpoint integration scope allows an explicit ONNX-to-repetition-FSM adapter, its verification script and focused tests. Keep the frozen 18 inner weights, three checkpoint sources, alpha, split, error mask, and all FSM rules. Compare full inner labels against the saved replay, verify numerical parity, and time sequential CPU frames including rep-finalization costs in separate laptop sessions. Baseline v1, web integration, and outer evaluation are out of scope.

The three-checkpoint FT-1 policy leads its matched inner comparison at 0.5432 clean Macro-F1. This is development evidence on reused inner data. Retain Phase 4 OPEN and Baseline v1 until the existing gate is satisfied. [FT-1 checkpoint replay](../../../results/2026-12-14/ft1_aspect_inner/README.md#ft-1--dùng-góc-pixel-ở-ba-checkpoint-cố-định)

FT-1 checkpoint-fallback execution scope allows one offline CPU replay of the 18 archived inner artifacts. Substitute the pixel-only FSM decision for Arm V-W shoulder symmetry, Leg Lunge knee flexion depth and Squats knee symmetry. Reuse the existing FSM and gate; no fitting, threshold search, outer scoring or deployment change.

Keep integrated FT-1 inner-only after failure attribution in subsets 2 and 3. Its small incremental gain over pixel-only does not justify another evaluation on the reused outer benchmark. Retain Baseline v1 and Phase 4 OPEN. [Integrated inner rep audit](../../../results/2026-12-14/ft1_aspect_inner/README.md#audit-thất-bại-ở-inner-2-và-3)

Integrated FT-1 passed inner laptop parity and latency with 18 verified fits. Inner clean Macro-F1 was 0.5316. Baseline v1 stays frozen, Phase 4 OPEN and no outer re-score was performed. [Integrated FT-1 verification](../../../results/2026-12-14/ft1_aspect_inner/README.md)

FT-1 integration is implemented with verified input shift and historical-MLP runtime diagnostics. Inner training and candidate parity remain pending. Phase 4 remains BASELINE_FROZEN / OPEN; outer was not rescored. [Integrated FT-1](../../../results/2026-12-14/ft1_aspect_inner/README.md)

FT-1 integrated inner scope allows scripts/tab3_aspect_ratio_inner.py, offline verification, and one private T4 notebook. Train at most 18 matched inner fits with pixel-metric angles in histories and MoCap-minus-pixel targets. Keep the original Residual MLP, 12 epochs, batch 512, seeds 42/123/777, 50% limb residual and raw pixel trunk. Compare raw, archived parent and pixel-only control. Check the original mask, split, FSM and comparator budgets. Verify integrated ORT parity and laptop latency. Outer evaluation and deployment remain unchanged.

One FT-1 outer replay met both directional F1 thresholds on the reused benchmark and passed standalone geometry parity/latency on ORT 1.32.0. Phase 4 remains BASELINE_FROZEN / OPEN because the integrated causal calibration exit criteria remain unresolved. [FT-1 one-shot verification](../../../results/2026-12-14/ft1_aspect_ratio/outer_once/README.md)

FT-1 outer confirmation authorized for one fixed replay. Scope scripts/tab3_aspect_ratio_outer.py and local evidence only. Validate the frozen geometry, grouped 60 outer fold archives and matched raw/parent before scoring. Preserve split, mask 15, FSM and full exit gate. Check same-formula ONNX parity <= 1e-4 and four-thread CPU latency < 2 ms/frame for the angle stage. Record benchmark reuse and retain Baseline v1 pending exit acceptance.

Freeze one dimension-aware FT-1 candidate for future outer confirmation. Subsets 3 and 6 did not meet the original inner rule. Keep Baseline v1, Phase 4 OPEN and the outer evaluation unopened. [FT-1 inner follow-up](../../../results/2026-12-14/ft1_aspect_ratio/README.md#truy-nguyên-tập-inner-3-và-6)

The zero-GPU FT-1 replay is complete on inner validation. The candidate improved both directions and 8/10 subsets. Keep Baseline v1 and the original Phase 4 gate until acceptance on the required evaluation. [FT-1 geometry replay](../../../results/2026-12-14/ft1_aspect_ratio/README.md)

FT-1 dimension-aware replay execution is limited to scripts/tab3_aspect_ratio_validation.py and local evidence in results. Entry requires the frozen inner ledger, NB1 cache and upright video metadata. Use the existing FSM and inner advancement rule. Verify raw and parent pairing, split, mask and documentation. No new fits or outer test.

The next FT-1 proposal is a zero-GPU geometry replay on frozen inner rows. Test the same coordinate restoration in both views against archived raw and parent. Phase 4 acceptance remains OPEN. [FT-1 rep audit and proposed protocol](../../../results/2026-12-14/ft1_rep_balance/README.md)

The FT-1 Oracle checkpoint audit completed on inner validation only. No promotion or Phase 5 change followed. [FT-1 Oracle checkpoint audit](../../../results/2026-12-14/ft1_rep_balance/oracle_checkpoint_readout.md)

FT-1 Oracle checkpoint audit execution. Authorized offline files scripts/tab3_oracle_checkpoint_audit.py and focused tests. Entry is the frozen inner rep-balance ledger; score only matched real inner rows with the original FSM. Use Gate B and Oracle-2D for all/clean and valid clean MoCap only for reference. Verify split, 15-rep mask, original raw labels, paired frame coverage and checkpoint transitions. Zero new GPU fits, no outer reuse, no runtime or Phase 5 change; original gate applies.

FT-1 next isolates input and checkpoint errors on inner validation only. Baseline v1 and Phase 5 remain unchanged. [FT-1 rep-balance error audit](../../../results/2026-12-14/ft1_rep_balance/README.md)

Rep-duration balancing completed inner validation without supporting promotion. Baseline v1 and the existing gate stay in effect. [FT-1 rep-balance validation](../../../results/2026-12-14/ft1_rep_balance/README.md)

FT-1 repetition-duration execution scope. Authorized offline files are scripts/tab3_rep_balance_validation.py and focused tests; reuse existing trainer and paired scorer. Run at most 18 private GPU inner fits with only source-training weight changes. Verify identical nonzero mask and optimizer budget, per-exercise mass and paired raw/parent comparisons. No outer test, runtime or Phase 5 change.

The FT-1 rep-balanced proposal is scoped to inner validation only. Baseline v1 and the closed outer test remain in effect. [FT-1 margin failure audit](../../../results/2026-12-14/ft1_limb_event/README.md)

The zero-GPU margin guard has completed inner validation without supporting promotion. Baseline v1 and open Cross-View status remain in effect. [FT-1 margin results](../../../results/2026-12-14/ft1_limb_event/README.md)

FT-1 margin-guard execution scope. Authorized files are scripts/tab3_margin_guard_validation.py and focused tests. Use archived inner predictions and Gate B cache only, with zero fits. Check the frozen split, mask and baseline labels before cross-fit. Keep the production FSM and existing advancement criterion. Outer test and Phase 5 are out of scope.

The FT-1 raw-margin guard proposal is scoped to inner validation. Baseline v1, Phase 5 and the closed outer test remain unchanged. [FT-1 limb-event rep audit](../../../results/2026-12-14/ft1_limb_event/README.md)

FT-1 limb-event weighting is recorded as a completed inner-validation experiment. No promotion, outer test, Phase 5 change or gate closure followed. [FT-1 limb-event validation](../../../results/2026-12-14/ft1_limb_event/README.md)

FT-1 limb-event weighting execution scope. Authorized offline code: scripts/tab3_limb_event_validation.py, the existing Tab 3 trainer and paired validation helpers, and focused tests. Run at most 18 private T4 inner fits. Double only eligible source-training loss weights near the preregistered MoCap markers. Verify unchanged split, mask, sample and optimizer-step counts against archived controls. Outer test and Phase 5 remain out of scope.

A single FT-1 limb-event weighting follow-up is proposed for inner validation. Original split, 15-rep mask, gate and Baseline v1 remain in effect. [FT-1 polarity audit](../../../results/2026-12-14/ft1_source_offset/README.md)

FT-1 one-way correction finished inner validation without supporting promotion. The original gate and frozen Baseline v1 remain in effect. [FT-1 one-way results](../../../results/2026-12-14/ft1_source_offset/README.md)

FT-1 one-way correction execution scope. Authorized offline code: scripts/tab3_exercise_routing.py shared cross-fit runner, scripts/tab3_polarity_validation.py and focused tests. Use archived labels only with zero fits. Verify frozen split, 15-rep mask and paired inner metrics against four archived controls. Preserve the original gate. Outer test and Phase 5 remain out of scope.

The FT-1 source-offset rep audit is complete. A zero-fit one-way correction is specified for inner validation only. Phase 5 is unaffected. [FT-1 rep audit](../../../results/2026-12-14/ft1_source_offset/README.md)

FT-1 source-offset validation is complete and did not meet the original gate. Baseline v1 stays frozen and Phase 5 is unaffected. [FT-1 source-offset results](../../../results/2026-12-14/ft1_source_offset/README.md)

FT-1 source-offset execution scope. Authorized offline files are scripts/tab3_source_offset_validation.py, shared multi-view validation helpers, and focused tests. Run at most 18 private GPU inner fits using aligned source-view Oracle-2D only. Validate against three archived controls on identical inner reps. Keep original split, mask, scoring and gate. Outer test and Phase 5 are out of scope.

The FT-1 source-offset proposal keeps Baseline v1, the frozen split, error mask and original acceptance criteria. No outer test or Phase 5 change. [FT-1 failure analysis](../../../results/2026-12-14/ft1_multiview/README.md)

FT-1 exercise routing was evaluated on inner validation only. No promotion or phase gate closure followed. [FT-1 cross-fit results](../../../results/2026-12-14/ft1_multiview/README.md)

FT-1 exercise-routing execution scope. Use scripts/tab3_exercise_routing.py, the paired-row loader in scripts/tab3_multiview_validation.py and focused tests. Cross-fit on the archived inner predictions with no GPU fits. Preserve frozen people, mask, scorer and advancement rule. Outer test and Phase 5 are out of scope. Verify the routing tests and documentation.

FT-1 proposed exercise routing preserves Baseline v1 and the original acceptance protocol. Outer test remains closed. [FT-1 rep audit](../../../results/2026-12-14/ft1_multiview/README.md)

FT-1 multi-view inner validation is complete. The original gate, frozen Baseline v1 and closed outer test remain in effect. [FT-1 multi-view results](../../../results/2026-12-14/ft1_multiview/README.md)

FT-1 multi-view execution scope. Authorized offline files: scripts/train_tab3_cloud.py (optional batch transform), scripts/tab3_lunge_validation.py (shared validation runner), scripts/tab3_multiview_validation.py and focused tests. Run at most 18 new private GPU inner fits under the locked projection protocol. Reuse archived controls. Verify exact optimizer budgets, split, mask and paired inner rows before reporting. Outer test and Phase 5 are out of scope.

FT-1 retains Baseline v1 and the existing gate. The proposed 18-fit multi-view experiment is scoped to inner validation. [FT-1 analysis and protocol](../../../results/2026-12-14/lunge_inner/README.md)

FT-1 nested validation finished. The raw-knee candidate stayed below raw on pooled Macro-F1. Keep Cross-View OPEN, outer test closed and Baseline v1 frozen. [FT-1 validation](../../../results/2026-12-14/lunge_inner/README.md)

FT-1 Leg Lunge inner validation execution. Authorized scope: scripts/tab3_lunge_validation.py, src/tab3_coach/exercise_fsm.py (opt-in checkpoint input), and tests/test_tab3_lunge_validation.py. Reuse frozen subject split and mask. Run 18 new private GPU fits from the saved plan, then verify fit ledger and F1 all/clean locally. Outer test and WebApp are out of scope. Original exit criteria apply.

Leg Lunge extension follow-up is documented as a single validation proposal under FT-1. Original split, mask and exit criteria apply. No test replay or WebApp implementation was carried out. [Leg Lunge audit](../../../results/2026-12-13/nb4_13_12/rep_flip_audit/README.md#leg-lunge--duỗi-gối-c17c18)

### Baseline v1 Freeze & Phase 5 Web-App-First Decision (2026-12-14)
Phases 0–4 are frozen as **Baseline v1** (`Phase 0 DONE`, `Gate B DONE`, `Gate A PASS`, `Gate C CLOSED/PASS`, `Phase 4 BASELINE_FROZEN — Cross-View F1 OPEN`) to unblock **Phase 5 (`Web App First`)** end-to-end build & real-hardware measurement before executing the **Post-Baseline Finetune v2 Backlog (`FT-1..FT-4`)**.

- **Branch 5A (`src/advisor/`) — `DONE`:** SQLite persistence (`ProfileStore`), cross-tab reconciliation, async Vietnamese template advisor (`AsyncAdvisorWorker`), `fpdf2` PDF export, `4/4` `tests/test_advisor.py` PASS.
- **Branch 5B (`web/`) — `BUILT / MOCK-VERIFIED`:** FastAPI + `1-frame-in-flight` WebSockets (`/ws/tab1/posture`, `/ws/tab3/coach`), `web/content_hub.py` (`6` curated Vietnamese narrative articles with `0` reading-time badges & inline `sections[].image_url` photos + `4` curated Vietnamese `Tin tức Cột sống` briefs opening directly in `#articleModal` with bottom source verification links to `NIH MedlinePlus`/`SSR`/`Harvard Health`/`[1]–[6]` DOIs), `0` cartoons & `0` duplicate image references across `#portalView` and `#workspaceView`, two-space **Warm Humanist Editorial** UI, transparent `posebalance-logo.png`, **Duotone Editorial Organic SVG** UI icons, and `10` overlap-free `480×480` `.webm` loops (`10/10` Web & Advisor pytest PASS).
- **Branch 5B Doc-Locked Minimalist Workspace & Guided 4-Step Webcam Scan Pipeline:** Preserves the 6-Band Editorial Portal + `#preScreenView` (`6`-step WebP wizard) and updates **`#workspaceView`** to a **Guided 4-Step Minimalist Equal-Height 3D + Aspect-Locked Scan Stage** (`body.in-workspace`: seamless soft Ice-Azure -> Mint gradient without hard horizontal divider lines, compact top-right `☰` Menu pill `#btnWsMenuToggle` -> `#wsMenuDropdown` with `← Trang chủ`, `#portalFooter` hidden outside Portal, result-gated `#workspaceFooterDock` hidden until real scan completion, dynamic `key:value` KPIs hidden until measured, **auto-start `getUserMedia`** with dynamic `videoWidth/videoHeight` aspect lock & `object-fit: cover`, **multi-cam `#t1FlipCamBtn`/`#t3FlipCamBtn`** auto-hidden on 1-cam laptops, permanently docked equal-height `248px` 3D reference `#t1RefFrame`/`#t3RefFrame` with equal-width `1 · 2 · 3 · 4` `.ref-step-bar` + `.is-done`, Tab 1 **icon-only monochrome `Quét` | `Tải lên`**, **Guided 4-Step Live Scan Pipeline** [`#t1GuideBanner` + `#t1HoldBar` directional cues `lùi ra / tiến gần / xích trái-phải → Đã khớp · Giữ yên 3s → auto 1→2→3→4`, optional `#t1VoiceToggle` `vi-VN` voice + chime, and auto-opening **`#t1ScanSummaryPanel`** upon 120-frame gait completion], Tab 2 `2`-step Upload→Analysis, Tab 3 `2`-step Setup→Smart Mirror, dev JSON gated behind `/?debug=1`, and `?v=` cache-busting) — followed by **Branch 5C** live laptop/browser latency & RAM profiling (`< 35 ms/frame` Pass 1, `<= 1,000 ms/image` Tab 2 upload).

Phase 4 remains OPEN after the single raw-trunk replay. The candidate remains below the existing Cross-View rep Macro-F1 criterion and was not promoted for deployment. [Raw-trunk audit](../../../results/2026-12-13/nb4_13_12/raw_trunk_acceptance.md)

Phase 4 locked replay scope. Use the fixed raw-trunk/50%-limb vector for one CPU pass over the archived 90 folds. Authorized files are scripts/tab3_residual_study.py and tests/test_tab3_residual_study.py. Keep the frozen split, 15-rep mask and original scorer. Test with synthetic folds before the single real replay, then verify_docs. The original exit criteria apply.

Phase 4 remains OPEN. A single NB4 post-result candidate is documented for later CPU verification from the same fold archives. Its measured results are recorded above. [Rep flip audit](../../../results/2026-12-13/nb4_13_12/rep_flip_audit/README.md)

Phase 4 remains OPEN after the NB4 α=0.50 study. The model improves pooled Cross-View angle MAE but regresses rep F1. The original exit criteria and Phase 5 dependency still apply. [NB4 audit](../../../results/2026-12-13/nb4_13_12/README.md)

### Phase 4 fixed residual study
Entry: Gate C closed and historical NB4 available. Authorized code: Tab 3 trainer, audit and study scripts, NB4 and focused tests. Gate B Residual MLP only, 12 epochs, batch 512, seeds 42/123/777; 30 LOSO and 60 Cross-View fits. Preserve fold memberships and the 15-rep error mask. Record checkpoints and held-out pre-clamp residuals. Lock alpha=0.50 before evaluating alongside fixed references 0.00/1.00. Verify with pytest and verify_docs. Exit gate remains unchanged and Phase 4 remains open pending trained results and runtime acceptance.

Phase 4 acceptance audit found NB4 runtime and safety checks passed, with calibrator median 0.283 ms and p95 0.389 ms on 600 timed laptop frames, 22 tests passed, and archived trained-model parity 3.81e-5. Phase 4 remains OPEN because Gate B Cross-View all-rep Macro-F1 fell from 0.4973 to 0.4635 and clean Macro-F1 from 0.4983 to 0.4643. LOSO improved. The archive omits per-direction held-out predictions. Phase 5 awaits the Phase 4 Exit Gate. [Acceptance evidence](../../../results/2026-12-13/phase4_acceptance/README.md)

Gate C is CLOSED (PASS) under the approved post-result static budget. Production winner HRNet-W18 FP32, NB3 13-12-nb3, uses three ORT intra-op threads, one inter-op thread and intra-op spinning disabled. Three independent default-runtime sessions qualified, with pooled file-to-result p95 478.42 ms overall and 481.58 ms for quality-accepted requests. Trained parity 1.81e-5 and 34/34 Tab 2 and QualityGate tests passed. Phase 4 acceptance is now active. [Acceptance evidence](../../../results/2026-12-13/gate_c_tuning/README.md)

Acceptance replays on the approved HRNet-W18 FP32 artifact (2026-12-13) failed the static p95 budget across sessions. Baseline file-to-result p95 was 1247.19, 828.69 and 1734.97 ms. The 4-thread ORT configuration with intra-op spinning disabled recorded 658.02, 561.90 and 1364.99 ms, with pooled p95 1133.79 ms. Gate C remains OPEN on latency. Phase 4 awaits the Phase 3 Exit Gate. [Acceptance evidence](../../../results/2026-12-13/gate_c_acceptance/README.md)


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


For the authorized future run, keep 30 epochs and the common batch target of 8 for the three eligible candidates, using the same fold membership, seed-specific augmentation and CLAHE. Keep the existing optimizer and scheduler. Record that initialization differs by architecture (timm HRNet and the upstream RTMPose backbone checkpoints). Compute per-seed CV means and sample SD across seeds, without treating the 15 correlated fold results as independent. Select each refit seed from the five-fold mean Cobb MAE on development, refit on 384 and score the fixed 97 once per refit. Preserve the three registered Gate C anatomy metrics and the 35 ms laptop budget. Retain YOLO11n-Pose as a fold-0, three-seed diagnostic baseline on the same holdout and exclude it from winner selection. Export each eligible model, retain its parity evidence and replay the same laptop inputs and four CPU threads. Candidate selection in NB3 is provisional until full Gate C evidence. For the cloud step, use the revised repository checkout and notebook together. The isolated Linux CUDA stack, VRAM and trained outcomes are UNVERIFIED until that run is authorized.

### Phase 3 local geometry and official comparator preflight (2026-12-12)

Entry: Phase 2 laptop prerequisite satisfied and user approved local work. First harden Tab 2 runtime geometry eligibility, Cobb and forwarding. Keep Gate C confidence, coverage, split and historical CV formula. Scope: Tab 2 scope, solver and inference, focused tests, five governance docs and local CPU evidence for pinned official RTMPose-s/m. Retain eligible vertebral IDs and ignore invalid vertices outside the measured region. Test invalid, partial and full inputs. Profile archived NB3 on the laptop using development images. Attempt official architecture CPU preflight without T4. Mark any missing runtime evidence UNVERIFIED and leave Gate C OPEN while criteria are unmet. Run full pytest and verify_docs --stage all.

The integrated NB3 CPU probe passed loss, backward and decoded ONNX parity for HRNet-W18 and official RTMPose-s/m. Maximum PyTorch/ONNX differences were 3.76e-5, 9.69e-8 and 8.20e-8 respectively. GPU training and trained laptop results remain UNVERIFIED. [Smoke evidence](../../../results/2026-12-12/phase3_local/nb3_integrated_preflight.json)

Phase 3 local check (2026-12-12): Tab 2 excludes geometrically invalid vertebrae from coverage and Cobb computation. The duplicate 68-landmark fixture returns CHEST_INCOMPLETE, empty Cobb values and forward_to_tab3=false. The archived NB3 HRNet-W18 replay on 12 development images (24 runs, four CPU threads) measured 506.62 ms median and 726.94 ms p95 from file to response. Gate C stays OPEN with PARTIAL_EXPORTED, pending a trained official comparison and laptop latency acceptance. Official MMPose v1.3.2 RTMPose-s/m configs adapted to 68 landmarks passed CPU forward/backward and ONNX decoded parity on one development image with random weights (coordinate error 0; max score error 5.15e-5 / 3.62e-5). Trained accuracy, export parity and end-to-end latency of the official comparators remain UNVERIFIED. [Local evidence](../../../results/2026-12-12/phase3_local/README.md)

### Phase 2 bounded Tab 1 confirmation (2026-12-12)

The locked 3-thread FFmpeg / 2-thread MediaPipe Full profile passed 18/18 file-ready runs across three laptop sessions, including controlled CPU load. Median 2.59 s, p95 2.67 s, max 2.74 s. All 60 frame indices, timestamps and stock 6 Hz responses matched. The targeted latency hold is cleared. Gate C criteria remain in force. [Evidence](../../../results/2026-12-12/tab1_bounded_confirmation/README.md)

Entry: approved approach A and preserved prior replay evidence. Keep Full two poses, exactly 60 samples at 6 Hz, the same NB2 and strict ready-file <3 s limit. Run three independent sessions with a fresh dense reference, equal sampled outputs, and one controlled-load session. Allow upload timing instrumentation and local audit scripts. Select among FFmpeg 2/3/4 with two pose threads. Confirm one locked profile. If it misses, apply the same bounded confirmation to physical core separation with the same pose settings. Verify tests and docs. Transition only on full qualification, keep default dense behavior.

### Pre-Phase 3 cross-tab review (2026-12-12)

Read-only reviews and fresh sequential benchmarks completed. Keep the Phase 3 handover on hold under the requested stability requirement. The earlier Tab 1 session passed 30/30 and the new sessions passed 1/3 and 6/6 with unchanged responses. Preserve the locked thresholds. The Tab 2 forwarding defect belongs to Phase 3, and the Tab 3 feature and consumer issues remain in their owning phases. [Review evidence](../../../results/2026-12-12/pre_phase3_review/README.md)

### Phase 2 MediaPipe Full two-pose CPU work (2026-12-12)

Outcome: clear the targeted Phase 2 latency hold after 30/30 laptop runs under 3 s, with the same stock 6 Hz responses. Phase 3 follows the existing comparator and latency requirements. The 6 Hz path remains opt-in. [Laptop results](../../../results/2026-12-12/mediapipe_two_pose/README.md)

Entry: the locked 10 s extra-person fixture, Full two-pose MediaPipe graph, fixed 60 source frames and NB2. Benchmark only this Phase 2 upload path. Profile the existing native invocation and Python overhead. Test the installed C option for CPU inference threads with the same delegate family and weights, and compare the resulting image-coordinate landmarks, tracking output and final NB2 result with the stock 6 Hz path and fresh dense replay. Keep native changes behind a local diagnostic until latency and parity qualify. Scoped code: upload replay harness and relevant pose adapter or tests if needed. Measure repeated ready-file latency including fresh decoder and graph. Use results/2026-12-12/mediapipe_two_pose/ for evidence, then run full pytest and verify_docs --stage all. Keep existing gate thresholds and defaults. Hold Phase 3 unless the original readiness conditions are met.

### Phase 2 two-person upload repeat (2026-12-12)

Outcome: hold entry to Phase 3. Repeated 10 s extra-person replay at 6 Hz preserved the selected decisions and missed the latency requirement. The exact scheduling prototype remains local and the original thresholds still apply. [Laptop results](../../../results/2026-12-12/latency_two_pose/README.md)

Entry: archived 1080p extra-person fixture, MediaPipe Full two-pose contract, NB2, and prior Phase 2 timings. Scope: local replay harness and Tab 1 upload internals only if evidence supports an exact optimization. First benchmark decoder and MediaPipe CPU partitioning with request-local worker state and bounded transfer. Preserve every scheduled frame, source timestamps, two-pose tracking order, NB2 thresholds, and the dense path. Compare a fresh dense replay with each sampled response and an exact 6 Hz baseline. Measure ready-file latency including fresh graph and file open in an independently repeated qualification. Describe worker startup outside measurement explicitly if testing an idle service worker. Record results in results/2026-12-12/latency_two_pose/. Exit: full pytest and verify_docs --stage all. Keep Phase 3 paused while the original upload threshold or sampling validity remains unresolved.

### Phase 1–2 latency root-cause and 6 Hz follow-up (2026-12-12)

Entry: the four unchanged 1080p fixtures, archived NB2 ONNX, MediaPipe Full selection and previous laptop report. Phase 1 permits Gate B audit instrumentation and narrowly scoped laptop replay settings. Capture paired per-frame wall and process CPU timings, contemporaneous laptop CPU load and repeat consistency, then compare controlled benchmarks if useful. Use the original decoded-frame resize-to-pose boundary and retain every scored frame. Phase 2 permits focused edits to shared file I/O, the Tab 1 upload path and audit, and the related tests. Preserve 60 sampled frames over 10 seconds, actual source timestamps, full MediaPipe weights, the configured pose count and NB2 thresholds. Compare the full path and exact paired 6 Hz outputs while measuring complete ready-file latency, including startup. Test any approximate decoder behavior separately from exact decoding. Save fresh repeated laptop evidence in results/2026-12-12/latency_root_cause/. Run full pytest and verify_docs --stage all. Phase 3 remains held while either established threshold or sampling validity remains unresolved.

The isolated Gate B replay at AboveNormal priority passed 20/20 runs on the existing scenes. The archived model and thresholds remain locked. Upload acceptance, including two-pose replay and sampling validity, remains an independent Phase 2 condition. [Laptop measurements](../../../results/2026-12-12/latency_root_cause/README.md)

### Phase 1–2 laptop latency follow-up (2026-12-12)

Entry: frozen Gate A/B selections and the Phase 0–2 readiness evidence. First profile Gate B Full Pass 1 on the same four replay scenes with bounded OpenCV/decoder threads, using repeated per-scene timing and retention/reference checks. Allowed Phase 1 files: shared video I/O, `scripts/audit_gate_b_readiness.py`, and focused tests. Record detection, mean/median, p95, and errors for every scene before Phase 2. Then compare the archived NB2 upload path with bounded decoding and uniform frame sampling using the existing Full extractor, one or two poses as specified, and the same NB2 export and classifier contract. Allowed Phase 2 files: `src/tab1_gait/clip_upload.py`, `scripts/audit_tab1_postcapture.py`, focused tests, and a validation-only sampling audit. Explain output agreements and disagreements before recommending runtime promotion. Exit: rerun existing phase tests, full pytest, and `scripts/verify_docs.py --stage all`; save laptop evidence under `results/2026-12-12/latency_followup/`. Keep all gate thresholds and decisions. Phase 3 implementation remains paused if a latency target is missed or the selected upload policy has unresolved validity.

Outcome: Phase 1 stress p95 and Phase 2 file-ready budget remain open. Keep the archived gates and Phase 3 hold. Compare same-scene native MediaPipe and scheduler measurements, then resolve 10 s file-ready tail latency and the upload sampling validity before reopening entry. [Laptop timings, commands and test logs](../../../results/2026-12-12/latency_followup/README.md)

### Phase 0–2 production-readiness audit before Phase 3 (2026-12-12)

Readiness review records Phase 0 reproducibility pass, Phase 1 stress tail-latency failure and Phase 2 file-ready latency failure despite compatible cached-poses scoring. Historical Gate A/B remain intact and the Phase 3 readiness hold remains active. The private T4 study completed 12 arm/seed fits and verified the candidate separately from deployment artifacts. [Readiness report](../../../results/2026-12-12/phase0_2_readiness/README.md)

Entry: existing Phase 0/Gate B/Gate A decisions and completed archived pipeline audit. User explicitly holds new Phase 3 implementation. Phase 0 allows manifest/EDA runner and local reports. Phase 1 allows comparator replay and focused core vision timestamp/pose-loss tests or fixes. Phase 2 allows the archived Tab 1 input boundary, resumable 2×2 research runner/notebook, and post-capture timing with existing assets. Verify each phase before working on the next. Keep validity, parity and latency criteria already locked. Deployment UI and prospective data stay outside this audit. If a private GPU run cannot complete, preserve checkpoints and record the blocker without promoting an artifact. Sync governance and run full pytest plus `verify_docs.py --stage all`.

### Archived output integration verification (2026-12-12)

Archive-only verification is complete. Tab 2 Python runtime and parity pass, but NB3 remains partial and exceeds the 35 ms budget. Keep Phase 3 active for the official comparator and latency acceptance work. NB1–NB4 integrity, Tab 3 technical replay and 104 passing tests are documented. Phase 4 and Phase 5 acceptance remain pending. [Pipeline report](../../../results/2026-12-12/pipeline_verification/README.md)

Local Phase 3 wiring tests passed before the Tab 1 diagnostic. The Tab 1 geometry correction covers the gait preprocessor, static posture metrics and their webcam/photo call sites, with fixed aspect-ratio fixtures. Leave phase decisions, visibility and framing criteria in place.

Entry: NB3 locally verified `PARTIAL_EXPORTED` and existing user-approved archive-only verification. First scope work to Tab 2 film-scope output, its tests and the replay driver. Partial films expose regional reference tilt only, measured from a valid consecutive segment, and cannot forward to coaching. Closed quality paths do not expose global estimates. Keep the established confidence/count and latency criteria. Once the local Phase 3 check finishes, permit the Tab 1 preprocessing/replay boundary correction for normalized video coordinates and its focused tests. Tab 3 is read-only diagnostic replay and NB1 preflight. No new training, datasets or web implementation. Exit evidence: artifact lock, fresh CPU replay timings, fold/mask evidence, full pytest and docs verifier, plus per-stage decisions in `results/2026-12-12/pipeline_verification/`. Phase 3 stays open until the existing exit criteria are met.

### Approved research follow-up, frozen before T4 (2026-12-12)

Latest Phase 3 evidence: NB3 Kaggle `COMPLETE`; local `PARTIAL_EXPORTED`; selected HRNet-W18 has coordinate/confidence parity `1.4633e-5`. No winner where comparator completeness is required. The trained export still exceeds the existing 35 ms budget. Continue Phase 3 review with official comparators while keeping the prepared Tab 1 research notebook queued. The eight-epoch study was diagnostic. Select Phase 4 demo exercises from paired held-out calibration evidence by exercise and camera direction. [Local output manifest](../../../results/2026-12-12/research_review.md)

Entry for local preparation: user approved a 2×2 class-balance × augmentation research run. Allowed files: `scripts/train_tab1_prior_study.py`, focused tests, optional local Kaggle handoff bundle under `results/`, and governance docs. Cloud execution follows the active Gate C review and uses existing ST-GCN-lite and private Scoliosis1K input only. Exit: validation-only selection saved before the single three-seed selected-arm test stage, per-class sensitivity/specificity and PPV scenarios, seed SD and separate sequence CI. Use the existing Gate A table for its historical result. Eight-epoch runs are diagnosis. Use PyTorch/ONNX tests, a no-training data preflight and `verify_docs.py --stage all` before cloud use. No gate criteria change.

Phase 5 Gate D: user authorized the two-day internal spike with three written consents. Preserve preregistration before recording and signed permissions in local-only storage. No outside participant recording before faculty approval and signed consent. The spike measures feasibility and repeatability, and does not replace the wider optional pilot or amend an acceptance threshold. Primary project work stays on Phase 3 until its exit is met.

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

Exit evidence: 15 short diagnostic fits completed, with 15 sample label checks, validation-locked coverage curves and a 53-cluster sensitivity analysis. Neither the archived Gate A decision nor the Phase 3 exit criteria change. Tab 3 raw strata and local video/HRNet replay are available. Paired calibration effects by stratum, new NB3 artifacts and live-web measurements remain pending. Gate D remains optional and outside the critical path. See the [local research review](../../../results/2026-12-12/research_review.md).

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



> **Governance Contract (`AGENTS.md` Rule 9):** This file is the **single canonical execution plan** for PoseBalance.
> **Strict Rule:** Do **NOT** write feature, training, or UI code outside the active Phase/Branch. Before coding a Phase, verify its Entry Gate. After completing ANY code, script, split, or benchmark change, immediately update `docs/CONTEXT.md`, `docs/TECH_ARCHITECTURE.md`, `docs/EXPERIMENTS_AND_METRICS.md`, `docs/WORKFLOWS.md`, and this plan, then run `python scripts/verify_docs.py --stage all` + Phase tests.

---

## 0. Chronological Execution Map (`Phase` Order vs. `Gate` Naming)

`Gate A / B / C / D` name the **subsystems**, NOT chronological build order:
- **`Phase 0`** (`Gate 0` — `[DONE]`): Rules lock, `.venv` Python `3.12.10`, 3-Dataset Deep EDA, Frozen Splits, Baseline MediaPipe laptop CPU probe.
- **`Phase 1`** (**`Gate B` — `[DONE]`**): Shared Real-Time Vision Core (`src/core_vision/`) — Empirical head-to-head winner **`MediaPipe full_max640_p1`** for Pass 1 (`20.716 ms` mean, `20.032 ms` median, `28.347 ms` p95, `48.271 FPS`, lowest RMS jitter `0.001796 -> 0.000705`; `lite_max640_p1` `16.720 ms` fallback; `full_max640_p2` `32.995 ms` Pass 2; vs `RTMPose-t/s + YOLOX-tiny` `K=1` `80 ms` / `K=5` p95 `77–95 ms`) + `PersonTracker` + Unified `QualityGate` (`22/22` tests `[PASS]`).
- **`Phase 2`** (**Gate A — PASS**): ST-GCN-lite met the frozen sequence benchmark and laptop Pass 2 scoring requirement.
- **`Phase 3`** (**Gate C — ACTIVE**): NB3 training output, official comparator coverage and laptop acceptance pending.
- **`Phase 4`** (**Tab 3 — measured, acceptance pending**): NB4 LOSO improvement verified. Cross-View and laptop acceptance remain open.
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

## 3. Phase 2 — Tab 1 Posture & Gait Screening & **`Gate A`** (`PASS — SEQUENCE BENCHMARK AND LAPTOP PASS 2`)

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

## 4. Phase 3 — Tab 2 Spinal X-Ray Cobb & Convexity & **`Gate C`** (`CLOSED — PASS, HRNet-W18 FP32`)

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

## 5. Phase 4 — Tab 3 Calibration & Exercise Coach on `REHAB24-6` (`CLOSED — FT-1 deployment acceptance; Phase 5 integration remains`)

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

FT-1 deployment-refit verification (2026-12-15): private Kaggle refit completed three locked full-cohort fits (seeds 42/123/777; each 5,952 optimizer steps and 3,042,756 samples), with seed 42 fixed for ONNX export and outer scoring disabled. ZIP CRC/checkpoint SHA audit passed; parity was `2.2888e-5°` on Kaggle/laptop and 25°/40° safety boundaries passed. ORT 1/2/4-thread configurations each passed three 300-frame laptop repeats; one thread was selected (calibrator p95 `0.682/0.538/0.472 ms`). Phase 4 acceptance is CLOSED for the frozen FT-1 package. The one-shot Cross-View evidence reuses rep-views and c17→c18 paired CI includes zero. Phase 5 owns webcam→UI measurement and WebApp default integration; no default was changed. [Detailed artifact and laptop evidence](../../../results/2026-12-14/ft1_aspect_inner/deployment_refit/README.md)

---

## 6. Phase 5 — Unified Web Platform, Volunteer Validation & Optional `Gate D` (`ACTIVE — Web App First / Baseline v1`)

Tab 1 webcam reliability maintenance uses the existing extractor, classifier and browser stack. Permitted scope is the Tab 1 QualityGate, geometry/FSM, gait input validation, WebSocket and browser presentation, and focused tests. Verify ordered holds, cooldown, frame-matched capture, audio fallback, Node syntax, Tab 1/Web pytest and the documentation gate. Hardware and measurement accuracy claims require separate webcam evidence.

The Tab 1 webcam revision adds a continuous three-second hold with server framing checks, 1.75 s transitions, quality-gated gait capture, frozen summary measurements and annotated frame evidence. Browser guidance uses Vietnamese speech or a chime with on-screen instructions. Gate A/B thresholds and the Phase 5 webcam acceptance criteria retain their documented values.

The Tab 1 hardware check allows a debug-only browser measurement from webcam frame sampling through the UI paint proxy. Report replay count, per-step completion, end-to-end median/p95 and the separate server timing. Real capture requires an operator at the laptop.

The Tab 1 Step 3 repair covers posture FSM and QualityGate handling of the far-side joints occluded during the side bend. A complete visible chain must pass framing and stillness before the existing angle and duration gates complete.

- **Entry Gate (2026-12-14 Web-App-First Baseline v1 Exception):** Phases `0–3` (`Gate B` `MediaPipe full_max640_p1`, `Gate A` `ST-GCN-lite`, `Gate C` `HRNet-W18 FP32` pooled p95 `478.42 ms` all / `481.58 ms` accepted) are `[PASS]`; Phase `4` FT-1 acceptance package is now **CLOSED**. The existing Tab 3 UI default remains NB4 ONNX pending Phase 5 explicit integration, timing and UI validation; this update does not modify that code or promote the refit artifact.
- **Execution Order Inside Phase 5:**
  1. **Branch 5A (`src/advisor/` & Auth/DB Adapter):**
     - Implement `SpineProfile` storage via `DATABASE_URL` (local SQLite fallback during dev; Cloud PostgreSQL in production with 4 lightweight tables: `users`, `spine_profiles`, `screening_runs`, `workout_sets` — Guest-first `session_token` for 1-click screening plus optional lightweight email/password registration/login to sync history across devices), Tab 1 ↔ Tab 2 technical reconciliation card (`COMPARABLE / CONSISTENT / DIVERGENT`, explaining projection/posture vs radiographic Cobb domain differences without claiming clinical validity), `fpdf2` deterministic Vietnamese PDF generator (with bundled DejaVu/Noto Unicode TTF font so Vietnamese diacritics render cleanly), and offline-first non-blocking `asyncio.Queue` advisor defaulting to deterministic Vietnamese `template fallback` (`< 5 ms`) with optional `GEMINI_API_KEY` enrichment (`5s` timeout fallback back to template).
  2. **Branch 5B (`web/` FastAPI + WebSocket 3-Column UI + Smart Mirror Overlay + `Chart.js` + `.webm` 3D Anatomy Loops):**
     - Build FastAPI + WebSocket server (`web/app.py`, `web/routes_ws.py`, Vanilla HTML + CSS + ES Module JS + pinned static JS asset `web/static/vendor/chart.umd.min.js` served directly by FastAPI with zero Node.js/Vite build overhead, pre-rendered `web/static/assets/anatomy_loops/<id>.webm`, local `exports/` folder for `fpdf2` PDFs) executing Two-Pass loops (`Pass 1` median & mean `< 35 ms/frame`, `p95 < 45 ms`; `Pass 2` `1–3s`). Webcam transport uses browser `getUserMedia` → JPEG (`max_side=640`, strict `1-frame-in-flight` backpressure) → WebSocket (`wss://` on TLS, `ws://` on localhost) → FastAPI (`MediaPipe Full + One-Euro + Rules + Tab 3 Calibrator`) → JSON → Canvas vector overlay.
     - Replace real-time WebGL/`Three.js` with **10 offline pre-rendered `480×480` `3–4s` `.webm` 3D Anatomy Motion Loops** (`<video autoplay loop muted playsinline>` generated from `REHAB24-6` `3d_joints.zip` for Tab 3's 6 exercises and 3D skeleton keyframes for Tab 1's 4 steps — zero GPU/RAM overhead on 4-core CPU). Render the **3-Column layout** across Tab 1 & Tab 3: Left panel (`3D Anatomy Reference` `.webm` + `0°`/`90°` camera angle cue), Center panel (`Live Webcam Biomechanics`: `COCO-17` skeleton, calibrated angle pill-badges `°`, red/green form segments, arrows, `Rep X/Y · đúng A · sai B`, and `2.0s` asymmetric hand-hold arc), and Right panel (`Multi-Checkpoint Form Cards` `① ② ③` with `PASS/FAIL/PENDING` = `XANH/ĐỎ/XÁM`). Also render `Chart.js` Post-Set Summary Modal (`Reps`, `Peak Left/Right °`, `Asymmetry %`, `Tempo sec/rep`, `Lift speed` bars, `Fatigue %`, Left-vs-Right dual-line waveform, plus `Async AI Advisor` feedback).
     - Enforce all mandatory UI disclaimers (`NFR-03`) & Tab 2 phone-recapture simulation labels (`"Hỗ trợ sàng lọc, bác sĩ xác nhận kết quả cuối cùng"`), single-accent minimal styling, zero self-report inputs, and expandable per-result evidence rows.
  3. **Branch 5C (Real Laptop E2E RAM/Latency Probe & Solo Local `n = 1` Scope; `20–30` Multi-Volunteer Study Deferred):**
     - Run `scripts/benchmark_e2e_web.py` measuring full WebSocket + `Gate B` + Filter + ONNX + FSM CPU latency AND total process RSS memory on this `7.71 GB` 4-core laptop (`Pass 1` median & mean `< 35 ms/frame`).
     - Capstone scope lock (2026-12-17): live local validation is restricted to the author (`n = 1`); multi-volunteer `20–30` recruitment/study (`Informed Consent`, face blurring, zero X-rays, `CPU FPS`, `jitter reduction %`, `PAV` drift, `rep consistency %`) is deferred / `UNVERIFIED`.
  4. **Branch 5D (Optional Time-Boxed Post-Week-1 `Gate D` Pilot — Excluded from 7-Day Sprint):**
     - Deferred strictly until core `Phases 1–5C` pass. Requires a **written preregistration file BEFORE any volunteer data collection** specifying hypothesis, target (`ICC >= 0.75`), statistical analyses (`ICC`, `Bland–Altman` agreement vs inclinometer, `Spearman` dose-response across `3` trunk-rotation levels on `3` team members), and kill-switch rule. Any monocular depth candidate (`Depth Anything V2` variant, license `Apache-2.0` vs custom, `INT8` size, and CPU latency remain **`UNVERIFIED`** until audited locally) pairs with back-plane fitting and calibration pads (`n ~ 10–15`, noting low statistical power). Drops cleanly if failed without impacting thesis deliverables.
  5. **Branch 5E (Final Step After Local Product Passes — Production Cloud Deployment & Cloud DB — `UNVERIFIED`):**
     - Executed **strictly last**, only after Phases `5A–5C` work end-to-end locally (`< 35 ms/frame` real office laptop benchmark preserved locally; over public Internet WebSocket uses `1-frame-in-flight` adaptive pacing).
     - Package FastAPI + Vanilla Web UI + ONNX/MediaPipe into a single standard `Dockerfile`, `docker-compose.yml`, and `Caddyfile` (auto-HTTPS `https://` + `wss://`, mandatory so modern browsers allow `getUserMedia` webcam outside `localhost`) configured via `DATABASE_URL` & `.env.example`.
     - **Primary Free Hosting Target:** **Oracle Cloud Always Free** (Ampere `ARM64`, `4` OCPU / `24 GB` RAM, Singapore + `Caddy` auto-HTTPS; requires verifying `linux/arm64` wheels for `mediapipe`/`onnxruntime` before build/deploy).
     - **Zero-Card Fallback Target:** **Hugging Face Spaces** (Docker CPU Basic, `2` vCPU / `16 GB` RAM, `linux/amd64`, built-in HTTPS `*.hf.space`, sleeps after `48h` idle).
     - **Cloud Database (`PostgreSQL` Free Tier):** **Supabase** or **Neon** free tier (`500–512 MB`) wired via `DATABASE_URL`. **Strict Privacy Rule:** NEVER persist raw X-ray images on Cloud DB/Storage; run `Auto-PII Redaction` + inference in RAM and store structured JSON screening/summary payloads only. Status remains **`UNVERIFIED`** until Cloud deployment & TLS checks complete.

---

## 6.5. Post-Baseline Finetune & Optimization Plan (`v2 Backlog`, Strictly AFTER Phase 5 Local Web App E2E)

Each item below is explicitly deferred until `Branches 5A–5B` run end-to-end locally and capture real latency/behavior traces on this 4-logical-CPU laptop:

| ID | Target Bottleneck / Evidence Gap | Concrete Action | Acceptance Target |
| :--- | :--- | :--- | :--- |
| **`FT-1`** | **Tab 3 Cross-View Regression (`Phase 4 OPEN`):** NB4 `α=1.00` fell `0.4983 → 0.4643` clean Macro-F1; post-hoc `raw_trunk + α=0.50` gave `0.4886` (`LOSO` improved `0.4983 → 0.5115`); even 3D MoCap hits `0.681` under current `exercise_fsm`. | Train with `3d_joints` synthetic multi-view azimuth augmentation (`c17/c18` cross-camera geometry) AND/OR recalibrate `exercise_fsm` tolerances against MoCap ground truth without peaking on held-out folds. | Beat raw 2D Cross-View clean Macro-F1 (`> 0.4983`) on both `c17→c18` and `c18→c17`, parity `<= 1e-4`, CPU `< 2 ms/frame`. |
| **`FT-2`** | **Tab 1 Live Volunteer Validation (`PAV` Drift & Reliability):** NB2 `ST-GCN-lite` passes sequence-level benchmark, but live webcam domain shift, lighting/distance/clothing reliability, and test-retest `SEM` / `MDC95` remain `UNVERIFIED`. | Run `20–30` consented volunteers + `3`-level dose-response / reliability grid once Web App live capture runs; refine `QualityGate` thresholds & `One-Euro` params if real jitter or clipping exceeds targets. | Documented reliability map, `Risk–Coverage`, `SEM`/`MDC95`, and `PAV` drift bounded cleanly; `Pass 1 < 35 ms/frame`. |
| **`FT-3`** | **Tab 2 Web HTTP Upload Latency & INT8 Appendix:** Local Python `file→result` p95 passed (`478.42 ms` all / `481.58 ms` accepted), while full browser HTTP multipart upload → JSON response timing & INT8 speed-accuracy appendix are pending Web integration. | Benchmark browser → FastAPI `POST /api/tab2/xray` → JSON on real laptop CPU; attach optional static INT8 appendix (`424→351 ms`, `Convexity 93.81%`, `max_diff 0.1747` vs FP32). | End-to-end Web Tab 2 upload `p95 <= 1,000 ms/image` keeping `HRNet-W18 FP32` + PII + `QualityGate` + Cobb intact. |
| **`FT-4`** | **Production Cloud Deployment & TLS (`Branch 5E`):** Public Internet `https://` + `wss://` required for `getUserMedia` outside `localhost`. | Containerize (`Dockerfile` + `Caddyfile` + `DATABASE_URL` Postgres), verify `linux/arm64` wheels for **Oracle Cloud Always Free** (`4 OCPU / 24 GB`, Singapore) or fallback **Hugging Face Spaces** (`16 GB`) + **Supabase/Neon** Postgres (zero raw X-rays stored). | Public `https://` / `wss://` smoke pass across all 3 Tabs + DB persistence across reloads. |

---

## 7. Multi-Agent Collaboration Protocol (`Antigravity` vs. `Codex`)

- **Shared Contract:** Both agents MUST read `AGENTS.md` + active Phase section in this file BEFORE editing any code and obey `Sync-After-Every-Change`.
- **Clean Ownership per Task:**
  - `Antigravity` handles Phase design lock, baseline scaffolding, EDA/audit harnesses, and doc verification (`verify_docs.py --stage all`).
  - `Codex` (when dispatched) handles targeted finetuning, bug-fix iterations, and adversarial test expansion within the SAME active Phase's permitted file list.
- **Zero Drift Handoff Rule:** Neither agent starts `Phase N+1` until `Phase N`'s Exit Gate, `docs/WORKFLOWS.md` Ledger update, and `verify_docs.py --stage all` pass cleanly.

---

## 7. Road to Production (`Phase 6 → Phase 9`, Post-Baseline `0d8d278`)

`Phase 0–5` are locked as the verified **Capstone Baseline (`0d8d278`)**. Future work executes strictly one active Phase at a time under `AGENTS.md` Rules 1–9 (zero edits to the 6 SHA-256-locked Phase 4 FT-1 files, zero unverified clinical claims, zero forbidden unit tokens).

### Phase 6 — Video/GIF-First Academy & Core Mobility UX (`Hybrid 2027`) · **`EXIT_GATE_PASSED`**
- **Entry Gate:** Clean `main` at Baseline commit `0d8d278` (or this plan commit), `6/6` Phase 4 FT-1 locks intact, `237` passing tests, `verify_docs.py --stage all` `5/5`, and existing 10 offline `.webm` loops under `web/static/assets/anatomy_loops/` (`arm_abduction.webm`, `arm_v_w.webm`, `elevated_push_ups.webm`, `leg_abduction.webm`, `leg_lunge.webm`, `squats.webm`, `tab1_step1_frontal.webm`, `tab1_step2_sagittal.webm`, `tab1_step3_bend90.webm`, `tab1_step4_gait.webm`).
- **Allowed Files:**
  - `scripts/generate_academy_loops.py` (new deterministic generator using existing `.venv` libs — OpenCV / Pillow / matplotlib; zero paid external APIs)
  - `web/static/assets/academy_loops/*` (new lightweight offline `.webm` or animated `.webp` loops + static `.webp` posters)
  - `web/content_hub.py`
  - `web/static/index.html`, `web/static/app.js`, `web/static/styles.css`
  - `tests/test_web_api.py`
  - Synced updates inside existing governance docs (`docs/CONTEXT.md`, `docs/TECH_ARCHITECTURE.md`, `docs/EXPERIMENTS_AND_METRICS.md`, `docs/WORKFLOWS.md`, `docs/superpowers/plans/POSEBALANCE_MASTER_PHASE_PLAN.md`) — zero new `.md` files in `docs/`.
- **Concrete Deliverables:**
  1. **Standardized `AcademyMediaSlot` schema** on Academy items in `web/content_hub.py` (always authored with `/assets/...` paths so `scripts/build_gh_pages.py` rewrites them cleanly to `./assets/...`):
     - `media_url`: relative `/assets/...` path (`.webm` or animated `.webp`)
     - `poster_url`: static `.webp` poster image path (required fallback)
     - `media_type`: `"webm_loop" | "webp_anim" | "ai_video_slot"`
     - `media_status`: `"BUILT_IN_VERIFIED" | "EXTERNAL_AI_SLOT_OPTIONAL"`
     - `alt_vi`: concise Vietnamese accessible description
  2. **Reuse all 10 existing `.webm` loops immediately inside the Academy:**
     - Pillar 1 (4-step screening overview): `tab1_step1_frontal.webm`, `tab1_step2_sagittal.webm`, `tab1_step3_bend90.webm`, `tab1_step4_gait.webm`.
     - Pillar 3 (6 `REHAB24-6` Core Mobility exercises): `arm_abduction.webm`, `arm_v_w.webm`, `elevated_push_ups.webm`, `leg_abduction.webm`, `leg_lunge.webm`, `squats.webm`.
  3. **Generate lightweight offline Academy loops (`< 300 KB` per new animated loop + static `.webp` poster):**
     - Pillar 2: **360° Diaphragmatic Breathing (`4s–2s–6s` ribcage expansion & gentle core brace)**.
     - Pillar 1: **Early-Sign Posture Observation** (visualizing symmetric vs asymmetric shoulder/pelvis level indicators using normalized ratios only).
  4. **Performance & Accessibility UX (`Modern Minimalist · 100% tiếng Việt · No AI Slop`):**
     - `<video muted loop playsinline preload="none" poster="...">` — never eagerly decode offscreen videos.
     - `IntersectionObserver` plays media only when visible in viewport; `visibilitychange` pauses all media when switching tabs/minimizing.
     - `@media (prefers-reduced-motion: reduce)` / JS media-query check keeps static poster fallback.
     - Exact DOM/UX parity across FastAPI (`localhost:8765`) and static GitHub Pages (`_site/` with `window.POSEBALANCE_STATIC_PAGES = true`).
     - Zero card-border bloat; clean direct play/pause toggle; existing 6 Tab-3 deep-link buttons and 4-2-6 breathing pacer stay intact.
- **Non-Negotiable Guardrails:**
  - `0` new DL models, `0` changes to ONNX weights, `0` changes to `ExerciseCoach` thresholds, `0` edits to the 6 SHA-256-locked Phase 4 FT-1 files.
  - Keep honest labels: non-diagnostic screening aid, Cobb from webcam `UNVERIFIED`, solo testing scope `n = 1`, `Branch 5C OPEN`, no "first in Vietnam" claim, no length unit tokens.
  - Future external AI videos (Veo / Sora / Runway) plug into `media_url` + `media_type="ai_video_slot"` without refactoring UI code.
- **Exit Gate:**
  - All 10 existing `.webm` loops + newly generated breathing & early-sign posture loops (`< 300 KB` each) present on disk, wired in `web/content_hub.py`, and copied intact into `_site/`.
  - `tests/test_web_api.py` verifies every Academy `media_url` and `poster_url` exists, new generated loops stay `< 300 KB`, all 10 existing loops + new loops appear, API payload matches `_site/api/content/portal.json`, and zero prohibited claims/units occur.
  - Playwright visual & interaction check on `_site/` at `375×812` and `1280×900` passes (zero 404, zero horizontal overflow, breathing pacer start/pause/resume/reset works, 6/6 Tab 3 exercise buttons route cleanly, reduced-motion shows static poster).
  - Full `32`-file `pytest` shows `0` failed, `6/6` Phase 4 locks `MATCH`, `verify_docs.py --stage all` `5/5`, `node --check` + `test_tab1_scan_ui.cjs` PASS, `git diff --check` clean.
- **Verification Commands:**
  - `.venv\Scripts\python.exe scripts/generate_academy_loops.py`
  - `.venv\Scripts\python.exe scripts/build_gh_pages.py --out _site`
  - `.venv\Scripts\python.exe scripts/verify_docs.py --stage all`
  - `node --check web/static/app.js` and `node tests/test_tab1_scan_ui.cjs`
  - `.venv\Scripts\python.exe -m pytest tests/ -q --basetemp=.pytest_cache/phase6_tmp`
  - `git diff --check`

### Phase 7 — AI Model Finetune & Calibration v2 · **`IN_PROGRESS`**
- **Entry Gate:** Phase 6 Exit Gate passed and committed.
- **Scope & Targets:**
  - Close **`Branch 5C`** real-laptop webcam latency gate (`median/mean < 35 ms/frame`, `p95 < 45 ms/frame` on 4-logical-CPU hardware).
  - **Tab 3:** Improve Cross-View generalization (`c17→c18` and `c18→c17`) with 3D-joint azimuth augmentation and validate rep counts against labeled ground truth (beyond cadence consistency); verify live WebSocket payload parity on quality-gate-rejected frames.
  - **Tab 1:** Resolve domain shift (`ViTPose → Gate B`) and prior-shift calibration without double-correcting class-weighted training posteriors; obtain genuine participant-level metadata if available.
  - **Tab 2:** Export raw 4D heatmap or spatial-entropy tensor natively from HRNet-W18 (eliminating `sigmoid(peak)` float32 saturation near `1.0`) while preserving Gate C `p95 <= 1,000 ms/image`.
- **Exit Gate:** Controlled ablations beating Baseline v1 on frozen holdout/Cross-View splits, ONNX parity `<= 1e-4`, CPU budgets met on real laptop.

### Phase 7d — Direction B · HOLD_VERIFIED

1. **Inputs and provenance.** Private Kaggle T4 x1 with existing dataset `phanphat/posebalance-rehab24-6` and kernel input `phanphat/12-12-nb1`. Validate 65 recordings × c17/c18, Segmentation.csv, 3d_joints.zip, 130 Gate B cache entries, dimensions, valid_mask, frozen split and six LF hashes. No local data upload. Reuse only matching pixel-metric inner control checkpoints from `results/2026-12-14/ft1_aspect_inner/kaggle_output`, never the all-person deployment refit. Check hashes, seed, group, preprocessing and optimizer budget before starting. Stop if controls differ.
2. **Single controlled change.** `scripts/train_tab3_phase7d_inner.py` imports existing Residual MLP, causal 21×24 features and pixel-metric preparation. Use `scripts/tab3_multiview_validation.py` projection helper on clean training-only MoCap windows for Ex4/Ex5, yaw −60°, −30°, +30°, +60° sampled uniformly among valid projections. A single yaw per entire window. Replace at most one quarter of each batch, never add steps. Recompute projected angles and residual targets against original 3D, preserve source confidence, reject windows crossing recording boundaries or invalid/masked frames. No target-camera frames or labels for fitting. Ex2 and all thresholds unchanged, no augmentation at evaluation.
3. **Compute cap.** Use `scripts/tab3_lunge_validation.py` fit_jobs and validate_plan. Groups (1,4,7,10), (2,5,8), (3,6,9). Fit on complement, evaluate opposite camera for held group excluding each mapped outer subject. Two directions × three groups × seeds 42/123/777 = 18 new fits maximum, 12 epochs, batch 512. Proposed cap 3 T4-hours total, not a runtime estimate. Probe two steps inside first fit, stop on OOM/nonfinite loss or projected budget overrun. Save per-fit checkpoint, manifest, masks, sample ledger, predictions and residuals before clamp. Resume missing jobs only. Incomplete grid means HOLD. No outer scoring or refit authorization.
4. **Proposed preregistration before GPU.** Compare paired inner-only candidate vs frozen matched controls on identical views and seeds. Primary FT-1 at 34 ms, sensitivity at native and 55 ms. Ex4 c17→c18 and Ex5 pooled each require lower count MAE on at least 2/3 cadences including 34 ms and strict improvement for a majority of recorded people at 34 ms. No increase in extras or loss of matched specificity, balanced accuracy or all/clean Macro-F1 on targets in either direction. No deterioration in other exercise MAE or form, preserve safety and B0 boundaries policy. Report both cameras, misses, paired label flips, per-person and per-seed metrics, seed SD and paired participant bootstrap intervals separately. Hold if any gate fails. Never select on reused outer results.
5. **Isolated export only after gates.** `scripts/export_tab3_phase7d_candidate.py` uses the export pattern from `scripts/export_tab3_ft1_deployment.py` without modifying deployment locks. Strict-load candidate weights, CPU eval before/after export, opset 17, dynamic batch [B,21,24] → [B,9]. Write only to a new `results/phase7d/candidates/<job>/` with SHA-256 and provenance. ONNX checker, CPU ORT parity ≤1e-4 on synthetic and real inner windows, matched labels, 3×300-frame one-thread laptop replay against B0, no p95 regression, safety reset tests. No replacement of deployed artifacts or implicit Branch 5C acceptance. Recheck six hashes, pytest, docs, Pages and diff. Deployment refit requires separate approval.

### Phase 8 — Clinical Validation & Human-in-the-Loop IRB · **`PLANNED / UNVERIFIED`**
- **Entry Gate:** Phase 7 candidate models frozen + Ethics/IRB approval obtained with partner hospital Orthopedists.
- **Scope & Targets:**
  - **Paired Dataset Protocol:** Multi-view RGB (front/rear/side/forward bend) + Scoliometer + 3D surface scan + clinically indicated X-ray only (zero extra X-rays for research), read independently by two specialists with inter-rater agreement.
  - **Non-X-Ray Referral Risk Study:** Train/evaluate risk-screening models strictly participant-disjoint across Sensitivity, Specificity, AUROC, AUPRC, PPV/NPV across prevalence bands, Brier/calibration, Risk–Coverage, and subgroup error audits (never infer Cobb degrees clinically without validation).
  - **Human-in-the-Loop Core Mobility:** Orthopedist prescribes/approves exercise list, contraindications, and ROM bounds; AI tracks observable angles/reps/compliance and flags anomalies; AI never autonomously alters medical prescriptions.
- **Exit Gate:** External multi-site/target-population validation report with 95% participant-clustered CIs.

### Phase 9 — Production Cloud Deploy & Observability · **`PLANNED / UNVERIFIED`**
- **Entry Gate:** Phase 8 privacy/security/clinical governance cleared (or scoped explicitly as non-clinical educational demo).
- **Scope & Targets:**
  - Standard `Dockerfile`, `docker-compose.yml`, and `Caddyfile` (mandatory auto-HTTPS `https://` + `wss://` for webcam access outside `localhost`).
  - Primary free-tier target `Oracle Cloud Always Free` (`ARM64` wheel check required) or `Hugging Face Spaces` fallback, paired with managed PostgreSQL via `DATABASE_URL` (`Supabase` / `Neon`).
  - **Strict Privacy Architecture:** Process raw X-ray bytes **strictly in RAM** (border PII redaction + inference), never persisting raw X-ray images to disk or Cloud Storage.
  - Automated CI/CD running `verify_docs.py --stage all`, clean-checkout `pytest` (missing ignored `results/`), Node UI tests, and GitHub Pages `_site/` deployment.
- **Exit Gate:** Live TLS + WebSocket health check, automated backup/migration test, RAM-only image non-persistence audit, and clean CI pipeline green.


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

**Editorial Daylight & Obsidian · 2026-12-17** — 12/12 supplied figures (234,556 bytes) identical in source and Pages. CPU regression 273 passed, 0 failed, 11 Torch-dependent skips. Six Phase 4 hashes match. Both origins and screen sizes exercised. Background-tab event delivery on a real user session and sustained 60 fps UNVERIFIED. No inference changes or promotion. Branch 5C OPEN, solo n = 1, clinical validity and subject-disjoint Tab 1 evaluation UNVERIFIED.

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

**Focus Studio · 2026-12-18** UI verification complete on synthetic inputs. `CHEST_INCOMPLETE` blocks forward transfer; AAFP Cobb `>= 20°` uses the neutral specialist-referral advisory (`SPECIALIST_REFERRAL_ADVISORY`) with holdout `p90 |AE|` (`14.15°` default) + tier-shift warning and user acknowledgement (`xác nhận đã đọc`), zero AI Cobb lockout, red warning banner, or `"± 6.94°"` interval wording. Phase 4 hashes match 6/6. No change to Phase 7f HOLD_CV_VERIFIED. Branch 5C OPEN. Physical webcam latency and speaker playback for this revision remain UNVERIFIED.

### Guardrail Refactor & Phase 8 · 2026-12-18 · Neutral Referral Advisory + Locked Tab 1 Fine-Tune Protocol (`READY_FOR_NOTEBOOK_REVIEW`)
- **Guardrail Refactor & Tracking (`AGENTS.md`, `docs/PRD.md`, `.gitignore`, `scripts/verify_docs.py`, `src/tab3_coach/safety_guardrails.py`, `src/tab1_gait/gait_inference.py`, `src/advisor/*`, `web/*`):** Updated `.gitignore` so clean `AGENTS.md` and `docs/` are tracked in Git (only local drafts/archive ignored). Replaced AI Cobb red/yellow warning banners and automated `>= 40°` hard lockouts with a **neutral specialist-referral advisory** (`SPECIALIST_REFERRAL_ADVISORY`) displaying holdout `p90 |AE| = 14.15°` (`cobb_uncertainty_deg`) and tier-shift notice (`"có thể lệch một bậc; lệch >= 2 bậc 2/97 ca"`, never `"± 6.94°"` confidence-interval wording) plus explicit user **`acknowledgement_required`** (`xác nhận đã đọc`). Updated Tab 1 UI/PDF to **2-level `Positive-vs-Rest`** (`"Tín hiệu cần kiểm tra"` vs `"Chưa ghi nhận tín hiệu bất thường rõ"`, zero `"nguy cơ cao"`) using validation-locked `Spec >= 90%` threshold `0.365628` + assumed-prevalence PPV with real field prevalence marked **`UNVERIFIED`**. Kept `CHEST_INCOMPLETE` (`forward_blocked`), `Yoga` twist guards, and `6/6` Phase 4 LF SHA-256 locks intact.
- **Step 0 v3 Findings (`results/2026-12-18/step0_claims_audit/`):** (1) Tab 2 solver-on-GT (`n=97`) achieves `0.0026°` MAE; in `10–20°` (`n=13`, bias `+17.3339°`), solver-on-GT MAE is `0.0021°` and 100% of bias is HRNet-W18 landmark localization error (`+17.3329°`), `p90 |AE| = 14.1511°`, `2/97` off-by-2+ tiers; strictly on `384` CV images (`audit_tab2_solver_cv384.py`, zero holdout touched), Gaussian landmark noise at HRNet NME reproduces low-band positive bias under `baseline_raw_max`, while solver smoothing (`savgol_angle_smooth` / `centerline_spline_inflection`) mitigates it on CV; (2) Tab 1 headline is binary **`Positive-vs-Rest AUROC = 0.8134`** (`Neutral OvR = 0.4914` ~random → do NOT claim 3-class classification) plus Bayes hypothetical-prevalence PPV; (3) Tab 3 clean labels (`52.79%` correct) give **3-seed random-permutation chance `0.5084 ± 0.0028`** (`majority 0.3455`) — raw `0.4983` and FT-1 `0.5432` must be compared against chance (`~0.5084`), not only vs raw; **Squats** & **Leg Abduction** are marked **post-hoc selection optimism (`ước lượng lạc quan`)**, **Arm V-W** & **Arm Abduction** are marked **`chưa phát hiện khác biệt`**, **Leg Lunge** (`-0.0469`) excluded from primary demo, CIs unadjusted, zero claim that FT-1 improves Squat angle MAE.
- **Phase 8 (`Tab 1 · Scoliosis1K-Pose` Fine-Tune — `scripts/train_tab1_phase8_cv.py` + `notebooks/08_tab1_phase8_screening_gpu.ipynb`):**
  - **Model Selection Protocol (`744 → 595 → 149 → 749`):** **Audit 744 TRAIN folds and select via separate 5-fold StratifiedGroupKFold on 595 FIT (3 seeds)** → **refit CV winner on `595 FIT`** → **calibrate post-hoc (`Temperature Scaling` + `Spec >= 90%` threshold) on `149 VAL`** → evaluate strictly **ONCE** on `TEST_SET (n=749)` (disclosing prior diagnostic use).
  - **Mandatory Logging & Preregistered Ablations (`experiment_ledger.json` records EVERY configuration tried):**
    1. `8a · Preregistered Head Ablation:` **Binary `Positive-vs-Rest` output head (BCE)** vs **3-class output head (`Negative / Neutral / Positive` CE)** (`A0` vs `A1`).
    2. `8b · Prior Shift (3-class):` `Weighted CE` (`A0`) vs `Balanced Batch Sampler` (`A2`) vs `Logit Adjustment` (`A3`).
    3. `8c · Mirror Augmentation:` Winning head/loss + left–right `x` flip & COCO-17 left/right keypoint swap (**explicitly marked as a hypothesis to test / giả thuyết cần kiểm chứng**) (`A4`).
    4. `8d · Regularization:` Winning config + keypoint jitter / temporal crop (`A5`, one variable per run).
    5. `8e · Ensemble, Calibration & Reporting:` 3-seed ensemble ONNX + `149 VAL` post-hoc calibration, always reporting **`Positive-vs-Rest`** (`AUROC`, `Sens @ Spec 80% / 90%`, Val-locked threshold, hypothetical PPV) alongside `3-seed Macro-F1 (mean ± SD)`, `Neutral OvR AUROC`, `ECE-15`, and `NLL`.
  - **Gate Rule:** Do NOT push or run Notebook 08 on Kaggle until the user reviews `notebooks/08_tab1_phase8_screening_gpu.ipynb`.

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

Technical scope implemented with synthetic inputs. Edge coverages and logs are in results/ui_polish/room. Retain the independent Academy guide. No clinical or breathing assessment gate is closed by synthetic checks. Human feedback quality, actual voice playback and laptop latency UNVERIFIED. Branch 5C OPEN, solo n=1. No model promotion.

### BR-2 · 2026-12-19 · Motion-paced coaching
Entry — existing local room. Allowed web/breathing.py, web/routes_ws.py, room UI under web/static and tests. No new DL, training, external data, participant recording, gate or clinic changes. Implement optical expansion from two torso bands with quality abstention, compare recurring cycles to the guide independently, provide optional voice/text and quiet fallback. Pause clears tracking. Exit — synthetic faster / similar / slower and unreliable-motion controls, replay through local socket and browser, no camera acquisition before consent, Pages preview only, docs, JS, Web API and diff. BR-3 human reference validation requires separate approved paired evidence. No inference of correct diaphragm technique.

BR-2 · BR-2 delivers movement timing only. Keep Branch 5C OPEN. BR-3 remains UNVERIFIED pending approved paired reference and device testing. No automatic escalation to training.

BR-2 reference check — BR-2 zoom control passed on the synthetic replay. No change to Branch 5C OPEN, solo scope or the need for separate human evidence.
BR-2 timing check — Entry: existing BR-2 camera and 4–2–6 guide. Allowed: web/breathing.py, web/static/breath-room.js, tests and existing docs. Compare visible expansion directions in both guided motion phases at capture time. Exclude holds, ambiguous directions and stale observations. Exit: synthetic aligned, inverted and inconclusive checks, browser replay, API/JS and docs checks. No physiology inference or human capture.

BR-2 timing — Direction and timing checks remain within the BR-2 technical scope. Clinical evidence and physical camera performance remain UNVERIFIED.
BR-2 mirror upgrade · Entry: local BR-2. Scope: web/static (original static hero, accessible compact call UI, articulated upper body, Vietnamese speech and fixed audio fallback), web/routes_ws.py, web/breathing.py, tests, existing docs. No new DL or human capture. Pose only after observation consent, no persistence. Exit: synthetic mirror and loss, audio, responsive Edge and Pages, web/API, JS, Git and docs checks. No clinical or latency claims.

BR-2 mirror · Keep the FT-1 deployment failure separate from UI signoff. Commit 2bda7fe added ORT options inside frozen calibrator.py. No lock, model or frozen source was changed by this mirror branch. Preserve solo scope and Branch 5C OPEN.
Training UI v1 · Entry: approved full-screen destination instead of modal cards or homepage library. Files: web/static/index.html, app.js, styles.css and web API tests. Transparent portal header, compact hero, four categories, existing Academy media and optional room. Do not auto-enable camera, change model or remove safety gates. Exit: desktop/mobile visual review, direct links, keyboard, one playback, Pages, JS, API tests and docs.

Training UI v1 · Decision log · User chose a dedicated full-screen practice view over a grid or a small overlay to save portal space. User then selected a light stage over the first dark study. Keep six original exercise assets and the opt-in breathing room. Existing model gates, the FT-1 lock discrepancy and Branch 5C OPEN remain unchanged.

**Stabilization Final · 2026-12-19 · Entry d03ee4f.** Limit changes to strict WebSocket acknowledgement, A2 binding, regression tests (including the historical NB06 bundle), mobile touch targets and governance docs. Exit requires direct ACK and binding fault checks, unchanged Phase 4 locks and ONNX, Edge 375×812, .venv pytest, Python310 Phase 7d/e/f pytest, Node scan and breathing tests, verify_docs --stage all and git diff --check. No training, holdout scoring or gate changes. Branch 5C remains OPEN.

**Stabilization Final · 2026-12-19** — Four scoped patches verified on CPU. NB06 archive unchanged, all 24 ZIP entries compared with commit 07c7ef0. Six source locks and six ONNX hashes matched. Branch 5C remains OPEN. The planned scripts/benchmark_e2e_web.py is absent at d03ee4f. Focus Studio capture_to_paint_proxy_ms is a timing proxy only. Confirm full-stage timing, RSS, device audio and battery separately. Volunteer study remains deferred unless explicitly reapproved.

**Branch 5C · 2026-12-20 · CPU harness entry.** Scope scripts/benchmark_e2e_web.py, tests/test_benchmark_e2e_web.py and governance docs only. Exit for the harness requires CPU TestClient AC run (100 measured frames after 10 warmups per WS, 30 file reads after 5 warmups for Tab 2), power and model provenance, response coverage, RSS, regression tests, frozen checks, verify_docs and git diff --check. Retain all gates. Live webcam, audio, battery and rep validation remain separate and UNVERIFIED.

**Branch 5C · 2026-12-20** — Harness now exists, superseding the earlier missing-script note. AC TestClient numbers are internal diagnostics. Tab 2 AC p95 469.16 ms across 30 completed requests. No accepted synthetic pose frames. Keep 5C OPEN pending hardware checks and complete live timing including Tab 3. No gate or volunteer scope change.

### 2026-12-20 · Branch 5C OPEN — RC1 instrumentation audit
Entry: 02c7bcc. Scope: Tab 3 WebSocket timing, app.js, index.html, Windows RSS monitor and regression tests only. Exit for instrumentation: strict opt-in, aligned frame reports, local Edge smoke, PID checks, CPU pytest, JS, docs and lock checks. No gate changes. Physical acceptance remains separate.

**Branch 5C OPEN · 2026-12-20 · RC1 CPU audit.** Edge headless 375x812 synthetic camera: zero horizontal overflow across portal, three tabs, mirror and stop. Reports downloaded live, at summary and after close without rep events. Scoped memory smoke recorded in results/branch5c/ram_smoke_scoped.json. Physical exit pending. Real webcam latency, live-session RAM, speaker audio, human rep count and unplugged performance remain UNVERIFIED.

### UI Polish v2 · 2026-12-20 · AC only
Entry RC1 + Branch 5C. Scope: static UI layout, routes and motion fixes only. Exit: live Edge 1280x800 and 375x812, CPU fixtures, JS, targeted pytest, docs and locks. No battery run or physical acceptance.

**UI Polish v2 · 2026-12-20 · Branch 5C OPEN.** UI audit passed both viewport checks, 42 targeted CPU pytest cases and three JS suites. Physical webcam, speaker and human counting remain UNVERIFIED.

**Archived portal typography v3 · 2026-12-20.** Entry UI v2. Only portal font loading, typography and text contrast. Exit: Edge DPR 1, Vietnamese glyph checks, mobile containment, JS, documentation and lock checks.

**Archived portal typography v3 · 2026-12-20 · Branch 5C OPEN.** Edge typography checks completed at 1280x800 and 375x812. 22 visible button targets per viewport at least 44x44, JS checks and six frozen source hashes passed.

**Museum edition · Branch 5C OPEN · 2026-12-20** — Entry RC1 + local UI. Static portal, training, breathing, local fonts and CPU-only visualization assets. Exit via Edge at four sizes, JS, targeted pytest, docs and frozen hashes. No model, data or acceptance changes.

**Museum UI m4 · 2026-12-20 · Branch 5C OPEN.** The m4 UI review covers four responsive widths, local fonts, educational mesh rotation, breath pacing and workspace isolation. No promotion of training examples to AI exercises. Deployment remains pending visual review. The 60 FPS motion target was missed, and a live AC session is still required for Branch 5C.

### 2026-12-20 · Atelier m5 · Locked UI scope
Entry is the uncommitted m4 portal on 02c7bcc. Only web/static museum, figure, atlas worker and assets, portal HTML/CSS/JS, research and breath illustration, plus five coordination documents. Preserve AI, safety, AC-only gates, six Phase 4 hashes and six model hashes. Exit requires four-size Edge/Uvicorn replay, visual review of four poses, playback, breathing, research and workspace isolation, JS and focused Python tests, docs verification and diff check. Physical webcam performance remains UNVERIFIED and Branch 5C OPEN.

**Atelier m5 · 2026-12-20 · Branch 5C OPEN.** Implemented in the uncommitted working tree on 02c7bcc. User review of the stills and side-by-side bend remains pending. This is an illustration pass only. Real webcam timing, speaker output and user validation remain UNVERIFIED. No phase transition, benchmark replacement or model promotion.

**Atelier m5 · motion follow-up.** The first isolated software WebGL samples were slow. Within the same web/static scope, allow an alternate CPU shading path for moving figures in the existing worker. Keep all poses, DQ transforms, offline meshes, detailed stills and AI isolation unchanged. Compare output on the same Edge fixtures before retaining it.

### 2026-12-20 · Atelier m6 — resilient anatomy and guided breathing

Entry is the local m5 UI. Scope is web/static presentation, mesh posters, CPU fallback, seating illustration and lifecycle only. Preserve safety, AI files and all gates. Exit requires Edge/Uvicorn normal and blocked WebGL checks, desktop/mobile layout, CPU/RSS sampling, assets under 4 MB, JS and targeted pytest suites, verify_docs and both hash checks. Branch 5C remains OPEN.

**Atelier m6 · 2026-12-20.** The anatomy viewer uses a WebP first frame, Worker WebGL2, then main-thread WebGL2, independent CPU rasterization and finally stills. Training and the breathing room share a seated Canvas 2D illustration with frontal/lateral projections and a 4–2–6 clock. Camera shoulder tilt is illustrative only. Breathing correctness, physical camera timing, speaker output and prolonged memory stability are UNVERIFIED. Branch 5C remains OPEN.

Edge headless 159.0.4402.55 / local Uvicorn :8765, four logical CPUs, synthetic media. WebGL2 and forced CPU paths covered all four views at 1280×800 and 375×812. Zero horizontal overflow or console/HTTP errors in the captured runs. The 29 new WebP files total 869,862 bytes. Local evidence: exports/ui_resilient_20261220/. Recheck with WebGL2 blocked, Worker failure and unavailable decompression separately. Inspect the four views, training tabs, controls, credits and inactive frame counters. Run node --check on the modules, the three timing/UI JS tests, pytest test_web_api / test_breath_motion / test_monitor_branch5c_ram / test_tab1_a2_binding, Phase 4 and ONNX hashes, verify_docs --stage all and git diff --check.

### 2026-12-20 · Medical Atlas Studio m7
Entry is the uncommitted Atelier m6 UI. Scope is web/static presentation, illustration assets and offline CPU media tooling. Preserve all model weights, safety rules, gate thresholds, locked files and notebooks. Exit requires independent Edge QA of perspective, framing, contacts, anonymous forms, eight direction/phase states and training media at 1280×800, 1440×900 and 375×812 including disabled WebGL; report CPU, RSS, file sizes, JS suites, targeted pytest, both six-file hash sets, verify_docs and git diff checks. No commit or push. Branch 5C stays OPEN.


---

## 2026-12-20 · Pre-Physical-Execution Plan & Capstone Defense Narrative Lock (`DOC_LOCK`)

- **Cấu trúc Bảo vệ 3 Chặng & Sợi chỉ Đỏ:** Khóa câu chuyện sản phẩm xuyên suốt 6 tài liệu theo hành trình **Chặng 1: Phát hiện (`Tab 1`) → Chặng 2: Xác nhận (`Tab 2`) → Chặng 3: Đồng hành (`Tab 3`)**, thống nhất bởi nguyên lý **"AI biết khi nào nên từ chối"** và bảng ánh xạ phân luồng tham khảo 3 mức (*Tiếp tục theo dõi* gồm `NO_SIGNAL` và X-quang chưa vượt mốc tham vấn `< 20°`, vẫn cảnh báo `p90 |AE| = 14.15°` và lệch bậc `30/97` để người có triệu chứng hoặc lo ngại đi khám; *Nên đo lại* — với `SIGNAL_CHECK` là nên đo lại và cân nhắc đi khám nếu tín hiệu lặp lại; *Nên đi khám* tại `SPECIALIST_REFERRAL_ADVISORY` `>= 20°`; ghi rõ là **ánh xạ mức tài liệu dựa trên trạng thái kỹ thuật hiện có, chưa triển khai nhãn UI**, và không dùng `reconcile_tab1_tab2` làm bộ kích hoạt chuyển khám). Nền tảng hiện được thiết kế cho người trưởng thành trẻ (`>= 18` tuổi); định hướng cho thiếu niên cùng phụ huynh và y tế học đường giữ nghiêm ngặt ở mức **`ĐỊNH HƯỚNG, UNVERIFIED`** (không thử nghiệm trên trẻ vị thành niên).
- **Quy ước Định danh Thống nhất `Phase 8-Tab1` / `Phase 8-IRB` & Model Freeze:**
  1. **`Phase 8-Tab1` (`CLOSED — MODEL FROZEN`):** `models/tab1_gait_a2_p8_v1.onnx` (SHA-256 prefix `253f04be`, `T = 1.0`, ngưỡng `VAL` `0.7740661849134934`, `TEST_SET AUROC = 0.8340` thay thế `0.8134` lịch sử; công khai trên `OOF CV595` bootstrap ghép cặp `32` cụm từ `results/phase8/oof_calibration_b/extra_cis.json`: `ΔAUROC = +0.0113 [-0.0228, +0.0461]` chứa `0`, `ΔECE-15 = -0.0714 [-0.0965, -0.0378]`, `ΔNLL3 = -0.1576 [-0.2259, -0.0857]`, và `TEST_SET` *prior diagnostic use disclosed*).
  2. **`Phase 3 / Gate C` (`CLOSED — MODEL FROZEN`):** `models/tab2_xray_68lm.onnx` (SHA-256 prefix `d5a7826d`, `4` ORT threads, solver cổ điển `baseline_raw_max`; công khai `Holdout 97` đã mở niêm phong, giữ `Phase 7f` geometric loss `Main MAE 9.75° → 10.54°` [`9.7519° → 10.5365°`] ở `HOLD_CV_VERIFIED` và `cobb_solver_v2` ở trạng thái *product candidate opt-in, chưa xác nhận độc lập*).
  3. **`Phase 4 / Tab 3` (`CLOSED — MODEL FROZEN`):** `models/tab3_angle_calib.onnx` (prefix `387c120e`) + cặp `FT-1` (prefix `99026ec5`, `9671b72c`, `1` ORT thread; công khai `Phase 7c-2c / 7d / 7e` đều `HOLD`).
  4. **`Phase 8-IRB` (`PLANNED / UNVERIFIED`):** Nghiên cứu đối chiếu lâm sàng tương lai tại bệnh viện có hội đồng đạo đức.
- **Phạm vi Đóng Thực nghiệm Cuối cùng theo Đúng 14 Mã Cố định (`UV-A1` .. `UV-D4`):**
  - **Đóng thực nghiệm trong phiên đo laptop cắm sạc AC (`Branch 5C`):** `UV-A1` (độ trễ webcam người thật Chặng 1 & 3 — tiêu chí chính `server_ms` `< 35/45 ms`, báo cáo kèm `capture_to_paint_proxy_ms`; giữ mặc định `MediaPipe Full` theo `splits/gate_b_comparison.json` lát cắt 4 video `REHAB24-6` `max_side=640`, `num_poses=1`: `Full` `20.716 / 20.032 / 28.347 ms` vs `Lite` `16.720 / 15.178 / 23.709 ms`, chỉ đo quan sát `Lite` nếu `server_ms` người thật vượt ngưỡng), `UV-A2` (`Peak RSS` `Uvicorn + Edge` qua `monitor_branch5c_ram.py --server-pid <PID> --output-json results/branch5c/ram_live_ac.json`), `UV-A3` (loa tiếng Việt + tiếng bíp), `UV-A4` (quét Bước 1–5 + xuất PDF tiếng Việt không hiện `%` xác suất), `UV-A5` (đối chiếu nhịp tự đếm vs `FSM` cho cả `Squats` và `Arm V-W`), `UV-B1` (tải `3` ảnh X-quang `AASCE` tập dev qua UI Edge `FT-3`), và **một phần `UV-C1`** qua giao thức lặp lại `n = 3` thành viên nhóm phát triển (`>= 5` lượt/người bước ra rồi đứng lại; `SEM` từ `SD trong-người` chỉ có tối thiểu `12` bậc tự do nên là ước lượng thô; `Bland–Altman`; `MDC95` của quy trình đo trên 3 người nhóm phát triển; `ICC` chỉ mô tả dưới nhãn `KHÁM PHÁ`).
  - **Giữ minh bạch ở trạng thái `OUT OF SCOPE / DEFERRED / UNVERIFIED`:** `UV-B2` (chạy pin — ngoài chính sách AC-Only), `UV-B3` (giấy phép thương mại/chi tiết `AASCE` & `Zenodo 4413665`), phần `20–30` tình nguyện viên độc lập của `UV-C1`, `UV-C2` (Cloud HTTPS `Branch 5E`, điện thoại thật, `Gate D` / `Ablation 2B`), `UV-D1` (`Scoliosis1K` subject-disjointness), `UV-D2` (prevalence thực địa & tổng quát hóa ngoài `TEST 749` / `10` người `REHAB24-6`), `UV-D3` (xác nhận độc lập `cobb_solver_v2`), và `UV-D4` (hiệu lực lâm sàng, cúi `90°` 2D / ảnh chụp lại X-quang, sinh lý cơ hoành & định hướng thiếu niên/học đường trong `Phase 8-IRB`).

---

## 2026-12-21 · CV-Only Epoch-Sweep Diagnostic Protocol Lock (`CHẾ ĐỘ: CHẨN ĐOÁN`)

- **Entry Gate:** `6/6` Phase 4 SHA-256 LF locks & `6/6` `models/models_manifest.json` hashes intact; zero touch on `TEST 749`, `Holdout 97`, `130-view outer`, `models/*.onnx`, or `web/static/*`.
- **Allowed Files:** `scripts/diagnose_cv_epochs_tab1_tab3.py`, `tests/test_cv_epoch_diagnostics.py`, `notebooks/09_cv_epoch_diagnostics_tab1_tab3_gpu.ipynb`, `results/diagnostics_cv/*`, and sync updates in the 6 governance docs.
- **Stage 1 (`D-T1-01..12` on `CV595` + `D-T3-01..06` on `Phase 7d` `18`-fit inner split):** Per-epoch `epoch_history.jsonl` with full-epoch mean losses only (no last-batch MSE), zero `SD_fold / SD_seed` ratios, deployed `A2` refit confirmed at `E = 12`, `Nested-ES -> Retrain-100%` rule (ES selects `E*` only, then retrain fresh `Fixed(E*)` on `100% fold_train` before scoring `fold_eval_val`), 32-cluster MDE/power disclosure + second cluster-split confirmation (`random_state=777`) for Tab 1, and 10-participant bootstrap `95% CI` for `NB4 LOSO MAE` and Tab 3 inner configs.
- **Stage 2 (`Tab 2`, `seed=42`, `5` folds, `{30, 60, 100}`, `~3.8 T4-h`):** Đã chạy đủ ba lịch trên CV384. Ước tính ban đầu không phải thời gian đo.
- **Exit Gate:** `tests/test_cv_epoch_diagnostics.py` pass, `verify_docs.py --stage all` `5/5 PASS`, `git diff --check` exit `0`, complete `epoch_history.jsonl` + curves + verdicts.

### 2026-12-21 · Medical Atlas Studio m7 · visual review

Edge 159.0.4402.55 on local Uvicorn, WebGL2 on and off at 1280×800, 1440×900 and 375×812. Independent review passed 96 sampled screenshots with no detected clipping, horizontal overflow, blank plates, console errors or HTTP errors. Mobile reading content scrolls vertically. Estimated figure height was 56.8–86.2% of stage height. All sampled states cleared the 55% floor. Some fell outside the preferred 65–80% range. Evidence is in exports/medical_atlas_20261220/qa/visual_qa_summary.json. The independent reviewer accepted the corrected Bird-Dog contact, mobile Squat framing and room drawing. Offline media and AC browser checks only. Branch 5C OPEN. Long-duration RAM stability, webcam timing and clinical interpretation remain UNVERIFIED. No commit or push. Pending owner visual approval.

---

## 2026-12-21 · Stage 1 CV-Only Epoch-Sweep Diagnostic Result (`STAGE1_DONE`, Model Freeze Intact)

- **Evidence:** `results/diagnostics_cv/kaggle_output_tab1_tab3/stage1_diagnostic_report.md`, `stage1_audit_summary.json`, `stage1/epoch_history.jsonl` (`13,619` rows), `stage1/plots/{tab1,tab3}_epoch_curves.png` (`Tesla T4`, `3,710.65 s` compute).
- **Verdicts:** **Headline Tab 1 remains `A2 TEST 0.8340`.** Tab 1 = **mất ổn định tối ưu ở LR hằng; 100 epoch overfit** (`D-T1-07` `Warmup3+Cosine+Clip E=30` `AUROC = 0.9010`, `NLL3 = 0.5240`, `ECE-15 = 0.0417`, `Macro-F1 = 0.5607`, `SD_seed = 0.0108` là **`EXPLORATORY, CV-only, ổn định qua chia lại CV nội bộ ở Stage 2 và v2`**; `HOLD`). Tab 3 = `OVERFIT` Cross-View from Epoch 1 (`val MSE 439.03 -> 501.54 -> 558.42 -> 655.15 deg²`, `D-T3-01` `501.54` matches `18` `ft1_aspect_inner` checkpoints `501.5378 deg²`; keep frozen `FT-1 E=12`).
- **Cập nhật sau Stage 1** · Đã hoàn tất Stage 2 và kiểm toán v2 theo protocol thực chạy bên dưới.

## Đóng chẩn đoán ML và lộ trình nghiệm thu

**RESEARCH COMPLETED · PROMOTION HOLD · Branch 5C OPEN.** Giữ A2 E12, HRNet-W18 FP32 và FT-1 E12. Đã kết thúc Stage 2 và v2. Không lập thêm sweep, refit hay đánh giá lại ba tập khóa. [Bằng chứng CV và quyết định triển khai](../../EXPERIMENTS_AND_METRICS.md#đóng-nghiên-cứu-cv-và-giữ-nguyên-triển-khai). Chưa phê duyệt phát hành Capstone hay Production.

Các bước dưới đây chỉ là kế hoạch, thực hiện tuần tự sau khi duyệt phạm vi từng bước.

| Ưu tiên | Việc của Agent | Việc của chủ dự án và bằng chứng cần có |
|---|---|---|
| P0 · Độ tin cậy | Đối chiếu SHA, provenance, ngưỡng. Kiểm thử abstention qua UI/PDF, PII, CHEST_INCOMPLETE, xác nhận advisory, advisor fallback. Kiểm tra fallback âm thầm, giải phóng camera, WebSocket và bộ nhớ khi đổi Tab, accessibility desktop/mobile. | Duyệt ma trận lỗi và tiêu chí chặn phát hành. Ghi lại đường tái hiện, kết quả hồi quy và phần chưa đo. |
| P1 · Branch 5C | Chuẩn bị một phiên Focus Studio AC. Phân tách replay, thời gian server và webcam → UI. Tổng hợp median, mean, p95, peak RAM toàn ứng dụng và sai lệch rep. | Chủ dự án chủ động bật webcam, xác nhận âm thanh tiếng Việt và đếm rep thật. Pass 1 median và mean <35 ms/frame, p95 <45 ms/frame. Tab 2 tệp → kết quả p95 ≤1.000 ms/ảnh trên đầu vào được phép ngoài tập khóa. Không yêu cầu rút sạc. Thiếu hoặc trượt gate thì giữ OPEN. |
| P2 · Thực địa | Soạn protocol cho 20–30 tình nguyện viên sau phê duyệt riêng. Chỉ đo jitter, FPS, drift PAV và nhất quán đếm rep. | Phạm vi hiện tại solo n=1. Chưa tuyển người. Cần informed consent, ẩn danh khuôn mặt, không thu X-quang. Không suy rộng thành độ chính xác y khoa. |
| P3 · Bảo vệ SP27 | Lập ma trận tuyên bố → artifact → metric → giới hạn, checklist tái lập và câu hỏi phản biện trong hồ sơ hiện hữu. | Duyệt bằng chứng và danh sách UNVERIFIED. Phân biệt benchmark nội bộ, xác minh kỹ thuật, kiểm định ngoài mẫu và xác nhận lâm sàng trước quyết định phát hành. |

**Phase 6 · Core Stability v4** — `#training/core` uses seven M9.3 MP4 loops for five demonstrations (two Side Plank sides and floor/elevated plank), static WebP previews and a separate full sequence. Pages includes these eight MP4s only. Check playback, reduced motion and seeking after build. Default floor plank has a straight shoulder–hip–ankle axis inclined 8.59° in profile. The separate raised-foot illustration is horizontal (0°). These are rig measurements only. Clinical accuracy and target laptop performance remain UNVERIFIED.

### Cập nhật kiểm toán CV và quyết định giữ triển khai

- Tab 1 giữ A2 TEST 0.8340 theo hồ sơ cũ. LR hằng có dấu hiệu mất ổn định tối ưu, 100 epoch có dấu hiệu overfit. D-T1-07 ổn định qua chia lại CV nội bộ (3 split), chưa xác nhận độc lập và chưa thay model. Điểm cuối được chọn sau khi xem split 42.
- Trên hai split 42 và 2026, AUROC trung bình C0 → C3 tăng 0.8535 → 0.9053. A2 vẫn tốt hơn C3 về ECE và recall Neutral, trong khi C3 tốt hơn về NLL. Đối chứng chỉ hoán vị train cho AUROC 0.4577 và 0.4293, giá trị sau thấp hơn dải kỳ vọng, cả hai dưới mốc dừng 0.58. C0..C5 là phân tích hồi cứu. Chỉ đối chứng nhãn hoán vị train và kiểm T_OOF là tiền kiểm của vòng này theo `results/audit_bundle/prereg_stage3.json`. Điểm số là softmax P(lớp Positive) từ logit trung bình của 3 seed. Sens@Spec90 dùng ngưỡng theo OOF (oracle), không phải ngưỡng khóa từ VAL.
- Tab 2 giữ nguyên số epoch. Gate C đã so HRNet-W18 với RTMPose-s/m chính thức trên CV384. Không có bằng chứng cải thiện đáng kể khi tăng epoch với 1 seed. Kernel B dùng 10.47 T4-h compute so với dự toán 3.8 T4-h. Flip-TTA KHÁM PHÁ, CV-only, HOLD vì p95 ONNX CPU trên AC từ file đến Cobb là 1.151,99 ms, vượt 1.000 ms.
- Tab 3 HOLD. Sai số validation tăng sớm khi đổi góc máy c17 ↔ c18 trên 10 người, phù hợp với lệch miền. Chưa tách được tác động riêng của camera và người tập. Branch 5C OPEN, phiên AC người thật vẫn UNVERIFIED. CI ghép cặp theo người dùng 2.000 lượt bootstrap đã công bố. Mannequin và smoke test không được tính là bằng chứng trên người thật.

Chờ duyệt riêng trước mọi refit hay pretrain. Chưa có quyết định thay mô hình.


### Tab 2 · Tách kiểm tra ảnh gốc khỏi mặt nạ PII

Ở lượt trước, 6 ảnh CV (index 6, 14, 15, 19, 21, 42) bị `BORDER_CLIPPED` trước ONNX do vùng che PII làm tăng tỷ lệ pixel bão hòa ở viền. API một lượt cũng gặp lỗi. WebApp kiểm chất lượng ảnh gốc trước khi che, giữ nguyên ngưỡng. Khi bật che PII, chỉ ảnh đã xử lý đi vào suy luận và bản xem trước.

Sau sửa, API một lượt qua TestClient và flip-TTA đều trả Cobb trên 40/40 ảnh CV. Đây là kiểm tra kỹ thuật trên ảnh phát triển, không đo độ chính xác. Flip-TTA KHÁM PHÁ vẫn HOLD. Phiên AC tuần tự từ file đến Cobb có mean 1.067,25 ms, median 982,84 ms và p95 1.474,36 ms trên 40 lượt sau 5 lượt làm nóng. Mẫu nhỏ, không so trực tiếp tốc độ với 34 lượt trước, không bao gồm HTTP. Branch 5C OPEN.

Nguồn cục bộ trong `results/branch5c/` gồm `quality_baseline.log`, `quality_after40.log` và `onnx_flip_ac_after.json` (rows, summary).

### Tab 2 · Cách ly kết quả giữa các lượt tải phim

Hồi quy Tab 2 yêu cầu không dùng lại mặt nạ của phim khác, không ghi đè hồ sơ bằng QUALITY_REJECTED và không để phản hồi Advisor cũ thay hướng dẫn mới. Đã kiểm tra bằng CPU với dữ liệu mô phỏng. Branch 5C OPEN, giữ nguyên Gate C.

### Tab 2 · Phạm vi phim và chuyển hồ sơ

Kiểm tra nhất quán phạm vi phim giữa Tab 2, Advisor, PDF và Tab 3 bằng fixture CPU. Không đổi mốc chuyển khám, không huấn luyện hoặc chấm lại tập giữ riêng. Branch 5C OPEN.

### Phase 5 · Quyền truy cập hồ sơ và PDF

Đã kiểm tra quyền sở hữu phiên khách, hồ sơ, PDF và lưu kết quả bằng CPU cục bộ. Không suy rộng thành kiểm toán an toàn toàn hệ thống. Trước khi triển khai rộng cần đánh giá vòng đời token và dữ liệu lưu trên thiết bị dùng chung. Branch 5C OPEN.

### Phase 5 · Điều hướng Astra và vùng chạm

Đã kiểm tra điều hướng, vùng chạm và tràn ngang trên Edge headless desktop và mobile. Branch 5C OPEN. Hiệu năng webcam, âm thanh và thao tác trên thiết bị cảm ứng thật vẫn UNVERIFIED trong vòng UI này.


### Phase 5 · Release Readiness Local Snapshot (2026-12-22)

- Đã hoàn tất P0 Privacy (hash SHA-256 token + TTL, `POST /api/auth/logout`, `DELETE /api/profile`, khóa endpoint `rear-bend`/`advisor/*`, giới hạn upload `413`, WS `AUTH_REQUIRED` và Tab 3 server-authoritative), P1 UI Astra hardening (`375×812`, `1280×800`, `1440×900` live + `--pages` + fault-injection), và công cụ Branch 5C (`preflight_branch5c.py`, `ingest_branch5c_exports.py`).
- Đã dọn dữ liệu demo PII cũ cục bộ và tách 16 script Blender offline khỏi Git (lưu cục bộ tại `exports/atlas_blender_archive/`).
- Chỉ commit local để khóa `ui_commit` SHA sạch cho Branch 5C (chưa push remote). **Branch 5C vẫn OPEN** cho phiên đo AC `n=3` thực địa.

### Phase 5 · Hoàn thiện gói minh họa 60fps `rehab60v1` (2026-12-23)

- Xác thực Base Mesh nguyên bản qua Blender 5.3.0 CLI (`GEO-body_male_realistic`, `(10582, 3)` đỉnh, SHA-256 prefix `38989292ed2dd123`), render 7 bài (`m=1..6, 10`) sang `web/static/assets/training/rehab60v1/` (`1280×720`, `60 fps` H.264 `.mp4` + `.webp`, tổng `1,889,513 B` MP4, đã tinh chỉnh tay chống hông đối xứng cho `m4`/`m5` và xác minh hướng sáng cơ mông nhỡ `m4` khớp chân đang dang) bằng script offline `exports/atlas_blender_archive/render_rehab60v1.py`.
- Đã nối vào `#training` (`museum.js`), `TAB3_EXERCISES` (`app.js`), `scripts/build_gh_pages.py` và mở rộng kiểm thử `tests/test_web_api.py`. Giữ nguyên `core60v4`, `/assets/anatomy_loops/*.webm`, 6 khóa Phase 4, toàn bộ `.onnx` và trạng thái **Branch 5C OPEN**.

### Phase 5 · Kiểm toán & Nâng cấp gói `Cơ lõi` Core v5 (2026-12-24)

- Kiểm toán từng frame 7 clip `core60v4` cũ, giữ nguyên `01-dead-bug` và `02-bird-dog`, sửa 5 clip (`03a`/`03b-side-plank`, `04-bridge`, `05-plank`, `plank-level`), bổ sung 3 bài giáo dục mới (`13` Mèo – Bò, `14` Nghiêng chậu nằm ngửa, `15` Tư thế Em bé giãn lưng với `foot_rot()` hai trục hết xoắn chân), bổ sung rig `5` ngón MCP/CMC kèm bù độ đầy đặn mô mềm theo pháp tuyến mượt (`_build_finger_rig()` + `_vertex_normals()`), bản lề khuỷu chuẩn hóa `0.044` (`WEIGHTS_CRISP_ARM` + `accent_elbows()`) và tay nằm ngửa sát sàn (`-Y`) ở `04-bridge`/`07-pelvic-tilt` trên **Base Mesh gốc 100%** (`38989292ed2dd123`) bằng `exports/atlas_blender_archive/render_core60v5.py` (`10` MP4 cá lẻ tổng `4,882,160 B` / `4.66 MiB`).
- Tích hợp vào `museum.js`, `app.js` (`groups.core = [14, 13, 7, 8, 9, 11, 12, 15]`), `index.html`, `build_gh_pages.py` và `tests/test_web_api.py`. Giữ nguyên 6 bài `REHAB24-6` server, `scripts/atlas_m93.py`, `/assets/anatomy_loops/*.webm`, 6 khóa Phase 4, toàn bộ `.onnx` và trạng thái **Branch 5C OPEN**.

### Phase 5 · Triển khai gói `Gym` chuyên biệt tạ đơn nhẹ `5 kg` (`gym60v1`, 2026-12-24)

- Thay thế toàn bộ 5 bài dùng lại trước đó ở tab `Gym` bằng **7 bài giáo dục riêng** (`16` Hít đất tiêu chuẩn, `17` Squat ôm tạ đơn, `18` Chèo tạ đơn hai tay, `19` Đẩy vai tạ đơn cân bằng, `20` Romanian Deadlift tạ đơn, `21` Nâng tạ ngang vai, `22` Chùng chân cầm tạ đơn `Bên A`/`Bên B` đối xứng 1:1) kèm đạo cụ tạ đơn lục giác `5 kg` 3D chung z-buffer trên **Base Mesh gốc 100%** (`38989292ed2dd123`) bằng `exports/atlas_blender_archive/render_gym60v1.py` (`8` MP4 tổng `2,800,686 B` / `2.67 MiB`, đã khóa bàn chân phẳng sàn qua `standing_foot_rot()`/`pitched_foot_rot()`).
- Tích hợp vào `museum.js`, `app.js` (`groups.gym = [16, 17, 18, 19, 20, 21, 22]`), `index.html`, `build_gh_pages.py` và `tests/test_web_api.py`. Giữ nguyên `core60v4`, `rehab60v1`, 6 bài `REHAB24-6` server, `scripts/atlas_m93.py`, `/assets/anatomy_loops/*.webm`, 6 khóa Phase 4, toàn bộ `.onnx` và trạng thái **Branch 5C OPEN**.

### Phase 5 · Tối ưu tab `Thở` (`breath60v1`) & Phòng thở bỏ X-quang 2D (2026-12-24)

- Gỡ bỏ toàn bộ lớp X-quang ngực/phổi/cơ hoành 2D trong `coach-mirror.js`, sửa lỗi xả cache WebP giữa chu kỳ, pre-render thảm ngồi offscreen trên nền `#e8eceb` và thay tab `Thở` bằng `2` video `1280×720 · 60 fps` (`01-breath-front.mp4`, `02-breath-side.mp4`, tổng `291,065 B / 0.28 MiB`) trên **Base Mesh gốc 100%** (`38989292ed2dd123`).
- Tích hợp vào `index.html`, `app.js`, `styles.css`, `build_gh_pages.py` và `tests/test_web_api.py`. Giữ nguyên `10` ảnh `assets/atlas_m9/breath-*.webp`, `rehab60v1`, `core60v4`, `gym60v1`, 6 bài `REHAB24-6` server, 6 khóa Phase 4, `.onnx` và trạng thái **Branch 5C OPEN**.

### Phase 5 · Batch 1 Thảm tập 3D & 4 Sửa lỗi Cơ sinh học / Điêu khắc (`6` clip, 2026-12-24)

- Hoàn thành **Batch 1 (Hướng A)** trên **Base Mesh gốc 100%** (`38989292ed2dd123`) với `exports/atlas_blender_archive/studio_mat.py`: bổ sung thảm tập 3D vát cạnh xám xô lì cho `rehab60v1/01-arm-abduction`, `02-arm-vw`, `03-elevated-pushup`, `04-leg-abduction`, `gym60v1/01-pushup` và `core60v4/08-childs-pose`; sửa cục phồng nách/tay trên bằng trọng số đơn điệu `shoulder >= elbow >= wrist`, chuẩn hóa hít đất `90.00°`/`45.00°` (bục `0.52` và sàn), nâng `04-leg-abduction` lên `64.80°` vượt đầu gối trụ (`0.4616 > 0.4535`) kèm nổi rõ mông nhỡ/sàn chậu, và tăng độ sắc nét + bỏ ám hồng loang ở `08-childs-pose`.
- Tổng dung lượng MP4 sau Batch 1: `rehab60v1` `2,119,931 B` (`7` clip), `gym60v1` `2,575,600 B` (`8` clip), `core60v4` `4,806,615 B` (`10` clip cá lẻ). Chưa commit/push — chờ người dùng duyệt Batch 1 trước khi triển khai **Batch 2** (áp thảm 3D lên `21` clip còn lại). Giữ nguyên `6` bài `REHAB24-6` server, `scripts/atlas_m93.py`, `6` khóa Phase 4, toàn bộ `.onnx` và trạng thái **Branch 5C OPEN**.

### Phase 5 · Batch 2 Hoàn tất Thảm tập 3D toàn bộ `27/27` clip (2026-12-24)

- Hoàn thành **Batch 2** trên **Base Mesh gốc 100%** (`38989292ed2dd123`), áp đồng bộ mặt thảm tập 3D vát cạnh xám xô lì (`studio_mat.py` kèm cache bit-exact) lên `21` clip còn lại (`rehab60v1` `m=5,6,10`, `gym60v1` `02..07b`, `core60v4` `01..07` + `plank-level` bục 3D vát cạnh thật `height_y = 0.2067` `gap = -0.0000`, `breath60v1` `2` góc `sh_dY = 0.00000`).
- **Tổng `27/27` MP4 cá lẻ:** `rehab60v1` `2,286,199 B` (`7`), `core60v4` `4,589,055 B` (`10`), `gym60v1` `3,003,056 B` (`8`), `breath60v1` `303,616 B` (`2`) → **`10,181,926 B` (`9.71 MiB`)**. Giữ nguyên `6` bài `REHAB24-6` server, `scripts/atlas_m93.py`, `6` khóa Phase 4, toàn bộ `.onnx` và trạng thái **Branch 5C OPEN**. Chưa commit/push — chờ lệnh xác nhận từ người dùng.

### Phase 5 · Hướng A Bóng Elip AO, Cơ Đất Sét, Khóa Khuỷu 2 Trục & Tab `Thở` Ngồi Thiền (`27/27` clip, 2026-12-25)

- Hoàn thành **Hướng A** trên **100% Base Mesh gốc** (`38989292ed2dd123`) toàn bộ **`27/27` clip** (`1280×720 · 60 fps`): bóng AO elip `1/2-res float32` cắt gọn theo `mat_top_mask`, điêu khắc cơ đất sét (`refine_skin_detail` + `sigma = 0.35`), khóa khớp khuỷu 2 trục (`solve_arm_rotations`, kẹp xoắn `±24° × alpha`, vá xoắn nách `-97.88°` ở `02-arm-vw`), nâng `01-dead-bug` và `02-bird-dog` lên `dqs_skin()` + `accent_elbows()` + `refine_hands()`, và tái dựng `breath60v1` (`Sukhasana` gọn `x = [-0.346, 0.345]`, bàn tay trên đầu gối, mí mắt khép kín nước từ 20 đỉnh viền chung, cánh mũi/môi/hàm/đầu–cổ–vai chuyển động theo nhịp `4–2–6`).
- **Tổng `27/27` MP4 cá lẻ sau Hướng A:** `rehab60v1` `2,831,801 B` (`7`), `core60v4` `5,479,822 B` (`10`), `gym60v1` `3,835,908 B` (`8`), `breath60v1` `900,596 B` (`2`) → **`13,048,127 B` (`12.44 MiB`)**, webp `497,304 B`. Giữ nguyên `6` bài `REHAB24-6` server, `scripts/atlas_m93.py`, `6` khóa Phase 4, toàn bộ `.onnx` và trạng thái **Branch 5C OPEN**. Chưa commit/push — chờ lệnh xác nhận từ người dùng.

### Phase 5 · Sửa gốc 4 lỗi Hình thể–Tiếp xúc trên `27/27` clip (2026-12-25)

- Hoàn tất `/goal` khắc phục **4 lỗi hình thể–tiếp xúc** trên **Base Mesh gốc 100%** (`38989292ed2dd123`): `pose_bird_dog(t)` bám sàn (`hand=0.0000`, `foot=0.0018`, `knee=0.0115–0.0117`), `08-childs-pose` (`shin=0.0011`, `foot=0.0021`, `hand=0.0016`), `01-dead-bug` (`back=0.0000`, `head=0.0197`, `glute=0.0118`), `03-elevated-pushup` (`elbow_int=90.29°`, `chest_gap=0.0634`), `01-pushup` (`elbow_int=86.28°`, `chest_gap=0.1111`), `sculpt_glute_volume()` (khối mông tròn đều trên cả `3` renderer) và bóng vật lý **3 lớp elip** cắt gọn trong `mat_top_mask`.
- **Tổng `27/27` MP4 cá lẻ mới:** `rehab60v1` `2,889,638 B` (`7`), `core60v4` `5,562,472 B` (`10`), `gym60v1` `3,885,637 B` (`8`), `breath60v1` `904,090 B` (`2`) → **`13,241,837 B` (`12.63 MiB`)**, webp `498,596 B`. Giữ nguyên `6` bài `REHAB24-6` server, `scripts/atlas_m93.py`, `6` khóa Phase 4, toàn bộ `.onnx` và **Branch 5C OPEN**. Chưa commit/push — chờ lệnh xác nhận từ người dùng.

### Phase 5 · Hướng A3 Cầu Cổ–Vai, Mượt `Dead Bug` & `Side Plank` Bám Sàn (`8` clip, 2026-12-25)

- Hoàn tất **Hướng A3** trên **Base Mesh gốc 100%** (`38989292ed2dd123`): `blend_trapezius_deltoid()` (liền mạch cổ–cơ thang–vai ngoài ở `5` bài nâng/dang tay), `frame_memo_key()` (`blake2b` `8 B`, `01-dead-bug` `collisions 23 → 0`, `max_diff 1.439 → 0.342`), và `pose_side_plank` phẳng bàn tay (`Rarm=0.0000`, `Rkn=0.0083–0.0184`, `Rft=0.0015–0.0171`).
- **Tổng `27/27` MP4 cá lẻ mới:** `rehab60v1` `2,887,160 B` (`7`), `core60v4` `5,541,596 B` (`10`), `gym60v1` `3,885,403 B` (`8`), `breath60v1` `904,090 B` (`2`) → **`13,218,249 B` (`12.61 MiB`)**, webp `497,344 B`. Chưa commit/push — chờ lệnh xác nhận từ người dùng.

### Phase 5 · Khóa Sát Thảm Đa Điểm `seat_floor_contacts` (`8` clip `core60v4`, 2026-12-25)

- Hoàn tất **Hướng A** trên **Base Mesh gốc 100%** (`38989292ed2dd123`): `seat_floor_contacts()` đưa toàn bộ điểm tựa của `8` bài (`01-dead-bug`, `02-bird-dog`, `03a/03b-side-plank`, `04-bridge`, `05-plank`, `06-cat-cow`, `07-pelvic-tilt`) về **`0.0000–0.0020`** trên cả 4 mốc chu kỳ (trước sửa `06-cat-cow` gối hở `0.0585`, `03a-side-plank` gối/chân `0.0184/0.0171`, `01-dead-bug` mông/đầu `0.0118/0.0197`), giữ nguyên `plank-level` (`plinth_gap = -0.0000`).
- **Tổng `27/27` MP4 cá lẻ mới:** `rehab60v1` `2,887,160 B` (`7`), `core60v4` `5,536,501 B` (`10`), `gym60v1` `3,885,403 B` (`8`), `breath60v1` `904,090 B` (`2`) → **`13,213,154 B` (`12.60 MiB`)**, webp `497,374 B`. Chưa commit/push — chờ lệnh xác nhận từ người dùng.

- Tinh chỉnh bổ sung `06-cat-cow` (hết vồng đùi trước) + `05-plank`/`plank-level` (phẳng khuỷu/cẳng tay/cổ tay/lòng bàn tay, `PLANK_PLINTH_H = 0.1950`). **Tổng `27/27` MP4 cá lẻ hiện hành:** `rehab60v1` `2,887,160 B`, `core60v4` `5,523,816 B`, `gym60v1` `3,885,403 B`, `breath60v1` `904,090 B` → **`13,200,469 B` (`12.59 MiB`)**, webp `495,504 B`. Chưa commit/push.

### Phase 5 · Hướng A4 Nhịp Xương Đòn–Bả Vai & Cầu Khớp AC (`5` clip nâng tay, 2026-12-25)

- Hoàn tất **Hướng A4** trên **Base Mesh gốc 100%** (`38989292ed2dd123`): `blend_trapezius_deltoid()` hai chiều + `scapula_rhythm=True` + `WEIGHTS_ELEV_ARM` cho `01-arm-abduction`, `02-arm-vw`, `10-wall-slide`, `04-overhead-press`, `06-lateral-raise` (`01-arm-abduction t=0.50` `-0.029 → +0.0000`, `t=0.25` `-0.0073 → -0.0011`, `02-arm-vw` `-0.0334 → -0.0054`, `10-wall-slide` `-0.0351 → -0.0079`, `04-overhead-press` `-0.0316 → -0.0043`, A-pose `+0.0000` giữ nguyên).
- **Tổng `27/27` MP4 cá lẻ hiện hành:** `rehab60v1` `2,890,564 B` (`2.76 MiB`), `core60v4` `5,523,816 B` (`5.27 MiB`), `gym60v1` `3,885,710 B` (`3.71 MiB`), `breath60v1` `904,090 B` (`0.86 MiB`) → **`13,204,180 B` (`12.59 MiB`)**, webp **`495,316 B`**. Chưa commit/push — chờ lệnh xác nhận từ người dùng.

### Phase 0–9 Audit Snapshot & Portal `hud19` Design Lock (2026-12-25)

| Giai đoạn | Trạng thái | Ghi chú kiểm chứng |
| :--- | :--- | :--- |
| **Phase 0** (Docs, EDA, Frozen Splits) | `CLOSED` | 6 tài liệu cốt lõi, split khóa cứng `745/748`, `481/128`, LOSO/Cross-View |
| **Phase 1** (Shared Vision Core · Gate B) | `CLOSED` | `MediaPipe full_max640_p1` |
| **Phase 2** (Tab 1 Posture & Gait · Gate A) | `CLOSED` | Headline `A2 TEST 0.8340` |
| **Phase 3** (Tab 2 X-Ray Cobb & PII · Gate C) | `CLOSED` | `HRNet-W18 FP32`, `MAE 6.9357°`, `p90 |AE| = 14.15°`, `3/3` lần `p95 <= 1,000 ms/image` |
| **Phase 4** (Tab 3 REHAB24-6 Coach · FT-1) | `CLOSED` | `6/6` khóa nguồn FT-1 nguyên vẹn |
| **Phase 5** (Web Platform & 3D Atlas) | `ACTIVE` | `27/27` clip `1280×720 · 60 fps` (`13,204,180 B`, Base Mesh `38989292ed2dd123`), Hướng A4 AC-joint DONE; **Portal `hud19b` Zero-Motion `VERIFIED`** (`snapType=none`, `barBlur=none`, `discAnim=none`, `CONSOLE_ERRORS=0`); **Branch 5C `OPEN`** (`n=1`) |
| **Phase 6** (Academy & Core Mobility) | `EXIT_GATE_PASSED` | Commit `dac8aa5`, `breath_360.webm`, `posture_levels.webm`, Pages `_site/` |
| **Phase 7** (AI Finetune & Calibration v2) | `IN_PROGRESS` | `7d` = `HOLD_VERIFIED` (giữ `B0 + FT-1`, không nâng cấp model) |
| **Phase 8** (Clinical IRB / Volunteers) | `PLANNED / UNVERIFIED` | Chưa thực hiện |
| **Phase 9** (Cloud Deploy & Observability) | `PLANNED / UNVERIFIED` | Chưa thực hiện |

- **Trạng thái `hud19b` (Hướng B Zero-Motion):** đã tối ưu cuộn FPS tối đa (gỡ `scroll-snap`, `backdrop-filter: blur`, infinite animation, `pointermove` 3D tilt/spotlight; `IntersectionObserver` cho `topHUD` nền đặc theo section), kiểm định Edge (`1280×800` & `375×812`, `CONSOLE_ERRORS=0`, `overflowX=0`, `quickNums=0`). Chưa commit/push.
- **Trạng thái `hud20` (`#secExplore` Clinical Frosted Obsidian Glass — Hướng 1):** đã đổi tiêu đề `Cột sống chịu tải ra sao?`, thêm mục đích `SHD_norm / PHD_norm / Trunk Tilt` cho 4 góc máy, thẻ kính mờ `.study-card` (`CHỊU TẢI` / `CỘT SỐNG` + 2 nút hành động), cyan pill `68 mốc`, ẩn `#academySpine`. Edge audit `HUD20_EDGE_AUDIT_OK`, `CONSOLE_ERRORS=0`, `media=350×350`, `paceBottom=798`, `subnavBottom=790`, `overflowX=0`. Chưa commit/push.
- **Trạng thái `hud21` (Tách Giải phẫu & Tự Kiểm Tra):** `#secExplore` mở thẳng cơ cột sống thuần (`region6.webp`, ẩn `.angles`/`.orbit`), `4` tư thế đứng/cúi chuyển sang tab `4 Tư thế tự kiểm tra` trên `#secDemo` (`2×2` + CTA Webcam). Edge audit `HUD21_EDGE_AUDIT_OK`, `CONSOLE_ERRORS=0`, `ctaBottom=704`, `subnavBottom=790`, `overflowX=0`. Chưa commit/push.
- **Trạng thái `hud22` (`#secDemo` 2 Cột · 1 Nhân vật 3D Tự Xoay & Cúi Liên Tục — Hướng 1):** render `selfcheck-4step.mp4` (`720×840 @ 60 fps`, `960 frames`, `778,104 B`, `webp=16,266 B`, `min_y=0.0000`, `big_jumps=0`, Base Mesh `38989292ed2dd123`), đồng bộ thời gian thực với 4 bước bên phải (`SHD_norm / PHD_norm / Trunk Tilt`, `70°–115°`), `IntersectionObserver`, `Tạm dừng`/`0.5×`, `prefers-reduced-motion`, allowlist Pages + `pytest`. Edge audit `HUD22_EDGE_AUDIT_OK`, `CONSOLE_ERRORS=0`, `overflowX=0`, `minBtnH=44`, `barBlur=none`, `snapType=none`. Chưa commit/push.
- **Trạng thái `hud23` (Seek tức thì + Nền phẳng `#f2f8f5` + Kính lỏng 2027):** đổi `preload="auto"`, thêm `pendingSeek`/`loadedmetadata`/`canplay` + gọi `video.play()` trực tiếp trong click để cả 4 bước luôn di chuyển ngay; bump `?v=20261225_hud23` / `?v=astra-hud23`; tắt radial `::before`, tối giản chữ/spacing, bỏ mốc `0–3s` và tạo thẻ kính lỏng 2027 (`barBlur=none`, `snapType=none`). Chưa commit/push.
- **Trạng thái `hud24` (`#secDemo` Bento 3 Cột Kính Lỏng 2027):** gỡ tab ẩn, đưa `3 Công cụ AI` (`tab1..tab3`) ra cột phải ngoài cùng song song cùng nhân vật 3D & 4 bước tự kiểm tra (`?v=20261225_hud24`, `?v=astra-hud24`, responsive `3 → 2 → 1` cột). Chưa commit/push.
- **Trạng thái `hud25` (`#secDemo` Kính Mỏng Trong Suốt):** chuyển `.selfcheck-rail`, `.tools-rail`, thẻ bước/công cụ và thanh điều khiển từ nền trắng đặc sang kính mờ trong nhẹ (`rgba(255,255,255,0.22..0.36)`, viền `rgba(14,51,59,0.06..0.09)`), bỏ đường kẻ ngang dư, giữ `barBlur=none`, `snapType=none` (`?v=20261225_hud25`). Chưa commit/push.
- **Trạng thái `hud26` (`#secDemo` Bóng Kính VisionOS):** gỡ hộp lồng hộp, ánh bóng kính chéo + viền specular kép, sát khoảng cách dưới kicker, nút emerald bóng lỏng (`margin-top: auto`), giữ nền phẳng `#f2f8f5`, `barBlur=none`, `snapType=none` (`?v=20261225_hud26`). Chưa commit/push.
- **Trạng thái `hud27` (`#secDemo` Clinical Bio-Tech Light 1:1:1 + Motion Quay Tới/Lui):** transcode `selfcheck-4step.mp4` `-g 4 -bf 0` (`2,477,517 B`), tắt auto-play & bỏ nút `Tạm dừng`/`0.5×`, thêm 4 chấm trạng thái tối giản, xoay tới/lui mượt (`rAF` + `playbackRate=1.65`) khi bấm từng bước, đưa 3 cột bằng nhau `1:1:1` sát đỉnh header trên nền `#f4faf8` (`?v=20261226_hud27`, `?v=astra-hud27`). Chưa commit/push.
- **Trạng thái `hud28` (`#secDemo` Tối Giản Không Khung + Điểm Gradient Teal–Cyan):** bỏ hết 3 khung hộp bao ngoài trên nền phẳng `#f2f8f5`, gỡ double `padding-top` (`clamp(20px, 2.8svh, 30px)` sát header), 4 điểm nhấn gradient (vạch dọc mảnh, chấm 3D, thẻ bước active, CTA Webcam, `?v=20261226_hud28`). Chưa commit/push.
