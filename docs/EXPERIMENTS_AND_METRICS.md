# Experiments, Decision Gates, Ablations & Metrics — PoseBalance

**Phase 7d · HOLD_VERIFIED (2026-12-17)** — Keep B0 + FT-1. Private Kaggle run `phanphat/17-12-phase7d`, 18/18 inner fits, Tesla T4 ×1, 529.0 s notebook measurement (0.147 T4-h before packaging). At 34 ms, Ex4 c17→c18 MAE 6.222 → 6.361 (3/9 people improved, 0/3 cadences improved). Ex5 pooled MAE 10.704 → 9.019 (6/8 improved) but extras 12.67 → 18.33 per seed and matched specificity 0.4803 → 0.4758. No isolated export, outer scoring, refit or runtime change. Branch 5C OPEN, solo n = 1, clinical validity and Tab 1 subject-disjointness UNVERIFIED.

Control → candidate. Count MAE ± sample SD across seeds 42/123/777. Δ intervals resample paired participants 2,000 times. Matched form metrics use common clean temporal matches. All/clean Macro-F1 uses fixed annotated intervals.

| 34 ms | MAE | Miss / extra per seed | Matched specificity / BA | All / clean F1 |
|---|---|---|---|---|
| Ex4 c17→c18 | 6.222 ± 0.210 → 6.361 ± 0.268 | 79 / 9 → 83 / 6.67 | .6446 / .7400 → .6151 / .7227 | .5791 / .5791 → .5699 / .5699 |
| Ex5 pooled | 10.704 ± 0.417 → 9.019 ± 0.390 | 205.33 / 12.67 → 180.67 / 18.33 | .4803 / .5799 → .4758 / .5739 | .4681 / .4681 → .4731 / .4731 |

Ex4 Δ MAE +0.139 (95% CI −0.528 to +0.619). Ex5 Δ MAE −1.685 (−4.521 to +0.667), Δ extras +5.67 (+2.00 to +9.68). Ex5 MAE by destination c18 14.296 → 9.815 and c17 7.111 → 8.222. Pooled control exercise MAE Ex1 2.679 → 2.744, Ex2 3.500 → 3.542, Ex3 5.917 → 5.633, Ex6 2.907 → 2.352. Ex3 extras increased and Ex6 clean F1 fell .5170 → .5146. See `results/phase7d/audit_17_12/` for native/55 ms, flips, participant, seed and interval tables.

**Phase 7c-2c · CPU DONE / HOLD B0** — Ex2 dwell and one-second win give identical matched FT-1 changes at all cadences. B0 → both form percentages 52.19 → 58.61 / 50.39 → 58.10 / 53.08 → 58.46 (native / 34 / 55 ms). FP 49 → 130 / 55 → 131 / 84 → 133, specificity 77.10 → 39.25 / 74.30 → 38.79 / 60.75 → 37.85. No event, IoU, C2/C3 or other exercise drift. No runtime edit. Phase 7d inner audit completed separately. Branch 5C OPEN, solo n = 1, subject generalization and clinical validity UNVERIFIED.

At 34 ms TP/FP/TN/FN = 37/55/159/138 → 143/131/83/32. Balanced accuracy 47.72% → 60.25%. c17 form 47.24% → 53.77%, c18 53.68% → 62.63%. Automatic promotion withheld for the specificity loss. All 130 × 3 × 3 deployment replays use the same quality filter and clean IoU pairs. No independent cohort.

**Phase 7c verification scope** — Root discovery included downloaded repositories and dependency suites under results/ (193 collection errors). Configure pytest.ini with testpaths = tests for the 32 project modules. Verify with python -m pytest --basetemp=.pytest_cache/phase7c. No downloaded files removed.

**Phase 7c · CPU ablations DONE / HOLD B0** — 130 views, 2114 clean view-reps per cadence, 3 streams, 1-thread ORT. At 34 ms, FT-1 Ex5 MAE 5.944 → 4.111 with deepest knee (5/8 people improve), but extras 25 → 39. Ex2 W minimum improves matched form 50.39% → 58.38% without reducing MAE (2.958). Combined E7c-1b + E7c-2a improves pooled MAE 2.992 → 2.738 and matched form 54.33% → 56.01%, yet extras increase 212 → 233. No promotion. Deployment refit, subject generalization and clinical validity UNVERIFIED. Solo n = 1, Branch 5C OPEN.

FT-1 Ex5 at native / 34 / 55 ms: B0 MAE 6.056 / 5.944 / 4.722, entry 5.389 / 5.278 / 4.778, deepest 4.333 / 4.111 / 4.167. Deepest improved 5 / 5 / 4 of 8 people. At 55 ms form decreased from 48.19% to 47.99%. Ex2 at 34 ms: 263 C1 failures among 389 B0 matches. Overlapping flags: 252 lost earlier W, 257 closed before deeper W, 134 pixel passes on same interval, 0 below required peak. With GT boundaries 65/65 Ex3 C1 sole vetoes persist, 35/64 Ex6 C2 sole vetoes recover. No independent checkpoint labels.

**Phase 7b P0 · CPU attribution DONE, Phase 7 IN_PROGRESS** — At 34 ms (GT / MoCap / pixel / FT-1), Ex5 348 / 200 / 255 / 249, Ex4 420 / 378 / 326 / 354, Ex2 416 / 438 / 490 / 473. Replay of 130 views matches Sprint 0 FT-1 events at native, 34 and 55 ms. No retraining, threshold or runtime change. Solo n = 1, Branch 5C OPEN. Live and clinical validity remain UNVERIFIED.

34 ms FT-1 misses / extras: Ex5 124 / 25, Ex4 92 / 26, Ex2 27 / 84. In Ex5, 186/198 MoCap misses and 95/124 FT-1 misses lack a return above 155° within the labeled interval. Ex4 c17/c18 FT-1 counts 213/141 vs 210 each. Ex2 extras: 42 transition, 24 gap candidates, 10 boundary ambiguity and 8 same-segment splits. Missing annotation remains UNVERIFIED.

FT-1 matched form 54.33% (1791 pairs). Single-check vetoes on GT-correct matched events C1/C2/C3 by Ex1–6: 0/18/3, 112/2/6, 65/0/1, 20/16/3, 32/0/1, 22/64/7. Rep labels do not identify individual checkpoint truth. On fixed GT windows Ex2 C1-only vetoes fall to 5, while C3-only reaches 36. Interpret segmentation and form jointly.

**Phase 7 · IN_PROGRESS (0-GPU diagnostics DONE; GPU finetunes pending)** — Local deployment replay, 130 views, 1-thread FT-1 edge. Native / 34 / 55 ms raw counts 2044 / 2045 / 2075 vs 2144 view-reps. After valid-mask filtering 2026 / 2027 / 2065. Clean GT 2114 (15 masked per camera), filtered MAE 3.000 / 2.992 / 2.731 reps per view. NB2 test NLL / ECE-15 / Macro-F1 at T=1: 0.9620 / 0.1598 / 0.5057. Keep raw. WebSocket Ex2 primary and fallback pass with mocked inference. Solo n = 1, Branch 5C OPEN. Live accuracy and participant independence UNVERIFIED.

The 130-view filtered clean exact rates were 23.08% / 22.31% / 30.00%. At 34 ms, Ex2 counted 473 vs 416 and Ex5 counted 249 vs 348. Filtered matched form agreement was 54.72% / 54.33% / 56.10% on 1789 / 1791 / 1829 positive temporal IoU pairs. Report unmatched events separately. No held-out claim.

NB2 calibration was fit only on 149 validation sequences. Reused test n=749, T=0.408712 NLL / ECE-15 / Macro-F1 1.0654 / 0.1733 / 0.5057, diagonal scaling with bias 1.2615 / 0.3061 / 0.3243. Raw entropy vs maximum probability AURC 0.2854 vs 0.2998 (mean over every retained prefix, expected tie order). These are exploratory, no runtime selection or causal attribution.

**Phase 6–9 Acceptance Gate Summary (2026-12-17, post-Baseline `0d8d278`):** `Phase 6` (`EXIT_GATE_PASSED`, `0` new DL models): new offline Academy loops (`web/static/assets/academy_loops/`) must stay `< 300 KB` each, reuse all 10 existing `anatomy_loops/*.webm`, return zero 404 across FastAPI and `_site/`, pass Playwright `375×812` / `1280×900` + `prefers-reduced-motion` poster checks, and keep `32`-file `pytest` at `0` failures and `6/6` Phase 4 locks `MATCH`. `Phase 7` (AI Finetune v2), `Phase 8` (IRB clinical validation), and `Phase 9` (Cloud deploy) remain `PLANNED / UNVERIFIED`.

**Phase 5 · Học viện** — Kiểm tra nội dung, ba pha thở và ánh xạ sáu bài là kiểm thử chức năng. Hiệu quả sức khỏe của nhịp thở và tải CPU thực tế vẫn UNVERIFIED. Phạm vi solo n = 1, Branch 5C OPEN.

**Phase 6 · Exit Gate PASS (2026-12-17)** — `breath_360.webm` 279,719 bytes (12 s, 4–2–6) and `posture_levels.webm` 177,996 bytes (6 s), both 12 fps. Reused 10 anatomy loops, verified 12 static posters. Local Playwright on FastAPI and Pages at 375×812 and 1280×900 passed playback, pause, resume, reset, 6/6 exercise links and reduced motion (12/12 posters), zero 404 or horizontal overflow. Pytest 238 passed, 0 failed, 9 skipped (Torch unavailable). FT-1 6/6 MATCH. Solo n = 1, Branch 5C OPEN. Phase 6 committed at dac8aa5.


The PM_008 zero-padding cadence regression imports the Phase 4 `calibrator.py` directly. The edge-padding and FT-1 WebApp replay use `src/tab3_coach/web_runtime.py` with the same checkpoints and safety thresholds. This source separation does not retune or rescore the frozen Phase 4 outer protocol.

Direction 1 AI Reliability, Calibration & Explainability (2026-12-16, `0` GPU, `0` new DL models, verified via `tests/test_ai_reliability.py`): (1) **Tab 3 `FT-1` + `pad_mode="edge"` Cold-Start Audit (`results/2026-12-16/ai_reliability/tab3_ft1_coldstart_audit.json`):** Replaying `PM_008-c18.npz` (`frames 70..5190`, `dims=[1080, 1920]`) confirms `nb4_zero_pad` produces `total=29` solely at `55 ms` (`p0` `min_knee=138.3717°` at `end_frame=101` / `p27` `137.8533°` at `end_frame=102`, `spurious_pre_105_rep=true`) while `nb4_edge_pad` holds `total=28` across `None/34/55 p0/55 p27` (`min_knee` `160.8943° / 160.8943° / 160.4847° / 159.9519°`, `spurious_pre_105_rep=false`); `ft1_zero_pad` and `ft1_edge_pad` (`Ft1WebCoachAdapter`) both hold `total=28` (`ok=13/wrong=15` at `None/34`, `14/14` at `55 p0/p27`, `pre_105_min_pred_knee_deg=165.617° / 165.617° / 166.0863° / 165.5717°`, `['GREEN','GREEN','GREEN']` on rep 1); (2) **Tab 1 Out-of-Sample Temperature Scaling (`results/2026-12-16/ai_reliability/tab1_calibration_report.json`, `splits/tab1_calibration_config.json`, `tab1_gait.onnx` SHA256 `685860d0db7ee424bf149f650ebebca15860edf4372bd592244090af972ae9e2`):** Fitting on `VALIDATION_SET` (`n=149`) found `T = 0.408712` (val NLL `0.671262 → 0.556902`, val ECE `0.212177 → 0.063586`, val Brier `0.366977 → 0.288653`, val AUROC `0.8325 → 0.8447`, val AURC `0.067866 → 0.067396`), whereas untouched `TEST_SET` (`n=749`, shifted prior `419 Pos / 126 Neu / 204 Neg`) degraded under `T = 0.408712` (test NLL `0.961965 → 1.065383`, test ECE `0.165914 → 0.169197`, test Brier `0.567012 → 0.579772`, test AURC `0.319292 → 0.324988`; AUROC `0.7261 → 0.7386`; Macro-F1 unchanged `0.5057`), so the promotion gate holds `temperature = 1.0` (`gate_status: HOLD_RAW_T1_DUE_TO_PRIOR_SHIFT`). The audited runtime retains temperature 1.0, checks exact model identity before promotion and isolates safety and fallback history as specified.

**Final Acceptance Audits — Gate C 3/3 & 130-View `FT-1` Cross-Cadence (2026-12-17):** (1) **Tab 2 Gate C `file_to_result_runtime` (`results/2026-12-17/final_acceptance/tab2_gate_c_recheck_run{1,2,3}.json`, `ort_threads=4`, SHA-256 `d5a7826d4a205917ca8a1d0c351d89b695d24c6452eecc3463203475f0b28b9d`):** Run 1 `all` median `569.42 ms` / mean `580.57 ms` / p95 `863.91 ms`, `quality_accepted (n=22)` p95 `864.85 ms` (`402.16 MiB`); Run 2 `all` median `535.78 ms` / mean `508.50 ms` / p95 `650.61 ms`, `quality_accepted` p95 `652.06 ms` (`402.63 MiB`); Run 3 `all` median `533.61 ms` / mean `519.06 ms` / p95 `654.86 ms`, `quality_accepted` p95 `657.12 ms` (`402.30 MiB`) — all 3/3 runs pass `<= 1,000 ms/image` (note separate forced-inference in-memory diagnostic loop reported p95 `1,370.64 / 1,131.21 / 757.82 ms`). (2) **Tab 3 130-View `FT-1` Cross-Cadence Replay (`results/2026-12-17/final_acceptance/tab3_ft1_cross_cadence_130views.json`, `964,822` frames, `pad_mode="edge"`, 1-thread ORT):** Initial replay exposed frozen `exercise_fsm.py` line 77 `Ex2 Arm V-W` chatter (`eccentric == ret == metric < 100`: `17,433 / 17,103 / 10,679` reps across `24` views, pooled `18,999 / 18,670 / 12,277`). After adding `WebExerciseCoach` in `src/tab3_coach/web_runtime.py` (keeping all `6/6` Phase 4 SHA-256 locks intact), `Ex2` drops to `478 / 478 / 477` (`native vs 34ms` `24/24 = 100.0%` exact; `native vs 55ms` `18/24 = 75.0%` exact, `23/24 = 95.83%` within-1-rep, `max |Δrep| = 2`), and pooled `130` views total `2,044 / 2,045 / 2,075` reps (`native vs 34ms` `128/130 = 98.46%` exact, `129/130 = 99.23%` within-1-rep, `mean |Δrep| = 0.0231`, `max = 2`; `native vs 55ms` `91/130 = 70.00%` exact, `121/130 = 93.08%` within-1-rep, `mean |Δrep| = 0.4692`, `max = 5`; `34ms vs 55ms` `90/130 = 69.23%` exact, `121/130 = 93.08%` within-1-rep). Stepwise vs batched parity passed on `PM_000/c17` (`Ex1`, `[7, 5, 2]`, `0.5434 ms/frame`) and `PM_003/c17` (`Ex2`, `[18, 7, 11]`, `0.5264 ms/frame`) with `max_abs_angle_diff_deg = 1.53e-5°` after syncing `Ft1WebCoachAdapter` and `_replay_coach_loop` rep buffers with `WebExerciseCoach` (`len(coach._rep_frames) == 1` reset, fixing stale rest/partial-lift leak that previously skewed `PM_003/c17` to `[18, 15, 3]`). Cached replay passes invalid-mask frames with zero confidence (live WebSocket skips quality-gate-rejected frames; full live WebSocket payload parity remains `UNVERIFIED`). Solo local testing scope (`n = 1` author); multi-volunteer repeatability, rear-bend clinical accuracy, `Scoliosis1K` participant mapping, and `Branch 5C OPEN` remain `UNVERIFIED` / `OPEN`.

**Tab 2 4-pass TTA & Tab 1 prior-shift mechanistic audits (2026-12-16, 0 GPU, 0 new DL models):** On the 97-image CLAHE holdout (`results/2026-12-16/ai_reliability/tab2_risk_coverage_report.json`), frozen `models/tab2_xray_68lm.onnx` emits post-sigmoid `confidences` `[1, 68]` (`13` tied scans in `6` groups), whereas 4-pass TTA (`orig`, `hflip` via `unflip_xray_landmarks`, `gamma 0.85/1.15`) produces non-saturated uncertainty comparators (`0` ties on `tta_cobb_std_deg` & `tta_flip_cobb_diff_deg`): `tta_cobb_std_deg` achieves Spearman `+0.3253` vs Main Cobb error (`+0.2868` vs NME) and lowest Main Cobb AURC `5.1215°` (vs `5.2837°` for `confidence_uncertainty`, `5.4785°` `tta_flip_cobb_diff_deg`, `5.638°` `tta_flip_disagreement_norm`, `6.0592°` `tta_spatial_std_norm`); `tta_flip_disagreement_norm` leads NME Spearman `+0.4587`, NME AURC `0.021578` (vs `0.025928`), and `80%` Convexity `96.15%`. Empirical dispersion coverage (`0` holdout fit): `cobb_mc_std_deg` (`median = 5.3841°`) covers `58.76%` within `±1.0σ` and `78.35%` within `±1.96σ` (`tta_cobb_std_deg` `median = 3.371°`, `41.24%` / `59.79%`; 3 extra TTA passes add `2,368.9 ms` mean / `4,243.01 ms` p95, so live WebApp upload keeps `enable_tta_uncertainty=False`). On Tab 1 (`results/2026-12-16/ai_reliability/tab1_prior_shift_analysis.json`, `results/2026-12-12/nb2/PoseBalance/models/tab1_gait.onnx` SHA256 `685860d0db7ee424bf149f650ebebca15860edf4372bd592244090af972ae9e2`, `0` split overlap), `FIT_SET`/`VALIDATION_SET` (`n=595`/`149`, Neg `0.801681`/`0.798658`, Neu `0.09916`/`0.100671`, Pos `0.09916`/`0.100671`) shift sharply on `TEST_SET` (`n=749`: Neg `0.272363`, Neu `0.168224`, Pos `0.559413`; `KL(test||val) = 0.752774 nats`, `JS = 0.15966 nats`): `raw_T1` gives NLL `0.961965`, `ece_15bin = 0.159818`, Brier `0.567012`, Macro-F1 `0.5057`, AUROC `0.7261`, AURC `0.319292`; `val_temp_scaled` (`T = 0.408712`) degrades to NLL `1.065383`, `ece_15bin = 0.173328`, Brier `0.579772`, AURC `0.324988`; At T=1.0, source-prior sensitivity gives Macro-F1 0.0960 (empirical validation prior), 0.1427 (uniform), and 0.3618 (mean validation probabilities), compared with raw 0.5057. Inverse-frequency cross-entropy is a plausible mechanism for a source-posterior mismatch. These runs do not establish causality. With the empirical prior, raw EM estimated Neutral prior 0.999999 (NLL 15.411404). With validation temperature, EM achieved NLL 3.268487 and F1 0.2357. The empirical target-prior oracle reaches NLL 0.913427, ECE-15 0.104874 and AUROC 0.7507 while lowering F1 to 0.3665. Runtime remains at T=1.0. The output reports diagnostic 1.96 × SD as `main_cobb_1_96_std_deg` (MC, assuming independent landmarks) or `tta_cobb_1_96_std_deg` (SD across four views). The multipliers do not imply calibrated 95% coverage. The MC-only CPU microbenchmark does not reaccept Gate C file-to-result latency.

**Tab 2 tie-aware audit.** The same HRNet-W18 FP32 ONNX with CLAHE reproduced full-coverage Main Cobb MAE 6.9357° and convexity 94.85% on all 97 holdout images. Mean confidence spans 0.9999971074–0.9999999623. There are 90 distinct confidence values, with 13 scans in 6 tie groups. Average-rank Spearman for uncertainty is 0.1639 against Main Cobb absolute error and 0.2559 against NME. The 50–100% normalized expected AURC is 5.2837° with tie-order bounds [5.2834°, 5.2841°]. Expected NME AURC is 0.025928. Confidence saturation limits interpretation and the benefit of selecting cases by the score is UNVERIFIED. The overlay draws the two actual midline vectors. See results/2026-12-16/ai_reliability/tab2_risk_coverage_report.json.

Branch 5C freeze & post-freeze technical audits (2026-12-16): latency optimization is halted by decision with the working webcam baseline fixed at `55 ms` capture pacing, `MediaPipe Full (3 threads)`, `640 px` max input, and unchanged Pass 1 thresholds (`median/mean < 35 ms`, `p95 < 45 ms`), leaving Branch 5C `OPEN`. Re-audits without live webcam completed three items: (1) Nhánh 1 Tab 2/3 minimalist UI + 5-flow product regression suite (`tests/test_product_regression.py`); (2) Nhánh 3 `PM_008` `c18` Squats `28 → 29 rep` root-cause trace (`results/2026-12-16/tab1_v2_live/squats_c18_rep29_audit.json`, `tests/test_tab3_c18_cadence_regression.py`), reproducing all five `camera=18` rows in `branch5c_tab3_cadence_replay.json` byte-for-byte from `clip_start_frame=70` (`compute_angles_coco17`): full `30 fps` and `34 ms` already count `28` vs `27` annotated segments due to one unannotated pause squat (`end_frame=1376`, `['RED','GREEN','GREEN']`), and the additional `28 → 29` rep exclusively at `55 ms` (`end_frame=101` phase `0` / `102` phase `27`, `['RED','GREEN','GREEN']`) stems from `AngleCalibratorOnnx`'s cold-start left-padded `21`-tick window emitting `-32.73°`/`-33.04°` knee residuals on upright pre-rep standing (`raw min knee 171.17°–172.93°`), pulling calibrated `min_knee` to `139.87°`/`139.33°` (`< 140°` `ECCENTRIC`, vs `140.51°` `IDLE` at `30 fps`/`34 ms`) before rebounding `> 155°` at `frame 101/102`, while shifting six downstream aligned reps (`correct 18 → 17`, `wrong 10 → 12`) under unchanged FSM thresholds; (3) local server Peak RSS probe (`results/2026-12-16/tab1_v2_live/webapp_memory_probe.json`) on the 4-logical-CPU Windows 11 laptop (`Python 3.12.10`, `onnxruntime 1.32.0`) running FastAPI `TestClient` + `MediaPipeTasksRunner(full, VIDEO, cpu_threads=3)` + `POST /api/tab1/photo` + `POST /api/tab2/xray` (`HRNet-W18 FP32`) + `POST /api/tab3/set-summary` (`tab1_gait.onnx`, `tab2_xray_68lm.onnx`, `tab3_angle_calib.onnx`, all `passthrough=false`) measured `104.957 MB` baseline, `266.910 MB` post-model load, `409.434 MB` post-endpoints, and **`410.680 MB` Peak Working Set** (`576.523 MB` Peak Commit). Browser renderer RAM, multi-hour soak, real rear-bend clinical accuracy, live Tab 3 cross-cadence repeatability/form labels, and volunteer repeatability remain `UNVERIFIED`.

The rAF admission comparison uses three Edge replays with the same static pose, nominal 34/55 ms settings, original renderer and MediaPipe path. Compare the full gate metric, actual frame spacing, admission wait and first paint callback wait. Inspect MediaPipe inference within the slowest 5% of end-to-end frames as well as its marginal p95.

| Edge replay | Timer → rAF, 34 ms p95 | Timer → rAF, 55 ms p95 |
|---|---:|---:|
| 1 | 74.50 → 86.70 ms | 73.40 → 94.40 ms |
| 2 | 75.00 → 84.90 ms | 83.10 → 98.30 ms |
| 3 | 78.60 → 83.10 ms | 81.20 → 94.30 ms |

All 1,487 scored frames passed pose quality and used worker JPEG. rAF admission added 15.50–16.70 ms at p95 and changed first render callback p95 from 13.90–15.90 ms to 14.80–15.50 ms across arms. The candidate increased end-to-end p95 in all six pairs. MediaPipe inference p95 was 28.79–33.44 ms, with a median of 26.32–30.68 ms on the slowest 5% of end-to-end frames across arms. Subtracting the measured first render callback wait frame by frame while holding all other timings fixed leaves timer p95 at 65.20–70.80 ms. This is a diagnostic counterfactual. The unchanged gate failed in all arms and the default capture scheduler remains the timer. See `edge_replay_raf_audit.json` and the three saved reports.

The local Edge replay verifier uses a 20 Hz canvas stream of the same REHAB24-6 source pose or Squats excerpt for all arms. Webcam acquisition is bypassed in this dedicated harness, which preserves the application capture, JPEG worker, WebSocket, MediaPipe, ONNX and UI paths. The old live Squats file lacks a worker failure code, so the historical cause remains UNVERIFIED.

The build comparison alternates the current and candidate paths at 34 and 55 ms on the same 20 Hz standing replay. Its original latency endpoint is the second animation callback. The component measurements distinguish browser UI work from the first callback wait and the interval between callbacks.

| Edge replay | Current 34 ms median / mean / p95 | Candidate 34 ms | Current 55 ms | Candidate 55 ms |
|---|---:|---:|---:|---:|
| 1 | 58.00 / 59.50 / 76.50 | 58.20 / 57.78 / 76.60 | 54.90 / 55.99 / 82.20 | 54.80 / 56.11 / 72.10 |
| 2 | 57.95 / 57.77 / 74.10 | 54.60 / 53.59 / 64.00 | 55.35 / 56.36 / 74.10 | 54.00 / 55.62 / 73.00 |
| 3 | 54.05 / 56.16 / 81.20 | 52.70 / 55.47 / 79.20 | 52.90 / 55.95 / 78.70 | 50.20 / 53.57 / 82.60 |

All timings are in milliseconds. Across the 1,614 accepted worker frames, paint wait p95 was 31.30 ms, first-callback wait p95 was 14.70 ms, second-callback interval median was 16.60 ms and browser UI update p95 was 0.60 ms. MediaPipe inference p95 was 30.74 ms. Every arm missed the unchanged gate. The candidate lowered p95 in four of six comparisons, with varying host load and inconsistent pairwise inference and preparation differences. An incomplete third attempt with six unscored blocks was retained and replaced by a complete run. The reusable RGB buffer preserved all keypoint fields on 18 tested video frames with the same timestamps. See `edge_replay_build_audit.json`, the three raw reports and `edge_replay_build_rgb_parity.json` in `results/2026-12-16/tab1_v2_live/`.

| Edge replay | 34 ms setting median / mean / p95 (ms) | 55 ms setting median / mean / p95 (ms) | Host CPU mean by arm, 34 / 55 (%) |
|---|---:|---:|---:|
| Standing 1 | 54.90 / 56.32 / 79.50 | 50.80 / 54.19 / 72.50 | 60.11 / 61.65 |
| Standing 2 | 51.90 / 54.05 / 75.20 | 52.05 / 55.38 / 80.00 | 59.05 / 71.54 |
| Standing 3 | 55.70 / 56.08 / 74.70 | 52.80 / 54.96 / 73.60 | 64.23 / 59.41 |

All 1,631 scored standing frames were quality-accepted, used the worker, and had distinct presented frame IDs within each session. MediaPipe inference p95 was 29.45–31.90 ms. The two-callback paint wait p95 was 30.50–31.70 ms. All six arms missed the unchanged gate. The earlier live sessions and this replay use different input paths and do not isolate the effect of the optimization on latency.

The `PM_008` camera 17 excerpt at 3–24.3 seconds covers the first five annotated Squats reps, all with `mocap_erroneous=0`. Edge counted five reps at both timer settings, with matching checkpoint outcomes and FSM labels of two correct and three wrong. The 34/55 ms runs sent 262/253 frames through the worker, with no fallback recorded. These results cover one replay excerpt. Evidence: `edge_replay_standing_audit.json` and `edge_replay_squats_34.json` / `edge_replay_squats_55.json` under `results/2026-12-16/tab1_v2_live/`.

Branch 5C rear-bend follow-up rejects seven synthetic nuisance fixtures, including two hair placements, foreground overlap, low-contrast shirt, a flat rectangle, camera roll and absent level reference. The four nominal contour fixtures at 0°, 5°, 10° and 15° returned 0°, 5.1°, 10.2° and 15.4°. These are geometry and input rejection checks. Real rear-bend and clinical measurement accuracy remain UNVERIFIED.

All five frontal exercise frames accepted by the prior contour implementation now trigger background rejection with roll set to 0°. This replay measures rejection for one background and establishes no front-versus-rear pose discrimination. Tab 3 post-pose replay used the current web ONNX and FSM on the same cached Squats recording. In c17, full-rate and 34 ms counted 31 reps with 19 correct. At 55 ms, one of two phase offsets reduced the correct count to 18. In c18, full-rate and 34 ms counted 28 reps. Both 55 ms phase offsets counted 29. This is a cadence regression check on cached keypoints, with live Tab 3 repeatability UNVERIFIED. See `branch5c_contour_negative_recheck.json` and `branch5c_tab3_cadence_replay.json` under `results/2026-12-16/tab1_v2_live/`.

The preliminary Edge JSON contains zero scored cadence blocks. The subsequent three reports all contain eight scored blocks per session. `scripts/audit_edge_cadence.py` uses the same sample median, arithmetic mean and nearest-rank p95 as the browser report. The reports and `edge_cadence_audit.json` are in `results/2026-12-16/tab1_v2_live/`.

| Edge session | 34 ms setting median / mean / p95 (ms) | 55 ms setting median / mean / p95 (ms) | Host CPU mean by arm, 34 / 55 (%) |
|---|---:|---:|---:|
| 1 | 239.50 / 319.56 / 1036.90 | 100.60 / 167.36 / 484.70 | 30.58 / 56.00 |
| 2 | 57.70 / 60.33 / 94.30 | 68.10 / 71.52 / 126.10 | 74.28 / 79.37 |
| 3 | 58.40 / 68.11 / 132.20 | 59.85 / 65.66 / 119.30 | 82.84 / 76.38 |

Session 1 had capture/encode-stage p95 of 1009.30 / 445.30 ms and pose inference p95 of 33.93 / 55.20 ms. Capture/encode includes asynchronous browser scheduling. MediaPipe inference and paint wait alone do not explain the first session tail. Observed host load and pose acceptance differed by arm, so no stable causal cadence choice is established. Both arms fail the existing webcam latency gate in all three sessions.

The worker retest uses the same standing comparison and records per-frame JPEG path, canvas draw, bitmap creation, encoder time and total worker round trip. All three worker sessions negotiated 640 × 480 at 20 FPS. All 1,687 scored frames used the worker. Canvas draw p95 was at most 1.2 ms, bitmap p95 at most 0.3 ms, worker JPEG p95 17.2–21.8 ms and capture/encode p95 19.3–23.1 ms. The old main-thread sessions had capture/encode p95 21.1–1009.3 ms across their six arms. These are separate sessions with observed CPU imbalance. The worker avoided the previous extreme capture/encode tail in this retest; the between-build effect is not isolated.

| Worker Edge session | 34 ms setting median / mean / p95 (ms) | 55 ms setting median / mean / p95 (ms) | Host CPU mean by arm, 34 / 55 (%) |
|---|---:|---:|---:|
| 1 | 53.00 / 56.41 / 89.10 | 55.45 / 56.10 / 79.10 | 70.42 / 59.46 |
| 2 | 60.50 / 70.70 / 128.00 | 53.30 / 56.35 / 82.40 | 78.74 / 64.64 |
| 3 | 51.20 / 57.71 / 101.50 | 59.30 / 62.10 / 102.00 | 70.52 / 74.03 |

Every worker arm failed the existing webcam gate. In the slowest arm by end-to-end p95, the MediaPipe inference p95 was 72.85 ms and two-callback paint wait p95 was 31.4 ms. Retain the opt-in setting. Evidence: `results/2026-12-16/tab1_v2_live/edge_cadence_worker_audit.json` and three raw reports.

Live Edge Squats at nominal 55 ms counted 10/10 reps against the participant's confirmed count. The FSM labeled one correct and nine incorrect, with the depth checkpoint red on those nine. These are system labels without independent form ground truth. The rep export recorded the canvas fallback at every count event. Live rep counting for this fallback session is verified; worker-only and cross-cadence live rep parity remain UNVERIFIED. Evidence: `results/2026-12-16/tab1_v2_live/edge_squats_worker_live_55.json`.

Branch 5C adversarial audit: the balanced synthetic torso gave 0°, the continuous 5°/10°/15° slopes returned 5.1°/10.0°/14.9°, and 3°/5°/8° camera roll alone yielded 3.0°/4.8°/8.4°. Overlapping door, off-center hair and shirt-background overlap produced false 28.8°, up to 41.2°, and 11.0° respectively. An empty rectangular scene and all five wrong-pose frontal exercise frames were accepted. The synthetic blur geometry check crossed the webcam threshold (33.00 for 640×360 and 14.99 for 640×480 from a central crop). In the synthetic Tab 3 squat trace, both cadences counted one rep but 55 ms missed the short depth checkpoint detected at 34 ms. Artifacts: `results/2026-12-16/tab1_v2_live/branch5c_contour_adversarial.json` and `branch5c_pacing_fixture.json`. These checks do not verify clinical accuracy or actual Edge camera negotiation. The audited 55 ms configuration still needs three real Edge sessions.

Edge laptop follow-up retained MediaPipe Full VIDEO, one pose, three threads, a 640 px input edge and the same two-animation-frame outcome. The first real webcam snapshot (1,205 frames, captured mid-scan; the user later completed the posture flow) measured median/mean/p95 58.80/72.76/128.70 ms. The second real webcam run (1,310 Pass 1 frames and one gait scoring frame excluded) measured 66.40/74.81/126.60 ms. Quality-accepted p95 was 180.70 ms (418 frames) and 134.60 ms (650 frames), respectively. Inference p95 was 76.79/68.04 ms, preparation 1.77/1.84 ms, pose-wrapper remainder 1.48/1.63 ms and paint wait 31.70/32.00 ms. The inference medians in the slowest 5% of end-to-end frames were 115.15 and 87.33 ms. The prior 81.80 ms baseline came from a separate session, so this test does not isolate a causal effect of the rendering changes. The unchanged webcam gate fails on both follow-up runs. Raw reports are `edge_paint_repeat_1.json` and `edge_paint_repeat_2.json` in `results/2026-12-16/tab1_v2_live/`.

Rear-bend automatic rib-prominence or curvature measurement remains UNVERIFIED. The user confirmed no approved paired RGB and reference measurements are available. Existing local X-ray, gait and rehabilitation data cannot close that evidence gap.

The Phase 5 Tab 1 follow-up records per-stage timing, the slowest 5% of frames and stationary-warning counts, including when gait is skipped. The focused Phase 5 regression run passed 49 tests. An isolated operation benchmark on the laptop with 144 calls per implementation and generated 640×360 grayscale frames measured Laplacian variance plus luma at 11.99/22.17 ms median/p95 for the original path and 0.41/4.51 ms for the candidate. Chrome was open, so these numbers describe this operation under the observed load. End-to-end latency after this change remains UNVERIFIED.

The debug download regression verifies partial and completed reports, stationary counts, timing aggregation and omission of session credentials. A partial capture only measures the states reached.

Instrumented Chrome capture on port 8765 recorded 686 real webcam frames at step 1 and 1280×720 camera resolution. Capture-to-UI proxy median/mean/p95 was 74.80/79.50/125.80 ms. The pose stage p95 was 88.14 ms, versus 2.54 ms for rules and 1.50 ms for browser UI work. Inside the slowest 35 frames, pose processing had a 105.49 ms median. There were 552 frames with no detected person, so this sample primarily characterizes a missing-person scene. The full scan, stationary gait warning and skip/PDF remain unverified live. Evidence is saved under `results/2026-12-16/tab1_v2_live/`.

Two local replay repetitions used 175 identical input frames per configuration: 125 from a REHAB24-6 validation clip and 50 inserted no-person frames. MediaPipe Full VIDEO one-pose process-frame p95 was 120.29/108.83 ms with default CPU threads and 68.71/82.31 ms with three threads, with comparisons excluding the ten warmup frames. Pose presence, normalized xy and confidence matched exactly on this probe. These pose-stage results justify a candidate and do not establish the webcam-to-UI gate.

The three-thread Chrome scan completed all five steps on port 8765. Across 3,534 Pass 1 frames, the capture-to-UI proxy median/mean/p95 was 69.10/74.58/120.20 ms and the pose p95 was 66.73 ms. Server p95 was 69.41 ms. The 177 slowest frames had median pose time of 80.40 ms. The prior full run's proxy was 76.40/125.80 ms median/p95, from a separate session with no matched inputs. The unchanged latency gate remains FAIL. The new run completed as `CLASSIFIED` and recorded zero stationary warning frames. The standalone skip/PDF run remains outstanding.

The skipped-gait fixture PDF was checked with text extraction. It contains the skipped-gait label and the front, rear, side and bend measurements. Non-square mirror checks passed for overlay endpoints and a right-angle bend fixture. These checks establish rendering behavior on controlled inputs, with live stationary-and-skip evidence still outstanding.

The next complete Chrome run with the same three-thread candidate yielded 2,102 regular frames, with median/mean/p95 of 68.25/73.56/115.20 ms and pose p95 of 63.19 ms. It reached 120 accepted gait frames and returned `CLASSIFIED` with zero stationary-warning frames. User movement during that collection has not been confirmed. The webcam latency gate remains FAIL. The saved evidence is `chrome_full_three_threads_repeat.json`.

The next revision waits for explicit gait start before filling the buffer. Regression cases cover walking-like frames before start, stationary frames after start, a later walking clip and skip both before and after start.

Live Edge on port 8765 recorded 174 stationary-warning frames, reached the 120-frame buffer and returned `SKIPPED_SPACE`. Text extraction of the exported PDF confirmed the skipped-gait label and the four posture measurements. The 4,134 regular frames had capture-to-UI proxy median/mean/p95 of 53.75/57.28/81.80 ms, with pose p95 of 43.11 ms. Across separate sessions, timing depends on browser, scene and load. The locked webcam latency gate remains FAIL. The browser selected `vi-VN`. Evidence is saved as `edge_stationary_skip.json` and `edge_stationary_skip.pdf` under the local Tab 1 webcam results.

The Edge status identified Microsoft Hoài My Online and the operator confirmed hearing Vietnamese on the laptop. The Chrome trial used the beep fallback. Windows voice An was absent from the installed OneCore voice list at the last inspection.

A follow-up paired replay compared three and four CPU threads at the same Full VIDEO one-pose model and 640 px input size on two existing REHAB24-6 views. Across two repeats per view, pose-stage p95 ranged 21.34–28.99 ms with three threads and 21.32–33.29 ms with four. Three threads had lower p95 in three of four paired runs. Pose presence and emitted landmarks matched on all inputs. Keep three threads for Tab 1. The replay excludes the browser path and leaves the live latency result unchanged. Details are in `full_cpu_3_vs_4_replay.json`.

One real Chrome run at 1280×720 on port 8765 captured 1,253 non-scoring frames. Capture-to-UI proxy median/p95 was 76.4/125.8 ms and server median/p95 was 38.82/82.255 ms. The gait scoring frame took 433.8 ms through the UI proxy. Four stable holds and five evidence cards were observed. The latency gate did not pass on this run. See the local report in results/2026-12-16/tab1_v2_live/.


Guided Scan v2 local verification: 54 pytest passes and two Torch-dependent skips; Node syntax and the skipped-gait UI fixture passed. Gait checks use a 120-frame window, ankle-gap phases sustained for three frames, at least two left/right transitions, knee excursion on both sides and pelvis displacement or torso scale change. IQR cutoffs are 0.035 for torso ratios and 8° for angles. These engineering rules have synthetic regression coverage; participant-level repeatability, live gait false acceptance/rejection, and webcam-to-UI latency are UNVERIFIED.

Phase 5 webcam thresholds are provisional engineering rules: visible head and eight core joints at confidence ≥0.50, x margin 3%, y bounds 6–95%, ≥36% vertical span and horizontal center in 35–65%. The hold requires 3 s with max landmark drift 0.08 torso lengths and resets on gaps over 0.50 s or failed framing/pose. The original bend acceptance was 70–110° of projected shoulder–hip–knee angle. Cooldown is 1.75 s. Webcam gait scoring takes 120 consecutive accepted frames. Softmax calibration, true-webcam measurement accuracy and runtime for this revision are UNVERIFIED.

Local verification on 2026-12-16 returned 46 pytest passes and two Torch-dependent skips across QualityGate, Tab 1 rules/ONNX, Web API and Advisor. The synthetic WebSocket scenario checked frame completion events, bad-frame gait reset and one inference at 120 accepted frames. Node syntax and mocked browser voice/canvas checks passed.

The hardware diagnostic reports median and nearest-rank p95 for the capture-to-paint proxy and server processing. The proxy includes browser capture/encoding, local WebSocket transport, inference, UI update and browser scheduling. Sensor exposure and display scanout are outside that interval. The final gait scoring frame is reported separately.

For the side bend (Step 4 in v2), the visible-side chain replaces the eight-joint visibility requirement. A regression fixture completes the hold with the far side missing and rejects the pose when the selected ankle is below confidence. Chrome was observed at Step 3 on port 8000. No completed Chrome or Edge report was available for hardware latency or the four-image comparison.

FT-1 full-cohort refit completed on Kaggle (seeds 42/123/777, 12 epochs, batch 512, 10 participants, 130 views, 15 erroneous reps masked; 5,952 steps and 3,042,756 samples per fit). Seed 42 ONNX parity passed at `2.2888e-5°`. Laptop thread comparison passed all 3 × 300-frame repeats for 1/2/4 ORT threads; selected one thread with calibrator p95 `0.682/0.538/0.472 ms` and COCO17→FSM p95 `0.841/0.598/0.549 ms`. Safety boundaries passed. No outer labels/scores were accessed. Phase 4 FT-1 acceptance is CLOSED; one-shot Cross-View evidence reuses rep-views and the c17→c18 paired CI includes zero. Phase 5 still owns webcam→UI and default integration. [Refit and audit evidence](../results/2026-12-14/ft1_aspect_inner/deployment_refit/README.md)

One FT-1 outer replay yielded checkpoint fallback all/clean Macro-F1 0.5495/0.5488 (c17-to-c18), 0.5331/0.5321 (c18-to-c17), pooled 0.5440/0.5432. The reused outer rep-views do not constitute an independent cohort. [FT-1 outer results](../results/2026-12-14/ft1_aspect_inner/outer_checkpoint_fallback/README.md)

FT-1 outer preflight verified 60 original grouped folds and 2,144 rep-view identities without scoring. A matching fit is needed for every source camera, held subject and seed before comparing pixel-only, integrated MLP and checkpoint fallback. [FT-1 outer protocol](../results/2026-12-14/ft1_aspect_inner/outer_checkpoint_fallback/README.md)

The integrated FT-1 checkpoint path matched 6,432 all and 6,342 clean inner labels. Maximum output parity was 3.4332e-5 degrees. Three CPU frame p95 measurements were 1.081, 1.033 and 1.131 ms, including rep finalization on boundary frames. [FT-1 runtime verification](../results/2026-12-14/ft1_aspect_inner/README.md#ft-1--runtime-onnx-và-ba-checkpoint-fsm)

FT-1 fixed checkpoint fallback scored inner all/clean Macro-F1 0.5440/0.5432 versus pixel-only 0.5269/0.5259, beating both metrics in 10 of 10 overlapping validation subsets. Clean gain over pixel-only was 0.0173 with paired participant CI [0.0052, 0.0280]. [FT-1 checkpoint replay](../results/2026-12-14/ft1_aspect_inner/README.md#ft-1--dùng-góc-pixel-ở-ba-checkpoint-cố-định)

Integrated FT-1 underperformed raw clean in inner subset 2 and trailed parent by 0.00030 in subset 3. It beat pixel-only on both all and clean in six of ten overlapping subsets. Decision: do not lock the integrated candidate for outer scoring. [Integrated inner rep audit](../results/2026-12-14/ft1_aspect_inner/README.md#audit-thất-bại-ở-inner-2-và-3)

Integrated FT-1 inner all/clean Macro-F1 was 0.5317/0.5316 versus ratio-only 0.5269/0.5259. Clean delta over ratio-only was 0.0057 with paired participant CI [-0.0155, 0.0250]. Both directions improved in aggregate; eight of ten inner subsets beat raw and parent. [Integrated FT-1 verification](../results/2026-12-14/ft1_aspect_inner/README.md)

The FT-1 input shift was 7.38 degrees c17 and 9.46 degrees c18 mean absolute. Historical integrated ONNX diagnostic p95 was 1.281, 1.758 and 10.832 ms on the laptop. Matched inner candidate F1 and export parity remain UNVERIFIED. [Integrated FT-1](../results/2026-12-14/ft1_aspect_inner/README.md)

One FT-1 outer-fold replay of the reused benchmark yielded clean Macro-F1 0.5349 for c17-to-c18 and 0.5142 for c18-to-c17. Raw was 0.5198/0.4654 and archived parent was 0.5025/0.4592. The paired subject CI for c17-to-c18 includes zero. Phase 4 stays OPEN. [FT-1 one-shot verification](../results/2026-12-14/ft1_aspect_ratio/outer_once/README.md)

Inner subsets 3 and 6 underperformed both archived controls. In c17-to-c18, three Arm Abduction false positives explain the exercise loss in subset 3; the exercise improved in subset 6. Eleven shared Leg Lunge false negatives contributed to both subset losses. [FT-1 inner follow-up](../results/2026-12-14/ft1_aspect_ratio/README.md#truy-nguyên-tập-inner-3-và-6)

FT-1 dimension-aware pooled Macro-F1 was 0.5269/0.5259 all/clean versus raw 0.4973/0.4983 and parent 0.4909/0.4911. Clean scores were 0.5349 for c17-to-c18 and 0.5142 for c18-to-c17. Eight of ten inner subsets beat both controls. [FT-1 geometry replay](../results/2026-12-14/ft1_aspect_ratio/README.md)

FT-1 traced 373 c17-to-c18 inner reps. Replacing only Squats trunk angles with Oracle-2D corrected 22 and harmed 6 clean rep decisions. Arm Abduction shoulder replacement corrected 34 and harmed 35. The dimension-aware candidate remains UNVERIFIED. [FT-1 rep audit and proposed protocol](../results/2026-12-14/ft1_rep_balance/README.md)

FT-1 verified 2,144 matched inner rep-views. At c17-to-c18 all/clean Macro-F1 was 0.5169/0.5198 Gate B and 0.5539/0.5569 Oracle-2D; clean MoCap was 0.6806. Outer test was not scored. [FT-1 Oracle checkpoint audit](../results/2026-12-14/ft1_rep_balance/oracle_checkpoint_readout.md)

Rep-balance underperformed raw in eight inner subsets and the parent in another subset that beat raw. The paired Oracle diagnostic is recorded above; outer test remains closed. [FT-1 rep-balance error audit](../results/2026-12-14/ft1_rep_balance/README.md)

Rep-balance pooled all/clean Macro-F1 is 0.4916/0.4916 versus raw 0.4973/0.4983 and parent 0.4909/0.4911. At c17-to-c18 clean F1 was 0.5079 versus 0.5198 raw and 0.5096 parent. Only 1/10 inner subsets passed the locked criterion. Outer test was not scored. [FT-1 rep-balance validation](../results/2026-12-14/ft1_rep_balance/README.md)

FT-1 margin guard corrected 31 and introduced 48 errors across 79 c17-to-c18 clean changed rep-seed-subset occurrences. The measured rep-balanced result is reported above. [FT-1 margin failure audit](../results/2026-12-14/ft1_limb_event/README.md)

FT-1 margin guard achieved pooled all/clean Macro-F1 0.4902/0.4913 versus raw 0.4911/0.4924 on the same cross-fitted inner occurrences. No subset passed the original locked criterion. Outer test was not scored. [FT-1 margin results](../results/2026-12-14/ft1_limb_event/README.md)

FT-1 limb-event rep-level failures were audited on paired archives. The raw-margin guard is evaluated above and outer test is closed. [FT-1 limb-event rep audit](../results/2026-12-14/ft1_limb_event/README.md)

FT-1 limb-event weighting yielded pooled all/clean Macro-F1 0.4948/0.4948 vs raw 0.4973/0.4983. At c17-to-c18 clean F1 was 0.5148 vs 0.5198 raw. The locked selection criterion held for 3/10 inner subsets. Outer test was not scored. [FT-1 limb-event validation](../results/2026-12-14/ft1_limb_event/README.md)

The measured limb-event reweighting result is recorded above. The one-way diagnostic reuses archived labels only. [FT-1 polarity audit](../results/2026-12-14/ft1_source_offset/README.md)

On matched cross-fitted inner occurrences, one-way routing measured pooled all/clean Macro-F1 0.4916/0.4921 versus raw 0.4911/0.4924. It passed the original comparison in 1/10 subsets and beat all four controls in none. Outer test was not scored. [FT-1 one-way results](../results/2026-12-14/ft1_source_offset/README.md)

FT-1 source-offset failures were audited using matched archived rep labels. The zero-GPU one-way result is recorded above; no outer replay. [FT-1 rep audit](../results/2026-12-14/ft1_source_offset/README.md)

FT-1 source-offset clean Macro-F1 is 0.5106 at c17-to-c18 vs 0.5057 yaw-only and 0.5198 raw. Pooled clean F1 is 0.4911 vs 0.4983 raw. No inner subset passed the locked criterion and outer test was not scored. [FT-1 source-offset results](../results/2026-12-14/ft1_source_offset/README.md)

FT-1 routing failure audit traces 6 push-up false positives removed and 6 squat true positives lost in c17-to-c18, counted as rep-seed-subset occurrences. Source-offset augmentation was evaluated above. [FT-1 failure analysis](../results/2026-12-14/ft1_multiview/README.md)

On the same overlapping cross-fitted inner rows, all/clean Macro-F1 was 0.4925/0.4934 routed vs 0.4911/0.4924 raw and 0.4836/0.4839 parent. c17-to-c18 clean F1 remained below raw. Outer test was not scored. [FT-1 cross-fit results](../results/2026-12-14/ft1_multiview/README.md)

The archived c17-to-c18 diagnostic attributes drops by exercise and paired rep-seed flips. Routing was evaluated above; no outer evaluation. [FT-1 rep audit](../results/2026-12-14/ft1_multiview/README.md)

FT-1 multi-view completed 18 private T4 fits. Verified pooled all/clean Macro-F1 was 0.5006/0.5007 versus 0.4973/0.4983 raw and 0.4909/0.4911 matched parent. c17→c18 remained below raw. The locked inner criterion held for 5/10 subsets; outer test was not scored. [FT-1 multi-view results](../results/2026-12-14/ft1_multiview/README.md)

FT-1 proposes one fixed multi-view augmentation run, capped at 18 new inner fits, with archived source-only fits as matched controls. Measured results are recorded above. The outer test remains closed. [FT-1 analysis and protocol](../results/2026-12-14/lunge_inner/README.md)

FT-1 verified 18 grouped inner fits and 6,432 predictions. Pooled all/clean Macro-F1 was 0.4973/0.4983 raw, 0.4909/0.4911 parent and 0.4932/0.4933 raw knee. Only 1/10 outer-fold validation subsets met the locked selection rule. Outer test remains closed. [FT-1 validation](../results/2026-12-14/lunge_inner/README.md)

The archived Leg Lunge knee-extension failure audit is complete. A grouped inner-validation protocol excludes every outer test subject from both inner fit and selection. The measured inner-validation performance is recorded above; the outer test was not rescored. [Leg Lunge audit](../results/2026-12-13/nb4_13_12/rep_flip_audit/README.md#leg-lunge--duỗi-gối-c17c18)

### Baseline v1 Freeze & Finetune v2 Backlog (2026-12-14)
Phases 0–4 are frozen as **Baseline v1** to unblock end-to-end Web App verification in Phase 5 (`Web App First`). Scientific status stays strictly honest: Phase 2 (`Gate A` `ST-GCN-lite`) and Phase 3 (`Gate C` `HRNet-W18 FP32`) are `PASS`, whereas **Phase 4 Cross-View remains `OPEN`** (`raw_trunk + α=0.50` `0.4886` vs raw `0.4983`, never mislabeled as `PASS`). After Phase 5 Web App runs live on real hardware, optimization resumes via **Finetune v2 Backlog**: **`FT-1`** Tab 3 Cross-View (`3d_joints` synthetic multi-view augmentation + `exercise_fsm` threshold audit vs 3D MoCap `0.681` ceiling); **`FT-2`** Tab 1 volunteer `PAV` drift, lighting/angle reliability map & `SEM`/`MDC95`; **`FT-3`** Tab 2 HTTP upload `p95 <= 1,000 ms` E2E audit + INT8 latency/accuracy appendix; **`FT-4`** Final Cloud Docker + PostgreSQL deploy.

The fixed raw-trunk replay measured pooled Cross-View Macro-F1 all/clean 0.4881/0.4886 vs raw 0.4973/0.4983. LOSO all/clean reached 0.5110/0.5115. The screen retained the original split and 15-rep mask. [Raw-trunk audit](../results/2026-12-13/nb4_13_12/raw_trunk_acceptance.md)

NB4 diagnostic replay audited the 90 archived folds at the three previously measured alpha values. The next candidate is fixed before replay. Its score is recorded above as post-result benchmark reuse. [Rep flip audit](../results/2026-12-13/nb4_13_12/rep_flip_audit/README.md)

NB4 13-12-nb4 at a054ffd completed 90 fits and retained 90 paired checkpoints and residual archives. Cross-View all-rep Macro-F1 for α=0/0.50/1 is 0.4973/0.4785/0.4635. Clean Macro-F1 is 0.4983/0.4794/0.4643. The α=0.50 pooled clean change is −0.0189 (paired participant bootstrap 95% CI [−0.03875, −0.00046]). The 15-rep mask and frozen split were verified against local source annotations. Results use a reused benchmark. [NB4 audit](../results/2026-12-13/nb4_13_12/README.md)

NB4 fixed-residual follow-up uses 12 epochs, batch 512, seeds 42/123/777, 30 LOSO and 60 direction-specific Cross-View fits. Report all/clean Macro-F1, MAE/RMSE, seed SD and paired participant bootstrap 95% CI by exercise and direction. Alpha=0.50 is the single candidate; 0.00 and 1.00 are references. The benchmark is reused and the 15-rep mask is frozen. The measured study result is recorded above.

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

NB3 paired protocol uses the frozen 384 development / 97 holdout split, five patient-grouped folds, seeds 42/123/777, 30 epochs and common target batch 8 for HRNet-W18 and official RTMPose-s/m. Report fold results and sample SD across seed means. Choose each refit seed on CV Cobb MAE before evaluating the 97 images. YOLO11n-Pose remains the fold-0, three-seed reference. Existing Gate C metrics, switching margins and laptop latency budget apply. [Local evidence](../results/2026-12-12/phase3_local/README.md)

The integrated NB3 CPU probe passed loss, backward and decoded ONNX parity for HRNet-W18 and official RTMPose-s/m. Maximum PyTorch/ONNX differences were 3.76e-5, 9.69e-8 and 8.20e-8 respectively. GPU training and trained laptop results remain UNVERIFIED. [Smoke evidence](../results/2026-12-12/phase3_local/nb3_integrated_preflight.json)

Phase 3 local check (2026-12-12): Tab 2 excludes geometrically invalid vertebrae from coverage and Cobb computation. The duplicate 68-landmark fixture returns CHEST_INCOMPLETE, empty Cobb values and forward_to_tab3=false. The archived NB3 HRNet-W18 replay on 12 development images (24 runs, four CPU threads) measured 506.62 ms median and 726.94 ms p95 from file to response. Gate C stays OPEN with PARTIAL_EXPORTED, pending a trained official comparison and laptop latency acceptance. Official MMPose v1.3.2 RTMPose-s/m configs adapted to 68 landmarks passed CPU forward/backward and ONNX decoded parity on one development image with random weights (coordinate error 0; max score error 5.15e-5 / 3.62e-5). Trained accuracy, export parity and end-to-end latency of the official comparators remain UNVERIFIED. [Local evidence](../results/2026-12-12/phase3_local/README.md)

### Phase 2 bounded Tab 1 confirmation (2026-12-12)

The locked 3-thread FFmpeg / 2-thread MediaPipe Full profile passed 18/18 file-ready runs across three laptop sessions, including controlled CPU load. Median 2.59 s, p95 2.67 s, max 2.74 s. All 60 frame indices, timestamps and stock 6 Hz responses matched. The targeted latency hold is cleared. Gate C criteria remain in force. [Evidence](../results/2026-12-12/tab1_bounded_confirmation/README.md)

### Pre-Phase 3 cross-tab review (2026-12-12)

On the same 10 s fixture and opt-in profile, Tab 1 passed 7/9 new laptop replays across two sessions, with exact stock 6 Hz outputs throughout. NB3 file-to-result measured 480.86 ms median and 675.09 ms p95 on development images. The Tab 3 offline calibrator stage measured 0.31 ms median and 0.88 ms p95. These are replay measurements. The existing acceptance thresholds still apply. [Measurements](../results/2026-12-12/pre_phase3_review/README.md)

### Phase 2 MediaPipe Full two-pose CPU work (2026-12-12)

With the locked 1080p extra-person clip, the two-thread MediaPipe and two-thread FFmpeg profile delivered 30/30 ready-file responses under 3 s, including six with a controlled background CPU worker. Median 2.66 s, p95 2.75 s, max 2.89 s. All 30 responses matched stock 6 Hz exactly. The fixed 60 samples and two-pose graph stay in place. Compared with dense inference, the selected decision matched and the largest probability delta was 0.1653. Equivalence on labeled gait RGB is UNVERIFIED. [Laptop results](../results/2026-12-12/mediapipe_two_pose/README.md)

### Phase 2 two-person upload repeat (2026-12-12)

At 6 Hz on the unchanged 1080p extra-person clip, the independent physical-core split with fresh MediaPipe graph measured 2.58–3.19 s and passed 9/12 against the existing strict 3 s limit. In the three slow runs, pose processing alone took 2.81–2.84 s and decoder wait was about 4 ms per run. 43/43 proposed scheduling runs reproduced the same exact 6 Hz output. The largest probability delta against full-frame inference was 0.1653 with the same decision. No scheduling configuration was promoted. [Laptop results](../results/2026-12-12/latency_two_pose/README.md)

### Phase 1–2 latency root-cause and 6 Hz follow-up (2026-12-12)

The first instrumented Windows replay scored 1,800 frames. The 73 extractor calls at or above 45 ms had a median wall time of 59.17 ms with an estimated median 87.5% of machine CPU capacity occupied by other processes in the sampled windows. Faster calls measured 24.38 ms and 25.0% respectively. The median process CPU increment was 31.25 ms in both subsets at the timer's granularity. These observations implicate system CPU contention in the repeat. They do not recover scheduler events from the historical run. Preserve the original thresholds.

AboveNormal was verified for 20/20 replay runs, including eight with controlled CPU load. The overall worst p95 was 39.68 ms. Tab 1 exact 6 Hz sampling preserved the screening decision in 76/76 comparisons on four technical exercise fixtures. Full, two-pose clips still exceeded 3 s after trying prefetch depth, decoder threads, parallel startup and split-process scheduling. The sampled route remains experimental, and Phase 3 remains on hold. [Paired results](../results/2026-12-12/latency_root_cause/README.md)

### Phase 1–2 laptop latency follow-up (2026-12-12)

Report Gate B stress latency separately for resize-to-pose and compressed-file-to-pose, per scene and repetition. Tab 1 measures fresh decoder and pose-stack setup and scoring from the ready file with ONNX preloaded. Compare upload sampling on frozen validation keypoints and report the independent exercise-file replay. Preserve the fixed sequence split, original Gate A/B criteria and abstention thresholds. [Laptop follow-up](../results/2026-12-12/latency_followup/README.md)

Full Pass 1 worst p95 was 60.00 ms from decoded input. For existing files, 4 Hz with two decoder threads and one-sample prefetch measured 1.09–2.13 s on 5 s clips (8/8 within budget) and 2.06–3.12 s on 10 s clips (7/8 within budget). A separate 10 s run with three decoder threads passed 3/8 at 5 Hz and 1/8 at 6 Hz. On frozen validation keypoints, 6 Hz retained all 149 dense screening decisions while 4 Hz changed six. Real gait-video equivalence and webcam-to-UI remain UNVERIFIED.

### Phase 0–2 stress and post-capture checks (2026-12-12)

On a fresh four-slice replay, Full, Lite and Full two-pose each detected 600/600 scored frames and aligned with 40/40 sparse reference torso centres within half a torso length. This measures centre alignment. Full still exceeded 45 ms p95 on some stress slices, including a predecoded repeat. Queue-of-one playback could drop frames while still missing the p95 target. For the archived NB2 export, file-ready Pass 2 took 5.69–14.33 seconds on four conditions, while already-extracted pose replay gave the same classifier output at 5.06–7.64 ms median. Preserve the archived Gate A/B decisions and record the stress failures as blockers to new Phase 3 work. [Readiness evidence](../results/2026-12-12/phase0_2_readiness/README.md)

The private T4 follow-up verified 12 arm/seed checkpoints. The validation-selected clean plus balanced-sampling ST-GCN-lite arm scored 0.5093 ± 0.1063 sample SD on the reused sequence test, with descriptive sequence-bootstrap CI [0.4838, 0.5314]. This is an evaluated research candidate. The archived NB2 artifact remains the project reference while latency blockers are open. [T4 audit](../results/2026-12-12/phase0_2_readiness/t4_candidate_audit.json)

### Archived-output runtime verification (2026-12-12)

Three NB3 development images give worst-case decoded PyTorch/ONNX parity `2.22e-5`. Latest NB3 file replay measures 452.63 ms median / 663.02 ms p95 per image at four CPU threads. Gate C remains open. Tab 1 and Tab 3 video replay measure 27.58 / 36.64 and 29.16 / 37.38 ms/frame respectively (median/p95; file decoding included). These results are offline Python evidence. Webcam or WebSocket end-to-end throughput, Tab 1 webcam accuracy and Tab 3 held-out effects by camera direction remain UNVERIFIED. [Stage timings and artifact hashes](../results/2026-12-12/pipeline_verification/README.md)

### Reviewer follow-up (2026-12-12)

Report the observed class-prior shift without attributing its isolated effect before a matched experiment. The 2×2 follow-up holds architecture, split, sample budget and three seeds fixed. Only the configuration selected on validation is scored on the reused test benchmark. Report per-class sensitivity and specificity and illustrative PPV at 1%, 3% and 5% prevalence scenarios, with seed SD and separate sequence-bootstrap CI. The eight-epoch diagnostics remain outside the Gate A table. For Tab 3, use held-out calibrated evidence by exercise and direction before choosing a demo exercise. Current NB3 artifact was audited as `PARTIAL_EXPORTED`, no Gate C winner. [Local evidence](../results/2026-12-12/research_review.md)

### Three-seed diagnosis on the frozen split (2026-12-12)

The eight-epoch diagnostic recorded ST-GCN-lite 0.3134 ± 0.1144 SD (sequence CI 95% [0.2969, 0.3326]) and compact DRF 0.2169 ± 0.0656 (CI [0.2045, 0.2287]). In the hypothetical cluster sensitivity analysis, ST-GCN-lite scored 0.4106 ± 0.0210 over 1,493 pooled out-of-fold sequences (cluster CI [0.3809, 0.4411]). On the same 749 IDs, change was +0.0458 (paired cluster CI [0.0101, 0.0780]), with different training sizes and composition. Every validation-locked risk–coverage setting had lower mean Macro-F1 than the diagnostic full-coverage reference. The archived 30-epoch Gate A result and threshold are recorded below. For Tab 3, Cross-View F1 fell despite LOSO MAE improvement. Raw participant bootstrap is available. Paired calibrated CIs and per-stratum effects require three-seed held-out predictions. [Local evidence and recall by class](../results/2026-12-12/research_review.md)

### Phase 3 local acceptance evidence (2026-12-12)

Local audit, Tab 2 rules and ONNX regressions passed 25/25 in the PyTorch/ONNX environment. The base environment passed 19 with six dependency-related skips.

NB3 `phanphat/11-12-nb3` completed after the historical recovery check. The current artifact is `PARTIAL_EXPORTED` and deployment acceptance remains open.

The archived HRNet recovery export was profiled in ONNX Runtime 1.32.0 CPU, batch 1, four ORT threads and four OpenCV threads. Twelve AASCE development images outside the frozen holdout yielded 24 timed runs after three warmups. Diagnostic timings in ms/image (median / p95): border redaction 7.53 / 14.81, image quality 46.79 / 71.43, CLAHE and resize 15.48 / 19.27, ONNX 411.26 / 509.88, decode 0.11 / 0.17, film scope and Cobb 3.41 / 7.38, total 483.97 / 648.54. Inference was forced for profiling even on two quality-rejected calls. Disk and web were outside the timed scope. The recovered model exceeds the 35 ms budget in ONNX alone. This is a diagnostic reference for the older checkpoint. The synthetic border-redaction test and the whole-image laptop profile use different inputs.

Current Ablation 2 compares clean, simulated recapture and the same simulated recapture plus CLAHE using a single checkpoint trained with phone augmentation. The paired recapture comparison estimates the inference-time CLAHE effect in this technical simulation. The benefit of training with augmentation remains UNVERIFIED until a matched clean-training arm runs with the same split, architecture, seeds and evaluation inputs.

## Verified run status (2026-12-12)

**Phase 2 / Gate A: PASS for the frozen sequence benchmark and laptop Pass 2 scoring.** Kaggle NB2 `phanphat/11-12-nb2` at `4000ddc` selected ST-GCN-lite on internal validation. Test Macro-F1 was 0.4759 ± 0.0774 sample SD across three seeds on the 595 fit / 149 validation / 749 test split, above the 0.239155 acceptance floor, with positive recall for every class in every seed. Trained ONNX parity max absolute error was 3.815e-6. Local ORT 1.32.0 on the four-logical-core laptop measured 1.45 ms median, 3.42 ms p95 and 22.81 ms max per clip from stored keypoints to screening result (30 validation clips, 10 per class, 90 timed calls, 10 warmups, 4 ORT threads). Offline file replay now measures pose extraction. Live capture and web timing are Phase 5 measurements. Participant independence remains UNVERIFIED.

**Phase 3 / Gate C: open.** Kaggle reported `COMPLETE` for `phanphat/11-12-nb3` on 2026-12-12. The local audit verified a `PARTIAL_EXPORTED` HRNet artifact with decoded parity passing. The two custom SimCC implementations leave the official architecture comparison incomplete. The trained HRNet exceeds the laptop latency budget.

**Phase 4 / Tab 3: GPU evidence collected, Cross-View unresolved.** NB1 `phanphat/notebook4dca1eb60d` has 130 validly structured cache files across 65 recordings and two views, with 372,769 valid of 372,980 decoded frames and zero empty views or nonfinite values. NB4 `phanphat/11-12-nb4` at `667ff40` exported Residual MLP (logged parity 3.815e-5, finite local ORT output). On Gate B inputs, LOSO MAE improved 18.14° → 9.30°, while Cross-View MAE was 18.14° → 18.19° and all-rep Macro-F1 fell 0.4973 → 0.4635. Calibrated effects by held-out camera direction remain UNVERIFIED. Real-laptop offline replay measured the calibrator stage at 0.29 ms median and 0.37 ms p95 per frame.

### Latest verified benchmark evidence

| NB2 candidate | Validation Macro-F1 mean | Test Macro-F1 mean ± sample SD |
| :--- | ---: | ---: |
| DRF | 0.4801 | 0.3827 ± 0.0937 |
| CTR-GCN-lite | 0.5127 | 0.4378 ± 0.0671 |
| ST-GCN-lite | 0.5638 | 0.4759 ± 0.0774 |

ST-GCN-lite Ablation 1 test Macro-F1 means (augmented train / clean train): clean 0.4759 / 0.5097, 10% dropout 0.4887 / 0.1766, 30% dropout 0.4539 / 0.1749, simulated extractor shift 0.4704 / 0.1749. The exported seed 43 has seven offline confidence-ranked Risk–Coverage points. At actual coverage 0.4993 / 1.0000 its Macro-F1 is 0.4696 / 0.5057. This curve uses a single seed and confidence ranking. Fixed runtime confidence/entropy settings and full-pipeline Risk–Coverage AUC remain UNVERIFIED. The three-seed CI applies to optimization variability on the fixed split.

| NB4 Residual MLP | Protocol | MAE raw → calibrated | RMSE raw → calibrated | All-rep Macro-F1 | Clean-rep Macro-F1 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Gate B | LOSO | 18.141° → 9.302° | 25.771° → 14.194° | 0.4973 → 0.5645 | 0.4983 → 0.5654 |
| Gate B | Cross-View LOSO | 18.141° → 18.189° | 25.771° → 25.305° | 0.4973 → 0.4635 | 0.4983 → 0.4643 |
| Oracle-2D | LOSO | 11.513° → 6.975° | 19.557° → 11.286° | 0.5359 → 0.6035 | 0.5384 → 0.6064 |
| Oracle-2D | Cross-View LOSO | 11.513° → 10.432° | 19.557° → 16.569° | 0.5359 → 0.5585 | 0.5384 → 0.5601 |

NB4 report aggregates per-seed metrics across folds. The reported CI summarizes seed variation. Paired subject-clustered CI and per-direction/per-exercise metrics are UNVERIFIED because the downloaded artifacts omit fold predictions. Keep the 10 LOSO folds, 20 subject-disjoint Cross-View folds and 15 erroneous MoCap repetitions masked when regenerating them.

Audit files are stored locally under `results/2026-12-12/`: `audit_summary.json`, each notebook's `download_manifest.json`, and NB2's `laptop_pass2_benchmark.json`. The primary NB2/NB4 ONNX and JSON match their packaged versions. Both models ran with finite outputs in local ORT. Kaggle logs report numerical parity. The outputs contain ONNX weights and no resume checkpoints for NB2/NB4.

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


## 1. Verified Experimental Splits & Unverified Audit Constraints

| Subsystem | Dataset | Official / Verified Evaluation Protocol | `UNVERIFIED` / Strict Rules |
| :--- | :--- | :--- | :--- |
| **Tab 1 — Gait Screening** | `Scoliosis1K-Pose` (`1,493` sequences: `493` Pos / `200` Neu / `800` Neg on disk; `1,050` reported subjects: `176` Pos / `82` Neu / `792` Neg) | Official OpenGait `splits/Scoliosis1K_118.json` (`744` train = `74+74+596` exact `1:1:8`, `749` test = `419/126/204`, `0` overlap; differing from paper's `745`/`748` description; discrepancy cause `UNVERIFIED`). Shared torso-centered `[0, 1]` normalization bridges raw `ViTPose` pixels vs webcam `Gate B`; `COCO-17` retains `left_ear`/`right_ear` for Step 2 `CVA`. | `UNVERIFIED`: whether `744/749` split is strictly subject-disjoint (any custom split cannot claim MICCAI comparability). |
| **Tab 2 — Spinal X-Ray Cobb** | `AASCE 2019` (`481` real clinical `EOS` scans across `248` patients verified locally; `128`-val `Forbidden` on Grand Challenge, SpineWeb `NXDOMAIN`) | **Locked Primary Protocol:** Internal frozen patient-grouped `splits/aasce_group_splits.json` (`384` `5-Fold` / `97` untouched real holdout, `0` patient overlap, non-comparable to `128`-val benchmarks); `128` evaluated separately only if granted. Landmark `63` (`1.0245`) retains scan & clamps `[0, 1]`; `CSVL` anchors at **`L5` midpoint (`[64..67]`, no `S1`)**; `Zenodo 4413665` (`481/481` XML) NOT mixed into training loss until licensed. **Optional Secondary Pretraining (`Ablation 2B`):** `Spinal-AI2024` (`20,000` synthetic/self-generated AP scans, `arXiv:2411.12604`) evaluated strictly for synthetic pretraining vs `AASCE`-only on the real `97` holdout. | `UNVERIFIED`: `AASCE` official license, `Zenodo 10.5281/zenodo.4413665` license (`None` / unspecified on Zenodo API), `Spinal-AI2024` license & transfer gain (`Ablation 2B`); `98` test set has no public labels. |
| **Tab 3 — Cross-View Angle Calibration** | `REHAB24-6` (`65` videos, `10` subjects, `1,072` reps, `6` exercises, `2` RGB views + `3D MoCap`) | Indexed `30fps` alignment verified (`65/65` recording IDs aligned with documented tail clipping, timestamp-level synchronization UNVERIFIED; `130` MP4s = `373,066` frames; `Camera17` `1920×1080`, `Camera18-transposed` upright `1080×1920`; `Ex1..6` verified as `Arm Abduction`, `Arm V-W`, `Elevated Push-ups`, `Leg Abduction`, `Leg Lunge`, `Squats`). **Leave-One-Subject-Out (LOSO)** & **Cross-View** (`c17 <-> c18`) with `95% CI`, masking all **`15` full `mocap_erroneous=1` reps** (`11` Ex3, `4` Ex6 in `PM_113`/`PM_121`) via `loss_weight=0` (`1,057` clean reps) while reporting rep-correctness `F1`. Baseline `Oracle-2D` raw vs `3D`: `11.1910° MAE / 19.2378° RMSE` (`126,808` clean frames). | Predicts **9 2D-observable angles only** (`no axial rotation`, causal `no Transformer` `W=21`). Downloaded Gate-B cache extraction VERIFIED (`372,980` decoded frames; documented tail clipping); NB4 GPU metrics are measured, with Cross-View acceptance unresolved. |
| **Core CPU & Volunteer Study** | Local Cohort (`20–30` Vietnamese volunteers, anonymized faces, `Informed Consent`, no X-rays) | Pass 1 **median `< 35 ms/frame` AND mean `< 35 ms/frame` (`p95 < 45 ms/frame`)** end-to-end on real 4-core office laptop CPU, `PAV` extractor drift (`Gate B`), One-Euro RMS jitter reduction, and rep consistency. | Server-side FastAPI+MediaPipe+3-ONNX Peak Working Set measured (`410.680 MB`, `webapp_memory_probe.json`); live webcam E2E missed `35/45 ms` (`Branch 5C OPEN`, tuning halted); browser soak RAM and `20–30` volunteer `PAV` / repeatability remain `UNVERIFIED`. |

---

## 2. Quantitative Decision Gates (Execution Order: `Phase 1 → Phase 2 → Phase 3 → Phase 5`)

| Gate (Phase) | Candidates Compared | Required Decision Criterion & Winner Switch Rule | Current Status & Verified Evidence |
| :--- | :--- | :--- | :--- |
| **Gate B (`Phase 1` — Pose Core)** | **`MediaPipe`** (`Tasks 1.3.0`) vs **`RTMPose-t/s`** | (i) Pass 1 **median & mean `< 35 ms/frame` (`p95 < 45 ms`)**, `detection >= 95%` across `c17`, `c18`, `lights_on=0`, and `extra_person=3` distractor frames; (ii) lower One-Euro RMS jitter & Phase 5 `PAV` volunteer drift; (iii) smallest `Macro-F1` drop tested once Phase 2 `Gate A` trains. | **`LOCKED` (Winner: `MediaPipe full_max640_p1` — Measured Head-to-Head; `splits/gate_b_comparison.json`):** Across 4 `REHAB24-6` slices (`max_side=640`, `65` frames drop `5` warmup, peak RSS `678.54 MB`): **`MediaPipe full_p1`** passed all criteria with lowest jitter (**`20.716 ms` mean [`48.271 FPS`], `20.032 ms` med, `28.347 ms` p95, `1.0` det, RMS jitter `0.001796 -> 0.000705`, `rubric_pass=true`**); `lite_p1` also passed (`16.720 ms` / `59.809 FPS`); `full_p2` (`32.995 ms` / `30.307 FPS`) handles Pass 2 `extra_person=3`. **`RTMPose-t/s + YOLOX-tiny` (Apache-2.0 ONNX)** failed Pass 1: `K=1` (`80.050 ms` `-t` / `80.211 ms` `-s`, `~12.5 FPS`) and `K=5` (`22.700 ms` mean / `94.970 ms` p95 `-t`; `25.582 ms` mean / `77.321 ms` p95 `-s`) failed `p95 < 45 ms` with ~3.6× higher raw jitter. Server-side Peak Working Set measured (`410.680 MB`, `webapp_memory_probe.json`). Remaining `UNVERIFIED`: browser-renderer/soak RAM, `PAV` drift, Phase 2 `Macro-F1` drop. |
| **Gate A (`Phase 2` — Tab 1)** | **`DRF`** (default target) vs **`CTR-GCN-lite`** vs **`ST-GCN-lite`** | Identical `744/749` (`splits/Scoliosis1K_118.json`) & seed; primary **`Macro-F1`**, per-class **`Recall`** (`Neutral`), CPU ONNX latency. Switch from `DRF` ONLY if alternative beats `DRF` by **`>= +1.0%` internal-validation `Macro-F1`** (or ties within `0.5%` with `>= 25%` lower ONNX latency). | **PASS** on the sequence benchmark and laptop Pass 2. See the verified metric table above. |
| **Gate C (`Phase 3` — Tab 2)** | **`HRNet-W18`** (heatmap) vs **`RTMPose-s/m`** (`SimCC`) vs **`YOLO11n-Pose`** (baseline ONLY) | Identical `384` `5-Fold` / `97` internal holdout (`+ 128` val if unlocked); prioritize **Cobb `MAE` / `SMAPE`**, then **`NME` (`68` pts)**, **`Left/Right Convexity Accuracy`**, and ONNX CPU latency (`switch margin >= 1.0° MAE or tie + >= 25% faster`). | **PASS — HRNet-W18 FP32.** Official comparators, trained parity and the approved static p95 budget verified. |
| **Gate D (`Phase 5` — Optional Pilot)** | `Depth Anything V2` candidate (`variant/license/INT8 size UNVERIFIED`) vs Inclinometer | Excluded from 7-day sprint; optional non-blocking pilot (`n ~ 10–15` with calibration pads) requiring a **written preregistration file BEFORE volunteer data collection**: test–retest `ICC >= 0.75` (`95% CI`) + `Bland–Altman` agreement + `Spearman` dose-response across `3` trunk-rotation levels on `3` members + kill-switch (low statistical power documented). | `DEFERRED / UNVERIFIED` (Optional Post-Week-1 Pilot) |

---

## 3. Core Metrics Matrix & Exact Formulas

- **Tab 1 (`Scoliosis1K-Pose`):** Primary **`Macro-F1`**, per-class **`Recall`** (`Positive`, **`Neutral`**, `Negative`), `Accuracy`, `Sensitivity`, `AUROC`, plus Selective Prediction **`Risk–Coverage` AUC** (confidence quantile thresholds `[0.5..1.0]`).
- **Tab 2 (`AASCE`):** **`SMAPE`** across `{PT, MT, TL/L}` computed via `100 * mean(|pred - gt| / (pred + gt + eps))` per clinical endplate formula (`4`-corner quads `T1–L5`), **`MAE`** (`degrees`), **`NME`** (`mean L2 landmark error / torso-spine diagonal across 68 points`), **`Left/Right Convexity Accuracy`** (`%` matching ground-truth **`Lồi Trái` / `Lồi Phải`** sign anchored at `L5` `CSVL`), **`Risk–Coverage` AUC**, OpenCV `Auto-PII Redaction` border precision/recall (`< 5 ms`), and `Film Scope Gatekeeper` `FULL_SPINE_OK / PARTIAL_REGIONAL_ONLY / CHEST_INCOMPLETE` accuracy.
- **Tab 3 (`REHAB24-6`):** **`MAE`** and **`RMSE`** (`degrees`) vs `3D MoCap` reference projections (zero axial rotation) with `95% CI` across `LOSO` & `Cross-View` comparing **Oracle-2D (`2d_joints.zip`)** vs **`Gate B`-extracted MP4** inputs (`15` erroneous reps masked), downstream exercise correctness **`F1` (`with vs. without` calibrator across both `1,072` all and `1,057` clean reps)**, and Selective Prediction **`Risk–Coverage` AUC**.
- **Real Laptop CPU & Volunteers (`20–30` subjects):** Pass 1 **median & mean `< 35 ms/frame` (`p95 < 45 ms/frame`, `>= 28–30 FPS`)** measured **`CPU FPS`** & E2E RSS memory on `7.71 GB` laptop, One-Euro **`Jitter Reduction` (`%`)**, **`Rep Counting Accuracy` (`%`)**, and `Tab 1 <-> Tab 2` `SpineProfile` reconciliation software-state consistency.

---

## 4. Revised Ablation Studies & Selective Prediction

| Study | Subsystem | Baseline Variant | Proposed / Stress Treatment | Evaluation Focus |
| :--- | :--- | :--- | :--- | :--- |
| **Ablation 1** | Tab 1 (`Scoliosis1K-Pose`) | Clean `ViTPose` `Scoliosis1K-Pose` (`749`-seq test) | Injected keypoint **noise/dropout** + **`ViTPose -> Gate B` domain shift** | `Macro-F1` & `Neutral` recall robustness drop (`RQ1`, replaces redundant `SHD/PHD` vs `PAV`) |
| **Ablation 2** | Tab 2 (`AASCE`) | Same phone-augmented checkpoint on clean and simulated recapture without CLAHE | Paired simulated recapture plus CLAHE using the same checkpoint, transform seed and frozen 97-image holdout | Inference-time CLAHE effect on SMAPE, MAE and NME. Augmentation-training gain requires a matched clean-training arm and remains UNVERIFIED. |
| **Ablation 3** | Tab 3 (`REHAB24-6`) | **Oracle-2D (`2d_joints.zip`)** vs raw analytical 2D angle from **`Gate B`-extracted MP4** (`One-Euro` filtered) | **Causal temporal residual calibration (`Residual MLP / 1D-CNN / TCN / small GRU`)** trained on `Gate B`-extracted MP4 (`15` `mocap_erroneous=1` masked) | Reduction in `MAE`/`RMSE` (`LOSO` & `Cross-View`, `95% CI`) + downstream `1,072`-rep **`F1` (`with vs. without` calibrator)** (`RQ3`) |
| **Ablation 4** | Cross-System (`Tab 1/2/3`) | Full prediction without quality rejection (`100%` coverage) | **Selective Prediction (`QualityGate`: `"Hãy chụp lại"`)** via blur/exposure/pose-confidence thresholds | **`Risk–Coverage` gain** (`Macro-F1` Tab 1, `MAE Cobb` Tab 2, `Rep F1` Tab 3 vs coverage) (`RQ2`) |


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

**Editorial Daylight & Obsidian · 2026-12-17** — 12/12 supplied figures (234,556 bytes) identical in source and Pages. Playwright Chromium on FastAPI and local Pages at 1280×900 and 375×812. Initial CLS 0.004402 and 0.000260 respectively. 24/24 exercise ID and playable video transfers, no page or console errors, 404 or horizontal overflow. Static playback emitted a canceled request for arm_abduction during transitions, with readiness subsequently verified. Phase samples at 0.263, 4.214, 6.214 and 12.213 seconds matched the 4–2–6 cycle. Reduced motion, Escape, FAQ, viewport pause and simulated visibility events passed. Browser-driven background visibility and sustained frame rate UNVERIFIED. Branch 5C OPEN, solo n = 1, clinical validity and subject-disjoint Tab 1 evaluation UNVERIFIED.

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

### Step 0 Scientific Claims Audit & Guardrail Refactor (`2026-12-18`, 0 GPU)

- **Guardrail Decision (`AGENTS.md`, `PRD.md`, `.gitignore`, `safety_guardrails.py`):** Removed `/AGENTS.md` and `/docs/` blanket ignores in `.gitignore` so clean governance docs stay tracked in Git; replaced red/yellow AI Cobb alarm banners (`25°–40°`) and automated `>= 40°` AI lockout with a neutral specialist-referral advisory (`SPECIALIST_REFERRAL_ADVISORY`) + holdout `p90 |AE|` (`cobb_uncertainty_deg = 14.15°` default; never `"± 6.94°"` confidence-interval wording in UI/PDF) + tier-shift warning (`"có thể lệch một bậc; lệch >= 2 bậc 2/97 ca"`) + mandatory user `acknowledgement_required` (`xác nhận đã đọc`) at AAFP milestones (`>= 20°`, urgent review noted at `>= 40°`). `CHEST_INCOMPLETE` `forward_blocked` and `6/6` Phase 4 SHA-256 locks remain unchanged.
- **Tab 1 (`Scoliosis1K-Pose` — historical Step 0 NB2 baseline, superseded in runtime by Phase 8 `A2` below):** Headline screening metric on the legacy NB2 model (`SHA 685860d0…`) was binary **`Positive-vs-Rest AUROC = 0.8134`** (**do NOT claim 3-class classification** because legacy **`Neutral OvR AUROC = 0.4914`** was ~random chance). Step 0 UI originally used validation-locked `Spec >= 90%` threshold `0.365628` (`Val Spec 0.9030 / Val Sens 0.6667`, `Test Spec 0.8485 / Test Sens 0.5728`), **`Sens@Spec80 = 0.6611`**, **`Sens@Spec90 = 0.4200`**, plus illustrative hypothetical-prevalence PPV examples (`2%–10%`) with real school/community prevalence marked **`UNVERIFIED`**. In current runtime (commit `ed1cbac`), `splits/tab1_calibration_config.json` deploys **`A2`** (`SHA 253f04be…`, `T=1.0`, threshold `0.7740661849134934`, `TEST AUROC 0.8340`, `Neutral OvR 0.7478`); `0.365628` is retained only for registered legacy fallback SHAs. Secondary Step 0 3-class diagnostics: deployed `0.5057` was seed 43 only vs 3-seed `ST-GCN-lite` Macro-F1 = `0.4759 ± 0.0774`, majority floor `0.2392`, `T=1.0` `ECE-15 = 0.1598`, `NLL = 0.9620`; `TEST_SET (n=749)` previously used in diagnostics (`55.94% Positive` shifted prior).
- **Tab 2 (`AASCE`, `n=97` holdout, CLAHE ON + `384` CV simulation):** Cobb solver on 68 GT landmarks (`n=97`) achieves **`0.0026°` Main MAE** (`max 0.0137°`), proving `cobb_solver.py` is accurate; in `10–20°` (`n=13`, bias `+17.3339°`), solver-on-GT MAE is **`0.0021°`** (`bias +0.0011°`) while HRNet-W18 landmark localization error contributes **`+17.3329°`** (100% of bias, led by `141 E AP` `+66.26°` and `44 A AP` `+50.91°`). Overall end-to-end Main Cobb MAE `6.9357°` (`p50 3.7174°`, **`p90 14.1511°`**, `p95 17.9208°`), 4-tier exact `65/97 (67.01%)`, off-by-1 `30/97`, off-by-2+ **`2/97`**. Strictly on **`384` CV images** (`scripts/audit_tab2_solver_cv384.py`, zero holdout touched), Gaussian landmark noise at HRNet NME (`median 0.01186` / `mean 0.02585`) reproduces low-band positive bias (`<10° +21.06°/+55.68°`, `10–20° +18.19°/+50.89°`) under `baseline_raw_max`; solver smoothing (`savgol_angle_smooth` clean `1.97°` / median `6.81°`, `centerline_spline_inflection` clean `3.84°` / mean `6.49°`) cuts this bias on `384` CV (production solver unchanged pending user review).
- **Tab 3 (`REHAB24-6`):** Near-balanced clean Form labels (`52.79%` correct) give **3-seed random-permutation chance `0.5084 ± 0.0028`** (`majority 0.3455`) — raw `0.4983` and FT-1 `0.5432` MUST be compared against chance (`~0.5084`), not only vs raw. `c17→c18` paired CI includes `0` (`chưa chứng minh lợi ích hiệu chỉnh`), Squats NB4 raw MAE = `26.30°` (`34.14° c18→c17`), and 60-fold FT-1 clean Form F1 (`pooled 0.4983 → 0.5432`: Ex1 `0.5588`, Ex2 `0.5708`, Ex3 `0.3425`, Ex4 `0.5925`, Ex5 `0.4748`, Ex6 `0.5062`). Primary demo selection uses **Squats** (`0.3395 → 0.5062`) and **Leg Abduction** (`0.5029 → 0.5925`) with explicit disclosure of **post-hoc selection optimism (`ước lượng lạc quan`)**; **Arm V-W** & **Arm Abduction** are labeled **`chưa phát hiện khác biệt`**; **Leg Lunge** (`-0.0469`) excluded from primary demo; per-exercise CIs unadjusted for multiple comparisons; do NOT claim FT-1 improves Squat angle accuracy. See `results/2026-12-18/step0_claims_audit/{claims_audit.json,claims_table.md,tab2_solver_cv384.md}`.

**Focus Studio · 2026-12-18** Edge headless fixtures at 1280×900 and 375×812 covered eight states each. Zero horizontal overflow, HTTP errors, console errors and live overlay backdrop filters observed. Camera requests were zero in both lock cases. Synthetic frames, socket responses and X-ray results are UI checks only. Branch 5C OPEN. Physical webcam latency and speaker playback for this revision remain UNVERIFIED.

**Phase 8 pre-GPU audit (2026-12-18).** Audit the 744 TRAIN folds separately. Select A0–A5 on a fresh 595 FIT grouped CV with fixed epochs, then refit at the same epoch budget. Use 149 VAL only for post-hoc binary temperature scaling and the locked operating point of the winner. OOF operating points for other ablations are descriptive. Assumed clusters do not establish participant disjointness. Persist the candidate hash, thresholds and committed TEST logits for resume. Record NumPy and scikit-learn versions with the fold assignments. Tab 2 solver simulation decodes CV images only and uses historical NME to set noise magnitudes. UI, advisor and PDF display the holdout p90 absolute error of 14.15° separately from optional per-image uncertainty. GPU execution and Phase 8 performance remain UNVERIFIED.

### Phase 8 Option B OOF Calibration & Option A Versioned Deployment (`2026-12-19`, 0 GPU)

- **Deployed artifact (versioned, zero overwrite):** `models/tab1_gait_a2_p8_v1.onnx` (`A2_3class_balanced_sampler`, 3-seed ensemble `42, 43, 777`, SHA-256 `253f04be3256ca0da93e3d768236f34230056a1c79267ef3db55a8f83b14c92f`), bound in `splits/tab1_calibration_config.json` to **`T = 1.0`**, **`offset = 0.0`**, and **`positive_vs_rest_threshold = 0.7740661849134934`** (VAL refit, `n=149`, 15 positives). Legacy fallback `models/tab1_gait.onnx` (SHA-256 `43abec0afc61a0a16a87d57b43dd1aba3da54a973f1992762d0b0834e0c7a500`) remains untouched on disk; `ModelRegistry` enforces SHA-256 binding and never applies `0.7741` to a mismatched model hash.
- **Why `T = 1.0` (Option B, strictly OOF CV595, pre-registered rule `[0.8, 1.25]`):** Minimizing binary Positive-vs-Rest NLL on `OOF CV595` (`n=595`, `32` clusters) yielded `T_OOF = 0.9682`; minimizing 3-class NLL yielded `T_OOF = 0.9033`. Both fall inside `[0.8, 1.25]`, locking `T = 1.0` without touching `TEST`. Separating prior offsets reduced NLL3/Brier (`0.4868 / 0.2656` OOF) but collapsed Neutral recall (`0.0000–0.0339` OOF, `0.0079–0.0238` TEST), supporting `offset = 0.0`. NB08's `T = 3.5` (fit on `149 VAL` with 15 positives) is rejected.
- **Corrected claims (do NOT claim "A2 thắng toàn diện"):** On paired `OOF CV595` (3-seed `A2` minus 3-seed `A0`, `2,000` cluster-bootstrap resamples, `32` clusters — CIs are coarse):
  - `ΔAUROC = +0.0113 [-0.0228, +0.0461]` (crosses `0` — no detected ranking difference)
  - `ΔSens@Spec90 = -0.0678 [-0.1892, +0.2163]` (crosses `0`)
  - `ΔMacro-F1 = +0.0794 [+0.0046, +0.1437]` (lower bound near `0`)
  - `ΔNeutral recall = +0.3051 [+0.0000, +0.5227]` (lower bound `0`)
  - **`ΔECE-15 = -0.0714 [-0.0965, -0.0378]`** (`0.0701` vs `0.1415`)
  - **`ΔNLL3 = -0.1576 [-0.2259, -0.0857]`** (`0.6249` vs `0.7824`)
  - Main supported benefits of `A2` are **calibration (`ECE-15`, `NLL3`)**, **Neutral recall**, and **3-seed ensemble stability** (single-seed `A2` AUROC varied from `0.7829` seed `43` to `0.8486` seed `42`; `A2_3seed - A2_seed43` `ΔAUROC = +0.0636 [+0.0186, +0.0884]`).
- **Threshold `0.7741` vs rejected `0.3972`:** OOF-locked `0.3972` (fit on 476-row CV fold models) failed transfer on `TEST` (`Sens 0.9165 / Spec 0.4848`) and is rejected. VAL-refit `0.7741` transfers (`TEST` `Sens 0.5227 / Spec 0.9242`, `TP=219, FP=25, FN=200, TN=305`), with wide `VAL` bootstrap 95% CI **`[0.7473, 0.8908]`** (15 positives; stratified seq `Sens` CI `[0.1333, 0.7333]`, cluster `Sens` CI `[0.2353, 0.6667]`).
- **Disclosure & UI/PDF rules:** `T = 1.0` was previously inspected after seeing `T = 3.5` on `TEST`. `TEST` numbers for configs other than `raw_T1` are transparency-only and NOT used for selection. `TEST_SET (n=749)` has shifted positive prevalence (`55.94%`) and `Rest` contains `38%` Neutral; real-world specificity, prevalence, and generalization to new subjects remain `UNVERIFIED`. `results/phase8/oof_calibration_b/option_b_report.json` retains `HOLD_PENDING_USER_APPROVAL` as a frozen pre-approval Stage 2 snapshot prior to Option A promotion. In the Stabilization Sprint (`2026-12-19`), `#t1SumGaitConf` percentage display was removed, P0 Tab 1 abstention fail-closed was enforced end-to-end (`GaitClassifierOnnx`, `reconciliation.py`, `pdf_report.py`, `app.js`), `ModelRegistry` fails closed on unregistered Tab 1 ONNX SHAs, and UI/PDF display two-level thresholded screening output only (no percentage probability), explicitly stating sensitivity `~0.52` (misses ~half of positive cases) and hypothetical PPV (`2%: 0.1234, 3%: 0.1759, 5%: 0.2664, 10%: 0.4339`, source `UNVERIFIED`). Evidence: `results/phase8/oof_calibration_b/{oof_lock.json,option_b_report.json,extra_cis.json}` and `results/phase8/kaggle_output_19_12/`.

### Real-Laptop CPU ORT Thread Configuration & Interleaved Tab 2 Confirmation (`2026-12-19`, 0 GPU)

- **Configurable ORT defaults (`src/core_vision/ort_runtime.py`, `ORT_ENABLE_ALL + ORT_SEQUENTIAL + allow_spinning=0`):** Tab 1 `A2` (`POSEBALANCE_TAB1_INTRA_OP_THREADS=1`), Tab 2 `HRNet-W18 FP32` (`POSEBALANCE_TAB2_INTRA_OP_THREADS=4`, injected via `ModelRegistry.get_xray_model()` wrapper so frozen `landmark_inference.py` matches Notebook 07 byte-for-byte), Tab 3 calibrator/FT-1 (`POSEBALANCE_TAB3_INTRA_OP_THREADS=1`, injected via `ModelRegistry.get_calibrator_model()` and `ModelRegistry.get_ft1_sessions()` so frozen `calibrator.py` and `web_runtime.py` satisfy all `6/6` Phase 4 SHA-256 locks and Notebook 05/06 provenance). Active/fallback artifact SHAs are tracked in `models/models_manifest.json`. Small models on this 4-logical-CPU Intel laptop (`Intel64 Family 6 Model 140 Stepping 2, GenuineIntel`, `ORT 1.32.0`, 200 runs): `tab1_gait_a2_p8_v1.onnx` (`1t`: median `1.72 ms`, p95 `7.76 ms`, max `10.05 ms` — clip-level, called once per 120-frame clip); `tab3_angle_calib.onnx` (`4t`: median `0.03 ms`, p95 `0.11 ms`, max `8.24 ms`). End-to-end Pass 1 webcam latency (`decode + pose + rules`), speaker playback, and `20–30` volunteer tests remain `UNVERIFIED`.
- **Tab 2 mirrored interleaved confirmation (`1 → 2 → 4 → 4 → 2 → 1`, 3 distinct AASCE images, `50` calls/block ⇒ `n=100`/setting, embedded timing so `e2e_ms >= onnx_ms` strictly):**
  - `threads=1`: E2E mean `1,192.10 ms`, med `1,045.10 ms`, p95 `1,898.22 ms`, max `4,090.82 ms` (Block 0 p95 `2,581.91 ms`, Block 5 p95 `1,552.61 ms`) — `OVER`.
  - `threads=2`: E2E mean `709.22 ms`, med `675.97 ms`, p95 `1,090.15 ms`, max `1,736.93 ms` (Block 1 p95 `765.95 ms`, Block 4 p95 `1,243.87 ms`) — `OVER` (borderline; earlier non-interleaved sweep observed pure ONNX p95 `793.51 ms` with max `3,231.44 ms` and E2E p95 `586.19 ms`).
  - `threads=4` (with `allow_spinning=0`): E2E mean `396.40 ms`, med `392.70 ms`, p95 `466.86 ms`, max `571.25 ms` (Block 2 p95 `478.58 ms`, Block 3 p95 `426.41 ms`) — **PASS trong điều kiện đo: 1 máy, `n=100`, cắm sạc, `4` thread (`allow_spinning=0`)**. Default updated to `DEFAULT_TAB2_INTRA_OP_THREADS=4` after observing runtime (threshold `p95 <= 1,000 ms` unchanged); concurrent webcam/UI load and battery-powered run remain `UNVERIFIED`. Earlier non-interleaved `threads=4` pure ONNX sweep without `allow_spinning=0` showed p95 `1,059.13 ms`. Evidence: `results/phase7f/{tab2_cpu_thread_sweep.json,tab2_cpu_interleaved_confirm.json}`.

### Tab 2 Smoothing Solver Prerequisite & Selective Rejection (`2026-12-19`, 0 GPU)

- **Disclosure:** Smoothing gate was placed *after* inspecting `holdout n=97` errors; candidates and parameters were fixed from `CV384` (`savgol_angle_smooth` `w=5/p=2`, `centerline_spline_inflection` `w=7/p=3`). Production `cobb_solver.py` remains **unchanged** pending user approval. Known landmark outliers (`141 E AP` `+66.26°`, `44 A AP` `+50.91°`) are localization failures; no further solver tuning performed.
- **Item (2) — Out-of-fold `CV384` prerequisite (`control_42_{0..4}.pt`, Fold 0 parity exact: `9.8021°` vs Kaggle `9.8021°`):**
  - `baseline_raw_max`: MAE `10.78°`, p90 `24.21°`, `10–20°` bias `+11.36°` (`n=42`), exact `259/384`, off-by-2+ `11`.
  - `savgol_angle_smooth (w=5, p=2)`: MAE `9.34°`, p90 `20.42°`, bias `+8.72°`, exact `277/384`, off-by-2+ `9` — **FAIL** (`|bias|` dropped `2.64° < 5.0°`).
  - **`centerline_spline_inflection (w=7, p=3)`**: MAE **`4.38°`** (`ΔMAE = -6.39° [-7.56, -5.36]`), p90 **`8.52°`**, bias **`+0.39°`** (`Δbias 10–20° = -10.97° [-14.87, -7.51]`), exact **`322/384`**, off-by-2+ **`1`** — **PASS (4/4)**.
- **Item (2) — Single `holdout n=97` evaluation (ONLY `centerline_spline_inflection` passed CV384 prerequisite):**
  - `baseline_raw_max`: MAE `6.94°`, p90 `14.15°`, `10–20°` bias `+17.33°` (`n=13`), exact `65/97 (67.01%)`, off-by-2+ `2`.
  - **`centerline_spline_inflection (w=7, p=3)`**: MAE **`3.37°`** (`ΔMAE = -3.56° [-5.68, -1.87]`), p90 **`6.59°`**, `10–20°` bias **`-1.31°`** (`Δbias = -18.64° [-31.41, -8.80]`), exact **`76/97 (78.35%)`**, off-by-2+ **`0`** — **PASS (4/4)**.
  - Per-band MAE (`base → spline`, `GT_spline_MAE` intrinsic smoothing error): `<10°` (`n=4`): `3.74° → 1.76°` (`GT 1.13°`); `10–20°` (`n=13`): `17.33° → 1.91°` (`bias -1.31°`, `GT 3.02°`); `20–40°` (`n=40`): `5.81° → 3.36°` (`bias +0.35°`, `GT 3.33°`); `>=40°` (`n=40`): `5.00° → 4.02°` (`bias -1.39°`, `GT 3.95°`). Note slight negative smoothing bias (`~ -1.4°`) on `>=40°` curves and `141 E AP` (`GT 17.29°`: `base 83.55°` → `spline 7.35°`, `-9.93°`).
- **Item (3) — Selective abstention (`CV384`-locked thresholds → single `holdout n=97`, baseline `|AE|>=20°`: `63/384` CV, `5/97` holdout):**
  - Best signal **`geom_total_violations >= 1`** (`CV384` 15%/20% threshold `1.0`): CV `cov = 0.729`, caught **`42/63 (66.7%)`**, `keptMAE = 7.68°`; Holdout `actRej = 0.175`, **`cov = 0.825`**, caught **`4/5 (80.0%)`**, `keptMAE = 4.84°` (caught `141 E AP` with `6` violations & `44 A AP` with `1` violation).
  - Flip-disagreement (`20%` CV thresholds): `flip_cobb_diff_deg >= 18.39°` caught `29/63 (46.0%)` CV / `3/5 (60.0%)` holdout (`cov 0.917`, `keptMAE 5.94°`); `flip_nme >= 0.0178` caught `23/63 (36.5%)` CV / `2/5 (40.0%)` holdout (`cov 0.856`, `keptMAE 5.83°`). Evidence: `results/phase7f/items_2_and_3/{cv384_lock.json,items_2_and_3_report.json}`.

### Tab 2 `cobb_solver_v2` ("Cobb ước lượng theo đường tâm") Verification (`2026-12-19`, 0 GPU)

- **Governance & Default (`HOLD` on production switch):** `src/tab2_xray/cobb_solver_v2.py` provides opt-in `centerline_spline_inflection` (`w=7, p=3, mode="interp"`) + `count_geom_violations >= 1` warning, **defaulting to `baseline_raw_max`** via `POSEBALANCE_TAB2_COBB_SOLVER` until trade-offs below are approved. `src/tab2_xray/cobb_solver.py` remains untouched. Because the 4-criteria gate was defined *after* inspecting `holdout n=97` errors (and no pre-run timestamped gate file was committed for Items 1–4 before `run_audit.py`), this study is **post-hoc gated (not strictly pre-registered)**; **`holdout n=97` is now spent** and any further parameter tuning invalidates it.
- **Two Separate Reporting Tracks (do NOT mix metrics):**
  - **AASCE 2019 Benchmark Track (`baseline_raw_max`):** classical Cobb angle (`clean GT MAE 0.0026°` holdout, `0.2984°` CV384). Use ONLY this track when comparing SMAPE/MAE against AASCE 2019 literature.
  - **Product Candidate Track (`centerline_spline_inflection`, opt-in):** **"Cobb ước lượng theo đường tâm"** (`classical_cobb = False`) — **"Product Candidate, opt-in, chưa được xác nhận độc lập"** (holdout 97 exhausted; untouched labeled external set `UNVERIFIED`). Cannot be placed beside AASCE 2019 classical-Cobb SMAPE as the same quantity.
- **Item 1 — Mechanism Only (Gaussian noise on `CV384` GT, NOT a substitute for real HRNet errors):**
  - `median_nme_0.01186`: `<10°` bias `+25.19° → +3.40°`, `10–20°` bias `+22.69° → +2.31°`, `20–40°` bias `+17.32° → -0.01°`, `>=40°` bias `+10.27° → +0.50°`, overall MAE `16.11° → 4.51°` (bias `+15.24° → +0.58°`).
  - `mean_nme_0.025845`: overall MAE `40.46° → 7.23°` (bias `+40.01° → +4.10°`). Supports the "max-of-noise" bias mechanism; **primary evidence is Item 4 (real OOF HRNet errors)**.
- **Item 2 — Intrinsic Definition Floor on Clean GT (fails on extreme curve):**
  - `Holdout 97`: overall MAE **`3.45°`**, bias `+0.31°`, p90 `7.01°`, max `18.10°` (`<10°: 1.13°`, `10–20°: 3.02°`, `20–40°: 3.33°`, `>=40°: 3.95°`).
  - `CV384`: overall MAE **`3.84°`**, bias `-0.43°`, p90 `7.19°`, **max `128.85°`** (`161 A AP`, GT `156.39°` — method breaks on extreme curves even with perfect landmarks).
- **Item 3 — Screening Sensitivity Trade-Off at AAFP Milestones (`2,000` paired bootstrap):**
  - **`@20°` (REAL `FN` INCREASE — NOT a pure win):** `CV384` `FN` **`1.2% → 6.4%` (`Δ = +5.2% [+3.1%, +7.9%]`, CI excludes 0)**; `Holdout 97` `FN` **`2.5% → 7.5%` (`Δ = +5.0% [+1.25%, +10.0%]`)**. Large `FP` drop (`73.2% → 7.1%` CV; `64.7% → 0.0%` holdout) is relative to a heavily upward-biased (`+17.33°`) broken baseline, so record this explicitly as a **sensitivity trade-off**.
  - **`@40°`:** `Holdout 97` `FN` `6/40 (15.0%) → 6/40 (15.0%)` (`Δ = 0.0% [-12.5%, +12.5%]`); `CV384` `FN` `6.2% → 9.9%` (`Δ = +3.7% [-0.02%, +8.1%]`). `FP` drops (`31.4% → 5.4%` CV; `21.0% → 8.8%` holdout).
- **Item 4 — Separate Solver Effect vs Rejection Effect & Coverage Cost (real OOF HRNet errors):**
  - **Solver-only effect (no rejection, 100% coverage):** `CV384 OOF` `|AE| >= 20°` dropped **`63 → 8`**, `MAE 10.78° → 4.38°`; `Holdout 97` `|AE| >= 20°` dropped **`5 → 1`** (`210 A AP`, `GT 73.41° → 52.06°`, `-21.35°`), `MAE 6.94° → 3.37°`.
  - **Additional rejection effect (`geom_total_violations >= 1`):** `CV384 OOF` rejects **`104/384 (27.1%)` (`coverage = 0.729`)**, catching `6/8 (75.0%)` remaining large errors (`keptMAE 4.38° → 3.56°`, `keptP90 = 7.34°`; large UX cost — `keptMAE` drop is partly from selection). `Holdout 97` rejects **`17/97 (17.5%)` (`coverage = 0.825`)**; `"1/1 (100%)"` caught on holdout has **no statistical significance (`n=1`)** (`keptMAE 3.37° → 2.67°`).
  - Evidence: `results/phase7f/items_1_to_4_spline_audit/items_1_to_4_report.json`.

**Mint UI · 2026-12-19** Portal-only scroll HUD, anatomical orbit, neutral FAQ photograph, reduced-motion shoulder still and three color-coded Focus Studio headers. Screening rules unchanged. Edge headless on FastAPI at 1280×900, 375×812 and 820×1040 (reduced motion) recorded 36 views with zero document overflow, HTTP or console errors (results/ui_polish/mint/verify.log). This checks layout only. Solo n=1, Branch 5C OPEN, physical webcam latency UNVERIFIED.

**Mint exploration · 2026-12-19** The borderless spine replaces the orbit. A transparent 25-view sprite and three close-ups use the existing illustrative atlas mesh. The C2/T1/L5 discovery quiz links into the atlas and does not affect screening. Edge headless Pages checks (1280×900, 375×812, 820×1040 reduced motion) passed all three questions, replay, incorrect-answer feedback and C2 detail navigation. Nine captures had zero horizontal overflow and no recorded console or HTTP errors (results/ui_polish/atlas/result.log). Web API 11 passed. Solo n=1, Branch 5C OPEN, physical webcam latency UNVERIFIED.

**Calm portal · 2026-12-19** Supersedes the orbit and quiz. The 57,204-byte static profile opens the atlas on demand. A reading guide links to posture, X-ray FAQ and breathing. Tab 1 uses mint, Tab 2 blue and Tab 3 plum/peach. FastAPI Edge headless recorded 21 views across 1280×900, 375×812 and reduced-motion 820×1040 with no document overflow or reported HTTP/console errors. Hover loaded neither spine3d.js nor WebM. Desktop reference clip playback and pause verified in the mirror. See results/ui_polish/calm/verify.log. Web API 11 passed. FPS gains and physical camera latency UNVERIFIED. Solo n=1, Branch 5C OPEN.


### Phòng thở cùng bạn · 2026-12-19

Exploratory UI heuristics only. Nose and both shoulders require confidence ≥0.70. A 12-sample reference must stay within 8% of shoulder width. Both shoulders must rise by more than 7.5% of current shoulder span relative to the baseline for four consecutive samples. Missing pose, movement or a gap ≥1 s invalidates the reference. Sparse Lucas–Kanade median displacement above 6 pixels on the 80×60 chest crop with ≥6 tracked features rejects gross movement. These thresholds are unvalidated, independent of all model gates. Edge headless on local FastAPI (1280×900, 375×812) and Pages (820×1040 reduced motion) used a synthetic camera only. The blank-person signal led to framing guidance on local runs. Close/reopen released the camera track and reset guidance. No overflow or page errors observed. See results/ui_polish/room/verify.log. Actual respiration alignment, real-world shoulder precision, speaker audibility and webcam latency UNVERIFIED.
Web API suite 14 passed, 0 failed, 0 skipped. Edge desktop voice stub captured all three phase prompts and the framing cue. Denial and permission granted after exit both passed (results/ui_polish/room/voice.log). These are simulated browser events, not verified audio playback.

BR-2 · Initial synthetic tests and Web API together passed 22/22 (0 skipped). Simulated 6, 12 and 16 second periods, isolated upper/lower motion, translation, timing loss, stillness and low texture are technical controls. Tracked test periods had absolute error below 0.8 s on positive fixtures. Human performance remains UNVERIFIED. For separate approved validation, synchronize reference cycles with camera timestamps and report errors, false cues, abstentions and coverage by person. Measure capture-to-display median/mean/p95 separately. Diaphragm function requires its own reference.
BR-2 Edge replay (results/ui_polish/br2/verify.log) initially fell back to mirror only with the 5 s first-frame deadline. With 20 s for the first response, FastAPI at 1280×900 and 375×812 returned the expected no-person framing cue. Pages at 820×1040 reduced motion stayed preview-only. All three released the synthetic track and reopened. Desktop denial, late grant and simulated voice passed. This does not measure actual startup latency or accuracy.

BR-2 reference check — The two new controls (whole-image zoom and missing reference) bring the API and motion suite to 24 passed, 0 failed, 0 skipped. MediaPipe Full CPU on a synthetic 6 s deformation of photo_student_posture_standing.webp, 158 frames per case, gave 72 tracking frames on local movement and 74 with added texture, all 5.98 s. Whole-image zoom yielded 71 false tracking frames before the reference check and 0 after. See results/ui_polish/br2/{before_zoom_guard,replay}.json. Repeated frames are dependent, not independent samples or human validation.
Edge 1280×900 synthetic canvas → real loopback → MediaPipe → UI reported 6.0 s during the 6 s replay. The voice stub verified the fast cue during exhalation. Pause cleared observation. See results/ui_polish/br2/motion.log and motion.png. Speaker playback and physical webcam remain UNVERIFIED.

BR-2 timing — Synthetic timing controls passed for alignment, inversion, no motion, band switch, stale and inconclusive motion. Web API and motion tests passed 24/24 with one Starlette deprecation warning. No participant data used.
Edge with inverted synthetic 4–2–6 movement, real MediaPipe and a speech stub displayed opposite motion at a displayed 11.9 s period and issued the relaxed reminder during guided exhalation (results/ui_polish/br2/opposite.log). A weak interval followed. This was one replay, not a sensitivity estimate.

BR-2 mirror · An early screenshot revealed a 180-degree torso inversion on reversed shoulder order. The regression checks positive, negative and zero slopes in both orders. Cold startup timed out in an earlier Edge replay. Waiting longer is not a latency improvement. The 12 static audio files total 831818 bytes and match the Pages build. Speaker audibility and physical webcam performance remain UNVERIFIED.
Mirror audit (results/ui_polish/br2/audit.log): Edge synthetic moving canvas through local MediaPipe changed the avatar. With the browser voice list forced empty, hello.wav playback advanced. No camera button text or dialog overflow at 1280×900, 1366×650, 375×812, 360×640 and 812×375. Seven portal sections and the entry views of Tabs 1–3 showed zero document-width overflow at 1280 and 375, no captured browser errors. These are smoke checks, not full functional coverage. Combined regression run: 32 passed, 2 failed, 0 skipped. The two FT-1 deployment lock failures predate the UI branch (calibrator.py, 5/6 source hashes match).

Training UI v1 · Training UI checks cover the original hero link, four groups, video activation, return from the six-exercise gallery and Tab 3 setup. Exercise appropriateness and clinical outcomes are outside this UI check.
Light-stage final check · 30 passed, 0 failed, 0 skipped (web API, motion, product regression), one Starlette warning. Edge FastAPI 1280×900 and static /PoseBalance/ 375×812 reduced motion passed. No overflow on measured screens, one playing video during each preview, no recorded page/console errors or HTTP errors. See results/ui_polish/br2/light.log. This scope excludes the existing FT-1 lock failures.

**Stabilization Final · 2026-12-19** — Edge headless 375×812 with offline API fixtures and reduced motion, CSS pixels rounded to two decimals. Portal and Tabs 1–3 each had zero document overflow. Camera 113.34×44, voice 44×44, webcam 103.39×44, upload 84.67×44, safety QA 313×44, three article arrows 44×44, five steps 61.80×44. All six frozen LF source hashes and six ONNX manifest hashes matched. CPU pytest .venv 317 passed, 20 skipped, 0 failed. Python310 Phase 7d/e/f 28 passed, 1 skipped (onnx unavailable for in-memory export), 0 failed. These suites overlap. No live webcam or hardware latency measurement.

**Branch 5C · 2026-12-20** — Local results/branch5c/benchmark_e2e_web_ac.json, d03ee4f plus working sources, ORT 1.32.0, 4 logical CPUs, threads 1/4/1. Mean/median/p95/max in ms: synthetic Tab 1 9.90/9.68/11.89/15.31 and Tab 3 13.17/12.87/15.91/18.36, 100 frames each after 10 warmups, zero pose detections. Supplemental benchmark_e2e_web_ac_mannequin.json used a static rendered model with 100/100 pose detections and 0/100 accepted per endpoint. Neither report establishes webcam latency or FT-1 coaching latency. Tab 2 AC 436.57/436.17/469.16/478.07 over 30 requests after 5 warmups, 3 development images ×10, PII and 68 landmarks and Cobb 30/30. Lifetime process peak 471.83 MiB. No accuracy scoring.

**Branch 5C OPEN · 2026-12-20 · RC1 CPU audit.** results/branch5c/ram_smoke.json auto-discovery included two server trees (5 Python processes, peak total 1166.16 MiB). Independent scoped run ram_smoke_scoped.json: PID 7200 and child 11956, 15 Edge processes, 6 samples over 5.02 s, peak combined 983.21 MiB, mean 943.04 MiB. edge_scoped.json: 115 synthetic rejects, zero full-path frames, capture-to-second-callback median/mean/p95 49.20/58.23/119.80 ms. These exceed numeric targets but cannot score physical Pass 1. Real webcam latency, live-session RAM, speaker audio, human rep count and unplugged performance remain UNVERIFIED.

**UI Polish v2 · 2026-12-20 · Branch 5C OPEN.** Edge results/branch5c/ui_{1280,375}.json: reference cards 272x540 and 347x228, five controls 44x44 and about 60.2x44 respectively. Both menus 44x44. Zero horizontal overflow or observed script/HTTP errors. Shoulder fixture changed 72,954 canvas pixels between air endpoints.

**Archived portal typography v3 · 2026-12-20 · Branch 5C OPEN.** results/branch5c/type_v3/edge_{1280,375}.json: Edge DPR 1, Vietnamese subset loaded 9/9. Minimum sampled contrast badge/title/emphasis/description 6.68/13.53/6.34/9.47 desktop and 5.79/10.10/5.11/7.92 mobile. Same-column ink gaps 8 and 4 px. Zero horizontal overflow.

**Museum UI m4 · 2026-12-20 · Branch 5C OPEN.** Edge headless on local Uvicorn, GPU disabled and synthetic camera. In viewport order 1280×800, 375×812, 768×1024, 1440×900, first atlas frame took 275 / 140 / 209 / 192 ms and single-view auto-rotation delivered 51.45 / 52.00 / 56.43 / 53.65 bitmap updates per second in short samples. The 60 FPS objective is unmet. No atlas workers remained on webcam entry. In the layout run, the main JS heap stayed within 3.04–3.07 MiB across two idle readings 1.8 s apart. Sustained RSS, VRAM and real webcam latency remain UNVERIFIED. No timing gate changed.

**m4 typography and layout** · At DPR 1 the eight local Vietnamese face combinations loaded on Edge. Minimum foreground contrast over sampled glyph positions, in order badge / title / italic emphasis / body, was 6.98 / 13.91 / 5.09 / 10.26 at 1280 and 6.98 / 13.63 / 4.67 / 10.22 at 375. No horizontal overflow on the four audited sizes. The 44-high step buttons fit in their card. A local Pages subpath test blocked external requests and loaded both families. Local screenshots and JSON are in exports/ui_museum_20261220/. The 42 targeted tests passed with one dependency deprecation warning.

**Atelier m5 · 2026-12-20 · Branch 5C OPEN.** Edge headless on Uvicorn :8765 with fake media devices and --disable-gpu. Desktop anatomy panels measured 1240×712 at 1280×800 and 1400×780 at 1440×900. Mobile and tablet stack vertically. Across those desktop sizes, 375×812 and 768×1024, no document or open dialog horizontal overflow, console errors or HTTP errors were observed. The region rail intentionally scrolls on small screens. Cormorant Garamond and Be Vietnam Pro loaded Vietnamese faces. Minimum sampled hero contrast 4.67:1. Research filters returned 6/3/2/1. Paired breathing amplitude fixture changed 182,107 canvas pixels at 640×480. Synthetic output only. The 943 sampled deformation states had finite edge lengths, which does not establish anatomical correctness or rule out self-intersection.

**Rendering limits.** In separate short samples without concurrent pytest, the gallery and Side Plank worker delivered 40.0 / 24.4 bitmap updates per second at 1280 and 24.7 / 33.6 at 375. These are worker output rates, not presented FPS or webcam latency. No sustained 60 FPS claim. After hiding the gallery or closing training the counters stopped, surfaces reset to 1×1 and there were no atlas workers in the live workspaces. Reduced motion stopped auto-play. The four targeted Python suites passed 42 tests with one dependency warning. JS checks passed. Evidence in exports/ui_atelier_20261220/. Physical webcam performance, audible prompts and clinical effectiveness remain UNVERIFIED.

**m5 timing context.** In the earlier software WebGL2 run the gallery / Side Plank delivered 8.1 / 4.1 at 1280 and 7.4 / 7.1 at 375. Before and after samples each span about 3.2 s in a single run per size, without concurrent pytest. Uncontrolled machine load may affect the difference. See before_isolated_* and isolated_* for raw counts and elapsed milliseconds. The supplement_* run overlapped pytest and is excluded from this comparison.

**Atelier m6 · 2026-12-20.** The anatomy viewer uses a WebP first frame, Worker WebGL2, then main-thread WebGL2, independent CPU rasterization and finally stills. Training and the breathing room share a seated Canvas 2D illustration with frontal/lateral projections and a 4–2–6 clock. Camera shoulder tilt is illustrative only. Breathing correctness, physical camera timing, speaker output and prolonged memory stability are UNVERIFIED. Branch 5C remains OPEN.

Edge headless 159.0.4402.55 / local Uvicorn :8765, four logical CPUs, synthetic media. WebGL2 and forced CPU paths covered all four views at 1280×800 and 375×812. Zero horizontal overflow or console/HTTP errors in the captured runs. The 29 new WebP files total 869,862 bytes. Local evidence: exports/ui_resilient_20261220/. In gl1280.json / cpu1280.json (2.4 s moving samples), median/p95 draw submission took 4.3/6.4 and 10.2/11.9 ms. Median/p95 presentation callback intervals were 16.7/18.4 and 33.35/36.5 ms. Breath draw medians were 1.1 and 1.0 ms. No draws and no atlas worker on pause, Tab 1 or Tab 3. Sampled Edge + server RSS (MiB) on default path: anatomy 656.3 + 99.9, breath 605.3 + 100.0, Tab 1 921.7 + 208.5. Summed process working sets can double-count shared pages. Samples are neither peak nor proof of no leak. No physical webcam or Pass 1 gate conclusion.

In a separate three-cycle check (lifecycle.json), Edge RSS after entering Tab 1 was 865.0 / 864.4 / 879.2 MiB and Uvicorn RSS 208.7 / 213.7 / 216.2 MiB. Five illustration buffers returned to 1×1 and the atlas frame count stayed fixed in each sample. The increase of 21.7 MiB combined from first to last does not establish a leak or a steady state. Edge CPU during the short active breathing sample reached 40.16% of four logical CPUs. Report callback timing separately from draw work and physical presentation. All 16 movement selections drew nonempty canvases, six exercise videos reached readyState 4, six Studio images decoded, reduced motion held the frame count constant and a synthetic shoulder-tilt input changed the illustration. The gallery includes negative-control runs during development and the final WebGL2/CPU runs, with 88 captures in total.


---

## 5. Tổng hợp Bằng chứng Bảo vệ Đồ án, Giao thức Độ lặp lại `n = 3` & Danh mục 14 Mục `UNVERIFIED` (`2026-12-20` Doc Lock)

### 5.1. Đính chính Headline Chặng 1 Hiện hành & Đối chiếu Trạng thái Kiểm thử Tự động
- **Headline Chặng 1 (`Phase 8-Tab1` `A2` thay thế `0.8134` lịch sử):** Con số `Positive-vs-Rest AUROC = 0.8134` (ngưỡng `0.365628`, `Neutral OvR AUROC = 0.4914`) trong báo cáo Step 0 thuộc về mô hình đơn lẻ 1 seed lịch sử (`models/tab1_gait.onnx`) và **đã bị thay thế** trong sản phẩm hiện hành bởi **`Phase 8-Tab1` `A2` (`A2_3class_balanced_sampler`, 3-seed ensemble `42, 43, 777`, `models/tab1_gait_a2_p8_v1.onnx`, SHA-256 prefix `253f04be`)** với `T = 1.0` (chọn theo quy tắc tiền đăng ký trên `OOF CV595` vì `T_OOF` nhị phân `0.9682` và 3 lớp `0.9033` đều thuộc `[0.80, 1.25]`, kèm công khai rằng `T = 1.0` từng được xem sau khi thấy `T = 3.5` trên `TEST_SET`) và ngưỡng khóa trên `149 VAL` bằng chính mô hình refit **`0.7740661849134934`** (bootstrap CI ngưỡng trên `15` ca dương `VAL`: `[0.7473, 0.8908]`, nguồn `results/phase8/oof_calibration_b/extra_cis.json:34-50`).
  - Trên `TEST_SET` (`749` chuỗi — *prior diagnostic use disclosed*, không còn là tập kiểm tra mù hoàn toàn): `Positive-vs-Rest AUROC = 0.8340`, `Neutral OvR AUROC = 0.7478`, `Macro-F1 = 0.5830`, `Sens = 0.5227` (`TP = 219`, `FN = 200`), `Spec = 0.9242` (`TN = 305`, `FP = 25`), `ECE-15 = 0.0504`, `NLL = 0.7695`, `Brier = 0.4251` (`splits/tab1_calibration_config.json:36-50`).
  - **Giới hạn thống kê bắt buộc nêu ngang cấp (bootstrap ghép cặp theo cụm, `2,000` lượt trên `32` cụm `StratifiedGroupKFold` của `595` chuỗi `OOF CV595`, `boot_seed = 20261219`, nguồn `results/phase8/oof_calibration_b/extra_cis.json:5-25` và `splits/tab1_calibration_config.json:27-34`):** `A2` (`OOF AUROC = 0.8464`) so với `A0` 3-seed ensemble (`OOF AUROC = 0.8351`) cho `ΔAUROC = +0.0113 [-0.0228, +0.0461]` (chứa `0`) và `ΔSens@Spec90 = -0.0678 [-0.1892, +0.2163]` (chứa `0`). Do đó **không tuyên bố `A2` vượt trội khả năng xếp hạng so với `A0`**; lý do triển khai `A2` là cải thiện hiệu chỉnh xác suất trên OOF (**`ECE-15: 0.1415 → 0.0701`, `ΔECE-15 = -0.0714 [-0.0965, -0.0378]`**; **`NLL3: 0.7824 → 0.6249`, `ΔNLL3 = -0.1576 [-0.2259, -0.0857]`**), tăng `Macro-F1` (`+0.0794 [+0.0046, +0.1437]`), khôi phục `Neutral recall` (`+0.3051 [0.0000, +0.5227]`) và ổn định hóa phương sai giữa các seed (`seed 43 = 0.7829` vs `seed 42 = 0.8486`). Vì chỉ có `32` cụm nên các khoảng CI bootstrap theo cụm này còn thô.
- **Đối chiếu số lượng kiểm thử tự động (`.venv` & `Python 3.10` `28` vs `29` passed):**
  - *`.venv` (`Python 3.12`, môi trường web không cài `torch`):* Con số `237 passed` ở cột mốc Phase 5 (`0d8d278`) là snapshot lịch sử; bản khóa ổn định `02c7bcc` (`2026-12-19`) đạt `317 passed, 0 failed, 20 skipped`. Sau khi bổ sung các bài test `Branch 5C` và `Medical Atlas Studio` trong working tree ngày `2026-12-20`, `pytest --collect-only` ghi nhận **`346` bài test được thu thập** (trạng thái log full-suite mới nhất trên đĩa ghi rõ là **`CHƯA XÁC MINH`** cho đến khi chạy chốt sau phiên đo `Branch 5C`).
  - *`Python 3.10` (môi trường kiểm chứng `torch` cho 3 file `tests/test_tab3_phase7d.py`, `tests/test_tab3_phase7e.py`, `tests/test_tab2_phase7f.py` — tổng cộng đúng **`29` bài test** khi chạy `--collect-only`):* (1) Chạy bằng `Python 3.10` mặc định (`torch 2.0.0+cpu`, chưa cài gói `onnx`) đạt **`28 passed, 1 skipped, 0 failed`** — test duy nhất bị skip là `tests/test_tab3_phase7e.py:47` (`test_opset17_memory_only`, qua `pytest.importorskip("onnx")`); (2) Chạy cùng `Python 3.10` kèm thư mục gói `onnx` cô lập có sẵn tại `results/branch5c/opset_deps` (`PYTHONPATH=results/branch5c/opset_deps`) đạt **`29 passed, 0 skipped, 0 failed`** (`28 + 1 = 29`).

### 5.2. Bảng Ma trận Bằng chứng Bảo vệ Đồ án (`Defense Evidence Matrix` — Dương & Âm/`HOLD` Ngang Cấp)

| Chặng / Hệ thống | Đóng góp Kỹ thuật & Mô hình (Đã Đóng Băng) | Bằng chứng Dương (Số đo & Nguồn) | Kết quả Âm / `HOLD` Ngang Cấp (Bằng chứng Trung thực) | Cơ chế "AI Biết Khi Nào Từ Chối" & Giới hạn |
| :--- | :--- | :--- | :--- | :--- |
| **Nền tảng Thị giác & Độ trễ CPU (`Gate B` / `Branch 5C`)** | Kiến trúc 2-Pass trên CPU 4 luồng logic (cắm sạc AC); `MediaPipe Full` + `ONNX Runtime` (`1 / 4 / 1` threads). | `Gate B` offline 4 lát cắt `REHAB24-6` (`max_side=640`, `num_poses=1`, `240` frame sau `5` warmup/lát, `splits/gate_b_comparison.json`): `runs.mediapipe_full_max640_p1.aggregate` `mean = 20.716 ms`, `med = 20.032 ms`, `p95 = 28.347 ms` (`48.271 FPS`, jitter lọc `0.000705`); `lite_max640_p1.aggregate` `mean = 16.720 ms`, `med = 15.178 ms`, `p95 = 23.709 ms`; `Tab 2` HTTP E2E AC (`30` lượt, `results/branch5c/benchmark_e2e_web_ac.json`): `med = 436.17 ms`, `p95 = 469.16 ms <= 1,000 ms`. | **`REJECTED` `RTMPose-t/s + YOLOX-tiny` ở Pass 1:** `K=1` `mean ~80 ms`, `K=5` `p95 = 77.32–94.97 ms`; **`HOLD` nghiệm thu WS synthetic/mannequin:** `100` frame synthetic (`p95 = 11.89 / 15.91 ms`) và mannequin 3D (`p95 = 22.23 / 23.45 ms`) đều có `quality_accepted_frames = 0`, không được tính là PASS webcam người thật. | Không hạ `QualityGate` để lấy số đẹp; tiêu chí Pass 1 chính là `server_ms` trên người thật (`capture_to_paint_proxy_ms` chỉ báo cáo minh bạch); chỉ đo đối chứng `Lite` nếu `server_ms` người thật vượt `35/45 ms`. |
| **Chặng 1 — Phát hiện (`Tab 1` · `Phase 8-Tab1` `Gate A`)** | 5 bước quét tư thế hình học chuẩn hóa + `A2` 3-seed `ST-GCN-lite` ensemble (`models/tab1_gait_a2_p8_v1.onnx`, `T = 1.0`, ngưỡng `0.7740661849134934`). | `OOF CV595` (`results/phase8/oof_calibration_b/extra_cis.json`, bootstrap `32` cụm): `AUROC = 0.8464`, `ECE-15 = 0.0701` (`ΔECE-15 = -0.0714 [-0.0965, -0.0378]` vs `A0`), `NLL3 = 0.6249` (`ΔNLL3 = -0.1576 [-0.2259, -0.0857]`); `TEST_SET (749)`: `AUROC = 0.8340`, `Spec = 0.9242`, `ECE-15 = 0.0504`. | **`HOLD` `T = 3.5`:** làm xấu hiệu chỉnh `TEST_SET` (`ECE-15 = 0.2149` vs `0.0504` ở `T = 1.0`); **`HOLD` ngưỡng OOF `0.3972`:** thất bại chuyển giao (`Spec TEST = 0.4848`); **`HOLD` `A4 Mirror` (`AUROC = 0.6335`), `A5 Jitter` (`0.8019`) & prior offset** (sụp lớp `Neutral`); `ΔAUROC` `A2 vs A0` (`+0.0113 [-0.0228, +0.0461]`) chứa `0`. | `QualityGate` + `Selective Prediction` (`ABSTAINED` bắt buộc quay lại, ẩn `%`); công khai `Sens = 0.5227` (bỏ sót `~47.7%` chuỗi dương), ngưỡng khóa từ `15` ca dương `VAL`, `TEST_SET` *prior diagnostic use disclosed*, subject-disjointness `UNVERIFIED`. |
| **Chặng 2 — Xác nhận (`Tab 2` · `Gate C`)** | `Auto-PII Redaction` + `HRNet-W18 FP32` 68 mốc (`models/tab2_xray_68lm.onnx`, `4` threads) + solver Cobb cổ điển `baseline_raw_max` + hướng lồi `AP`. | `Holdout 97` (`results/phase8/step0_recheck/claims_audit.json`): `Main Cobb MAE = 6.9357°`, sai số tuyệt đối p90 (AE) = `14.1511°`, `Convexity = 94.85%`, đúng bậc `65/97`, lệch `>= 2` bậc `2/97`; solver trên GT sạch đạt `MAE = 0.0026°`. | **`HOLD_CV_VERIFIED` `Phase 7f` (`HRNet-W18` + geometric midline loss `λ = 0.25`, `30` fits):** `CV384 Main Cobb MAE` xấu đi `9.7519° ± 0.9376° → 10.5365° ± 0.6081°` (`9.75° → 10.54°`, `+0.7846°`); **`HOLD` `cobb_solver_v2` (`centerline_spline_inflection`):** **product candidate opt-in, chưa xác nhận độc lập** (đổi định nghĩa hình học Cobb, sàn lỗi GT sạch `CV384 MAE = 3.8442°` / cực đại `128.8518°` ở ca `161 A AP`, tăng bỏ sót `@20° FN` `1.2% → 6.4%` trên `CV384`, đánh giá sau khi mở `Holdout 97`); **`HOLD` `4-pass TTA`** (`+2,368.9 ms` mean / `4,243.01 ms` p95; nguồn `results/2026-12-16/ai_reliability/tab2_risk_coverage_report.json`: `tta_interval_calibration.tta_extra_ms_mean`, `tta_extra_ms_p95`). | `Film Scope Gatekeeper` chặn `CHEST_INCOMPLETE` (`forward_blocked = True`); `SPECIALIST_REFERRAL_ADVISORY` trung tính ở `>= 20°` kèm sai số tuyệt đối p90 (AE) = `14.15°`; ngay cả khi chưa vượt mốc tham vấn (`< 20°`) vẫn cảnh báo sai số để người có triệu chứng đi khám; `Holdout 97` đã mở niêm phong. |
| **Chặng 3 — Đồng hành (`Tab 3` · `REHAB24-6`)** | 6 bài tập đối xứng + cặp ONNX `FT-1` pixel-metric (`tab3_ft1_geometry.onnx` + `tab3_ft1_residual.onnx`) + `FSM` đếm nhịp & chấm lỗi. | `NB4 LOSO (10 folds)`: giảm `3D Joint Angle MAE` từ `18.1406° → 9.3015°`; `FT-1 Cross-View` clean `Macro-F1`: `0.4983 → 0.5432` (vượt baseline hoán vị ngẫu nhiên `0.5084 ± 0.0028` thêm `+3.48` điểm phần trăm; nguồn `results/phase8/step0_recheck/claims_audit.json`: `tab3.ft1_cross_view_60folds_overall.pooled_clean.checkpoint_fallback` và `tab3.chance_and_majority_baselines_clean.overall.random_perm_mean_f1`). | **`HOLD` `Phase 7c-2c` (Ex2 dwell):** tăng `FP` và làm rơi `Spec` (`77.10% → 39.25%`); **`HOLD` `Phase 7d` (`18/18` inner fits):** `Ex4` `MAE 6.222° → 6.361°`, `Ex5` tăng nhịp dư `12.67 → 18.33`; **`HOLD` `Phase 7e`:** `0/6` bài đạt đồng thời cổng `c17→c18` & `c18→c17`; **`HOLD` `Leg Lunge` follow-up (`-0.0469`)**; hướng `c17→c18` của `FT-1` có CI chứa `0`. | Tạm dừng `AWAITING_ACK` ở `>= 20°` cho đến khi nhận `acknowledged === True`; cảnh báo tránh `Yoga` vặn xoắn sâu; chỉ `10` người trong `REHAB24-6`, chọn `Squats` & `Leg Abduction` để minh họa là hậu nghiệm (*post-hoc*), không tuyên bố cải thiện `MAE` góc `Squat` (`26.30°`). |

### 5.3. Giao thức Phiên Đo Độ Lặp Lại Kỹ Thuật `n = 3` & Nghiệm Thu Vật Lý `Branch 5C` (`KHÁM PHÁ`)
- **Phạm vi & Đạo đức (`KHÁM PHÁ`, không phải kiểm định lâm sàng):** Thực hiện trên **`n = 3` thành viên trưởng thành (`>= 18` tuổi) của nhóm phát triển** có ký `Informed Consent`, che mờ khuôn mặt, **không chụp hoặc thu thập X-quang cá nhân**, máy laptop luôn **cắm sạc AC**. Tuyệt đối không gắn nhãn kết quả này là kiểm định quần thể, không suy diễn độ nhạy/độ đặc hiệu thực địa và chỉ đóng một phần `UV-C1` (`20–30` tình nguyện viên độc lập giữ `DEFERRED / UNVERIFIED`).
- **Thiết kế đo lặp lại cho 3 chỉ số hình học Chặng 1 (`SHD_norm`, `PHD_norm`, `Trunk Tilt`):**
  - Mỗi thành viên thực hiện **tối thiểu `m >= 5` lượt quét độc lập** dưới cùng giao thức khoảng cách camera, chiều cao đặt máy và ánh sáng phòng; **giữa các lượt bắt buộc bước hẳn ra khỏi khung hình rồi bước vào đứng lại từ đầu** để đo đúng biến thiên tái định vị tư thế thực tế.
  - Báo cáo bảng số thô theo **từng người (`ID-01`, `ID-02`, `ID-03`)** (trung bình, `SD trong-người`, trung vị, `IQR` qua `>= 5` lượt của từng cá nhân).
  - Các chỉ số tổng hợp kèm theo dưới nhãn **`KHÁM PHÁ`**:
    1. **Sai số chuẩn phép đo (`SEM`)** tính trực tiếp từ **độ lệch chuẩn gộp trong-người (`SD trong-người`, $s_w = \sqrt{\frac{1}{n}\sum_{i=1}^{n} s_{w,i}^2}$)**: $\text{SEM} = s_w$. `SEM` gộp từ `3` người × `>= 5` lượt/người chỉ có tối thiểu `12` bậc tự do ($\text{df} = \sum_{i=1}^{3}(m_i - 1) = 12$ khi $m_i = 5$), nên là **ước lượng thô**.
    2. **Thống kê độ lệch cặp lượt đo (`Bland–Altman` lặp lại trong cùng người):** độ lệch trung bình ($\bar{d}$) và giới hạn đồng thuận `95% LoA` ($\bar{d} \pm 1.96 \cdot s_d$).
    3. **Ngưỡng thay đổi tối thiểu phát hiện được ở mức kỹ thuật (`MDC95`):** $\text{MDC}_{95} = 1.96 \times \sqrt{2} \times \text{SEM}$ — **ghi rõ đây là `MDC95` của quy trình đo trên 3 người nhóm phát triển**, chỉ phản ánh biên độ nhiễu đặt lại tư thế/keypoint của quy trình hiện tại, không dùng để kết luận biến thiên bệnh lý theo thời gian.
    4. **Hệ số tương quan nội lớp (`ICC(3,1)`):** **chỉ báo cáo ở mức mô tả**, không dùng suy luận thống kê vì `n = 3` người cho khoảng tin cậy quá rộng.
- **Đo đồng thời các hạng mục `Branch 5C` trong cùng phiên AC:** kiểm tra **tiêu chí Pass 1 chính `server_ms`** (`median/mean < 35 ms`, `p95 < 45 ms`; báo cáo kèm `capture_to_paint_proxy_ms`, `UV-A1`), `Peak RSS` `Uvicorn + Edge` (`UV-A2`), âm thanh giọng Việt + tiếng bíp (`UV-A3`), luồng Bước 1–5 + xuất PDF tiếng Việt không hiện `%` xác suất (`UV-A4`), đối chiếu nhịp người thật vs `FSM` cho cả **`Squats` và `Arm V-W`** (`UV-A5`), và tải `3` ảnh X-quang `AASCE` tập dev qua UI Edge đang mở (`UV-B1` / `FT-3`).

<a id="uv-register"></a>

### 5.4. Danh mục Kiểm kê Đầy đủ 14 Hạng mục `UNVERIFIED / OPEN` (Mã Cố định `UV-A1` .. `UV-D4`)

| Mã | Hạng mục chưa xác minh | Nhóm | Trạng thái hiện tại | Bằng chứng để đóng / Quy tắc công bố |
| :--- | :--- | :--- | :--- | :--- |
| `UV-A1` | Độ trễ Webcam người thật → UI ở Chặng 1 & Chặng 3 trên AC (`server_ms` chính: `median/mean < 35 ms`, `p95 < 45 ms`; `capture_to_paint_proxy_ms` chỉ báo cáo) | A · Phiên đo AC | `OPEN / UNVERIFIED` | Tải JSON `/?debug=1` trên phiên người thật `n = 3` (`quality_accepted_frames > 0`); chỉ đo đối chứng quan sát `Full` vs `Lite` nếu `server_ms` vượt ngưỡng, giữ mặc định `Full`. |
| `UV-A2` | `Peak RSS` toàn ứng dụng (`Uvicorn + Edge`) trong phiên người thật vận hành webcam | A · Phiên đo AC | `OPEN / UNVERIFIED` | Thu bằng `scripts/monitor_branch5c_ram.py --server-pid <PID> --output-json results/branch5c/ram_live_ac.json` xuyên suốt phiên đo AC. |
| `UV-A3` | Phát âm hướng dẫn tiếng Việt (`TTS` / `WAV` fallback) & tiếng bíp qua loa vật lý | A · Phiên đo AC | `OPEN / UNVERIFIED` | Xác nhận nghe thực tế ở Chặng 1, Phòng thở và Chặng 3 trên máy thật. |
| `UV-A4` | Luồng quét Chặng 1 đầy đủ Bước 1–5 (`NO_WALKING_MOTION`, đi bộ hoặc `SKIPPED_SPACE`) & xuất PDF tiếng Việt | A · Phiên đo AC | `OPEN / UNVERIFIED` | Hoàn tất lượt quét thật + mở kiểm tra file PDF xuất ra (không chứa `%` xác suất cá nhân, có đủ lưu ý độ nhạy `~0,52` và cảnh báo). |
| `UV-A5` | Đối chiếu đếm nhịp người thật ở Chặng 3 (`Squats` và `Arm V-W`) với `FT-1` + `FSM` | A · Phiên đo AC | `OPEN / UNVERIFIED` | Ghi nhận số nhịp tự đếm so với số nhịp hệ thống và file JSON hiệp tập trên `Squats` & `Arm V-W`. |
| `UV-B1` | Tải phim X-quang Chặng 2 qua giao diện trình duyệt Edge đang mở thật (`FT-3`) | B · Kiểm tra cục bộ | `OPEN / UNVERIFIED` | Tải `3` ảnh `AASCE` tập phát triển trực tiếp trên UI Edge AC, xác nhận thời gian phản hồi `<= 1,000 ms`, che PII, hướng lồi và hiển thị `SPECIALIST_REFERRAL_ADVISORY`. |
| `UV-B2` | Hiệu năng Chặng 2 & webcam khi laptop rút sạc chạy pin (`Battery Mode`) | B · Khóa chính sách | `OUT OF SCOPE / UNVERIFIED` | Đã khóa chính sách trạm vận hành **cắm sạc AC** xuyên suốt 6 tài liệu; giữ nhãn `UNVERIFIED` cho chế độ pin. |
| `UV-B3` | Quyền phân phối thương mại, giấy phép chi tiết mức tệp (`AASCE`, `Zenodo 4413665`) & phản hồi bảng xếp hạng `AASCE 128` | B · Quản trị dữ liệu | `UNVERIFIED` cho thương mại | Khóa phạm vi đồ án ở nghiên cứu học thuật phi thương mại, không tái phân phối dữ liệu gốc; đánh giá nội bộ trên split nhóm `384 / 97`. |
| `UV-C1` | Độ lặp lại kỹ thuật đa người (`20–30` tình nguyện viên độc lập vs `n = 3` thành viên nhóm phát triển) | C · Phạm vi thực nghiệm | `PARTIAL PLANNED (n = 3)` | Phiên `n = 3` (`>= 5` lượt/người bước ra rồi đứng lại, `SEM` `12` df ước lượng thô, nhãn `KHÁM PHÁ`) đóng phần nội bộ; cohort độc lập `20–30` người giữ `DEFERRED / UNVERIFIED`. |
| `UV-C2` | Triển khai Cloud HTTPS (`Branch 5E`), hiệu năng điện thoại vật lý thật & Pilot `Gate D` / `Ablation 2B` | C · Tùy chọn mở rộng | `PLANNED / DEFERRED / UNVERIFIED` | Giữ ngoài đường găng bảo vệ local AC (`375×812` mới kiểm trên Edge headless); chỉ mở khi có phê duyệt riêng. |
| `UV-D1` | Tính độc lập theo cá nhân (`Subject-disjointness`) giữa `FIT 595` / `VAL 149` / `TEST 749` trên `Scoliosis1K-Pose` | D · Giới hạn cố hữu | **Giữ `UNVERIFIED` cố hữu** | Thiếu bảng ánh xạ `1,493 → 1,050` từ tác giả gốc; chỉ kết luận ở mức chuỗi (`sequence-level`, `0` trùng `sequence_id`). |
| `UV-D2` | Tỷ lệ hiện mắc thực địa (`Prevalence` cho `PPV` Chặng 1) & tổng quát hóa ngoài `TEST 749` (*prior diagnostic use disclosed*) và ngoài `10` người `REHAB24-6` | D · Giới hạn cố hữu | **Giữ `UNVERIFIED` cố hữu** | Chỉ báo bảng `PPV` minh họa theo tỷ lệ giả định `2%–10%` kèm nhãn `UNVERIFIED`; đóng băng toàn bộ trọng số ONNX. |
| `UV-D3` | Xác nhận độc lập cho ứng viên `cobb_solver_v2` (`centerline_spline_inflection`) | D · Giới hạn cố hữu | **Giữ `UNVERIFIED` cố hữu** | `Holdout 97` đã mở niêm phong; giữ `baseline_raw_max` làm mặc định và ghi `cobb_solver_v2` là *product candidate opt-in, chưa xác nhận độc lập*. |
| `UV-D4` | Hiệu lực y khoa lâm sàng, bước cúi nghiêng `90°` 2D / ảnh chụp lại phim X-quang bằng điện thoại, sinh lý cơ hoành Phòng thở & định hướng đối tượng thiếu niên/học đường | D · Giới hạn cố hữu | **Giữ `UNVERIFIED` cố hữu** | Thuộc lộ trình `Phase 8-IRB` tại bệnh viện tương lai; không thu thập dữ liệu hay đo thử nghiệm trên trẻ vị thành niên. |

### 2026-12-21 · Medical Atlas Studio m7 · visual review

Edge 159.0.4402.55 on local Uvicorn, WebGL2 on and off at 1280×800, 1440×900 and 375×812. Independent review passed 96 sampled screenshots with no detected clipping, horizontal overflow, blank plates, console errors or HTTP errors. Mobile reading content scrolls vertically. Estimated figure height was 56.8–86.2% of stage height. All sampled states cleared the 55% floor. Some fell outside the preferred 65–80% range.

34 VP9 clips at 24 fps and 67 WebP images total 16,227,481 bytes. Separate checks loaded all 33 exercise angles and 27 branch plates. All 18 breathing crop pairs changed.

AC was detected at the start of the earlier performance.json reference during concurrent QA, before the redraw cap. Edge process RSS for Dead Bug was 656.1 MiB open and 656.2 MiB after closing. The breathing study measured 740.6 and 722.5 MiB. The earlier Canvas median was 1.5 ms with p95 4.9 ms. Browser RSS can count shared pages more than once. Windows reported power_plugged=False for both subsequent runs. Those results were excluded. Final AC performance, leak freedom, real webcam latency and physical audio remain UNVERIFIED. Branch 5C OPEN.

### 2026-12-21 · Stage 1 CV-Only Epoch-Sweep Diagnostics (`phanphat/posebalance-cv-diag-tab1-tab3`, `CHẾ ĐOÁN`)

- **Compute & Integrity:** Kaggle `Tesla T4` (`torch=2.11.0+cu130`), compute `3,710.65 s` (`≈ 1.03 T4-h`), wall-clock `4,288.9 s`, `13,619` rows in `results/diagnostics_cv/kaggle_output_tab1_tab3/stage1/epoch_history.jsonl`, `0` errors/NaNs/forbidden ratios, `test_749_scored = false`, `holdout_97_scored = false`, `outer_130_views_scored = false`. Full audit: `results/diagnostics_cv/kaggle_output_tab1_tab3/stage1_diagnostic_report.md` and `stage1_audit_summary.json`.
- **Tab 1 (`CV595`, `32` clusters, `MDE 80% = +0.0786`, power at `+0.015 = 7.7%`, ref `SE_clu = 0.01760`, median sweep `SE_clu = 0.02806`):**
  - Deployed `A2` refit confirmed at `E = 12` (`phase8_report.json` `"refit_epochs": 12`, `train_tab1_phase8_cv.py:74,894-896`). Parity disclosure: `A2_BASELINE_E12` (`seed=s`, prob-mean) scored `AUROC = 0.8260, NLL3 = 0.9039, ECE-15 = 0.0712, SD_seed = 0.04576` vs Phase 8 `A2` (`seed=s+1000*fold`, logit-mean) `AUROC = 0.8464, NLL3 = 0.6249, ECE-15 = 0.0701, Macro-F1 = 0.5456, Neutral recall = 0.5085, Sens@Spec90 = 0.4915`.
  - Complete `D-T1-01..12` table (`AUROC` / `Sens@Spec90` / `Macro-F1` / `NeuR` / `ECE-15` / `NLL3` / `E*`): `01` `0.8026/0.4237/0.4701/0.2373/0.0565/0.6913/-`; `02` `0.8390/0.5593/0.5147/0.3559/0.0926/0.6771/13.0`; `03` `0.8530/0.4576/0.4932/0.2203/0.0960/0.7290/-`; `04` `0.8246/0.4746/0.4560/0.3051/0.0485/0.8077/20.0`; `05` `0.8652/0.5763/0.5567/0.2373/0.0808/0.7913/-`; `06` `0.8310/0.3729/0.4589/0.3220/0.0393/0.8023/16.0`; **`07` (`Warmup3+Cosine+Clip E=30`) `0.9010/0.6441/0.5607/0.3051/0.0417/0.5240/-` (`ΔAUROC = +0.0750 [+0.0381, +0.1262]`, `SD_seed = 0.0108`, `gate=False` due to `NeuR < 0.40`)**; `08` `0.8254/0.5085/0.4401/0.2034/0.0616/0.8810/10.0`; `09` `0.9009/0.6102/0.5674/0.2373/0.0998/0.6375/-`; `10` `0.8923/0.6441/0.4997/0.4915/0.0684/0.7118/12.0`; `11` `0.8935/0.5932/0.5230/0.1356/0.1191/0.8914/-`; `12` `0.8224/0.3898/0.4510/0.3220/0.0405/0.8770/13.0`.
  - **Verdict:** **Headline Tab 1 remains `A2 TEST 0.8340`.** **mất ổn định tối ưu ở LR hằng; 100 epoch overfit** (`E = 60..100`: `trCE -> 0.0017`, `trAUC -> 1.0000`, `val NLL3 -> 0.8914`, `NeuR -> 0.1356`). `D-T1-07` (`E = 30`) is **`EXPLORATORY, CV-only, ổn định qua chia lại CV nội bộ ở Stage 2 và v2`**. Gate status: `HOLD`.
- **Tab 3 (`Phase 7d` `18`-fit Cross-View inner split, `D-T3-01..06`):**
  - Full-epoch pixel-target `MSE (deg²)` (`train` vs `val Cross-View`): `D-T3-01 (E=12)` `109.97` vs `501.54` (`sdF=118.52, sdS=8.99`; matches `18` `ft1_aspect_inner` checkpoints `501.5378 deg²`); `D-T3-02 (ES E_max=12)` `E*=9.0 [6..12]`; `D-T3-03 (E=30)` `71.58` vs `558.42` (`+11.3%`); `D-T3-04 (ES E_max=30)` `E*=12.0 [4..26]`; `D-T3-05 (E=60)` `49.58` vs `655.15` (`+30.6%`; `val` trends upward with fluctuations from `439.03` at `E=1`); `D-T3-06 (ES E_max=60)` `E*=12.0 [4..24]`.
  - Auxiliary `MAE/F1` disclosure: Stage 1 JSON added residual onto `rec["raw"]`; patched to `rec["pixel"]` and rechecked locally (`0-GPU`) on the `18` `E=12` checkpoints: `MAE1.0 = 14.5718°`, `MAE0.5 = 13.5474°`, `MF1_parent = 0.5316`, `MF1_ft1 = 0.5432` (`6,342` clean rep-views).
  - `NB4 LOSO MAE` CI granularity: `tab3_calibration_results.json` (`sources.gate_b.candidates.residual_mlp.loso.cal_mae_deg`) `9.3015° ± 0.0122°` is across `3` seed means; `10`-participant bootstrap `95% CI` (`cpu_report_local.json`, `1,000` resamples `person_id`) is `raw 18.1406° [17.4264°, 19.0263°]`, `α=0.50 11.6470° [11.0792°, 12.3171°]`, `α=1.00 9.3015° [8.5698°, 10.1592°]`.
  - **Verdict:** **Cross-View overfit sau minimum MSE ở epoch 1.** Reject extending epochs past `12`; keep frozen `FT-1 (E=12)`.

## Đóng nghiên cứu CV và giữ nguyên triển khai

| Tab | Quyết định | Bằng chứng quyết định | Điều còn thiếu |
|---|---|---|---|
| 1 | A2 E12, v2 HOLD | D-T1-07 tăng AUROC nhưng giảm recall Neutral | UV-D1, kiểm định độc lập |
| 2 | HRNet-W18 FP32, HOLD | E100 giảm sai số Cobb trung bình nhưng giảm Convexity | Độ ổn định giữa seed |
| 3 | FT-1 E12, HOLD | E30 và E60 tăng sai số góc trên inner | Đếm fallback thực tế |

### Tab 1 · CV595 và kiểm toán v2

Nguồn tại `results/diagnostics_cv/tab1_v2_audit/` gồm `t1_audit.log`, `t1_audit/tab1_v2_audit_report.json` và `t1_audit/tab1_audit_oof_logits.csv` (SHA-256 `2d7f7bd5793d785471b8b9e044d76297be7862fd5e4506da7af181e450ee9480`). 595 chuỗi gồm 477 Negative, 59 Neutral, 59 Positive. Cả 83.895 dòng có logits hữu hạn, không thiếu giá trị và `epoch_captured == max_epochs`. Mỗi ô gồm 595 dự đoán OOF ở epoch cuối cố định, không chọn epoch theo validation.

- SGKF (42, 777, 2026) có 13 cấu hình × 3 split × 3 seed = 117 ô. RAND106 và RAND107 chỉ thêm 4 × 2 × 3 = 24 ô. Tổng **141 ô duy nhất × 595 = 83.895**. Hai bảng đại diện 153 lượt tính, chung 12 ô SGKF42.
- Seed gốc 42/43/777, seed chạy bằng seed gốc + 1000 × fold. Với từng split, điểm số là softmax P(lớp Positive) từ logit trung bình của 3 seed. Dùng `eval_label` cho permutation. AUROC và Sens@Spec90 đo Positive so với phần còn lại. Sens90 là độ nhạy lớn nhất khi specificity ≥ 0,90 trên OOF, không phải độ nhạy ở ngưỡng triển khai.
- Bảng dùng số JSON tại T=1, trung bình đều ba split sau làm tròn từng split. Với INDEP D-T1-07, tính trực tiếp trước làm tròn cho Macro-F1 0.5508 và ECE 0.0566. ECE tính trên logits gộp cũng có thể khác trung bình ECE theo split.

#### SGKF

| Cấu hình | AUROC | Sens@Spec90 | Macro-F1 | Neutral recall | ECE-15 | NLL3 |
|---|---:|---:|---:|---:|---:|---:|
| `A2_E12_CONTROL` | 0.8248 | 0.4350 | 0.4776 | 0.4294 | 0.0703 | 0.7563 |
| `COS_W0_C0_E12` | 0.8493 | 0.5424 | 0.4957 | 0.3672 | 0.0906 | 0.7351 |
| `COS_W1_C1_E12` | 0.8753 | 0.5650 | 0.5358 | 0.3898 | 0.0462 | 0.6398 |
| `FACT_CONST_W0_C0_E30` | 0.8572 | 0.4915 | 0.4893 | 0.2542 | 0.1199 | 0.7322 |
| `FACT_CONST_W0_C1_E30` | 0.8441 | 0.5706 | 0.4991 | 0.2316 | 0.1345 | 0.8069 |
| `FACT_CONST_W1_C0_E30` | 0.8433 | 0.4689 | 0.4914 | 0.2655 | 0.1228 | 0.7806 |
| `FACT_CONST_W1_C1_E30` | 0.8482 | 0.4972 | 0.4927 | 0.2034 | 0.1543 | 0.8368 |
| `FACT_COS_W0_C0_E30` | 0.8919 | 0.6045 | 0.5397 | 0.3333 | 0.0567 | 0.5864 |
| `FACT_COS_W0_C1_E30` | 0.9002 | 0.6780 | 0.5394 | 0.3277 | 0.0600 | 0.5692 |
| `FACT_COS_W1_C0_E30` | 0.8967 | 0.6328 | 0.5399 | 0.3164 | 0.0569 | 0.5708 |
| `D-T1-07` | 0.9005 | 0.6723 | 0.5386 | 0.2768 | 0.0666 | 0.5719 |
| `PERM_WITHIN_CLUSTER` | 0.5492 | 0.1356 | 0.3425 | 0.1412 | 0.0825 | 0.9295 |
| `PERM_GLOBAL` | 0.4609 | 0.1073 | 0.3316 | 0.2034 | 0.0810 | 0.9474 |

#### INDEP

| Cấu hình | AUROC | Sens@Spec90 | Macro-F1 | Neutral recall | ECE-15 | NLL3 |
|---|---:|---:|---:|---:|---:|---:|
| `A2_E12_CONTROL` | 0.8217 | 0.4294 | 0.4869 | 0.4802 | 0.0803 | 0.7347 |
| `D-T1-07` | 0.8981 | 0.6780 | 0.5507 | 0.3164 | 0.0565 | 0.5402 |
| `PERM_WITHIN_CLUSTER` | 0.5566 | 0.1412 | 0.3576 | 0.1412 | 0.0927 | 0.9144 |
| `PERM_GLOBAL` | 0.4945 | 0.1186 | 0.3452 | 0.2316 | 0.0748 | 0.9266 |

INDEP dùng SGKF42 và hai cách chia cụm RAND106/107. ARI từng cặp 42–106, 42–107, 106–107 lần lượt 0.256, 0.236, 0.228. Cả hai bảng tái sử dụng cùng 595 chuỗi. Chín cấu hình còn lại không có RAND106/107.

#### Factorial, replication và điều kiện thay mô hình

Ở E30, 2 lịch LR × warmup 0/3 epoch × clipping tắt/1.0 tạo tám ô. `D-T1-07` chính là COS W1 C1 E30. Hiệu ứng chính trung bình lên AUROC của cosine so với LR hằng là **+0.0491**, warmup −0.0012 và clipping +0.0010. Cosine đóng góp lớn nhất trong thiết kế này. Chưa chứng minh hai yếu tố còn lại bắt buộc hoặc có cấu hình tối ưu toàn cục.

| So sánh D-T1-07 với A2 E12 | A2 | D-T1-07 | ΔAUROC | CI 95% ghép cặp theo cụm |
|---|---:|---:|---:|---|
| Stage 2 replication | 0.8179 | 0.9022 | +0.0842 | [0.0573, 0.1104] |
| v2 SGKF | 0.8248 | 0.9005 | +0.0757 | [0.0417, 0.1030] |
| v2 INDEP | 0.8217 | 0.8981 | +0.0764 | [0.0397, 0.1080] |

CI trích từ báo cáo bootstrap 2.000 lượt trên 32 cụm, bao gồm `stage2_tab1_tab3/s2_a/tab1_replication_report.json` dưới `results/diagnostics_cv/`. Tiêu chí chính Stage 2 được chọn sau khi xem Stage 1 split 42. Hướng cải thiện lặp lại nội bộ, số từng lần chạy khác nhau, nguyên nhân chênh lệch UNVERIFIED. Chưa có external validation. Các CI từng so sánh không loại bỏ thiên lệch chọn cấu hình.

Giữ gate gốc tại `scripts/diagnose_cv_epochs_tab1_tab3.py` (TAB1_PROMOTION_GATE). ΔAUROC ≥ 0.015, cận dưới CI 95% > 0, ECE-15 ≤ 0.0750, NLL3 ≤ 0.6249 và Neutral recall ≥ 0.40. Không ứng viên v2 nào qua đủ. D-T1-07 giảm Neutral recall từ 0.4294 xuống 0.2768 (Δ bootstrap −0.1525, CI [−0.2396, −0.0115]). COS W1 C1 E12 còn trượt NLL3. Nếu có dữ liệu độc lập, ưu tiên nghiên cứu FACT_COS_W0_C1_E30 (ΔAUROC +0.0753, CI [0.0430, 0.1002]), vẫn trượt Neutral và thiếu hai split RAND.

Giữ **A2 E12, AUROC TEST 0.8340** theo báo cáo lịch sử đã công khai việc xem TEST trước đó. Chọn lại bằng TEST 749 gây thiên lệch. Chỉ 15 ca Positive tại VAL149 khiến một ca tương ứng 1/15 độ nhạy. Không refit, chọn lại ngưỡng hoặc chấm lại TEST.

#### Kiểm soát rò rỉ và nhiệt độ

25/25 fold không giao cụm theo 32 nhóm nhân trắc giả định. Oracle dùng tỷ lệ Positive của chính cụm chứa chuỗi (kể cả nhãn chuỗi đó), AUROC 0.7303 chỉ mô tả phân bố. Hoán vị nội cụm giữ số lượng từng lớp mỗi nhóm (đổi 30.92% nhãn), toàn cục giữ tổng từng lớp (đổi 35.29%). Global gần chance là tín hiệu tích cực. Within khoảng 0.55 có thể phản ánh phân bố nhóm. Mỗi kiểu chỉ có một hoán vị cố định. Các seed huấn luyện không tạo phân phối null đủ để kết luận ý nghĩa thống kê. **UV-D1 vẫn UNVERIFIED** vì không có ánh xạ danh tính đã xác minh.

| Logits OOF gộp 3 split | T tối ưu NLL nhị phân | T tối ưu NLL ba lớp | T theo Option B (nhị phân / ba lớp) |
|---|---:|---:|---|
| D-T1-07 SGKF | 1.650874 | 1.511599 | 1.650874 / 1.511599 |
| D-T1-07 INDEP | 1.578196 | 1.398412 | 1.578196 / 1.398412 |
| COS_W1_C1_E12 SGKF | 0.974423 | 0.954073 | 1 / 1 |
| FACT_COS_W0_C1_E30 SGKF | 1.486483 | 1.371726 | 1.486483 / 1.371726 |

Option B giữ 1 khi T thuộc [0.80, 1.25], ngoài khoảng dùng T OOF cho đúng mục tiêu. Với D-T1-07 SGKF, T nhị phân giảm NLL nhị phân 0.2491 → 0.2247 và ECE gộp 0.0654 → 0.0366. Fit và đo trên cùng 1.785 dự đoán lặp của 595 chuỗi nên calibration ngoài mẫu còn UNVERIFIED. T vô hướng dương giữ nguyên argmax ba lớp. A2 triển khai vẫn T=1.

### Tab 2 · CV384, seed 42

`results/diagnostics_cv/stage2_tab2/s2_b/` gồm `tab2_diag_report.json`, `epoch_history_tab2.jsonl` và `plots/tab2_epoch_curves.png`. Trung bình đều 5 fold tại epoch cuối của từng lịch, tách 950 dòng theo fold khỏi 190 dòng tổng hợp.

| E | Train eval loss | Val eval loss | NME | Main Cobb MAE | Convexity |
|---:|---:|---:|---:|---:|---:|
| 30 | 0.4130 | 11.5026 | 0.021853 | 8.9294° | 92.96% |
| 60 | 0.1110 | 13.2586 | 0.021781 | 9.1773° | 92.45% |
| 100 | 0.0489 | 13.9497 | 0.021306 | 8.3903° | 91.92% |

9.6972 là minimum val loss tại epoch 11 của lịch E30. E60 xấu hơn E30 về NME ở 2/5 fold nên chưa chạm quy tắc bỏ qua E100 (≥3/5). E100 cải thiện NME và Main MAE so với E30 nhưng giảm Convexity 1.04 điểm phần trăm và tăng val loss. Chỉ một seed. Giữ Gate C và HRNet-W18 FP32.

### Tab 3 · Cross-View inner sau bản vá

`results/diagnostics_cv/stage2_tab1_tab3/s2_a/` gồm `tab3_postpatch_report.json`, `epoch_history_tab3_postpatch.jsonl` và `plots/tab3_epoch_curves_postpatch.png`. Tách 1.836 dòng theo fit khỏi 102 dòng tổng hợp. Mỗi lịch có 18 fit, 3 nhóm × 2 hướng × 3 seed. Nhãn log `outer_fixed` thuộc vòng chẩn đoán inner, không phải chấm outer 130 view.

| E | Train MSE (deg²) | Val MSE (deg²) | MAE full pooled | MAE α0.5 pooled | Clean F1 FT-1 pooled |
|---:|---:|---:|---:|---:|---:|
| 12 | 109.975 | 501.538 | 14.5718° | 13.5474° | 0.5432 |
| 30 | 71.581 | 558.422 | 15.5319° | 13.6979° | 0.5413 |
| 60 | 49.579 | 655.151 | 16.4570° | 13.7987° | 0.5408 |

MSE trung bình đều theo fit. MAE full trung bình đều 18 fit lần lượt 14.5457°, 15.5063°, 16.4303°. JSON pooled chia tổng sai số cho tổng phần tử và tính F1 trên rep gộp. PRE_PATCH dùng `rec["raw"]` khi cộng residual cho MAE/F1. POST_PATCH ưu tiên `rec["pixel"]`, số fallback thực tế UNVERIFIED. Val MSE thấp nhất ở epoch 1 rồi tăng có dao động trong khi train MSE giảm. Bootstrap ghép cặp theo 10 người trong report cho E60 trừ E12 có ΔMAE full +1.8853° [1.6303, 2.1164], ΔMAE α0.5 +0.2513° [0.1112, 0.3852] và ΔClean F1 −0.0024 [−0.0164, 0.0089]. Chưa có cải thiện F1 đáng tin cậy. Giữ FT-1 E12.

**Phase 6 · Core Stability v4** — `#training/core` uses seven M9.3 MP4 loops for five demonstrations (two Side Plank sides and floor/elevated plank), static WebP previews and a separate full sequence. Pages includes these eight MP4s only. Check playback, reduced motion and seeking after build. Default floor plank has a straight shoulder–hip–ankle axis inclined 8.59° in profile. The separate raised-foot illustration is horizontal (0°). These are rig measurements only. Clinical accuracy and target laptop performance remain UNVERIFIED.

### Cập nhật kiểm toán CV và quyết định giữ triển khai

- Tab 1 giữ A2 TEST 0.8340 theo hồ sơ cũ. LR hằng có dấu hiệu mất ổn định tối ưu, 100 epoch có dấu hiệu overfit. D-T1-07 ổn định qua chia lại CV nội bộ (3 split), chưa xác nhận độc lập và chưa thay model. Điểm cuối được chọn sau khi xem split 42.
- Trên hai split 42 và 2026, AUROC trung bình C0 → C3 tăng 0.8535 → 0.9053. A2 vẫn tốt hơn C3 về ECE và recall Neutral, trong khi C3 tốt hơn về NLL. Đối chứng chỉ hoán vị train cho AUROC 0.4577 và 0.4293, giá trị sau thấp hơn dải kỳ vọng, cả hai dưới mốc dừng 0.58. C0..C5 là phân tích hồi cứu. Chỉ đối chứng nhãn hoán vị train và kiểm T_OOF là tiền kiểm của vòng này theo `results/audit_bundle/prereg_stage3.json`. Điểm số là softmax P(lớp Positive) từ logit trung bình của 3 seed. Sens@Spec90 dùng ngưỡng theo OOF (oracle), không phải ngưỡng khóa từ VAL.
- Tab 2 giữ nguyên số epoch. Gate C đã so HRNet-W18 với RTMPose-s/m chính thức trên CV384. Không có bằng chứng cải thiện đáng kể khi tăng epoch với 1 seed. Kernel B dùng 10.47 T4-h compute so với dự toán 3.8 T4-h. Flip-TTA KHÁM PHÁ, CV-only, HOLD vì p95 ONNX CPU trên AC từ file đến Cobb là 1.151,99 ms, vượt 1.000 ms.
- Tab 3 HOLD. Sai số validation tăng sớm khi đổi góc máy c17 ↔ c18 trên 10 người, phù hợp với lệch miền. Chưa tách được tác động riêng của camera và người tập. Branch 5C OPEN, phiên AC người thật vẫn UNVERIFIED. CI ghép cặp theo người dùng 2.000 lượt bootstrap đã công bố. Mannequin và smoke test không được tính là bằng chứng trên người thật.
- C3 so với C0 tăng AUROC 0.0518 (CI 95% 0.0269 đến 0.0834) và Sens@Spec90 tăng 0.4746 → 0.7288. Bootstrap ghép cặp 2.000 lượt theo 32 cụm giả định, cùng trọng số cho hai split. Cụm dựa trên tỷ lệ xương, không xác lập danh tính (UV-D1).
- Ở E30, cosine so với LR hằng khi đều clip (C4−C1) tăng 0.0480 AUROC. Thêm warmup (C3−C4) tăng 0.0030, thêm clip khi đã có warmup và cosine (C3−C2) tăng 0.0037. Kéo dài lịch từ E12 lên E30 (C3−C5) tăng 0.0283. Các đối chiếu có điều kiện, không cộng dồn. Đòn bẩy chính là lịch cosine quanh E30. Warmup và clip riêng lẻ tăng ≤ 0.004 AUROC, trong nhiễu (CI 95% lần lượt [−0.0015, 0.0087] và [−0.0005, 0.0096]). LR hằng + clip E30 không cho thấy lợi ích AUROC rõ so với C0 (Δ +0.0008, CI [−0.0261, 0.0287]).
- Đánh đổi C0 → C3 tại T gốc gồm ECE-15 0.0585 → 0.0657, Neutral recall 0.5000 → 0.2881 và NLL3 0.6633 → 0.5537. T nhị phân / đa lớp ở split 42 là 1.5712 / 1.3862 và split 2026 là 1.6720 / 1.5658, đều ngoài [0.80, 1.25]. Không áp dụng lên runtime. C3 không qua quy tắc giữ T = 1 của T_OOF (1.39–1.67). Neutral recall giảm 0.50 → 0.29 và ECE không cải thiện.
- Main MAE E30 / E60 / E100 lần lượt 8.9294° / 9.1773° / 8.3903°. Mức giảm 0.5391° nhỏ hơn SD giữa seed 0.9376° của control Phase 7f khác đợt. So sánh mô tả, chưa chứng minh chạm trần. Best epoch trên validation chỉ là oracle tham khảo.
- KHÁM PHÁ flip-TTA trên CV384, 3 seed control Phase 7f. Main MAE 9.756° → 8.424°, Δ −1.332° (CI 95% −2.015 đến −0.663 theo 199 nhóm bệnh nhân). p95 dự đoán và Cobb trên PyTorch CPU 642.44 → 1236.49 ms (1.925×). Đo độ trễ riêng trên 40 ảnh CV sau 5 lượt làm nóng với ONNX triển khai sẵn, 4 luồng CPU, 2 lượt tuần tự. Đọc file, che PII, kiểm chất lượng, CLAHE, dự đoán, hoàn nguyên 17 nhóm góc theo [1,0,3,2], lấy trung bình tọa độ rồi tính lại Cobb và hướng lồi theo L5. Có 34 lượt trả Cobb, 6 lượt không trả Cobb được báo riêng. Median 906.40 ms, p95 1151.99 ms. Chỉ đo thời gian trên mô hình đã fit, không dùng để đánh giá độ chính xác OOF hay hiệu năng trình duyệt.
- Tab 3 sau vá pixel, E12 → E60, MAE gộp 14.5718° → 16.4570°, Δ +1.8853° [1.6303, 2.1164]. Δ Macro-F1 clean FT-1 −0.0024 [−0.0164, 0.0089]. CI 95% có sẵn dùng 2.000 lượt ghép cặp theo người. Biểu đồ trung bình theo job khác số gộp.

Đối chiếu chi tiết ở results/audit_bundle/claims_to_evidence.csv.


### Tab 2 · Tách kiểm tra ảnh gốc khỏi mặt nạ PII

Ở lượt trước, 6 ảnh CV (index 6, 14, 15, 19, 21, 42) bị `BORDER_CLIPPED` trước ONNX do vùng che PII làm tăng tỷ lệ pixel bão hòa ở viền. API một lượt cũng gặp lỗi. WebApp kiểm chất lượng ảnh gốc trước khi che, giữ nguyên ngưỡng. Khi bật che PII, chỉ ảnh đã xử lý đi vào suy luận và bản xem trước.

Sau sửa, API một lượt qua TestClient và flip-TTA đều trả Cobb trên 40/40 ảnh CV. Đây là kiểm tra kỹ thuật trên ảnh phát triển, không đo độ chính xác. Flip-TTA KHÁM PHÁ vẫn HOLD. Phiên AC tuần tự từ file đến Cobb có mean 1.067,25 ms, median 982,84 ms và p95 1.474,36 ms trên 40 lượt sau 5 lượt làm nóng. Mẫu nhỏ, không so trực tiếp tốc độ với 34 lượt trước, không bao gồm HTTP. Branch 5C OPEN.

Nguồn cục bộ trong `results/branch5c/` gồm `quality_baseline.log`, `quality_after40.log` và `onnx_flip_ac_after.json` (rows, summary).

### Tab 2 · Cách ly kết quả giữa các lượt tải phim

Kiểm thử hồi quy Tab 2 trên Edge headless 1280×800 và 375×812 qua Uvicorn đạt cả hai kích thước với phản hồi mô phỏng (đổi phim, vùng che, Advisor đến muộn, HTTP 400, mất mạng). TestClient kiểm riêng việc giữ hồ sơ sau QUALITY_REJECTED. Không đo lại độ trễ hay độ chính xác. Flip-TTA vẫn HOLD.

### Tab 2 · Phạm vi phim và chuyển hồ sơ

Hồi quy phạm vi phim bằng 11 trường hợp giả lập trong tests/test_advisor.py kiểm tra cả văn bản gửi tới fpdf2. Đã tái hiện lỗi cờ chuỗi false và thiếu phạm vi phim trước khi sửa. Edge headless 1280×800 và 375×812 qua Uvicorn đạt các kiểm tra chuyển hồ sơ và chặn phim ngực với phản hồi mô phỏng. Webcam thật UNVERIFIED trong vòng này.

### Phase 5 · Quyền truy cập hồ sơ và PDF

Hồi quy phân quyền với TestClient và cơ sở dữ liệu thử. Edge headless 1280×800 và 375×812 tải PDF thật qua cả hai trình xử lý nút, đăng nhập hồ sơ khác và khởi tạo lại phiên khách sau token không hợp lệ. Các nút PDF được kích hoạt bằng script. Phản hồi X-quang mô phỏng. Chưa đo lại độ trễ HTTP sau đổi xác thực (UNVERIFIED).

### Phase 5 · Điều hướng Astra và vùng chạm

Edge headless với Uvicorn, giảm chuyển động và camera giả lập từ chối quyền. Trước sửa, liên kết điều hướng cao 32 px ở 375×812 và 41 px ở 1280×800, nút menu cao 36–38 px. Sau sửa, cả hai kích thước đều tràn ngang 0 px và không có button, a[href] hoặc phần tử role=button hiển thị dưới 44×44 px trong 7 trạng thái kiểm tra (trang chủ, Tập luyện, Nghiên cứu, ba tab và menu). Không suy rộng sang mọi trạng thái hoặc thiết bị thật.


### Phase 5 · Hồi quy Phát hành & Hiệu năng UI 3 Viewport (2026-12-22)

- `.venv` full `pytest`: `383 passed, 23 skipped, 0 failed, 8 subtests passed` (`105.14s`), gồm bộ P0 Privacy/API/WS (`122 passed, 0 failed` ở lần chạy riêng).
- Python 3.10 (`test_tab3_phase7d`, `test_tab3_phase7e`, `test_tab2_phase7f`, `test_tab1_v2_audit`): `33 passed, 1 skipped, 0 failed` (`242.71s`).
- Node/JS: `node --check web/static/app.js`, `test_tab1_scan_ui.cjs`, `test_breath_timing.mjs`, `test_tab3_timing.cjs` đều `PASS`.
- Khóa toàn vẹn: `6/6` Phase 4 SHA-256 LF locks `MATCH` với `locked_protocol.json`; `6/6` hash `models/models_manifest.json` `MATCH`.
- Edge headless (`tests/check_workspace_ui.py --profile`, live Uvicorn DB cô lập): `0` tràn ngang, `0` nút `< 44×44 px`, `0` lỗi console/HTTP, đạt kiểm thử mô phỏng HTTP 500 trên PDF (không gọi `window.alert`), Q&A và Auth ở đủ 3 viewport:
  - `375×812`: LCP `236–568 ms`, CLS `0.031–0.034`, `longTasks` `1–2`, `load` `283–670 ms`, `1,225,669 bytes` (`styles.css` `308,753 B`, `chart.umd.min.js` `206,189 B`, `app.js` `191,493 B`, `discovery_start_editorial.webp` `106,132 B`).
  - `1280×800`: LCP `320–372 ms`, CLS `0.0009`, `longTasks` `2–3`, `load` `304–598 ms`, `1,225,669 bytes`.
  - `1440×900`: LCP `272–404 ms`, CLS `0.0006–0.0042`, `longTasks` `2`, `load` `239–756 ms`, `1,225,669 bytes`.
- Edge headless `--pages` (`/PoseBalance/`): `0` tràn ngang, `0` nút `< 44×44 px`, `0` lỗi; `375×812` LCP `188 ms`, CLS `0.074–0.084`; `1280×800` LCP `228–248 ms`, CLS `0.0008–0.0009`; `1440×900` LCP `232–308 ms`, CLS `0.0006`.
- `tests/check_tab2_upload_ui.py`: `PASS`. Kết quả này chỉ phản ánh tải trang và tương tác giả lập trên laptop dev; hiệu năng webcam người thật, âm thanh và độ lặp lại `n=3` vẫn `UNVERIFIED` cho tới khi chạy phiên AC Branch 5C.

### Phase 5 · Kiểm chứng tài sản minh họa `rehab60v1` (2026-12-23)

- Blender 5.3.0 CLI xác thực Base Mesh nguyên bản `GEO-body_male_realistic` (`human_base_meshes_bundle.blend`): `(10582, 3)` đỉnh, SHA-256 prefix `38989292ed2dd123`.
- Render offline hoàn tất 7 bài tập (`248.0 s` CPU, `min_y = 0.0000` ở mọi frame mẫu và mọi frame mã hóa):
  - `01-arm-abduction.mp4`: `360` frame, `169,631 B` (`webp`: `11,710 B`)
  - `02-arm-vw.mp4`: `360` frame, `144,246 B` (`webp`: `10,510 B`)
  - `03-elevated-pushup.mp4`: `360` frame, `310,434 B` (`webp`: `14,750 B`)
  - `04-leg-abduction.mp4`: `480` frame, `293,296 B` (`webp`: `11,406 B`, tay chống hông đối xứng, sáng cơ mông nhỡ đúng bên chân đang dang `t<0.5 ⇒ r/x>0`, `t≥0.5 ⇒ l/x<0`)
  - `05-leg-lunge.mp4`: `480` frame, `483,622 B` (`webp`: `11,072 B`, tay chống hông đối xứng qua wrapper `render_rehab60v1.py`, giữ nguyên `scripts/atlas_m93.py`)
  - `06-squat.mp4`: `360` frame, `334,856 B` (`webp`: `10,536 B`)
  - `10-wall-slide.mp4`: `360` frame, `153,428 B` (`webp`: `11,100 B`)
  - Tổng 7 MP4 `rehab60v1`: `1,889,513 B`.
- Không phát sinh số liệu ML/lâm sàng mới; các video này không được tính là bằng chứng người thật Branch 5C.

### Phase 5 · Kiểm toán & Render Core v5 (2026-12-24)

- Giữ nguyên **Base Mesh gốc** `GEO-body_male_realistic` (`(10582, 3)` đỉnh, SHA-256 prefix `38989292ed2dd123`). Render offline hoàn tất `8` clip với rig `5` ngón MCP/CMC + bù độ đầy đặn mô mềm theo pháp tuyến mượt (`_vertex_normals()` trên `BASE_RF`, sửa dấu gập `+b` xuống thảm, hạ vòm lòng bàn tay, gỡ móc PIP, khoảng hở liền kề `0.00141 / 0.00147 / 0.00454`), bản lề khuỷu chuẩn hóa `0.044` + mỏm khuỷu `accent_elbows()` và tay nằm ngửa phẳng sàn (`min_y = 0.0000` ở mọi frame, sai số xương cứng tối đa `3.89e-16`, `305.9 s` CPU):
  - `03a-side-plank.mp4`: `540` frame, `710,252 B` (`webp`: `22,566 B`, `raw_wrap_MAD=0.0006`)
  - `03b-side-plank.mp4`: `540` frame, `712,183 B` (`webp`: `22,546 B`, `raw_wrap_MAD=0.0006`, đối xứng 1:1)
  - `04-bridge.mp4`: `480` frame, `423,441 B` (`webp`: `19,284 B`, `raw_wrap_MAD=0.0019`, khuỷu hạ phẳng sàn, `fingers y_min=0.0051`, `palm=0.0073`)
  - `05-plank.mp4`: `480` frame, `92,634 B` (`webp`: `14,824 B`, `raw_wrap_MAD=0.0001`, thở isometric + mỏm khuỷu `90°` rõ nét)
  - `plank-level.mp4`: `480` frame, `83,432 B` (`webp`: `12,986 B`, `raw_wrap_MAD=0.0000`, bục vát cạnh + thở isometric)
  - `06-cat-cow.mp4`: `480` frame, `640,876 B` (`webp`: `21,892 B`, `raw_wrap_MAD=0.2065`, `B_neut=1.40`, `fingers y_min=0.0000`, `palm=0.0051`)
  - `07-pelvic-tilt.mp4`: `480` frame, `241,671 B` (`webp`: `18,180 B`, `raw_wrap_MAD=0.0001`, khuỷu hạ phẳng sàn, `fingers y_min=0.0047`, `palm=0.0068`)
  - `08-childs-pose.mp4`: `480` frame, `303,467 B` (`webp`: `18,986 B`, `raw_wrap_MAD=0.0001`, `fingers y_min=0.0000`, `palm=0.0036`, `foot_rot()` hết xoắn chân)
  - Giữ nguyên `01-dead-bug.mp4` (`828,919 B`) và `02-bird-dog.mp4` (`845,285 B`). Tổng `10` MP4 cá lẻ `core60v4`: `4,882,160 B` (`4.66 MiB`).
- Không phát sinh số liệu ML/lâm sàng mới; các video này chỉ minh họa giáo dục, không thay thế bằng chứng người thật Branch 5C.

### Phase 5 · Render gói `Gym` chuyên biệt `gym60v1` (2026-12-24)

- Giữ nguyên **Base Mesh gốc** `GEO-body_male_realistic` (`(10582, 3)` đỉnh, SHA-256 prefix `38989292ed2dd123`), lưới tạ đơn lục giác `5 kg` (`268` đỉnh / `256` tam giác / thể tích có dấu `0.001154`). Render offline hoàn tất `8` clip ở chuẩn `1280×720 · 60 fps` (đã sửa lỗi hếch mũi chân `17.45°` sang `standing_foot_rot()` / `pitched_foot_rot()`, `heel_y=0.0000`, `toe_y=0.0029`, hai bàn chân lunge cùng chạm `min_y = 0.0000`, sai số xương cứng tối đa `4.72e-16`, `252.8 s` render lại 7 clip sau `01-pushup`):
  - `01-pushup.mp4`: `480` frame, `717,586 B` (`webp`: `17,228 B`, `raw_wrap_MAD=0.0043`)
  - `02-goblet-squat.mp4`: `480` frame, `340,866 B` (`webp`: `10,178 B`, `raw_wrap_MAD=0.0038`)
  - `03-dumbbell-row.mp4`: `480` frame, `269,032 B` (`webp`: `11,422 B`, `raw_wrap_MAD=0.0016`)
  - `04-overhead-press.mp4`: `480` frame, `216,422 B` (`webp`: `10,378 B`, `raw_wrap_MAD=0.0003`)
  - `05-dumbbell-rdl.mp4`: `480` frame, `327,547 B` (`webp`: `9,722 B`, `raw_wrap_MAD=0.0007`)
  - `06-lateral-raise.mp4`: `480` frame, `234,415 B` (`webp`: `10,902 B`, `raw_wrap_MAD=0.0028`)
  - `07a-dumbbell-lunge.mp4`: `540` frame, `348,892 B` (`webp`: `10,274 B`, `raw_wrap_MAD=0.0009`)
  - `07b-dumbbell-lunge.mp4`: `540` frame, `345,926 B` (`webp`: `10,220 B`, `raw_wrap_MAD=0.0008`, đối xứng 1:1)
  - Tổng `8` MP4 `gym60v1`: `2,800,686 B` (`2.67 MiB`).
- Không phát sinh số liệu ML/lâm sàng mới; các video này chỉ minh họa giáo dục, không thay thế bằng chứng người thật Branch 5C.

### Phase 5 · Render gói `Thở` `breath60v1` & Gỡ X-quang 2D (2026-12-24)

- Giữ nguyên **Base Mesh gốc** `GEO-body_male_realistic` (`(10582, 3)` đỉnh, SHA-256 prefix `38989292ed2dd123`). Render offline hoàn tất `2` clip `1280×720 · 60 fps` (`12 s = 720` frame đúng nhịp `4–2–6`, `belly_dZ = +0.0256`, `lat_dX = +0.0205`, `shoulder_max_dY = 0.00000`, `min_y = 0.0000`, `90.2 s` CPU):
  - `01-breath-front.mp4`: `720` frame, `161,686 B` (`webp`: `17,524 B`)
  - `02-breath-side.mp4`: `720` frame, `129,379 B` (`webp`: `14,698 B`)
  - Tổng `2` MP4 `breath60v1`: `291,065 B` (`0.28 MiB`, nhẹ hơn tổng `10` WebP tĩnh `breath-*.webp`).
- Không phát sinh số liệu ML/lâm sàng mới; không thay thế kiểm chứng người thật Branch 5C.

### Phase 5 · Render Batch 1 Thảm tập 3D & Cơ sinh học (`6` clip, 2026-12-24)

- Giữ nguyên **Base Mesh gốc** `GEO-body_male_realistic` (`(10582, 3)` đỉnh, SHA-256 prefix `38989292ed2dd123`, `max_bone_err <= 3.33e-16`). Kết quả render `1280×720 · 60 fps`:
  - `rehab60v1/01-arm-abduction.mp4`: `360` frame, `217,932 B` (`webp`: `14,062 B`, `min_y = 0.0000`)
  - `rehab60v1/02-arm-vw.mp4`: `360` frame, `178,328 B` (`webp`: `12,854 B`, `min_y = 0.0000`)
  - `rehab60v1/03-elevated-pushup.mp4`: `360` frame, `372,848 B` (`webp`: `19,500 B`, `fore_to_plinth = 90.00°`, `hum_to_torso = 45.00°`, `palm_min_y = 0.5203` trên bục `0.520`, `min_y = 0.0000`)
  - `rehab60v1/04-leg-abduction.mp4`: `480` frame, `378,917 B` (`webp`: `14,756 B`, `abd_deg = 64.80°`, `abd_foot_y = 0.4616 > stance_knee_y = 0.4535`, `abd_ank_y = 0.5137`, `min_y = 0.0000`)
  - `gym60v1/01-pushup.mp4`: `480` frame, `492,500 B` (`webp`: `17,926 B`, `ang = [6.5° → 14.0°]`, `fore_from_vert = 0.00°`, `hum_to_torso = 45.00°`, `raw_wrap_MAD = 0.0022`, `min_y = 0.0000`)
  - `core60v4/08-childs-pose.mp4`: `480` frame, `227,922 B` (`webp`: `17,348 B`, `raw_wrap_MAD = 0.0007`, `min_y = 0.0000`)
- Tổng MP4 sau Batch 1: `rehab60v1` (`7` clip) `2,119,931 B` (`2.02 MiB`); `gym60v1` (`8` clip) `2,575,600 B` (`2.46 MiB`); `core60v4` (`10` clip cá lẻ) `4,806,615 B` (`4.58 MiB`). Không phát sinh số liệu ML/lâm sàng mới; không thay thế Branch 5C.

### Phase 5 · Render Batch 2 Thảm tập 3D toàn bộ `21` clip còn lại (`27/27`, 2026-12-24)

- Giữ nguyên **Base Mesh gốc** `GEO-body_male_realistic` (`(10582, 3)` đỉnh, SHA-256 prefix `38989292ed2dd123`, `min_y = 0.0000`, `plank-level` `toes_min_y = 0.2067` vs `plinth_h = 0.2067` `gap = -0.0000`, `breath` `shoulder_max_dY = 0.00000`, chạy tuần tự hoàn tất `2,584.5 s` CPU):
  - `breath60v1` (`2`): `01-breath-front` `165,140 B` (`webp`: `18,768 B`), `02-breath-side` `138,476 B` (`webp`: `17,008 B`) → **`303,616 B`** (`0.29 MiB`).
  - `rehab60v1` (`3` mới, `7` tổng): `05-leg-lunge` `562,061 B`, `06-squat` `396,998 B`, `10-wall-slide` `179,115 B` → **`2,286,199 B`** (`2.18 MiB`).
  - `gym60v1` (`7` mới, `8` tổng): `02-goblet-squat` `412,114 B`, `03-dumbbell-row` `327,473 B`, `04-overhead-press` `279,881 B`, `05-dumbbell-rdl` `395,461 B`, `06-lateral-raise` `276,344 B`, `07a-dumbbell-lunge` `411,011 B`, `07b-dumbbell-lunge` `408,272 B` → **`3,003,056 B`** (`2.86 MiB`).
  - `core60v4` (`9` mới, `10` cá lẻ tổng): `01-dead-bug` `731,780 B` (`960f`), `02-bird-dog` `863,468 B` (`960f`), `03a-side-plank` `709,991 B`, `03b-side-plank` `705,268 B`, `04-bridge` `385,199 B`, `05-plank` `94,376 B`, `plank-level` `94,726 B`, `06-cat-cow` `566,808 B`, `07-pelvic-tilt` `209,517 B` → **`4,589,055 B`** (`4.38 MiB`).
- **Tổng `27/27` MP4 cá lẻ sau Batch 2:** **`10,181,926 B`** (`9.71 MiB`). Không phát sinh số liệu ML/lâm sàng mới; không thay thế kiểm chứng người thật Branch 5C.

### Phase 5 · Render Hướng A toàn bộ `27/27` clip (`1280×720 · 60 fps`, 2026-12-25)

- Giữ nguyên **Base Mesh gốc** `GEO-body_male_realistic` (`(10582, 3)` đỉnh, SHA-256 prefix `38989292ed2dd123`, kiểm tra `cv2` toàn bộ `27/27` file đạt `1280×720 · 60 fps`, `min_y = 0.0000`, `max_bone_err <= 5.55e-16`, `breath` `head_dY = +0.0158`, `nose_flare_dX = +0.00034`, `x = [-0.346, 0.345]`):
  - `breath60v1` (`2` clip, `720f`): `01-breath-front` `422,921 B` (`webp`: `19,698 B`), `02-breath-side` `477,675 B` (`webp`: `19,270 B`) → **`900,596 B`** (`0.86 MiB`, webp `38,968 B`).
  - `rehab60v1` (`7` clip): `01-arm-abduction` `266,590 B`, `02-arm-vw` `217,510 B`, `03-elevated-pushup` `471,154 B`, `04-leg-abduction` `455,989 B`, `05-leg-lunge` `692,211 B`, `06-squat` `512,212 B`, `10-wall-slide` `216,135 B` → **`2,831,801 B`** (`2.70 MiB`, webp `115,734 B`).
  - `gym60v1` (`8` clip): `01-pushup` `607,171 B`, `02-goblet-squat` `556,055 B`, `03-dumbbell-row` `425,157 B`, `04-overhead-press` `360,992 B`, `05-dumbbell-rdl` `512,448 B`, `06-lateral-raise` `336,318 B`, `07a-dumbbell-lunge` `523,220 B`, `07b-dumbbell-lunge` `514,547 B` → **`3,835,908 B`** (`3.66 MiB`, webp `122,056 B`).
  - `core60v4` (`10` clip cá lẻ): `01-dead-bug` `906,701 B` (`960f`), `02-bird-dog` `928,194 B` (`960f`), `03a-side-plank` `879,252 B`, `03b-side-plank` `878,272 B`, `04-bridge` `448,550 B`, `05-plank` `113,703 B`, `plank-level` `114,888 B`, `06-cat-cow` `726,056 B`, `07-pelvic-tilt` `256,112 B`, `08-childs-pose` `228,094 B` → **`5,479,822 B`** (`5.23 MiB`, webp `220,546 B`).
- **Tổng `27/27` MP4 cá lẻ sau Hướng A:** **`13,048,127 B`** (`12.44 MiB`), tổng webp poster `497,304 B`. Không phát sinh số liệu ML/lâm sàng mới; giữ nguyên **Branch 5C OPEN**.

### Phase 5 · Kiểm toán Định lượng & Render lại `27/27` clip sau Sửa 4 lỗi (2026-12-25)

- Kiểm chứng cứng **Base Mesh gốc** (`(10582, 3)` đỉnh, SHA-256 `38989292ed2dd123`, `cv2` 27/27 file `1280×720 · 60 fps`, `min_y = 0.0000`, `max_bone_err <= 5.55e-16`, `2,808.6 s` tuần tự):
  - `02-bird-dog` (`t=0.25/0.75`): `sup_hand = 0.0000`, `sup_foot = 0.0018`, `sup_knee = 0.0115–0.0117` (trước sửa: `L_knee = 0.1364`, `L_foot = 0.2026`).
  - `08-childs-pose` (`t=0.50`): `shin = 0.0011`, `foot = 0.0021`, `hand = 0.0016` (trước sửa: `shin = 0.0237`, `foot = 0.0186`).
  - `01-dead-bug` (`t=0.25`): `back = 0.0000`, `head = 0.0197`, `glute = 0.0118` (trước sửa: `head = 0.0550`).
  - `03-elevated-pushup` (`t=0.50`): `elbow_int = 90.29°`, `fore_from_vert = 0.00°`, `hum_to_torso = 45.00°`, `chest_gap = 0.0634` (trước sửa: `0.1415`), `palm_gap = 0.0024`.
  - `01-pushup` (`t=0.50`): `elbow_int = 86.28°`, `fore_from_vert = 0.00°`, `hum_to_torso = 45.00°`, `chest_gap = 0.1111` (trước sửa: `0.1626`), `palm_gap = 0.0002`.
- **Dung lượng `27/27` MP4 cá lẻ sau sửa 4 lỗi:** `rehab60v1` (`7`) `2,889,638 B` (`2.76 MiB`, webp `114,562 B`); `core60v4` (`10`) `5,562,472 B` (`5.30 MiB`, webp `221,452 B`); `gym60v1` (`8`) `3,885,637 B` (`3.71 MiB`, webp `123,132 B`); `breath60v1` (`2`) `904,090 B` (`0.86 MiB`, webp `39,450 B`) → **`13,241,837 B` (`12.63 MiB`)**, webp `498,596 B`. Không phát sinh số liệu ML/lâm sàng mới; giữ nguyên **Branch 5C OPEN**.

### Phase 5 · Hướng A3 Render lại `8` clip (`1280×720 · 60 fps`, 2026-12-25)

- Kiểm chứng cứng `cv2` & băm bộ đệm trên **Base Mesh gốc** (`38989292ed2dd123`, `1,020.3 s` tuần tự):
  - `01-dead-bug`: `memo collisions` `23 → 0` (`460/480` khóa duy nhất); `max_diff` khung kế tiếp giảm **`1.439 → 0.342`** (`big_jumps = 0`, `mean_diff = 0.159`).
  - `03a-side-plank`: `t=0.00` `Rarm=0.0000`, `Rkn=0.0083`, `Rft=0.0015`; `t=0.25/0.75` `Rarm=0.0000`, `Rkn=0.0143`, `Rft=0.0083`; `t=0.50` `Rarm=0.0000`, `Rkn=0.0184`, `Rft=0.0171` (trước sửa: `Rkn=0.0330`, `Rft=0.0314`).
  - `8` clip render mới: `01-arm-abduction` `267,187 B`, `02-arm-vw` `217,060 B`, `10-wall-slide` `214,200 B`, `04-overhead-press` `361,334 B`, `06-lateral-raise` `335,922 B`, `01-dead-bug` `919,247 B`, `03a-side-plank` `877,067 B`, `03b-side-plank` `878,746 B`.
- **Tổng `27/27` MP4 cá lẻ sau Hướng A3:** `rehab60v1` `2,887,160 B` (`2.75 MiB`), `core60v4` `5,541,596 B` (`5.28 MiB`), `gym60v1` `3,885,403 B` (`3.71 MiB`), `breath60v1` `904,090 B` (`0.86 MiB`) → **`13,218,249 B` (`12.61 MiB`)**, webp `497,344 B`. Không phát sinh số liệu ML/lâm sàng mới; giữ nguyên **Branch 5C OPEN**.

### Phase 5 · Kiểm toán `seat_floor_contacts` & Render lại `8` clip `core60v4` (2026-12-25)

- Kiểm tra đa mốc `t = 0.00, 0.25, 0.50, 0.75` trên **Base Mesh gốc** (`38989292ed2dd123`, `947.7 s` tuần tự, `max_bone_err <= 4.16e-16`, `big_jumps = 0` trên `01-dead-bug`, `02-bird-dog`, `03a-side-plank`, `06-cat-cow`):
  - `01-dead-bug`: `worst = 0.0000` (`glute = 0.0000`, `back = 0.0000`, `head = 0.0000`; trước sửa `glute = 0.0118`, `head = 0.0197`). `max_diff = 0.324`, `929,909 B`.
  - `02-bird-dog`: `worst = 0.0000` (`sup_hand = 0.0000`, `sup_knee = 0.0000`, `sup_foot = 0.0000`; trước sửa `R_knee = 0.0117`). `943,270 B`.
  - `03a/03b-side-plank`: `worst = 0.0003` (`R_arm = 0.0000`, `R_hand = 0.0003`, `R_knee = 0.0000`, `R_foot = 0.0000`; trước sửa `R_knee = 0.0184`, `R_foot = 0.0171`). `866,825 B` / `867,067 B`.
  - `04-bridge`: `worst = 0.0003` (`541,126 B`); `05-plank`: `worst = 0.0000` (`113,900 B`); `06-cat-cow`: `worst = 0.0020` (trước sửa `L/R_knee = 0.0585`, `662,049 B`); `07-pelvic-tilt`: `worst = 0.0000` (`258,469 B`); `plank-level`: `plinth_gap = -0.0000`.
- **Tổng `27/27` MP4 cá lẻ sau khóa sàn:** `rehab60v1` `2,887,160 B` (`2.75 MiB`), `core60v4` `5,536,501 B` (`5.28 MiB`), `gym60v1` `3,885,403 B` (`3.71 MiB`), `breath60v1` `904,090 B` (`0.86 MiB`) → **`13,213,154 B` (`12.60 MiB`)**, webp `497,374 B`. Không phát sinh số liệu ML/lâm sàng mới; giữ nguyên **Branch 5C OPEN**.

- Tinh chỉnh `05-plank` (`112,455 B`, `elbow = 0.0033`, `Lh = 0.0001`, `Rh/Lf/Rf = 0.0000`), `plank-level` (`116,335 B`, `PLANK_PLINTH_H = 0.1950`, `gap = 0.0000`) và `06-cat-cow` (`650,154 B`, `pelv_w` loại `leg`). **Tổng `27/27` MP4 cá lẻ hiện hành:** `rehab60v1` `2,887,160 B` (`2.75 MiB`), `core60v4` `5,523,816 B` (`5.27 MiB`), `gym60v1` `3,885,403 B` (`3.71 MiB`), `breath60v1` `904,090 B` (`0.86 MiB`) → **`13,200,469 B` (`12.59 MiB`)**, webp `495,504 B`.

### Phase 5 · Hướng A4 Kiểm Định Mặt Cắt Khớp AC (`5` clip nâng tay, 2026-12-25)

- Đo độ sâu rãnh AC (`min_valley` so với đường nối tuyến tính `rest_x=0.12 → 0.22`) trên **Base Mesh gốc** (`38989292ed2dd123`):
  - `01-arm-abduction t=0.0` (`elev_deg = 10.09°`): `+0.0000` (A-pose giữ nguyên `100%`).
  - `01-arm-abduction t=0.25`: `-0.0011` (từ `-0.0073`); `t=0.50`: **`+0.0000`** (từ **`-0.029`**).
  - `06-lateral-raise t=0.0 / t=0.50`: `+0.0000 / +0.0000` (`err = 4.44e-16`, `raw_wrap_MAD = 0.0008`).
  - `02-arm-vw t=0.50`: `-0.0054` (từ `-0.0334`); `10-wall-slide t=0.50`: `-0.0079` (từ `-0.0351`); `04-overhead-press t=0.50`: `-0.0043` (từ `-0.0316`, `mid_bicep_W_sh_min = 0.9989`, `err = 5.00e-16`, `raw_wrap_MAD = 0.0007`).
- Kiểm tra `cv2` `1280×720 · 60 fps`, `big_jumps = 0`: `01-arm-abduction` `272,624 B` (`max=0.378`, `wrap=0.132`), `02-arm-vw` `215,746 B` (`max=0.165`, `wrap=0.111`), `10-wall-slide` `213,481 B` (`max=0.162`, `wrap=0.121`), `04-overhead-press` `356,624 B` (`max=0.120`, `wrap=0.117`), `06-lateral-raise` `340,939 B` (`max=0.176`, `wrap=0.135`).
- **Tổng `27/27` MP4 cá lẻ sau Hướng A4:** `rehab60v1` `2,890,564 B` (`2.76 MiB`, webp `114,250 B`), `core60v4` `5,523,816 B` (`5.27 MiB`, webp `218,768 B`), `gym60v1` `3,885,710 B` (`3.71 MiB`, webp `122,848 B`), `breath60v1` `904,090 B` (`0.86 MiB`, webp `39,450 B`) → **`13,204,180 B` (`12.59 MiB`)**, webp **`495,316 B`**. Không phát sinh số liệu ML/lâm sàng mới; giữ nguyên **Branch 5C OPEN**.
