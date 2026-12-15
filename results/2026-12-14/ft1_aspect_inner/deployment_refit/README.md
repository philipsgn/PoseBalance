# FT-1 full-cohort deployment refit

The private training-only kernel `phanphat/posebalance-ft1-deployment-refit` completed on 2026-12-15. Version 1 stopped in notebook validation before a cell ran because the Markdown cell had invalid `execution_count` and `outputs` fields; schema was repaired and validated. Version 2 stopped in package setup before data loading because ONNX 1.17.0 attempted a source build on Kaggle's Python 3.13 image. Version 3 reached the data/cache paths but a local guard counted 65 recording keys as 65 participants and rejected the valid 10-person roster before fitting. Version 4 fixes that count and adds a regression test. It uses binary-only ONNX 1.19.0 and ONNX Runtime 1.23.2. No model fitting ran in versions 1–3. Version 4 completed the locked pixel-metric Residual MLP refit on all 10 participants and 130 camera views with seeds 42/123/777, 12 epochs, batch 512 and the existing 15-repetition MoCap error mask. Seed 42 was fixed for export before fitting. Existing REHAB24-6 and NB1 cache inputs are referenced in Kaggle; no local dataset was uploaded.

## Outer artifact retrieval

Requested outer output was downloaded to [`outer_checkpoint_fallback/kaggle_output_download/`](../outer_checkpoint_fallback/kaggle_output_download/). [`outer_download_manifest.json`](../outer_checkpoint_fallback/outer_download_manifest.json) verifies all 60 checkpoint hashes against the fit ledger, with 160,848 recorded optimizer steps and no hash mismatch. This was an integrity check only: the outer scoring code was not run, labels were not read, and metrics were not recalculated.

## Locked deployment recipe

[`deployment_lock.json`](deployment_lock.json) locks three fits, the 10 participants, 130 views, 253,563 eligible frames per fit, 5,952 steps per fit and 3,042,756 sample occurrences per fit. It also records the frozen split, prior outer report, one-shot marker, geometry graph and cache hashes. The one-shot outer benchmark reused rep-views from inner evidence and is not an independent cohort.

## Acceptance status

| Item | Status |
|---|---|
| Outer artifact download and checkpoint integrity | **PASS** |
| Local read-only full-cohort source preflight | **PASS** — 10 people, 130 views, 253,563 eligible frames, 15 masks per camera |
| Versions 1–3 startup/preflight | **FAILED before any model fit; causes fixed in version 4** |
| Version 4 full-cohort T4 refit and seed 42 ONNX export | **PASS** — three ledger rows, all fixed seeds, each 5,952 steps / 3,042,756 samples; ZIP CRC and checkpoint hashes pass |
| Kaggle seed 42 ONNX parity | **PASS** — max absolute difference `2.2888e-5°`, limit `1e-4°`; ONNX SHA-256 `9671b72ca6ed09d764dd6d8236fff9a92bf24fd99135e71afd71dc7f48790306` |
| Laptop residual ONNX parity | **PASS** — max absolute difference `2.2888e-5°` on `CPUExecutionProvider` |
| Laptop thread-count comparison | **PASS** — 1 thread max p95 `0.682 ms`; 2 threads `0.986 ms`; 4 threads `0.738 ms` across 3 × 300 measured frames/config |
| Selected laptop calibrator p95 `< 2 ms/step` runs | **PASS** — one thread p95 `0.682`, `0.538`, `0.472 ms` |
| Laptop integrated COCO-17 → FSM stage | One-thread p95 `0.841`, `0.598`, `0.549 ms`; replay diagnostic, not webcam/UI |
| 25-degree warning and `>= 40`-degree hard lockout | **PASS** — boundaries `24.999`, `25`, `39.999`, `40°`; locked FSM produced zero reps |
| Phase 4 closure | **CLOSED** for the frozen FT-1 acceptance package; Phase 5 still owns webcam→UI and WebApp default integration |

The controlled laptop comparison used a fixed 60-frame warm-up then 300 measured Gate-B COCO-17 frames per session, with ORT sequential execution, one inter-op thread, spinning disabled and session order rotated across repeats. The benchmark allocates timing arrays once per session and runs 60 fixed warm-up frames before timing; garbage collection occurs between sessions, not inside the frame loop. The frozen inference adapter still constructs its tiny dimensions/window inputs per step, and those costs remain included in measurement. One thread was selected because it had the lowest worst-session calibrator p95; no weights or gate changed. The earlier fixed four-thread run drifted, but the exact cause was not isolated, so attribute that drift to thread contention/scheduling only as a plausible explanation. No outer labels or metrics were read or scored. The one-shot Cross-View benchmark is reused evidence, not an independent cohort; its paired c17→c18 CI includes zero. The exact artifacts and measurements are in [`kaggle_artifact_audit.json`](kaggle_artifact_audit.json), [`thread_comparison.json`](thread_comparison.json) and [`laptop_verification.json`](laptop_verification.json). Full webcam/UI measurement and default integration remain Phase 5 work.

The generated notebook and private-kernel metadata are under [`kaggle_upload/`](kaggle_upload/). The deployment verifier uses the frozen geometry ONNX, the fitted residual ONNX and Gate-B COCO-17 inputs; it does not compute outer accuracy. It does not claim webcam/UI timing.
