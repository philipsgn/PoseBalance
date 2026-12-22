"""Independent Tab 1 v2 Audit & 2x2x2 Factorial Ablation (CV595 ONLY).

CHẾ ĐỘ KIỂM TOÁN:
- ZERO TEST 749 / Holdout 97 / 130-view outer loading or scoring.
- ZERO ONNX export or models/*.onnx overwrite.
- ZERO docs/* modification, ZERO SD_fold/SD_seed ratio emitted.

Implements all 7 requested audit checks PLUS independent cluster-split verification:
1. Permuted-label controls (within-cluster + global) with D-T1-07 recipe across both
   SGKF(42, 777, 2026) and genuinely independent random-cluster splits RAND(106, 107).
2. Full 2x2x2 factorial at E=30 (const vs cosine x warmup 0 vs 3 x clip None vs 1.0)
   plus Cosine E=12 (COS_W0_C0_E12 and COS_W1_C1_E12) to separate schedule from epochs.
3. Explicit per-fold cluster-disjointness assertions + 32-cluster provenance & UV-D1 note
   + split_independence_audit (pairwise same_fold_pct and Adjusted Rand Index).
4. Structural final-epoch-only OOF capture (no intermediate val eval / no val epoch selection).
5. Full 9-value (split, seed) AUROC table for every config on SGKF(42,777,2026) AND
   for A2_E12_CONTROL / D-T1-07 / perms on truly independent (SGKF-42, RAND-106, RAND-107).
6. Raw per-sequence OOF logits CSV export (tab1_audit_oof_logits.csv) + SHA-256.
7. Pre-registered T_OOF optimization (binary Pos-vs-Rest & 3-class NLL) vs [0.80, 1.25] band.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from sklearn.metrics import adjusted_rand_score, log_loss, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.audit_tab1_research import GROUP_CUT, signature  # noqa: E402
from scripts import diagnose_cv_epochs_tab1_tab3 as s1  # noqa: E402
from scripts import diagnose_stage2_tab1_tab3 as s2  # noqa: E402
from scripts import train_tab1_phase8_cv as p8  # noqa: E402

SPLIT_SEEDS = (42, 777, 2026)
RAND_CLUSTER_SEEDS = (106, 107)
RAND_CONFIG_IDS = ("A2_E12_CONTROL", "D-T1-07", "PERM_WITHIN_CLUSTER", "PERM_GLOBAL")
TAB1_SEEDS = (42, 43, 777)
LR_INIT = float(s1.LR_INIT)
ETA_MIN = 1e-5
PERM_WITHIN_SEED = 20261221
PERM_GLOBAL_SEED = 20261222
T_OOF_LOW = 0.80
T_OOF_HIGH = 1.25
INDEP_ARI_MAX = 0.35
PREREG_ENDPOINT_DISCLOSURE = (
    "Chế độ kiểm toán độc lập sau Stage 2 (không chạm TEST 749 / Holdout 97 / 130-view outer); "
    "toàn bộ đánh giá trên CV595 (32 cụm tỷ lệ xương giả định). "
    "Ghi nhận phiên bản scikit-learn thực tế và ARI giữa mọi cặp split; bổ sung 2 split ngẫu nhiên "
    "theo cụm độc lập RAND(106, 107) với ARI < 0.35 để kiểm chứng xuyên phiên bản sklearn."
)

AUDIT_CONFIGS: tuple[dict[str, Any], ...] = (
    {"id": "A2_E12_CONTROL", "role": "control", "sched": "const", "warmup_lr": 0, "clip_norm": None, "epochs": 12, "perm": None},
    {"id": "COS_W0_C0_E12", "role": "schedule_e12", "sched": "cosine", "warmup_lr": 0, "clip_norm": None, "epochs": 12, "eta_min": ETA_MIN, "perm": None},
    {"id": "COS_W1_C1_E12", "role": "recipe_e12", "sched": "cosine", "warmup_lr": 3, "clip_norm": 1.0, "epochs": 12, "eta_min": ETA_MIN, "perm": None},
    # Full 2x2x2 factorial at E=30 (sched x warmup x clip)
    {"id": "FACT_CONST_W0_C0_E30", "role": "factorial", "sched": "const", "warmup_lr": 0, "clip_norm": None, "epochs": 30, "perm": None},
    {"id": "FACT_CONST_W0_C1_E30", "role": "factorial", "sched": "const", "warmup_lr": 0, "clip_norm": 1.0, "epochs": 30, "perm": None},
    {"id": "FACT_CONST_W1_C0_E30", "role": "factorial", "sched": "const", "warmup_lr": 3, "clip_norm": None, "epochs": 30, "perm": None},
    {"id": "FACT_CONST_W1_C1_E30", "role": "factorial", "sched": "const", "warmup_lr": 3, "clip_norm": 1.0, "epochs": 30, "perm": None},
    {"id": "FACT_COS_W0_C0_E30", "role": "factorial", "sched": "cosine", "warmup_lr": 0, "clip_norm": None, "epochs": 30, "eta_min": ETA_MIN, "perm": None},
    {"id": "FACT_COS_W0_C1_E30", "role": "factorial", "sched": "cosine", "warmup_lr": 0, "clip_norm": 1.0, "epochs": 30, "eta_min": ETA_MIN, "perm": None},
    {"id": "FACT_COS_W1_C0_E30", "role": "factorial", "sched": "cosine", "warmup_lr": 3, "clip_norm": None, "epochs": 30, "eta_min": ETA_MIN, "perm": None},
    {"id": "D-T1-07", "role": "primary_factorial", "sched": "cosine", "warmup_lr": 3, "clip_norm": 1.0, "epochs": 30, "eta_min": ETA_MIN, "perm": None},
    # Label-permutation sanity controls (exact D-T1-07 recipe, same folds)
    {"id": "PERM_WITHIN_CLUSTER", "role": "perm_within", "sched": "cosine", "warmup_lr": 3, "clip_norm": 1.0, "epochs": 30, "eta_min": ETA_MIN, "perm": "within_cluster"},
    {"id": "PERM_GLOBAL", "role": "perm_global", "sched": "cosine", "warmup_lr": 3, "clip_norm": 1.0, "epochs": 30, "eta_min": ETA_MIN, "perm": "global"},
)

CSV_COLUMNS = (
    "split_kind", "config_id", "split_seed", "base_seed", "run_seed", "fold",
    "sequence_id", "cluster_id", "true_label", "eval_label",
    "logit_0", "logit_1", "logit_2", "epoch_captured", "max_epochs",
)


def audit_lr_at_epoch(cfg: dict[str, Any], epoch_idx_1based: int) -> float:
    """Deterministic LR schedule supporting all 4 (const/cosine x warmup 0/3) cells.

    Matches s1.tab1_lr_at_epoch bit-for-bit on A2_E12_CONTROL and D-T1-07.
    """
    e = int(epoch_idx_1based)
    w = int(cfg.get("warmup_lr", 0))
    e_max = int(cfg["epochs"])
    sched = str(cfg["sched"])
    eta_min = float(cfg.get("eta_min", ETA_MIN))

    if w > 0 and e <= w:
        return LR_INIT * (1.0 / 3.0 + (2.0 / 3.0) * (e - 1) / max(1, w - 1))
    if sched == "const":
        return LR_INIT
    if sched == "cosine":
        if w > 0:
            progress = min(1.0, max(0.0, (e - w) / max(1, e_max - w)))
        else:
            progress = min(1.0, max(0.0, (e - 1) / max(1, e_max - 1)))
        return eta_min + 0.5 * (LR_INIT - eta_min) * (1.0 + math.cos(math.pi * progress))
    raise ValueError(f"Unsupported sched={sched!r}")


def build_random_cluster_folds(
    groups: np.ndarray,
    y_all: np.ndarray,
    *,
    n_splits: int = 5,
    seed: int = 106,
    max_size_spread: int = 45,
    max_attempts: int = 200,
) -> list[dict[str, Any]]:
    """Build a genuinely randomized cluster-disjoint 5-fold split (shuffled cluster order)."""
    n = len(groups)
    y_i = np.asarray(y_all, dtype=np.int64)
    uniq = sorted(set(groups.tolist()))
    g_members = {g: np.flatnonzero(groups == g) for g in uniq}

    for attempt in range(max_attempts):
        rng = np.random.default_rng(int(seed) + attempt * 997)
        order = rng.permutation(len(uniq))
        buckets: list[list[int]] = [[] for _ in range(n_splits)]
        sizes = [0 for _ in range(n_splits)]
        for oi in order.tolist():
            g = uniq[oi]
            # Assign in shuffled cluster order (NOT descending size) to currently smallest fold
            min_sz = min(sizes)
            candidates = [fi for fi in range(n_splits) if sizes[fi] == min_sz]
            fid = candidates[int(rng.integers(0, len(candidates)))]
            buckets[fid].extend(g_members[g].tolist())
            sizes[fid] += int(len(g_members[g]))

        if max(sizes) - min(sizes) > max_size_spread:
            continue
        ok = True
        folds: list[dict[str, Any]] = []
        all_idx = set(range(n))
        for fid in range(n_splits):
            va_idx = np.asarray(sorted(buckets[fid]), dtype=np.int64)
            tr_idx = np.asarray(sorted(all_idx - set(buckets[fid])), dtype=np.int64)
            tr_counts = {c: int(np.sum(y_i[tr_idx] == i)) for i, c in enumerate(p8.CLASSES)}
            va_counts = {c: int(np.sum(y_i[va_idx] == i)) for i, c in enumerate(p8.CLASSES)}
            if not all(v > 0 for v in tr_counts.values()) or not all(v > 0 for v in va_counts.values()):
                ok = False
                break
            folds.append({
                "fold": fid,
                "train_idx": tr_idx.tolist(),
                "val_idx": va_idx.tolist(),
                "train_n": int(len(tr_idx)),
                "val_n": int(len(va_idx)),
                "group_overlap": 0,
                "train_groups": int(len(set(groups[tr_idx].tolist()))),
                "val_groups": int(len(set(groups[va_idx].tolist()))),
                "train_class_counts": tr_counts,
                "val_class_counts": va_counts,
            })
        if ok:
            return folds
    raise RuntimeError(f"Failed to build balanced random cluster split for seed={seed} in {max_attempts} attempts")


def fold_assignment_vector(folds: list[dict[str, Any]], n: int) -> np.ndarray:
    arr = np.full(n, -1, dtype=np.int64)
    for f in folds:
        arr[np.asarray(f["val_idx"], dtype=np.int64)] = int(f["fold"])
    if np.any(arr < 0):
        raise ValueError("Incomplete fold assignment vector")
    return arr


def audit_split_independence(
    splits_map: dict[str, list[dict[str, Any]]],
    n: int,
    *,
    require_indep_keys: tuple[str, ...] = ("sgkf_42", "rand_106", "rand_107"),
    ari_max: float = INDEP_ARI_MAX,
) -> dict[str, Any]:
    """Compute pairwise same-fold fraction and Adjusted Rand Index (ARI) across all splits."""
    vecs = {k: fold_assignment_vector(v, n) for k, v in splits_map.items()}
    keys = list(vecs.keys())
    pairs: dict[str, Any] = {}
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a, b = keys[i], keys[j]
            same_n = int(np.sum(vecs[a] == vecs[b]))
            ari = float(adjusted_rand_score(vecs[a], vecs[b]))
            pairs[f"{a}_vs_{b}"] = {
                "same_exact_fold_n": same_n,
                "same_exact_fold_pct": round(100.0 * same_n / n, 2),
                "adjusted_rand_index": round(ari, 4),
            }
    indep_pass = True
    indep_checked = []
    present_indep = [k for k in require_indep_keys if k in vecs]
    for i in range(len(present_indep)):
        for j in range(i + 1, len(present_indep)):
            pair_key = f"{present_indep[i]}_vs_{present_indep[j]}"
            ari = pairs[pair_key]["adjusted_rand_index"]
            indep_checked.append({"pair": pair_key, "ari": ari, "pass_lt_max": ari < ari_max})
            if ari >= ari_max:
                indep_pass = False
                raise AssertionError(f"Independent split pair {pair_key} ARI={ari:.4f} >= {ari_max}")
    import sklearn
    sgkf_aris = [v["adjusted_rand_index"] for k, v in pairs.items() if k.startswith("sgkf_") and "_vs_sgkf_" in k]
    sgkf_note = (
        f"Runtime scikit-learn={sklearn.__version__}. Pairwise SGKF(42,777,2026) ARI={sgkf_aris} "
        "(Note: in scikit-learn 1.9.1, StratifiedGroupKFold(shuffle=True) yields ARI=0.937-0.961, "
        "whereas scikit-learn 1.7.2 yields lower ARI; RAND(106, 107) enforce ARI < 0.35 across versions)."
    )
    return {
        "sklearn_version": sklearn.__version__,
        "n_sequences": int(n),
        "ari_threshold_for_independence": float(ari_max),
        "pairwise": pairs,
        "independent_triple_checks": indep_checked,
        "independent_triple_pass": bool(indep_pass),
        "sgkf_overlap_finding": sgkf_note,
    }


def assert_cluster_disjoint_folds(
    groups: np.ndarray,
    folds: list[dict[str, Any]],
    split_label: str,
    *,
    verbose: bool = True,
) -> list[dict[str, Any]]:
    """Assert zero sequence/cluster overlap per fold and full OOF partition coverage."""
    n = len(groups)
    seen_val: list[int] = []
    summaries: list[dict[str, Any]] = []
    for f in folds:
        fid = int(f["fold"])
        tr_idx = np.asarray(f["train_idx"], dtype=np.int64)
        va_idx = np.asarray(f["val_idx"], dtype=np.int64)
        seq_overlap = len(set(tr_idx.tolist()) & set(va_idx.tolist()))
        tr_g = set(groups[tr_idx].tolist())
        va_g = set(groups[va_idx].tolist())
        grp_overlap = len(tr_g & va_g)
        if seq_overlap != 0:
            raise AssertionError(f"Sequence leakage split={split_label} fold={fid}: overlap={seq_overlap}")
        if grp_overlap != 0:
            raise AssertionError(f"Cluster leakage split={split_label} fold={fid}: overlap={grp_overlap}")
        seen_val.extend(va_idx.tolist())
        row = {
            "split_label": str(split_label),
            "fold": fid,
            "train_n": int(len(tr_idx)),
            "val_n": int(len(va_idx)),
            "train_clusters": int(len(tr_g)),
            "val_clusters": int(len(va_g)),
            "sequence_overlap": int(seq_overlap),
            "cluster_overlap": int(grp_overlap),
            "status": "PASS",
        }
        summaries.append(row)
        if verbose:
            print(
                f"[CLUSTER_ASSERT PASS] {split_label} fold={fid} "
                f"train_n={row['train_n']}({row['train_clusters']}c) "
                f"val_n={row['val_n']}({row['val_clusters']}c) overlap=0",
                flush=True,
            )
    if sorted(seen_val) != list(range(n)):
        raise AssertionError(f"Split {split_label} folds do not partition all {n} sequences")
    return summaries


def summarize_clusters(
    fit_rows: list[tuple[np.ndarray, int]],
    groups: np.ndarray,
    y_all: np.ndarray,
) -> dict[str, Any]:
    """Document how the 32 clusters are built, class purity, oracle AUROC, and UV-D1 caveat."""
    uniq = sorted(set(groups.tolist()))
    none_sig = sum(1 for arr, _ in fit_rows if signature(arr) is None)
    sizes: list[int] = []
    pure_clusters = 0
    pure_seqs = 0
    mixed_clusters = 0
    cluster_pos_score = np.zeros(len(y_all), dtype=np.float64)
    largest: list[dict[str, Any]] = []
    for g in uniq:
        idx = np.flatnonzero(groups == g)
        sizes.append(int(len(idx)))
        cnt = Counter(y_all[idx].tolist())
        if len(cnt) == 1:
            pure_clusters += 1
            pure_seqs += int(len(idx))
        else:
            mixed_clusters += 1
        cluster_pos_score[idx] = float(np.mean(y_all[idx] == 2))
        largest.append({
            "cluster_id": int(g),
            "n": int(len(idx)),
            "class_counts": {p8.CLASSES[k]: int(cnt.get(k, 0)) for k in range(3)},
        })
    largest.sort(key=lambda r: (-r["n"], r["cluster_id"]))
    cluster_prior_oracle_auroc = float(roc_auc_score((y_all == 2).astype(np.int64), cluster_pos_score))
    return {
        "n_fit": int(len(fit_rows)),
        "n_clusters": int(len(uniq)),
        "method": (
            "scripts/audit_tab1_research.py:signature + hypothetical_groups — "
            "12 bone-length edges (COCO-17 torso/limb segments), per-edge median length over frames with conf>=0.5, "
            "centered log-median vector divided by sqrt(12), AgglomerativeClustering(linkage='complete', "
            f"distance_threshold=log(1.06)={GROUP_CUT:.6f})."
        ),
        "signature_none_singleton_count": int(none_sig),
        "pure_clusters": int(pure_clusters),
        "pure_cluster_sequences": int(pure_seqs),
        "mixed_clusters": int(mixed_clusters),
        "min_size": int(min(sizes)),
        "median_size": float(np.median(sizes)),
        "max_size": int(max(sizes)),
        "cluster_prior_oracle_pos_auroc": round(cluster_prior_oracle_auroc, 4),
        "top_10_largest_clusters": largest[:10],
        "uv_d1_subject_link_status": "UNVERIFIED",
        "uv_d1_note": (
            "Scoliosis1K-Pose không cung cấp subject_id xác thực. Vì 20/32 cụm chứa đồng thời nhiều nhãn bệnh lý "
            "(ví dụ cụm lớn nhất n=65 gồm cả negative/neutral/positive), các cụm tỷ lệ xương CHỈ là nhóm nhân trắc học "
            "giả định gộp nhiều người khác nhau, KHÔNG phải định danh từng người. Do đó tách rời theo người (UV-D1) vẫn UNVERIFIED."
        ),
    }


def permute_labels_within_clusters(y: np.ndarray, groups: np.ndarray, seed: int = PERM_WITHIN_SEED) -> np.ndarray:
    """Permute labels independently inside each cluster (preserves per-cluster class counts)."""
    rng = np.random.default_rng(seed)
    out = np.asarray(y, dtype=np.int64).copy()
    for g in sorted(set(groups.tolist())):
        idx = np.flatnonzero(groups == g)
        if len(idx) > 1:
            out[idx] = rng.permutation(out[idx])
    return out


def permute_labels_global(y: np.ndarray, seed: int = PERM_GLOBAL_SEED) -> np.ndarray:
    """Permute labels uniformly across all 595 sequences (destroys cluster-prior signal too)."""
    rng = np.random.default_rng(seed)
    return rng.permutation(np.asarray(y, dtype=np.int64).copy())


def _nll_binary(logits: np.ndarray, y_bin: np.ndarray, T: float) -> float:
    probs = softmax(np.asarray(logits, dtype=np.float64) / max(1e-4, float(T)), axis=1)
    p_pos = np.clip(probs[:, 2], 1e-7, 1.0 - 1e-7)
    return float(-np.mean(y_bin * np.log(p_pos) + (1.0 - y_bin) * np.log(1.0 - p_pos)))


def _nll_3class(logits: np.ndarray, y: np.ndarray, T: float) -> float:
    z = np.asarray(logits, dtype=np.float64) / max(1e-4, float(T))
    log_p = z - logsumexp(z, axis=1, keepdims=True)
    return float(-np.mean(log_p[np.arange(len(y)), y]))


def fit_T_binary(logits: np.ndarray, y_bin: np.ndarray) -> float:
    """Exact Option B binary Pos-vs-Rest temperature fit (grid 0.25..5.0 + L-BFGS-B on log T)."""
    grid = np.concatenate((np.linspace(0.25, 2.0, 176), np.linspace(2.05, 5.0, 60)))
    best_t = min(grid, key=lambda t: _nll_binary(logits, y_bin, float(t)))
    res = minimize(
        lambda x: _nll_binary(logits, y_bin, float(np.exp(x[0]))),
        x0=[np.log(float(best_t))],
        bounds=[(np.log(0.25), np.log(5.0))],
        method="L-BFGS-B",
    )
    return float(np.exp(res.x[0]))


def fit_T_3class(logits: np.ndarray, y: np.ndarray) -> float:
    """Exact Option B 3-class NLL temperature fit (grid 0.25..5.0 + L-BFGS-B on log T)."""
    grid = np.concatenate((np.linspace(0.25, 2.0, 176), np.linspace(2.05, 5.0, 60)))
    best_t = min(grid, key=lambda t: _nll_3class(logits, y, float(t)))
    res = minimize(
        lambda x: _nll_3class(logits, y, float(np.exp(x[0]))),
        x0=[np.log(float(best_t))],
        bounds=[(np.log(0.25), np.log(5.0))],
        method="L-BFGS-B",
    )
    return float(np.exp(res.x[0]))


def _brier_3class(probs: np.ndarray, y: np.ndarray) -> float:
    oh = np.eye(3, dtype=np.float64)[y]
    return float(np.mean(np.sum((probs - oh) ** 2, axis=1)))


def evaluate_t_oof_rule(logits: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """Apply pre-registered T_OOF rule: if T in [0.80, 1.25] -> lock T=1.0, else lock T_OOF."""
    y_i = np.asarray(y, dtype=np.int64)
    y_bin = (y_i == 2).astype(np.int64)
    t_bin = fit_T_binary(logits, y_bin)
    t_3c = fit_T_3class(logits, y_i)
    in_bin = bool(T_OOF_LOW <= t_bin <= T_OOF_HIGH)
    in_3c = bool(T_OOF_LOW <= t_3c <= T_OOF_HIGH)
    probs_t1 = softmax(np.asarray(logits, dtype=np.float64), axis=1)
    probs_tb = softmax(np.asarray(logits, dtype=np.float64) / t_bin, axis=1)
    probs_t3 = softmax(np.asarray(logits, dtype=np.float64) / t_3c, axis=1)
    return {
        "n": int(len(y_i)),
        "fitted_T_binary_nll": round(t_bin, 6),
        "fitted_T_3class_nll": round(t_3c, 6),
        "binary_in_band_080_125": in_bin,
        "3class_in_band_080_125": in_3c,
        "locked_T_binary": 1.0 if in_bin else round(t_bin, 6),
        "locked_T_3class": 1.0 if in_3c else round(t_3c, 6),
        "at_T1": {
            "nll_binary": round(_nll_binary(logits, y_bin, 1.0), 4),
            "nll_3class": round(float(log_loss(y_i, probs_t1, labels=[0, 1, 2])), 4),
            "ece15": round(s1._compute_ece15(probs_t1, y_i), 4),
            "brier_3class": round(_brier_3class(probs_t1, y_i), 4),
        },
        "at_T_binary_oof": {
            "nll_binary": round(_nll_binary(logits, y_bin, t_bin), 4),
            "nll_3class": round(float(log_loss(y_i, probs_tb, labels=[0, 1, 2])), 4),
            "ece15": round(s1._compute_ece15(probs_tb, y_i), 4),
            "brier_3class": round(_brier_3class(probs_tb, y_i), 4),
        },
        "at_T_3class_oof": {
            "nll_binary": round(_nll_binary(logits, y_bin, t_3c), 4),
            "nll_3class": round(float(log_loss(y_i, probs_t3, labels=[0, 1, 2])), 4),
            "ece15": round(s1._compute_ece15(probs_t3, y_i), 4),
            "brier_3class": round(_brier_3class(probs_t3, y_i), 4),
        },
    }


def _train_tab1_final_epoch_only(
    x_all: np.ndarray,
    p_all: np.ndarray,
    y_train_src: np.ndarray,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    *,
    cfg: dict[str, Any],
    seed: int,
    max_epochs: int,
    device: str,
) -> tuple[np.ndarray, int]:
    """Train ST-GCN-lite for fixed max_epochs; evaluate val ONLY once at final epoch."""
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

    s1._seed_all(seed)
    tx_tr = torch.from_numpy(x_all[tr_idx])
    tp_tr = torch.from_numpy(p_all[tr_idx])
    ty_tr_np = np.asarray(y_train_src[tr_idx], dtype=np.int64)
    ty_tr = torch.from_numpy(ty_tr_np)
    tx_va = torch.from_numpy(x_all[va_idx])
    tp_va = torch.from_numpy(p_all[va_idx])

    counts = np.maximum(np.bincount(ty_tr_np, minlength=3), 1).astype(np.float64)
    sample_w_t = torch.from_numpy((1.0 / counts[ty_tr_np]).astype(np.float64))

    model = p8.build_phase8_model(head_mode="3class").to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR_INIT, weight_decay=s1.WEIGHT_DECAY)
    criterion = nn.CrossEntropyLoss(reduction="none")
    clip_norm = cfg.get("clip_norm")
    ds = TensorDataset(tx_tr, tp_tr, ty_tr)

    last_ep = 0
    for ep in range(1, max_epochs + 1):
        lr = audit_lr_at_epoch(cfg, ep)
        s1._set_optimizer_lr(opt, lr)
        sampler = WeightedRandomSampler(sample_w_t, num_samples=len(ty_tr_np), replacement=True)
        loader = DataLoader(ds, batch_size=s1.TAB1_BATCH, sampler=sampler, drop_last=False)
        model.train()
        for bx, bp, by in loader:
            bx, bp, by = bx.to(device), bp.to(device), by.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(bx, bp)
            loss = criterion(logits, by).mean()
            if not bool(torch.isfinite(loss)):
                raise ValueError(f"Non-finite loss in audit {cfg['id']} seed={seed} ep={ep}")
            loss.backward()
            if clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(clip_norm))
            opt.step()
        last_ep = ep

    if last_ep != max_epochs:
        raise RuntimeError(f"Expected final epoch {max_epochs}, got {last_ep}")
    with s1.preserve_rng_state():
        va_logits = s1._infer_tab1_logits(model, tx_va, tp_va, device)
    if not np.all(np.isfinite(va_logits)):
        raise ValueError(f"Non-finite val logits in audit {cfg['id']} seed={seed}")
    return va_logits.astype(np.float32), int(last_ep)


def compute_factorial_effects(pooled_metrics: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compute exact 2x2x2 main effects and interactions at E=30."""
    grid = {
        (0, 0, 0): "FACT_CONST_W0_C0_E30",
        (0, 0, 1): "FACT_CONST_W0_C1_E30",
        (0, 1, 0): "FACT_CONST_W1_C0_E30",
        (0, 1, 1): "FACT_CONST_W1_C1_E30",
        (1, 0, 0): "FACT_COS_W0_C0_E30",
        (1, 0, 1): "FACT_COS_W0_C1_E30",
        (1, 1, 0): "FACT_COS_W1_C0_E30",
        (1, 1, 1): "D-T1-07",
    }
    if not all(cid in pooled_metrics for cid in grid.values()):
        return {}
    out: dict[str, Any] = {}
    for metric in ("auroc_pos_vs_rest", "sens_at_spec90", "macro_f1", "neutral_recall", "ece15", "nll3"):
        y = {k: float(pooled_metrics[cid][metric]) for k, cid in grid.items()}
        eff_cos = float(np.mean([y[(1, w, c)] - y[(0, w, c)] for w in (0, 1) for c in (0, 1)]))
        eff_warm = float(np.mean([y[(s, 1, c)] - y[(s, 0, c)] for s in (0, 1) for c in (0, 1)]))
        eff_clip = float(np.mean([y[(s, w, 1)] - y[(s, w, 0)] for s in (0, 1) for w in (0, 1)]))
        int_cos_warm = 0.5 * float(np.mean([(y[(1, 1, c)] - y[(0, 1, c)]) - (y[(1, 0, c)] - y[(0, 0, c)]) for c in (0, 1)]))
        int_cos_clip = 0.5 * float(np.mean([(y[(1, w, 1)] - y[(0, w, 1)]) - (y[(1, w, 0)] - y[(0, w, 0)]) for w in (0, 1)]))
        int_warm_clip = 0.5 * float(np.mean([(y[(s, 1, 1)] - y[(s, 0, 1)]) - (y[(s, 1, 0)] - y[(s, 0, 0)]) for s in (0, 1)]))
        out[metric] = {
            "main_effect_cosine_vs_const": round(eff_cos, 4),
            "main_effect_warmup3_vs_0": round(eff_warm, 4),
            "main_effect_clip1_vs_none": round(eff_clip, 4),
            "interaction_cosine_x_warmup": round(int_cos_warm, 4),
            "interaction_cosine_x_clip": round(int_cos_clip, 4),
            "interaction_warmup_x_clip": round(int_warm_clip, 4),
        }
    return out


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _build_all_split_specs(
    fit_ids: list[str],
    fit_rows: list[tuple[np.ndarray, int]],
    y_all: np.ndarray,
    *,
    smoke: bool,
) -> tuple[np.ndarray, list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    groups_ref, folds_42 = p8.build_stratified_group_folds(fit_ids, fit_rows, n_splits=5, random_state=42)
    splits_map: dict[str, list[dict[str, Any]]] = {"sgkf_42": folds_42}
    specs: list[dict[str, Any]] = [
        {"key": "sgkf_42", "split_kind": "sgkf", "split_seed": 42, "folds": folds_42, "cfg_ids": None},
    ]
    if not smoke:
        for sp in (777, 2026):
            g_sp, f_sp = p8.build_stratified_group_folds(fit_ids, fit_rows, n_splits=5, random_state=sp)
            if not np.array_equal(g_sp, groups_ref):
                raise RuntimeError(f"Cluster IDs drifted for SGKF split_seed={sp}")
            splits_map[f"sgkf_{sp}"] = f_sp
            specs.append({"key": f"sgkf_{sp}", "split_kind": "sgkf", "split_seed": sp, "folds": f_sp, "cfg_ids": None})
        for rsp in RAND_CLUSTER_SEEDS:
            f_rand = build_random_cluster_folds(groups_ref, y_all, n_splits=5, seed=rsp)
            splits_map[f"rand_{rsp}"] = f_rand
            specs.append({"key": f"rand_{rsp}", "split_kind": "rand_cluster", "split_seed": rsp, "folds": f_rand, "cfg_ids": set(RAND_CONFIG_IDS)})
    return groups_ref, specs, splits_map


def run_audit(
    data_root: Path,
    out_dir: Path,
    *,
    device: str,
    smoke: bool = False,
) -> dict[str, Any]:
    t_start = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    fit_ids, fit_rows, x_all, p_all, y_all, data_meta = s1.load_tab1_fit595_only(data_root)
    seeds = (42,) if smoke else TAB1_SEEDS
    all_cfgs = (AUDIT_CONFIGS[0], AUDIT_CONFIGS[1], AUDIT_CONFIGS[10], AUDIT_CONFIGS[11], AUDIT_CONFIGS[12]) if smoke else AUDIT_CONFIGS
    cfg_by_id = {c["id"]: c for c in all_cfgs}

    groups_ref, split_specs, splits_map = _build_all_split_specs(fit_ids, fit_rows, y_all, smoke=smoke)
    cluster_audit = summarize_clusters(fit_rows, groups_ref, y_all)
    split_indep = audit_split_independence(splits_map, len(fit_ids))

    y_perm_within = permute_labels_within_clusters(y_all, groups_ref, seed=PERM_WITHIN_SEED)
    y_perm_global = permute_labels_global(y_all, seed=PERM_GLOBAL_SEED)
    perm_stats = {
        "within_cluster": {
            "seed": PERM_WITHIN_SEED,
            "fraction_labels_changed": round(float(np.mean(y_perm_within != y_all)), 4),
            "class_counts_preserved": [int(c) for c in np.bincount(y_perm_within, minlength=3)],
        },
        "global": {
            "seed": PERM_GLOBAL_SEED,
            "fraction_labels_changed": round(float(np.mean(y_perm_global != y_all)), 4),
            "class_counts_preserved": [int(c) for c in np.bincount(y_perm_global, minlength=3)],
        },
    }

    csv_path = out_dir / "tab1_audit_oof_logits.csv"
    fold_asserts: list[dict[str, Any]] = []
    sgkf_records: dict[int, dict[str, Any]] = {}
    indep_records: dict[int, dict[str, Any]] = {}
    per_split_report: dict[str, Any] = {}
    sgkf_nine: dict[str, dict[str, Any]] = {c["id"]: {"cells": [], "mean_auroc": None, "sd_auroc": None} for c in all_cfgs}
    indep_nine: dict[str, dict[str, Any]] = {cid: {"cells": [], "mean_auroc": None, "sd_auroc": None} for cid in RAND_CONFIG_IDS if cid in cfg_by_id}
    sgkf_ens_logits: dict[str, list[np.ndarray]] = {c["id"]: [] for c in all_cfgs}
    sgkf_eval_y: dict[str, list[np.ndarray]] = {c["id"]: [] for c in all_cfgs}
    indep_ens_logits: dict[str, list[np.ndarray]] = {cid: [] for cid in RAND_CONFIG_IDS if cid in cfg_by_id}
    indep_eval_y: dict[str, list[np.ndarray]] = {cid: [] for cid in RAND_CONFIG_IDS if cid in cfg_by_id}

    with csv_path.open("w", encoding="utf-8", newline="") as cf:
        writer = csv.writer(cf)
        writer.writerow(CSV_COLUMNS)

        for spec in split_specs:
            sk = spec["key"]
            skind = spec["split_kind"]
            sp = int(spec["split_seed"])
            folds = spec["folds"]
            active_cfgs = all_cfgs if spec["cfg_ids"] is None else tuple(c for c in all_cfgs if c["id"] in spec["cfg_ids"])
            fold_asserts.extend(assert_cluster_disjoint_folds(groups_ref, folds, sk, verbose=True))

            probs_map: dict[str, np.ndarray] = {}
            t_oof_sp: dict[str, Any] = {}
            configs_sp: dict[str, Any] = {}

            for c in active_cfgs:
                cid = c["id"]
                e_cap = 2 if smoke else int(c["epochs"])
                cfg_eff = {**c, "epochs": e_cap}
                perm_mode = c.get("perm")
                y_eval = y_perm_within if perm_mode == "within_cluster" else (y_perm_global if perm_mode == "global" else y_all)

                oof_logits = {s: np.full((len(fit_ids), 3), np.nan, np.float32) for s in seeds}
                for f in folds:
                    fid = int(f["fold"])
                    tr_idx = np.asarray(f["train_idx"], dtype=np.int64)
                    va_idx = np.asarray(f["val_idx"], dtype=np.int64)
                    for s in seeds:
                        run_seed = int(s) + fid * 1000
                        t0 = time.perf_counter()
                        va_logits, ep_cap = _train_tab1_final_epoch_only(
                            x_all, p_all, y_eval, tr_idx, va_idx,
                            cfg=cfg_eff, seed=run_seed, max_epochs=e_cap, device=device,
                        )
                        oof_logits[s][va_idx] = va_logits
                        for local_i, seq_i in enumerate(va_idx.tolist()):
                            writer.writerow([
                                skind, cid, sp, s, run_seed, fid,
                                fit_ids[seq_i], int(groups_ref[seq_i]), int(y_all[seq_i]), int(y_eval[seq_i]),
                                f"{float(va_logits[local_i, 0]):.8f}",
                                f"{float(va_logits[local_i, 1]):.8f}",
                                f"{float(va_logits[local_i, 2]):.8f}",
                                ep_cap, e_cap,
                            ])
                        if smoke or (fid == 0 and s == seeds[0]) or (fid == 4 and s == seeds[-1]):
                            print(
                                f"[AUDIT {sk}] {cid} f={fid} s={s} (run_seed={run_seed}, ep={ep_cap}/{e_cap}) "
                                f"{time.perf_counter()-t0:.1f}s",
                                flush=True,
                            )
                cf.flush()

                for s in seeds:
                    if not np.all(np.isfinite(oof_logits[s])):
                        raise ValueError(f"Incomplete/non-finite OOF logits for {sk} {cid} s={s}")
                ens_logits = np.mean([oof_logits[s] for s in seeds], axis=0)
                probs = s2._mean_logit_probs(oof_logits)
                probs_map[cid] = probs
                m_ens = s1._tab1_metrics_from_probs(probs, y_eval)
                seed_metrics: dict[str, float] = {}
                for s in seeds:
                    p_s = s2._mean_logit_probs({s: oof_logits[s]})
                    auc_s = float(s1._tab1_metrics_from_probs(p_s, y_eval)["auroc_pos_vs_rest"])
                    seed_metrics[str(s)] = round(auc_s, 4)
                    cell = {"split_key": sk, "split_seed": sp, "base_seed": int(s), "auroc_pos_vs_rest": round(auc_s, 4)}
                    if skind == "sgkf":
                        sgkf_nine[cid]["cells"].append(cell)
                    if sk in ("sgkf_42", "rand_106", "rand_107") and cid in indep_nine:
                        indep_nine[cid]["cells"].append(cell)

                configs_sp[cid] = {
                    "role": c["role"],
                    "sched": c["sched"],
                    "warmup_lr": int(c["warmup_lr"]),
                    "clip_norm": c["clip_norm"],
                    "epochs": e_cap,
                    "perm": perm_mode,
                    "oof_logit_mean_metrics": {k: round(float(v), 4) if v is not None else None for k, v in m_ens.items()},
                    "per_seed_auroc": seed_metrics,
                    "sd_between_seeds_auroc": round(float(np.std(list(seed_metrics.values()), ddof=1)), 5) if len(seeds) > 1 else None,
                    "epoch_captured_policy": "FIXED_FINAL_EPOCH_ONLY_NO_VAL_EARLY_STOP",
                }
                if perm_mode is None:
                    t_oof_sp[cid] = evaluate_t_oof_rule(ens_logits, y_eval)
                if skind == "sgkf":
                    sgkf_ens_logits[cid].append(ens_logits)
                    sgkf_eval_y[cid].append(y_eval)
                if sk in ("sgkf_42", "rand_106", "rand_107") and cid in indep_ens_logits:
                    indep_ens_logits[cid].append(ens_logits)
                    indep_eval_y[cid].append(y_eval)

            paired_sp = {}
            if not smoke:
                for c in active_cfgs:
                    if c["id"] == "A2_E12_CONTROL" or c.get("perm") is not None:
                        continue
                    paired_sp[c["id"]] = s1._tab1_cluster_paired_bootstrap(
                        probs_map[c["id"]], probs_map["A2_E12_CONTROL"], y_all, groups_ref, n_boot=2000, seed=20261221
                    )
            if skind == "sgkf":
                sgkf_records[sp] = {"groups": groups_ref, "y": y_all, "probs": probs_map}
            if sk in ("sgkf_42", "rand_106", "rand_107"):
                indep_records[sp] = {"groups": groups_ref, "y": y_all, "probs": {k: probs_map[k] for k in ("A2_E12_CONTROL", "D-T1-07") if k in probs_map}}
            per_split_report[sk] = {
                "split_kind": skind,
                "split_seed": sp,
                "n_clusters": int(len(set(groups_ref.tolist()))),
                "configs": configs_sp,
                "t_oof_calibration": t_oof_sp,
                "paired_vs_a2_e12": paired_sp,
            }

    # Summarize SGKF(42, 777, 2026)
    sgkf_keys = ["sgkf_42"] if smoke else [f"sgkf_{sp}" for sp in SPLIT_SEEDS]
    m_keys = ("auroc_pos_vs_rest", "sens_at_spec90", "macro_f1", "neutral_recall", "ece15", "nll3")
    pooled_sgkf_metrics: dict[str, dict[str, Any]] = {}
    t_oof_sgkf: dict[str, Any] = {}
    for c in all_cfgs:
        cid = c["id"]
        vals = [r["auroc_pos_vs_rest"] for r in sgkf_nine[cid]["cells"]]
        sgkf_nine[cid]["mean_auroc"] = round(float(np.mean(vals)), 4)
        sgkf_nine[cid]["sd_auroc"] = round(float(np.std(vals, ddof=1)), 5) if len(vals) > 1 else None
        pooled_sgkf_metrics[cid] = {
            mk: round(float(np.mean([per_split_report[sk]["configs"][cid]["oof_logit_mean_metrics"][mk] for sk in sgkf_keys])), 4)
            for mk in m_keys
        }
        if c.get("perm") is None:
            t_oof_sgkf[cid] = evaluate_t_oof_rule(
                np.concatenate(sgkf_ens_logits[cid], axis=0),
                np.concatenate(sgkf_eval_y[cid], axis=0),
            )

    pooled_sgkf_boot: dict[str, Any] = {}
    if not smoke:
        for c in all_cfgs:
            if c["id"] == "A2_E12_CONTROL" or c.get("perm") is not None:
                continue
            pooled_sgkf_boot[c["id"]] = s2._tab1_pooled_3split_bootstrap(
                sgkf_records, c["id"], "A2_E12_CONTROL", n_boot=2000, seed=20261221
            )

    # Summarize truly independent 3-split audit: SGKF-42 + RAND-106 + RAND-107
    indep_keys = ["sgkf_42"] if smoke else ["sgkf_42", "rand_106", "rand_107"]
    indep_metrics: dict[str, dict[str, Any]] = {}
    t_oof_indep: dict[str, Any] = {}
    for cid in indep_nine:
        vals = [r["auroc_pos_vs_rest"] for r in indep_nine[cid]["cells"]]
        indep_nine[cid]["mean_auroc"] = round(float(np.mean(vals)), 4)
        indep_nine[cid]["sd_auroc"] = round(float(np.std(vals, ddof=1)), 5) if len(vals) > 1 else None
        indep_metrics[cid] = {
            mk: round(float(np.mean([per_split_report[sk]["configs"][cid]["oof_logit_mean_metrics"][mk] for sk in indep_keys])), 4)
            for mk in m_keys
        }
        if cfg_by_id[cid].get("perm") is None:
            t_oof_indep[cid] = evaluate_t_oof_rule(
                np.concatenate(indep_ens_logits[cid], axis=0),
                np.concatenate(indep_eval_y[cid], axis=0),
            )
    indep_boot = {}
    if not smoke and "D-T1-07" in indep_records[42]["probs"]:
        indep_boot["D-T1-07"] = s2._tab1_pooled_3split_bootstrap(
            indep_records, "D-T1-07", "A2_E12_CONTROL", n_boot=2000, seed=20261221
        )

    factorial_effects = {} if smoke else compute_factorial_effects(pooled_sgkf_metrics)
    epoch_isolation = {}
    if all(k in pooled_sgkf_metrics for k in ("COS_W0_C0_E12", "COS_W1_C1_E12", "D-T1-07")):
        epoch_isolation = {
            "schedule_effect_at_e12_cos_w0_c0_minus_a2": round(
                pooled_sgkf_metrics["COS_W0_C0_E12"]["auroc_pos_vs_rest"] - pooled_sgkf_metrics["A2_E12_CONTROL"]["auroc_pos_vs_rest"], 4
            ),
            "full_recipe_effect_at_e12_cos_w1_c1_minus_a2": round(
                pooled_sgkf_metrics["COS_W1_C1_E12"]["auroc_pos_vs_rest"] - pooled_sgkf_metrics["A2_E12_CONTROL"]["auroc_pos_vs_rest"], 4
            ),
            "epoch_effect_e30_minus_e12_with_d_t1_07_recipe": round(
                pooled_sgkf_metrics["D-T1-07"]["auroc_pos_vs_rest"] - pooled_sgkf_metrics["COS_W1_C1_E12"]["auroc_pos_vs_rest"], 4
            ),
            "epoch_effect_e30_minus_e12_const_w0_c0": round(
                pooled_sgkf_metrics["FACT_CONST_W0_C0_E30"]["auroc_pos_vs_rest"] - pooled_sgkf_metrics["A2_E12_CONTROL"]["auroc_pos_vs_rest"], 4
            ) if "FACT_CONST_W0_C0_E30" in pooled_sgkf_metrics else None,
        }

    csv_sha = _sha256_file(csv_path)
    csv_rows = sum(1 for _ in csv_path.open("r", encoding="utf-8")) - 1

    report = {
        "schema": "PoseBalanceTab1V2AuditReport",
        "mode": "CHẾ_ĐỘ_KIỂM_TOÁN_CV_ONLY",
        "smoke": smoke,
        "elapsed_seconds": round(time.monotonic() - t_start, 2),
        "disclosure": PREREG_ENDPOINT_DISCLOSURE,
        "protocol": {
            "sgkf_split_seeds": [42] if smoke else list(SPLIT_SEEDS),
            "rand_cluster_split_seeds": [] if smoke else list(RAND_CLUSTER_SEEDS),
            "rand_config_ids": list(RAND_CONFIG_IDS),
            "base_seeds": list(seeds),
            "run_seed_rule": "run_seed = base_seed + fold * 1000",
            "ensemble_rule": "raw-logit mean across 3 seeds, then softmax(T=1.0)",
            "selection_policy": "FIXED_FINAL_EPOCH_ONLY_NO_VAL_EARLY_STOP",
            "val_evaluated_only_at_final_epoch": True,
            "lr_init": LR_INIT,
            "eta_min": ETA_MIN,
            "weight_decay": s1.WEIGHT_DECAY,
            "batch_size": s1.TAB1_BATCH,
        },
        "data_meta": data_meta,
        "cluster_audit": cluster_audit,
        "split_independence_audit": split_indep,
        "fold_disjoint_assertions": fold_asserts,
        "permutation_stats": perm_stats,
        "pooled_3split_mean_metrics": pooled_sgkf_metrics,
        "nine_value_split_seed_auroc": sgkf_nine,
        "factorial_2x2x2_effects_e30": factorial_effects,
        "schedule_vs_epoch_isolation": epoch_isolation,
        "t_oof_prereg_band": [T_OOF_LOW, T_OOF_HIGH],
        "t_oof_pooled_3split": t_oof_sgkf,
        "pooled_3split_bootstrap_vs_a2_e12": pooled_sgkf_boot,
        "independent_3split_audit": {
            "splits": indep_keys,
            "pooled_mean_metrics": indep_metrics,
            "nine_value_split_seed_auroc": indep_nine,
            "t_oof_pooled": t_oof_indep,
            "pooled_bootstrap_vs_a2_e12": indep_boot,
        },
        "per_split": per_split_report,
        "oof_logits_csv": {
            "path": csv_path.name,
            "rows": int(csv_rows),
            "sha256": csv_sha,
            "columns": list(CSV_COLUMNS),
        },
        "test_749_scored": False,
        "holdout_97_scored": False,
        "outer_130_views_scored": False,
        "onnx_exported": False,
        "candidate_exported": False,
    }
    s1._save_json(out_dir / "tab1_v2_audit_report.json", report)
    print(f"TAB1_V2_AUDIT_DONE smoke={smoke} rows={csv_rows} elapsed={report['elapsed_seconds']}s", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=p8.PKL_ROOT)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "results/diagnostics_cv/tab1_v2_audit")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    if args.preflight:
        fit_ids, fit_rows, _, _, y_all, meta = s1.load_tab1_fit595_only(args.data)
        groups_ref, split_specs, splits_map = _build_all_split_specs(fit_ids, fit_rows, y_all, smoke=False)
        fa = []
        for spec in split_specs:
            fa.extend(assert_cluster_disjoint_folds(groups_ref, spec["folds"], spec["key"], verbose=True))
        ca = summarize_clusters(fit_rows, groups_ref, y_all)
        si = audit_split_independence(splits_map, len(fit_ids))
        print("SPLIT_INDEP_TRIPLE_PASS:", si["independent_triple_pass"], si["independent_triple_checks"], flush=True)
        s1._save_json(args.out / "preflight.json", {
            "status": "PREFLIGHT_TAB1_AUDIT_OK",
            "n_configs": len(AUDIT_CONFIGS),
            "n_splits_total": len(split_specs),
            "data_meta": meta,
            "cluster_audit": ca,
            "split_independence_audit": si,
            "fold_assertions": fa,
            "test_749_scored": False,
        })
        print(f"PREFLIGHT_TAB1_AUDIT_OK configs={len(AUDIT_CONFIGS)} splits={len(split_specs)} clusters={ca['n_clusters']} pure={ca['pure_clusters']}", flush=True)
        return

    import torch
    device = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if args.smoke:
        run_audit(args.data, args.out, device=device, smoke=True)
    elif args.run:
        run_audit(args.data, args.out, device=device, smoke=False)
    else:
        raise ValueError("Specify --preflight, --smoke, or --run")


if __name__ == "__main__":
    main()
