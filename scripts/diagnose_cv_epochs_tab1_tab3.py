"""CV-Only Epoch-Sweep Diagnostic Study for Tab 1 (D-T1-01..12) and Tab 3 (D-T3-01..06).

CHẾ ĐỘ: CHẨN ĐOÁN — Model Freeze Intact.
Hard Invariants:
  - ZERO scoring or loading-for-eval of TEST 749, Holdout 97, or Tab 3 130-view outer.
  - ZERO overwrite of models/*.onnx or models/models_manifest.json.
  - ZERO modification of the 6 Phase 4 SHA-256 LF-locked files.
  - NO SD_fold / SD_seed ratios emitted anywhere (reported separately only).
  - Full-epoch weighted mean loss ONLY (never last-batch MSE).
  - Nested-ES selects E* strictly on group-disjoint inner_es_val (80/20 inside fold_train),
    then retrains a fresh Fixed model from the same seed on 100% fold_train for E* epochs
    before scoring fold_eval_val.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import pickle
import random
import sys
import tempfile
import time
from typing import Any
from zipfile import ZipFile

import numpy as np
from sklearn.metrics import f1_score, log_loss, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Safe minimal imports (no mediapipe required on minimal Kaggle images)
from scripts import train_tab1_phase8_cv as p8  # noqa: E402
from src.tab1_gait.gait_preprocessor import preprocess_gait_sequence  # noqa: E402

TAB1_SEEDS = (42, 43, 777)
TAB3_SEEDS = (42, 123, 777)
TAB1_BATCH = 32
TAB3_BATCH = 512
LR_INIT = 1e-3
WEIGHT_DECAY = 1e-4

TAB1_DEPLOYED_A2_REFIT_EPOCHS = 12
TAB1_DEPLOYED_A2_SHA256 = "253f04be3256ca0da93e3d768236f34230056a1c79267ef3db55a8f83b14c92f"
PHASE7D_REF_PIN = "8d32e473ccb1031182c056aeeb3dc6d8c2c35bd24305ddc7150e1b4c379653a9"

DEFAULT_NB4_CPU_REPORT = REPO_ROOT / "results/2026-12-13/nb4_13_12/cpu_report_local.json"
DEFAULT_TAB3_DATA = REPO_ROOT / "dataset/REHAB24-6"
DEFAULT_TAB3_CACHE = REPO_ROOT / "results/2026-12-12/nb1/rehab24_gate_b_cache.zip"
DEFAULT_TAB3_CONTROLS = REPO_ROOT / "results/2026-12-14/ft1_aspect_inner/kaggle_output/ft1_aspect_inner"

TAB1_CONFIGS: tuple[dict[str, Any], ...] = (
    {"id": "D-T1-01", "mode": "fixed", "sched": "const", "epochs": 30},
    {"id": "D-T1-02", "mode": "nested_es", "sched": "const", "epochs": 30, "warmup_es": 5, "patience": 10, "min_delta": 1e-3},
    {"id": "D-T1-03", "mode": "fixed", "sched": "const", "epochs": 60},
    {"id": "D-T1-04", "mode": "nested_es", "sched": "const", "epochs": 60, "warmup_es": 5, "patience": 10, "min_delta": 1e-3},
    {"id": "D-T1-05", "mode": "fixed", "sched": "const", "epochs": 100},
    {"id": "D-T1-06", "mode": "nested_es", "sched": "const", "epochs": 100, "warmup_es": 5, "patience": 10, "min_delta": 1e-3},
    {"id": "D-T1-07", "mode": "fixed", "sched": "warmup_cosine", "epochs": 30, "warmup_lr": 3, "eta_min": 1e-5, "clip_norm": 1.0},
    {"id": "D-T1-08", "mode": "nested_es", "sched": "warmup_cosine", "epochs": 30, "warmup_lr": 3, "eta_min": 1e-5, "clip_norm": 1.0, "warmup_es": 5, "patience": 10, "min_delta": 1e-3},
    {"id": "D-T1-09", "mode": "fixed", "sched": "warmup_cosine", "epochs": 60, "warmup_lr": 3, "eta_min": 1e-5, "clip_norm": 1.0},
    {"id": "D-T1-10", "mode": "nested_es", "sched": "warmup_cosine", "epochs": 60, "warmup_lr": 3, "eta_min": 1e-5, "clip_norm": 1.0, "warmup_es": 5, "patience": 10, "min_delta": 1e-3},
    {"id": "D-T1-11", "mode": "fixed", "sched": "warmup_cosine", "epochs": 100, "warmup_lr": 3, "eta_min": 1e-5, "clip_norm": 1.0},
    {"id": "D-T1-12", "mode": "nested_es", "sched": "warmup_cosine", "epochs": 100, "warmup_lr": 3, "eta_min": 1e-5, "clip_norm": 1.0, "warmup_es": 5, "patience": 10, "min_delta": 1e-3},
)

TAB3_CONFIGS: tuple[dict[str, Any], ...] = (
    {"id": "D-T3-01", "mode": "fixed", "epochs": 12},
    {"id": "D-T3-02", "mode": "nested_es", "epochs": 12, "warmup_es": 4, "patience": 6, "min_delta": 0.25},
    {"id": "D-T3-03", "mode": "fixed", "epochs": 30},
    {"id": "D-T3-04", "mode": "nested_es", "epochs": 30, "warmup_es": 4, "patience": 6, "min_delta": 0.25},
    {"id": "D-T3-05", "mode": "fixed", "epochs": 60},
    {"id": "D-T3-06", "mode": "nested_es", "epochs": 60, "warmup_es": 4, "patience": 6, "min_delta": 0.25},
)

TAB1_PROMOTION_GATE = {
    "min_delta_auroc": 0.015,
    "require_ci95_low_gt_0": True,
    "max_ece15": 0.0750,
    "max_nll3": 0.6249,
    "min_neutral_recall": 0.40,
}

# Frozen governance invariants
FORBIDDEN_RATIO_KEYS = ("sd_fold_over_sd_seed", "sd_ratio", "fold_seed_ratio")


def _sha256(path: Path, *, lf: bool = False) -> str:
    raw = path.read_bytes()
    if lf:
        raw = raw.replace(b"\r\n", b"\n")
    return sha256(raw).hexdigest()


def _save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8") as tmp:
            tmp_path = Path(tmp.name)
            json.dump(payload, tmp, indent=2, ensure_ascii=False, allow_nan=False)
        os.replace(tmp_path, path)
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _append_jsonl(handle, row: dict[str, Any]) -> None:
    for bad in FORBIDDEN_RATIO_KEYS:
        if bad in row:
            raise ValueError(f"Forbidden key {bad} in epoch_history.jsonl row")
    handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def _seed_all(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@contextmanager
def preserve_rng_state():
    """Save and restore Python, NumPy, CPU Torch, and CUDA RNG states around eval hooks."""
    import torch

    py_state = random.getstate()
    np_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.set_rng_state(torch_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


def verify_freeze_guards(*, check_models_manifest: bool = True) -> dict[str, Any]:
    """Assert Phase 4 LF locks and ONNX manifest digests are intact."""
    ref_path = REPO_ROOT / "splits/tab3_phase7d.json"
    out: dict[str, Any] = {"phase7d_ref_checked": False, "phase4_locks": {}, "models_manifest": {}}
    if ref_path.exists():
        pin = _sha256(ref_path, lf=True)
        if pin != PHASE7D_REF_PIN:
            raise ValueError(f"splits/tab3_phase7d.json SHA drift: {pin} != {PHASE7D_REF_PIN}")
        ref = json.loads(ref_path.read_text(encoding="utf-8"))
        out["phase7d_ref_checked"] = True
        for rel, expected in ref["phase4"].items():
            fpath = REPO_ROOT / rel
            if fpath.exists():
                actual = _sha256(fpath, lf=True)
                if actual != expected:
                    raise ValueError(f"Phase 4 lock drift: {rel} ({actual} != {expected})")
                out["phase4_locks"][rel] = "MATCH"
            else:
                out["phase4_locks"][rel] = "ABSENT_IN_MINIMAL_BUNDLE"
    if check_models_manifest:
        mpath = REPO_ROOT / "models/models_manifest.json"
        if mpath.exists():
            manifest = json.loads(mpath.read_text(encoding="utf-8"))
            for item in manifest["models"]:
                bpath = REPO_ROOT / item["path"]
                if bpath.exists():
                    actual = _sha256(bpath, lf=False)
                    if actual != item["sha256"]:
                        raise ValueError(f"Frozen ONNX SHA drift: {item['path']} ({actual} != {item['sha256']})")
                    out["models_manifest"][item["id"]] = "MATCH"
    return out


# ---------------------------------------------------------------------------
# Tab 1: CV595 Deterministic Precomputation, LR Schedule & Diagnostics
# ---------------------------------------------------------------------------

def _assert_zero_test_overlap(split_path: Path, seq_val_path: Path) -> tuple[list[str], list[str], list[str]]:
    split_raw = json.loads(split_path.read_text(encoding="utf-8"))
    seq_raw = json.loads(seq_val_path.read_text(encoding="utf-8"))
    fit_ids = [str(x) for x in seq_raw["FIT_SET"]]
    val_ids = [str(x) for x in seq_raw["VALIDATION_SET"]]
    test_ids = [str(x) for x in split_raw["TEST_SET"]]
    seq_test_ids = [str(x) for x in seq_raw["TEST_SET"]]
    if len(fit_ids) != 595 or len(val_ids) != 149 or len(test_ids) != 749:
        raise ValueError("Unexpected Scoliosis1K 595/149/749 split counts")
    if test_ids != seq_test_ids:
        raise ValueError("TEST_SET mismatch between split manifests")
    if set(fit_ids) & set(val_ids) or set(fit_ids) & set(test_ids) or set(val_ids) & set(test_ids):
        raise ValueError("Sequence overlap detected between FIT, VAL, and TEST")
    return fit_ids, val_ids, test_ids


def load_tab1_fit595_only(
    data_root: Path,
    *,
    split_path: Path = p8.SPLIT_PATH,
    seq_val_path: Path = p8.SEQUENCE_SPLIT_PATH,
) -> tuple[list[str], list[tuple[np.ndarray, int]], np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Load STRICTLY 595 FIT sequences (never opens VAL 149 or TEST 749 pickles)."""
    fit_ids, _, _ = _assert_zero_test_overlap(split_path, seq_val_path)
    lookup = p8.index_scoliosis1k_pkls(data_root)
    missing = [sid for sid in fit_ids if sid not in lookup]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} FIT_SET sequences under {data_root}")
    fit_rows: list[tuple[np.ndarray, int]] = []
    for sid in fit_ids:
        fpath, lbl = lookup[sid]
        with fpath.open("rb") as handle:
            arr = pickle.load(handle)
        fit_rows.append((np.asarray(arr, dtype=np.float32), p8.CLASSES.index(lbl)))
    x_all, p_all, y_all = precompute_tab1_arrays(fit_rows)
    # Cross-check exact equality against Phase 8's _tensorize_augmented on 5 deterministic rows
    check_idx = [0, len(fit_rows) // 4, len(fit_rows) // 2, (3 * len(fit_rows)) // 4, len(fit_rows) - 1]
    rx, rp, ry = p8._tensorize_augmented([fit_rows[i] for i in check_idx], mirror_prob=0.0, jitter_crop=False, seed=42)
    if not (np.array_equal(x_all[check_idx], rx) and np.array_equal(p_all[check_idx], rp) and np.array_equal(y_all[check_idx], ry)):
        raise ValueError("Precomputed Tab 1 tensors diverged from Phase 8 _tensorize_augmented")
    meta = {
        "n_fit": len(fit_ids),
        "val_149_loaded": False,
        "test_749_loaded": False,
        "test_749_scored": False,
        "split_sha256": _sha256(split_path),
        "seq_val_sha256": _sha256(seq_val_path),
    }
    return fit_ids, fit_rows, x_all, p_all, y_all, meta


def precompute_tab1_arrays(rows: list[tuple[np.ndarray, int]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs, ps, ys = [], [], []
    for arr, label in rows:
        sk, pav = preprocess_gait_sequence(arr)
        xs.append(sk)
        ps.append([pav[k] for k in ("shd_norm", "phd_norm", "trunk_tilt_deg")])
        ys.append(int(label))
    return np.asarray(xs, np.float32), np.asarray(ps, np.float32), np.asarray(ys, np.int64)


def tab1_lr_at_epoch(cfg: dict[str, Any], epoch_idx_1based: int) -> float:
    """Deterministic LR schedule matching plan: Const or LinearWarmup(3)+CosineAnnealing."""
    if cfg["sched"] == "const":
        return LR_INIT
    e = epoch_idx_1based
    w = int(cfg["warmup_lr"])
    e_max = int(cfg["epochs"])
    eta_min = float(cfg["eta_min"])
    if e <= w:
        # start_factor = 1/3 -> epoch 1: 1/3, epoch 2: 2/3, epoch 3: 1.0
        return LR_INIT * (1.0 / 3.0 + (2.0 / 3.0) * (e - 1) / max(1, w - 1))
    progress = min(1.0, max(0.0, (e - w) / max(1, e_max - w)))
    return eta_min + 0.5 * (LR_INIT - eta_min) * (1.0 + math.cos(math.pi * progress))


def _set_optimizer_lr(opt, lr: float) -> None:
    for pg in opt.param_groups:
        pg["lr"] = float(lr)


def _compute_ece15(probs: np.ndarray, y: np.ndarray) -> float:
    confs = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    accs = (preds == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, 16)
    ece = 0.0
    for b in range(15):
        m = (confs >= edges[b]) & (confs <= edges[b + 1] if b == 14 else confs < edges[b + 1])
        if m.any():
            ece += (float(m.sum()) / len(y)) * abs(float(accs[m].mean()) - float(confs[m].mean()))
    return float(ece)


def _sens_at_spec(y_pos: np.ndarray, pos_scores: np.ndarray, min_spec: float = 0.90) -> float | None:
    if len(np.unique(y_pos)) < 2:
        return None
    fpr, tpr, _ = roc_curve(y_pos, pos_scores)
    valid = np.where((1.0 - fpr) >= min_spec)[0]
    return float(tpr[int(valid[np.argmax(tpr[valid])])]) if len(valid) else None


def _eval_tab1_metrics(logits: np.ndarray, y: np.ndarray, class_weights: np.ndarray | None = None) -> dict[str, Any]:
    arr = np.asarray(logits, dtype=np.float64)
    scaled = arr - np.max(arr, axis=1, keepdims=True)
    ex = np.exp(scaled)
    probs = ex / np.maximum(np.sum(ex, axis=1, keepdims=True), 1e-12)
    y_i = np.asarray(y, dtype=np.int64)
    y_pos = (y_i == 2).astype(np.int64)
    pos_scores = probs[:, 2]
    ce_unweighted = float(log_loss(y_i, probs, labels=[0, 1, 2]))
    ce_balanced = None
    if class_weights is not None:
        p_true = np.clip(probs[np.arange(len(y_i)), y_i], 1e-12, 1.0)
        sw = class_weights[y_i]
        ce_balanced = float(np.sum(-np.log(p_true) * sw) / np.maximum(np.sum(sw), 1e-12))
    preds = np.argmax(probs, axis=1)
    auroc = float(roc_auc_score(y_pos, pos_scores)) if len(np.unique(y_pos)) == 2 else None
    macro_f1 = float(f1_score(y_i, preds, labels=[0, 1, 2], average="macro", zero_division=0))
    neu_mask = y_i == 1
    neu_recall = float(np.mean(preds[neu_mask] == 1)) if neu_mask.any() else None
    return {
        "ce_unweighted": ce_unweighted,
        "ce_class_balanced": ce_balanced,
        "nll3": ce_unweighted,
        "auroc_pos_vs_rest": auroc,
        "ece15": _compute_ece15(probs, y_i),
        "macro_f1": macro_f1,
        "neutral_recall": neu_recall,
        "sens_at_spec90": _sens_at_spec(y_pos, pos_scores, 0.90),
    }


def _infer_tab1_logits(model, tx_t, tp_t, device: str, batch_size: int = 128) -> np.ndarray:
    import torch

    was_training = model.training
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(tx_t), batch_size):
            bx = tx_t[i : i + batch_size].to(device)
            bp = tp_t[i : i + batch_size].to(device)
            outs.append(model(bx, bp).detach().cpu().numpy().astype(np.float32))
    if was_training:
        model.train()
    return np.concatenate(outs, axis=0) if outs else np.empty((0, 3), np.float32)


def _select_es_epoch(curve_losses: list[float], *, warmup_es: int, patience: int, min_delta: float) -> tuple[int, int]:
    """Return (best_epoch_1based, stop_epoch_1based) using full-epoch inner_es_val NLL3 / MSE."""
    best_val = float("inf")
    best_epoch = max(1, min(warmup_es, len(curve_losses)))
    since_best = 0
    for ep_1, val in enumerate(curve_losses, 1):
        if ep_1 < warmup_es:
            continue
        if val < best_val - min_delta:
            best_val = val
            best_epoch = ep_1
            since_best = 0
        else:
            since_best += 1
            if since_best >= patience:
                return best_epoch, ep_1
    return best_epoch, len(curve_losses)


def _make_tab1_inner_split(train_idx: np.ndarray, y_all: np.ndarray, groups_all: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic group-disjoint 80/20 split inside fold_train for Nested-ES E* selection."""
    tr_y = y_all[train_idx]
    tr_g = groups_all[train_idx]
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    for sub_rel, es_rel in sgkf.split(train_idx, tr_y, tr_g):
        sub_idx = train_idx[sub_rel]
        es_idx = train_idx[es_rel]
        if set(groups_all[sub_idx]) & set(groups_all[es_idx]):
            raise ValueError("Inner ES group leakage detected")
        if all(np.sum(y_all[sub_idx] == c) > 0 for c in range(3)):
            return sub_idx, es_idx
    raise ValueError("Failed to find valid 3-class inner ES split inside fold_train")


def _train_tab1_trajectory(
    x_all: np.ndarray,
    p_all: np.ndarray,
    y_all: np.ndarray,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    *,
    cfg: dict[str, Any],
    seed: int,
    max_epochs: int,
    device: str,
    early_stop: bool = False,
    capture_epochs: set[int] | None = None,
    record_eval: bool = True,
) -> dict[str, Any]:
    """Train ST-GCN-lite A2 on tr_idx with RNG-isolated per-epoch evaluation on full tr_idx & va_idx."""
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

    _seed_all(seed)
    tx_tr = torch.from_numpy(x_all[tr_idx])
    tp_tr = torch.from_numpy(p_all[tr_idx])
    ty_tr_np = y_all[tr_idx]
    ty_tr = torch.from_numpy(ty_tr_np)
    tx_va = torch.from_numpy(x_all[va_idx])
    tp_va = torch.from_numpy(p_all[va_idx])
    ty_va_np = y_all[va_idx]

    counts = np.maximum(np.bincount(ty_tr_np, minlength=3), 1).astype(np.float64)
    class_weights = counts.sum() / (3.0 * counts)
    sample_w_np = (1.0 / counts[ty_tr_np]).astype(np.float64)
    sample_w_t = torch.from_numpy(sample_w_np)

    model = p8.build_phase8_model(head_mode="3class").to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR_INIT, weight_decay=WEIGHT_DECAY)
    criterion = nn.CrossEntropyLoss(reduction="none")
    clip_norm = cfg.get("clip_norm")

    ds = TensorDataset(tx_tr, tp_tr, ty_tr)
    epoch_rows: list[dict[str, Any]] = []
    captured_logits: dict[int, np.ndarray] = {}
    val_nll_curve: list[float] = []

    best_es_val = float("inf")
    best_es_ep = max(1, min(int(cfg.get("warmup_es", 5)), max_epochs))
    since_best = 0

    for ep in range(1, max_epochs + 1):
        lr = tab1_lr_at_epoch(cfg, ep)
        _set_optimizer_lr(opt, lr)
        # Keep Phase 8 sampler construction identical to train_tab1_phase8_cv.py
        sampler = WeightedRandomSampler(sample_w_t, num_samples=len(ty_tr_np), replacement=True)
        loader = DataLoader(ds, batch_size=TAB1_BATCH, sampler=sampler, drop_last=False)

        model.train()
        loss_sum = 0.0
        n_seen = 0
        for bx, bp, by in loader:
            bx, bp, by = bx.to(device), bp.to(device), by.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(bx, bp)
            per_sample = criterion(logits, by)
            loss = per_sample.mean()
            if not bool(torch.isfinite(loss)):
                raise ValueError(f"Non-finite loss in Tab 1 {cfg['id']} seed={seed} ep={ep}")
            loss.backward()
            if clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(clip_norm))
            opt.step()
            loss_sum += float(per_sample.detach().sum().item())
            n_seen += int(by.numel())
        train_running_loss = loss_sum / max(1, n_seen)

        # RNG-isolated full-epoch eval on 100% tr_idx and va_idx
        if record_eval or early_stop or (capture_epochs and ep in capture_epochs):
            with preserve_rng_state():
                tr_logits = _infer_tab1_logits(model, tx_tr, tp_tr, device)
                va_logits = _infer_tab1_logits(model, tx_va, tp_va, device)
            tr_m = _eval_tab1_metrics(tr_logits, ty_tr_np, class_weights=class_weights)
            va_m = _eval_tab1_metrics(va_logits, ty_va_np, class_weights=None)
            val_nll_curve.append(va_m["nll3"])
            if capture_epochs is not None and ep in capture_epochs:
                captured_logits[ep] = va_logits
            epoch_rows.append({
                "epoch": ep,
                "lr": round(lr, 8),
                "train_running_loss": round(train_running_loss, 6),
                "train_eval_ce_unweighted": round(tr_m["ce_unweighted"], 6),
                "train_eval_ce_class_balanced": round(float(tr_m["ce_class_balanced"]), 6),
                "train_auroc_pos_vs_rest": round(float(tr_m["auroc_pos_vs_rest"]), 6) if tr_m["auroc_pos_vs_rest"] is not None else None,
                "train_macro_f1": round(tr_m["macro_f1"], 6),
                "val_eval_ce_unweighted": round(va_m["ce_unweighted"], 6),
                "val_nll3": round(va_m["nll3"], 6),
                "val_auroc_pos_vs_rest": round(float(va_m["auroc_pos_vs_rest"]), 6) if va_m["auroc_pos_vs_rest"] is not None else None,
                "val_ece15": round(va_m["ece15"], 6),
                "val_macro_f1": round(va_m["macro_f1"], 6),
                "val_neutral_recall": round(float(va_m["neutral_recall"]), 6) if va_m["neutral_recall"] is not None else None,
                "val_sens_at_spec90": round(float(va_m["sens_at_spec90"]), 6) if va_m["sens_at_spec90"] is not None else None,
            })
            if early_stop and ep >= int(cfg["warmup_es"]):
                if va_m["nll3"] < best_es_val - float(cfg["min_delta"]):
                    best_es_val = va_m["nll3"]
                    best_es_ep = ep
                    since_best = 0
                else:
                    since_best += 1
                    if since_best >= int(cfg["patience"]):
                        break

    return {
        "rows": epoch_rows,
        "captured_logits": captured_logits,
        "val_nll_curve": val_nll_curve,
        "best_es_epoch": best_es_ep if early_stop else None,
        "stop_epoch": len(epoch_rows),
        "final_val_logits": captured_logits.get(max_epochs) if capture_epochs and max_epochs in capture_epochs else None,
    }


def _tab1_ensemble_probs(logits_by_seed: dict[int, np.ndarray]) -> np.ndarray:
    probs_list = []
    for s in sorted(logits_by_seed):
        p, _ = p8.logits_to_probs(logits_by_seed[s], head_mode="3class", temperature=1.0)
        probs_list.append(p)
    return np.mean(np.stack(probs_list, axis=0), axis=0)


def _tab1_metrics_from_probs(probs: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    y_i = np.asarray(y, dtype=np.int64)
    y_pos = (y_i == 2).astype(np.int64)
    pos = probs[:, 2]
    preds = np.argmax(probs, axis=1)
    neu_mask = y_i == 1
    return {
        "auroc_pos_vs_rest": float(roc_auc_score(y_pos, pos)) if len(np.unique(y_pos)) == 2 else None,
        "sens_at_spec90": _sens_at_spec(y_pos, pos, 0.90),
        "macro_f1": float(f1_score(y_i, preds, labels=[0, 1, 2], average="macro", zero_division=0)),
        "neutral_recall": float(np.mean(preds[neu_mask] == 1)) if neu_mask.any() else None,
        "ece15": _compute_ece15(probs, y_i),
        "nll3": float(log_loss(y_i, probs, labels=[0, 1, 2])),
    }


def _tab1_cluster_paired_bootstrap(
    cand_probs: np.ndarray,
    base_probs: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 20261221,
) -> dict[str, Any]:
    uniq = sorted(set(groups.tolist()))
    g_idx = [np.flatnonzero(groups == g) for g in uniq]
    rng = np.random.default_rng(seed)
    deltas: dict[str, list[float]] = {k: [] for k in ("auroc_pos_vs_rest", "sens_at_spec90", "macro_f1", "neutral_recall", "ece15", "nll3")}
    for _ in range(n_boot):
        draw = rng.integers(0, len(uniq), size=len(uniq))
        idx = np.concatenate([g_idx[i] for i in draw])
        if len(np.unique((y[idx] == 2).astype(np.int64))) < 2 or not np.any(y[idx] == 1):
            continue
        mc = _tab1_metrics_from_probs(cand_probs[idx], y[idx])
        mb = _tab1_metrics_from_probs(base_probs[idx], y[idx])
        for k in deltas:
            if mc[k] is not None and mb[k] is not None:
                deltas[k].append(float(mc[k] - mb[k]))
    mc0 = _tab1_metrics_from_probs(cand_probs, y)
    mb0 = _tab1_metrics_from_probs(base_probs, y)
    out: dict[str, Any] = {"n_clusters": len(uniq), "n_boot": n_boot, "metrics": {}}
    for k, vals in deltas.items():
        arr = np.asarray(vals, dtype=np.float64)
        out["metrics"][k] = {
            "point_cand": round(float(mc0[k]), 4) if mc0[k] is not None else None,
            "point_base": round(float(mb0[k]), 4) if mb0[k] is not None else None,
            "delta": round(float(mc0[k] - mb0[k]), 4) if (mc0[k] is not None and mb0[k] is not None) else None,
            "ci95": [round(float(np.percentile(arr, 2.5)), 4), round(float(np.percentile(arr, 97.5)), 4)] if len(arr) else None,
            "se_cluster": round(float(np.std(arr, ddof=1)), 5) if len(arr) > 1 else None,
            "valid_replicates": int(len(arr)),
        }
    return out


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def compute_tab1_power_analysis(se_cluster_values: list[float], target_delta: float = 0.015) -> dict[str, Any]:
    """Compute critical delta, 80%-power MDE, and power at true delta=+0.015 on 32 clusters."""
    # Reference SE from Phase 8 oof_lock.json if available
    ref_se = 0.0176  # A2_3seed vs A0_3seed empirically ~0.0176 (SE_clu)
    oof_lock = REPO_ROOT / "results/phase8/oof_calibration_b/oof_lock.json"
    if oof_lock.exists():
        obj = json.loads(oof_lock.read_text(encoding="utf-8"))
        ci = obj.get("oof_cluster_paired_cis", {}).get("A2_3seed_minus_A0_3seed", {}).get("auroc_positive_vs_rest", {}).get("ci95")
        if ci and len(ci) == 2:
            ref_se = (float(ci[1]) - float(ci[0])) / (2.0 * 1.96)
    vals = [float(v) for v in se_cluster_values if v is not None and v > 0]
    se_med = float(np.median(vals)) if vals else ref_se
    se_use = max(se_med, 1e-6)
    return {
        "n_clusters": 32,
        "reference_a2_vs_a0_se_cluster": round(ref_se, 5),
        "median_sweep_se_cluster_delta_auroc": round(se_med, 5),
        "critical_observed_delta_for_ci95_low_gt_0": round(1.96 * se_use, 4),
        "mde_80pct_power_one_sided_alpha_0025": round(2.80 * se_use, 4),
        "approx_power_at_true_delta_0015": round(1.0 - _norm_cdf(1.96 - target_delta / se_use), 4),
        "note": "Trên 32 cụm xương, với độ lệch chuẩn ghép cặp điển hình ~0.014-0.018, tiêu chí ΔAUROC >= +0.015 với ci95_low > 0 có công suất thấp; 'không chứng minh được do độ phân giải 32 cụm' là kết quả khoa học hợp lệ.",
    }


def _aggregate_epoch_rows(
    raw_rows: list[dict[str, Any]],
    *,
    tab: str,
    config_id: str,
    fold_key: str,
    metrics: tuple[str, ...],
) -> list[dict[str, Any]]:
    """Aggregate mean, SD_between_folds, and SD_between_seeds separately (NO ratio!)."""
    by_ep: dict[int, list[dict[str, Any]]] = {}
    for r in raw_rows:
        by_ep.setdefault(int(r["epoch"]), []).append(r)
    summaries = []
    for ep in sorted(by_ep):
        group = by_ep[ep]
        rec: dict[str, Any] = {
            "tab": tab,
            "config_id": config_id,
            "phase": "outer_epoch_summary",
            "epoch": ep,
            "n_runs": len(group),
        }
        folds = sorted({r[fold_key] for r in group})
        seeds = sorted({r["seed"] for r in group})
        for m in metrics:
            vals = [float(r[m]) for r in group if r.get(m) is not None]
            if not vals:
                rec[m] = None
                continue
            fold_means = [
                float(np.mean([float(r[m]) for r in group if r[fold_key] == f and r.get(m) is not None]))
                for f in folds
                if any(r[fold_key] == f and r.get(m) is not None for r in group)
            ]
            seed_means = [
                float(np.mean([float(r[m]) for r in group if r["seed"] == s and r.get(m) is not None]))
                for s in seeds
                if any(r["seed"] == s and r.get(m) is not None for r in group)
            ]
            rec[m] = {
                "mean": round(float(np.mean(vals)), 6),
                "sd_between_folds": round(float(np.std(fold_means, ddof=1)), 6) if len(fold_means) > 1 else None,
                "sd_between_seeds": round(float(np.std(seed_means, ddof=1)), 6) if len(seed_means) > 1 else None,
            }
        summaries.append(rec)
    return summaries


def _run_tab1_split(
    fit_ids: list[str],
    fit_rows: list[tuple[np.ndarray, int]],
    x_all: np.ndarray,
    p_all: np.ndarray,
    y_all: np.ndarray,
    *,
    split_seed: int,
    configs: tuple[dict[str, Any], ...],
    seeds: tuple[int, ...],
    device: str,
    jsonl_handle,
    smoke_limit_folds: int | None = None,
    smoke_epochs: int | None = None,
    emit_prefix: str = "",
) -> dict[str, Any]:
    groups, folds = p8.build_stratified_group_folds(fit_ids, fit_rows, n_splits=5, random_state=split_seed)
    active_folds = folds[:smoke_limit_folds] if smoke_limit_folds else folds
    n_fit = len(fit_ids)

    oof_logits: dict[str, dict[int, np.ndarray]] = {}
    config_epoch_raw: dict[str, list[dict[str, Any]]] = {}
    nested_es_stars: dict[str, list[dict[str, Any]]] = {}

    def _ensure_store(cid: str):
        oof_logits.setdefault(cid, {s: np.full((n_fit, 3), np.nan, np.float32) for s in seeds})
        config_epoch_raw.setdefault(cid, [])

    # 1. Fixed Const LR (single 100-epoch trajectory covers E=12, 30, 60, 100 identically via RNG isolation!)
    const_fixed = [c for c in configs if c["mode"] == "fixed" and c["sched"] == "const"]
    if const_fixed:
        max_ep_c = max(smoke_epochs or c["epochs"] for c in const_fixed)
        cap_eps = {12, *(smoke_epochs or c["epochs"] for c in const_fixed)}
        cap_eps = {e for e in cap_eps if e <= max_ep_c}
        _ensure_store("A2_BASELINE_E12")
        for c in const_fixed:
            _ensure_store(c["id"])
        for f in active_folds:
            fid = f["fold"]
            tr_idx = np.asarray(f["train_idx"], dtype=np.int64)
            va_idx = np.asarray(f["val_idx"], dtype=np.int64)
            for s in seeds:
                t0 = time.perf_counter()
                res = _train_tab1_trajectory(
                    x_all, p_all, y_all, tr_idx, va_idx,
                    cfg={"id": "D-T1-CONST-SHARED", "sched": "const", "epochs": max_ep_c},
                    seed=s, max_epochs=max_ep_c, device=device, capture_epochs=cap_eps,
                )
                print(f"[Tab1 split={split_seed}] Const f={fid} s={s} ({max_ep_c}ep) {time.perf_counter()-t0:.1f}s", flush=True)
                if 12 in res["captured_logits"]:
                    oof_logits["A2_BASELINE_E12"][s][va_idx] = res["captured_logits"][12]
                for c in const_fixed:
                    e_cap = smoke_epochs or c["epochs"]
                    cid = emit_prefix + c["id"]
                    oof_logits[c["id"]][s][va_idx] = res["captured_logits"][e_cap]
                    for r in res["rows"][:e_cap]:
                        row = {"tab": "tab1", "config_id": cid, "phase": "outer_fixed", "split_seed": split_seed, "fold": fid, "seed": s, **r}
                        config_epoch_raw[c["id"]].append(row)
                        _append_jsonl(jsonl_handle, row)
        jsonl_handle.flush()

    # 2. Fixed Warmup+Cosine (each E_max has its own schedule curve)
    for c in [c for c in configs if c["mode"] == "fixed" and c["sched"] == "warmup_cosine"]:
        e_cap = smoke_epochs or c["epochs"]
        _ensure_store(c["id"])
        cfg_eff = {**c, "epochs": e_cap}
        for f in active_folds:
            fid = f["fold"]
            tr_idx = np.asarray(f["train_idx"], dtype=np.int64)
            va_idx = np.asarray(f["val_idx"], dtype=np.int64)
            for s in seeds:
                t0 = time.perf_counter()
                res = _train_tab1_trajectory(
                    x_all, p_all, y_all, tr_idx, va_idx,
                    cfg=cfg_eff, seed=s, max_epochs=e_cap, device=device, capture_epochs={e_cap},
                )
                print(f"[Tab1 split={split_seed}] {c['id']} f={fid} s={s} ({e_cap}ep) {time.perf_counter()-t0:.1f}s", flush=True)
                oof_logits[c["id"]][s][va_idx] = res["captured_logits"][e_cap]
                for r in res["rows"]:
                    row = {"tab": "tab1", "config_id": emit_prefix + c["id"], "phase": "outer_fixed", "split_seed": split_seed, "fold": fid, "seed": s, **r}
                    config_epoch_raw[c["id"]].append(row)
                    _append_jsonl(jsonl_handle, row)
        jsonl_handle.flush()

    # 3. Nested-ES -> Retrain-100% (Adjustment 3: ES picks E* ONLY, then retrain fresh Fixed(E*) on 100% fold_train!)
    for c in [c for c in configs if c["mode"] == "nested_es"]:
        e_cap = smoke_epochs or c["epochs"]
        warmup_es = min(int(c["warmup_es"]), e_cap)
        cfg_eff = {**c, "epochs": e_cap, "warmup_es": warmup_es}
        _ensure_store(c["id"])
        nested_es_stars[c["id"]] = []
        for f in active_folds:
            fid = f["fold"]
            tr_idx = np.asarray(f["train_idx"], dtype=np.int64)
            va_idx = np.asarray(f["val_idx"], dtype=np.int64)
            sub_idx, es_idx = _make_tab1_inner_split(tr_idx, y_all, groups)
            for s in seeds:
                t0 = time.perf_counter()
                inner_res = _train_tab1_trajectory(
                    x_all, p_all, y_all, sub_idx, es_idx,
                    cfg=cfg_eff, seed=s, max_epochs=e_cap, device=device, early_stop=True,
                )
                e_star = int(inner_res["best_es_epoch"])
                for r in inner_res["rows"]:
                    _append_jsonl(jsonl_handle, {
                        "tab": "tab1", "config_id": emit_prefix + c["id"], "phase": "inner_es_search",
                        "split_seed": split_seed, "fold": fid, "seed": s, "e_star_selected": e_star, **r,
                    })
                # Stage B: Retrain fresh Fixed model on 100% fold_train for E* epochs (identical LR schedule truncated at E*)
                retrain_res = _train_tab1_trajectory(
                    x_all, p_all, y_all, tr_idx, va_idx,
                    cfg=cfg_eff, seed=s, max_epochs=e_star, device=device, capture_epochs={e_star},
                )
                oof_logits[c["id"]][s][va_idx] = retrain_res["captured_logits"][e_star]
                nested_es_stars[c["id"]].append({
                    "fold": fid, "seed": s, "e_star": e_star, "inner_stop_epoch": inner_res["stop_epoch"],
                    "inner_n_subtrain": int(len(sub_idx)), "inner_n_es_val": int(len(es_idx)),
                    "retrain_n_full_fold_train": int(len(tr_idx)),
                })
                for r in retrain_res["rows"]:
                    row = {
                        "tab": "tab1", "config_id": emit_prefix + c["id"], "phase": "outer_retrain_100pct",
                        "split_seed": split_seed, "fold": fid, "seed": s, "e_star_selected": e_star, **r,
                    }
                    config_epoch_raw[c["id"]].append(row)
                    _append_jsonl(jsonl_handle, row)
                print(f"[Tab1 split={split_seed}] {c['id']} f={fid} s={s} E*={e_star}/{e_cap} {time.perf_counter()-t0:.1f}s", flush=True)
        jsonl_handle.flush()

    # Summaries + cluster bootstrap vs A2_BASELINE_E12
    metrics_to_agg = ("train_running_loss", "train_eval_ce_unweighted", "train_eval_ce_class_balanced",
                      "train_auroc_pos_vs_rest", "train_macro_f1", "val_eval_ce_unweighted", "val_nll3",
                      "val_auroc_pos_vs_rest", "val_ece15", "val_macro_f1", "val_neutral_recall", "val_sens_at_spec90")
    summaries_out: dict[str, Any] = {}
    se_list: list[float] = []
    full_eval = smoke_limit_folds is None

    if full_eval and "A2_BASELINE_E12" in oof_logits:
        base_probs = _tab1_ensemble_probs(oof_logits["A2_BASELINE_E12"])
        base_m = _tab1_metrics_from_probs(base_probs, y_all)
        base_seed_auroc = [_tab1_metrics_from_probs(_tab1_ensemble_probs({s: oof_logits["A2_BASELINE_E12"][s]}), y_all)["auroc_pos_vs_rest"] for s in seeds]
        summaries_out["A2_BASELINE_E12"] = {
            "oof_ensemble_metrics": {k: round(float(v), 4) if v is not None else None for k, v in base_m.items()},
            "per_seed_auroc": [round(float(v), 4) for v in base_seed_auroc],
            "sd_between_seeds_auroc": round(float(np.std(base_seed_auroc, ddof=1)), 5) if len(base_seed_auroc) > 1 else None,
        }
    else:
        base_probs = None

    for c in configs:
        cid = c["id"]
        ep_sum = _aggregate_epoch_rows(config_epoch_raw[cid], tab="tab1", config_id=emit_prefix + cid, fold_key="fold", metrics=metrics_to_agg)
        for srow in ep_sum:
            _append_jsonl(jsonl_handle, srow)
        entry: dict[str, Any] = {
            "spec": c,
            "nested_es_stars": nested_es_stars.get(cid),
            "e_star_median": float(np.median([x["e_star"] for x in nested_es_stars[cid]])) if cid in nested_es_stars else None,
        }
        if full_eval and base_probs is not None:
            cand_probs = _tab1_ensemble_probs(oof_logits[cid])
            cm = _tab1_metrics_from_probs(cand_probs, y_all)
            boot = _tab1_cluster_paired_bootstrap(cand_probs, base_probs, y_all, groups, n_boot=2000, seed=20261221)
            se_v = boot["metrics"]["auroc_pos_vs_rest"]["se_cluster"]
            if se_v is not None:
                se_list.append(float(se_v))
            seed_aurocs = [_tab1_metrics_from_probs(_tab1_ensemble_probs({s: oof_logits[cid][s]}), y_all)["auroc_pos_vs_rest"] for s in seeds]
            d_auroc = boot["metrics"]["auroc_pos_vs_rest"]["delta"]
            ci_low = boot["metrics"]["auroc_pos_vs_rest"]["ci95"][0] if boot["metrics"]["auroc_pos_vs_rest"]["ci95"] else None
            passes = bool(
                d_auroc is not None and ci_low is not None
                and d_auroc >= TAB1_PROMOTION_GATE["min_delta_auroc"]
                and ci_low > 0.0
                and cm["ece15"] <= TAB1_PROMOTION_GATE["max_ece15"]
                and cm["nll3"] <= TAB1_PROMOTION_GATE["max_nll3"]
                and (cm["neutral_recall"] or 0.0) >= TAB1_PROMOTION_GATE["min_neutral_recall"]
            )
            entry.update({
                "oof_ensemble_metrics": {k: round(float(v), 4) if v is not None else None for k, v in cm.items()},
                "per_seed_auroc": [round(float(v), 4) for v in seed_aurocs],
                "sd_between_seeds_auroc": round(float(np.std(seed_aurocs, ddof=1)), 5) if len(seed_aurocs) > 1 else None,
                "paired_bootstrap_vs_a2_e12": boot,
                "passes_cv_gate": passes,
            })
        summaries_out[cid] = entry
    jsonl_handle.flush()

    return {
        "split_seed": split_seed,
        "n_clusters": int(len(set(groups.tolist()))),
        "fold_summary": [{k: v for k, v in f.items() if k not in ("train_idx", "val_idx")} for f in active_folds],
        "configs": summaries_out,
        "se_cluster_values": se_list,
    }


def run_tab1_diagnostics(
    data_root: Path,
    out_dir: Path,
    *,
    device: str,
    jsonl_handle,
    smoke: bool = False,
) -> dict[str, Any]:
    fit_ids, fit_rows, x_all, p_all, y_all, data_meta = load_tab1_fit595_only(data_root)
    cfgs = (TAB1_CONFIGS[0], TAB1_CONFIGS[1], TAB1_CONFIGS[6]) if smoke else TAB1_CONFIGS
    seeds = (42,) if smoke else TAB1_SEEDS
    primary = _run_tab1_split(
        fit_ids, fit_rows, x_all, p_all, y_all,
        split_seed=42, configs=cfgs, seeds=seeds, device=device, jsonl_handle=jsonl_handle,
        smoke_limit_folds=1 if smoke else None, smoke_epochs=2 if smoke else None,
    )
    second_split = None
    if not smoke:
        winners = [cid for cid, info in primary["configs"].items() if cid.startswith("D-T1-") and info.get("passes_cv_gate")]
        if winners:
            win_cfgs = tuple(c for c in TAB1_CONFIGS if c["id"] in winners)
            second_split = _run_tab1_split(
                fit_ids, fit_rows, x_all, p_all, y_all,
                split_seed=777, configs=win_cfgs, seeds=TAB1_SEEDS, device=device, jsonl_handle=jsonl_handle,
                emit_prefix="split777_",
            )
    report = {
        "schema": "PoseBalanceTab1EpochDiagnostics",
        "mode": "CHẨN_ĐOÁN_CV_ONLY",
        "smoke": smoke,
        "data_meta": data_meta,
        "deployed_a2_refit_confirmation": {
            "onnx_path": "models/tab1_gait_a2_p8_v1.onnx",
            "onnx_sha256": TAB1_DEPLOYED_A2_SHA256,
            "refit_epochs": TAB1_DEPLOYED_A2_REFIT_EPOCHS,
            "source_citations": [
                "results/phase8/kaggle_output_19_12/phase8/phase8_report.json (refit_epochs=12)",
                "scripts/train_tab1_phase8_cv.py:74 (DEFAULT_EPOCHS = 12) & lines 894-896",
            ],
        },
        "selection_optimism_disclosure": "OOF CV595 (random_state=42) đã được dùng ở Phase 8 để chọn A2, nên kết quả trên chia cụm này có selection optimism. Mọi cải thiện chỉ mang nhãn KHÁM PHÁ và cần xác nhận lại trên seed chia cụm thứ hai (random_state=777) cùng dữ liệu độc lập mới.",
        "promotion_gate_preregistered": TAB1_PROMOTION_GATE,
        "power_analysis_32_clusters": compute_tab1_power_analysis(primary["se_cluster_values"]),
        "primary_cv595_seed42": primary,
        "second_cluster_split_seed777": second_split,
        "no_sd_fold_over_sd_seed_ratio": True,
        "test_749_scored": False,
    }
    _save_json(out_dir / "tab1_diag_report.json", report)
    return report


# ---------------------------------------------------------------------------
# Tab 3: NB4 10-Participant LOSO Bootstrap Audit & Phase 7d 18-Fit Diagnostics
# ---------------------------------------------------------------------------

def audit_nb4_loso_participant_bootstrap(cpu_report_path: Path = DEFAULT_NB4_CPU_REPORT) -> dict[str, Any]:
    """Document seed-mean CI95 (±0.0122°) vs real 10-participant bootstrap 95% CI for NB4 LOSO MAE."""
    out: dict[str, Any] = {
        "seed_mean_ci95_explanation": (
            "In scripts/train_tab3_cloud.py:460-468, splits/tab3_calibration_results.json reports "
            "cal_mae_deg = 9.3015 ± 0.0122° using 1.96 * std(vals, ddof=1) / sqrt(3) across the 3 random "
            "seeds (42, 123, 777) pooled over all 10 subjects — measuring seed-initialization variance ONLY, "
            "NOT between-participant or frame-level uncertainty."
        ),
        "source_nb4_calibration_json": None,
        "source_participant_bootstrap_json": None,
        "participant_bootstrap_10_subjects": {},
    }
    cal_json = REPO_ROOT / "results/2026-12-12/nb4/PoseBalance/splits/tab3_calibration_results.json"
    if cal_json.exists():
        cal = json.loads(cal_json.read_text(encoding="utf-8"))
        loso_res = (
            cal.get("sources", {})
            .get("gate_b", {})
            .get("candidates", {})
            .get("residual_mlp", {})
            .get("loso", {})
        )
        out["source_nb4_calibration_json"] = {
            "path": "results/2026-12-12/nb4/PoseBalance/splits/tab3_calibration_results.json",
            "raw_mae_deg_seed_mean_ci95": loso_res.get("raw_mae_deg"),
            "cal_mae_deg_seed_mean_ci95": loso_res.get("cal_mae_deg"),
        }
    if cpu_report_path.exists():
        rep = json.loads(cpu_report_path.read_text(encoding="utf-8"))
        out["source_participant_bootstrap_json"] = {
            "path": str(cpu_report_path.relative_to(REPO_ROOT)).replace("\\", "/") if cpu_report_path.is_relative_to(REPO_ROOT) else str(cpu_report_path),
            "bootstrap": rep.get("bootstrap"),
        }
        for alpha in ("0.00", "0.50", "1.00"):
            ov = rep["scores"][alpha]["loso"]["overall"]
            out["participant_bootstrap_10_subjects"][f"alpha_{alpha}"] = {
                "raw_mae_deg": ov["raw"]["mae_deg"],
                "cal_mae_deg": ov["cal"]["mae_deg"],
                "cal_minus_raw_mae_deg": ov["cal_minus_raw"]["mae_deg"],
            }
    return out


def _tab3_eval_clean_split(model, recs: list[dict[str, Any]], device: str, *, eval_f1: bool = False) -> dict[str, Any]:
    """Full-epoch model.eval() clean-frame weighted MSE, 3D MAE (alpha=1.0 & 0.5), and optional FT-1 F1."""
    import torch
    from scripts import train_tab3_cloud as cloud
    from src.tab3_coach.ft1_checkpoint_onnx import score_ft1_rep

    was_training = model.training
    model.eval()
    se_sum = 0.0
    ae_full_sum = 0.0
    ae_05_sum = 0.0
    n_frames = 0
    per_person: dict[str, list[float]] = {}
    y_true, y_parent, y_ft1 = [], [], []
    rep_rows = []

    with torch.no_grad():
        for rec in recs:
            win = rec["win"]
            tgt = rec["tgt"]
            lw = rec["lw"]
            raw = rec["pixel"] if ("pixel" in rec and rec["pixel"] is not None) else rec["raw"]
            gt3d = rec["gt3d"]
            # Predict residual across full recording
            deltas = []
            for i in range(0, len(win), 1024):
                xb = torch.from_numpy(win[i : i + 1024]).to(device)
                deltas.append(model(xb).detach().cpu().numpy())
            delta = np.concatenate(deltas, axis=0).astype(np.float32)

            clean_m = lw > 0
            if clean_m.any():
                w = lw[clean_m].astype(np.float64)
                d = delta[clean_m].astype(np.float64)
                t = tgt[clean_m].astype(np.float64)
                # Exact objective matching train_tab3_cloud.py: (((pred - yb)**2).mean(dim=1)*wb).sum()/wb.sum()
                se_sum += float(np.sum(np.mean((d - t) ** 2, axis=1) * w))
                n_frames += int(np.sum(w))

                # Full (alpha=1.0) & FT-1/alpha=0.50 angle MAEs
                r_c = raw[clean_m].astype(np.float64)
                g_c = gt3d[clean_m].astype(np.float64)
                p_full = np.clip(r_c + d, 0.0, 180.0)
                p_05 = np.clip(r_c + 0.5 * d, 0.0, 180.0)
                p_05[:, 8] = r_c[:, 8]
                f_abs = float(np.sum(np.abs(p_full - g_c)))
                h_abs = float(np.sum(np.abs(p_05 - g_c)))
                ae_full_sum += f_abs
                ae_05_sum += h_abs
                pid = str(rec["person_id"])
                slot = per_person.setdefault(pid, [0.0, 0.0, 0.0])
                slot[0] += f_abs
                slot[1] += h_abs
                slot[2] += float(p_full.size)

            if eval_f1:
                p_05_all = np.clip(raw + 0.5 * delta, 0.0, 180.0)
                p_05_all[:, 8] = raw[:, 8]
                ex = rec["reps"][0]["exercise_id"]
                for rep in rec["reps"]:
                    if rep["mocap_erroneous"]:
                        continue
                    lo, hi = rep["lo"], rep["hi"]
                    vm = rec["valid"][lo:hi]
                    if not vm.any():
                        continue
                    pr = raw[lo:hi][vm]
                    pa = p_05_all[lo:hi][vm]
                    yc_parent = int(cloud.evaluate_rep_correctness(ex, pa, rep["subtype"])["correct"])
                    sc = score_ft1_rep(ex, pr, pa, rep["subtype"])
                    yc_ft1 = int(sc["correct"]) if sc is not None else yc_parent
                    yt = int(rep["correctness"])
                    y_true.append(yt)
                    y_parent.append(yc_parent)
                    y_ft1.append(yc_ft1)
                    rep_rows.append({"person": str(rec["person_id"]), "ex": ex, "dst": rec["camera"], "truth": yt, "parent": yc_parent, "ft1": yc_ft1})

    if was_training:
        model.train()

    angle_cnt = max(1, n_frames * 9)
    return {
        "mse_deg2": se_sum / max(1, n_frames),
        "mae_full_deg": ae_full_sum / angle_cnt,
        "mae_alpha05_ft1_deg": ae_05_sum / angle_cnt,
        "clean_frames": int(n_frames),
        "clean_macro_f1_parent": float(f1_score(y_true, y_parent, labels=[0, 1], average="macro", zero_division=0)) if y_true else None,
        "clean_macro_f1_ft1": float(f1_score(y_true, y_ft1, labels=[0, 1], average="macro", zero_division=0)) if y_true else None,
        "per_person_mae_sums": per_person,
        "rep_rows": rep_rows,
    }


def _train_tab3_trajectory(
    fit_recs: list[dict[str, Any]],
    val_recs: list[dict[str, Any]],
    *,
    cfg: dict[str, Any],
    seed: int,
    schedule_t_max: int,
    run_epochs: int,
    device: str,
    early_stop: bool = False,
    record_f1_every_epoch: bool = False,
) -> dict[str, Any]:
    """Train ResidualMLP with exact full-epoch running MSE + RNG-isolated full-split eval."""
    import torch
    from scripts import train_tab3_cloud as cloud

    _seed_all(seed)
    x = np.concatenate([r["win"] for r in fit_recs], axis=0)
    y = np.concatenate([r["tgt"] for r in fit_recs], axis=0)
    w = np.concatenate([r["lw"] for r in fit_recs], axis=0)
    clean_ids = np.flatnonzero(w > 0)
    if not len(clean_ids):
        raise ValueError("No valid clean training frames in Tab 3 fit")

    # Pre-stage clean arrays on device? ResidualMLP input is small (~100 MB on T4), keep NumPy if CPU
    model = cloud.build_model("residual_mlp").to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR_INIT, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, schedule_t_max))

    rows: list[dict[str, Any]] = []
    best_es_mse = float("inf")
    best_es_ep = max(1, min(int(cfg.get("warmup_es", 4)), run_epochs))
    since_best = 0
    final_val_detail = None

    for ep in range(1, run_epochs + 1):
        lr_now = float(opt.param_groups[0]["lr"])
        order = np.random.permutation(clean_ids)
        model.train()
        weighted_mse_sum = 0.0
        weight_total = 0.0
        for start in range(0, len(order), TAB3_BATCH):
            ids = order[start : start + TAB3_BATCH]
            xb = torch.from_numpy(x[ids]).to(device)
            yb = torch.from_numpy(y[ids]).to(device)
            wb = torch.from_numpy(w[ids]).to(device)
            pred = model(xb)
            per_row_mse = ((pred - yb) ** 2).mean(dim=1)
            wsum = wb.sum().clamp_min(1.0)
            loss = (per_row_mse * wb).sum() / wsum
            if not bool(torch.isfinite(loss)):
                raise ValueError(f"Non-finite loss in Tab 3 {cfg['id']} seed={seed} ep={ep}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            weighted_mse_sum += float((per_row_mse.detach() * wb).sum().item())
            weight_total += float(wsum.item())
        sched.step()
        train_running_mse = weighted_mse_sum / max(1.0, weight_total)

        with preserve_rng_state():
            tr_eval = _tab3_eval_clean_split(model, fit_recs, device, eval_f1=False)
            do_f1 = record_f1_every_epoch or (ep == run_epochs and not early_stop)
            va_eval = _tab3_eval_clean_split(model, val_recs, device, eval_f1=do_f1)
        if ep == run_epochs and not early_stop:
            final_val_detail = va_eval
        rows.append({
            "epoch": ep,
            "lr": round(lr_now, 8),
            "train_running_mse_deg2": round(train_running_mse, 6),
            "train_eval_mse_deg2": round(tr_eval["mse_deg2"], 6),
            "train_mae_full_deg": round(tr_eval["mae_full_deg"], 6),
            "train_mae_alpha05_ft1_deg": round(tr_eval["mae_alpha05_ft1_deg"], 6),
            "val_eval_mse_deg2": round(va_eval["mse_deg2"], 6),
            "val_mae_full_deg": round(va_eval["mae_full_deg"], 6),
            "val_mae_alpha05_ft1_deg": round(va_eval["mae_alpha05_ft1_deg"], 6),
            "val_clean_macro_f1_parent": round(float(va_eval["clean_macro_f1_parent"]), 6) if va_eval["clean_macro_f1_parent"] is not None else None,
            "val_clean_macro_f1_ft1": round(float(va_eval["clean_macro_f1_ft1"]), 6) if va_eval["clean_macro_f1_ft1"] is not None else None,
        })
        if early_stop and ep >= int(cfg["warmup_es"]):
            if va_eval["mse_deg2"] < best_es_mse - float(cfg["min_delta"]):
                best_es_mse = va_eval["mse_deg2"]
                best_es_ep = ep
                since_best = 0
            else:
                since_best += 1
                if since_best >= int(cfg["patience"]):
                    break

    return {
        "rows": rows,
        "best_es_epoch": best_es_ep if early_stop else None,
        "stop_epoch": len(rows),
        "final_val_detail": final_val_detail,
    }


def _split_tab3_inner_es(fit_recs: list[dict[str, Any]], held_group: tuple[str, ...]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """Hold out lowest 2 sorted subject IDs inside fit_subjects for Nested-ES E* selection."""
    pids = sorted({str(r["person_id"]) for r in fit_recs}, key=lambda x: int(x))
    es_pids = pids[:2]
    es_set = set(es_pids)
    held_set = set(held_group)
    if es_set & held_set:
        raise ValueError("Inner ES subject leaked into held_group")
    sub_recs = [r for r in fit_recs if str(r["person_id"]) not in es_set]
    es_recs = [r for r in fit_recs if str(r["person_id"]) in es_set]
    if not sub_recs or not es_recs:
        raise ValueError("Empty Tab 3 inner ES split")
    return sub_recs, es_recs, es_pids


def _tab3_participant_bootstrap(
    person_sums_by_cfg: dict[str, dict[str, list[float]]],
    rep_rows_by_cfg: dict[str, list[dict[str, Any]]],
    base_id: str,
    cand_id: str,
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """10-participant paired multinomial bootstrap 95% CI comparing cand_id vs base_id."""
    people = sorted(set(person_sums_by_cfg[base_id]) & set(person_sums_by_cfg[cand_id]), key=lambda x: int(x))
    if not people:
        return {}

    def _mae_pair(weights, sums_map):
        s_full = sum(w * sums_map[p][0] for w, p in zip(weights, people))
        s_05 = sum(w * sums_map[p][1] for w, p in zip(weights, people))
        cnt = sum(w * sums_map[p][2] for w, p in zip(weights, people))
        return s_full / max(1.0, cnt), s_05 / max(1.0, cnt)

    # Pre-bucket rep confusion matrices [tn, fp, fn, tp] per person for fast F1 bootstrap
    def _cm_per_person(rows, key):
        mat = np.zeros((len(people), 4), dtype=np.float64)
        for r in rows:
            idx = people.index(r["person"])
            mat[idx, 2 * r["truth"] + r[key]] += 1.0
        return mat

    def _f1_from_cm(cm):
        tn, fp, fn, tp = cm[..., 0], cm[..., 1], cm[..., 2], cm[..., 3]
        return tn / np.maximum(1.0, 2 * tn + fp + fn) + tp / np.maximum(1.0, 2 * tp + fp + fn)

    base_cm_p = _cm_per_person(rep_rows_by_cfg[base_id], "parent")
    cand_cm_p = _cm_per_person(rep_rows_by_cfg[cand_id], "parent")
    base_cm_f = _cm_per_person(rep_rows_by_cfg[base_id], "ft1")
    cand_cm_f = _cm_per_person(rep_rows_by_cfg[cand_id], "ft1")

    ones = np.ones(len(people), dtype=np.float64)
    b_full, b_05 = _mae_pair(ones, person_sums_by_cfg[base_id])
    c_full, c_05 = _mae_pair(ones, person_sums_by_cfg[cand_id])
    b_f1p = float(_f1_from_cm(base_cm_p.sum(0)))
    c_f1p = float(_f1_from_cm(cand_cm_p.sum(0)))
    b_f1f = float(_f1_from_cm(base_cm_f.sum(0)))
    c_f1f = float(_f1_from_cm(cand_cm_f.sum(0)))

    rng = np.random.default_rng(seed)
    ws = rng.multinomial(len(people), [1.0 / len(people)] * len(people), size=n_boot).astype(np.float64)
    d_full, d_05 = [], []
    for w in ws:
        cf, c0 = _mae_pair(w, person_sums_by_cfg[cand_id])
        bf, b0 = _mae_pair(w, person_sums_by_cfg[base_id])
        d_full.append(cf - bf)
        d_05.append(c0 - b0)
    d_f1p = _f1_from_cm(ws @ cand_cm_p) - _f1_from_cm(ws @ base_cm_p)
    d_f1f = _f1_from_cm(ws @ cand_cm_f) - _f1_from_cm(ws @ base_cm_f)

    def _pack(pt_c, pt_b, diffs):
        arr = np.asarray(diffs, dtype=np.float64)
        return {
            "point_cand": round(float(pt_c), 4),
            "point_base": round(float(pt_b), 4),
            "delta": round(float(pt_c - pt_b), 4),
            "ci95": [round(float(np.percentile(arr, 2.5)), 4), round(float(np.percentile(arr, 97.5)), 4)],
        }

    return {
        "n_participants": len(people),
        "n_boot": n_boot,
        "val_mae_full_deg": _pack(c_full, b_full, d_full),
        "val_mae_alpha05_ft1_deg": _pack(c_05, b_05, d_05),
        "val_clean_macro_f1_parent": _pack(c_f1p, b_f1p, d_f1p),
        "val_clean_macro_f1_ft1": _pack(c_f1f, b_f1f, d_f1f),
    }


def run_tab3_diagnostics(
    data_dir: Path,
    cache_path: Path,
    controls_dir: Path,
    out_dir: Path,
    *,
    device: str,
    jsonl_handle,
    nb4_cpu_report: Path = DEFAULT_NB4_CPU_REPORT,
    smoke: bool = False,
) -> dict[str, Any]:
    from scripts import train_tab3_phase7d_inner as p7d

    nb4_audit = audit_nb4_loso_participant_bootstrap(nb4_cpu_report)
    with tempfile.TemporaryDirectory() as td:
        stage = Path(td)
        ns = argparse.Namespace(
            data=data_dir, cache=cache_path, controls=controls_dir,
            preflight=True, smoke_test=False,
        )
        ids, bundle, ledger = p7d.load_inputs(ns, stage)
        all_specs = list(p7d.fit_jobs(ids))
        active_specs = all_specs[:1] if smoke else all_specs
        cfgs = (TAB3_CONFIGS[0], TAB3_CONFIGS[1]) if smoke else TAB3_CONFIGS

        config_epoch_raw: dict[str, list[dict[str, Any]]] = {c["id"]: [] for c in cfgs}
        person_sums: dict[str, dict[str, list[float]]] = {c["id"]: {} for c in cfgs}
        rep_rows_map: dict[str, list[dict[str, Any]]] = {c["id"]: [] for c in cfgs}
        nested_es_stars: dict[str, list[dict[str, Any]]] = {}

        for c in cfgs:
            cid = c["id"]
            e_cap = 2 if smoke else int(c["epochs"])
            cfg_eff = {**c, "epochs": e_cap, "warmup_es": min(int(c.get("warmup_es", 4)), e_cap)}
            if c["mode"] == "nested_es":
                nested_es_stars[cid] = []
            for spec in active_specs:
                job, group, src, dst, seed, _, _ = spec
                fold_dir_id = f"{job.split('_s')[0]}"
                fit_recs, val_recs = p7d.partition(bundle, spec)
                t0 = time.perf_counter()
                if c["mode"] == "fixed":
                    res = _train_tab3_trajectory(
                        fit_recs, val_recs, cfg=cfg_eff, seed=seed,
                        schedule_t_max=e_cap, run_epochs=e_cap, device=device,
                        early_stop=False, record_f1_every_epoch=not smoke,
                    )
                    for r in res["rows"]:
                        row = {"tab": "tab3", "config_id": cid, "phase": "outer_fixed", "job": job, "fold": fold_dir_id, "src": src, "dst": dst, "seed": seed, **r}
                        config_epoch_raw[cid].append(row)
                        _append_jsonl(jsonl_handle, row)
                    detail = res["final_val_detail"]
                else:
                    sub_recs, es_recs, es_pids = _split_tab3_inner_es(fit_recs, group)
                    inner_res = _train_tab3_trajectory(
                        sub_recs, es_recs, cfg=cfg_eff, seed=seed,
                        schedule_t_max=e_cap, run_epochs=e_cap, device=device,
                        early_stop=True, record_f1_every_epoch=False,
                    )
                    e_star = int(inner_res["best_es_epoch"])
                    for r in inner_res["rows"]:
                        _append_jsonl(jsonl_handle, {
                            "tab": "tab3", "config_id": cid, "phase": "inner_es_search",
                            "job": job, "fold": fold_dir_id, "src": src, "dst": dst, "seed": seed,
                            "e_star_selected": e_star, "inner_es_subjects": es_pids, **r,
                        })
                    # Stage B: Retrain fresh Fixed model on 100% fit_recs for E* epochs
                    retrain_res = _train_tab3_trajectory(
                        fit_recs, val_recs, cfg=cfg_eff, seed=seed,
                        schedule_t_max=e_cap, run_epochs=e_star, device=device,
                        early_stop=False, record_f1_every_epoch=not smoke,
                    )
                    nested_es_stars[cid].append({
                        "job": job, "fold": fold_dir_id, "seed": seed, "e_star": e_star,
                        "inner_stop_epoch": inner_res["stop_epoch"], "inner_es_subjects": es_pids,
                    })
                    for r in retrain_res["rows"]:
                        row = {
                            "tab": "tab3", "config_id": cid, "phase": "outer_retrain_100pct",
                            "job": job, "fold": fold_dir_id, "src": src, "dst": dst, "seed": seed,
                            "e_star_selected": e_star, **r,
                        }
                        config_epoch_raw[cid].append(row)
                        _append_jsonl(jsonl_handle, row)
                    detail = retrain_res["final_val_detail"]

                if detail is not None:
                    for pid, triple in detail["per_person_mae_sums"].items():
                        slot = person_sums[cid].setdefault(pid, [0.0, 0.0, 0.0])
                        slot[0] += triple[0]
                        slot[1] += triple[1]
                        slot[2] += triple[2]
                    rep_rows_map[cid].extend(detail["rep_rows"])
                print(f"[Tab3] {cid} {job} ({e_cap}ep) {time.perf_counter()-t0:.1f}s", flush=True)
            jsonl_handle.flush()

    metrics_to_agg = (
        "train_running_mse_deg2", "train_eval_mse_deg2", "train_mae_full_deg", "train_mae_alpha05_ft1_deg",
        "val_eval_mse_deg2", "val_mae_full_deg", "val_mae_alpha05_ft1_deg",
        "val_clean_macro_f1_parent", "val_clean_macro_f1_ft1",
    )
    configs_out: dict[str, Any] = {}
    for c in cfgs:
        cid = c["id"]
        for srow in _aggregate_epoch_rows(config_epoch_raw[cid], tab="tab3", config_id=cid, fold_key="fold", metrics=metrics_to_agg):
            _append_jsonl(jsonl_handle, srow)
        ps = person_sums[cid]
        tot_cnt = max(1.0, sum(v[2] for v in ps.values()))
        rep_r = rep_rows_map[cid]
        f1_p = float(f1_score([r["truth"] for r in rep_r], [r["parent"] for r in rep_r], labels=[0, 1], average="macro", zero_division=0)) if rep_r else None
        f1_f = float(f1_score([r["truth"] for r in rep_r], [r["ft1"] for r in rep_r], labels=[0, 1], average="macro", zero_division=0)) if rep_r else None
        configs_out[cid] = {
            "spec": c,
            "nested_es_stars": nested_es_stars.get(cid),
            "e_star_median": float(np.median([x["e_star"] for x in nested_es_stars[cid]])) if cid in nested_es_stars else None,
            "final_metrics_pooled_18fits": {
                "val_mae_full_deg": round(sum(v[0] for v in ps.values()) / tot_cnt, 4),
                "val_mae_alpha05_ft1_deg": round(sum(v[1] for v in ps.values()) / tot_cnt, 4),
                "val_clean_macro_f1_parent": round(f1_p, 4) if f1_p is not None else None,
                "val_clean_macro_f1_ft1": round(f1_f, 4) if f1_f is not None else None,
            },
            "paired_10_participant_bootstrap_vs_d_t3_01": (
                _tab3_participant_bootstrap(person_sums, rep_rows_map, "D-T3-01", cid, n_boot=2000, seed=42)
                if (not smoke and cid != "D-T3-01") else None
            ),
        }
    jsonl_handle.flush()

    report = {
        "schema": "PoseBalanceTab3EpochDiagnostics",
        "mode": "CHẨN_ĐOÁN_CV_ONLY",
        "smoke": smoke,
        "phase7d_reference_pin": PHASE7D_REF_PIN,
        "nb4_loso_ci95_audit": nb4_audit,
        "configs": configs_out,
        "no_sd_fold_over_sd_seed_ratio": True,
        "full_epoch_mean_loss_only": True,
        "outer_130_views_scored": False,
    }
    _save_json(out_dir / "tab3_diag_report.json", report)
    return report


# ---------------------------------------------------------------------------
# Plotting Helper (Graceful Agg Render)
# ---------------------------------------------------------------------------

def render_diagnostic_plots(out_dir: Path) -> list[str]:
    """Render per-epoch train vs val curves from epoch_history.jsonl."""
    jsonl_path = out_dir / "epoch_history.jsonl"
    if not jsonl_path.exists():
        return []
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    # Tab 1 plot
    t1_sum = [r for r in rows if r.get("tab") == "tab1" and r.get("phase") == "outer_epoch_summary"]
    if t1_sum:
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        fig.suptitle("Tab 1 (CV595) Per-Epoch Diagnostics — Train vs Val (Mean ± SD_fold)")
        for cid, label in (("D-T1-05", "Const E=100"), ("D-T1-07", "Cosine E=30"), ("D-T1-09", "Cosine E=60"), ("D-T1-11", "Cosine E=100")):
            sub = sorted([r for r in t1_sum if r["config_id"] == cid], key=lambda x: x["epoch"])
            if not sub:
                continue
            eps = [r["epoch"] for r in sub]
            axes[0, 0].plot(eps, [r["train_eval_ce_unweighted"]["mean"] for r in sub], linestyle="--", label=f"{label} train")
            axes[0, 0].plot(eps, [r["val_nll3"]["mean"] for r in sub], label=f"{label} val")
            axes[0, 1].plot(eps, [r["train_auroc_pos_vs_rest"]["mean"] for r in sub], linestyle="--", label=f"{label} train")
            axes[0, 1].plot(eps, [r["val_auroc_pos_vs_rest"]["mean"] for r in sub], label=f"{label} val")
            axes[1, 0].plot(eps, [r["val_ece15"]["mean"] for r in sub], label=label)
            axes[1, 1].plot(eps, [r["val_macro_f1"]["mean"] for r in sub], label=label)
        for ax, title, yl in (
            (axes[0, 0], "Unweighted CE / NLL3 (Full Epoch)", "NLL3"),
            (axes[0, 1], "Positive-vs-Rest AUROC", "AUROC"),
            (axes[1, 0], "Val ECE-15", "ECE-15"),
            (axes[1, 1], "Val Macro-F1 (3-class)", "Macro-F1"),
        ):
            ax.axvline(12, color="gray", linestyle=":", label="A2 E=12 ref")
            ax.set_title(title)
            ax.set_xlabel("Epoch")
            ax.set_ylabel(yl)
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=7)
        fig.tight_layout()
        p1 = plots_dir / "tab1_epoch_curves.png"
        fig.savefig(p1, dpi=140)
        plt.close(fig)
        saved.append(str(p1))

    # Tab 3 plot
    t3_sum = [r for r in rows if r.get("tab") == "tab3" and r.get("phase") == "outer_epoch_summary"]
    if t3_sum:
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        fig.suptitle("Tab 3 (Phase 7d Inner 18-Fit) Per-Epoch Diagnostics — Full-Epoch Mean Loss")
        for cid, label in (("D-T3-01", "Cosine E=12"), ("D-T3-03", "Cosine E=30"), ("D-T3-05", "Cosine E=60")):
            sub = sorted([r for r in t3_sum if r["config_id"] == cid], key=lambda x: x["epoch"])
            if not sub:
                continue
            eps = [r["epoch"] for r in sub]
            axes[0, 0].plot(eps, [r["train_eval_mse_deg2"]["mean"] for r in sub], linestyle="--", label=f"{label} train")
            axes[0, 0].plot(eps, [r["val_eval_mse_deg2"]["mean"] for r in sub], label=f"{label} val")
            axes[0, 1].plot(eps, [r["train_mae_full_deg"]["mean"] for r in sub], linestyle="--", label=f"{label} train")
            axes[0, 1].plot(eps, [r["val_mae_full_deg"]["mean"] for r in sub], label=f"{label} val")
            axes[1, 0].plot(eps, [r["val_mae_alpha05_ft1_deg"]["mean"] for r in sub], label=label)
            if sub[0].get("val_clean_macro_f1_ft1") is not None:
                axes[1, 1].plot(eps, [r["val_clean_macro_f1_ft1"]["mean"] for r in sub], label=f"{label} FT-1")
        for ax, title, yl in (
            (axes[0, 0], "Clean-Frame Residual MSE (deg²)", "MSE (deg²)"),
            (axes[0, 1], "3D Angle MAE (α=1.0)", "MAE (deg)"),
            (axes[1, 0], "Val 3D Angle MAE (α=0.50 / FT-1)", "MAE (deg)"),
            (axes[1, 1], "Val Cross-View Clean Macro-F1 (FT-1)", "Macro-F1"),
        ):
            ax.axvline(12, color="gray", linestyle=":", label="E=12 ref")
            ax.set_title(title)
            ax.set_xlabel("Epoch")
            ax.set_ylabel(yl)
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=7)
        fig.tight_layout()
        p3 = plots_dir / "tab3_epoch_curves.png"
        fig.savefig(p3, dpi=140)
        plt.close(fig)
        saved.append(str(p3))

    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-tab1", type=Path, default=p8.PKL_ROOT)
    parser.add_argument("--data-tab3", type=Path, default=DEFAULT_TAB3_DATA)
    parser.add_argument("--cache-tab3", type=Path, default=DEFAULT_TAB3_CACHE)
    parser.add_argument("--controls-tab3", type=Path, default=DEFAULT_TAB3_CONTROLS)
    parser.add_argument("--nb4-cpu-report", type=Path, default=DEFAULT_NB4_CPU_REPORT)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "results/diagnostics_cv/stage1")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--smoke-cpu", action="store_true")
    parser.add_argument("--nb4-loso-ci-only", action="store_true")
    parser.add_argument("--tab1", action="store_true")
    parser.add_argument("--tab3", action="store_true")
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()

    guards_pre = verify_freeze_guards()
    args.out.mkdir(parents=True, exist_ok=True)

    if args.nb4_loso_ci_only:
        res = audit_nb4_loso_participant_bootstrap(args.nb4_cpu_report)
        _save_json(args.out / "nb4_loso_ci_audit.json", res)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return

    if args.preflight:
        fit_ids, _, _ = _assert_zero_test_overlap(p8.SPLIT_PATH, p8.SEQUENCE_SPLIT_PATH)
        out = {
            "status": "PREFLIGHT_OK",
            "freeze_guards": guards_pre,
            "tab1_fit_count": len(fit_ids),
            "tab1_power_reference": compute_tab1_power_analysis([]),
            "nb4_loso_ci_audit": audit_nb4_loso_participant_bootstrap(args.nb4_cpu_report),
            "test_749_scored": False,
            "holdout_97_scored": False,
            "tab3_outer_scored": False,
        }
        _save_json(args.out / "preflight.json", out)
        print("PREFLIGHT_OK:", args.out / "preflight.json", flush=True)
        return

    import torch
    if args.smoke_cpu:
        device = "cpu"
    elif args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    run_t1 = args.all or args.tab1 or args.smoke_cpu
    run_t3 = args.all or args.tab3 or args.smoke_cpu
    if not (run_t1 or run_t3):
        raise ValueError("Specify --preflight, --smoke-cpu, --nb4-loso-ci-only, --tab1, --tab3, or --all")

    t_start = time.monotonic()
    jsonl_path = args.out / "epoch_history.jsonl"
    summary: dict[str, Any] = {"device": device, "smoke": bool(args.smoke_cpu), "guards_pre": guards_pre}
    with jsonl_path.open("w", encoding="utf-8") as jh:
        if run_t1:
            summary["tab1"] = run_tab1_diagnostics(args.data_tab1, args.out, device=device, jsonl_handle=jh, smoke=bool(args.smoke_cpu))
        if run_t3:
            summary["tab3"] = run_tab3_diagnostics(
                args.data_tab3, args.cache_tab3, args.controls_tab3, args.out,
                device=device, jsonl_handle=jh, nb4_cpu_report=args.nb4_cpu_report, smoke=bool(args.smoke_cpu),
            )
    plots = render_diagnostic_plots(args.out)
    guards_post = verify_freeze_guards()
    meta = {
        "schema": "PoseBalanceStage1DiagnosticManifest",
        "elapsed_seconds": round(time.monotonic() - t_start, 2),
        "device": device,
        "smoke": bool(args.smoke_cpu),
        "plots": plots,
        "epoch_history_jsonl": str(jsonl_path),
        "guards_pre": guards_pre,
        "guards_post": guards_post,
        "test_749_scored": False,
        "holdout_97_scored": False,
        "tab3_outer_scored": False,
    }
    _save_json(args.out / "stage1_manifest.json", meta)
    print(f"STAGE1_DONE device={device} smoke={args.smoke_cpu} elapsed={meta['elapsed_seconds']}s plots={len(plots)}", flush=True)


if __name__ == "__main__":
    main()
