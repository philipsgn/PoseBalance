"""Phase 8 Tab 1 (Scoliosis1K-Pose) 5-fold StratifiedGroupKFold training, preregistered ablation, and calibration.

Protocol (strictly locked before GPU execution):
  1. Audit folds on 744 TRAIN_SET. Select on separately clustered 595 FIT
     sequences so the 149 calibration sequences never influence model selection.
     Both use 5-fold StratifiedGroupKFold over hypothetical clusters.
  2. Run all 6 preregistered one-variable-at-a-time ablations (including binary
     Positive-vs-Rest BCE vs 3-class CE head) and record EVERY configuration in
     `experiment_ledger.json`.
  3. Select the single CV winner on 5-fold OOF Positive-vs-Rest AUROC (zero look
     at 749 TEST_SET).
  4. Refit ONLY the CV winner on 595 FIT_SET (3 seeds), calibrate Temperature T and
     high-specificity threshold on 149 VALIDATION_SET, then evaluate strictly ONCE
     on 749 TEST_SET (guarded by `test_scored.lock`, disclosing prior diagnostic use).
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import importlib.util
import inspect
import json
import os
import tempfile
import pickle
import random
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import sklearn
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, log_loss, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _ensure_lightweight_gait_imports() -> None:
    """Allow importing gait_preprocessor in minimal Kaggle bundles lacking mediapipe."""
    if (REPO_ROOT / "src/core_vision").is_dir():
        return
    for pkg_name, pkg_path in (
        ("src", REPO_ROOT / "src"),
        ("src.tab1_gait", REPO_ROOT / "src/tab1_gait"),
        ("scripts", REPO_ROOT / "scripts"),
    ):
        if pkg_name not in sys.modules:
            mod = types.ModuleType(pkg_name)
            mod.__path__ = [str(pkg_path)]
            sys.modules[pkg_name] = mod


_ensure_lightweight_gait_imports()

from scripts.audit_tab1_research import hypothetical_groups, signature  # noqa: E402
from scripts.train_tab1_cloud import (  # noqa: E402
    CLASSES,
    PKL_ROOT,
    SEQUENCE_SPLIT_PATH,
    SPLIT_PATH,
    index_scoliosis1k_pkls,
)
from src.tab1_gait.gait_preprocessor import (  # noqa: E402
    apply_ablation1_perturbation,
    pose_frames_to_array,
    preprocess_gait_sequence,
)

PHASE8_SEEDS = (42, 43, 777)
DEFAULT_EPOCHS = 12
DEFAULT_BATCH = 32
DEFAULT_LR = 1e-3
DEFAULT_WD = 1e-4
COCO17_LR_SWAP_PAIRS = (
    (1, 2),
    (3, 4),
    (5, 6),
    (7, 8),
    (9, 10),
    (11, 12),
    (13, 14),
    (15, 16),
)
HYPOTHETICAL_PREVALENCES = (
    ("2% (giả định)", 0.02),
    ("3% (giả định)", 0.03),
    ("5% (giả định)", 0.05),
    ("10% (giả định)", 0.10),
)


def _save_json(path: Path, payload: Any, *, exclusive: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8") as tmp:
            tmp_path = Path(tmp.name)
            json.dump(payload, tmp, indent=2, ensure_ascii=False, allow_nan=False)
        if exclusive:
            os.link(tmp_path, path)
        else:
            os.replace(tmp_path, path)
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def mirror_pose_sequence(sequence: np.ndarray) -> np.ndarray:
    """Reflect X coordinates horizontally and swap COCO-17 left/right landmarks."""
    arr = pose_frames_to_array(sequence).copy()
    if not len(arr):
        return arr
    arr[..., 0] = -arr[..., 0]
    for left_idx, right_idx in COCO17_LR_SWAP_PAIRS:
        left_copy = arr[:, left_idx, :].copy()
        arr[:, left_idx, :] = arr[:, right_idx, :]
        arr[:, right_idx, :] = left_copy
    return arr.astype(np.float32)


def temporal_crop_and_jitter(
    sequence: np.ndarray,
    *,
    noise_std: float = 0.02,
    min_crop: float = 0.80,
    seed: int = 42,
) -> np.ndarray:
    """Take a contiguous temporal slice and apply mild torso-scaled keypoint perturbation."""
    rng = np.random.default_rng(seed)
    arr = pose_frames_to_array(sequence)
    if len(arr) > 4 and min_crop < 1.0:
        crop_len = max(4, int(round(len(arr) * float(rng.uniform(min_crop, 1.0)))))
        start = int(rng.integers(0, max(1, len(arr) - crop_len + 1)))
        arr = arr[start : start + crop_len]
    return apply_ablation1_perturbation(
        arr,
        noise_std=noise_std,
        joint_dropout=0.05,
        frame_dropout=0.05,
        domain_shift_scale=0.0,
        seed=int(seed) + 17,
    )


def _tensorize_augmented(
    rows: list[tuple[np.ndarray, int]],
    *,
    mirror_prob: float = 0.0,
    jitter_crop: bool = False,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    xs, ps, ys = [], [], []
    for idx, (arr, label) in enumerate(rows):
        seq = arr
        if mirror_prob > 0.0 and float(rng.random()) < mirror_prob:
            seq = mirror_pose_sequence(seq)
        if jitter_crop:
            seq = temporal_crop_and_jitter(seq, seed=int(seed) * 1009 + idx)
        sk, pav = preprocess_gait_sequence(seq)
        xs.append(sk)
        ps.append([pav[k] for k in ("shd_norm", "phd_norm", "trunk_tilt_deg")])
        ys.append(int(label))
    return np.asarray(xs, np.float32), np.asarray(ps, np.float32), np.asarray(ys, np.int64)


def load_verified_splits(
    split_path: Path = SPLIT_PATH,
    seq_val_path: Path = SEQUENCE_SPLIT_PATH,
    data_root: Path = PKL_ROOT,
) -> dict[str, Any]:
    """Load Scoliosis1K_118 + 595/149/749 manifests and assert zero sequence overlap."""
    split_raw = _load_json(split_path)
    seq_raw = _load_json(seq_val_path)
    train_ids = [str(x) for x in split_raw["TRAIN_SET"]]
    test_ids = [str(x) for x in split_raw["TEST_SET"]]
    fit_ids = [str(x) for x in seq_raw["FIT_SET"]]
    val_ids = [str(x) for x in seq_raw["VALIDATION_SET"]]
    seq_test_ids = [str(x) for x in seq_raw["TEST_SET"]]

    _require(len(train_ids) == 744 and len(test_ids) == 749, "Expected 744/749 official counts")
    _require(len(fit_ids) == 595 and len(val_ids) == 149, "Expected 595/149 sequence val counts")
    for ids in (train_ids, test_ids, fit_ids, val_ids):
        _require(len(ids) == len(set(ids)), "Duplicate sequence ID in split")
    _require(test_ids == seq_test_ids, "TEST_SET mismatch between split manifests")
    _require(not (set(fit_ids) & set(val_ids)), "Overlap between FIT_SET and VALIDATION_SET")
    _require(set(fit_ids) | set(val_ids) == set(train_ids), "FIT_SET + VALIDATION_SET != TRAIN_SET")
    _require(not (set(train_ids) & set(test_ids)), "Overlap between TRAIN_SET and TEST_SET")

    lookup = index_scoliosis1k_pkls(data_root)
    missing = [sid for sid in (train_ids + test_ids) if sid not in lookup]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} sequences under {data_root} (first={missing[:5]})")

    def _read_seq(sid: str) -> tuple[np.ndarray, int]:
        fpath, lbl = lookup[sid]
        with open(fpath, "rb") as handle:
            arr = pickle.load(handle)
        return np.asarray(arr, dtype=np.float32), CLASSES.index(lbl)

    train_rows = [_read_seq(sid) for sid in train_ids]
    test_rows = [_read_seq(sid) for sid in test_ids]
    id_to_idx = {sid: i for i, sid in enumerate(train_ids)}
    fit_idx = [id_to_idx[sid] for sid in fit_ids]
    val_idx = [id_to_idx[sid] for sid in val_ids]

    return {
        "split_sha256": sha256(split_path.read_bytes()).hexdigest(),
        "seq_val_sha256": sha256(seq_val_path.read_bytes()).hexdigest(),
        "train_ids": train_ids,
        "test_ids": test_ids,
        "fit_ids": fit_ids,
        "val_ids": val_ids,
        "fit_indices": fit_idx,
        "val_indices": val_idx,
        "train_rows": train_rows,
        "test_rows": test_rows,
    }


def build_stratified_group_folds(
    train_ids: list[str],
    train_rows: list[tuple[np.ndarray, int]],
    *,
    n_splits: int = 5,
    random_state: int = 42,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Compute deterministic bone-ratio clusters and 5 StratifiedGroupKFold splits with class counts."""
    y_train = np.asarray([lbl for _, lbl in train_rows], dtype=np.int64)
    sigs = [signature(arr) for arr, _ in train_rows]
    groups = hypothetical_groups(sigs)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    folds: list[dict[str, Any]] = []
    seen_val: list[int] = []
    for fold_id, (tr_idx, va_idx) in enumerate(sgkf.split(train_ids, y_train, groups)):
        _require(not (set(groups[tr_idx]) & set(groups[va_idx])), f"Group leak in fold {fold_id}")
        tr_counts = {c: int(np.sum(y_train[tr_idx] == i)) for i, c in enumerate(CLASSES)}
        va_counts = {c: int(np.sum(y_train[va_idx] == i)) for i, c in enumerate(CLASSES)}
        _require(all(v > 0 for v in tr_counts.values()), f"Fold {fold_id} missing class in fit: {tr_counts}")
        seen_val.extend(va_idx.tolist())
        folds.append({
            "fold": fold_id,
            "train_idx": tr_idx.tolist(),
            "val_idx": va_idx.tolist(),
            "train_n": int(len(tr_idx)),
            "val_n": int(len(va_idx)),
            "group_overlap": 0,
            "train_groups": int(len(set(groups[tr_idx]))),
            "val_groups": int(len(set(groups[va_idx]))),
            "train_class_counts": tr_counts,
            "val_class_counts": va_counts,
        })
    _require(sorted(seen_val) == list(range(len(train_ids))), "5-fold OOF does not partition all 744 sequences")
    return groups, folds


def print_fold_class_summary(folds: list[dict[str, Any]]) -> None:
    print(f"5-Fold StratifiedGroupKFold class distribution (total={sum(f['val_n'] for f in folds)}):")
    for f in folds:
        tc, vc = f["train_class_counts"], f["val_class_counts"]
        print(
            f"  Fold {f['fold']}: train(n={f['train_n']}, grp={f['train_groups']}) "
            f"[neg={tc['negative']}, neu={tc['neutral']}, pos={tc['positive']}] | "
            f"val(n={f['val_n']}, grp={f['val_groups']}) "
            f"[neg={vc['negative']}, neu={vc['neutral']}, pos={vc['positive']}]"
        )


def build_phase8_model(head_mode: str = "3class"):
    """Build ST-GCN-lite with preregistered 3-class or binary Positive-vs-Rest output head."""
    import torch
    from torch import nn

    if head_mode not in ("3class", "binary"):
        raise ValueError(f"Unsupported head_mode: {head_mode}")

    edges = (
        (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6), (5, 6), (5, 7), (7, 9),
        (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    )
    adj = torch.eye(17)
    for u, v in edges:
        adj[u, v] = adj[v, u] = 1.0
    adj = adj / adj.sum(dim=0, keepdim=True)

    class GraphTemporal(nn.Module):
        def __init__(self, cin: int, cout: int):
            super().__init__()
            self.register_buffer("adjacency", adj.clone())
            self.value = nn.Conv2d(cin, cout, 1)
            self.temporal = nn.Sequential(
                nn.BatchNorm2d(cout),
                nn.ReLU(),
                nn.Conv2d(cout, cout, (5, 1), stride=(2, 1), padding=(2, 0)),
                nn.BatchNorm2d(cout),
                nn.ReLU(),
            )

        def forward(self, x):
            return self.temporal(torch.matmul(self.value(x), self.adjacency))

    class Phase8GaitNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.head_mode = head_mode
            self.features = nn.Sequential(GraphTemporal(3, 32), GraphTemporal(32, 48))
            self.pools = nn.ModuleList([nn.AdaptiveAvgPool2d((t, 17)) for t in (1, 2, 5)])
            self.pose_head = nn.Sequential(nn.Linear(48 * 8 * 17, 64), nn.ReLU(), nn.Dropout(0.2))
            self.pav_branch = nn.Sequential(nn.Linear(3, 16), nn.ReLU())
            self.head = nn.Linear(80, 1 if head_mode == "binary" else 3)

        def forward(self, x, p):
            z = self.features(x)
            z = self.pose_head(torch.cat([pool(z).flatten(1) for pool in self.pools], dim=1))
            p_scaled = p / p.new_tensor([1.0, 1.0, 90.0])
            return self.head(torch.cat([z, self.pav_branch(p_scaled)], dim=1))

    return Phase8GaitNet()


def logits_to_probs(logits: np.ndarray, head_mode: str, temperature: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Convert raw logits (N, 3) or (N, 1) into (full_probs_or_2col, positive_prob)."""
    t = max(1e-4, float(temperature))
    arr = np.asarray(logits, dtype=np.float64)
    if head_mode == "binary":
        z = np.clip(arr.reshape(-1) / t, -40.0, 40.0)
        p_pos = 1.0 / (1.0 + np.exp(-z))
        probs = np.column_stack((1.0 - p_pos, p_pos))
        return probs, p_pos
    scaled = arr / t
    scaled = scaled - np.max(scaled, axis=1, keepdims=True)
    ex = np.exp(scaled)
    probs = ex / np.maximum(np.sum(ex, axis=1, keepdims=True), 1e-12)
    return probs, probs[:, 2]


def _sensitivity_at_spec(y_pos_bin: np.ndarray, pos_scores: np.ndarray, min_spec: float) -> dict[str, Any]:
    fpr, tpr, thresholds = roc_curve(y_pos_bin, pos_scores)
    spec = 1.0 - fpr
    valid = np.where(spec >= min_spec)[0]
    if not len(valid):
        return {"target_spec": min_spec, "achieved_spec": None, "sensitivity": None, "threshold": None}
    best_i = int(valid[np.argmax(tpr[valid])])
    thr = float(thresholds[best_i])
    if not np.isfinite(thr):
        thr = float(np.nextafter(float(np.max(pos_scores)), np.inf))
    preds = pos_scores >= thr
    tp = int(np.sum(preds & (y_pos_bin == 1)))
    fp = int(np.sum(preds & (y_pos_bin == 0)))
    fn = int(np.sum((~preds) & (y_pos_bin == 1)))
    tn = int(np.sum((~preds) & (y_pos_bin == 0)))
    return {
        "target_spec": min_spec,
        "achieved_spec": round(float(tn / max(1, tn + fp)), 4),
        "sensitivity": round(float(tp / max(1, tp + fn)), 4),
        "threshold": thr,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def _ppv_at_prevalence(sens: float, spec: float, prev: float) -> float:
    num = sens * prev
    den = num + (1.0 - spec) * (1.0 - prev)
    return round(float(num / den), 4) if den > 0.0 else 0.0


def evaluate_predictions(logits: np.ndarray, y_true: np.ndarray, *, head_mode: str, temperature: float = 1.0, val_threshold: float | None = None) -> dict[str, Any]:
    """Compute Positive-vs-Rest metrics, hypothetical PPVs, calibration NLL/ECE-15, and 3-class diagnostics."""
    y = np.asarray(y_true, dtype=np.int64)
    y_pos = (y == 2).astype(np.int64)
    probs, pos_scores = logits_to_probs(logits, head_mode=head_mode, temperature=temperature)
    pos_auroc = float(roc_auc_score(y_pos, pos_scores))
    op80 = _sensitivity_at_spec(y_pos, pos_scores, 0.80)
    op90 = _sensitivity_at_spec(y_pos, pos_scores, 0.90)

    if head_mode == "binary":
        nll = float(log_loss(y_pos, probs, labels=[0, 1]))
        brier = float(brier_score_loss(y_pos, pos_scores))
        confs = np.maximum(pos_scores, 1.0 - pos_scores)
        preds = (pos_scores >= 0.5).astype(np.int64)
        accs = (preds == y_pos).astype(np.float64)
        macro_f1 = None
        neutral_ovr_auroc = None
        auroc_macro_ovr = None
    else:
        nll = float(log_loss(y, probs, labels=[0, 1, 2]))
        brier = float(np.mean(np.sum((probs - np.eye(3)[y]) ** 2, axis=1)))
        confs = np.max(probs, axis=1)
        preds = np.argmax(probs, axis=1)
        accs = (preds == y).astype(np.float64)
        macro_f1 = float(f1_score(y, preds, labels=[0, 1, 2], average="macro", zero_division=0))
        neutral_ovr_auroc = float(roc_auc_score((y == 1).astype(np.int64), probs[:, 1]))
        auroc_macro_ovr = float(roc_auc_score(y, probs, multi_class="ovr", average="macro"))

    edges = np.linspace(0.0, 1.0, 16)
    ece15 = 0.0
    for b in range(15):
        m = (confs >= edges[b]) & (confs <= edges[b + 1] if b == 14 else confs < edges[b + 1])
        if m.any():
            ece15 += (float(m.sum()) / len(y)) * abs(float(accs[m].mean()) - float(confs[m].mean()))

    val_locked = None
    hyp_ppv = []
    if val_threshold is not None:
        v_pred = pos_scores >= float(val_threshold)
        tp = int(np.sum(v_pred & (y_pos == 1)))
        fp = int(np.sum(v_pred & (y_pos == 0)))
        fn = int(np.sum((~v_pred) & (y_pos == 1)))
        tn = int(np.sum((~v_pred) & (y_pos == 0)))
        sens = float(tp / max(1, tp + fn))
        spec = float(tn / max(1, tn + fp))
        val_locked = {
            "threshold": float(val_threshold),
            "sensitivity": round(sens, 4),
            "specificity": round(spec, 4),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        }
        for plabel, pval in HYPOTHETICAL_PREVALENCES:
            hyp_ppv.append({
                "prevalence_label": plabel,
                "prevalence": pval,
                "ppv_at_val_threshold": _ppv_at_prevalence(sens, spec, pval),
            })

    return {
        "head_mode": head_mode,
        "temperature": round(float(temperature), 6),
        "auroc_positive_vs_rest": round(pos_auroc, 4),
        "sens_at_spec80": op80,
        "sens_at_spec90": op90,
        "neutral_ovr_auroc": round(neutral_ovr_auroc, 4) if neutral_ovr_auroc is not None else "N/A_binary_head",
        "auroc_macro_ovr": round(auroc_macro_ovr, 4) if auroc_macro_ovr is not None else None,
        "macro_f1": round(macro_f1, 4) if macro_f1 is not None else None,
        "binary_nll": float(log_loss(y_pos, pos_scores, labels=[0, 1])),
        "binary_macro_f1": float(f1_score(y_pos, pos_scores >= 0.5, labels=[0, 1], average="macro", zero_division=0)),
        "nll": round(nll, 4),
        "brier": round(brier, 4),
        "ece_15": round(float(ece15), 4),
        "val_locked_operating_point": val_locked,
        "hypothetical_prevalence_ppv_real_unverified": hyp_ppv,
    }


def fit_temperature_val(val_logits: np.ndarray, val_y: np.ndarray, *, head_mode: str) -> float:
    """Grid + local search scalar Temperature T > 0 strictly on VALIDATION_SET logits."""
    grid = np.concatenate((np.linspace(0.25, 2.0, 176), np.linspace(2.05, 5.0, 60)))
    best_t, best_nll = 1.0, float("inf")
    y_bin = (np.asarray(val_y, dtype=np.int64) == 2).astype(np.int64)
    for t in grid:
        _, pos = logits_to_probs(val_logits, head_mode=head_mode, temperature=float(t))
        nll = float(log_loss(y_bin, pos, labels=[0, 1]))
        if nll < best_nll:
            best_nll, best_t = nll, float(t)
    return round(best_t, 6)


def train_one_run(
    spec: dict[str, Any],
    train_rows: list[tuple[np.ndarray, int]],
    val_rows: list[tuple[np.ndarray, int]] | None,
    *,
    seed: int,
    epochs: int,
    batch_size: int,
    device: str,
    probe_steps: int | None = None,
) -> dict[str, Any]:
    """Train a single (config, fold/refit, seed) run with deterministic seeding."""
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    head_mode = spec["head_mode"]
    loss_mode = spec["loss_mode"]
    mirror_prob = 0.5 if spec["mirror_swap"] else 0.0
    jitter_crop = bool(spec["jitter_crop"])

    y_tr_raw = np.asarray([lbl for _, lbl in train_rows], dtype=np.int64)
    counts = np.maximum(np.bincount(y_tr_raw, minlength=3), 1).astype(np.float64)
    priors = counts / counts.sum()
    class_weights = counts.sum() / (3.0 * counts)
    pos_count = float(np.sum(y_tr_raw == 2))
    neg_neu_count = float(len(y_tr_raw) - pos_count)

    model = build_phase8_model(head_mode=head_mode).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=DEFAULT_LR, weight_decay=DEFAULT_WD)
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))
        autocast_ctx = lambda: torch.amp.autocast("cuda", enabled=(device == "cuda"))  # noqa: E731
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=(device == "cuda"))
        autocast_ctx = lambda: torch.cuda.amp.autocast(enabled=(device == "cuda"))  # noqa: E731

    if head_mode == "binary":
        pos_w = torch.tensor([neg_neu_count / max(1.0, pos_count)], dtype=torch.float32, device=device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    elif loss_mode == "weighted_ce":
        criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32, device=device))
    else:
        criterion = nn.CrossEntropyLoss()
    logit_adj_offset = torch.tensor(np.log(np.maximum(priors, 1e-6)), dtype=torch.float32, device=device)

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    steps_taken = 0

    for epoch in range(epochs):
        tx, tp, ty = _tensorize_augmented(
            train_rows,
            mirror_prob=mirror_prob,
            jitter_crop=jitter_crop,
            seed=seed * 10000 + epoch * 131,
        )
        ds = TensorDataset(torch.from_numpy(tx), torch.from_numpy(tp), torch.from_numpy(ty))
        if loss_mode == "balanced_sampler" and head_mode == "3class":
            sample_w = (1.0 / counts[ty]).astype(np.float64)
            sampler = WeightedRandomSampler(torch.from_numpy(sample_w), num_samples=len(ty), replacement=True)
            loader = DataLoader(ds, batch_size=batch_size, sampler=sampler, drop_last=False)
        else:
            loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)

        model.train()
        for bx, bp, by in loader:
            bx, bp, by = bx.to(device), bp.to(device), by.to(device)
            opt.zero_grad(set_to_none=True)
            with autocast_ctx():
                logits = model(bx, bp)
                if head_mode == "binary":
                    target = (by == 2).float().unsqueeze(1)
                    loss = criterion(logits, target)
                elif loss_mode == "logit_adjustment":
                    loss = criterion(logits + logit_adj_offset, by)
                else:
                    loss = criterion(logits, by)
            _require(bool(torch.isfinite(loss)), f"Non-finite loss for {spec['id']}, seed {seed}, epoch {epoch + 1}")
            scale = scaler.get_scale() if probe_steps is not None else None
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            if scale is not None:
                _require(scaler.get_scale() >= scale, f"AMP skipped probe step for {spec['id']}")
            steps_taken += 1
            if probe_steps is not None and steps_taken >= probe_steps:
                peak_mib = float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if device == "cuda" else 0.0
                return {"probe_steps": steps_taken, "loss": float(loss.detach().item()), "peak_vram_mib": round(peak_mib, 2)}

    result = {"state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
              "epochs_trained": epochs}
    if val_rows is not None:
        vx, vp, vy = _tensorize_augmented(val_rows)
        result["val_logits"] = predict_logits(model, vx, vp, device)
        result["val_y"] = vy
    return result


def predict_logits(model, skeleton, pav, device):
    import torch

    model.to(device).eval()
    with torch.inference_mode():
        logits = np.concatenate([
            model(torch.from_numpy(skeleton[i:i + 64]).to(device),
                  torch.from_numpy(pav[i:i + 64]).to(device)).cpu().numpy()
            for i in range(0, len(skeleton), 64)
        ])
    model.cpu()
    _require(bool(np.isfinite(logits).all()), "Non-finite logits")
    return logits


def _build_ablation_specs() -> list[dict[str, Any]]:
    """Preregistered one-variable-at-a-time ablations (binary vs 3-class + prior shift + hypotheses)."""
    return [
        {"id": "A0_baseline_3class_wce", "stage": "1_head_and_prior", "head_mode": "3class", "loss_mode": "weighted_ce", "mirror_swap": False, "jitter_crop": False, "note": "Baseline ST-GCN-lite 3-class Weighted CE"},
        {"id": "A1_binary_pos_vs_rest_bce", "stage": "1_head_and_prior", "head_mode": "binary", "loss_mode": "bce_pos_weight", "mirror_swap": False, "jitter_crop": False, "note": "Preregistered ablation: binary Positive-vs-Rest head"},
        {"id": "A2_3class_balanced_sampler", "stage": "1_head_and_prior", "head_mode": "3class", "loss_mode": "balanced_sampler", "mirror_swap": False, "jitter_crop": False, "note": "Prior shift: Balanced Batch Sampler"},
        {"id": "A3_3class_logit_adj", "stage": "1_head_and_prior", "head_mode": "3class", "loss_mode": "logit_adjustment", "mirror_swap": False, "jitter_crop": False, "note": "Prior shift: Logit Adjustment (tau=1.0)"},
        {"id": "A4_mirror_swap", "stage": "2_mirror_hypothesis", "head_mode": None, "loss_mode": None, "mirror_swap": True, "jitter_crop": False, "note": "Gia thuyet can kiem chung: left-right mirror + COCO-17 joint swap"},
        {"id": "A5_jitter_crop", "stage": "3_regularization", "head_mode": None, "loss_mode": None, "mirror_swap": None, "jitter_crop": True, "note": "Keypoint jitter + temporal crop (one variable over Stage 2 winner)"},
    ]


def _pick_winner_id(ledger_entries: list[dict[str, Any]]) -> str:
    return sorted(
        ledger_entries,
        key=lambda e: (
            -float(e["cv_oof_ensemble"]["auroc_positive_vs_rest"]),
            -float((e["cv_oof_ensemble"]["sens_at_spec90"].get("sensitivity") or 0.0)),
            float(e["cv_oof_ensemble"].get("binary_nll", e["cv_oof_ensemble"]["nll"])),
        ),
    )[0]["config_id"]


def _evaluate_config_cv(
    spec: dict[str, Any],
    splits: dict[str, Any],
    folds: list[dict[str, Any]],
    *,
    seeds: tuple[int, ...],
    epochs: int,
    batch_size: int,
    device: str,
    ckpt_root: Path,
    resume: bool,
) -> dict[str, Any]:
    cfg_id = spec["id"]
    head_mode = spec["head_mode"]
    out_dim = 1 if head_mode == "binary" else 3
    n_train = len(splits["train_rows"])
    oof_logits_by_seed = {s: np.zeros((n_train, out_dim), dtype=np.float64) for s in seeds}
    y_train = np.asarray([lbl for _, lbl in splits["train_rows"]], dtype=np.int64)

    for fold in folds:
        tr_rows = [splits["train_rows"][i] for i in fold["train_idx"]]
        va_rows = [splits["train_rows"][i] for i in fold["val_idx"]]
        for s in seeds:
            ckpt_file = ckpt_root / cfg_id / f"fold{fold['fold']}_seed{s}.json"
            if resume and ckpt_file.is_file():
                cached = _load_json(ckpt_file)
                oof_logits_by_seed[s][fold["val_idx"]] = np.asarray(cached["val_logits"], dtype=np.float64)
                continue
            res = train_one_run(spec, tr_rows, va_rows, seed=s + fold["fold"] * 1000, epochs=epochs, batch_size=batch_size, device=device)
            oof_logits_by_seed[s][fold["val_idx"]] = res["val_logits"]
            _save_json(ckpt_file, {"config_id": cfg_id, "fold": fold["fold"], "seed": s, "val_logits": res["val_logits"].tolist()})

    per_seed_eval = {str(s): evaluate_predictions(oof_logits_by_seed[s], y_train, head_mode=head_mode, temperature=1.0) for s in seeds}
    ens_logits = np.mean([oof_logits_by_seed[s] for s in seeds], axis=0)
    ens_eval = evaluate_predictions(ens_logits, y_train, head_mode=head_mode, temperature=1.0)
    ens_eval = evaluate_predictions(ens_logits, y_train, head_mode=head_mode, temperature=1.0,
                                    val_threshold=ens_eval["sens_at_spec90"]["threshold"])
    ens_eval["operating_point_scope"] = "Descriptive threshold fitted and evaluated on OOF scores"
    binary_f1s = [ev["binary_macro_f1"] for ev in per_seed_eval.values()]
    f1s = [per_seed_eval[str(s)]["macro_f1"] for s in seeds if per_seed_eval[str(s)]["macro_f1"] is not None]
    seed_aucs = [per_seed_eval[str(s)]["auroc_positive_vs_rest"] for s in seeds]
    return {
        "config_id": cfg_id,
        "spec": spec,
        "cv_oof_ensemble": ens_eval,
        "cv_per_seed_auroc_pos": {str(s): per_seed_eval[str(s)]["auroc_positive_vs_rest"] for s in seeds},
        "cv_seed_auroc_mean_sd": f"{np.mean(seed_aucs):.4f} +/- {np.std(seed_aucs, ddof=1):.4f}" if len(seed_aucs) >= 2 else f"{seed_aucs[0]:.4f}",
        "cv_seed_macro_f1_mean_sd": f"{np.mean(f1s):.4f} +/- {np.std(f1s, ddof=1):.4f}" if len(f1s) >= 2 else None,
        "cv_seed_binary_macro_f1_mean_sd": [float(np.mean(binary_f1s)), float(np.std(binary_f1s, ddof=1))],
        "val_149_locked_operating_point": None,
        "per_seed": per_seed_eval,
    }


def export_ensemble_onnx(models: list[Any], head_mode: str, out_path: Path) -> dict[str, Any]:
    """Export 3-seed logit-averaged PyTorch ensemble to ONNX opset 17 and verify ORT parity."""
    import onnxruntime as ort
    import torch
    from torch import nn

    class LogitEnsemble(nn.Module):
        def __init__(self, members):
            super().__init__()
            self.members = nn.ModuleList(members)

        def forward(self, skeleton, pav):
            return sum(m(skeleton, pav) for m in self.members) / float(len(self.members))

    ens = LogitEnsemble([m.cpu().eval() for m in models]).eval()
    sample_x = torch.randn(2, 3, 120, 17, dtype=torch.float32)
    sample_p = torch.tensor([[0.02, 0.01, 2.0], [0.05, 0.03, 5.0]], dtype=torch.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    export_options = {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}
    torch.onnx.export(
        ens,
        (sample_x, sample_p),
        str(out_path),
        opset_version=17,
        input_names=["skeleton", "pav"],
        output_names=["logits"],
        dynamic_axes={"skeleton": {0: "batch"}, "pav": {0: "batch"}, "logits": {0: "batch"}},
        **export_options,
    )
    ens.eval()
    with torch.no_grad():
        pt_out = ens(sample_x, sample_p).numpy()
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {"skeleton": sample_x.numpy(), "pav": sample_p.numpy()})[0]
    max_diff = float(np.max(np.abs(pt_out - ort_out)))
    _require(max_diff < 1e-4, f"ONNX opset 17 parity failed: max_diff={max_diff}")
    return {
        "onnx_path": str(out_path),
        "onnx_sha256": sha256(out_path.read_bytes()).hexdigest(),
        "head_mode": head_mode,
        "opset": 17,
        "max_abs_diff": max_diff,
    }


def evaluate_predictions_from_operating_point(point):
    return {**point, "hypothetical_prevalence_ppv_real_unverified": [
        {"prevalence_label": label, "prevalence": prevalence,
         "ppv_at_val_threshold": _ppv_at_prevalence(point["sensitivity"], point["achieved_spec"], prevalence)}
        for label, prevalence in HYPOTHETICAL_PREVALENCES
    ]}


def infer_test_batches(session, skeleton, pav, cache_root: Path) -> np.ndarray:
    batches = []
    width = session.get_outputs()[0].shape[-1]
    for i in range(0, len(skeleton), 64):
        end = min(i + 64, len(skeleton))
        path = cache_root / f"{i:04d}.json"
        if path.is_file():
            logits = np.asarray(_load_json(path), dtype=np.float32)
        else:
            logits = session.run(["logits"], {"skeleton": skeleton[i:end], "pav": pav[i:end]})[0]
        _require(logits.shape == (end - i, width) and np.isfinite(logits).all(), f"Invalid TEST logits: {path}")
        if not path.is_file():
            _save_json(path, logits.tolist())
        batches.append(logits)
    return np.concatenate(batches)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=PKL_ROOT)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "results/phase8")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(PHASE8_SEEDS))
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--probe-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--allow-cpu", action="store_true")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    if args.preflight or args.probe_only:
        run_protocol(args)
        return
    # OS lock is released on process exit, including crashes. One notebook job
    # may own the candidate, test lock and report for an output directory.
    with (args.out / ".phase8_runner.lock").open("a+b") as runner:
        runner.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(runner.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(runner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_protocol(args)


def run_protocol(args) -> None:
    report_path = args.out / "phase8_report.json"
    test_lock = args.out / "test_scored.lock"
    if test_lock.exists():
        if not args.resume or args.preflight or args.probe_only:
            raise RuntimeError(f"Refusing second TEST_SET evaluation: {test_lock} already exists")
        if report_path.is_file():
            print(f"Completed report retained -> {report_path}")
            return
    splits = load_verified_splits(data_root=args.data)
    groups, train_folds = build_stratified_group_folds(splits["train_ids"], splits["train_rows"])
    print("744 TRAIN_SET fold audit")
    print_fold_class_summary(train_folds)
    fit_rows = [splits["train_rows"][i] for i in splits["fit_indices"]]
    fit_cv = {"train_rows": fit_rows}
    fit_groups, folds = build_stratified_group_folds(splits["fit_ids"], fit_rows)
    print("595 FIT_SET selection folds")
    print_fold_class_summary(folds)
    val_rows = [splits["train_rows"][i] for i in splits["val_indices"]]

    preflight_report = {
        "schema": "Tab1Phase8Preflight",
        "numpy_version": np.__version__,
        "sklearn_version": sklearn.__version__,
        "selection_fold_val_ids": [[splits["fit_ids"][i] for i in fold["val_idx"]] for fold in folds],
        "split_sha256": splits["split_sha256"],
        "seq_val_sha256": splits["seq_val_sha256"],
        "n_train_744": len(splits["train_rows"]),
        "n_fit_595": len(splits["fit_indices"]),
        "n_val_149": len(splits["val_indices"]),
        "n_test_749": len(splits["test_rows"]),
        "n_clusters_744": int(len(set(groups))),
        "n_clusters_fit": int(len(set(fit_groups))),
        "folds": [{k: v for k, v in f.items() if k not in ("train_idx", "val_idx")} for f in train_folds],
        "selection_folds": [{k: v for k, v in f.items() if k not in ("train_idx", "val_idx")} for f in folds],
    }
    _save_json(args.out / "preflight.json", preflight_report)
    if args.preflight:
        print(f"Preflight PASS -> {args.out / 'preflight.json'}")
        return

    if importlib.util.find_spec("torch") is None:
        raise RuntimeError("PyTorch is required for --probe-only or training")
    import torch

    if not args.allow_cpu:
        _require(torch.cuda.is_available() and torch.cuda.device_count() == 1 and "T4" in torch.cuda.get_device_name(0),
                 "Select exactly one Tesla T4 GPU before Phase 8 training (or pass --allow-cpu for smoke test)")
    device = "cuda" if torch.cuda.is_available() and not args.allow_cpu else "cpu"

    specs = _build_ablation_specs()
    if args.probe_only:
        probe_out = {}
        for idx in (0, 1):
            f0 = folds[0]
            res = train_one_run(
                specs[idx],
                [fit_rows[i] for i in f0["train_idx"]],
                None,
                seed=PHASE8_SEEDS[0],
                epochs=1,
                batch_size=args.batch_size,
                device=device,
                probe_steps=2,
            )
            probe_out[specs[idx]["id"]] = res
        _save_json(args.out / "probe.json", probe_out)
        print(f"{device.upper()} Probe PASS -> {probe_out}")
        return

    seeds = tuple(int(s) for s in args.seeds)
    _require(seeds == PHASE8_SEEDS and args.epochs > 0 and args.batch_size > 1,
             "Full run requires the three locked seeds and positive training parameters")
    input_digest = sha256()
    for rows in (splits["train_rows"], splits["test_rows"]):
        for sequence, label in rows:
            input_digest.update(str(sequence.shape).encode())
            input_digest.update(bytes([label]))
            input_digest.update(np.ascontiguousarray(sequence).tobytes())
    run_spec = {
        "trainer": sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        "split": splits["seq_val_sha256"],
        "input_data": input_digest.hexdigest(),
        "folds": folds,
        "seeds": seeds,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "device": device,
        "torch_version": str(torch.__version__),
    }
    run_digest = sha256(json.dumps(run_spec, sort_keys=True).encode()).hexdigest()
    ckpt_root = args.out / "cv_checkpoints" / run_digest
    if test_lock.exists():
        _require(_load_json(test_lock)["run_digest"] == run_digest, "Locked TEST_SET run differs from current settings")
    ledger: list[dict[str, Any]] = []

    for sp in specs[:4]:
        entry = _evaluate_config_cv(sp, fit_cv, folds, seeds=seeds, epochs=args.epochs, batch_size=args.batch_size, device=device, ckpt_root=ckpt_root, resume=args.resume)
        ledger.append(entry)
        _save_json(args.out / "experiment_ledger.json", {"configs_tried": ledger, "status": "STAGE1_IN_PROGRESS"})

    stage1_winner_id = _pick_winner_id(ledger)
    stage1_spec = next(e["spec"] for e in ledger if e["config_id"] == stage1_winner_id)

    a4_spec = dict(specs[4], head_mode=stage1_spec["head_mode"], loss_mode=stage1_spec["loss_mode"])
    a4_entry = _evaluate_config_cv(a4_spec, fit_cv, folds, seeds=seeds, epochs=args.epochs, batch_size=args.batch_size, device=device, ckpt_root=ckpt_root, resume=args.resume)
    ledger.append(a4_entry)
    _save_json(args.out / "experiment_ledger.json", {"configs_tried": ledger, "stage1_winner": stage1_winner_id, "status": "STAGE2_DONE"})

    stage2_winner_id = _pick_winner_id([e for e in ledger if e["config_id"] in (stage1_winner_id, "A4_mirror_swap")])
    stage2_spec = next(e["spec"] for e in ledger if e["config_id"] == stage2_winner_id)

    a5_spec = dict(specs[5], head_mode=stage2_spec["head_mode"], loss_mode=stage2_spec["loss_mode"], mirror_swap=stage2_spec["mirror_swap"])
    a5_entry = _evaluate_config_cv(a5_spec, fit_cv, folds, seeds=seeds, epochs=args.epochs, batch_size=args.batch_size, device=device, ckpt_root=ckpt_root, resume=args.resume)
    ledger.append(a5_entry)

    winner_id = _pick_winner_id(ledger)
    winner_spec = next(e["spec"] for e in ledger if e["config_id"] == winner_id)
    _save_json(args.out / "experiment_ledger.json", {"configs_tried": ledger, "stage1_winner": stage1_winner_id, "stage2_winner": stage2_winner_id, "cv_winner": winner_id, "status": "CV_COMPLETE"})

    import onnxruntime as ort

    # The lock binds a single exported candidate and operating point. Resume
    # consumes committed batches, and can repeat only an interrupted inference batch.
    candidate = args.out / "candidate_models/tab1_phase8_ensemble.onnx"
    head_mode = winner_spec["head_mode"]
    if not test_lock.exists():
        vx, vp, vy = _tensorize_augmented(val_rows)
        fit_models = []
        for seed in seeds:
            res = train_one_run(winner_spec, fit_rows, None, seed=seed, epochs=args.epochs,
                                batch_size=args.batch_size, device=device)
            model = build_phase8_model(head_mode=head_mode)
            model.load_state_dict(res["state_dict"])
            fit_models.append(model)

        onnx_meta = export_ensemble_onnx(fit_models, head_mode, candidate)
        session = ort.InferenceSession(str(candidate), providers=["CPUExecutionProvider"])
        ens_val_logits = session.run(["logits"], {"skeleton": vx, "pav": vp})[0]
        _require(bool(np.isfinite(ens_val_logits).all()), "Non-finite calibration logits")
        cal_temp = fit_temperature_val(ens_val_logits, vy, head_mode=head_mode)
        val_raw_eval = evaluate_predictions(ens_val_logits, vy, head_mode=head_mode)
        val_cal_eval = evaluate_predictions(ens_val_logits, vy, head_mode=head_mode, temperature=cal_temp)
        test_plan = {
            "winner": winner_id, "run_digest": run_digest, "onnx": onnx_meta,
            "val_raw": val_raw_eval, "val_calibrated": val_cal_eval, "temperature": cal_temp,
        }
        _save_json(test_lock, test_plan, exclusive=True)
    else:
        test_plan = _load_json(test_lock)
    _require(test_plan["winner"] == winner_id and test_plan["onnx"]["onnx_sha256"] ==
             sha256(candidate.read_bytes()).hexdigest(), "Locked winner or ONNX hash mismatch")
    cal_temp = test_plan["temperature"]
    val_raw_eval, val_cal_eval = test_plan["val_raw"], test_plan["val_calibrated"]
    val_spec90_thr = val_cal_eval["sens_at_spec90"]["threshold"]
    locked_val = evaluate_predictions_from_operating_point(val_cal_eval["sens_at_spec90"])
    next(e for e in ledger if e["config_id"] == winner_id)["val_149_locked_operating_point"] = locked_val
    _save_json(args.out / "experiment_ledger.json", {"configs_tried": ledger, "stage1_winner": stage1_winner_id,
               "stage2_winner": stage2_winner_id, "cv_winner": winner_id, "status": "CANDIDATE_LOCKED"})

    session = ort.InferenceSession(str(candidate), providers=["CPUExecutionProvider"])
    tx, tp, ty = _tensorize_augmented(splits["test_rows"])
    ens_test_logits = infer_test_batches(session, tx, tp, args.out / "test_batches")
    test_raw_eval = evaluate_predictions(ens_test_logits, ty, head_mode=head_mode, temperature=1.0,
                                         val_threshold=val_raw_eval["sens_at_spec90"]["threshold"])
    test_cal_eval = evaluate_predictions(ens_test_logits, ty, head_mode=head_mode, temperature=cal_temp,
                                         val_threshold=val_spec90_thr)
    onnx_meta = test_plan["onnx"]

    final_report = {
        "schema": "Tab1Phase8Report",
        "protocol": "744 fold audit -> 5-fold StratifiedGroupKFold selection (595 FIT) -> fixed-epoch refit (595 FIT) -> calibrate (149 VAL) -> single TEST_SET pass (749)",
        "test_set_disclosure": "TEST_SET (n=749) was previously used for pre-Phase-8 prior-shift/calibration diagnostics and has shifted positive prevalence (55.94%); real school/community prevalence remains UNVERIFIED.",
        "folds_summary": preflight_report["folds"],
        "selection_folds_summary": preflight_report["selection_folds"],
        "refit_epochs": args.epochs,
        "experiment_ledger_count": len(ledger),
        "cv_winner": winner_id,
        "fitted_val_temperature": cal_temp,
        "val_149_calibrated": val_cal_eval,
        "test_749_raw_T1": test_raw_eval,
        "test_749_val_calibrated": test_cal_eval,
        "candidate_onnx": onnx_meta,
    }
    md_lines = [
        "# PoseBalance — Phase 8 Tab 1 CV, Head Ablation & Single Test Report",
        "",
        f"- **CV Winner:** `{winner_id}` (chọn từ `{len(ledger)}` cấu hình đã log đủ trong `experiment_ledger.json`).",
        f"- **Val Calibration (`149 VAL`):** Temperature `T = {cal_temp}`, ngưỡng khóa `Spec >= 90%` = `{val_spec90_thr}`.",
        f"- **Single Test Evaluation (`749 TEST` — ĐÃ dùng chẩn đoán trước, chỉ chấm 1 lần):** `Positive-vs-Rest AUROC = {test_cal_eval['auroc_positive_vs_rest']}`, tại ngưỡng khóa `Val Spec >= 90%`: `Sens = {test_cal_eval['val_locked_operating_point']['sensitivity']}`, `Spec = {test_cal_eval['val_locked_operating_point']['specificity']}`, `ECE-15 = {test_cal_eval['ece_15']}`, `NLL = {test_cal_eval['nll']}`.",
        "",
        "| Config ID | Head | Mirror | Jitter | CV Pos-vs-Rest AUROC | Sens@Spec90 (CV OOF) | CV Seed Macro-F1 | Neutral OvR AUROC | CV NLL |",
        "|---|---|---|---|---:|---:|---|---:|---:|",
    ]
    for e in ledger:
        ev = e["cv_oof_ensemble"]
        sp = e["spec"]
        md_lines.append(
            f"| {e['config_id']} | {sp['head_mode']} | {sp['mirror_swap']} | {sp['jitter_crop']} | "
            f"{ev['auroc_positive_vs_rest']} | {ev['sens_at_spec90']['sensitivity']} | "
            f"{e['cv_seed_macro_f1_mean_sd']} | {ev['neutral_ovr_auroc']} | {ev['nll']} |"
        )
    (args.out / "phase8_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    _save_json(report_path, final_report)
    print(f"Phase 8 COMPLETE -> {report_path}")


if __name__ == "__main__":
    main()
