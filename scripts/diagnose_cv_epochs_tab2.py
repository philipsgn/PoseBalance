"""Stage 2 Diagnostics: Tab 2 (AASCE CV384, seed=42, 5 folds, E=30 -> E=60 -> conditional E=100).

CHẾ ĐỘ: CHẨN ĐOÁN — ZERO Holdout 97 loading/scoring, ZERO ONNX export, ZERO models/*.onnx overwrite.
Pre-registered E=100 rule (User Item 5):
  Run E=30 (val every epoch incl. classical Main Cobb MAE) then E=60.
  If final val NME of E=60 > E=30 on >= 3/5 folds, SKIP E=100!
"""
from __future__ import annotations

import argparse
import contextlib
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import sys
import tempfile
import time
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import train_tab2_cloud as t2  # noqa: E402

TAB2_SEED = 42
TAB2_BATCH = 8
TAB2_LR = 3e-4
TAB2_WD = 1e-4
FORBIDDEN_RATIO_KEYS = ("sd_fold_over_sd_seed", "sd_ratio", "fold_seed_ratio")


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


def _append_jsonl(fh, row: dict[str, Any]) -> None:
    for bad in FORBIDDEN_RATIO_KEYS:
        if bad in row:
            raise ValueError(f"Forbidden key {bad}")
    fh.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


@contextlib.contextmanager
def preserve_rng_state():
    import torch

    py_s = random.getstate()
    np_s = np.random.get_state()
    t_s = torch.get_rng_state()
    c_s = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        yield
    finally:
        random.setstate(py_s)
        np.random.set_state(np_s)
        torch.set_rng_state(t_s)
        if c_s is not None:
            torch.cuda.set_rng_state_all(c_s)


def _seed_all(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def should_skip_e100(nme_30_by_fold: dict[int, float], nme_60_by_fold: dict[int, float]) -> tuple[bool, list[int]]:
    """Return (skip_e100, worse_folds) — skip iff E=60 final val NME > E=30 on >= 3/5 folds."""
    common = sorted(set(nme_30_by_fold) & set(nme_60_by_fold))
    worse = [f for f in common if float(nme_60_by_fold[f]) > float(nme_30_by_fold[f])]
    return len(worse) >= 3, worse


def _eval_tab2_split(model, x_np: np.ndarray, y_np: np.ndarray, a_np: np.ndarray, s_np: np.ndarray, device: str, batch_size: int = 8) -> dict[str, Any]:
    import torch

    was_training = model.training
    model.eval()
    loss_sum = 0.0
    n_seen = 0
    preds, confs = [], []
    with torch.no_grad():
        for i in range(0, len(x_np), batch_size):
            xb = torch.from_numpy(x_np[i : i + batch_size]).to(device)
            yb = torch.from_numpy(y_np[i : i + batch_size]).to(device)
            loss = t2._compute_landmark_loss(model, xb, yb)
            bs = int(xb.shape[0])
            loss_sum += float(loss.detach().item()) * bs
            n_seen += bs
            pp, cc = t2._model_predict(model, xb)
            preds.append(pp.cpu().numpy())
            confs.append(cc.cpu().numpy())
    if was_training:
        model.train()
    pred_xy = np.concatenate(preds, axis=0)
    conf_arr = np.concatenate(confs, axis=0)
    # Uses classical compute_cobb_output (baseline_raw_max) via train_tab2_cloud.compute_metrics
    m = t2.compute_metrics(pred_xy, y_np, a_np, conf_arr, image_sizes=s_np)
    return {
        "eval_loss": loss_sum / max(1, n_seen),
        "nme": float(m["NME"]),
        "main_cobb_mae_deg": float(m["Main_Cobb_MAE"]),
        "pt_cobb_mae_deg": float(m["PT_Cobb_MAE"]),
        "tl_cobb_mae_deg": float(m["TL_Cobb_MAE"]),
        "smape": float(m["SMAPE"]),
        "convexity_acc": float(m["Convexity_Accuracy"]),
    }


def _train_tab2_fold(
    data: dict[str, Any],
    train_names: list[str],
    val_names: list[str],
    *,
    fold_id: int,
    config_id: str,
    epochs: int,
    seed: int,
    device: str,
    jsonl_handle,
    pretrained: bool = True,
) -> list[dict[str, Any]]:
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    holdout_set = set(data["holdout"])
    if set(train_names) & holdout_set or set(val_names) & holdout_set:
        raise ValueError("CRITICAL: Holdout 97 image entered Tab 2 CV diagnostic fold!")

    _seed_all(seed)
    use_amp = device == "cuda"
    scaler = (
        torch.amp.GradScaler("cuda", enabled=True)
        if (use_amp and hasattr(getattr(torch, "amp", None), "GradScaler"))
        else (torch.cuda.amp.GradScaler() if use_amp else None)
    )
    tx, ty, ta, ts = t2._make_arrays(data, train_names, phone_aug=False, clahe=True, seed=seed)
    vx, vy, va, vs = t2._make_arrays(data, val_names, phone_aug=False, clahe=True, seed=seed)

    model = t2.build_model("hrnet_w18", pretrained=pretrained).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=TAB2_LR, weight_decay=TAB2_WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    ds = TensorDataset(torch.from_numpy(tx), torch.from_numpy(ty))
    loader = DataLoader(ds, batch_size=TAB2_BATCH, shuffle=True, drop_last=False)

    rows: list[dict[str, Any]] = []
    for ep in range(1, epochs + 1):
        lr_now = float(opt.param_groups[0]["lr"])
        model.train()
        loss_sum = 0.0
        n_seen = 0
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad(set_to_none=True)
            ctx = torch.amp.autocast("cuda", enabled=True) if use_amp else contextlib.nullcontext()
            with ctx:
                loss = t2._compute_landmark_loss(model, xb, yb)
            if not bool(torch.isfinite(loss)):
                raise ValueError(f"Non-finite loss in Tab 2 {config_id} fold={fold_id} ep={ep}")
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()
            bs = int(xb.shape[0])
            loss_sum += float(loss.detach().item()) * bs
            n_seen += bs
        sched.step()
        train_running_loss = loss_sum / max(1, n_seen)

        with preserve_rng_state():
            tr_m = _eval_tab2_split(model, tx, ty, ta, ts, device, batch_size=16)
            va_m = _eval_tab2_split(model, vx, vy, va, vs, device, batch_size=16)
        row = {
            "tab": "tab2", "config_id": config_id, "phase": "outer_fixed",
            "fold": fold_id, "seed": seed, "epoch": ep, "lr": round(lr_now, 8),
            "train_running_loss": round(train_running_loss, 6),
            "train_eval_loss": round(tr_m["eval_loss"], 6),
            "train_nme": round(tr_m["nme"], 6),
            "train_main_cobb_mae_deg": round(tr_m["main_cobb_mae_deg"], 4),
            "val_eval_loss": round(va_m["eval_loss"], 6),
            "val_nme": round(va_m["nme"], 6),
            "val_main_cobb_mae_deg": round(va_m["main_cobb_mae_deg"], 4),
            "val_pt_cobb_mae_deg": round(va_m["pt_cobb_mae_deg"], 4),
            "val_tl_cobb_mae_deg": round(va_m["tl_cobb_mae_deg"], 4),
            "val_smape": round(va_m["smape"], 4),
            "val_convexity_acc": round(va_m["convexity_acc"], 4),
        }
        rows.append(row)
        _append_jsonl(jsonl_handle, row)
        if ep in (1, 10, 20, 30, 45, 60, 80, 100) or ep == epochs:
            print(f"[Tab2 {config_id}] f={fold_id} ep={ep}/{epochs} trLoss={train_running_loss:.4f} vaLoss={va_m['eval_loss']:.4f} vaNME={va_m['nme']:.5f} vaMainCobb={va_m['main_cobb_mae_deg']:.3f}", flush=True)
    jsonl_handle.flush()
    del model, opt, sched, ds, loader, scaler
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rows


def _aggregate_tab2_epoch(raw_rows: list[dict[str, Any]], config_id: str) -> list[dict[str, Any]]:
    metrics = (
        "train_running_loss", "train_eval_loss", "train_nme", "train_main_cobb_mae_deg",
        "val_eval_loss", "val_nme", "val_main_cobb_mae_deg", "val_pt_cobb_mae_deg", "val_tl_cobb_mae_deg",
        "val_smape", "val_convexity_acc",
    )
    by_ep: dict[int, list[dict[str, Any]]] = {}
    for r in raw_rows:
        by_ep.setdefault(int(r["epoch"]), []).append(r)
    out = []
    for ep in sorted(by_ep):
        grp = by_ep[ep]
        rec: dict[str, Any] = {"tab": "tab2", "config_id": config_id, "phase": "outer_epoch_summary", "epoch": ep, "n_folds": len(grp)}
        for m in metrics:
            vals = [float(r[m]) for r in grp]
            rec[m] = {
                "mean": round(float(np.mean(vals)), 6),
                "sd_between_folds": round(float(np.std(vals, ddof=1)), 6) if len(vals) > 1 else None,
            }
        out.append(rec)
    return out


def render_tab2_plot(jsonl_path: Path, out_png: Path) -> str | None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    rows = [json.loads(l) for l in jsonl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    t2_sum = [r for r in rows if r.get("tab") == "tab2" and r.get("phase") == "outer_epoch_summary"]
    if not t2_sum:
        return None
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("Tab 2 (AASCE CV384, seed=42, 5 Folds) — Full-Epoch Mean Loss, NME & Classical Main Cobb MAE")
    for cid, label in (("D-T2-01", "Cosine E=30"), ("D-T2-02", "Cosine E=60"), ("D-T2-03", "Cosine E=100")):
        sub = sorted([r for r in t2_sum if r["config_id"] == cid], key=lambda x: x["epoch"])
        if not sub:
            continue
        eps = [r["epoch"] for r in sub]
        axes[0, 0].plot(eps, [r["train_eval_loss"]["mean"] for r in sub], linestyle="--", label=f"{label} train")
        axes[0, 0].plot(eps, [r["val_eval_loss"]["mean"] for r in sub], label=f"{label} val")
        axes[0, 1].plot(eps, [r["train_nme"]["mean"] for r in sub], linestyle="--", label=f"{label} train")
        axes[0, 1].plot(eps, [r["val_nme"]["mean"] for r in sub], label=f"{label} val")
        axes[1, 0].plot(eps, [r["train_main_cobb_mae_deg"]["mean"] for r in sub], linestyle="--", label=f"{label} train")
        axes[1, 0].plot(eps, [r["val_main_cobb_mae_deg"]["mean"] for r in sub], label=f"{label} val")
        axes[1, 1].plot(eps, [r["val_convexity_acc"]["mean"] for r in sub], label=f"{label} val")
    for ax, title, yl in (
        (axes[0, 0], "Full-Epoch Loss (SmoothL1 + 0.1*KL)", "Loss"),
        (axes[0, 1], "Normalized Mean Error (NME)", "NME"),
        (axes[1, 0], "Main Cobb MAE (Classical baseline_raw_max)", "MAE (deg)"),
        (axes[1, 1], "Convexity Accuracy (vs 68 GT landmarks)", "Accuracy"),
    ):
        ax.axvline(30, color="gray", linestyle=":", label="E=30 ref")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(yl)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=140)
    plt.close(fig)
    return str(out_png)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=t2.ROOT)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "results/diagnostics_cv/stage2_tab2")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    if args.preflight:
        data = t2.load_aasce(args.data)
        _save_json(args.out / "preflight.json", {
            "status": "PREFLIGHT_TAB2_OK",
            "train_pool": len(data["train_pool"]),
            "holdout_excluded": len(data["holdout"]),
            "folds": len(data["folds"]),
            "holdout_97_scored": False,
        })
        print("PREFLIGHT_TAB2_OK", flush=True)
        return

    if not args.run:
        raise ValueError("Specify --preflight or --run")

    import torch
    device = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    t0 = time.monotonic()
    data = t2.load_aasce(args.data)
    folds = data["folds"]
    jsonl_path = args.out / "epoch_history_tab2.jsonl"
    configs_summary: dict[str, Any] = {}
    nme_by_cfg: dict[str, dict[int, float]] = {}
    cobb_by_cfg: dict[str, dict[int, float]] = {}

    with jsonl_path.open("w", encoding="utf-8") as jh:
        def _run_cfg(cfg_id: str, epochs: int) -> None:
            raw_rows: list[dict[str, Any]] = []
            nme_f: dict[int, float] = {}
            cobb_f: dict[int, float] = {}
            for fid, fold in enumerate(folds):
                rows = _train_tab2_fold(
                    data, fold["train_filenames"], fold["val_filenames"],
                    fold_id=fid, config_id=cfg_id, epochs=epochs, seed=TAB2_SEED,
                    device=device, jsonl_handle=jh, pretrained=True,
                )
                raw_rows.extend(rows)
                nme_f[fid] = float(rows[-1]["val_nme"])
                cobb_f[fid] = float(rows[-1]["val_main_cobb_mae_deg"])
            for srow in _aggregate_tab2_epoch(raw_rows, cfg_id):
                _append_jsonl(jh, srow)
            jh.flush()
            nme_by_cfg[cfg_id] = nme_f
            cobb_by_cfg[cfg_id] = cobb_f
            last_rows = [r for r in raw_rows if r["epoch"] == epochs]
            configs_summary[cfg_id] = {
                "epochs": epochs,
                "seed": TAB2_SEED,
                "per_fold_final_val_nme": {str(f): round(v, 6) for f, v in nme_f.items()},
                "per_fold_final_val_main_cobb_mae_deg": {str(f): round(v, 4) for f, v in cobb_f.items()},
                "final_val_nme_mean": round(float(np.mean([r["val_nme"] for r in last_rows])), 6),
                "final_val_nme_sd_fold": round(float(np.std([r["val_nme"] for r in last_rows], ddof=1)), 6),
                "final_val_main_cobb_mae_mean": round(float(np.mean([r["val_main_cobb_mae_deg"] for r in last_rows])), 4),
                "final_val_main_cobb_mae_sd_fold": round(float(np.std([r["val_main_cobb_mae_deg"] for r in last_rows], ddof=1)), 4),
                "final_val_eval_loss_mean": round(float(np.mean([r["val_eval_loss"] for r in last_rows])), 6),
                "final_train_eval_loss_mean": round(float(np.mean([r["train_eval_loss"] for r in last_rows])), 6),
                "final_val_convexity_acc_mean": round(float(np.mean([r["val_convexity_acc"] for r in last_rows])), 4),
            }

        # 1. E=30 (val every epoch incl. classical Main Cobb MAE)
        _run_cfg("D-T2-01", 30)
        # 2. E=60
        _run_cfg("D-T2-02", 60)
        # 3. Pre-registered conditional E=100 skip rule (User Item 5)
        skip_e100, worse_folds = should_skip_e100(nme_by_cfg["D-T2-01"], nme_by_cfg["D-T2-02"])
        print(f"[Tab2] E=60 vs E=30 val_nme worse folds: {worse_folds} -> skip_e100={skip_e100}", flush=True)
        if not skip_e100:
            _run_cfg("D-T2-03", 100)

    plot_path = render_tab2_plot(jsonl_path, args.out / "plots/tab2_epoch_curves.png")
    report = {
        "schema": "PoseBalanceStage2Tab2Diagnostics",
        "mode": "CHẨN_ĐOÁN_CV_ONLY",
        "seed": TAB2_SEED,
        "folds": 5,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "e100_skip_rule": "Skip E=100 if final val NME of E=60 > E=30 on >= 3/5 folds",
        "e100_skipped": bool(skip_e100),
        "e60_worse_val_nme_folds_vs_e30": worse_folds,
        "delta_nme_e60_minus_e30_by_fold": {str(f): round(nme_by_cfg["D-T2-02"][f] - nme_by_cfg["D-T2-01"][f], 6) for f in range(5)},
        "delta_main_cobb_e60_minus_e30_by_fold": {str(f): round(cobb_by_cfg["D-T2-02"][f] - cobb_by_cfg["D-T2-01"][f], 4) for f in range(5)},
        "configs": configs_summary,
        "plot": plot_path,
        "expanded_to_3_seeds": False,
        "onnx_exported": False,
        "holdout_97_scored": False,
        "no_sd_fold_over_sd_seed_ratio": True,
    }
    _save_json(args.out / "tab2_diag_report.json", report)
    print(f"STAGE2_TAB2_DONE elapsed={report['elapsed_seconds']}s e100_skipped={skip_e100}", flush=True)


if __name__ == "__main__":
    main()
