"""Paired HRNet-W18 geometry study. No production writes or direct angle targets."""
import argparse
import gc
import hashlib
import json
import math
import random
import statistics
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import train_tab2_cloud as nb3

OUT = nb3.REPO_ROOT / "results/phase7f"
SPLIT = "a73cbea4cd1d584b6e4b55ea31bd744edb678987ce195a5b0ea854ce12af3d35"
MAIN = "Main_Cobb_MAE"
ANGLES = (MAIN, "PT_Cobb_MAE", "TL_Cobb_MAE")
METRICS = (*ANGLES, "NME", "SMAPE", "Convexity_Accuracy")
BATCH, EPOCHS = 8, 30


def midline(x):
    if x.ndim != 3 or x.shape[1:] != (68, 2):
        raise ValueError("Expected [B,68,2]")
    tl, tr, bl, br = x.reshape(-1, 17, 4, 2).unbind(2)
    return 0.5 * ((tr - tl) + (br - bl))


def endplate_geometry_loss(pred_xy, true_xy):
    if pred_xy.shape != true_xy.shape:
        raise ValueError("Mismatched landmarks")
    p, t = midline(pred_xy), midline(true_xy)
    a, b = (F.normalize(v, dim=-1, eps=1e-6) for v in (p, t))
    cosine = (a * b).sum(-1).clamp(-1, 1)
    return (1 - cosine).mean() + F.smooth_l1_loss(p, t, beta=0.01)


def training_loss(model, xb, yb, lambda_geo=0.25):
    if lambda_geo == 0:
        return nb3._compute_landmark_loss(model, xb, yb)
    heat = model(xb).float()
    h, w = heat.shape[-2:]
    probs = heat.flatten(2).softmax(-1).reshape_as(heat)
    gx = torch.arange(w, device=heat.device, dtype=heat.dtype).view(1, 1, 1, w)
    gy = torch.arange(h, device=heat.device, dtype=heat.dtype).view(1, 1, h, 1)
    coords = torch.stack([(probs * grid).sum((2, 3)) / (size - 1)
                          for grid, size in ((gx, w), (gy, h))], -1)
    tx = yb[..., 0, None, None] * (w - 1)
    ty = yb[..., 1, None, None] * (h - 1)
    target = torch.exp(-((gx - tx).square() + (gy - ty).square()) / 8.0)
    target = target / (target.sum((2, 3), keepdim=True) + 1e-8)
    kl = F.kl_div(probs.clamp_min(1e-8).log(), target, reduction="batchmean")
    return (F.smooth_l1_loss(coords, yb, beta=0.02) + 0.1 * kl
            + lambda_geo * endplate_geometry_loss(coords, yb))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def checkpoint(model, path):
    tmp = path.with_suffix(".tmp")
    torch.save(model.state_dict(), tmp)
    tmp.replace(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def preflight(data, weight):
    torch.set_num_threads(4)
    names = data["folds"][0]["train_filenames"][:1]
    x, y, _, _ = nb3._make_arrays(data, names, phone_aug=True, clahe=True)
    torch.manual_seed(42)
    model = nb3.build_model("hrnet_w18", pretrained=False).train()
    loss = training_loss(model, torch.from_numpy(x), torch.from_numpy(y), weight)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
    if not torch.isfinite(loss) or not norm > 0:
        raise RuntimeError("Invalid CPU preflight")
    return dict(pool=len(data["train_pool"]), holdout=len(data["holdout"]),
                validation_sizes=[len(f["val_filenames"]) for f in data["folds"]],
                loss=loss.item(), grad_norm=norm.item(), holdout_scored=False)


def fit(data, names, seed, weight, probe=False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    x, y, _, _ = nb3._make_arrays(data, names, phone_aug=True, clahe=True, seed=seed)
    model = nb3.build_model("hrnet_w18").cuda().train()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    scaler = torch.amp.GradScaler("cuda", init_scale=128.)
    ds = torch.utils.data.TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
    loader = torch.utils.data.DataLoader(ds, batch_size=BATCH, shuffle=True)
    steps = 0
    for epoch in range(1 if probe else EPOCHS):
        before = steps
        for xb, yb in loader:
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                loss = training_loss(model, xb.cuda(), yb.cuda(), weight)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite loss")
            scaler.scale(loss).backward()
            old = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() < old:
                if probe:
                    raise FloatingPointError("Probe AMP overflow")
                continue
            steps += 1
        if steps == before:
            raise RuntimeError("No successful updates")
        sched.step()
        print(seed, weight, epoch + 1, loss.item(), steps, flush=True)
    if probe and steps != 2:
        raise RuntimeError("Incomplete probe")
    return model.eval(), steps


@torch.no_grad()
def evaluate(model, data, names):
    x, y, angles, sizes = nb3._make_arrays(data, names, clahe=True)
    device = next(model.parameters()).device
    preds = [nb3._model_predict(model, batch.to(device))[0].cpu().numpy()
             for batch in torch.from_numpy(x).split(BATCH)]
    return nb3.compute_metrics(np.concatenate(preds), y, angles, image_sizes=sizes)


def decide(rows):
    summary = {}
    for arm in ("control", "candidate"):
        means = {}
        for seed in nb3.SEEDS:
            group = [r for r in rows if r["arm"] == arm and r["seed"] == seed]
            if sorted(r["fold"] for r in group) != list(range(5)):
                raise ValueError("Incomplete paired CV")
            means[seed] = {k: statistics.mean(r["metrics"][k] for r in group) for k in METRICS}
        summary[arm] = dict(seeds=means,
                            mean={k: statistics.mean(v[k] for v in means.values()) for k in METRICS},
                            sd={k: statistics.stdev(v[k] for v in means.values()) for k in METRICS})
    a, b = (summary[k]["mean"] for k in ("control", "candidate"))
    passed = (b[MAIN] < a[MAIN] and b["NME"] <= a["NME"]
              and b["Convexity_Accuracy"] >= a["Convexity_Accuracy"])
    seeds = summary["candidate"]["seeds"]
    return dict(summary=summary, passed=passed, deploy=False,
                seed=min(seeds, key=lambda s: sum(seeds[s][k] for k in ANGLES)) if passed else None)


def run_cv(data, weight):
    rows = []
    for seed in nb3.SEEDS:
        for i, fold in enumerate(data["folds"]):
            for arm, lam in (("control", 0.0), ("candidate", weight)):
                path = OUT / f"{arm}_{seed}_{i}.json"
                pt = path.with_suffix(".pt")
                key = dict(arm=arm, seed=seed, fold=i, weight=lam)
                if path.exists():
                    row = read(path)
                    if (any(row[k] != v for k, v in key.items())
                            or row["sha256"] != hashlib.sha256(pt.read_bytes()).hexdigest()):
                        raise ValueError(f"Checkpoint mismatch {path}")
                else:
                    model, steps = fit(data, fold["train_filenames"], seed, lam)
                    metrics = evaluate(model, data, fold["val_filenames"])
                    row = dict(**key, steps=steps, metrics=metrics, sha256=checkpoint(model, pt))
                    save(path, row)
                    del model
                    gc.collect()
                    torch.cuda.empty_cache()
                rows.append(row)
    gate = decide(rows)
    save(OUT / "cv.json", dict(**gate, pairs=rows))
    if not gate["passed"]:
        print("CV HOLD. No holdout or export.")
        return
    dest = OUT / "candidates"
    dest.mkdir(exist_ok=True)
    marker = dest / "holdout.started"
    if marker.exists():
        print("Holdout already started. Never rescore.")
        return
    model, steps = fit(data, data["train_pool"], gate["seed"], weight)
    sha = checkpoint(model, dest / "hrnet_w18.pt")
    sample = nb3._make_arrays(data, data["train_pool"][:1], clahe=True)[0]
    export = nb3._export_onnx(model, dest / "hrnet_w18.onnx", "cpu", sample_input=sample)
    save(dest / "export.json", dict(export=export, steps=steps, sha256=sha))
    model.cpu().eval()
    marker.touch(exist_ok=False)
    m = evaluate(model, data, data["holdout"])
    save(dest / "holdout.json", dict(metrics=m, n=97, deploy=False,
         accuracy_pass=m[MAIN] < 6.9357 and m["Convexity_Accuracy"] >= 0.9485,
         laptop_p95="UNVERIFIED"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=nb3.ROOT)
    parser.add_argument("--lambda-geo", type=float, default=0.25)
    parser.add_argument("--resume", action="store_true")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--preflight", action="store_true")
    modes.add_argument("--probe-only", action="store_true")
    args = parser.parse_args()
    if digest(nb3.SPLIT_PATH) != SPLIT or not math.isfinite(args.lambda_geo) or args.lambda_geo < 0:
        raise ValueError("Split drift or invalid lambda")
    data = nb3.load_aasce(args.root)
    folder = OUT / "manifest.json"
    OUT.mkdir(parents=True, exist_ok=True)
    import timm
    manifest = dict(split=SPLIT, weight=args.lambda_geo, script=digest(__file__),
                    timm=timm.__version__, solver=digest(nb3.REPO_ROOT / "src/tab2_xray/cobb_solver.py"),
                    images=hashlib.sha256(b"".join(hashlib.sha256(p.read_bytes()).digest()
                                                  for p in data["image_paths"])).hexdigest(),
                    baseline=digest(nb3.__file__), torch=str(torch.__version__),
                    labels=[digest(args.root / "train_txt" / f"{k}.csv")
                            for k in ("filenames", "landmarks", "angles")])
    if not folder.exists() and any(OUT.glob("*.pt")):
        raise ValueError("Missing fold provenance")
    if folder.exists() and read(folder) != manifest:
        raise ValueError("Run protocol changed")
    if args.preflight:
        report = preflight(data, args.lambda_geo)
        save(folder, manifest)
        save(OUT / "preflight.json", report)
        print(report)
        return
    if not folder.exists() or not (OUT / "preflight.json").exists():
        raise RuntimeError("Run --preflight first")
    if not args.resume and list(OUT.glob("*.pt")):
        raise RuntimeError("Existing folds require --resume")
    if torch.cuda.device_count() != 1 or "T4" not in torch.cuda.get_device_name():
        raise RuntimeError("Require a single visible T4")
    probe = OUT / "probe.json"
    if args.probe_only:
        save(probe, dict(passed=False))
        model, steps = fit(data, data["folds"][0]["train_filenames"][:16],
                           42, args.lambda_geo, probe=True)
        save(probe, dict(passed=True, steps=steps, gpu=torch.cuda.get_device_name(),
                         peak_bytes=torch.cuda.max_memory_allocated()))
        return
    if not probe.exists() or not read(probe)["passed"] or read(probe)["steps"] != 2:
        raise RuntimeError("Missing successful probe")
    run_cv(data, args.lambda_geo)


if __name__ == "__main__":
    main()
