"""7e inner only. Run --smoke-test locally, then --probe-only and --resume on one T4."""

import argparse
import sys
import time
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import train_tab3_phase7d_inner as d  # noqa: E402
from scripts.train_tab3_phase7d_inner import require, read, save, digest, torch_save  # noqa: E402
from scripts.tab3_multiview_validation import (  # noqa: E402
    BatchYawReplacement,
    ANGLES,
    EPS,
    SEGMENTS,
    WINDOW_SIZE,
    compute_angles_rehab2d,
)

YAWS = (-30, -15, 15, 30)
BATCH, EPOCHS = 256, 10
ARTIFACTS = (*d.ARTIFACTS, "trained.json")


class Ex5GatedResidualCalibrator(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base.requires_grad_(False).eval()
        self.adapter = nn.Sequential(nn.Linear(378, 32), nn.ReLU(), nn.Linear(32, 9))
        nn.init.zeros_(self.adapter[-1].weight)
        nn.init.zeros_(self.adapter[-1].bias)

    def train(self, mode=True):
        super().train(mode)
        self.base.eval()
        return self

    def forward(self, x):
        delta = self.adapter(x[:, :, :18].reshape(x.shape[0], 378))
        base = self.base(x)
        gate = x[:, -1, 22:23]
        # Preserve even negative zero on the five untouched exercises.
        return torch.where(gate == 0, base, base + gate * delta)


# Same anatomical projection as the pinned 7d helper, without changing its global YAWS.
def project_views(xyz, clean):
    """Return projected angles and valid causal endpoints for each fixed yaw."""
    xyz = xyz[:, :, :3].astype(np.float64, copy=False)
    n = len(xyz)
    if xyz.ndim != 3 or xyz.shape[1] < 24 or clean.shape != (n,):
        raise ValueError("Unexpected 3D joint or clean-mask shape")
    angles = np.zeros((n, len(YAWS), ANGLES), dtype=np.float32)
    eligible = np.zeros((n, len(YAWS)), dtype=bool)
    finite = np.isfinite(xyz).all(axis=(1, 2))
    good = clean & finite
    anchor = xyz[np.flatnonzero(good)[:30]]
    if len(anchor) < 30:
        return angles, eligible
    shoulder = np.median((anchor[:, 7] - anchor[:, 12])[:, [0, 2]], axis=0)
    norm = np.linalg.norm(shoulder)
    if norm <= EPS:
        return angles, eligible
    shoulder /= norm
    for i, deg in enumerate(YAWS):
        theta = np.deg2rad(deg)
        axis = np.array(((np.cos(theta), -np.sin(theta)), (np.sin(theta), np.cos(theta)))) @ shoulder
        p = np.stack((xyz[..., [0, 2]] @ axis, -xyz[..., 1]), axis=-1)
        stable = good.copy()
        for a, b in SEGMENTS:
            stable &= np.linalg.norm(p[:, a] - p[:, b], axis=-1) > EPS
        trunk = (p[:, 7] + p[:, 12] - p[:, 16] - p[:, 21]) * 0.5
        stable &= np.linalg.norm(trunk, axis=-1) > EPS
        angles[stable, i] = compute_angles_rehab2d(p[stable])
        if n >= WINDOW_SIZE:
            eligible[WINDOW_SIZE - 1 :, i] = np.lib.stride_tricks.sliding_window_view(
                stable, WINDOW_SIZE
            ).all(axis=1)
    return angles, eligible


def clean_endpoints(rec):
    mask = (rec["lw"] > 0) & rec["valid"]
    ends = np.zeros_like(mask)
    if len(mask) >= WINDOW_SIZE:
        ends[20:] = np.lib.stride_tricks.sliding_window_view(mask, 21).all(1)
    return ends


def arrays_for(fit, data):
    rows = []
    with ZipFile(data / "3d_joints.zip") as archive:
        for r in fit:
            if r["reps"][0]["exercise_id"] != 5:
                continue
            clean = clean_endpoints(r)
            with archive.open(f"Ex5/{r['video_id']}-30fps.npy") as f:
                xyz = np.load(f, allow_pickle=False)[: len(clean)]
            proj, eligible = project_views(xyz, r["valid"] & (r["lw"] > 0))
            require(not eligible[~clean].any() and (r["win"][:, :, 22] == 1).all(), "Dirty Ex5 input")
            rows.append((r["win"], r["tgt"], clean, r["gt3d"], proj, eligible))
    require(rows and any(row[-1].any() for row in rows), "Missing clean Ex5")
    return tuple(np.concatenate(col) for col in zip(*rows))


def model_for(args, spec):
    path = args.controls / "checkpoints" / (spec[0] + ".pt")
    return Ex5GatedResidualCalibrator(d.strict_model(path, spec))


def metadata(spec, ledger):
    return dict(
        job=spec[0],
        control=ledger[spec[0]]["checkpoint_sha256"],
        reference=d.PIN,
        sources={
            p.name: digest(p, True)
            for p in (
                Path(__file__),
                Path(d.__file__),
                ROOT / "src/tab3_coach/web_runtime.py",
                ROOT / "scripts/diagnose_tab3_rep_causes.py",
                ROOT / "scripts/evaluate_tab3_phase7c_fsm_ablation.py",
                ROOT / "scripts/audit_tab3_ft1_cross_cadence.py",
            )
        },
    )


def step(model, opt, scaler, xb, yb, device):
    x, y = (torch.from_numpy(a).to(device) for a in (xb, yb))
    opt.zero_grad(set_to_none=True)
    with torch.autocast(device_type=device, enabled=device == "cuda"):
        pred = model(x)
    loss = (pred.float() - y).square().mean()
    require(torch.isfinite(loss).item(), "Nonfinite loss")
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    nn.utils.clip_grad_norm_(model.adapter.parameters(), 1.0, error_if_nonfinite=True)
    scaler.step(opt)
    scaler.update()
    return loss.item()


def train_job(spec, fit, args, folder, ledger, elapsed, device="cuda"):
    meta = metadata(spec, ledger)
    x, y, mask, gt, projected, eligible = arrays_for(fit, args.data)
    indices = np.flatnonzero(mask)
    np.savez_compressed(
        folder / "masks.npz",
        clean=mask,
        eligible=eligible,
        lengths=[len(r["lw"]) for r in fit if r["reps"][0]["exercise_id"] == 5],
    )
    seed = spec[4]
    torch.manual_seed(seed)
    model = model_for(args, spec).to(device).train()
    opt = torch.optim.AdamW(model.adapter.parameters(), lr=1e-3, weight_decay=1e-2)
    scaler = torch.cuda.amp.GradScaler(enabled=device == "cuda", init_scale=256)
    aug = BatchYawReplacement(projected, eligible, gt, seed, None)
    state_path = folder / "resume.pt"
    history = []
    if state_path.exists():
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        require(args.resume and state["meta"] == meta and state["device"] == device, "Resume drift")
        model.adapter.load_state_dict(state["adapter"])
        opt.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        history = state["history"]
        aug.rng.bit_generator.state = state["yaw_rng"]
        if spec[0] == "g1_c17_to_c18_s42" and not (args.out / "probe.json").exists():
            require(len(history) == 2, "Missing initial probe evidence")
            save(
                args.out / "probe.json",
                dict(
                    meta=meta,
                    steps=2,
                    loss=history[-1]["loss"],
                    passed=True,
                    device=device,
                    recovered=True,
                    peak_bytes=state["peak_bytes"],
                ),
            )
            if args.probe_only:
                return
    batches = (len(indices) + BATCH - 1) // BATCH
    for epoch in range(EPOCHS):
        order = np.random.default_rng([seed, epoch]).permutation(indices)
        for j, start in enumerate(range(0, len(order), BATCH)):
            ids = order[start : start + BATCH]
            key = sha256(ids.astype("<i8").tobytes()).hexdigest()
            pos = epoch * batches + j
            if pos < len(history):
                require(history[pos]["ids_sha256"] == key, "Resume order drift")
                continue
            require(elapsed() < d.LIMIT, "T4 time cap")
            xb, yb = x[ids], y[ids]
            before = aug.yaw_counts.copy()
            aug(ids, xb, yb)
            yaw = aug.yaw_counts - before
            require(yaw.sum() <= len(ids) // 4, "Yaw cap")
            loss = step(model, opt, scaler, xb, yb, device)
            history.append(
                dict(epoch=epoch + 1, samples=len(ids), yaw=yaw.tolist(), ids_sha256=key, loss=loss)
            )
            probe = len(history) == 2 and not (args.out / "probe.json").exists()
            if probe or j == batches - 1:
                require(
                    all(torch.isfinite(p).all() for p in model.adapter.parameters()), "Nonfinite adapter"
                )
                torch_save(
                    state_path,
                    dict(
                        meta=meta,
                        device=device,
                        adapter=model.adapter.state_dict(),
                        optimizer=opt.state_dict(),
                        scaler=scaler.state_dict(),
                        history=history,
                        peak_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else 0,
                        yaw_rng=aug.rng.bit_generator.state,
                    ),
                )
                save(folder / "sample_ledger.json", dict(yaws=YAWS, steps=history))
            if probe:
                save(
                    args.out / "probe.json",
                    dict(
                        meta=meta,
                        steps=2,
                        loss=loss,
                        passed=True,
                        device=device,
                        peak_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else 0,
                    ),
                )
                if args.probe_only:
                    return
        print(spec[0], epoch + 1, len(history), history[-1]["loss"], flush=True)
    require(
        len(history) == batches * EPOCHS
        and sum(s["samples"] for s in history) == len(indices) * EPOCHS
        and sum(sum(s["yaw"]) for s in history) > 0,
        "Budget mismatch",
    )
    torch_save(folder / "candidate.pt", dict(meta=meta, state_dict=model.cpu().eval().state_dict()))
    save(folder / "trained.json", dict(sha256=digest(folder / "candidate.pt"), steps=len(history)))


def extra_counts(events, refs):
    extras = [e for e in events if "gt_index" not in e]
    inside = sum(any(e["lo"] < r["hi"] and e["hi"] > r["lo"] for r in refs) for e in extras)
    return [inside, len(extras) - inside]


def evaluate_job(folder, spec, held, args, ledger, elapsed):
    meta = metadata(spec, ledger)
    candidate = model_for(args, spec)
    state = torch.load(folder / "candidate.pt", map_location="cpu", weights_only=True)
    require(state["meta"] == meta, "Wrong candidate")
    control = d.strict_model(args.controls / "checkpoints" / (spec[0] + ".pt"), spec)
    candidate.load_state_dict(state["state_dict"], strict=True)
    require(
        all(torch.equal(a, b) for a, b in zip(control.parameters(), candidate.base.parameters())),
        "Frozen control drift",
    )
    predictions, rows, arrays = {}, [], {}
    for rec in held:
        for tick in d.CADENCES:
            require(elapsed() < d.LIMIT, "Replay time cap")
            key = rec["video_id"] + "_" + tick
            pair = {}
            for arm, model in zip(d.ARMS, (control, candidate)):
                pair[arm], arrays[key + "_" + arm], arrays[key + "_ids"] = d.evaluate(
                    rec, tick, lambda x: d.cloud._predict_residual(model, x)
                )
            row = d.paired_row(rec, spec, tick, pair)
            if row["ex"] != 5:
                require(
                    arrays[key + "_control"].tobytes() == arrays[key + "_candidate"].tobytes()
                    and pair["control"] == pair["candidate"],
                    "Non-Ex5 drift: " + key,
                )
            row["extras"] = {a: extra_counts(pair[a]["events"], rec["reps"]) for a in d.ARMS}
            predictions[key] = pair
            rows.append(row)
    save(folder / "predictions.json", dict(rows=rows, predictions=predictions))
    np.savez_compressed(folder / "residuals.npz", **arrays)
    save(folder / "manifest.json", dict(meta=meta, sha256={k: digest(folder / k) for k in ARTIFACTS}))


def summarize(rows):
    result = d.summarize(rows)
    people = sorted({r["person"] for r in rows})
    dense = np.zeros((len(people), 3, 2, 2))
    for row in rows:
        dense[people.index(row["person"]), d.SEEDS.index(row["seed"])] += [
            row["extras"][a] for a in d.ARMS
        ]
    weights = np.random.default_rng(42).multinomial(len(people), [1 / len(people)] * len(people), 2000)
    diff = dense[:, :, 1] - dense[:, :, 0]
    for i, k in enumerate(("extra_inside_gt", "extra_outside_gt")):
        for j, arm in enumerate(d.ARMS):
            vals = dense[:, :, j, i].sum(0)
            result[arm][k] = float(vals.mean())
            result["seed_sd"][arm][k] = float(vals.std(ddof=1))
            for s, v in zip(d.SEEDS, vals):
                result["per_seed"][str(s)][arm][k] = int(v)
        ci = np.percentile(weights @ diff[:, :, i].mean(1), [2.5, 97.5])
        result["paired_delta_ci95"][k] = dict(valid=2000, interval=ci.tolist())
    return result


def gate(table):
    def better(cell):
        return cell["candidate"]["mae"] < cell["control"]["mae"]

    reasons = []
    cells = table["5/pooled"]
    people = cells["34ms"]["per_person"]
    if not better(cells["34ms"]) or sum(map(better, cells.values())) < 2:
        reasons.append("cadence")
    if len(people) != 8 or sum(map(better, people.values())) < 5:
        reasons.append("majority")
    for key, cells in table.items():
        for tick, cell in cells.items():
            c, a = cell["control"], cell["candidate"]
            if not key.startswith("5/"):
                if c != a or any(s["control"] != s["candidate"] for s in cell["per_seed"].values()):
                    reasons.append(f"{key}:{tick}:isolation")
                continue
            if key == "5/c17" and a["mae"] > c["mae"] + 0.5:
                reasons.append(f"{key}:{tick}:reverse")
            for metric in ("specificity", "balanced_accuracy", "all_f1", "clean_f1"):
                if c[metric] is None or a[metric] is None or a[metric] < c[metric]:
                    reasons.append(f"{key}:{tick}:{metric}")
    return reasons


def complete(folder, spec, ledger):
    if not (folder / "manifest.json").exists():
        return False
    require(
        read(folder / "manifest.json")
        == dict(meta=metadata(spec, ledger), sha256={k: digest(folder / k) for k in ARTIFACTS}),
        "Resume artifact drift",
    )
    return True


def collect(out, ids, ledger):
    rows, hashes = [], {}
    for spec in d.fit_jobs(ids):
        folder = out / spec[0]
        if not complete(folder, spec, ledger):
            return dict(status="HOLD", reasons=["incomplete grid"])
        hashes[spec[0]] = digest(folder / "manifest.json")
        data = read(folder / "predictions.json")["rows"]
        expected = {(v, t) for v in spec[-1] for t in d.CADENCES}
        require(
            len(data) == len(expected) == len({(r["video"], r["cadence"]) for r in data} & expected),
            "Incomplete replay",
        )
        for r in data:
            require(
                (r["job"], r["person"], r["dst"], r["seed"])
                == (spec[0], ids[r["video"]], spec[3], spec[4]),
                "Unpaired row",
            )
            require(all(sum(r["extras"][a]) == r[a][1] for a in d.ARMS), "Extra accounting")
            if r["ex"] != 5:
                require(r["control"] == r["candidate"] and not r["flips"], "Control drift")
        rows.extend(data)
    require(len(hashes) == 18 and len(rows) == 1170, "Incomplete grid")
    table = {
        f"{ex}/{dst}": {
            t: summarize(
                [r for r in rows if r["ex"] == ex and dst in ("pooled", r["dst"]) and r["cadence"] == t]
            )
            for t in d.CADENCES
        }
        for ex in range(1, 7)
        for dst in ("pooled", "c17", "c18")
    }
    reasons = gate(table)
    return dict(
        status="HOLD" if reasons else "PASS",
        reasons=reasons,
        table=table,
        rows=rows,
        safety=d.safety(),
        manifests=hashes,
        outer_scored=False,
        policy="B0",
        convention="destination camera. Extras inside if any GT overlap. Mean per seed.",
    )


def smoke(args, ids, bundle):
    specs = list(d.fit_jobs(ids))
    counts = {}
    for spec in specs[::3]:
        fit, held = d.partition(bundle, spec)
        x, y, clean, gt, proj, eligible = arrays_for(fit, args.data)
        counts[spec[0]] = int(clean.sum())
        ix = np.flatnonzero(eligible.any(1))[:BATCH]
        xb, yb = x[ix], y[ix]
        aug = BatchYawReplacement(proj, eligible, gt, spec[4], None)
        aug(ix, xb, yb)
        require(
            aug.replaced == BATCH // 4
            and np.array_equal(xb[:, :, 9:], x[ix, :, 9:])
            and np.allclose(yb + xb[:, -1, :9] * 180, gt[ix], atol=3e-5),
            "Yaw smoke",
        )
        model = model_for(args, spec).train()
        opt = torch.optim.AdamW(model.adapter.parameters(), lr=1e-3, weight_decay=1e-2)
        scaler = torch.cuda.amp.GradScaler(enabled=False)
        with torch.no_grad():
            t = torch.from_numpy(xb)
            require(torch.equal(model(t), model.base(t)), "Bad zero init")
        for _ in range(2):
            step(model, opt, scaler, xb, yb, "cpu")
        for ex in range(1, 7):
            rec = next((r for r in held if r["reps"][0]["exercise_id"] == ex), None)
            if rec is None:
                continue
            for tick in d.CADENCES:
                a, b = [
                    d.evaluate(rec, tick, lambda w: d.cloud._predict_residual(m, w))
                    for m in (model.base, model)
                ]
                require((a[1].tobytes() == b[1].tobytes()) == (ex != 5), "Gate isolation")
                if ex != 5:
                    require(a[0] == b[0], "B0 drift")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=d.cloud.DATA)
    parser.add_argument("--cache", type=Path, default=d.CACHE)
    parser.add_argument("--controls", type=Path, default=d.CONTROLS)
    parser.add_argument("--out", type=Path, default=ROOT / "results/phase7e/inner")
    parser.add_argument("--resume", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    for name in ("preflight", "smoke-test", "probe-only"):
        mode.add_argument("--" + name, action="store_true")
    args = parser.parse_args()
    cpu = args.preflight or args.smoke_test
    out = args.out
    require(
        not out.resolve().is_relative_to((ROOT / "models").resolve()), "Deployment directory forbidden"
    )
    out.mkdir(parents=True, exist_ok=True)
    clock = out / "elapsed.json"
    start = time.perf_counter()
    prior = read(clock)["seconds"] if clock.exists() else 0

    def elapsed():
        return prior + time.perf_counter() - start

    if not cpu:
        require(
            torch.cuda.is_available()
            and torch.cuda.device_count() == 1
            and "T4" in torch.cuda.get_device_name(0),
            "Expected one T4",
        )
        require(args.resume or not any(out.iterdir()), "Use --resume or fresh output")
        save(out / "gate.json", dict(status="HOLD", reasons=["incomplete"]))
    try:
        with TemporaryDirectory(dir=out.parent) as stage:
            ids, bundle, ledger = d.load_inputs(args, Path(stage))
        proof = dict(
            reference=d.PIN,
            views=len(bundle),
            controls=len(ledger),
            safety=d.safety(),
            phase4=6,
            masks_per_camera=15,
            outer_scored=False,
        )
        if args.smoke_test:
            proof["smoke_windows"] = smoke(args, ids, bundle)
        save(out / "preflight.json", proof)
        if cpu:
            print(proof)
            return
        first = next(d.fit_jobs(ids))
        if (out / "probe.json").exists():
            probe = read(out / "probe.json")
            require(
                probe["passed"]
                and probe["steps"] == 2
                and probe["device"] == "cuda"
                and probe["meta"] == metadata(first, ledger)
                and ((out / first[0] / "resume.pt").exists() or complete(out / first[0], first, ledger)),
                "Probe drift or missing state",
            )
            if args.probe_only:
                return
        for spec in d.fit_jobs(ids):
            folder = out / spec[0]
            folder.mkdir(exist_ok=True)
            if complete(folder, spec, ledger):
                continue
            fit, held = d.partition(bundle, spec)
            train_job(spec, fit, args, folder, ledger, elapsed)
            d.cloud.release_cuda()
            if args.probe_only:
                return
            evaluate_job(folder, spec, held, args, ledger, elapsed)
            save(clock, dict(seconds=elapsed()))
        result = collect(out, ids, ledger)
        require(elapsed() < d.LIMIT and (out / "probe.json").is_file(), "Budget or probe failure")
        save(out / "gate.json", result)
        print(result["status"], result["reasons"])
    finally:
        if not cpu:
            save(clock, dict(seconds=elapsed(), peak_bytes=torch.cuda.max_memory_allocated()))


if __name__ == "__main__":
    main()
