"""Phase 7d: frozen pixel-inner controls vs training-only yaw. No outer scoring."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import train_tab3_cloud as cloud
from scripts.tab3_aspect_ratio_inner import check_recordings, prepare_recording
from scripts.tab3_lunge_validation import BATCH, EPOCHS, SEEDS, fit_jobs, validate_plan
from scripts.tab3_multiview_validation import project_views, BatchYawReplacement, YAWS
from src.tab3_coach.ft1_checkpoint_onnx import score_ft1_rep
from src.tab3_coach.web_runtime import Ft1WebCoachAdapter

REFERENCE = ROOT / "splits/tab3_phase7d.json"
PIN = "8d32e473ccb1031182c056aeeb3dc6d8c2c35bd24305ddc7150e1b4c379653a9"
CONTROLS = ROOT / "results/2026-12-14/ft1_aspect_inner/kaggle_output/ft1_aspect_inner"
CACHE = ROOT / "results/2026-12-12/nb1/rehab24_gate_b_cache.zip"
CADENCES = {"34ms": 34, "native": None, "55ms": 55}
ARMS = ("control", "candidate")
LIMIT = 10800


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path, lf=False):
    data = path.read_bytes()
    return sha256(data.replace(b"\r\n", b"\n") if lf else data).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False, indent=2), encoding="utf8")
    tmp.replace(path)


def reference():
    require(digest(REFERENCE, True) == PIN, "Reference changed")
    ref = read(REFERENCE)
    local_lock = CONTROLS.parents[1] / "outer_checkpoint_fallback/locked_protocol.json"
    if local_lock.exists():
        require(read(local_lock)["source_sha256_lf"] == ref["phase4"], "Phase 4 lock drift")
    for group in ("phase4", "preprocessing"):
        for name, expected in ref[group].items():
            require(digest(ROOT / name, True) == expected, name)
    plan = ref["plan"]
    require(not plan["outer_test_scored"] and not plan["new_gpu_fits"], "Unexpected plan")
    ids = validate_plan(dict(plan, distinct_inner_fits_cap=18, test_scored=False),
                        cloud.SPLITS.read_bytes().replace(b"\r\n", b"\n"))
    require(len(ids) == 65 and len(ref["phase4"]) == 6, "Roster or lock drift")
    return ref, ids


def strict_model(path, spec):
    import torch
    state = torch.load(path, map_location="cpu", weights_only=True)
    job, _, src, dst, seed, fit, held = spec
    for key, value in dict(job=job, src=src, dst=dst, seed=seed, fit_ids=fit, validation_ids=held).items():
        require(state[key] == value, f"{job}: {key}")
    model = cloud.build_model("residual_mlp")
    model.load_state_dict(state["state_dict"], strict=True)
    require(all(torch.isfinite(p).all() for p in model.parameters()), "Nonfinite weights")
    return model.eval()


def controls(folder, ref, ids, strict=True):
    entries = {}
    for name, expected in ref["ledgers"].items():
        path = folder / name
        require(digest(path, True) == expected, f"Control ledger drift: {name}")
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        require(len(rows) == 18, "Incomplete controls")
        for row in rows:
            entries.setdefault(row["job"], {}).update(row)
    for spec in fit_jobs(ids):
        job, group, src, dst, seed, fit, held = spec
        row = entries[job]
        require((tuple(row["held_group"]), row["src"], row["dst"], row["seed"],
                 row["fit_ids"], row["validation_ids"]) == spec[1:], f"Control split: {job}")
        path = folder / "checkpoints" / (job + ".pt")
        require(digest(path) == row["checkpoint_sha256"], f"Control SHA: {job}")
        if strict:
            strict_model(path, spec)
    return entries


def verify_archive(z, expected, ext, dest=None):
    names = [n for n in z.namelist() if n.endswith(ext)]
    require(sorted(names) == sorted(expected), f"Wrong {ext} inventory")
    for name in names:
        raw = z.read(name)
        require(sha256(raw).hexdigest() == expected[name], name)
        if dest:
            require(Path(name).name == name, "Nested cache")
            (dest / name).write_bytes(raw)


def load_inputs(args, stage):
    ref, ids = reference()
    try:
        import torch
    except ImportError:
        if not (args.preflight or args.smoke_test):
            raise
        torch = None
    if torch:
        torch.set_num_threads(1)
    ledger = controls(args.controls, ref, ids, strict=torch is not None)
    require(digest(args.data / "Segmentation.csv", True) == ref["segmentation"], "Annotation drift")
    with ZipFile(args.data / "3d_joints.zip") as z:
        verify_archive(z, ref["mocap"], ".npy")
    cache = args.cache
    if cache.is_file():
        with ZipFile(cache) as z:
            verify_archive(z, ref["cache"], ".npz", stage)
        cache = stage
    else:
        require({p.name: digest(p) for p in cache.glob("*.npz")} == ref["cache"], "Cache drift")
    bundle = cloud._load_source_bundle("gate_b", args.data, cache, with_training_windows=False)
    check_recordings(bundle, ids)
    require(len(bundle) == len(ref["dimensions"]) == 130, "Incomplete views")
    for key, rec in bundle.items():
        dims = ref["dimensions"]["/".join(key)]["width_height"]
        require(len(dims) == 2 and min(dims) > 0, "Bad dimensions")
        _, rec["conf"], rec["pixel"], rec["win"], rec["tgt"] = prepare_recording(rec, cache, dims)
        require(np.isfinite(rec["win"]).all() and np.isfinite(rec["tgt"]).all(), str(key))
    for spec in fit_jobs(ids):
        fit, held = partition(bundle, spec)
        n = sum(int(np.count_nonzero(r["lw"])) for r in fit)
        expected = ledger[spec[0]]
        require(n * EPOCHS == expected["samples"] and
                ((n+BATCH-1)//BATCH)*EPOCHS == expected["steps"] and
                sum(len(r["reps"]) for r in held) == expected["rep_count"], spec[0])
    print("6 LF locks, 18 controls, 130 views, 15 masked/camera, budgets OK. Strict Torch:", bool(torch))
    return ids, bundle, ledger


def partition(bundle, spec):
    _, group, src, dst, _, fit, held = spec
    train = [bundle[v, src] for v in fit]
    val = [bundle[v, dst] for v in held]
    cloud.validate_fold(train, val)
    require(src != dst and all(r["camera"] == src and r["person_id"] not in group for r in train)
            and all(r["camera"] == dst and r["person_id"] in group for r in val), "Camera/group leak")
    return train, val


def projection(rec, archive):
    ex = rec["reps"][0]["exercise_id"]
    n = len(rec["valid"])
    if ex not in (4, 5):
        return np.zeros((n, 4, 9), np.float32), np.zeros((n, 4), bool)
    with archive.open(f"Ex{ex}/{rec['video_id']}-30fps.npy") as f:
        xyz = np.load(f, allow_pickle=False)[:n]
    return project_views(xyz, rec["valid"] & (rec["lw"] > 0))


def arrays_for(fit, data):
    with ZipFile(data / "3d_joints.zip") as archive:
        projected, eligible = zip(*(projection(r, archive) for r in fit))
    return (*(np.concatenate([r[k] for r in fit]) for k in ("win", "tgt", "lw", "gt3d")),
            np.concatenate(projected), np.concatenate(eligible))


def safety():
    cobb_adapter = Ft1WebCoachAdapter(None, None, 5, cobb_deg=40)
    for _ in range(2):
        out = cobb_adapter.coach.update(np.ones(9)*90)
        require(out["safety_tier"] == "SPECIALIST_REFERRAL_ADVISORY"
                and not out["exercise_locked"]
                and cobb_adapter.coach.safety["acknowledgement_required"], "Safety regression")
        cobb_adapter.reset()
    blocked_adapter = Ft1WebCoachAdapter(None, None, 5, film_scope_status="CHEST_INCOMPLETE")
    for _ in range(2):
        require(blocked_adapter.coach.update(np.ones(9)*90)["forward_blocked"], "Safety regression")
        blocked_adapter.reset()
    return True


def evaluate(rec, tick, predict):
    from scripts import diagnose_tab3_rep_causes as p0
    from scripts.evaluate_tab3_phase7c_fsm_ablation import clean_events, measure
    refs = rec["reps"]
    ex = refs[0]["exercise_id"]
    ids = np.asarray(p0.cad._sample_indices(len(rec["valid"]), CADENCES[tick]))
    ids = ids[rec["valid"][ids]]
    pixel = rec["pixel"][ids]
    windows = p0.cad._build_windows_batched(pixel, rec["conf"][ids], ex, pad_mode="edge")
    delta = predict(windows)
    require(delta.shape == pixel.shape and np.isfinite(delta).all(), "Invalid prediction")
    angles = np.clip(pixel + 0.5 * delta, 0, 180)
    angles[:, 8] = pixel[:, 8]
    events, _ = p0.trace(ex, angles, pixel, ids, p0.FT)
    events = clean_events(events, refs)
    matched = {e["gt_index"]: e["correctness"] for e in events if "gt_index" in e}
    labels = []
    for i, rep in enumerate(refs):
        lo, hi = np.searchsorted(ids, [rep["lo"], rep["hi"]])
        score = score_ft1_rep(ex, pixel[lo:hi], angles[lo:hi], rep["subtype"])
        require(score is not None, "Missing rep support")
        labels.append([rep["correctness"], rep["mocap_erroneous"], int(score["correct"]), matched.get(i)])
    return dict(counts=measure(events, refs), labels=labels, events=events), delta, ids


def paired_row(rec, spec, tick, outputs):
    row = dict(job=spec[0], video=rec["video_id"], person=rec["person_id"], dst=rec["camera"],
               ex=rec["reps"][0]["exercise_id"], seed=spec[4], cadence=tick)
    for arm in ARMS:
        result = outputs[arm]
        counts = result["counts"]
        # TN FP FN TP for fixed all/clean intervals and the common matched subset.
        cms = np.zeros((3, 4), dtype=int)
        for i, (truth, masked, pred, event) in enumerate(result["labels"]):
            cms[0, 2*truth+pred] += 1
            if not masked:
                cms[1, 2*truth+pred] += 1
                if all(outputs[a]["labels"][i][3] is not None for a in ARMS):
                    cms[2, 2*truth+event] += 1
        row[arm] = [abs(counts["GT"]-counts["predicted"]), counts["extra"], counts["missed"],
                    *cms.flatten().tolist()]
    row["flips"] = [[i, a[0], a[1], a[2], b[2], a[3], b[3]]
                    for i, (a, b) in enumerate(zip(*(outputs[k]["labels"] for k in ARMS)))
                    if a[2:] != b[2:]]
    return row


METRICS = ("mae", "extra", "missed", "all_f1", "clean_f1", "specificity", "balanced_accuracy")


def values(total, n):
    def macro(i):
        tn, fp, fn, tp = np.moveaxis(total[..., i:i+4], -1, 0)
        return tn/np.maximum(1, 2*tn+fp+fn) + tp/np.maximum(1, 2*tp+fp+fn)
    tn, fp, fn, tp = np.moveaxis(total[..., 11:], -1, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        sp = tn/(tn+fp)
        return np.stack([total[..., 0]/n, total[..., 1], total[..., 2],
                         macro(3), macro(7), sp, (sp+tp/(tp+fn))/2], axis=-1)


def comparison(matrix):
    return {a: {k: float(x) if np.isfinite(x) else None for k, x in zip(METRICS, v)}
            for a, v in zip(ARMS, matrix)}


def summarize(rows):
    people = sorted({r["person"] for r in rows})
    dense = np.zeros((len(people), 3, 2, 15))
    n = np.zeros((len(people), 3, 1))
    for r in rows:
        i, j = people.index(r["person"]), SEEDS.index(r["seed"])
        dense[i, j] += [r[a] for a in ARMS]
        n[i, j] += 1
    require(np.all(n > 0), "Unpaired seeds")
    seeds = values(dense.sum(0), n.sum(0))
    result = comparison(seeds.mean(0))
    result["seed_sd"] = comparison(seeds.std(0, ddof=1))
    result["per_seed"] = {str(s): comparison(x) for s, x in zip(SEEDS, seeds)}
    result["per_person"] = {p: comparison(x) for p, x in zip(people, values(dense, n).mean(1))}
    weights = np.random.default_rng(42).multinomial(len(people), [1/len(people)]*len(people), 2000)
    boot = values(np.tensordot(weights, dense, axes=1), np.tensordot(weights, n, axes=1)).mean(1)
    result["paired_delta_ci95"] = {}
    for k, diff in zip(METRICS, (boot[:, 1]-boot[:, 0]).T):
        finite = diff[np.isfinite(diff)]
        result["paired_delta_ci95"][k] = dict(valid=len(finite), interval=(
            np.percentile(finite, [2.5, 97.5]).tolist() if len(finite) else None))
    return result


def gate(table):
    reasons = []

    def improved(s):
        return s["candidate"]["mae"] < s["control"]["mae"]

    for key in ("4/c18", "5/pooled"):
        cells = table[key]
        primary = cells["34ms"]
        people = primary["per_person"]
        if not improved(primary) or sum(map(improved, cells.values())) < 2:
            reasons.append(key + ":cadence")
        if sum(map(improved, people.values())) * 2 <= len(people):
            reasons.append(key + ":majority")
    for key, cells in table.items():
        for tick, cell in cells.items():
            c, a = cell["control"], cell["candidate"]
            for k in ("extra", "specificity", "balanced_accuracy", "all_f1", "clean_f1", "mae"):
                if k == "mae" and key[0] in "45":
                    continue
                if c[k] is None or a[k] is None or (a[k] > c[k] if k in ("extra", "mae") else a[k] < c[k]):
                    reasons.append(f"{key}:{tick}:{k}")
    return reasons


def report(rows, ids):
    expected = {(job, v, tick) for job, *_, held in fit_jobs(ids) for v in held for tick in CADENCES}
    require(len(rows) == len(expected) and {(r["job"], r["video"], r["cadence"]) for r in rows}
            == expected, "Incomplete paired rows")
    table = {}
    for ex in range(1, 7):
        for dst in ("c18", "c17", "pooled"):
            table[f"{ex}/{dst}"] = {tick: summarize([r for r in rows if r["ex"] == ex
                and r["cadence"] == tick and dst in ("pooled", r["dst"])]) for tick in CADENCES}
    reasons = gate(table)
    folds = {}
    for _, group, _, _, _, _, _ in fit_jobs(ids):
        for excluded in group:
            if excluded in folds:
                continue
            subset = [r for r in rows if r["person"] in group and r["person"] != excluded]
            folds[excluded] = {tick: summarize([r for r in subset if r["cadence"] == tick])
                               for tick in CADENCES}
    return dict(status="HOLD" if reasons else "PASS", reasons=reasons, safety=safety(),
                reference=PIN, outer_scored=False, policy="B0", table=table,
                inner_by_excluded_subject=folds,
                convention="dst=c18 means c17 to c18. Each validation view once per seed. "
                           "Fixed GT intervals with subtype for all/clean F1. Common clean B0 "
                           "matches for specificity and balanced accuracy. CIs resample people.",
                flip_schema="rep_index,truth,masked,control,candidate,matched_control,matched_candidate",
                rows=rows)


def smoke(ids, bundle, data):
    import io
    safety()
    specs = list(fit_jobs(ids))
    checked = 0
    for spec in specs[::3]:
        fit, held = partition(bundle, spec)
        for ex in (4, 5):
            r = next(v for v in fit if v["reps"][0]["exercise_id"] == ex)
            x, y, w, gt, proj, eligible = arrays_for([r], data)
            idx = np.flatnonzero(eligible.any(1))[:BATCH]
            aug = BatchYawReplacement(proj, eligible, gt, spec[4], io.StringIO())
            xb, yb = x[idx], y[idx]
            aug(idx, xb, yb)
            require(0 < aug.replaced <= len(idx)//4 and np.array_equal(xb[:, :, 9:], x[idx, :, 9:]),
                    "Invalid yaw or confidence")
            require(np.allclose(yb + xb[:, -1, :9]*180, gt[idx], atol=3e-5), "Target mismatch")
            checked += 1
    print("Yaw smoke OK:", checked)



def torch_save(path, state):
    import torch
    tmp = path.with_suffix(".pending")
    torch.save(state, tmp)
    tmp.replace(path)


def train_job(spec, fit, args, folder, ledger, elapsed, *, device="cuda"):
    """Mirror frozen AdamW schedule. Resume the probe inside epoch one with unchanged dropout."""
    import torch
    job, _, src, dst, seed, train_ids, val_ids = spec
    x, y, w, gt, projected, eligible = arrays_for(fit, args.data)
    clean = np.flatnonzero(w > 0)
    require(eligible.any() and not eligible[w <= 0].any(), "Mask drift")
    np.savez_compressed(folder/"masks.npz", lengths=[len(r["lw"]) for r in fit], clean=w,
                        eligible=eligible, **{r["video_id"]: r["valid"] for r in fit})
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = cloud.build_model("residual_mlp").to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    aug = BatchYawReplacement(projected, eligible, gt, seed, None)
    state_path = folder/"resume.pt"
    meta = dict(job=job, src=src, dst=dst, seed=seed, fit_ids=train_ids, validation_ids=val_ids,
                pin=PIN, code=digest(Path(__file__), True), control=ledger[job]["checkpoint_sha256"])
    history = []
    if state_path.exists():
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        require(state["meta"] == meta and args.resume, "Resume mismatch")
        model.load_state_dict(state["model"], strict=True)
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        history = state["history"]
        aug.rng.bit_generator.state = state["yaw_rng"]
        torch.set_rng_state(state["cpu_rng"])
        if device == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"])
    skip = len(history)
    if args.probe_only and skip >= 2:
        require(read(args.out/"probe.json")["passed"], "Failed probe")
        return
    if skip == ledger[job]["steps"] and (folder/"trained.json").exists():
        require(digest(folder/"candidate.pt") == read(folder/"trained.json")["sha256"], "Candidate drift")
        return
    for epoch in range(EPOCHS):
        order = np.random.permutation(clean)
        batches = (len(order)+BATCH-1)//BATCH
        if skip >= batches:
            skip -= batches
            continue
        for start in range(0, len(order), BATCH):
            if skip:
                skip -= 1
                continue
            require(elapsed() < LIMIT, "T4 time cap")
            ids = order[start:start+BATCH]
            t0 = time.perf_counter()
            xb, yb = x[ids], y[ids]
            before = aug.yaw_counts.copy()
            aug(ids, xb, yb)
            yaw = aug.yaw_counts - before
            require(yaw.sum() <= len(ids)//4, "Replacement cap")
            xt, yt, wt = (torch.from_numpy(v).to(device) for v in (xb, yb, w[ids]))
            loss = (((model(xt)-yt)**2).mean(dim=1)*wt).sum()/wt.sum().clamp_min(1)
            require(torch.isfinite(loss).item(), "Nonfinite loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            history.append(dict(epoch=epoch+1, samples=len(ids), yaw=yaw.tolist(),
                                ids_sha256=sha256(ids.astype("<i8").tobytes()).hexdigest()))
            if len(history) == 2 and (args.probe_only or not (args.out/"probe.json").exists()):
                if device == "cuda":
                    torch.cuda.synchronize()
                projected_seconds = elapsed() + (time.perf_counter()-t0)*sum(v["steps"] for v in ledger.values())
                save(args.out/"probe.json", dict(job=job, steps=2, projected_seconds=projected_seconds,
                    passed=projected_seconds <= LIMIT, loss=loss.item(),
                    peak_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else 0))
                require(projected_seconds <= LIMIT, "Projected budget exceeded")
                if args.probe_only:
                    break
        if not args.probe_only:
            sched.step()
        torch_save(state_path, dict(meta=meta, model=model.state_dict(), optimizer=opt.state_dict(),
                    scheduler=sched.state_dict(), history=history, yaw_rng=aug.rng.bit_generator.state,
                    cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state() if device == "cuda" else None))
        save(folder/"sample_ledger.json", dict(yaws=YAWS, steps=history))
        print(job, epoch+1, len(history), loss.item(), flush=True)
        if args.probe_only:
            return
    require(len(history) == ledger[job]["steps"] and sum(r["samples"] for r in history) ==
            ledger[job]["samples"] and sum(sum(r["yaw"]) for r in history) > 0, "Fit budget mismatch")
    torch_save(folder/"candidate.pt", dict(**meta, state_dict=model.cpu().eval().state_dict()))
    save(folder/"trained.json", dict(sha256=digest(folder/"candidate.pt")))


ARTIFACTS = ("candidate.pt", "masks.npz", "sample_ledger.json", "predictions.json", "residuals.npz")


def complete(folder, spec, ledger):
    if not (folder/"manifest.json").exists():
        return False
    manifest = read(folder/"manifest.json")
    require(manifest["job"] == spec[0] and manifest["code"] == digest(Path(__file__), True)
            and manifest["reference"] == PIN and manifest["control"] == ledger[spec[0]]
            and manifest["sha256"] == {k: digest(folder/k) for k in ARTIFACTS}, "Resume artifact drift")
    return True


def evaluate_job(folder, spec, held, args, ledger, elapsed):
    job = spec[0]
    models = [strict_model(args.controls/"checkpoints"/(job+".pt"), spec),
              strict_model(folder/"candidate.pt", spec)]
    predictions, rows, arrays = {}, [], {}
    for rec in held:
        require(elapsed() < LIMIT, "Time cap during replay")
        for tick in CADENCES:
            key = rec["video_id"] + "_" + tick
            pair = {}
            for arm, model in zip(ARMS, models):
                pair[arm], arrays[key+"_"+arm], arrays[key+"_ids"] = evaluate(
                    rec, tick, lambda x: cloud._predict_residual(model, x))
            predictions[key] = pair
            rows.append(paired_row(rec, spec, tick, pair))
    save(folder/"predictions.json", dict(rows=rows, predictions=predictions))
    np.savez_compressed(folder/"residuals.npz", **arrays)
    save(folder/"manifest.json", dict(job=job, control=ledger[job], reference=PIN,
         code=digest(Path(__file__), True), sha256={k: digest(folder/k) for k in ARTIFACTS}))


def collect(out, ids, ledger):
    rows, hashes = [], {}
    for spec in fit_jobs(ids):
        folder = out/spec[0]
        if complete(folder, spec, ledger):
            rows.extend(read(folder/"predictions.json")["rows"])
            hashes[spec[0]] = digest(folder/"manifest.json")
    result = report(rows, ids) if len(hashes) == 18 else dict(status="HOLD", reasons=["incomplete grid"])
    return dict(**result, manifests=hashes)



def main():
    from tempfile import TemporaryDirectory
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=cloud.DATA)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--controls", type=Path, default=CONTROLS)
    parser.add_argument("--out", type=Path, default=ROOT/"results/phase7d/inner")
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    parser.add_argument("--resume", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--smoke-test", action="store_true")
    mode.add_argument("--probe-only", action="store_true")
    args = parser.parse_args()
    cpu = args.preflight or args.smoke_test
    if not cpu:
        import torch
        require(torch.cuda.is_available() and torch.cuda.device_count() == 1 and
                "T4" in torch.cuda.get_device_name(0), "Expected one CUDA T4")
    args.out.mkdir(parents=True, exist_ok=True)
    clock = args.out/"elapsed.json"
    started = time.perf_counter()
    previous = max(read(clock)["seconds"] if clock.exists() else 0,
                   float(os.environ.get("PHASE7D_SPENT_SECONDS", "0")))

    def elapsed():
        return previous + time.perf_counter()-started

    if not cpu:
        require(args.resume or not any(args.out.iterdir()), "Use --resume")
        if (args.out/"probe.json").is_file():
            require(read(args.out/"probe.json")["passed"], "Previous probe failed")
        save(args.out/"gate.json", dict(status="HOLD", reasons=["incomplete"]))
    try:
        with TemporaryDirectory(dir=args.out.parent) as stage:
            ids, bundle, ledger = load_inputs(args, Path(stage))
        safety()
        if args.smoke_test:
            smoke(ids, bundle, args.data)
            try:
                import torch
            except ImportError:
                print("Torch forward skipped; SHA-verified controls only")
            else:
                spec = next(fit_jobs(ids))
                model = strict_model(args.controls/"checkpoints"/(spec[0]+".pt"), spec)
                _, held = partition(bundle, spec)
                for tick in CADENCES:
                    out, _, _ = evaluate(held[0], tick, lambda x: cloud._predict_residual(model, x))
                    save(args.out/("smoke_"+tick+".json"), out)
                print("Control FT-1 smoke: 3 cadences")
        save(args.out/"preflight.json", dict(reference=PIN, controls=len(ledger), views=len(bundle),
             phase4=6, masks_per_camera=15, smoke=args.smoke_test, strict_load="torch" in sys.modules))
        if cpu:
            return
        for spec in fit_jobs(ids):
            if spec[4] not in args.seeds:
                continue
            folder = args.out/spec[0]
            if complete(folder, spec, ledger):
                continue
            if args.probe_only and (args.out/"probe.json").exists():
                return
            folder.mkdir(exist_ok=True)
            fit, held = partition(bundle, spec)
            train_job(spec, fit, args, folder, ledger, elapsed)
            cloud.release_cuda()
            if args.probe_only:
                return
            evaluate_job(folder, spec, held, args, ledger, elapsed)
            save(clock, dict(seconds=elapsed()))
            require(elapsed() < LIMIT, "Time cap")
        result = collect(args.out, ids, ledger)
        require(elapsed() < LIMIT, "Time cap")
        save(args.out/"gate.json", result)
        print(result["status"], result["reasons"])
    finally:
        if not cpu:
            save(clock, dict(seconds=elapsed()))


if __name__ == "__main__":
    main()
