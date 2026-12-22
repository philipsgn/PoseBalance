"""Exploratory Branch 5C AC session. No model changes or inferred participant labels."""
import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, stdev, variance


def number(raw):
    x = float(raw)
    if not math.isfinite(x):
        raise ValueError("Nonfinite observation")
    return x


def quantile(xs, q):
    ordered = sorted(xs)
    index = (len(xs) - 1) * q
    i = int(index)
    return ordered[i] + (index-i) * (ordered[math.ceil(index)] - ordered[i])


def stats(xs):
    return dict(n=len(xs), mean=mean(xs), median=median(xs),
                sd=stdev(xs) if len(xs) > 1 else None,
                iqr=quantile(xs, .75) - quantile(xs, .25), p95=quantile(xs, .95))


def agreement(diffs):
    bias = mean(diffs)
    gap = 1.96 * stdev(diffs) if len(diffs) > 1 else None
    return dict(n=len(diffs), bias=bias, limits95=None if gap is None else [bias-gap, bias+gap])


def repeatability(groups):
    # A single paired contrast per participant avoids treating all scan pairs as independent.
    ids = sorted(groups)
    series = [groups[k] for k in ids]
    if len(ids) < 2 or min(map(len, series)) < 2:
        raise ValueError("At least two people and two scans each required")
    sem = math.sqrt(mean(variance(x) for x in series))
    n, k = len(ids), len(series[0])
    icc = None
    if all(len(x) == k for x in series):
        means = list(map(mean, series))
        grand = mean(means)
        cols = list(map(mean, zip(*series)))
        msr = k * variance(means)
        mse = sum((v - m - c + grand)**2 for row, m in zip(series, means)
                  for v, c in zip(row, cols)) / ((n-1)*(k-1))
        denom = msr + (k-1)*mse
        if denom > 0:
            icc = (msr-mse)/denom
    return dict(people={p: stats(groups[p]) for p in ids}, sem=sem,
                df=sum(len(x)-1 for x in series), mdc95=1.96*math.sqrt(2)*sem,
                ba_scan2_minus_scan1=agreement([x[1]-x[0] for x in series]),
                icc31_descriptive=icc)


def latency(rows, synthetic):
    output = {}
    for row in rows:
        if row["tab"] not in ("1", "3") or row["model"] not in ("Full", "Lite"):
            raise ValueError("Unknown tab/model")
        if row["accepted"] not in ("0", "1") or row["full_path"] not in ("0", "1"):
            raise ValueError("Invalid quality flags")
        if row["full_path"] == "1" and row["accepted"] != "1":
            raise ValueError("Contradictory full path")
        if min(number(row[k]) for k in ("server_ms", "capture_to_paint_proxy_ms")) < 0:
            raise ValueError("Negative latency")
    for tab in ("1", "3"):
        for model in ("Full", "Lite"):
            subset = [r for r in rows if r["tab"] == tab and r["model"] == model]
            if not subset:
                continue
            valid = [r for r in subset if r["full_path"] == "1"]
            def measures(batch):
                return {k: stats([number(r[k]) for r in batch])
                        for k in ("server_ms", "capture_to_paint_proxy_ms")}
            values = measures(subset)
            s = values["server_ms"]
            ok = s["median"] < 35 and s["mean"] < 35 and s["p95"] < 45
            output[tab+model] = dict(all_pass1=values, full_path=measures(valid) if valid else None,
                                     timing_pass=ok, gate_pass=ok if valid and not synthetic and model=="Full" else None,
                                     observe_lite_once=bool(valid and not synthetic and model=="Full" and not ok))
    return output


def analyze(folder, synthetic=False):
    def load(name, unique):
        path = folder / (("SYNTHETIC_" if synthetic else "") + name + ".csv")
        with path.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        keys = [tuple(r[k] for k in unique) for r in rows]
        if not rows or len(keys) != len(set(keys)) or any(not all(k) for k in keys):
            raise ValueError("Missing or duplicate keys in " + name)
        return rows

    scans = load("tab1_scans", ["participant", "scan_index"])
    reps = load("tab3_reps", ["participant", "exercise"])
    times = load("latency_summary", ["tab", "model", "participant", "session", "frame"])
    hashes = {r["ui_commit"] for r in times}
    if len(hashes) != 1 or (not synthetic and not re.fullmatch("[0-9a-f]{40}", next(iter(hashes)))):
        raise ValueError("Expected a single UI commit")
    if any(r["power"] != "AC" or r["source"] != ("SYNTHETIC" if synthetic else "REAL") for r in times):
        raise ValueError("Mixed source or non-AC")
    people = {r["participant"] for r in scans}
    if len(people) != 3 or any(r["participant"] not in people for r in reps+times):
        raise ValueError("Expected three development participants")
    metrics = {}
    for field in ("shd_norm", "phd_norm", "trunk_tilt"):
        groups = defaultdict(dict)
        for row in scans:
            index = int(row["scan_index"])
            if index in groups[row["participant"]]:
                raise ValueError("Duplicate scan index")
            groups[row["participant"]][index] = number(row[field])
        if any(len(g)<5 or sorted(g)!=list(range(1,len(g)+1)) for g in groups.values()):
            raise ValueError("Require consecutive scans 1..m with m >= 5")
        metrics[field] = repeatability({p: [g[i] for i in sorted(g)] for p,g in groups.items()})
    diffs = defaultdict(dict)
    for r in reps:
        system, manual = int(r["system_count"]), int(r["self_count"])
        if min(system, manual) < 0:
            raise ValueError("Negative count")
        diffs[r["exercise"]][r["participant"]] = system-manual
    if set(diffs) != {"Arm V-W", "Squats"} or any(set(g)!=people for g in diffs.values()):
        raise ValueError("Incomplete exercise pairs")
    timings = latency(times, synthetic)
    for tab in ("1", "3"):
        reports = [r for r in times if r["tab"] == tab and r["model"] == "Full"]
        if {r["participant"] for r in reports if r["full_path"] == "1"} != people:
            timings.setdefault(tab+"Full", {}).update(gate_pass=None, observe_lite_once=False,
                                                     missing_full_path=True)
    return dict(scope="KHÁM PHÁ · SEM/MDC95 của quy trình đo trên 3 người nhóm phát triển. ICC mô tả.",
                synthetic=synthetic, ui_commit=next(iter(hashes)), scans=metrics,
                reps_system_minus_self={k:dict(deltas=v, ba=agreement(list(v.values()))) for k,v in diffs.items()},
                latency=timings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()
    print(json.dumps(analyze(args.folder, args.synthetic), ensure_ascii=False, allow_nan=False, indent=2))
