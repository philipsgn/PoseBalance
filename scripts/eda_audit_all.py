"""Unified Deep EDA & Deterministic Split Audit across Scoliosis1K, AASCE, and REHAB24-6."""

from __future__ import annotations

import csv
import io
import json
import pickle
import re
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "dataset"
SPLITS_DIR = ROOT / "splits"


def _severity_bucket(cobb_max: float) -> str:
    if cobb_max < 10.0:
        return "normal_lt10"
    if cobb_max < 25.0:
        return "mild_10_25"
    if cobb_max < 40.0:
        return "moderate_25_40"
    return "severe_ge40"


def _extract_aasce_patient_id(filename: str) -> str:
    """Group multiple radiographs of the same study/patient (e.g. 'sunhl-1th-02-Jan-2017-162 A AP.jpg')."""
    stem = Path(filename).stem
    # Match prefix before visit letter suffix (' A AP', ' B AP', ' C AP2', etc.)
    m = re.match(r"^(sunhl-\d+th-\d+-[A-Za-z]+-\d+-\d+)\b", stem)
    if m:
        return m.group(1)
    # Fallback: take everything before ' A '/' B '/... ' AP'
    return stem.split(" ")[0]


def audit_scoliosis1k() -> dict[str, Any]:
    s_base = DATASET_DIR / "Scoliosis1k" / "extracted"
    pkl_root = s_base / "Scoliosis1K-pose-pkl"
    raw_root = s_base / "Scoliosis1K-pose-raw"
    official_split_path = SPLITS_DIR / "Scoliosis1K_118.json"

    split_data = json.loads(official_split_path.read_text(encoding="utf-8"))
    train_ids = [str(x) for x in split_data["TRAIN_SET"]]
    test_ids = [str(x) for x in split_data["TEST_SET"]]
    overlap = sorted(set(train_ids) & set(test_ids))

    local_dirs = sorted([p.name for p in pkl_root.iterdir() if p.is_dir()])
    split_union = set(train_ids) | set(test_ids)
    missing_local = sorted(split_union - set(local_dirs))
    extra_local = sorted(set(local_dirs) - split_union)

    id_to_label: dict[str, str] = {}
    shapes = Counter()
    dtypes = Counter()
    nan_files = 0
    inf_files = 0
    zero_frame_total = 0
    total_frames = 0
    x_min, x_max = float("inf"), float("-inf")
    y_min, y_max = float("inf"), float("-inf")
    c_min, c_max = float("inf"), float("-inf")
    conf_gt_1_count = 0
    low_conf_frames = 0
    raw_json_mismatch = 0

    for idx_i, sid in enumerate(local_dirs):
        s_dir = pkl_root / sid
        label_dirs = [c for c in s_dir.iterdir() if c.is_dir()]
        assert len(label_dirs) == 1, f"{sid}: unexpected label dirs {label_dirs}"
        label = label_dirs[0].name
        id_to_label[sid] = label

        pkl_file = label_dirs[0] / "000_180" / "000_180.pkl"
        with open(pkl_file, "rb") as f:
            arr = np.asarray(pickle.load(f))
        shapes[str(arr.shape)] += 1
        dtypes[str(arr.dtype)] += 1

        if np.isnan(arr).any():
            nan_files += 1
        if np.isinf(arr).any():
            inf_files += 1

        total_frames += arr.shape[0]
        frame_sums = np.abs(arr[:, :, :2]).sum(axis=(1, 2))
        zero_frame_total += int((frame_sums == 0).sum())
        low_conf_frames += int((arr[:, :, 2].mean(axis=1) < 0.3).sum())

        x_min = min(x_min, float(arr[:, :, 0].min()))
        x_max = max(x_max, float(arr[:, :, 0].max()))
        y_min = min(y_min, float(arr[:, :, 1].min()))
        y_max = max(y_max, float(arr[:, :, 1].max()))
        c_min = min(c_min, float(arr[:, :, 2].min()))
        c_max = max(c_max, float(arr[:, :, 2].max()))
        conf_gt_1_count += int((arr[:, :, 2] > 1.0).sum())

        # Cross-check first 20 sequences frame 0 against raw JSON
        if idx_i < 20 and raw_root.exists():
            raw_json = raw_root / sid / label / "000_180" / "00000.json"
            if raw_json.exists():
                jdata = json.loads(raw_json.read_text(encoding="utf-8"))
                people = jdata.get("people", [])
                if people:
                    kp = np.asarray(people[0]["pose_keypoints_2d"], dtype=np.float64).reshape(-1, 3)
                    if not np.allclose(arr[0], kp, atol=1e-4):
                        raw_json_mismatch += 1

    train_counts = dict(Counter(id_to_label[sid] for sid in train_ids if sid in id_to_label))
    test_counts = dict(Counter(id_to_label[sid] for sid in test_ids if sid in id_to_label))
    all_counts = dict(Counter(id_to_label.values()))

    n_train = sum(train_counts.values())
    n_classes = len(train_counts)
    train_class_weights = {
        cls: round(n_train / (n_classes * cnt), 4) for cls, cnt in sorted(train_counts.items())
    }

    return {
        "official_split_file": str(official_split_path.relative_to(ROOT)),
        "train_count": len(train_ids),
        "test_count": len(test_ids),
        "train_test_id_overlap": len(overlap),
        "local_sequence_count": len(local_dirs),
        "missing_from_local": len(missing_local),
        "extra_not_in_split": len(extra_local),
        "all_label_counts": all_counts,
        "train_label_counts": train_counts,
        "test_label_counts": test_counts,
        "recommended_train_class_weights": train_class_weights,
        "pkl_shapes": dict(shapes),
        "pkl_dtypes": dict(dtypes),
        "nan_files": nan_files,
        "inf_files": inf_files,
        "total_frames_scanned": total_frames,
        "all_zero_frames": zero_frame_total,
        "low_mean_conf_lt03_frames": low_conf_frames,
        "coord_x_range": [round(x_min, 4), round(x_max, 4)],
        "coord_y_range": [round(y_min, 4), round(y_max, 4)],
        "conf_range": [round(c_min, 4), round(c_max, 4)],
        "conf_gt_1_entries": conf_gt_1_count,
        "sample20_raw_json_vs_pkl_mismatches": raw_json_mismatch,
        "subject_disjointness_status": "UNVERIFIED (each folder 00000..01492 stores 1 label/view; multi-sequence same-patient mapping is not published inside local metadata)",
    }


def audit_aasce() -> dict[str, Any]:
    aasce_dir = DATASET_DIR / "AASCE"
    train_img_dir = aasce_dir / "train"
    train_txt_dir = aasce_dir / "train_txt"

    filenames = [r[0].strip() for r in csv.reader((train_txt_dir / "filenames.csv").open("r", encoding="utf-8"))]
    angles = np.array(
        list(csv.reader((train_txt_dir / "angles.csv").open("r", encoding="utf-8"))),
        dtype=np.float64,
    )
    landmarks = np.array(
        list(csv.reader((train_txt_dir / "landmarks.csv").open("r", encoding="utf-8"))),
        dtype=np.float64,
    )

    patient_ids = [_extract_aasce_patient_id(fn) for fn in filenames]
    patient_counts = Counter(patient_ids)
    multi_scan_patients = {p: c for p, c in patient_counts.items() if c > 1}

    cobb_max = angles.max(axis=1)
    buckets = [_severity_bucket(float(c)) for c in cobb_max]
    bucket_counts = dict(Counter(buckets))

    # Out-of-bounds [0, 1] normalized coordinates audit
    oob_details = []
    for i, fn in enumerate(filenames):
        xs = landmarks[i, :68]
        ys = landmarks[i, 68:]
        bad_idx = np.where((xs < 0.0) | (xs > 1.0) | (ys < 0.0) | (ys > 1.0))[0]
        if len(bad_idx) > 0:
            im = cv2.imread(str(train_img_dir / fn), cv2.IMREAD_UNCHANGED)
            h, w = im.shape[:2]
            oob_details.append(
                {
                    "index": i,
                    "filename": fn,
                    "image_hw": [h, w],
                    "bad_landmark_indices": bad_idx.tolist(),
                    "max_x_norm": float(xs.max()),
                    "max_y_norm": float(ys.max()),
                }
            )

    # Check Zenodo 4413665 curated annotations
    zenodo_meta_path = SPLITS_DIR / "zenodo_4413665_meta.json"
    zenodo_dir = aasce_dir / "curated_zenodo_4413665"
    zenodo_license = None
    zenodo_access = None
    if zenodo_meta_path.exists():
        zmeta = json.loads(zenodo_meta_path.read_text(encoding="utf-8"))
        zenodo_license = zmeta.get("metadata", {}).get("license")
        zenodo_access = zmeta.get("metadata", {}).get("access_right")

    xml_match_count = 0
    xml_total = 0
    correction_csv_rows = 0
    xml_sample_vertebrae = 0
    if (zenodo_dir / "annotations_train.zip").exists():
        with zipfile.ZipFile(zenodo_dir / "annotations_train.zip") as zf:
            xml_names = [n for n in zf.namelist() if n.lower().endswith(".xml")]
            xml_total = len(xml_names)
            xml_basenames = {Path(n).name for n in xml_names}
            expected_xmls = {f"{fn}.xml" for fn in filenames}
            expected_stems = {f"{Path(fn).stem}.xml" for fn in filenames}
            match_full = len(expected_xmls & xml_basenames)
            match_stem = len(expected_stems & xml_basenames)
            xml_match_count = max(match_full, match_stem)
            if xml_names:
                root_el = ET.fromstring(zf.read(xml_names[0]))
                xml_sample_vertebrae = len(root_el.findall(".//vertebra")) or len(list(root_el))
    if (zenodo_dir / "correction_train.csv").exists():
        with open(zenodo_dir / "correction_train.csv", "r", encoding="utf-8", errors="replace") as f:
            correction_csv_rows = max(0, sum(1 for _ in f) - 1)

    # Deterministic patient-grouped Stratified Holdout (~20% holdout, remaining 5-Fold CV)
    indices = np.arange(len(filenames))
    groups = np.array(patient_ids)
    y_strata = np.array(buckets)

    sgkf_holdout = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    train_pool_idx, holdout_idx = next(sgkf_holdout.split(indices, y_strata, groups))

    holdout_patients = {patient_ids[i] for i in holdout_idx}
    train_pool_patients = {patient_ids[i] for i in train_pool_idx}
    assert len(holdout_patients & train_pool_patients) == 0, "Patient leak in holdout!"

    sgkf_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    cv_folds = []
    tp_groups = np.array([patient_ids[i] for i in train_pool_idx])
    tp_strata = np.array([buckets[i] for i in train_pool_idx])
    for fold_id, (f_tr_rel, f_va_rel) in enumerate(sgkf_cv.split(train_pool_idx, tp_strata, tp_groups)):
        f_tr = [int(train_pool_idx[j]) for j in f_tr_rel]
        f_va = [int(train_pool_idx[j]) for j in f_va_rel]
        assert len({patient_ids[j] for j in f_tr} & {patient_ids[j] for j in f_va}) == 0
        cv_folds.append(
            {
                "fold": fold_id,
                "train_count": len(f_tr),
                "val_count": len(f_va),
                "train_filenames": [filenames[j] for j in f_tr],
                "val_filenames": [filenames[j] for j in f_va],
            }
        )

    holdout_manifest = {
        "policy": "Deterministic patient-grouped StratifiedGroupKFold holdout (pending official 128-image AASCE val)",
        "random_state": 42,
        "total_images": len(filenames),
        "unique_patients": len(patient_counts),
        "train_pool_count": len(train_pool_idx),
        "holdout_count": len(holdout_idx),
        "patient_overlap_holdout_vs_train": 0,
        "holdout_severity_counts": dict(Counter(buckets[i] for i in holdout_idx)),
        "train_pool_severity_counts": dict(Counter(buckets[i] for i in train_pool_idx)),
        "holdout_filenames": [filenames[int(i)] for i in holdout_idx],
        "cv_folds_on_train_pool": cv_folds,
    }
    (SPLITS_DIR / "aasce_group_splits.json").write_text(
        json.dumps(holdout_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    return {
        "train_images": len(filenames),
        "unique_patients_by_prefix": len(patient_counts),
        "multi_scan_patients_count": len(multi_scan_patients),
        "max_scans_per_patient": max(patient_counts.values()),
        "cobb_max_summary": {
            "min": round(float(cobb_max.min()), 2),
            "median": round(float(np.median(cobb_max)), 2),
            "mean": round(float(cobb_max.mean()), 2),
            "max": round(float(cobb_max.max()), 2),
        },
        "severity_buckets": bucket_counts,
        "out_of_bounds_normalized_coords": oob_details,
        "zenodo_4413665": {
            "access_right": zenodo_access,
            "license": str(zenodo_license) + " (UNVERIFIED custom/unspecified on Zenodo API)",
            "xml_files_in_train_zip": xml_total,
            "exact_filename_matches_out_of_481": xml_match_count,
            "correction_train_csv_rows": correction_csv_rows,
            "sample_xml_children_count": xml_sample_vertebrae,
        },
        "frozen_group_split_file": "splits/aasce_group_splits.json",
        "frozen_split_counts": {
            "train_pool": len(train_pool_idx),
            "holdout": len(holdout_idx),
            "patient_overlap": 0,
        },
    }


def audit_rehab24() -> dict[str, Any]:
    r_dir = DATASET_DIR / "REHAB24-6"
    joint_names = (r_dir / "joints_names.txt").read_text(encoding="utf-8").splitlines()
    joint_names = [j.strip() for j in joint_names if j.strip()]

    with open(r_dir / "Segmentation.csv", "r", encoding="utf-8", errors="replace") as f:
        rows = list(csv.DictReader(f, delimiter=";"))

    ex_counts = Counter(r["exercise_id"] for r in rows)
    subj_counts = Counter(r["person_id"] for r in rows)
    correct_counts = Counter(r["correctness"] for r in rows)
    erroneous_rows = [r for r in rows if str(r.get("mocap_erroneous", "0")).strip() == "1"]
    erroneous_rec_ids = sorted({r["video_id"] for r in erroneous_rows})
    extra_p17_counts = dict(Counter(r["extra_person_in_cam17"] for r in rows))
    extra_p18_counts = dict(Counter(r["extra_person_in_cam18"] for r in rows))
    lights_counts = dict(Counter(r["lights_on"] for r in rows))

    ex_by_correct = defaultdict(lambda: {"correct": 0, "incorrect": 0, "mocap_erroneous": 0, "videos": set()})
    max_last_by_vid: dict[str, int] = defaultdict(int)
    recordings_meta: dict[str, dict[str, Any]] = {}
    for r in rows:
        vid = r["video_id"]
        ex = r["exercise_id"]
        last_f = int(r["last_frame"])
        if last_f > max_last_by_vid[vid]:
            max_last_by_vid[vid] = last_f

        ex_by_correct[ex]["videos"].add(vid)
        c_flag = str(r["correctness"]).strip()
        if c_flag == "1":
            ex_by_correct[ex]["correct"] += 1
        else:
            ex_by_correct[ex]["incorrect"] += 1
        if str(r.get("mocap_erroneous", "0")).strip() == "1":
            ex_by_correct[ex]["mocap_erroneous"] += 1

        if vid not in recordings_meta:
            recordings_meta[vid] = {
                "video_id": vid,
                "person_id": r["person_id"],
                "exercise_id": ex,
                "cam17_orientation": r.get("cam17_orientation", ""),
                "lights_on": r.get("lights_on", ""),
                "has_mocap_erroneous_segment": False,
            }
        if str(r.get("mocap_erroneous", "0")).strip() == "1":
            recordings_meta[vid]["has_mocap_erroneous_segment"] = True

    ex_breakdown_clean = {
        k: {
            "correct": v["correct"],
            "incorrect": v["incorrect"],
            "mocap_erroneous": v["mocap_erroneous"],
            "video_count": len(v["videos"]),
        }
        for k, v in sorted(ex_by_correct.items(), key=lambda kv: int(kv[0]))
    }

    # Check 3d vs 2d joints frame indexing & MP4 video dimensions / frame count alignment
    video_pose_checks = []
    frame_rate_index_matches = {"matched_120fps": 0, "matched_30fps": 0, "exceeds_30fps": 0, "exceeds_120fps": 0}
    with zipfile.ZipFile(r_dir / "3d_joints.zip") as z3, \
         zipfile.ZipFile(r_dir / "2d_joints.zip") as z2, \
         zipfile.ZipFile(r_dir / "videos.zip") as zv:
        names3_30 = {Path(n).stem.replace("-30fps", ""): n for n in z3.namelist() if n.endswith("-30fps.npy")}
        names3_120 = {Path(n).stem.replace("-120fps", ""): n for n in z3.namelist() if n.endswith("-120fps.npy")}
        mp4s = sorted([n for n in zv.namelist() if n.endswith(".mp4")])

        for vid, meta in sorted(recordings_meta.items()):
            prefix3 = names3_30[vid].rsplit("-30fps.npy", 1)[0]
            meta["archive_prefix"] = prefix3
            arr3_30 = np.load(io.BytesIO(z3.read(names3_30[vid])))
            arr3_120 = np.load(io.BytesIO(z3.read(names3_120[vid])))
            t30, t120 = int(arr3_30.shape[0]), int(arr3_120.shape[0])
            ml = max_last_by_vid[vid]
            if ml > t30:
                frame_rate_index_matches["exceeds_30fps"] += 1
            else:
                frame_rate_index_matches["matched_30fps"] += 1
            if ml <= t120:
                frame_rate_index_matches["matched_120fps"] += 1
            else:
                frame_rate_index_matches["exceeds_120fps"] += 1

        # Deep check 3 sample recordings across different exercises with MP4 frame counts
        sample_prefixes = [recordings_meta[k]["archive_prefix"] for k in sorted(recordings_meta.keys())[:3]]
        for pref in sample_prefixes:
            arr3_30 = np.load(io.BytesIO(z3.read(f"{pref}-30fps.npy")))
            arr3_120 = np.load(io.BytesIO(z3.read(f"{pref}-120fps.npy")))
            arr2_c17 = np.load(io.BytesIO(z2.read(f"{pref}-c17-30fps.npy")))
            arr2_c18 = np.load(io.BytesIO(z2.read(f"{pref}-c18-30fps.npy")))

            cam_info = {}
            for tag, suffix, arr2 in (
                ("c17", f"{pref}-Camera17-30fps.mp4", arr2_c17),
                ("c18_transposed", f"{pref}-Camera18-30fps-transposed.mp4", arr2_c18),
            ):
                tmp_mp4 = SPLITS_DIR / f"_tmp_{tag}.mp4"
                tmp_mp4.write_bytes(zv.read(suffix))
                cap = cv2.VideoCapture(str(tmp_mp4))
                v_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                v_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                v_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                v_fps = float(cap.get(cv2.CAP_PROP_FPS))
                cap.release()
                tmp_mp4.unlink(missing_ok=True)
                xs, ys = arr2[:, :, 0], arr2[:, :, 1]
                cam_info[tag] = {
                    "video_wh": [v_w, v_h],
                    "video_fps": v_fps,
                    "video_frames": v_frames,
                    "joints_2d_30fps_frames": int(arr2.shape[0]),
                    "frame_diff": int(v_frames - arr2.shape[0]),
                    "joints_2d_x_range": [round(float(xs.min()), 1), round(float(xs.max()), 1)],
                    "joints_2d_y_range": [round(float(ys.min()), 1), round(float(ys.max()), 1)],
                }

            video_pose_checks.append(
                {
                    "recording": pref,
                    "joints_3d_30fps_shape": list(arr3_30.shape),
                    "joints_3d_120fps_shape": list(arr3_120.shape),
                    "cameras": cam_info,
                }
            )

    # Freeze LOSO (10 subjects) + Cross-View manifest
    subjects = sorted(subj_counts.keys(), key=lambda s: int(s))
    loso_folds = []
    for sub in subjects:
        tr_recs = [vid for vid, m in sorted(recordings_meta.items()) if m["person_id"] != sub]
        te_recs = [vid for vid, m in sorted(recordings_meta.items()) if m["person_id"] == sub]
        loso_folds.append(
            {
                "test_subject": sub,
                "train_recordings": tr_recs,
                "test_recordings": te_recs,
            }
        )

    rehab_manifest = {
        "policy": "Leave-One-Subject-Out (10 subjects) + Cross-View (c17 <-> c18) with mocap_erroneous masking",
        "subjects": subjects,
        "exercise_ids": sorted(ex_counts.keys(), key=lambda x: int(x)),
        "total_recordings": len(recordings_meta),
        "total_repetitions": len(rows),
        "mocap_erroneous_rows_count": len(erroneous_rows),
        "mocap_erroneous_recordings": erroneous_rec_ids,
        "loso_folds": loso_folds,
        "cross_view_pairs": [["c17", "c18"], ["c18", "c17"]],
        "recordings": list(sorted(recordings_meta.values(), key=lambda x: x["video_id"])),
    }
    (SPLITS_DIR / "rehab24_splits.json").write_text(
        json.dumps(rehab_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    return {
        "joint_count": len(joint_names),
        "joint_names": joint_names,
        "total_recordings": len(recordings_meta),
        "subjects_count": len(subjects),
        "repetitions_total": len(rows),
        "correctness_counts": dict(correct_counts),
        "mocap_erroneous_reps": len(erroneous_rows),
        "extra_person_in_cam17": extra_p17_counts,
        "extra_person_in_cam18": extra_p18_counts,
        "lights_on_counts": lights_counts,
        "frame_index_fps_check": frame_rate_index_matches,
        "exercise_breakdown": ex_breakdown_clean,
        "cam17_orientation_counts": dict(Counter(m["cam17_orientation"] for m in recordings_meta.values())),
        "sample_video_vs_2d_alignment": video_pose_checks,
        "frozen_split_file": "splits/rehab24_splits.json",
    }


def main() -> None:
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    summary = {
        "scoliosis1k": audit_scoliosis1k(),
        "aasce": audit_aasce(),
        "rehab24_6": audit_rehab24(),
    }
    out_path = SPLITS_DIR / "eda_summary.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved unified EDA summary to {out_path}")
    print(json.dumps(summary, indent=2, ensure_ascii=False)[:3500])


if __name__ == "__main__":
    main()
