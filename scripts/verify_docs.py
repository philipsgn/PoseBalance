"""Structural, keyword, unit-ban, and JSON-schema verification gate for PoseBalance docs.

Note: This script verifies repository structural invariants ONLY; human/agent scientific
verification remains mandatory for dataset claims, licenses, and metric interpretations.
"""

import argparse
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

FORBIDDEN_TERMS = ("SpineSense", "KINECAL", "UI-PRMD", "UCOPhyRehab", "OptiTrack", "[7]")
ALLOWED_CM_PHRASES = (
    "never `cm`",
    "never cm",
    "not `cm`",
    "no `cm`",
    "không dùng `cm`",
    "không dùng cm",
    "tuyệt đối không dùng cm",
    "forbids `cm`",
    "forbids cm",
    'no `"cm"`/`"mm"`',
)
REQUIRED_DOIS = (
    "10.1007/978-3-031-72086-4_27",
    "10.1007/978-3-032-05169-1_45",
    "10.1007/978-3-032-04978-0_62",
    "10.1007/978-3-319-66182-7_15",
    "10.1016/j.media.2019.101542",
    "10.5281/zenodo.13305826",
)


def read_md(rel_path: str) -> str:
    full_path = os.path.join(ROOT, rel_path)
    if not os.path.isfile(full_path):
        raise FileNotFoundError(f"Missing required markdown file: {rel_path}")
    with open(full_path, "r", encoding="utf-8") as f:
        return f.read()


def check_global_rules(rel_path: str, text: str):
    for bad in FORBIDDEN_TERMS:
        assert bad not in text, f"{rel_path}: forbidden term {bad!r} found"

    for idx, line in enumerate(text.splitlines(), start=1):
        if re.search(r"\b(?:cm|mm)\b", line, re.IGNORECASE):
            lower = line.lower()
            allowed = any(phrase in lower for phrase in ALLOWED_CM_PHRASES) or (
                ("prohibit" in lower or "never" in lower or "forbid" in lower or "tuyệt đối" in lower)
                and ("unit" in lower or "đơn vị" in lower or "skeletal" in lower or "2d" in lower)
            )
            assert allowed, f"{rel_path}:{idx}: disallowed cm/mm reference: {line.strip()!r}"


def require_terms(label: str, text: str, terms: tuple[str, ...]):
    for term in terms:
        assert term in text, f"{label}: missing required term {term!r}"


def verify_stage_1():
    agents = read_md("AGENTS.md")
    context = read_md(os.path.join("docs", "CONTEXT.md"))
    check_global_rules("AGENTS.md", agents)
    check_global_rules("docs/CONTEXT.md", context)

    combined = agents + "\n" + context
    require_terms(
        "Stage 1",
        combined,
        (
            "PoseBalance",
            "docs/CONTEXT.md",
            "docs/PRD.md",
            "docs/TECH_ARCHITECTURE.md",
            "docs/EXPERIMENTS_AND_METRICS.md",
            "docs/WORKFLOWS.md",
            "Scoliosis1K-Pose",
            "AASCE",
            "REHAB24-6",
            "745",
            "748",
            "481",
            "128",
            "65",
            "1,072",
            "Gate A",
            "Gate B",
            "Gate C",
            "UNVERIFIED",
            "Nguyễn Trọng Tài",
            "taint51@fe.edu.vn",
            "Phan Tấn Phát",
            "SE193390",
            "Lý Huỳnh Khánh",
            "SE193800",
            "Nguyễn Đức Mạnh",
            "SE180326",
            "ONNX Runtime",
            "MediaPipe",
            "RTMPose",
            "35 ms/frame",
            "20–30",
            "1,493",
            "176",
            "82",
            "792",
            "609",
            "68",
            *REQUIRED_DOIS,
        ),
    )
    print("[PASS] Stage 1: AGENTS.md and docs/CONTEXT.md verified")


def verify_stage_2():
    prd = read_md(os.path.join("docs", "PRD.md"))
    check_global_rules("docs/PRD.md", prd)
    require_terms(
        "Stage 2",
        prd,
        (
            "PoseBalance",
            "REHAB24-6",
            "FR-T1-01",
            "FR-T2-01",
            "FR-T3-01",
            "FR-ADV-01",
            "NFR-01",
            "SHD_norm",
            "PHD_norm",
            "Trunk Tilt",
            "Craniovertebral Angle",
            "90° Side Forward Bend",
            "self-occlusion",
            "Auto-PII Redaction",
            "Film Scope Gatekeeper",
            "CHEST",
            "Lồi Trái",
            "Lồi Phải",
            "Arm V-W",
            "Arm Abduction",
            "Squats",
            "Leg Lunge",
            "Safety Guardrails",
            "AAFP",
            "acknowledgement_required",
            "cobb_uncertainty_deg",
            "Yoga",
            "template fallback",
            "35 ms/frame",
        ),
    )
    print("[PASS] Stage 2: docs/PRD.md verified")


def verify_stage_3():
    arch = read_md(os.path.join("docs", "TECH_ARCHITECTURE.md"))
    check_global_rules("docs/TECH_ARCHITECTURE.md", arch)
    require_terms(
        "Stage 3",
        arch,
        (
            "ONNX Runtime",
            "MediaPipe",
            "RTMPose",
            "COCO-17",
            "One-Euro Filter",
            "DRF",
            "CTR-GCN-lite",
            "ST-GCN-lite",
            "HRNet-W18",
            "YOLO11n-Pose",
            "481",
            "128",
            "SHD_norm",
            "PHD_norm",
            "Trunk Tilt",
            "CLAHE",
            "Phone-Captured",
            "Auto-PII Redaction",
            "Film Scope Gatekeeper",
            "CSVL",
            "Lồi Trái",
            "Lồi Phải",
            "REHAB24-6",
            "3D MoCap",
            "Residual MLP",
            "Kinematic State-Machine",
            "acknowledgement_required",
            "cobb_uncertainty_deg",
            "referral_milestone_deg",
            "template fallback",
            "35 ms/frame",
            "PoseFrameCOCO17",
            "StaticPostureOutput",
            "GaitScreeningOutput",
            "XRayCobbOutput",
            "ExerciseCoachOutput",
            "AdvisorPayload",
            "QualityGateResult",
            "SpineProfilePayload",
            "SetSummaryPayload",
        ),
    )

    json_blocks = re.findall(r"```json\s*\n(.*?)\n```", arch, flags=re.DOTALL)
    assert len(json_blocks) >= 9, f"Stage 3: expected >= 9 JSON blocks, found {len(json_blocks)}"
    for i, block in enumerate(json_blocks, start=1):
        try:
            parsed = json.loads(block)
        except json.JSONDecodeError as exc:
            raise AssertionError(f"Stage 3: JSON block #{i} invalid: {exc}") from exc
        schema_name = parsed.get("schema", "")
        if schema_name in ("StaticPostureOutput", "GaitScreeningOutput"):
            serialized = json.dumps(parsed, ensure_ascii=False)
            assert not re.search(r'"[^"]*(?:cm|mm)[^"]*"', serialized), (
                f"Stage 3: disallowed cm/mm unit in {schema_name}: {serialized}"
            )

    print(f"[PASS] Stage 3: docs/TECH_ARCHITECTURE.md verified ({len(json_blocks)} valid JSON blocks)")


def verify_stage_4():
    exp = read_md(os.path.join("docs", "EXPERIMENTS_AND_METRICS.md"))
    wf = read_md(os.path.join("docs", "WORKFLOWS.md"))
    check_global_rules("docs/EXPERIMENTS_AND_METRICS.md", exp)
    check_global_rules("docs/WORKFLOWS.md", wf)

    require_terms(
        "Stage 4 (EXPERIMENTS_AND_METRICS)",
        exp,
        (
            "745",
            "748",
            "481",
            "128",
            "5-Fold",
            "Leave-One-Subject-Out",
            "Cross-View",
            "Ablation 1",
            "Ablation 2",
            "Ablation 3",
            "Gate A",
            "Gate B",
            "Gate C",
            "UNVERIFIED",
            "Macro-F1",
            "Recall",
            "Sensitivity",
            "AUROC",
            "SMAPE",
            "MAE",
            "NME",
            "Left/Right Convexity Accuracy",
            "RMSE",
            "CPU FPS",
            "35 ms/frame",
            "Jitter Reduction",
            "Rep Counting Accuracy",
            "20–30",
        ),
    )
    require_terms(
        "Stage 4 (WORKFLOWS)",
        wf,
        (
            "Member A",
            "Member B",
            "Member C",
            "Scoliosis1K-Pose",
            "AASCE",
            "REHAB24-6",
            "ONNX",
            "35 ms/frame",
            "Week 1",
            "Week 10",
            "verify_docs.py",
        ),
    )
    print("[PASS] Stage 4: docs/EXPERIMENTS_AND_METRICS.md and docs/WORKFLOWS.md verified")


def verify_stage_5():
    docs_dir = os.path.join(ROOT, "docs")
    expected_root_md = {
        "CONTEXT.md",
        "PRD.md",
        "TECH_ARCHITECTURE.md",
        "EXPERIMENTS_AND_METRICS.md",
        "WORKFLOWS.md",
    }
    actual_root_md = {
        name for name in os.listdir(docs_dir)
        if os.path.isfile(os.path.join(docs_dir, name)) and name.lower().endswith(".md")
    }
    # The user-supplied rev-7 Design Doc is an optional local review input.
    actual_root_md.discard("PoseBalance_v2_Design_Doc.md")
    assert actual_root_md == expected_root_md, (
        f"Stage 5: docs/ root must contain strictly {sorted(expected_root_md)}, found {sorted(actual_root_md)}"
    )

    agents = read_md("AGENTS.md")
    wf = read_md(os.path.join("docs", "WORKFLOWS.md"))
    master_plan_rel = os.path.join("docs", "superpowers", "plans", "POSEBALANCE_MASTER_PHASE_PLAN.md")
    master_plan = read_md(master_plan_rel)
    check_global_rules(master_plan_rel, master_plan)

    require_terms("Stage 5 (AGENTS Rule 9)", agents, ("Documentation-First", "Sync-After-Every-Change", "POSEBALANCE_MASTER_PHASE_PLAN.md"))
    require_terms("Stage 5 (WORKFLOWS Ledger)", wf, ("Live Phase & Gate Status Ledger", "Phase 0", "Phase 1", "Phase 2", "Phase 3", "Phase 4", "Phase 5"))
    require_terms("Stage 5 (Master Plan)", master_plan, ("Phase 0", "Phase 1", "Phase 2", "Phase 3", "Phase 4", "Phase 5", "Entry Gate", "Exit Gate"))

    required_json_files = (
        os.path.join("splits", "Scoliosis1K_118.json"),
        os.path.join("splits", "aasce_group_splits.json"),
        os.path.join("splits", "rehab24_splits.json"),
        os.path.join("splits", "eda_summary.json"),
        os.path.join("splits", "gate_b_mediapipe_probe.json"),
        os.path.join("splits", "gate_b_comparison.json"),
        os.path.join("models", "rtmpose", "models_manifest.json"),
    )
    for rel_json in required_json_files:
        full_json = os.path.join(ROOT, rel_json)
        assert os.path.isfile(full_json), f"Stage 5: missing verified JSON artifact {rel_json}"
        with open(full_json, "r", encoding="utf-8") as f:
            json.load(f)

    stale_split = os.path.join(ROOT, "splits", "Scoliosis1K_official.json")
    assert not os.path.exists(stale_split), f"Stage 5: stale 404 split file still present: {stale_split}"

    req_txt = read_md("requirements.txt")
    require_terms("Stage 5 (requirements.txt)", req_txt, ("mediapipe", "onnxruntime", "fpdf2", "scikit-learn"))
    print("[PASS] Stage 5: anti-drift doc governance, Master Phase Plan, requirements.txt, and frozen JSON splits verified")


def main():
    parser = argparse.ArgumentParser(description="Verify PoseBalance agent markdown documentation.")
    parser.add_argument("--stage", default="all", choices=["1", "2", "3", "4", "5", "all"])
    args = parser.parse_args()

    runners = {
        "1": verify_stage_1,
        "2": verify_stage_2,
        "3": verify_stage_3,
        "4": verify_stage_4,
        "5": verify_stage_5,
    }
    if args.stage == "all":
        for key in ("1", "2", "3", "4", "5"):
            runners[key]()
        print("\nALL DOCUMENTATION STAGES PASSED!")
    else:
        runners[args.stage]()


if __name__ == "__main__":
    main()
