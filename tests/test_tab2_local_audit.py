import json
from zipfile import ZipFile

from scripts.audit_tab2_local import audit


def test_gate_c_missing_and_corrupt_package(tmp_path):
    assert audit(tmp_path)["state"] == "MISSING"
    (tmp_path / "diagnostics.zip").write_bytes(b"invalid ZIP")
    assert audit(tmp_path)["state"] == "INVALID"


def test_gate_c_failed_candidate_keeps_diagnostics(tmp_path):
    report = {"status": "FAIL", "candidates": {"hrnet_w18": {"status": "FAIL", "error": "fixture failure"}}}
    (tmp_path / "gate_c_results.json").write_text(json.dumps(report))
    result = audit(tmp_path)
    assert result["state"] == "FAIL"
    assert result["candidates"]["hrnet_w18"]["error"] == "fixture failure"


def test_gate_c_partial_package_and_mismatched_direct_export(tmp_path):
    report = {
        "status": "PARTIAL_EXPORTED",
        "architecture_protocol_complete": False,
        "gate_c_winner": None,
        "selected_candidate": "hrnet_w18",
        "candidates": {"hrnet_w18": {"fold_runs": [{"fold": 0, "seed": 42}]}},
        "export": {"parity_max_abs": 0.00001},
    }
    with ZipFile(tmp_path / "results.zip", "w") as archive:
        archive.writestr("splits/gate_c_results.json", json.dumps(report))
        archive.writestr("models/tab2_xray_68lm.onnx", b"fixture model")
    result = audit(tmp_path)
    assert result["state"] == "PARTIAL_EXPORTED"
    assert result["gate_c_winner"] is None
    assert result["candidates"]["hrnet_w18"]["seeds"] == [42]
    (tmp_path / "tab2_xray_68lm.onnx").write_bytes(b"other run")
    assert audit(tmp_path)["state"] == "INVALID"
