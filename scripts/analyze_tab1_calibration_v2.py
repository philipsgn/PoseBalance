"""Frozen NB2 diagnostics. All parameter estimation precedes test inference."""
import json
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy.optimize import minimize
from scipy.special import log_softmax
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.analyze_tab1_prior_shift import _ece_bins, _evaluate_probs
from scripts.calibrate_tab1_temperature import (
    DEFAULT_CONFIG, DEFAULT_ONNX, _infer_logits, _load_split_tensors,
    _softmax_with_temperature, fit_temperature,
)
from scripts.train_tab1_cloud import CLASSES, PKL_ROOT, SEQUENCE_SPLIT_PATH, index_scoliosis1k_pkls

OUT = ROOT / "results/2026-12-17/phase7_sprint0/tab1_calibration_v2_diagnostic.json"
SHA = "685860d0db7ee424bf149f650ebebca15860edf4372bd592244090af972ae9e2"
L2 = 0.01


def fit_vector(logits, y):
    identity = np.r_[np.ones(3), np.zeros(3)]

    def objective(theta):
        lp = log_softmax(logits * theta[:3] + theta[3:], axis=1)
        delta = theta - identity
        loss = -lp[np.arange(len(y)), y].mean() + L2 * delta.dot(delta)
        err = np.exp(lp) - np.eye(3)[y]
        gradient = np.r_[(err * logits).mean(0), err.mean(0)] + 2 * L2 * delta
        return loss, gradient

    fit = minimize(objective, identity, jac=True, method="L-BFGS-B",
                   bounds=[(1e-6, None)] * 3 + [(None, None)] * 3)
    if not fit.success:
        raise RuntimeError(fit.message)
    return fit.x


def selective(scores, errors):
    # Expected prefix risk for a random ordering within equal-score blocks.
    order = np.argsort(scores)
    _, starts, counts = np.unique(scores[order], return_index=True, return_counts=True)
    means = np.add.reduceat(errors[order].astype(float), starts) / counts
    risk = np.cumsum(np.repeat(means, counts)) / np.arange(1, len(scores)+1)
    return {"aurc_0_to_100": float(risk.mean()), "curve": [
        {"kept": k, "coverage": k/len(scores), "risk": float(risk[k-1])}
        for k in (round(i*len(scores)/10) for i in range(1, 11))]}


def diagnostics(probs, y):
    metrics = _evaluate_probs(probs, y)
    report = {key: metrics[key] for key in ("nll", "macro_f1", "brier_score", "accuracy")}
    for bins in (10, 15):
        value, rows = _ece_bins(probs, y, bins)
        report[f"ece_{bins}"] = value
        report[f"bins_{bins}"] = rows
    report["auroc_ovr"] = {name: float(roc_auc_score(y == i, probs[:, i]))
                            for i, name in enumerate(CLASSES)}
    errors = probs.argmax(1) != y
    entropy = -(probs * np.log(probs.clip(min=1e-30))).sum(1)
    report["max_prob"] = selective(-probs.max(1), errors)
    report["entropy"] = selective(entropy, errors)
    return report


def main():
    digest = sha256(DEFAULT_ONNX.read_bytes()).hexdigest()
    config = json.loads(DEFAULT_CONFIG.read_text(encoding="utf8"))
    if digest != SHA or config["model_sha256"] != SHA or config["temperature"] != 1.0:
        raise ValueError("Runtime baseline drift")
    manifest = json.loads(SEQUENCE_SPLIT_PATH.read_text(encoding="utf8"))
    fit, val, test = [[str(i) for i in manifest[k]] for k in ("FIT_SET", "VALIDATION_SET", "TEST_SET")]
    if list(map(len, [fit, val, test])) != [595, 149, 749] or len(set(fit+val+test)) != 1493:
        raise ValueError("Split drift or duplicate sequence")
    lookup = index_scoliosis1k_pkls(PKL_ROOT)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    session = ort.InferenceSession(str(DEFAULT_ONNX), opts, providers=["CPUExecutionProvider"])

    def predict(ids):
        x, p, y = _load_split_tensors(ids, lookup)
        if len(y) != len(ids):
            raise ValueError("Incomplete split")
        return _infer_logits(session, x, p), y

    logits, y = predict(val)
    temperature = fit_temperature(logits, y)
    theta = fit_vector(logits, y)
    report = dict(model_sha256=digest, calibration_fit="VALIDATION_SET", n_val=len(val),
                  n_test=len(test), sequence_overlap=0, subject_overlap="UNVERIFIED",
                  runtime_temperature=config["temperature"], gate_status=config["gate_status"],
                  promotion=False, classes=list(CLASSES), temperature=temperature, l2=L2,
                  scales=theta[:3].tolist(), bias=theta[3:].tolist(),
                  protocol="Previously evaluated test. No prior reweighting or promotion. "
                           "AURC = mean prefix error over all retained counts, expected ties.")
    for split, (z, labels) in [("validation", (logits, y)), ("test", predict(test))]:
        report[split] = {name: diagnostics(_softmax_with_temperature(x, t), labels)
                         for name, x, t in [("raw", z, 1.), ("temperature", z, temperature),
                                            ("vector", z*theta[:3]+theta[3:], 1.)]}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    for name, row in report["test"].items():
        print(name, *(row[k] for k in ("nll", "ece_10", "ece_15", "macro_f1")),
              *(row[k]["aurc_0_to_100"] for k in ("entropy", "max_prob")))


if __name__ == "__main__":
    main()
