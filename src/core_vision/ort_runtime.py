"""Shared CPU ONNX Runtime session configuration helpers (env-configurable)."""
from __future__ import annotations

import os
from typing import Any

TAB1_INTRA_OP_ENV = "POSEBALANCE_TAB1_INTRA_OP_THREADS"
TAB2_INTRA_OP_ENV = "POSEBALANCE_TAB2_INTRA_OP_THREADS"
TAB3_INTRA_OP_ENV = "POSEBALANCE_TAB3_INTRA_OP_THREADS"

DEFAULT_TAB1_INTRA_OP_THREADS = 1
DEFAULT_TAB2_INTRA_OP_THREADS = 4
DEFAULT_TAB3_INTRA_OP_THREADS = 1


def resolve_ort_intra_op_threads(env_var: str, default: int) -> int:
    """Read a positive integer intra-op thread count from env_var, falling back to default."""
    raw = os.getenv(env_var)
    if raw is None or raw.strip() == "":
        val = int(default)
    else:
        try:
            val = int(raw.strip())
        except ValueError as exc:
            raise ValueError(f"{env_var} must be a positive integer, got {raw!r}") from exc
    if val < 1:
        raise ValueError(f"{env_var} must be >= 1, got {val}")
    return val


def build_ort_session_options(
    ort_module: Any,
    *,
    intra_op_threads: int,
    allow_spinning: bool = False,
) -> Any:
    """Create sequential ORT_ENABLE_ALL CPU SessionOptions with configurable intra-op threads."""
    threads = int(intra_op_threads)
    if threads < 1:
        raise ValueError(f"intra_op_threads must be >= 1, got {threads}")
    opts = ort_module.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort_module.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.execution_mode = ort_module.ExecutionMode.ORT_SEQUENTIAL
    spin = "1" if allow_spinning else "0"
    opts.add_session_config_entry("session.intra_op.allow_spinning", spin)
    opts.add_session_config_entry("session.inter_op.allow_spinning", spin)
    return opts
