"""Tests for env-configurable CPU ORT session options across Tabs 1, 2, and 3."""
from __future__ import annotations

import pytest

from src.core_vision.ort_runtime import (
    DEFAULT_TAB1_INTRA_OP_THREADS,
    DEFAULT_TAB2_INTRA_OP_THREADS,
    DEFAULT_TAB3_INTRA_OP_THREADS,
    TAB1_INTRA_OP_ENV,
    TAB2_INTRA_OP_ENV,
    TAB3_INTRA_OP_ENV,
    build_ort_session_options,
    resolve_ort_intra_op_threads,
)


def test_default_thread_counts_match_approved_policy(monkeypatch):
    monkeypatch.delenv(TAB1_INTRA_OP_ENV, raising=False)
    monkeypatch.delenv(TAB2_INTRA_OP_ENV, raising=False)
    monkeypatch.delenv(TAB3_INTRA_OP_ENV, raising=False)
    assert resolve_ort_intra_op_threads(TAB1_INTRA_OP_ENV, DEFAULT_TAB1_INTRA_OP_THREADS) == 1
    assert resolve_ort_intra_op_threads(TAB2_INTRA_OP_ENV, DEFAULT_TAB2_INTRA_OP_THREADS) == 4
    assert resolve_ort_intra_op_threads(TAB3_INTRA_OP_ENV, DEFAULT_TAB3_INTRA_OP_THREADS) == 1


def test_env_override_and_invalid_values(monkeypatch):
    monkeypatch.setenv(TAB2_INTRA_OP_ENV, "3")
    assert resolve_ort_intra_op_threads(TAB2_INTRA_OP_ENV, DEFAULT_TAB2_INTRA_OP_THREADS) == 3

    for bad in ("0", "-1", "abc", "1.5"):
        monkeypatch.setenv(TAB2_INTRA_OP_ENV, bad)
        with pytest.raises(ValueError, match=TAB2_INTRA_OP_ENV):
            resolve_ort_intra_op_threads(TAB2_INTRA_OP_ENV, DEFAULT_TAB2_INTRA_OP_THREADS)


def test_build_ort_session_options_sets_sequential_enable_all_and_no_spin():
    class FakeOptLevel:
        ORT_ENABLE_ALL = "ALL"

    class FakeExecMode:
        ORT_SEQUENTIAL = "SEQ"

    class FakeSessionOptions:
        def __init__(self):
            self.intra_op_num_threads = None
            self.inter_op_num_threads = None
            self.graph_optimization_level = None
            self.execution_mode = None
            self.entries = {}

        def add_session_config_entry(self, k, v):
            self.entries[k] = v

    class FakeOrt:
        SessionOptions = FakeSessionOptions
        GraphOptimizationLevel = FakeOptLevel
        ExecutionMode = FakeExecMode

    opts = build_ort_session_options(FakeOrt, intra_op_threads=2)
    assert opts.intra_op_num_threads == 2
    assert opts.inter_op_num_threads == 1
    assert opts.graph_optimization_level == "ALL"
    assert opts.execution_mode == "SEQ"
    assert opts.entries["session.intra_op.allow_spinning"] == "0"
    assert opts.entries["session.inter_op.allow_spinning"] == "0"

    with pytest.raises(ValueError, match=">= 1"):
        build_ort_session_options(FakeOrt, intra_op_threads=0)
