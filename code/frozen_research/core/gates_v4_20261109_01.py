#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Gate exception guard for the 32B exploratory v2 runner.

The frozen 14B gates treat a malformed model object as a gate failure, but a
few unchecked membership/set operations can instead raise ``TypeError`` when a
model emits an unexpected JSON type (for example a list where a string is
expected).  The 32B v1 run stopped at ``qform2-066`` with exactly such a
``TypeError`` before writing its first report for that case.

This module does **not** change any gate rule.  It calls the frozen gate
functions and converts an unexpected exception inside one gate into a failed
result for that gate.  Valid inputs therefore produce byte-for-byte identical
``GateResult`` objects; malformed inputs become ordinary gate failures, which
the existing fallback path already handles.

The frozen ``gates_v4_20261105.py`` is not modified and remains the source of
truth for the 14B formal analysis.
"""
from __future__ import annotations

from gates_v4_20261105 import (  # noqa: F401
    GateResult,
    all_passed,
    gate_a_time_wall,
    gate_b_structural,
    gate_c_language_closure,
    gate_d_conflict,
)

GATE_FUNCTIONS = (
    ("A", gate_a_time_wall),
    ("B", gate_b_structural),
    ("C", gate_c_language_closure),
    ("D", gate_d_conflict),
)

GATE_VERSION = "gates_v4_20261109_01_exception_guard"


def run_gates(case, obj):
    """Run the four frozen gates, converting only exceptions to failures.

    A gate failure is an outcome in the inherited design.  The guard records
    the exception type in ``field`` and keeps the gate letter in ``code`` so
    the evaluator still treats it as a non-clean A/B/C gate.
    """
    results = []
    for gate, function in GATE_FUNCTIONS:
        try:
            results.append(function(case, obj))
        except Exception as exc:  # noqa: BLE001 - malformed model output is an outcome
            results.append(GateResult(
                gate=gate,
                passed=False,
                code=gate,
                field=f"exception:{type(exc).__name__}",
                detail=(),
            ))
    return results