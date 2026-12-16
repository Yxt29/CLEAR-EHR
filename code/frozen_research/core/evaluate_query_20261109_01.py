#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluator exception guard for the 32B exploratory v2 runner.

The frozen evaluator returns a structured invalid-report result when the report
is not a dict.  A dict with an unexpected nested type can still raise before
that path is reached.  The 32B v1 run had a ``TypeError`` at ``qform2-066``
before writing any report for that case; the exact field was not logged.

This wrapper calls the frozen evaluator unchanged.  If it raises on a malformed
report, the wrapper re-evaluates ``None`` (the evaluator's own invalid-report
path) and adds ``evaluation_exception`` with the exception type.  A valid report
is returned byte-for-byte unchanged.  The frozen evaluator is not modified.

No clinical claim; this is an engineering robustness guard for an exploratory
run only.
"""
from __future__ import annotations

from evaluate_query_20261105_02 import evaluate_case as _evaluate_case

EVALUATOR_VERSION = "evaluate_query_20261109_01_exception_guard"


def evaluate_case(full_case, view_case, report, gate_results=None,
                  query_log=None):
    try:
        return _evaluate_case(
            full_case, view_case, report,
            gate_results=gate_results,
            query_log=query_log,
        )
    except Exception as exc:  # noqa: BLE001 - malformed report is an outcome
        result = _evaluate_case(
            full_case, view_case, None,
            gate_results=gate_results,
            query_log=query_log,
        )
        result["evaluation_exception"] = type(exc).__name__
        return result