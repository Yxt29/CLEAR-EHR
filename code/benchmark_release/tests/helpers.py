#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared helpers for the stdlib/unittest test suite."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from clear_ehr.compiler import run_compiler  # noqa: E402
from clear_ehr.evaluator import evaluate_case_guarded  # noqa: E402
from clear_ehr.gates import run_gates  # noqa: E402
from clear_ehr.task import initial_case, load_case, oracle_case, validate_case  # noqa: E402

FIXTURES = ROOT / "clear_ehr" / "fixtures"


def fixture(name):
    case = load_case(FIXTURES / name)
    validate_case(case)
    return case


def compiled(case, view="oracle", query_log=None):
    view_case = oracle_case(case) if view == "oracle" else initial_case(case)
    result = run_compiler(view_case, query_log=query_log)
    return view_case, result


def evaluated(case, view="oracle", query_log=None):
    oracle = oracle_case(case)
    view_case, result = compiled(case, view, query_log)
    evaluation = evaluate_case_guarded(
        oracle, view_case, result["final_obj"],
        gate_results=result["gate_results"], query_log=query_log)
    return view_case, result, evaluation


def evidence_row(eid, variable, value, unit, clock, provenance="observed"):
    hour, minute = clock
    time = f"2030-01-02T{hour:02d}:{minute:02d}:00"
    total = hour * 60 + minute + 5
    return {
        "evidence_id": eid,
        "variable": variable,
        "value": value,
        "unit": unit,
        "time": time,
        "availability_time": f"2030-01-02T{total // 60:02d}:{total % 60:02d}:00",
        "validity": "valid",
        "provenance": provenance,
        "specimen_tier": "none",
        "arterial_confirmed": False,
        "source": "vitals",
    }


def base_case(**overrides):
    rows = [
        evidence_row("syn-t-rr-01", "resp_rate", 18, "breaths/min", (1, 0)),
        evidence_row("syn-t-rr-02", "resp_rate", 20, "breaths/min", (5, 0)),
        evidence_row("syn-t-sp-01", "spo2", 96, "%", (0, 30)),
        evidence_row("syn-t-sp-02", "spo2", 93, "%", (8, 30)),
        evidence_row("syn-t-fi-01", "fio2", 0.4, "fraction", (0, 45)),
        evidence_row("syn-t-fi-02", "fio2", 0.5, "fraction", (6, 45)),
        evidence_row("syn-t-pf-01", "pf_ratio", 240, "unitless", (1, 15),
                     provenance="derived"),
        evidence_row("syn-t-pf-02", "pf_ratio", 200, "unitless", (7, 15),
                     provenance="derived"),
    ]
    case = {
        "schema_version": "clear-ehr-case/1",
        "case_key": "syn-test-01",
        "case_id": "syn-test-case-01",
        "task_id": "resp_evidence_review_v1_20261103",
        "cutoff": "2030-01-02T12:00:00",
        "landmark_hours": 12,
        "full_evidence": rows,
        "initial_evidence": copy.deepcopy(rows[:4]),
    }
    case.update(overrides)
    return case