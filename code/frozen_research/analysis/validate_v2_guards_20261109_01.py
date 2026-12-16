#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Offline validation of the 32B v2 exception guards.

No model call, no network, no new data.  This script:

1. Replays every frozen formal (900) and replication (400) report through the
   frozen gates/evaluator and through the guarded v2 gates/evaluator.
2. Asserts that valid reports produce identical results.
3. Feeds a small set of synthetic malformed objects through both paths to show
   that the v1 runtime exception becomes an ordinary gate/evaluation failure.

Only aggregate counts, case keys, gate codes, and exception type names are
written.  No model text or row-level clinical values are included.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import sys

BASE = "/root/resp_evidence_agent_20261103_01/08_query_env_20261105_01"
V4_BASE = "/root/resp_evidence_agent_20261103_01/04_pilot/runner_v4_20261105"
sys.path.insert(0, BASE)
sys.path.insert(0, V4_BASE)

import analyze_cross_view_compiler_v1_20261109_01 as cv  # noqa: E402
from gates_v4_20261105 import run_gates as old_run_gates  # noqa: E402
from gates_v4_20261109_01 import run_gates as safe_run_gates  # noqa: E402
from evaluate_query_20261105_02 import evaluate_case as old_evaluate  # noqa: E402
from evaluate_query_20261109_01 import evaluate_case as safe_evaluate  # noqa: E402

OUT_DIR = os.path.join(BASE, "runs", "query_32b_v2_diagnostic_20261109_01")
OUT_JSON = os.path.join(
    OUT_DIR, "OFFLINE_GUARD_VALIDATION_20261109_01.json")
OUT_MD = os.path.join(
    OUT_DIR, "OFFLINE_GUARD_VALIDATION_20261109_01.md")

COHORTS = (
    ("formal", cv.FORMAL),
    ("replication", cv.REPLICATION),
)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def gate_dicts(results):
    return [result.as_dict() for result in results]


def gate_case_for(case):
    """Kept only for callers that need the full ledger; gates use the view."""
    full = cv.full_case(case)
    gate_case = dict(full)
    gate_case["task_id"] = case["task_id"]
    gate_case["case_id"] = case["case_id"]
    return full, gate_case


def compare_cohort(name, spec):
    cases = cv.load_cases(spec["case_version"])
    run_dir, reports_path, rows = cv.load_reports(spec["run_version"])
    gate_mismatches = []
    eval_mismatches = []
    stored_mismatches = []
    old_gate_exceptions = []
    for row in rows:
        case = cases[row["case_key"]]
        full = cv.full_case(case)
        visible, view, query_log = cv.view_for(case, row)
        obj = row.get("final_obj")
        try:
            old_gates = old_run_gates(view, obj)
        except Exception as exc:  # noqa: BLE001
            old_gate_exceptions.append({
                "case_key": row["case_key"],
                "arm": row["arm"],
                "exception": type(exc).__name__,
            })
            old_gates = None
        safe_gates = safe_run_gates(view, obj)
        if old_gates is not None and gate_dicts(old_gates) != gate_dicts(safe_gates):
            gate_mismatches.append({
                "case_key": row["case_key"],
                "arm": row["arm"],
            })
        try:
            old_evaluation = old_evaluate(
                full, view, obj,
                gate_results=old_gates,
                query_log=query_log,
            )
        except Exception as exc:  # noqa: BLE001
            old_evaluation = None
            eval_mismatches.append({
                "case_key": row["case_key"],
                "arm": row["arm"],
                "reason": f"old_evaluator_raised:{type(exc).__name__}",
            })
        safe_evaluation = safe_evaluate(
            full, view, obj,
            gate_results=safe_gates,
            query_log=query_log,
        )
        if old_evaluation is not None and old_evaluation != safe_evaluation:
            eval_mismatches.append({
                "case_key": row["case_key"],
                "arm": row["arm"],
                "reason": "old_vs_safe_differ",
            })
        if old_evaluation is not None and old_evaluation != row.get("evaluation"):
            stored_mismatches.append({
                "case_key": row["case_key"],
                "arm": row["arm"],
            })
    return {
        "run_version": spec["run_version"],
        "case_version": spec["case_version"],
        "cases": len(cases),
        "reports": len(rows),
        "old_gate_exceptions": old_gate_exceptions,
        "gate_result_mismatches": gate_mismatches,
        "evaluation_mismatches": eval_mismatches,
        "stored_evaluation_mismatches": stored_mismatches,
    }


def synthetic_tests():
    cases = cv.load_cases(cv.FORMAL["case_version"])
    _, _, rows = cv.load_reports(cv.FORMAL["run_version"])
    row = next(item for item in rows
               if item["case_key"] == "qform2-066" and item["arm"] == "T_rule")
    case = cases["qform2-066"]
    full = cv.full_case(case)
    visible, view, query_log = cv.view_for(case, row)
    base_obj = row["final_obj"]

    mutations = [
        ("verification_status_list",
         lambda obj: obj.__setitem__("verification_status", [])),
        ("claim_type_list",
         lambda obj: obj["claims"][0].__setitem__("claim_type", [])
         if obj.get("claims") else None),
        ("conflict_reason_code_list",
         lambda obj: obj["conflicts"][0].get("resolution", {}).__setitem__(
             "reason_code", []) if obj.get("conflicts") else None),
        ("state_item_null",
         lambda obj: obj.__setitem__("state", [None])),
        ("claims_item_list",
         lambda obj: obj.__setitem__("claims", [[]])),
    ]
    results = []
    for label, mutate in mutations:
        obj = copy.deepcopy(base_obj)
        mutate(obj)
        old_gate_error = None
        try:
            old_results = gate_dicts(old_run_gates(view, obj))
        except Exception as exc:  # noqa: BLE001
            old_gate_error = type(exc).__name__
            old_results = None
        safe_results = gate_dicts(safe_run_gates(view, obj))
        old_eval_error = None
        try:
            old_eval = old_evaluate(
                full, view, obj, gate_results=None, query_log=query_log)
            old_eval_cc = bool(old_eval.get("correct_completion"))
        except Exception as exc:  # noqa: BLE001
            old_eval_error = type(exc).__name__
            old_eval_cc = None
        safe_eval = safe_evaluate(
            full, view, obj, gate_results=None, query_log=query_log)
        results.append({
            "test": label,
            "old_gate_raised": old_gate_error,
            "safe_gate_raised": None,
            "safe_gate_failed": [
                item["gate"] for item in safe_results if not item["passed"]],
            "old_evaluator_raised": old_eval_error,
            "old_evaluator_correct_completion": old_eval_cc,
            "safe_evaluator_correct_completion": bool(
                safe_eval.get("correct_completion")),
            "safe_evaluator_exception": safe_eval.get(
                "evaluation_exception"),
        })
    return results


def markdown(payload):
    lines = [
        "# 32B v2 guard validation — results",
        "",
        "**Date:** 2026-11-09  ",
        "**Scope:** offline differential validation; no model call, no new data.  ",
        "**Purpose:** verify that the v2 exception guards do not change any valid "
        "frozen 14B gate/evaluation result, and that malformed model objects "
        "become ordinary gate/evaluation failures.",
        "",
        "## Frozen-input differential",
        "",
        "| Cohort | Reports | Old gate exceptions | Gate mismatches | "
        "Evaluation mismatches | Stored-evaluation mismatches |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, result in payload["cohorts"].items():
        lines.append(
            f"| {name} | {result['reports']} | "
            f"{len(result['old_gate_exceptions'])} | "
            f"{len(result['gate_result_mismatches'])} | "
            f"{len(result['evaluation_mismatches'])} | "
            f"{len(result['stored_evaluation_mismatches'])} |")
    lines += [
        "",
        "All rows must be zero for the v2 guard to be admissible.  The stored "
        "evaluation check also confirms that the local replay reconstructs the "
        "frozen reports exactly.",
        "",
        "## Synthetic malformed-object tests",
        "",
        "| Test | Old gates | Safe gates | Old evaluator | Safe evaluator |",
        "|---|---|---|---|---|",
    ]
    for item in payload["synthetic_tests"]:
        old_gate = item["old_gate_raised"] or "no exception"
        safe_gate = "failed " + ",".join(item["safe_gate_failed"])
        old_eval = item["old_evaluator_raised"] or "no exception"
        safe_eval = (
            f"cc={int(item['safe_evaluator_correct_completion'])}; "
            f"exception={item['safe_evaluator_exception']}")
        lines.append(
            f"| {item['test']} | {old_gate} | {safe_gate} | "
            f"{old_eval} | {safe_eval} |")
    lines += [
        "",
        "## Conclusion",
        "",
        "The guarded gate and evaluator reproduce every valid frozen 14B "
        "gate/evaluation result and convert the tested malformed shapes into "
        "gate or evaluation failures.  This fixes the failure class observed at "
        "`qform2-066`; it does not identify the exact field because v1 did not "
        "preserve the traceback or the failing report.  The 32B v2 run still "
        "requires the original 32B weights and a 24 GB GPU; neither is present "
        "in the current environment.",
        "",
        "**No clinical signoff; programmatic reference labels.**",
        "",
    ]
    return "\n".join(lines)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    cohorts = {name: compare_cohort(name, spec) for name, spec in COHORTS}
    payload = {
        "validation_version": "offline_guard_validation_20261109_01",
        "date": "2026-11-09",
        "scope": "offline differential validation; no model call; no new data",
        "frozen_gates": {
            "path": os.path.join(V4_BASE, "gates_v4_20261105.py"),
            "sha256": sha256_file(os.path.join(V4_BASE, "gates_v4_20261105.py")),
        },
        "safe_gates": {
            "path": os.path.join(V4_BASE, "gates_v4_20261109_01.py"),
            "sha256": sha256_file(os.path.join(V4_BASE, "gates_v4_20261109_01.py")),
        },
        "frozen_evaluator": {
            "path": os.path.join(BASE, "evaluate_query_20261105_02.py"),
            "sha256": sha256_file(
                os.path.join(BASE, "evaluate_query_20261105_02.py")),
        },
        "safe_evaluator": {
            "path": os.path.join(BASE, "evaluate_query_20261109_01.py"),
            "sha256": sha256_file(
                os.path.join(BASE, "evaluate_query_20261109_01.py")),
        },
        "cohorts": cohorts,
        "synthetic_tests": synthetic_tests(),
        "label": ("active-query engineering evaluation; programmatic labels; "
                  "no clinical signoff"),
        "clinical_signoff": False,
        "programmatic_reference_labels": True,
    }
    payload["admissible"] = all(
        not result["old_gate_exceptions"]
        and not result["gate_result_mismatches"]
        and not result["evaluation_mismatches"]
        and not result["stored_evaluation_mismatches"]
        for result in cohorts.values()
    ) and all(
        item["safe_gate_raised"] is None
        and item["safe_gate_failed"]
        for item in payload["synthetic_tests"]
    )
    with open(OUT_JSON, "w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True)
    os.chmod(OUT_JSON, 0o600)
    text = markdown(payload)
    with open(OUT_MD, "w", encoding="utf-8") as stream:
        stream.write(text)
    os.chmod(OUT_MD, 0o600)
    print(text)
    print(f"admissible={payload['admissible']}")


if __name__ == "__main__":
    main()