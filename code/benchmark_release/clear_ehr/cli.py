#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Command-line entry point for the CLEAR-EHR release package.

All commands are offline and model-free.  ``smoke`` is the acceptance check:
it validates every synthetic fixture, runs the deterministic compiler on the
oracle and initial views, and verifies the package's own expected outcomes.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .baseline import run_template
from .compiler import run_compiler
from .constants import RELEASE_VERSION, TASK_ID
from .environment import QueryEnvironment
from .evaluator import evaluate_case, evaluate_case_guarded
from .gates import GateResult, gate_dicts, run_gates
from .task import (
    CaseValidationError,
    fixtures_dir,
    initial_case,
    iter_case_paths,
    load_case,
    oracle_case,
    validate_case,
)

EXIT_OK = 0
EXIT_FAIL = 1


def _load_query_log(path):
    if not path:
        return None
    with Path(path).open(encoding="utf-8") as stream:
        data = json.load(stream)
    if isinstance(data, dict):
        data = data.get("query_log", data.get("queries", []))
    if not isinstance(data, list):
        raise SystemExit("query log must be a JSON list or contain a query_log list")
    return data


def _safe_gates(view_case, report):
    try:
        return run_gates(view_case, report)
    except Exception as exc:  # noqa: BLE001 - malformed report is an outcome
        return [GateResult("?", False, "gate_exception", type(exc).__name__)]


def _view(case, name):
    return oracle_case(case) if name == "oracle" else initial_case(case)


def _evaluate(case, report, view_name, query_log=None, guarded=True):
    oracle = oracle_case(case)
    view = _view(case, view_name)
    gate_results = _safe_gates(view, report) if isinstance(report, dict) else None
    evaluator = evaluate_case_guarded if guarded else evaluate_case
    evaluation = evaluator(oracle, view, report,
                           gate_results=gate_results,
                           query_log=query_log)
    return {
        "case_key": case["case_key"],
        "view": view_name,
        "report": report,
        "gates": gate_dicts(gate_results) if gate_results else [],
        "evaluation": evaluation,
    }


def _compile(case, view_name, query_log=None):
    view = _view(case, view_name)
    result = run_compiler(view, query_log=query_log)
    return {
        "case_key": case["case_key"],
        "view": view_name,
        "view_label": view.get("oracle_status") or view.get("initial_status"),
        "report": result["final_obj"],
        "gates": gate_dicts(result["gate_results"]),
        "compiler_version": result["compiler_version"],
    }


def _check_expected(expected, evaluation, label, failures):
    for key, want in expected.items():
        got = evaluation.get(key)
        if bool(got) is not bool(want):
            failures.append(f"{label}.{key}: expected {want}, got {got}")


def cmd_validate(args):
    paths = iter_case_paths(args.cases)
    if not paths:
        print(f"no case files under {args.cases}", file=sys.stderr)
        return EXIT_FAIL
    failed = 0
    for path in paths:
        try:
            case = load_case(path)
            validate_case(case)
            print(f"OK   {path.name}: {case['case_key']} "
                  f"({len(case['full_evidence'])} full, "
                  f"{len(case['initial_evidence'])} initial)")
        except (CaseValidationError, json.JSONDecodeError) as exc:
            failed += 1
            print(f"FAIL {path.name}: {exc}", file=sys.stderr)
    return EXIT_FAIL if failed else EXIT_OK


def cmd_smoke(args):
    paths = iter_case_paths(args.cases)
    if not paths:
        print(f"no case files under {args.cases}", file=sys.stderr)
        return EXIT_FAIL
    failures = []
    rows = []
    for path in paths:
        case = load_case(path)
        try:
            validate_case(case)
        except CaseValidationError as exc:
            failures.append(f"{path.name}: {exc}")
            continue
        expected = case.get("release_expectations") or {}
        query_log = expected.get("query_log")
        oracle_label = oracle_case(case)["oracle_status"]
        initial_label = initial_case(case)["initial_status"]
        if "oracle_status" in expected and expected["oracle_status"] != oracle_label:
            failures.append(f"{path.name}: oracle label {oracle_label} != "
                            f"{expected['oracle_status']}")
        if "initial_status" in expected and expected["initial_status"] != initial_label:
            failures.append(f"{path.name}: initial label {initial_label} != "
                            f"{expected['initial_status']}")

        oracle_run = _compile(case, "oracle", query_log)
        initial_run = _compile(case, "initial", query_log)
        oracle_eval = _evaluate(case, oracle_run["report"], "oracle", query_log)
        initial_eval = _evaluate(case, initial_run["report"], "initial", query_log)
        if "compiler_oracle" in expected:
            _check_expected(expected["compiler_oracle"],
                            oracle_eval["evaluation"], "compiler_oracle", failures)
        if "compiler_initial" in expected:
            _check_expected(expected["compiler_initial"],
                            initial_eval["evaluation"], "compiler_initial", failures)

        if "compiler_initial_without_query" in expected:
            run_no_query = _compile(case, "initial", None)
            eval_no_query = _evaluate(case, run_no_query["report"], "initial", None)
            _check_expected(expected["compiler_initial_without_query"],
                            eval_no_query["evaluation"],
                            "compiler_initial_without_query", failures)
        if "compiler_initial_with_query" in expected:
            _check_expected(expected["compiler_initial_with_query"],
                            initial_eval["evaluation"],
                            "compiler_initial_with_query", failures)

        template_run = _evaluate(case, run_template(oracle_case(case))["final_obj"],
                                 "oracle", None)
        o = oracle_eval["evaluation"]
        i = initial_eval["evaluation"]
        t = template_run["evaluation"]
        rows.append((
            case["case_key"], oracle_label, initial_label,
            int(o["correct_completion"]), int(o["evidence_sufficient_completion"]),
            int(i["correct_completion"]), int(i["evidence_sufficient_completion"]),
            int(t["correct_completion"]), int(t["evidence_sufficient_completion"]),
        ))

    header = ("case", "oracle", "initial", "C/O", "C/ESC", "C/I", "C/I-ESC",
              "T/O", "T/ESC")
    widths = [max(len(str(r[i])) for r in ([header] + rows))
              for i in range(len(header))]
    def fmt(items):
        return "  ".join(str(x).ljust(widths[i]) for i, x in enumerate(items))
    print(fmt(header))
    print("  ".join("-" * w for w in widths))
    for r in rows:
        print(fmt(r))
    print("\nC/O = compiler on oracle view; C/I = compiler on initial view; "
          "T/O = template on oracle view. CC and ESC are separate endpoints.")
    if failures:
        print("\nSMOKE FAILED", file=sys.stderr)
        for item in failures:
            print(f"  - {item}", file=sys.stderr)
        return EXIT_FAIL
    print(f"\nsmoke OK: {len(rows)} fixtures, task_id={TASK_ID}, "
          f"release={RELEASE_VERSION}")
    return EXIT_OK


def _write_or_print(payload, out):
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    if out:
        Path(out).write_text(text, encoding="utf-8")
        print(f"wrote {out}")
    else:
        print(text, end="")


def cmd_compile(args):
    case = load_case(args.case)
    validate_case(case)
    query_log = _load_query_log(args.query_log)
    payload = _compile(case, args.view, query_log)
    if args.out:
        _write_or_print(payload["report"], args.out)
    else:
        _write_or_print(payload, None)
    return EXIT_OK


def cmd_score(args):
    case = load_case(args.case)
    validate_case(case)
    with Path(args.report).open(encoding="utf-8") as stream:
        report = json.load(stream)
    if isinstance(report, dict) and set(report) == {"report"}:
        report = report["report"]
    query_log = _load_query_log(args.query_log)
    payload = _evaluate(case, report, args.view, query_log,
                        guarded=not args.strict_exceptions)
    _write_or_print(payload, args.out)
    return EXIT_OK


def cmd_baseline(args):
    case = load_case(args.case)
    validate_case(case)
    view = _view(case, args.view)
    result = run_template(view)
    payload = {
        "case_key": case["case_key"],
        "view": args.view,
        "report": result["final_obj"],
        "gates": gate_dicts(result["gate_results"]),
        "template_version": result["template_version"],
    }
    if args.out:
        _write_or_print(payload["report"], args.out)
    else:
        _write_or_print(payload, None)
    return EXIT_OK


def cmd_labels(args):
    case = load_case(args.case)
    validate_case(case)
    env = QueryEnvironment(case)
    oracle = oracle_case(case)
    initial = initial_case(case)
    payload = {
        "case_key": case["case_key"],
        "oracle": {"status": oracle["oracle_status"],
                   "reason": oracle["oracle_status_reason"],
                   "n_rows": len(oracle["evidence"]),
                   "conflict_groups": oracle["conflict_groups"]},
        "initial": {"status": initial["initial_status"],
                    "reason": initial["initial_status_reason"],
                    "n_rows": len(initial["evidence"]),
                    "conflict_groups": initial["conflict_groups"]},
        "gap_report": env.gap_report(),
    }
    _write_or_print(payload, args.out)
    return EXIT_OK


def build_parser():
    parser = argparse.ArgumentParser(
        prog="clear-ehr",
        description="CLEAR-EHR offline benchmark tools (no model, no patient data).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("validate", help="validate one case file or a directory")
    p.add_argument("--cases", default=str(fixtures_dir()))
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser("smoke", help="run the synthetic acceptance suite")
    p.add_argument("--cases", default=str(fixtures_dir()))
    p.set_defaults(func=cmd_smoke)

    p = sub.add_parser("labels", help="print programmatic labels and gap report")
    p.add_argument("--case", required=True)
    p.add_argument("--out")
    p.set_defaults(func=cmd_labels)

    p = sub.add_parser("compile", help="run the deterministic compiler")
    p.add_argument("--case", required=True)
    p.add_argument("--view", choices=("oracle", "initial"), default="initial")
    p.add_argument("--query-log")
    p.add_argument("--out")
    p.set_defaults(func=cmd_compile)

    p = sub.add_parser("baseline", help="run the deterministic template baseline")
    p.add_argument("--case", required=True)
    p.add_argument("--view", choices=("oracle", "initial"), default="initial")
    p.add_argument("--out")
    p.set_defaults(func=cmd_baseline)

    p = sub.add_parser("score", help="score a report against the oracle labels")
    p.add_argument("--case", required=True)
    p.add_argument("--report", required=True)
    p.add_argument("--view", choices=("oracle", "initial"), default="initial")
    p.add_argument("--query-log")
    p.add_argument("--out")
    p.add_argument("--strict-exceptions", action="store_true",
                   help="use the raw evaluator and let malformed reports raise")
    p.set_defaults(func=cmd_score)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())