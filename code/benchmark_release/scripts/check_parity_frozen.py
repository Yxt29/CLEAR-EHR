#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Provenance check: compare the release code with the frozen development code.

This script is for the maintainers who hold the original workspace.  It is not
needed by benchmark users.  It imports the frozen modules from the adjacent
workspace directories, feeds them the synthetic fixtures, and requires
byte-identical report objects, gate results, template reports, and evaluator
outputs.

Run from the release root:

    python scripts/check_parity_frozen.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FROZEN_ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

from clear_ehr.baseline import template_response  # noqa: E402
from clear_ehr.compiler import finalize_report  # noqa: E402
from clear_ehr.conflicts import build_conflict  # noqa: E402
from clear_ehr.evaluator import evaluate_case  # noqa: E402
from clear_ehr.gates import gate_dicts, run_gates  # noqa: E402
from clear_ehr.labels import status_v2  # noqa: E402
from clear_ehr.task import fixtures_dir, load_case, validate_case  # noqa: E402

ENV_DIR = FROZEN_ROOT / "08_query_env_20261105_01"
PILOT_DIR = FROZEN_ROOT / "04_pilot" / "runner_v4_20261105"
HELDOUT_DIR = FROZEN_ROOT / "07_heldout_20261105"


def load_frozen():
    for path in (ENV_DIR, PILOT_DIR, HELDOUT_DIR):
        if not path.is_dir():
            raise SystemExit(f"frozen source directory missing: {path}")
        sys.path.insert(0, str(path))
    import evaluate_query_20261105_02 as frozen_eval
    import gates_v4_20261105 as frozen_gates
    import query_compiler_20261105_01 as frozen_compiler
    import systems_v4_20261105 as frozen_systems
    from build_heldout_cases_20261105 import build_conflict as frozen_conflict
    from query_env_20261105_02 import status_v2 as frozen_status
    return {
        "eval": frozen_eval,
        "gates": frozen_gates,
        "compiler": frozen_compiler,
        "systems": frozen_systems,
        "conflict": frozen_conflict,
        "status": frozen_status,
    }


def neutral_view(case, rows, frozen):
    return {
        "case_key": case["case_key"],
        "case_id": case["case_id"],
        "task_id": case["task_id"],
        "cutoff": case["cutoff"],
        "landmark_hours": int(case["landmark_hours"]),
        "evidence": rows,
        "conflict_groups": frozen["conflict"](rows),
    }


def main():
    frozen = load_frozen()
    failures = []
    checked = 0
    for path in sorted(fixtures_dir().glob("*.json")):
        case = load_case(path)
        validate_case(case)
        expected = case.get("release_expectations") or {}
        query_logs = [("plain", None)]
        if expected.get("query_log"):
            query_logs.append(("query", expected["query_log"]))
        for which, key in (("full", "full_evidence"), ("initial", "initial_evidence")):
            rows = sorted(case[key], key=lambda r: (r["time"], r["evidence_id"]))
            view = neutral_view(case, rows, frozen)
            full_rows = sorted(case["full_evidence"],
                               key=lambda r: (r["time"], r["evidence_id"]))
            full = neutral_view(case, full_rows, frozen)
            full["oracle_status"] = frozen["status"](full_rows)[0]

            if frozen["status"](rows) != status_v2(rows):
                failures.append(f"{path.name}/{which}: status label mismatch")
            if view["conflict_groups"] != build_conflict(
                    rows, group_id="ho-conf-01"):
                failures.append(f"{path.name}/{which}: conflict rule mismatch")
            checked += 3

            for qname, qlog in query_logs:
                ours_report = finalize_report(view, query_log=qlog)
                frozen_report = frozen["compiler"].finalize_report(view, query_log=qlog)
                if ours_report != frozen_report:
                    failures.append(
                        f"{path.name}/{which}/{qname}: compiler report mismatch")
                checked += 1

                ours_gates = gate_dicts(run_gates(view, ours_report))
                frozen_gates = [r.as_dict() for r in
                                frozen["gates"].run_gates(view, frozen_report)]
                if ours_gates != frozen_gates:
                    failures.append(f"{path.name}/{which}/{qname}: gate mismatch")
                checked += 1

                ours_eval = evaluate_case(full, view, ours_report,
                                          gate_results=run_gates(view, ours_report),
                                          query_log=qlog)
                frozen_eval = frozen["eval"].evaluate_case(
                    full, view, frozen_report,
                    gate_results=frozen["gates"].run_gates(view, frozen_report),
                    query_log=qlog)
                if ours_eval != frozen_eval:
                    failures.append(f"{path.name}/{which}/{qname}: evaluator mismatch")
                checked += 1

            ours_template = template_response(view)
            frozen_template = frozen["systems"].template_response(view)
            if ours_template != frozen_template:
                failures.append(f"{path.name}/{which}: template report mismatch")
            checked += 1

    if failures:
        print("PARITY FAILED", file=sys.stderr)
        for item in failures:
            print(f"  - {item}", file=sys.stderr)
        return 1
    print(f"parity OK: {checked} comparisons across "
          f"{len(list(fixtures_dir().glob('*.json')))} fixtures; "
          "report, gates, template, evaluator all identical")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())