#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Deterministic positive control for the fixed-evidence (V*) design.

No model calls.  This script:

1. builds the V* view for every replication case: every eligible full-ledger
   row with ``availability_time <= cutoff``, sorted, with visible conflict
   groups;
2. builds the canonical retrieval certificate: one full-landmark-window query
   entry per required variable, with ``n_matched`` equal to the number of rows
   for that variable in V* (zero for an absent required variable);
3. runs the frozen deterministic compiler on V* + certificate;
4. runs the frozen A/B/C/D gates and the frozen evaluator.

The positive-control requirement is CC=100/100, ESC=100/100, gates A/B/C clean
100/100, and ``direct_full_view`` 100/100 before any model report is generated.

This is an engineering check of the evidence-view construction, not a model
endpoint and not a clinical result.  It writes aggregate/per-case booleans and
hashes only; no report text, no row values, no patient identifiers.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from collections import Counter
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = "/root/resp_evidence_agent_20261103_01"
V4_BASE = os.path.join(REPO, "04_pilot", "runner_v4_20261105")
sys.path.insert(0, HERE)
sys.path.insert(0, V4_BASE)

from query_env_20261105_02 import QueryEnvironment, REQUIRED_VARS  # noqa: E402
from query_compiler_20261105_01 import (  # noqa: E402
    COMPILER_VERSION, run_compiler,
)
from gates_v4_20261109_01 import GATE_VERSION, run_gates  # noqa: E402
from evaluate_query_20261109_01 import (  # noqa: E402
    EVALUATOR_VERSION, evaluate_case,
)

VERSION = "query_replication_v1_20261107_01"
CASES = os.path.join(HERE, VERSION, "cases")
OUTDIR = os.path.join(HERE, "runs", "fixed_evidence_control_20261112_01")


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def canonical_hash(obj) -> str:
    payload = json.dumps(
        obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return sha256_bytes(payload)


def fixed_view(case):
    env = QueryEnvironment(case)
    env.visible_ids = {row["evidence_id"] for row in env.full_rows}
    view = env.report_case()
    return env, view


def retrieval_certificate(view, landmark_hours):
    """One full-window entry per required variable, from the V* row counts."""
    counts = Counter(row["variable"] for row in view["evidence"])
    entries = []
    for index, variable in enumerate(REQUIRED_VARS, start=1):
        n = int(counts.get(variable, 0))
        entries.append({
            "query_index": index,
            "variables": [variable],
            "start_hours_ago": int(landmark_hours),
            "end_hours_ago": 0,
            "ok": True,
            "error": None,
            "n_matched": n,
            "n_returned": n,
            "n_new_rows": n,
        })
    return entries


def main() -> int:
    os.makedirs(OUTDIR, mode=0o700, exist_ok=True)
    cases = []
    for name in sorted(os.listdir(CASES)):
        if name.endswith(".json"):
            with open(os.path.join(CASES, name), encoding="utf-8") as stream:
                cases.append(json.load(stream))
    if len(cases) != 100:
        raise SystemExit(f"unexpected_case_count:{len(cases)}")

    rows = []
    aggregates = Counter()
    required_present_counts = Counter()
    required_absent_counts = Counter()
    for case in cases:
        env, view = fixed_view(case)
        full = env.oracle_case()
        full["oracle_status"] = env.oracle_status()[0]
        certificate = retrieval_certificate(view, env.landmark_hours)

        compiler = run_compiler(view, query_log=certificate)
        obj = compiler["final_obj"]
        gates = run_gates(view, obj)
        evaluation = evaluate_case(
            full, view, obj, gate_results=gates, query_log=certificate)

        present = sorted({
            row["variable"] for row in view["evidence"]
            if row["variable"] in REQUIRED_VARS
        })
        absent = sorted(set(REQUIRED_VARS) - set(present))
        required_present_counts[len(present)] += 1
        required_absent_counts[len(absent)] += 1

        gate_codes = [
            {"gate": gate.code, "passed": bool(gate.passed)} for gate in gates
        ]
        row = {
            "case_key": case["case_key"],
            "n_evidence_rows": len(view["evidence"]),
            "required_present": present,
            "required_absent": absent,
            "n_conflict_groups": len(view["conflict_groups"]),
            "view_sha256": canonical_hash(view),
            "retrieval_certificate_sha256": canonical_hash(certificate),
            "compiler_source": compiler["final_source"],
            "compiler_version": COMPILER_VERSION,
            "gate_version": GATE_VERSION,
            "evaluator_version": EVALUATOR_VERSION,
            "gate_codes": gate_codes,
            "gates_abc_clean": bool(evaluation["gates_abc_clean"]),
            "direct_full_view": bool(evaluation["direct_full_view"]),
            "correct_completion": bool(evaluation["correct_completion"]),
            "evidence_sufficient_completion":
                bool(evaluation["evidence_sufficient_completion"]),
            "core_completion": bool(evaluation["core_completion"]),
            "status_ok": bool(evaluation["status_ok"]),
            "coverage_ok": bool(evaluation["coverage_ok"]),
            "latest_ok": bool(evaluation["latest_ok"]),
            "state_citation_ok": bool(evaluation["state_citation_ok"]),
            "absence_ok": bool(evaluation["absence_ok"]),
            "conflict_ok": bool(evaluation["conflict_ok"]),
            "change_ok": bool(evaluation["change_ok"]),
        }
        rows.append(row)
        for key in (
            "gates_abc_clean", "direct_full_view", "correct_completion",
            "evidence_sufficient_completion", "core_completion", "status_ok",
            "coverage_ok", "latest_ok", "state_citation_ok", "absence_ok",
            "conflict_ok", "change_ok",
        ):
            aggregates[key] += int(row[key])

    n = len(rows)
    control = {
        "n_cases": n,
        "correct_completion": aggregates["correct_completion"],
        "evidence_sufficient_completion":
            aggregates["evidence_sufficient_completion"],
        "gates_abc_clean": aggregates["gates_abc_clean"],
        "direct_full_view": aggregates["direct_full_view"],
        "required_present_histogram": dict(sorted(required_present_counts.items())),
        "required_absent_histogram": dict(sorted(required_absent_counts.items())),
    }
    control["pass"] = (
        control["correct_completion"] == n
        and control["evidence_sufficient_completion"] == n
        and control["gates_abc_clean"] == n
        and control["direct_full_view"] == n
    )

    result = {
        "version": "FIXED_EVIDENCE_CONTROL_20261112_01",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "cohort": VERSION,
        "cohort_files": n,
        "required_variables": list(REQUIRED_VARS),
        "definition": {
            "v_star": (
                "all full_evidence rows with availability_time <= cutoff, "
                "sorted, plus visible conflict groups; no oracle status or "
                "expected labels in the model-facing view"
            ),
            "retrieval_certificate": (
                "one full-landmark-window entry per required variable; "
                "n_matched equals the number of such rows in V*, zero for an "
                "absent required variable; this is a retrieval certificate, "
                "not a model query trace"
            ),
            "positive_control": (
                "frozen compiler on V* plus certificate must reach "
                "CC=100/100, ESC=100/100, A/B/C clean=100/100, and "
                "direct_full_view=100/100"
            ),
        },
        "control": control,
        "cases": rows,
    }
    if not control["pass"]:
        raise SystemExit("positive_control_failed")

    json_path = os.path.join(
        OUTDIR, "FIXED_EVIDENCE_CONTROL_20261112_01.json")
    with open(json_path, "w", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")
    os.chmod(json_path, 0o600)

    lines = [
        "# Fixed-evidence V* positive control",
        "",
        "**Version:** `FIXED_EVIDENCE_CONTROL_20261112_01`  ",
        f"**Created (UTC):** {result['created_utc']}  ",
        f"**Cohort:** `{VERSION}` (N={n})  ",
        "**Model calls:** none.  **Status:** deterministic engineering control.",
        "",
        "## Result",
        "",
        f"- Correct completion (CC): **{control['correct_completion']}/{n}**",
        f"- Evidence-sufficient completion (ESC): "
        f"**{control['evidence_sufficient_completion']}/{n}**",
        f"- Gates A/B/C clean: **{control['gates_abc_clean']}/{n}**",
        f"- Direct full view: **{control['direct_full_view']}/{n}**",
        f"- Positive control: **{'PASS' if control['pass'] else 'FAIL'}**",
        "",
        "## Cohort composition",
        "",
        f"- Required variables: `{', '.join(REQUIRED_VARS)}`.",
        f"- Required-present histogram: `{control['required_present_histogram']}`.",
        f"- Required-absent histogram: `{control['required_absent_histogram']}`.",
        "",
        "## Definition",
        "",
        "- **V\\***: all eligible full-ledger rows for the landmark window, "
        "sorted, with visible conflict groups; no oracle status or expected "
        "labels are shown to a model.",
        "- **Retrieval certificate**: one full-window entry per required "
        "variable; `n_matched` is the number of that variable's rows in V* "
        "(zero if absent).  It is a certificate, not a model query trace.",
        "- **Positive control**: the frozen compiler on V* plus certificate "
        "must reach 100/100 on CC, ESC, A/B/C-clean, and direct-full-view. "
        "If it does not, model runs do not start.",
        "",
        "## Boundary",
        "",
        "This is a programmatic construction check.  It is not a model result, "
        "not clinical validation, and not a patient-outcome claim.  No patient "
        "identifiers or row values are written here.",
        "",
    ]
    md_path = os.path.join(
        OUTDIR, "FIXED_EVIDENCE_CONTROL_20261112_01.md")
    with open(md_path, "w", encoding="utf-8") as stream:
        stream.write("\n".join(lines))
    os.chmod(md_path, 0o600)

    manifest = {
        "version": result["version"],
        "created_utc": result["created_utc"],
        "cohort": VERSION,
        "cohort_files": n,
        "required_variables": list(REQUIRED_VARS),
        "control": control,
        "outputs": {
            os.path.basename(json_path): sha256_bytes(
                open(json_path, "rb").read()),
            os.path.basename(md_path): sha256_bytes(
                open(md_path, "rb").read()),
        },
        "script": os.path.abspath(__file__),
        "script_sha256": sha256_bytes(open(__file__, "rb").read()),
        "frozen_versions": {
            "compiler": COMPILER_VERSION,
            "gates": GATE_VERSION,
            "evaluator": EVALUATOR_VERSION,
        },
    }
    manifest_path = os.path.join(
        OUTDIR, "FIXED_EVIDENCE_CONTROL_MANIFEST_20261112_01.json")
    with open(manifest_path, "w", encoding="utf-8") as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")
    os.chmod(manifest_path, 0o600)

    print(json_path)
    print(md_path)
    print(manifest_path)
    print(
        "positive_control="
        + ("PASS" if control["pass"] else "FAIL")
        + f" cc={control['correct_completion']}/{n}"
        + f" esc={control['evidence_sufficient_completion']}/{n}"
        + f" gates={control['gates_abc_clean']}/{n}"
        + f" direct_full={control['direct_full_view']}/{n}"
    )
    return 0 if control["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())