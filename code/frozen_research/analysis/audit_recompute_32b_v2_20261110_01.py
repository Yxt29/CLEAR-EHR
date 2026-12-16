#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Offline re-computation check for the completed 32B v2 exploratory run.

No model calls, no network, no new data.  Rebuilds each final view from the
stored query log, re-runs the frozen guarded gates and evaluator, and compares
the recomputed evaluation with the stored evaluation for all 400 reports.

This is an acceptance/audit helper, not a new primary analysis.  Aggregate
output only; no patient identifiers or raw model text.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path("/root/resp_evidence_agent_20261103_01/08_query_env_20261105_01")
REPO = Path("/root/resp_evidence_agent_20261103_01")
V4_BASE = REPO / "04_pilot" / "runner_v4_20261105"
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(V4_BASE))

from query_env_20261105_02 import QueryEnvironment  # noqa: E402
from evaluate_query_20261105_02 import query_summary  # noqa: E402
from evaluate_query_20261109_01 import evaluate_case as safe_evaluate_case  # noqa: E402
from gates_v4_20261109_01 import run_gates as safe_run_gates  # noqa: E402

RUN = BASE / "runs" / "query_32b_exploratory_run_v2_20261109_01"
CASES = BASE / "query_formal_v1_20261105_02" / "cases"
OUT = RUN / "audit_recompute_20261110_01"
OUT.mkdir(parents=True, exist_ok=True)
os.chmod(OUT, 0o700)

METRICS = (
    "status", "status_ok", "under_answer", "over_answer", "coverage_ok",
    "latest_ok", "state_citation_ok", "absence_ok", "conflict_ok",
    "change_ok", "p7_ok", "gates_abc_clean", "core_completion",
    "correct_completion", "evidence_sufficient_completion",
)
ARMS = ("D_initial_32B", "E_initial_32B", "Q_agent_32B", "Q_compiler_32B")
MODEL_ARMS = ("D_initial_32B", "E_initial_32B", "Q_agent_32B")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_cases():
    out = {}
    for path in sorted(CASES.glob("*.json")):
        case = json.loads(path.read_text(encoding="utf-8"))
        out[case["case_key"]] = case
    return out


def load_reports():
    rows = []
    for line in (RUN / "reports.jsonl").open(encoding="utf-8"):
        if line.strip():
            rows.append(json.loads(line))
    return rows


def full_case_for(case):
    env = QueryEnvironment(case)
    env.visible_ids = {row["evidence_id"] for row in env.full_rows}
    full = env.oracle_case()
    full["oracle_status"] = env.oracle_status()[0]
    return full


def replay_env(case, qlog):
    env = QueryEnvironment(case)
    for item in qlog or []:
        env.query(item.get("variables"), item.get("start_hours_ago"),
                  item.get("end_hours_ago"))
    return env


def recompute(case, row):
    arm = row["arm"]
    full = full_case_for(case)
    if arm in ("D_initial_32B", "E_initial_32B"):
        env = QueryEnvironment(case)
        final_case = env.report_case()
    else:
        env = replay_env(case, (row.get("query") or {}).get("query_log") or [])
        final_case = env.report_case()
    qs = query_summary(env)
    obj = row.get("final_obj")
    gates = safe_run_gates(final_case, obj) if isinstance(obj, dict) else None
    evaluation = safe_evaluate_case(
        full, final_case, obj, gate_results=gates,
        query_log=qs["query_log"])
    return evaluation, qs


def main():
    cases = load_cases()
    rows = load_reports()
    mismatch_by_field = Counter()
    mismatch_by_arm = Counter()
    examples = []
    exception_counts = Counter()
    recomputed_summary = defaultdict(lambda: {
        "n": 0, "correct_completion": 0,
        "evidence_sufficient_completion": 0,
        "model_sourced_total": 0, "model_sourced_correct": 0,
        "template_total": 0, "template_correct": 0,
        "compiler_total": 0, "compiler_correct": 0,
    })

    for row in rows:
        case = cases[row["case_key"]]
        evaluation, qs = recompute(case, row)
        stored = row.get("evaluation") or {}
        if evaluation.get("evaluation_exception"):
            exception_counts["recomputed_" + evaluation["evaluation_exception"]] += 1
        if stored.get("evaluation_exception"):
            exception_counts["stored_" + stored["evaluation_exception"]] += 1
        bad = []
        for key in METRICS:
            if evaluation.get(key) != stored.get(key):
                bad.append(key)
                mismatch_by_field[key] += 1
        # Gate codes are compared as normalized sorted tuples of (gate, passed).
        def gate_norm(ev):
            return tuple(sorted(
                (item.get("gate"), bool(item.get("passed")))
                for item in (ev.get("gate_codes") or [])))
        if gate_norm(evaluation) != gate_norm(stored):
            bad.append("gate_codes")
            mismatch_by_field["gate_codes"] += 1
        if bad:
            mismatch_by_arm[row["arm"]] += 1
            if len(examples) < 20:
                examples.append({
                    "case_key": row["case_key"],
                    "arm": row["arm"],
                    "fields": bad,
                })
        s = recomputed_summary[row["arm"]]
        s["n"] += 1
        s["correct_completion"] += bool(evaluation.get("correct_completion"))
        s["evidence_sufficient_completion"] += bool(
            evaluation.get("evidence_sufficient_completion"))
        source = row.get("final_source")
        correct = bool(evaluation.get("correct_completion"))
        if source == "model":
            s["model_sourced_total"] += 1
            s["model_sourced_correct"] += int(correct)
        elif source == "template":
            s["template_total"] += 1
            s["template_correct"] += int(correct)
        elif source == "compiler":
            s["compiler_total"] += 1
            s["compiler_correct"] += int(correct)

    result = {
        "audit_version": "audit_recompute_32b_v2_20261110_01",
        "run": str(RUN),
        "reports_sha256": sha256_file(RUN / "reports.jsonl"),
        "sentinel_sha256": sha256_file(
            RUN / "QUERY_32B_EXPLORATORY_V2_SENTINEL_20261109_01.txt"),
        "n_reports": len(rows),
        "n_cases": len({row["case_key"] for row in rows}),
        "arms": sorted({row["arm"] for row in rows}),
        "metric_mismatch_counts": dict(mismatch_by_field),
        "mismatch_cases_by_arm": dict(mismatch_by_arm),
        "mismatch_examples": examples,
        "evaluation_exception_counts": dict(exception_counts),
        "recomputed_summary": dict(recomputed_summary),
        "status": "PASS" if not mismatch_by_field else "FAIL",
        "boundary": [
            "Offline re-computation only; no model calls and no new data.",
            "Uses the frozen guarded gates/evaluator; not an independent reimplementation.",
            "Aggregate output only; no clinical claim.",
        ],
    }
    (OUT / "AUDIT_RECOMPUTE_32B_V2_20261110_01.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    os.chmod(OUT / "AUDIT_RECOMPUTE_32B_V2_20261110_01.json", 0o600)

    lines = [
        "# 32B v2 offline re-computation check",
        "",
        f"- Status: **{result['status']}**",
        f"- Reports: {len(rows)} / cases: {result['n_cases']} / arms: {len(result['arms'])}",
        f"- Reports SHA256: `{result['reports_sha256']}`",
        f"- Sentinel SHA256: `{result['sentinel_sha256']}`",
        "- No model calls, no new data; frozen guarded gates/evaluator.",
        "",
        "## Re-computed arm summary",
        "",
        "| Arm | n | CC | ESC | model-sourced CC | template CC | compiler CC |",
        "|---|---|---|---|---|---|---|",
    ]
    for arm in ARMS:
        s = result["recomputed_summary"].get(arm)
        if not s:
            continue
        lines.append(
            f"| {arm} | {s['n']} | {s['correct_completion']} | "
            f"{s['evidence_sufficient_completion']} | "
            f"{s['model_sourced_correct']}/{s['model_sourced_total']} | "
            f"{s['template_correct']}/{s['template_total']} | "
            f"{s['compiler_correct']}/{s['compiler_total']} |")
    lines += [
        "",
        "## Stored-vs-recomputed mismatches",
        "",
        f"- Mismatch fields: `{result['metric_mismatch_counts'] or 'none'}`",
        f"- Cases with any mismatch by arm: `{result['mismatch_cases_by_arm'] or 'none'}`",
        f"- Evaluation exceptions: `{result['evaluation_exception_counts'] or 'none'}`",
        "",
        "**PASS** means the stored evaluation fields match a fresh replay through "
        "the frozen guarded gates/evaluator. It is not an independent "
        "reimplementation and carries no clinical claim.",
        "",
    ]
    (OUT / "AUDIT_RECOMPUTE_32B_V2_20261110_01.md").write_text(
        "\n".join(lines), encoding="utf-8")
    os.chmod(OUT / "AUDIT_RECOMPUTE_32B_V2_20261110_01.md", 0o600)
    print("\n".join(lines))


if __name__ == "__main__":
    main()