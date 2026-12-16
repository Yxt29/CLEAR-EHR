#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Aggregate analysis for the independent replication cohort (v03).

v03 corrects the acquisition diagnostic.  v02's ``acquisition()`` used
``evaluation.coverage_ok`` -- whether the report cites every available
required variable -- and labeled it "view complete".  That is a report-side
metric.  v03 computes the same oracle-ledger view definition used by
``diagnostic_acquisition_vs_report_20261106_01``: every required variable
available in the oracle eligible ledger must be visible in the final view AND
its oracle latest row must be visible.  The report-side metric is retained
separately as ``report_coverage``.

Primary H1: Q_agent vs T_rule on correct_completion (paired exact McNemar).
Secondary: Q_agent vs E_initial; Q_compiler vs Q_agent (Holm over two).
Also reports per-cohort and pre-specified secondary pooled 200-patient
descriptive analysis.  No patient identifiers are printed.

The script refuses partial runs.  It does not modify the frozen run.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import Counter, defaultdict

from scipy.stats import binomtest

BASE = "/root/resp_evidence_agent_20261103_01/08_query_env_20261105_01"
REPO = "/root/resp_evidence_agent_20261103_01"
RUN_VERSION = "query_replication_run_v1_20261107_01"
SENTINEL_NAME = "QUERY_REPLICATION_RUN_SENTINEL_20261107_01.txt"
CASE_VERSION = "query_replication_v1_20261107_01"
FORMAL_RUN = "query_formal_run_v1_20261105_01"
FORMAL_SENTINEL = "QUERY_FORMAL_RUN_SENTINEL_20261105_01.txt"
FORMAL_CASE_VERSION = "query_formal_v1_20261105_02"
ARMS = ("T_rule", "E_initial", "Q_agent", "Q_compiler")
MODEL_ARMS = ("E_initial", "Q_agent")
PRIMARY = ("Q_agent", "T_rule")
SECONDARY = (("Q_agent", "E_initial"), ("Q_compiler", "Q_agent"))
DESCRIPTIVE = (("Q_compiler", "T_rule"), ("E_initial", "T_rule"))
LABEL = ("active-query engineering evaluation; programmatic labels; "
         "no clinical signoff; independent replication cohort")

V4_BASE = "/root/resp_evidence_agent_20261103_01/04_pilot/runner_v4_20261105"
sys.path.insert(0, BASE)
sys.path.insert(0, V4_BASE)
import analyze_query_formal_v1_20261105_01 as fa  # noqa: E402
from query_env_20261105_02 import REQUIRED_VARS  # noqa: E402

# arm_summary/failure_cases consult these module globals in fa.
fa.MODEL_ARMS = MODEL_ARMS


def load_cases(version):
    cases = {}
    path = os.path.join(BASE, version, "cases")
    for name in sorted(os.listdir(path)):
        if name.endswith(".json"):
            with open(os.path.join(path, name), encoding="utf-8") as stream:
                case = json.load(stream)
            cases[case["case_key"]] = case
    return cases


def load_sentinel(run_dir, name):
    path = os.path.join(run_dir, name)
    sentinel = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as stream:
            for line in stream:
                if "=" in line:
                    key, value = line.strip().split("=", 1)
                    sentinel[key] = value
    return sentinel, path


def load_reports(run_version):
    run_dir = os.path.join(BASE, "runs", run_version)
    path = os.path.join(run_dir, "reports.jsonl")
    rows = []
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                rows.append(json.loads(line))
    return run_dir, rows


def paired_ci(pair):
    n = pair["n_pairs"]
    b = pair["a_only"]
    c = pair["b_only"]
    d = (b - c) / n if n else None
    if not n:
        return [None, None]
    var = (b + c - (b - c) ** 2 / n) / (n ** 2)
    se = math.sqrt(max(var, 0.0))
    return [round(d - 1.959963984540054 * se, 4),
            round(d + 1.959963984540054 * se, 4)]


def describe_pair(pair):
    pair = dict(pair)
    pair["difference_ci95"] = paired_ci(pair)
    return pair


def replication_status(pair):
    lo, hi = pair["difference_ci95"]
    d = pair["difference_a_minus_b"]
    if d < 0 and hi is not None and hi < 0:
        return "consistent"
    if d < 0:
        return "directionally_consistent_inconclusive"
    return "not_replicated"


def attribution(rows, arm):
    out = Counter()
    for row in rows:
        if row.get("arm") != arm:
            continue
        ev = row.get("evaluation") or {}
        cc = bool(ev.get("correct_completion"))
        source = row.get("final_source") or "unknown"
        out["n"] += 1
        out[f"source_{source}"] += 1
        if cc:
            out["correct_total"] += 1
            out[f"correct_source_{source}"] += 1
        if arm in MODEL_ARMS and row.get("model_parse_ok") is False:
            out["model_parse_failures"] += 1
        if (row.get("timing") or {}).get("hit_output_cap"):
            out["output_cap_hits"] += 1
    return dict(out)


def acquisition_diag(case, row):
    """Oracle-ledger view completeness, same definition as the formal diagnostic.

    Complete = every required variable available in the oracle eligible ledger
    is present in the final visible view AND its oracle latest row is visible.
    """
    qlog = (row.get("query") or {}).get("query_log") or []
    visible, view_case = fa.replay_view(case, qlog)
    _, oracle_case = fa.oracle_view(case)
    oracle_rows = oracle_case.get("evidence") or []
    by_var = defaultdict(list)
    for rec in oracle_rows:
        by_var[rec["variable"]].append(rec)
    available = [name for name in REQUIRED_VARS if by_var.get(name)]
    view_vars = {rec["variable"] for rec in (view_case.get("evidence") or [])}
    latest = {name: max(by_var[name], key=lambda rec: rec["time"])["evidence_id"]
              for name in available}
    return {
        "complete": (all(name in view_vars for name in available)
                     and all(eid in visible for eid in latest.values())),
        "available_required": available,
        "missing_vars": [name for name in available
                         if name not in view_vars],
        "missing_latest": [name for name in available
                           if latest[name] not in visible],
        "visible_ids": visible,
    }


def acquisition(rows, arm, cases):
    out = Counter()
    for row in rows:
        if row.get("arm") != arm:
            continue
        ev = row.get("evaluation") or {}
        q = row.get("query") or {}
        diag = acquisition_diag(cases[row["case_key"]], row)
        complete = bool(diag["complete"])
        out["n"] += 1
        out["view_complete"] += int(complete)
        out["view_complete_and_correct"] += int(
            complete and bool(ev.get("correct_completion")))
        out["view_complete_and_fail"] += int(
            complete and not bool(ev.get("correct_completion")))
        out["view_incomplete"] += int(not complete)
        out["report_coverage"] += int(bool(ev.get("coverage_ok")))
        out["with_any_query"] += int(int(q.get("n_queries") or 0) > 0)
        out["queries_total"] += int(q.get("n_queries") or 0)
        out["new_rows_total"] += int(q.get("n_new_rows") or 0)
    if out["n"]:
        out["mean_queries"] = round(out["queries_total"] / out["n"], 3)
        out["mean_new_rows"] = round(out["new_rows_total"] / out["n"], 3)
    return dict(out)


def acquisition_reconciliation(rows, cases):
    """Per-case check that the two arms really share one view per case."""
    by = {(row["arm"], row["case_key"]): row for row in rows}
    trace_mismatch = []
    view_mismatch = []
    incomplete = []
    coverage_diff = []
    for case_key in sorted(cases):
        a = by[("Q_agent", case_key)]
        b = by[("Q_compiler", case_key)]
        qa = (a.get("query") or {}).get("query_log") or []
        qb = (b.get("query") or {}).get("query_log") or []
        if qa != qb:
            trace_mismatch.append(case_key)
        da = acquisition_diag(cases[case_key], a)
        db = acquisition_diag(cases[case_key], b)
        if da["visible_ids"] != db["visible_ids"]:
            view_mismatch.append(case_key)
        if not da["complete"]:
            incomplete.append(case_key)
        if bool((a.get("evaluation") or {}).get("coverage_ok")) != \
                bool(da["complete"]):
            coverage_diff.append(case_key)
    return {
        "n_cases": len(cases),
        "query_trace_mismatches": trace_mismatch,
        "visible_view_mismatches": view_mismatch,
        "view_incomplete_cases": incomplete,
        "report_coverage_differs_from_view_cases": coverage_diff,
    }


def compiler_rescue(rows, cases):
    """Compiler correctness on Q_agent's complete-view primary failures."""
    by = {(row["arm"], row["case_key"]): row for row in rows}
    complete_fail = 0
    rescued = 0
    for case_key in sorted(cases):
        a = by[("Q_agent", case_key)]
        c = by[("Q_compiler", case_key)]
        diag = acquisition_diag(cases[case_key], a)
        if not diag["complete"]:
            continue
        if bool((a.get("evaluation") or {}).get("correct_completion")):
            continue
        complete_fail += 1
        rescued += int(bool(
            (c.get("evaluation") or {}).get("correct_completion")))
    return {
        "q_agent_complete_fail": complete_fail,
        "compiler_correct_on_complete_fail": rescued,
    }


def by_stratum(rows, cases):
    out = defaultdict(lambda: defaultdict(Counter))
    for row in rows:
        case = cases.get(row["case_key"]) or {}
        stratum = (case.get("gap") or {}).get("stratum") or "unknown"
        arm = row["arm"]
        ev = row.get("evaluation") or {}
        out[stratum][arm]["n"] += 1
        out[stratum][arm]["correct_completion"] += int(
            bool(ev.get("correct_completion")))
        out[stratum][arm]["evidence_sufficient_completion"] += int(
            bool(ev.get("evidence_sufficient_completion")))
        out[stratum][arm]["coverage_ok"] += int(bool(ev.get("coverage_ok")))
    return {stratum: {arm: dict(counter) for arm, counter in arms.items()}
            for stratum, arms in out.items()}


def pooled_pairs(formal_rows, repl_rows):
    pooled = formal_rows + repl_rows
    out = {}
    for a, b in [PRIMARY] + list(SECONDARY) + list(DESCRIPTIVE):
        key = f"{a}_vs_{b}"
        out[key] = {
            "replication": describe_pair(fa.paired(repl_rows, a, b)),
            "formal": describe_pair(fa.paired(formal_rows, a, b)),
            "pooled_200_secondary": describe_pair(fa.paired(pooled, a, b)),
        }
    return out


def markdown(payload):
    s = payload["summary"]
    lines = [
        "# Independent replication cohort — aggregate analysis",
        "",
        f"- Run: `{payload['run_version']}`",
        f"- Sentinel: `status={payload['sentinel'].get('status')}`, "
        f"reports={payload['sentinel'].get('reports')}",
        f"- Cohort: `{CASE_VERSION}` (N=100, patient-disjoint from formal)",
        f"- Label: **{LABEL}**",
        "- Primary H1: `Q_agent` vs `T_rule`, correct_completion, paired "
        "exact McNemar.",
        "",
        "## Arms",
        "",
        "| Arm | n | CC (95% Wilson) | ESC | coverage | status | absence | "
        "conflict | change | gates | model-sourced CC | template-sourced CC |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for arm in ARMS:
        item = s.get(arm) or {}
        ci = item.get("primary_ci95") or [None, None]
        attr = payload["attribution"].get(arm) or {}
        lines.append(
            f"| {arm} | {item.get('n')} | {item.get('correct_completion')} "
            f"({ci[0]:.3f}–{ci[1]:.3f}) | "
            f"{item.get('evidence_sufficient_completion')} | "
            f"{item.get('coverage_ok')} | {item.get('status_ok')} | "
            f"{item.get('absence_ok')} | {item.get('conflict_ok')} | "
            f"{item.get('change_ok')} | {item.get('gates_abc_clean')} | "
            f"{attr.get('correct_source_model', 0)} | "
            f"{attr.get('correct_source_template', 0)} |")
    h1 = payload["h1"]
    lines += ["", "## Primary H1 (replication cohort)", "",
              "| Comparison | A only | B only | Both | Neither | Diff (A-B) | "
              "95% CI | McNemar p | Status |",
              "|---|---|---|---|---|---|---|---|---|",
              f"| Q_agent vs T_rule | {h1['a_only']} | {h1['b_only']} | "
              f"{h1['both']} | {h1['neither']} | "
              f"{h1['difference_a_minus_b']:+.3f} | "
              f"[{h1['difference_ci95'][0]:+.3f}, "
              f"{h1['difference_ci95'][1]:+.3f}] | "
              f"{h1['mcnemar_exact_p']:.4g} | {h1['replication_status']} |"]
    lines += ["", "## Secondary comparisons (replication cohort, Holm over two)", "",
              "| Comparison | A only | B only | Diff (A-B) | McNemar p | Holm p |",
              "|---|---|---|---|---|---|"]
    for pair in payload["secondary"]:
        lines.append(
            f"| {pair['arm_a']} vs {pair['arm_b']} | {pair['a_only']} | "
            f"{pair['b_only']} | {pair['difference_a_minus_b']:+.3f} | "
            f"{pair['mcnemar_exact_p']:.4g} | "
            f"{pair['holm_adjusted_p']:.4g} |")
    lines += ["", "## Descriptive paired comparisons (replication cohort)", "",
              "| Comparison | A only | B only | Diff (A-B) | McNemar p |",
              "|---|---|---|---|---|"]
    for pair in payload["descriptive"]:
        lines.append(
            f"| {pair['arm_a']} vs {pair['arm_b']} | {pair['a_only']} | "
            f"{pair['b_only']} | {pair['difference_a_minus_b']:+.3f} | "
            f"{pair['mcnemar_exact_p']:.4g} |")
    lines += ["", "## Pooled 200 patients (secondary; formal + replication)", "",
              "| Comparison | Replication diff | Formal diff | Pooled diff | "
              "Pooled p | Pooled A only / B only |",
              "|---|---|---|---|---|---|"]
    for key, item in payload["pooled"].items():
        r = item["replication"]
        f = item["formal"]
        p = item["pooled_200_secondary"]
        lines.append(
            f"| {key.replace('_vs_', ' vs ')} | "
            f"{r['difference_a_minus_b']:+.3f} | "
            f"{f['difference_a_minus_b']:+.3f} | "
            f"{p['difference_a_minus_b']:+.3f} | "
            f"{p['mcnemar_exact_p']:.4g} | "
            f"{p['a_only']} / {p['b_only']} |")
    lines += ["", "## Acquisition diagnostic (Q_agent and Q_compiler)", "",
              "`view complete` uses the oracle-ledger definition: every required "
              "variable available in the oracle eligible ledger is visible in "
              "the final view, and its oracle latest row is visible. "
              "`report coverage` is the separate report-side `coverage_ok` "
              "metric and is not view completeness.",
              "",
              "| Arm | view complete | complete & correct | complete & fail | "
              "incomplete | report coverage | mean queries | mean new rows |",
              "|---|---|---|---|---|---|---|---|"]
    for arm in ("Q_agent", "Q_compiler"):
        item = payload["acquisition"].get(arm) or {}
        lines.append(
            f"| {arm} | {item.get('view_complete', 0)} | "
            f"{item.get('view_complete_and_correct', 0)} | "
            f"{item.get('view_complete_and_fail', 0)} | "
            f"{item.get('view_incomplete', 0)} | "
            f"{item.get('report_coverage', 0)} | "
            f"{item.get('mean_queries')} | {item.get('mean_new_rows')} |")
    rescue = payload.get("compiler_rescue") or {}
    lines += ["",
              f"Compiler correct on Q_agent's complete-view failures: "
              f"{rescue.get('compiler_correct_on_complete_fail', 0)} / "
              f"{rescue.get('q_agent_complete_fail', 0)}.",
              "",
              "Per-case reconciliation: "
              f"{len((payload.get('acquisition_reconciliation') or {}).get('query_trace_mismatches', []))} "
              "query-trace mismatches, "
              f"{len((payload.get('acquisition_reconciliation') or {}).get('visible_view_mismatches', []))} "
              "visible-view mismatches, "
              f"{len((payload.get('acquisition_reconciliation') or {}).get('view_incomplete_cases', []))} "
              "incomplete view."]
    lines += ["", "## Descriptive by stratum", "",
              "| Stratum | Arm | n | CC | ESC | coverage |",
              "|---|---|---|---|---|---|"]
    for stratum in sorted(payload["by_stratum"]):
        for arm in ARMS:
            item = payload["by_stratum"][stratum].get(arm)
            if not item:
                continue
            lines.append(
                f"| {stratum} | {arm} | {item.get('n', 0)} | "
                f"{item.get('correct_completion', 0)} | "
                f"{item.get('evidence_sufficient_completion', 0)} | "
                f"{item.get('coverage_ok', 0)} |")
    lines += ["", "## Caveats", "",
              "- Rare stratum is 1 `empty_recoverable` + 9 `empty_partial`; "
              "no inferential claim is made for it.",
              "- The pooled 200 analysis is secondary; it combines two "
              "independent cohorts and is not a single random sample.",
              "- Programmatic labels, no clinical signoff; engineering "
              "endpoints only.",
              "", f"**{LABEL}.**", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-gate-recompute", action="store_true")
    args = parser.parse_args()
    run_dir, reports = load_reports(RUN_VERSION)
    sentinel, sentinel_path = load_sentinel(run_dir, SENTINEL_NAME)
    cases = load_cases(CASE_VERSION)
    completeness = {
        "reports": len(reports),
        "expected_reports": 100 * len(ARMS),
        "cases": len({row["case_key"] for row in reports}),
        "expected_cases": 100,
        "arms": sorted({row["arm"] for row in reports}),
        "sentinel_status": sentinel.get("status"),
        "sentinel_reports": int(sentinel.get("reports", -1)),
        "sentinel_cases": int(sentinel.get("cases", -1)),
        "sentinel_arms": int(sentinel.get("arms", -1)),
        "sentinel_model_calls": int(sentinel.get("model_calls", -1)),
        "sentinel_path": sentinel_path,
    }
    if (completeness["sentinel_status"] != "ok"
            or completeness["reports"] != completeness["expected_reports"]
            or completeness["cases"] != completeness["expected_cases"]
            or completeness["arms"] != sorted(ARMS)):
        raise SystemExit(
            "run_not_complete_or_unexpected:" + json.dumps(completeness,
                                                           sort_keys=True))
    missing = set(cases) - {row["case_key"] for row in reports}
    if missing:
        raise SystemExit(f"missing_replication_cases:{len(missing)}")
    for row in reports:
        row["_analysis"] = fa.evaluate_case(
            cases[row["case_key"]], row, not args.no_gate_recompute)

    initial_answer_keys = {key for key, case in cases.items()
                           if (case.get("gap") or {}).get("gap_type")
                           == "initial_answer"}
    absent_keys = {key for key, case in cases.items()
                   if (case.get("gap") or {}).get("absent_required_at_cutoff")}
    summary = {
        arm: fa.arm_summary([row for row in reports if row["arm"] == arm],
                            initial_answer_keys, absent_keys)
        for arm in ARMS
    }
    h1 = describe_pair(fa.paired(reports, *PRIMARY))
    h1["replication_status"] = replication_status(h1)
    secondary = fa.holm([describe_pair(fa.paired(reports, a, b))
                         for a, b in SECONDARY])
    descriptive = [describe_pair(fa.paired(reports, a, b))
                   for a, b in DESCRIPTIVE]

    formal_dir, formal_rows = load_reports(FORMAL_RUN)
    formal_sentinel, formal_sentinel_path = load_sentinel(
        formal_dir, FORMAL_SENTINEL)
    formal_cases = load_cases(FORMAL_CASE_VERSION)
    if (formal_sentinel.get("status") != "ok"
            or len(formal_rows) != 900
            or len({row["case_key"] for row in formal_rows}) != 100
            or set(cases) & set(formal_cases)):
        raise SystemExit("formal_run_invalid_or_case_overlap")
    pooled = pooled_pairs(formal_rows, reports)

    payload = {
        "analysis_version": "analysis_query_replication_v1_20261107_03",
        "analysis_note": "v03 corrects the acquisition metric; v02's "
                         "view_complete used evaluation.coverage_ok, a "
                         "report-side metric.",
        "acquisition_definition": "every required variable available in the "
                                  "oracle eligible ledger is visible in the "
                                  "final view AND its oracle latest row is "
                                  "visible",
        "run_version": RUN_VERSION,
        "run_dir": run_dir,
        "cohort": CASE_VERSION,
        "cohort_role": "independent_replication",
        "replication_of": FORMAL_CASE_VERSION,
        "label": LABEL,
        "sentinel": sentinel,
        "completeness": completeness,
        "summary": summary,
        "h1": h1,
        "secondary": secondary,
        "descriptive": descriptive,
        "pooled": pooled,
        "attribution": {arm: attribution(reports, arm) for arm in ARMS},
        "acquisition": {arm: acquisition(reports, arm, cases)
                        for arm in ("Q_agent", "Q_compiler")},
        "acquisition_reconciliation": acquisition_reconciliation(
            reports, cases),
        "compiler_rescue": compiler_rescue(reports, cases),
        "by_gap": fa.by_gap(reports),
        "by_hour": fa.by_hour(reports),
        "by_stratum": by_stratum(reports, cases),
        "failures": {arm: fa.failure_cases(reports, arm) for arm in ARMS},
        "formal_reference": {
            "run_version": FORMAL_RUN,
            "sentinel_path": formal_sentinel_path,
            "sentinel_status": formal_sentinel.get("status"),
            "reports": len(formal_rows),
            "cases": len({row["case_key"] for row in formal_rows}),
        },
        "primary_denominator": 100,
        "pooled_denominator": 200,
        "development_only": False,
        "programmatic_reference_labels": True,
        "clinical_signoff": False,
        "gate_recompute": not args.no_gate_recompute,
    }
    out_json = os.path.join(run_dir, "analysis_query_replication_v1_20261107_03.json")
    out_md = os.path.join(run_dir, "analysis_query_replication_v1_20261107_03.md")
    with open(out_json, "w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True)
    os.chmod(out_json, 0o600)
    text = markdown(payload)
    with open(out_md, "w", encoding="utf-8") as stream:
        stream.write(text)
    os.chmod(out_md, 0o600)
    print(text)


if __name__ == "__main__":
    main()
