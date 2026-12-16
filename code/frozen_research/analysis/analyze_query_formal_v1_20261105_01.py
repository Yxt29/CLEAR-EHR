#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Aggregate analysis for the formal active-query run (9 arms, N=100).

Reads the frozen run, verifies the sentinel and report completeness, recomputes
gates A/B/C/D offline from each stored final object, and writes aggregate JSON
and Markdown.  No model call, no modification of the run.

Confirmatory comparisons (correct_completion, paired by case, two-sided McNemar
exact, Holm across three):

  Q_agent vs T_rule
  Q_agent vs Q_nogap
  Q_agent vs E_initial

All other comparisons are descriptive.  Aggregate only: no clinical rows or
patient identifiers are printed.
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
DEFAULT_RUN = "query_formal_run_v1_20261105_01"
SENTINEL_NAME = "QUERY_FORMAL_RUN_SENTINEL_20261105_01.txt"
CASE_VERSION = "query_formal_v1_20261105_02"

ARMS = ("T_initial", "T_full", "T_fixed", "T_rule",
        "D_initial", "E_initial", "Q_agent", "Q_compiler", "Q_nogap")
MODEL_ARMS = ("D_initial", "E_initial", "Q_agent", "Q_nogap")
CONFIRMATORY = (
    ("Q_agent", "T_rule"),
    ("Q_agent", "Q_nogap"),
    ("Q_agent", "E_initial"),
)
DESCRIPTIVE = (
    ("Q_compiler", "T_rule"),
    ("Q_agent", "Q_compiler"),
    ("T_rule", "T_fixed"),
    ("T_rule", "T_initial"),
    ("T_full", "T_rule"),
    ("E_initial", "D_initial"),
)
METRICS = ("core_completion", "correct_completion",
           "evidence_sufficient_completion", "status_ok",
           "coverage_ok", "latest_ok", "state_citation_ok", "absence_ok",
           "conflict_ok", "change_ok", "p7_ok", "under_answer", "over_answer",
           "gates_abc_clean")
Z = 1.959963984540054
LABEL = ("active-query engineering evaluation; programmatic labels; "
         "no clinical signoff")


def load_cases():
    cases = {}
    path = os.path.join(BASE, CASE_VERSION, "cases")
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


def wilson(k, n):
    if n == 0:
        return [None, None]
    p = k / n
    denom = 1.0 + Z * Z / n
    centre = (p + Z * Z / (2.0 * n)) / denom
    half = Z * math.sqrt(p * (1.0 - p) / n + Z * Z / (4.0 * n * n)) / denom
    return [round(max(0.0, centre - half), 4),
            round(min(1.0, centre + half), 4)]


def mean(values):
    return round(sum(values) / len(values), 3) if values else None


def median(values):
    if not values:
        return None
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return round((ordered[mid - 1] + ordered[mid]) / 2.0, 3)


def gate_map(results):
    out = {}
    for result in results:
        code = getattr(result, "code", None) or getattr(result, "gate", None)
        out[code] = bool(getattr(result, "passed", False))
    return out


def stored_gate_map(evaluation):
    return {item.get("gate"): bool(item.get("passed"))
            for item in (evaluation.get("gate_codes") or [])}


def collect_citation_ids(obj):
    ids = set()
    for key in ("state", "support", "changes", "conflicts", "claims"):
        for item in obj.get(key) or []:
            for eid in item.get("evidence_ids") or []:
                ids.add(eid)
    for item in obj.get("uncertainties") or []:
        for eid in item.get("missing_or_conflicting") or []:
            ids.add(eid)
    return ids


def replay_view(case, query_log):
    from query_env_20261105_02 import QueryEnvironment
    env = QueryEnvironment(case)
    for item in query_log or []:
        env.query(item.get("variables"), item.get("start_hours_ago"),
                  item.get("end_hours_ago"))
    view_case = env.report_case()
    return {row["evidence_id"] for row in view_case["evidence"]}, view_case


def oracle_view(case):
    from query_env_20261105_02 import QueryEnvironment
    env = QueryEnvironment(case)
    env.visible_ids = {row["evidence_id"] for row in env.full_rows}
    view_case = env.oracle_case()
    return {row["evidence_id"] for row in view_case["evidence"]}, view_case


def query_structure(case, query_log):
    landmark = float(case["landmark_hours"])
    violations = Counter()
    for item in query_log or []:
        variables = item.get("variables") or []
        try:
            start = float(item.get("start_hours_ago"))
            end = float(item.get("end_hours_ago"))
        except (TypeError, ValueError):
            violations["unparseable_window"] += 1
            continue
        if len(variables) > 3:
            violations["more_than_3_variables"] += 1
        if start > landmark + 1e-9:
            violations["start_beyond_landmark"] += 1
        if end < -1e-9:
            violations["negative_end"] += 1
        if start < end - 1e-9:
            violations["start_before_end"] += 1
        if int(item.get("n_returned") or 0) > 10:
            violations["more_than_10_returned"] += 1
    if len(query_log or []) > 3:
        violations["more_than_3_queries"] += 1
    if sum(int(item.get("n_new_rows") or 0)
           for item in (query_log or [])) > 30:
        violations["more_than_30_new_rows"] += 1
    return violations


def evaluate_case(case, row, recompute):
    from gates_v4_20261105 import run_gates
    evaluation = row.get("evaluation") or {}
    qlog = (row.get("query") or {}).get("query_log") or []
    if row.get("oracle_retrieval_arm"):
        visible, view_case = oracle_view(case)
    else:
        visible, view_case = replay_view(case, qlog)
    recomputed = None
    mismatch = None
    if recompute:
        try:
            recomputed = gate_map(run_gates(view_case, row["final_obj"]))
            stored = stored_gate_map(evaluation)
            mismatch = any(recomputed.get(code) != stored.get(code)
                           for code in ("A", "B", "C", "D")
                           if code in recomputed or code in stored)
        except Exception as exc:  # recorded as a diagnostic, not a stop
            recomputed = {"error": type(exc).__name__}
    cited = collect_citation_ids(row.get("final_obj") or {})
    return {
        "recomputed_gates": recomputed,
        "gate_mismatch": mismatch,
        "cited_ids_not_visible": len(cited - visible),
        "query_structure": dict(query_structure(case, qlog)),
    }


def arm_summary(rows, initial_answer_keys, absent_keys):
    n = len(rows)
    item = {"n": n}
    for metric in METRICS:
        item[metric] = sum(1 for row in rows
                           if (row.get("evaluation") or {}).get(metric))
    item["primary_ci95"] = wilson(item["correct_completion"], n)
    item["esc_ci95"] = wilson(item["evidence_sufficient_completion"], n)
    sources = Counter(row.get("final_source") for row in rows)
    item["final_source"] = dict(sources)
    item["fallback_applied"] = sum(1 for row in rows
                                   if row.get("fallback_applied"))
    item["model_parse_failures"] = sum(
        1 for row in rows if row.get("arm") in MODEL_ARMS
        and not row.get("model_parse_ok"))
    item["output_cap_hits"] = sum(
        1 for row in rows
        if (row.get("timing") or {}).get("hit_output_cap"))
    item["abstained"] = sum(
        1 for row in rows if (row.get("final_obj") or {}).get("abstained"))
    item["gate_failures"] = dict(Counter(
        failure.get("gate") for row in rows
        for failure in ((row.get("evaluation") or {}).get("gate_codes") or [])
        if not failure.get("passed")))
    item["recomputed_gate_mismatch_cases"] = sum(
        1 for row in rows if row.get("_analysis", {}).get("gate_mismatch"))
    item["recomputed_gate_errors"] = sum(
        1 for row in rows
        if isinstance(row.get("_analysis", {}).get("recomputed_gates"), dict)
        and "error" in row["_analysis"]["recomputed_gates"])
    q = [row.get("query") or {} for row in rows]
    item["mean_queries"] = mean([row.get("n_queries", 0) for row in q])
    item["median_queries"] = median([row.get("n_queries", 0) for row in q])
    item["cases_with_any_query"] = sum(1 for row in q
                                       if int(row.get("n_queries", 0)) > 0)
    item["mean_new_rows"] = mean([row.get("n_new_rows", 0) for row in q])
    item["invalid_queries"] = sum(row.get("n_invalid_queries", 0) for row in q)
    item["empty_queries"] = sum(row.get("n_empty_queries", 0) for row in q)
    item["query_structure_violations"] = dict(Counter(
        key for row in rows
        for key, value in (row.get("_analysis", {}).get("query_structure") or {}).items()
        for _ in range(value)))
    item["cited_ids_not_visible"] = sum(
        row.get("_analysis", {}).get("cited_ids_not_visible", 0) for row in rows)
    item["cases_with_invisible_citation"] = sum(
        1 for row in rows
        if row.get("_analysis", {}).get("cited_ids_not_visible", 0) > 0)
    item["unjustified_absent_cases"] = sum(
        1 for row in rows
        if ((row.get("evaluation") or {}).get("unjustified_absent_vars") or []))
    item["undeclared_absent_cases"] = sum(
        1 for row in rows
        if ((row.get("evaluation") or {}).get("undeclared_absent_vars") or []))
    item["false_absent_cases"] = sum(
        1 for row in rows
        if ((row.get("evaluation") or {}).get("false_absent_vars") or []))
    item["absence_cases"] = sum(1 for row in rows
                                if row["case_key"] in absent_keys)
    item["absence_ok_on_absent_cases"] = sum(
        1 for row in rows
        if row["case_key"] in absent_keys
        and (row.get("evaluation") or {}).get("absence_ok"))
    item["initial_answer_cases"] = sum(1 for row in rows
                                       if row["case_key"] in initial_answer_keys)
    item["initial_answer_with_query"] = sum(
        1 for row in rows
        if row["case_key"] in initial_answer_keys
        and int((row.get("query") or {}).get("n_queries", 0)) > 0)
    item["initial_answer_unnecessary_query_rate"] = (
        round(item["initial_answer_with_query"] / item["initial_answer_cases"], 3)
        if item["initial_answer_cases"] else None)
    item["planner_calls"] = sum(
        len(((row.get("planner") or {}).get("planner_rounds")) or [])
        for row in rows)
    item["planner_parse_failures"] = sum(
        ((row.get("planner") or {}).get("planner_parse_failures") or 0)
        for row in rows)
    item["mean_report_seconds"] = mean([
        (row.get("timing") or {}).get("model_wall_seconds") for row in rows
        if (row.get("timing") or {}).get("model_wall_seconds") is not None])
    return item


def by_gap(rows):
    out = defaultdict(lambda: defaultdict(Counter))
    for row in rows:
        gap = row.get("gap_type") or "unknown"
        arm = row.get("arm")
        for metric in ("core_completion", "correct_completion",
                       "evidence_sufficient_completion", "status_ok",
                       "absence_ok", "conflict_ok", "change_ok"):
            if (row.get("evaluation") or {}).get(metric):
                out[gap][arm][metric] += 1
        out[gap][arm]["n"] += 1
    return {gap: {arm: dict(counter) for arm, counter in arms.items()}
            for gap, arms in out.items()}


def by_hour(rows):
    out = defaultdict(lambda: defaultdict(Counter))
    for row in rows:
        hour = str(row.get("landmark_hours"))
        arm = row.get("arm")
        for metric in ("core_completion", "correct_completion",
                       "evidence_sufficient_completion"):
            if (row.get("evaluation") or {}).get(metric):
                out[hour][arm][metric] += 1
        out[hour][arm]["n"] += 1
    return {hour: {arm: dict(counter) for arm, counter in arms.items()}
            for hour, arms in out.items()}


def paired(rows, arm_a, arm_b, metric="correct_completion"):
    index = {(row["case_key"], row["arm"]): bool(
        (row.get("evaluation") or {}).get(metric)) for row in rows}
    cases = sorted({row["case_key"] for row in rows})
    a_only = [case for case in cases
              if index.get((case, arm_a)) and not index.get((case, arm_b))]
    b_only = [case for case in cases
              if index.get((case, arm_b)) and not index.get((case, arm_a))]
    both = [case for case in cases
            if index.get((case, arm_a)) and index.get((case, arm_b))]
    neither = [case for case in cases
               if not index.get((case, arm_a)) and not index.get((case, arm_b))]
    discordant = len(a_only) + len(b_only)
    p_value = 1.0 if discordant == 0 else float(binomtest(
        min(len(a_only), len(b_only)), discordant, 0.5,
        alternative="two-sided").pvalue)
    return {
        "arm_a": arm_a, "arm_b": arm_b, "metric": metric,
        "a_only": len(a_only), "b_only": len(b_only),
        "both": len(both), "neither": len(neither),
        "n_pairs": len(cases), "discordant": discordant,
        "difference_a_minus_b": round((len(a_only) - len(b_only)) / len(cases), 4),
        "mcnemar_exact_p": p_value,
        "a_only_cases": a_only, "b_only_cases": b_only,
    }


def holm(pairs):
    order = sorted(range(len(pairs)), key=lambda index: pairs[index]["mcnemar_exact_p"])
    running = 0.0
    for rank, index in enumerate(order):
        adjusted = min(1.0, (len(pairs) - rank) * pairs[index]["mcnemar_exact_p"])
        running = max(running, adjusted)
        pairs[index]["holm_adjusted_p"] = round(running, 6)
    return pairs


def failure_cases(rows, arm):
    out = defaultdict(list)
    for row in rows:
        if row.get("arm") != arm:
            continue
        ev = row.get("evaluation") or {}
        if ev.get("correct_completion"):
            continue
        for key in ("status_ok", "coverage_ok", "latest_ok",
                    "state_citation_ok", "absence_ok", "gates_abc_clean"):
            if not ev.get(key):
                out[key].append(row["case_key"])
        if ev.get("under_answer"):
            out["under_answer"].append(row["case_key"])
        if ev.get("over_answer"):
            out["over_answer"].append(row["case_key"])
        if row.get("arm") in MODEL_ARMS and not row.get("model_parse_ok"):
            out["parse_failure"].append(row["case_key"])
        if ev.get("unjustified_absent_vars"):
            out["unjustified_absent"].append(row["case_key"])
        if ev.get("undeclared_absent_vars"):
            out["undeclared_absent"].append(row["case_key"])
        if (row.get("_analysis") or {}).get("cited_ids_not_visible"):
            out["invisible_citation"].append(row["case_key"])
    return {key: sorted(set(value)) for key, value in out.items()}


def markdown(payload):
    summary = payload["summary"]
    lines = [
        "# Formal active-query run — aggregate analysis",
        "",
        f"- Run: `{payload['run_version']}`",
        f"- Sentinel: `status={payload['sentinel'].get('status')}`, "
        f"reports={payload['sentinel'].get('reports')}",
        f"- Cohort: `{CASE_VERSION}` (N=100)",
        f"- Label: **{LABEL}**",
        "- Primary: `correct_completion` (core + gates A/B/C).",
        "- Secondary: `evidence_sufficient_completion` (adds conflict coverage "
        "and change fidelity).",
        "",
        "## Arms",
        "",
        "| Arm | n | core | primary (95% Wilson) | ESC | status | coverage | latest | state cit | absence | conflict | change | gates | under | over | mean q | mean rows |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for arm in ARMS:
        item = summary.get(arm)
        if not item:
            continue
        ci = item["primary_ci95"]
        lines.append(
            f"| {arm} | {item['n']} | {item['core_completion']} | "
            f"{item['correct_completion']} "
            f"({ci[0]:.3f}–{ci[1]:.3f}) | "
            f"{item['evidence_sufficient_completion']} | {item['status_ok']} | "
            f"{item['coverage_ok']} | {item['latest_ok']} | "
            f"{item['state_citation_ok']} | {item['absence_ok']} | "
            f"{item['conflict_ok']} | {item['change_ok']} | "
            f"{item['gates_abc_clean']} | {item['under_answer']} | "
            f"{item['over_answer']} | {item['mean_queries']} | "
            f"{item['mean_new_rows']} |")
    lines += ["", "## Pre-specified paired comparisons (primary)",
              "",
              "| Comparison | A only | B only | Both | Neither | Diff (A-B) | McNemar p | Holm p |",
              "|---|---|---|---|---|---|---|---|"]
    for pair in payload["confirmatory"]:
        lines.append(
            f"| {pair['arm_a']} vs {pair['arm_b']} | {pair['a_only']} | "
            f"{pair['b_only']} | {pair['both']} | {pair['neither']} | "
            f"{pair['difference_a_minus_b']:+.3f} | "
            f"{pair['mcnemar_exact_p']:.4g} | {pair['holm_adjusted_p']:.4g} |")
    lines += ["", "Descriptive paired comparisons (primary):", "",
              "| Comparison | A only | B only | Both | Neither | Diff (A-B) | McNemar p |",
              "|---|---|---|---|---|---|---|"]
    for pair in payload["descriptive"]:
        lines.append(
            f"| {pair['arm_a']} vs {pair['arm_b']} | {pair['a_only']} | "
            f"{pair['b_only']} | {pair['both']} | {pair['neither']} | "
            f"{pair['difference_a_minus_b']:+.3f} | {pair['mcnemar_exact_p']:.4g} |")
    lines += ["", "## Primary by gap type", "",
              "| Gap type | Arm | n | core | primary | ESC | status | absence | conflict | change |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for gap in sorted(payload["by_gap"]):
        for arm in ARMS:
            item = payload["by_gap"][gap].get(arm)
            if not item:
                continue
            lines.append(
                f"| {gap} | {arm} | {item.get('n', 0)} | "
                f"{item.get('core_completion', 0)} | "
                f"{item.get('correct_completion', 0)} | "
                f"{item.get('evidence_sufficient_completion', 0)} | "
                f"{item.get('status_ok', 0)} | {item.get('absence_ok', 0)} | "
                f"{item.get('conflict_ok', 0)} | {item.get('change_ok', 0)} |")
    lines += ["", "## Primary by landmark hour", "",
              "| Hour | Arm | n | core | primary | ESC |",
              "|---|---|---|---|---|---|"]
    for hour in sorted(payload["by_hour"], key=int):
        for arm in ARMS:
            item = payload["by_hour"][hour].get(arm)
            if not item:
                continue
            lines.append(
                f"| {hour} h | {arm} | {item.get('n', 0)} | "
                f"{item.get('core_completion', 0)} | "
                f"{item.get('correct_completion', 0)} | "
                f"{item.get('evidence_sufficient_completion', 0)} |")
    lines += ["", "## Failure components (primary failures only)", ""]
    for arm in ARMS:
        items = payload["failures"].get(arm) or {}
        if not any(items.values()):
            continue
        lines.append(f"- **{arm}**: " + "; ".join(
            f"{key}={len(value)}" for key, value in sorted(items.items()) if value))
    lines += ["", "## Diagnostics", "",
              "| Arm | parse fail | cap hits | fallback | abstain | invalid q | empty q | planner calls | planner parse fail | gate mismatch | invisible citations |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for arm in ARMS:
        item = summary.get(arm)
        if not item:
            continue
        lines.append(
            f"| {arm} | {item['model_parse_failures']} | "
            f"{item['output_cap_hits']} | {item['fallback_applied']} | "
            f"{item['abstained']} | {item['invalid_queries']} | "
            f"{item['empty_queries']} | {item['planner_calls']} | "
            f"{item['planner_parse_failures']} | "
            f"{item['recomputed_gate_mismatch_cases']} | "
            f"{item['cited_ids_not_visible']} |")
    lines += ["", "Initial-answer negative controls:", "",
              "| Arm | controls | with any query | unnecessary-query rate |",
              "|---|---|---|---|"]
    for arm in ARMS:
        item = summary.get(arm)
        if not item:
            continue
        lines.append(
            f"| {arm} | {item['initial_answer_cases']} | "
            f"{item['initial_answer_with_query']} | "
            f"{item['initial_answer_unnecessary_query_rate']} |")
    lines += ["", f"**{LABEL}.**", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-version", default=DEFAULT_RUN)
    parser.add_argument("--no-gate-recompute", action="store_true")
    args = parser.parse_args()
    run_dir = os.path.join(BASE, "runs", args.run_version)
    sentinel, sentinel_path = load_sentinel(run_dir, SENTINEL_NAME)
    reports_path = os.path.join(run_dir, "reports.jsonl")
    reports = []
    with open(reports_path, encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                reports.append(json.loads(line))
    cases = load_cases()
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
            "run_not_complete_or_unexpected:" + json.dumps(completeness, sort_keys=True))
    missing_cases = set(cases) - {row["case_key"] for row in reports}
    if missing_cases:
        raise SystemExit(f"missing_formal_cases:{len(missing_cases)}")
    for row in reports:
        row["_analysis"] = evaluate_case(
            cases[row["case_key"]], row, not args.no_gate_recompute)
    initial_answer_keys = {key for key, case in cases.items()
                           if (case.get("gap") or {}).get("gap_type")
                           == "initial_answer"}
    absent_keys = {key for key, case in cases.items()
                   if (case.get("gap") or {}).get("absent_required_at_cutoff")}
    summary = {arm: arm_summary([row for row in reports if row["arm"] == arm],
                                initial_answer_keys, absent_keys)
               for arm in ARMS}
    confirmatory = holm([paired(reports, a, b) for a, b in CONFIRMATORY])
    descriptive = [paired(reports, a, b) for a, b in DESCRIPTIVE]
    payload = {
        "analysis_version": "analysis_query_formal_v1_20261105_01",
        "run_version": args.run_version,
        "run_dir": run_dir,
        "cohort": CASE_VERSION,
        "label": LABEL,
        "sentinel": sentinel,
        "completeness": completeness,
        "summary": summary,
        "confirmatory": confirmatory,
        "descriptive": descriptive,
        "by_gap": by_gap(reports),
        "by_hour": by_hour(reports),
        "failures": {arm: failure_cases(reports, arm) for arm in ARMS},
        "primary_denominator": 100,
        "development_only": False,
        "programmatic_reference_labels": True,
        "clinical_signoff": False,
        "gate_recompute": not args.no_gate_recompute,
    }
    out_json = os.path.join(run_dir, "analysis_query_formal_v1_20261105_01.json")
    out_md = os.path.join(run_dir, "analysis_query_formal_v1_20261105_01.md")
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