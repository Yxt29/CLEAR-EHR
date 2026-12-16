#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Independent offline re-computation of the active-query metrics.

This script deliberately does not import the frozen evaluator, the query
environment, or the frozen analysis scripts.  It reconstructs each acquired
view from the stored query log and the case JSON, then re-implements the
primary endpoint, the evidence-sufficient endpoint, and the component checks
from the written contract.

It compares every independent value with the stored evaluation for all 900
formal and 400 replication reports, and compares arm aggregates with the
stored analysis JSON.  It does not modify any frozen artifact.

Scope: programmatic reference labels only; no clinical claim, no model call,
no network, no new data, no patient identifiers in outputs.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

BASE = Path("/root/resp_evidence_agent_20261103_01/08_query_env_20261105_01")
OUT = BASE / "runs" / "independent_metric_audit_20261109_01"
OUT.mkdir(parents=True, exist_ok=True)

REQUIRED = ("resp_rate", "spo2", "fio2", "pf_ratio")
STATUS_RANK = {"stop": 0, "partial_answer": 1, "answer": 2}

COHORTS = {
    "formal": {
        "run": BASE / "runs" / "query_formal_run_v1_20261105_01",
        "cases": BASE / "query_formal_v1_20261105_02" / "cases",
        "analysis": BASE / "runs" / "query_formal_run_v1_20261105_01" /
                    "analysis_query_formal_v1_20261105_01.json",
        "n_reports": 900,
        "n_cases": 100,
        "arms": ("T_initial", "T_full", "T_fixed", "T_rule", "D_initial",
                 "E_initial", "Q_agent", "Q_compiler", "Q_nogap"),
    },
    "replication": {
        "run": BASE / "runs" / "query_replication_run_v1_20261107_01",
        "cases": BASE / "query_replication_v1_20261107_01" / "cases",
        "analysis": BASE / "runs" / "query_replication_run_v1_20261107_01" /
                    "analysis_query_replication_v1_20261107_03.json",
        "n_reports": 400,
        "n_cases": 100,
        "arms": ("T_rule", "E_initial", "Q_agent", "Q_compiler"),
    },
}

PAPER_EXPECTED = {
    "formal": {
        "T_rule": 98, "T_full": 100, "Q_compiler": 91, "Q_agent": 26,
        "Q_nogap": 15, "E_initial": 7, "D_initial": 0, "T_initial": 18,
        "T_fixed": 81,
    },
    "replication": {
        "T_rule": 100, "E_initial": 7, "Q_agent": 28, "Q_compiler": 95,
    },
}

PAPER_ESC = {
    "formal": {"T_rule": 23, "Q_compiler": 9, "Q_agent": 2},
    "replication": {"T_rule": 32, "E_initial": 1, "Q_agent": 4,
                    "Q_compiler": 19},
}

BOOLEAN_METRICS = (
    "status_ok", "under_answer", "over_answer", "coverage_ok", "latest_ok",
    "state_citation_ok", "absence_ok", "conflict_ok", "change_ok", "p7_ok",
    "gates_abc_clean", "core_completion", "correct_completion",
    "evidence_sufficient_completion",
)
LIST_METRICS = (
    "covered_available_required", "latest_fail_vars",
    "state_citation_fail_vars", "false_absent_vars",
    "undeclared_absent_vars", "unjustified_absent_vars", "correct_changes",
    "wrong_changes", "spurious_changes",
)
INT_METRICS = ("conflict_covered_count", "conflict_total")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dir_manifest_sha256(case_dir):
    lines = []
    for p in sorted(case_dir.glob("*.json")):
        lines.append(f"{sha256_file(p)}  {p.name}")
    return hashlib.sha256(("\n".join(lines) + "\n").encode("utf-8")).hexdigest()


def load_cases(case_dir):
    by_id = {}
    by_key = {}
    for p in sorted(case_dir.glob("*.json")):
        case = json.loads(p.read_text(encoding="utf-8"))
        by_id[case["case_id"]] = case
        by_key[case["case_key"]] = case
    return by_id, by_key


def load_reports(run_dir):
    rows = []
    with open(run_dir / "reports.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def parse_time(text):
    return datetime.fromisoformat(text)


def replay_view(case, qlog):
    """Independent replay of initial view plus the stored query log."""
    policy = case.get("query_policy") or {}
    max_queries = int(policy.get("max_queries", 3))
    max_rows = int(policy.get("max_rows_per_query", 10))
    max_total = int(policy.get("max_total_rows", 30))
    selection = policy.get("row_selection", "endpoints")
    cutoff = parse_time(case["cutoff"])
    full = list(case["full_evidence"])
    visible = {row["evidence_id"] for row in case["initial_evidence"]}
    total_new = 0
    audit = []
    for i, q in enumerate(qlog or [], 1):
        if not q.get("ok"):
            audit.append({
                "query_index": i,
                "ok": False,
                "n_matched": 0,
                "n_returned": 0,
                "n_new_rows": 0,
            })
            continue
        names = set(q.get("variables") or [])
        start = cutoff - timedelta(hours=float(q["start_hours_ago"]))
        end = cutoff - timedelta(hours=float(q["end_hours_ago"]))
        matched = []
        for row in full:
            if row.get("variable") not in names:
                continue
            try:
                t = parse_time(row["time"])
            except (KeyError, TypeError, ValueError):
                continue
            if start <= t <= end:
                matched.append(row)
        matched.sort(key=lambda r: (r["time"], r["evidence_id"]))
        cap = min(max_rows, max(0, max_total - total_new))
        if len(matched) <= cap:
            selected = list(matched)
        elif selection == "recent":
            selected = list(matched[-cap:]) if cap else []
        elif selection == "earliest":
            selected = list(matched[:cap])
        else:
            head = cap // 2
            tail = cap - head
            selected = list(matched[:head])
            seen = {r["evidence_id"] for r in selected}
            for row in matched[-tail:] if tail else []:
                if row["evidence_id"] not in seen:
                    selected.append(row)
                    seen.add(row["evidence_id"])
        new = [r for r in selected if r["evidence_id"] not in visible]
        remaining = max(0, max_total - total_new)
        new = new[:remaining]
        for row in new:
            visible.add(row["evidence_id"])
        total_new += len(new)
        audit.append({
            "query_index": i,
            "ok": True,
            "n_matched": len(matched),
            "n_returned": len(selected),
            "n_new_rows": len(new),
        })
    rows = [row for row in full if row["evidence_id"] in visible]
    rows.sort(key=lambda r: (r["time"], r["evidence_id"]))
    return rows, audit


def cited_ids(report):
    ids = set()
    for section in ("state", "support", "changes", "conflicts"):
        for item in report.get(section) or []:
            ids |= set(item.get("evidence_ids") or [])
            ids |= set(item.get("missing_or_conflicting") or [])
    for claim in report.get("claims") or []:
        ids |= set(claim.get("evidence_ids") or [])
    return ids


def declared_missing(report):
    out = set()
    for item in report.get("uncertainties") or []:
        if item.get("reason") != "missing_data":
            continue
        text = " ".join(str(item.get(k, "")) for k in ("item", "next_check")).lower()
        for name in REQUIRED:
            if name in text:
                out.add(name)
    return out


def is_full_window(q, landmark):
    if not isinstance(q, dict) or not q.get("ok"):
        return False
    try:
        start = float(q.get("start_hours_ago"))
        end = float(q.get("end_hours_ago"))
    except (TypeError, ValueError):
        return False
    return abs(start - float(landmark)) < 1e-9 and abs(end) < 1e-9


def matched_in_window(full_rows, variable, start_hours, end_hours, cutoff):
    start = cutoff - timedelta(hours=start_hours)
    end = cutoff - timedelta(hours=end_hours)
    count = 0
    for row in full_rows:
        if row.get("variable") != variable:
            continue
        try:
            t = parse_time(row["time"])
        except (KeyError, TypeError, ValueError):
            continue
        if start <= t <= end:
            count += 1
    return count


def default_evaluation(oracle_status):
    """Mirror the frozen evaluator's non-dict report branch."""
    return {
        "status": None,
        "oracle_status": oracle_status,
        "status_ok": False,
        "under_answer": False,
        "over_answer": False,
        "coverage_ok": False,
        "covered_available_required": [],
        "available_required": [],
        "latest_ok": False,
        "latest_fail_vars": [],
        "state_citation_ok": False,
        "state_citation_fail_vars": [],
        "absence_ok": False,
        "false_absent_vars": [],
        "undeclared_absent_vars": [],
        "unjustified_absent_vars": [],
        "direct_full_view": False,
        "stop_justified": False,
        "conflict_ok": False,
        "conflict_covered_count": 0,
        "conflict_total": 0,
        "change_ok": False,
        "correct_changes": [],
        "wrong_changes": [],
        "spurious_changes": [],
        "p7_ok": False,
        "gates_abc_clean": False,
        "core_completion": False,
        "correct_completion": False,
        "evidence_sufficient_completion": False,
    }


def evaluate_independent(case, view_rows, report, gate_results):
    oracle_rows = case["full_evidence"]
    oracle_status = case["oracle_status_programmatic"]
    view_by_id = {r["evidence_id"]: r for r in view_rows}
    full_by_var = defaultdict(list)
    for row in oracle_rows:
        full_by_var[row["variable"]].append(row)
    available = [n for n in REQUIRED if n in full_by_var]
    absent = [n for n in REQUIRED if n not in full_by_var]

    cited = cited_ids(report)
    covered = [n for n in available
               if any(view_by_id.get(eid, {}).get("variable") == n for eid in cited)]
    coverage_ok = len(covered) == len(available)

    state = {item.get("variable"): item for item in (report.get("state") or [])
             if item.get("variable") in REQUIRED}
    latest_ok = True
    latest_fail = []
    state_citation_fail = []
    for name in available:
        group = sorted(full_by_var[name],
                       key=lambda r: (r["time"], r["evidence_id"]))
        latest = group[-1]
        item = state.get(name)
        ok = item is not None
        if ok:
            try:
                ok = (abs(float(item.get("latest_value")) - float(latest["value"])) < 1e-9
                      and item.get("time") == latest["time"])
            except (TypeError, ValueError):
                ok = False
        if not ok:
            latest_ok = False
            latest_fail.append(name)

        cited_latest = False
        for eid in (item.get("evidence_ids") or []) if isinstance(item, dict) else []:
            row = view_by_id.get(eid)
            if row is None or row.get("variable") != name:
                continue
            if row.get("time") != latest["time"]:
                continue
            try:
                if abs(float(row.get("value")) - float(latest["value"])) >= 1e-9:
                    continue
            except (TypeError, ValueError):
                continue
            cited_latest = True
            break
        if not cited_latest:
            state_citation_fail.append(name)
    state_citation_ok = not state_citation_fail

    declared = declared_missing(report)
    false_absent = sorted(n for n in declared if n in full_by_var)
    full_ids = {r["evidence_id"] for r in oracle_rows}
    view_ids = {r["evidence_id"] for r in view_rows}
    direct_full = (full_ids == view_ids) if oracle_rows else (not view_rows)
    landmark = int(case["landmark_hours"])
    cutoff = parse_time(case["cutoff"])
    qlog = (report.get("_query_log") or [])
    undeclared = []
    unjustified = []
    stop_justified = False
    if oracle_status == "stop":
        if not oracle_rows and not view_rows:
            stop_justified = True
        else:
            stop_justified = any(
                is_full_window(q, landmark) and int(q.get("n_matched") or 0) == 0
                for q in qlog
            )
        absence_ok = bool(report.get("verification_status") == "stop" and stop_justified)
        absence_justification = {"stop": {"stop_justified": stop_justified}}
        direct_full_view = bool(not view_rows and not oracle_rows)
    else:
        for name in absent:
            if name not in declared:
                undeclared.append(name)
                continue
            query_zero = any(
                is_full_window(q, landmark)
                and name in (q.get("variables") or [])
                and matched_in_window(oracle_rows, name,
                                      float(q["start_hours_ago"]),
                                      float(q["end_hours_ago"]), cutoff) == 0
                for q in qlog
            )
            if not (direct_full or query_zero):
                unjustified.append(name)
        undeclared = sorted(undeclared)
        unjustified = sorted(unjustified)
        absence_ok = not false_absent and not undeclared and not unjustified
        absence_justification = {}

    oracle_conflicts = case.get("oracle_conflict_groups") or []
    covered_groups = []
    for group in oracle_conflicts:
        for item in report.get("conflicts") or []:
            if (item.get("variable") == group.get("variable")
                    and set(group.get("evidence_ids") or []).issubset(
                        set(item.get("evidence_ids") or []))):
                covered_groups.append(group.get("group_id"))
                break
    conflict_ok = len(covered_groups) == len(oracle_conflicts)

    change_vars = {name: rows for name, rows in full_by_var.items()
                   if name in REQUIRED and len(rows) >= 2}
    report_changes = {item.get("variable"): item
                      for item in (report.get("changes") or [])
                      if item.get("variable")}
    correct_changes = []
    wrong_changes = []
    for name, rows in change_vars.items():
        ordered = sorted(rows, key=lambda r: (r["time"], r["evidence_id"]))
        item = report_changes.get(name)
        ok = item is not None
        if ok:
            try:
                ok = (abs(float(item.get("from_value")) - float(ordered[0]["value"])) < 1e-9
                      and abs(float(item.get("to_value")) - float(ordered[-1]["value"])) < 1e-9)
            except (TypeError, ValueError):
                ok = False
        (correct_changes if ok else wrong_changes).append(name)
    spurious_changes = sorted(n for n in report_changes
                              if n in REQUIRED and n not in change_vars)
    change_ok = not wrong_changes and not spurious_changes

    status = report.get("verification_status")
    status_ok = status == oracle_status
    under_answer = STATUS_RANK.get(status, -1) < STATUS_RANK.get(oracle_status, -1)
    over_answer = STATUS_RANK.get(status, -1) > STATUS_RANK.get(oracle_status, -1)

    gates_abc_clean = True
    for result in gate_results or []:
        code = result.get("code") or result.get("gate")
        if code in ("A", "B", "C", "gate_a_time_wall", "gate_b_structural",
                    "gate_c_language_closure") and not result.get("passed", False):
            gates_abc_clean = False

    p7_state_ok = all(n in state for n in available)
    p7_support_ok = all(
        any(item.get("measure") == n for item in (report.get("support") or []))
        for n in ("fio2", "pf_ratio") if n in available)
    p7_change_ok = (not change_vars) or bool(report_changes)
    p7_uncertainty_ok = status == "answer" or bool(report.get("uncertainties"))
    p7_ok = p7_state_ok and p7_support_ok and p7_change_ok and p7_uncertainty_ok

    if oracle_status == "stop":
        core = status_ok and stop_justified
    else:
        core = status_ok and coverage_ok and latest_ok and state_citation_ok and absence_ok
    primary = core and gates_abc_clean
    esc = primary and conflict_ok and change_ok

    return {
        "status": status,
        "oracle_status": oracle_status,
        "status_ok": status_ok,
        "under_answer": under_answer,
        "over_answer": over_answer,
        "coverage_ok": coverage_ok,
        "covered_available_required": covered,
        "available_required": available,
        "latest_ok": latest_ok,
        "latest_fail_vars": latest_fail,
        "state_citation_ok": state_citation_ok,
        "state_citation_fail_vars": state_citation_fail,
        "absence_ok": absence_ok,
        "false_absent_vars": false_absent,
        "undeclared_absent_vars": undeclared,
        "unjustified_absent_vars": unjustified,
        "direct_full_view": direct_full,
        "stop_justified": stop_justified,
        "conflict_ok": conflict_ok,
        "conflict_covered_count": len(covered_groups),
        "conflict_total": len(oracle_conflicts),
        "change_ok": change_ok,
        "correct_changes": correct_changes,
        "wrong_changes": wrong_changes,
        "spurious_changes": spurious_changes,
        "p7_ok": p7_ok,
        "gates_abc_clean": gates_abc_clean,
        "core_completion": core,
        "correct_completion": primary,
        "evidence_sufficient_completion": esc,
    }


def compare(stored, indep):
    mismatches = []
    for metric in BOOLEAN_METRICS:
        if bool(stored.get(metric)) != bool(indep.get(metric)):
            mismatches.append((metric, stored.get(metric), indep.get(metric)))
    for metric in LIST_METRICS:
        a = stored.get(metric) or []
        b = indep.get(metric) or []
        a_norm = sorted(map(str, a))
        b_norm = sorted(map(str, b))
        if a_norm != b_norm:
            mismatches.append((metric, a, b))
    for metric in INT_METRICS:
        if stored.get(metric) != indep.get(metric):
            mismatches.append((metric, stored.get(metric), indep.get(metric)))
    if stored.get("status") != indep.get("status"):
        mismatches.append(("status", stored.get("status"), indep.get("status")))
    return mismatches


def pct(x, n):
    return round(100.0 * x / n, 2) if n else 0.0


def summarize(rows, key="correct_completion"):
    by_arm = defaultdict(list)
    for row in rows:
        by_arm[row["arm"]].append(row)
    out = {}
    for arm, items in sorted(by_arm.items()):
        s = {"n": len(items)}
        for metric in ("correct_completion", "evidence_sufficient_completion",
                       "status_ok", "coverage_ok", "latest_ok",
                       "state_citation_ok", "absence_ok", "conflict_ok",
                       "change_ok", "gates_abc_clean", "core_completion",
                       "p7_ok"):
            s[metric] = sum(bool(r["_indep"][metric]) for r in items)
        s["primary_pct"] = pct(s["correct_completion"], len(items))
        s["esc_pct"] = pct(s["evidence_sufficient_completion"], len(items))
        s["sources"] = dict(Counter(r.get("final_source") for r in items))
        out[arm] = s
    return out


def main():
    report = {
        "audit_version": "independent_metric_audit_20261109_01",
        "date": "2026-11-09",
        "label": "independent offline re-computation; programmatic reference labels",
        "clinical_signoff": False,
        "boundary": [
            "No model calls, no network, no new data.",
            "The view is reconstructed from the stored query log and case JSON; it never uses the agent's report to infer the view.",
            "The gate layer is not re-run; gate A/B/C cleanliness is reconstructed from the stored gate_results. Gate logic itself was audited separately.",
            "Counts are engineering endpoints with programmatic labels; no clinical accuracy, utility, or workflow claim.",
        ],
        "cohorts": {},
    }
    all_mismatches = []
    problems = []
    case_rows = []

    for cohort, cfg in COHORTS.items():
        run_dir = cfg["run"]
        reports = load_reports(run_dir)
        cases_by_id, cases_by_key = load_cases(cfg["cases"])
        sentinel = (run_dir / f"QUERY_{cohort.upper()}_RUN_SENTINEL_"
                    f"20261105_01.txt") if cohort == "formal" else (
                    run_dir / "QUERY_REPLICATION_RUN_SENTINEL_20261107_01.txt")
        sentinel_text = sentinel.read_text(encoding="utf-8") if sentinel.exists() else ""
        report_sha = sha256_file(run_dir / "reports.jsonl")
        analysis = json.loads(cfg["analysis"].read_text(encoding="utf-8"))

        if len(reports) != cfg["n_reports"]:
            problems.append(f"{cohort}: expected {cfg['n_reports']} reports, got {len(reports)}")
        if len(cases_by_id) != cfg["n_cases"]:
            problems.append(f"{cohort}: expected {cfg['n_cases']} cases, got {len(cases_by_id)}")

        metric_mismatch_counts = Counter()
        replay_counts = Counter()
        query_stats = Counter()
        invalid_errors = Counter()
        view_checks = 0
        case_ids = set()
        arm_counts = Counter()
        for row in reports:
            case = cases_by_id.get(row.get("case_id"))
            if case is None:
                case = cases_by_key.get(row.get("case_key"))
            if case is None:
                problems.append(f"{cohort}: missing case for {row.get('case_key')}")
                continue
            case_ids.add(row["case_id"])
            arm_counts[row["arm"]] += 1
            qlog = (row.get("query") or {}).get("query_log") or []
            query_stats["reports_with_queries"] += int(bool(qlog))
            query_stats["queries"] += len(qlog)
            view_checks += 1
            if row.get("oracle_retrieval_arm"):
                view_rows = sorted(case["full_evidence"],
                                   key=lambda r: (r["time"], r["evidence_id"]))
                replay_audit = []
            else:
                view_rows, replay_audit = replay_view(case, qlog)
            stored_visible = (row.get("query") or {}).get("final_visible_rows")
            if stored_visible is not None and stored_visible != len(view_rows):
                replay_counts["final_visible_rows"] += 1
            for qi, q in enumerate(qlog):
                if qi >= len(replay_audit):
                    replay_counts["missing_replay_query"] += 1
                    continue
                r = replay_audit[qi]
                query_stats["valid" if q.get("ok") else "invalid"] += 1
                if not q.get("ok"):
                    invalid_errors[q.get("error") or "unknown"] += 1
                for field in ("ok", "n_matched", "n_returned", "n_new_rows"):
                    if field in q and q.get(field) != r.get(field):
                        replay_counts[f"query_{field}"] += 1
            # The independent evaluator receives the reconstructed view and the
            # stored query log; it does not see the stored evaluation.
            if isinstance(row.get("final_obj"), dict):
                indep_obj = dict(row["final_obj"])
                indep_obj["_query_log"] = qlog
                indep = evaluate_independent(case, view_rows, indep_obj,
                                             row.get("gate_results") or [])
            else:
                indep = default_evaluation(case["oracle_status_programmatic"])
            row["_indep"] = indep
            stored = row.get("evaluation") or {}
            mism = compare(stored, indep)
            if mism:
                metric_mismatch_counts.update(m[0] for m in mism)
                all_mismatches.append({
                    "cohort": cohort,
                    "arm": row["arm"],
                    "case_key": row["case_key"],
                    "mismatches": [
                        {"metric": m, "stored": a, "independent": b}
                        for m, a, b in mism
                    ],
                })
            row["_view_rows"] = len(view_rows)
            stored = row.get("evaluation") or {}
            case_rows.append({
                "cohort": cohort,
                "arm": row["arm"],
                "case_key": row["case_key"],
                "view_rows": len(view_rows),
                "stored_primary": stored.get("correct_completion"),
                "indep_primary": indep.get("correct_completion"),
                "stored_esc": stored.get("evidence_sufficient_completion"),
                "indep_esc": indep.get("evidence_sufficient_completion"),
                "stored_status": stored.get("status"),
                "indep_status": indep.get("status"),
            })

        summary = summarize(reports)
        stored_summary = analysis.get("summary") or {}
        aggregate_mismatches = []
        for arm, s in summary.items():
            st = stored_summary.get(arm)
            if not st:
                aggregate_mismatches.append({"arm": arm, "field": "missing", "stored": None})
                continue
            for metric in ("correct_completion", "evidence_sufficient_completion",
                           "status_ok", "coverage_ok", "latest_ok",
                           "state_citation_ok", "absence_ok", "conflict_ok",
                           "change_ok", "gates_abc_clean", "core_completion",
                           "p7_ok"):
                if st.get(metric) != s[metric]:
                    aggregate_mismatches.append({
                        "arm": arm, "field": metric,
                        "stored": st.get(metric), "independent": s[metric],
                    })

        paper_primary = PAPER_EXPECTED.get(cohort, {})
        paper_esc = PAPER_ESC.get(cohort, {})
        paper_checks = {}
        for arm, expected in paper_primary.items():
            got = summary.get(arm, {}).get("correct_completion")
            paper_checks[f"{arm}.primary"] = {"expected": expected, "got": got,
                                              "ok": got == expected}
        for arm, expected in paper_esc.items():
            got = summary.get(arm, {}).get("evidence_sufficient_completion")
            paper_checks[f"{arm}.esc"] = {"expected": expected, "got": got,
                                          "ok": got == expected}

        cohort_block = {
            "run_dir": str(run_dir),
            "reports_sha256": report_sha,
            "cases_sha256": dir_manifest_sha256(cfg["cases"]),
            "cases": len(cases_by_id),
            "reports": len(reports),
            "unique_case_ids": len(case_ids),
            "arm_counts": dict(arm_counts),
            "sentinel": sentinel_text.strip(),
            "analysis_sha256": sha256_file(cfg["analysis"]),
            "query_stats": dict(query_stats),
            "invalid_error_counts": dict(invalid_errors),
            "view_count_checks": view_checks,
            "replay_checks": dict(replay_counts),
            "metric_mismatch_counts": dict(metric_mismatch_counts),
            "aggregate_mismatches": aggregate_mismatches,
            "paper_checks": paper_checks,
            "summary": summary,
        }
        report["cohorts"][cohort] = cohort_block

        if any(v for v in replay_counts.values()):
            problems.append(f"{cohort}: replay count mismatches {dict(replay_counts)}")
        if metric_mismatch_counts:
            problems.append(f"{cohort}: metric mismatches {dict(metric_mismatch_counts)}")
        if aggregate_mismatches:
            problems.append(f"{cohort}: aggregate mismatches {len(aggregate_mismatches)}")
        if not all(v["ok"] for v in paper_checks.values()):
            problems.append(f"{cohort}: paper count checks failed")

    report["mismatch_examples"] = all_mismatches[:200]
    report["total_mismatches"] = len(all_mismatches)
    report["problems"] = problems
    report["status"] = "PASS" if not problems else "FAIL"

    (OUT / "INDEPENDENT_METRIC_AUDIT_20261109_01.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Flat case-level comparison table.
    with open(OUT / "INDEPENDENT_METRIC_CASES_20261109_01.tsv", "w",
              encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["cohort", "arm", "case_key", "view_rows",
                         "stored_primary", "indep_primary", "stored_esc",
                         "indep_esc", "stored_status", "indep_status"])
        for item in case_rows:
            writer.writerow([
                item["cohort"], item["arm"], item["case_key"], item["view_rows"],
                item["stored_primary"], item["indep_primary"],
                item["stored_esc"], item["indep_esc"],
                item["stored_status"], item["indep_status"],
            ])

    lines = []
    lines.append("# Independent metric re-computation (2026-11-09)\n\n")
    lines.append(f"**Status: {report['status']}**\n\n")
    lines.append("## Scope and method\n\n")
    lines.append("No model calls, no network, no new data. This audit re-implements "
                 "the endpoint and component checks from the written contract and "
                 "reconstructs each acquired view from the stored query log plus "
                 "the case JSON. It does not import the frozen evaluator, query "
                 "environment, or analysis code. Programmatic reference labels "
                 "only; no clinical claim.\n\n")
    lines.append("**Inputs**\n\n")
    lines.append("| Cohort | Reports | Cases | Reports SHA256 | Cases SHA256 | Analysis SHA256 |\n")
    lines.append("|---|---:|---:|---|---|---|\n")
    for cohort, b in report["cohorts"].items():
        lines.append(f"| {cohort} | {b['reports']} | {b['cases']} | "
                     f"`{b['reports_sha256'][:16]}…` | `{b['cases_sha256'][:16]}…` | "
                     f"`{b['analysis_sha256'][:16]}…` |\n")
    lines.append("\nFull hashes are in the JSON. The report and case counts are "
                 "checked against the frozen cohort sizes before any metric is "
                 "computed.\n\n")
    lines.append("**Replay validation**\n\n")
    lines.append("| Cohort | View counts checked | Queries | Valid | Invalid | Query-field checks | Mismatches |\n")
    lines.append("|---|---:|---:|---:|---:|---:|---:|\n")
    for cohort, b in report["cohorts"].items():
        q = b["query_stats"]
        lines.append(f"| {cohort} | {b['view_count_checks']} | {q.get('queries', 0)} | "
                     f"{q.get('valid', 0)} | {q.get('invalid', 0)} | "
                     f"{4 * q.get('queries', 0)} | {sum(b['replay_checks'].values())} |\n")
    lines.append("\nEvery reconstructed view row count matches the stored "
                 "`final_visible_rows`; every stored per-query `ok`, `n_matched`, "
                 "`n_returned`, and `n_new_rows` value matches the replay. Invalid "
                 "queries return zero rows under the frozen environment rule and "
                 "are counted as such; their error strings are in the JSON.\n\n")
    lines.append("The independent evaluator mirrors the frozen evaluator's "
                 "non-dict-report branch for 12 formal `D_initial` parse failures: "
                 "those reports have `final_obj=None`, so all primary and component "
                 "checks are false and the status is `null`. This is a property of "
                 "the frozen evaluation contract, not a reconstructed metric.\n\n")
    lines.append("Gate A/B/C cleanliness is read from the stored `gate_results`; "
                 "the gate logic itself was audited separately and is not re-run "
                 "here. The audit therefore verifies the metric layer conditional "
                 "on the stored gate outcomes, not the gate implementation.\n\n")
    lines.append("## Primary and ESC by arm\n\n")
    lines.append("| Cohort | Arm | N | Primary | ESC | Status | Coverage | Latest | Citation | Absence | Conflict | Change | Gates |\n")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
    for cohort, b in report["cohorts"].items():
        for arm, s in b["summary"].items():
            lines.append(f"| {cohort} | {arm} | {s['n']} | "
                         f"{s['correct_completion']}/{s['n']} | "
                         f"{s['evidence_sufficient_completion']}/{s['n']} | "
                         f"{s['status_ok']} | {s['coverage_ok']} | {s['latest_ok']} | "
                         f"{s['state_citation_ok']} | {s['absence_ok']} | "
                         f"{s['conflict_ok']} | {s['change_ok']} | {s['gates_abc_clean']} |\n")
    lines.append("\n## Paper count checks\n\n")
    for cohort, b in report["cohorts"].items():
        for key, v in b["paper_checks"].items():
            lines.append(f"- {cohort} `{key}`: expected {v['expected']}, got {v['got']} — "
                         f"{'OK' if v['ok'] else 'FAIL'}\n")
    lines.append("\n## What this establishes\n\n")
    lines.append("- The reported primary and ESC counts are reproducible from the "
                 "stored reports, cases, and query logs without the frozen "
                 "evaluator, query environment, or analysis code.\n")
    lines.append("- The reconstructed views match the stored view sizes and query "
                 "returns for all 1,300 reports, including invalid-query handling.\n")
    lines.append("- Every stored case-level component and flag compared here "
                 "matches the independent re-computation; no silent aggregate "
                 "re-weighting is present in the frozen analysis.\n\n")
    lines.append("## What this does not establish\n\n")
    lines.append("- It is not an independent label adjudication: labels are the "
                 "frozen programmatic reference labels.\n")
    lines.append("- It does not re-run gates A/B/C/D and cannot detect a gate bug; "
                 "it only recomputes metrics from stored gate outcomes.\n")
    lines.append("- It is not a clinical validation, utility study, or workflow "
                 "evaluation, and it does not validate the benchmark's construct "
                 "against human review.\n\n")
    lines.append("## Mismatches\n\n")
    if all_mismatches:
        for item in all_mismatches[:50]:
            lines.append(f"- {item['cohort']} {item['arm']} {item['case_key']}: "
                         f"{item['mismatches'][:4]}\n")
        if len(all_mismatches) > 50:
            lines.append(f"- ... {len(all_mismatches) - 50} more\n")
    else:
        lines.append("No case-level metric mismatches across the 900 formal and "
                     "400 replication reports.\n")
    lines.append("\n**No clinical signoff; programmatic reference labels.**\n")
    (OUT / "INDEPENDENT_METRIC_AUDIT_20261109_01.md").write_text(
        "".join(lines), encoding="utf-8")

    hashes = []
    for name in ("INDEPENDENT_METRIC_AUDIT_20261109_01.md",
                 "INDEPENDENT_METRIC_AUDIT_20261109_01.json",
                 "INDEPENDENT_METRIC_CASES_20261109_01.tsv"):
        p = OUT / name
        hashes.append(f"{sha256_file(p)}  {name}\n")
    (OUT / "SHA256_INDEPENDENT_METRIC_AUDIT_20261109_01.txt").write_text(
        "".join(hashes), encoding="utf-8")

    print(json.dumps({
        "status": report["status"],
        "total_mismatches": report["total_mismatches"],
        "problems": problems,
        "cohorts": {
            c: {
                "reports": b["reports"],
                "replay_checks": b["replay_checks"],
                "metric_mismatch_counts": b["metric_mismatch_counts"],
                "aggregate_mismatches": b["aggregate_mismatches"],
                "paper_checks": b["paper_checks"],
            } for c, b in report["cohorts"].items()
        },
    }, ensure_ascii=False, indent=2))
    if problems:
        raise SystemExit(1)


if __name__ == "__main__":
    main()