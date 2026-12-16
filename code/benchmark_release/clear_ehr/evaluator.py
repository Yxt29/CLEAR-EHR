#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Programmatic evaluator for active-query reports.

The initial view is only a recent first-pass subset, so a required variable
missing from that view cannot be declared absent merely because it is not
visible.  A ``missing_data`` declaration for a truly absent required variable is
justified only when either the agent's view contains every row of the eligible
record, or a valid query covering the full landmark window for that variable
matched zero rows.  This is the difference between "investigate then abstain"
and "stop because the first page was empty".  The check is performed offline
from the stored query log and never exposes oracle information to the agent.

Primary endpoint ``correct_completion`` (CC): the report status matches the
programmatic three-state label, every available required variable is cited, its
state entry cites the visible latest row, its latest value/time matches the
oracle latest row, every truly absent required variable is declared
``missing_data`` and justified, no available required variable is falsely
declared missing, and gates A/B/C pass.

Secondary endpoint ``evidence_sufficient_completion`` (ESC) adds oracle conflict
coverage and required-variable change fidelity.  CC and ESC are separate
endpoints and must not be collapsed into a single accuracy.

The logic is extracted unchanged from the frozen ``evaluate_query_20261105_02``
module, with one release fix: any failed A/B/C gate now blocks CC even when the
gate's specific failure code (e.g. ``gate_c_number_not_in_ledger``) is not a
bare gate name.  The frozen check only matched gate-name codes; it was inert
because the frozen runs scored only gate-clean final reports, but a public
scorer must not award CC to a report that failed the contract.  Gate results
and evaluations for gate-clean reports are identical to the frozen module.
``evaluate_case_guarded`` additionally converts an exception on a malformed
report into the evaluator's own structured invalid-report result; a valid
report is returned byte-for-byte unchanged.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta

from .constants import REQUIRED_VARS

FROZEN_SOURCE_VERSION = "evaluate_query_20261105_02"
EVALUATOR_VERSION = "clear_ehr_evaluator_0.1.0"


def _cited_ids(report):
    ids = set()
    for section in ("state", "support", "changes", "conflicts"):
        for item in report.get(section) or []:
            ids |= set(item.get("evidence_ids") or [])
            ids |= set(item.get("missing_or_conflicting") or [])
    for claim in report.get("claims") or []:
        ids |= set(claim.get("evidence_ids") or [])
    return ids


def _declared_missing(report):
    out = set()
    for item in report.get("uncertainties") or []:
        if item.get("reason") != "missing_data":
            continue
        text = " ".join(str(item.get(key, "")) for key in
                        ("item", "next_check")).lower()
        for name in REQUIRED_VARS:
            if name in text:
                out.add(name)
    return out


def _status_rank(status):
    return {"stop": 0, "partial_answer": 1, "answer": 2}.get(status, -1)


def _is_full_window(item, landmark_hours):
    if not isinstance(item, dict) or not item.get("ok"):
        return False
    try:
        start = float(item.get("start_hours_ago"))
        end = float(item.get("end_hours_ago"))
    except (TypeError, ValueError):
        return False
    return (abs(start - float(landmark_hours)) < 1e-9 and abs(end) < 1e-9)


def _matched_in_window(full_rows, variable, start_hours_ago, end_hours_ago,
                       cutoff):
    start = cutoff - timedelta(hours=start_hours_ago)
    end = cutoff - timedelta(hours=end_hours_ago)
    count = 0
    for row in full_rows:
        if row.get("variable") != variable:
            continue
        try:
            timestamp = datetime.fromisoformat(row["time"])
        except (KeyError, TypeError, ValueError):
            continue
        if start <= timestamp <= end:
            count += 1
    return count


def _absence_justification(full_case, view_case, declared, query_log):
    """Offline check of whether each absent required variable was justified."""
    full_rows = full_case["evidence"]
    view_rows = view_case["evidence"]
    full_ids = {row["evidence_id"] for row in full_rows}
    view_ids = {row["evidence_id"] for row in view_rows}
    full_vars = {row["variable"] for row in full_rows}
    absent = [name for name in REQUIRED_VARS if name not in full_vars]
    direct_full_view = bool(full_rows) and full_ids == view_ids
    if not full_rows:
        direct_full_view = not view_rows
    landmark_hours = int(full_case["landmark_hours"])
    cutoff = datetime.fromisoformat(full_case["cutoff"])
    details = {}
    for name in absent:
        checks = []
        for item in query_log or []:
            if not _is_full_window(item, landmark_hours):
                continue
            if name not in (item.get("variables") or []):
                continue
            matched = _matched_in_window(
                full_rows, name,
                float(item["start_hours_ago"]),
                float(item["end_hours_ago"]),
                cutoff,
            )
            checks.append({
                "query_index": item.get("query_index"),
                "matched": matched,
            })
        query_justified = any(check["matched"] == 0 for check in checks)
        declared_here = name in declared
        details[name] = {
            "declared": declared_here,
            "direct_full_view": direct_full_view,
            "full_window_queries": checks,
            "query_justified": query_justified,
            "justified": bool(declared_here
                              and (direct_full_view or query_justified)),
        }
    unjustified = sorted(name for name, item in details.items()
                         if item["declared"] and not item["justified"])
    return absent, details, unjustified, direct_full_view


def _stop_justified(full_case, view_case, query_log):
    full_rows = full_case["evidence"]
    view_rows = view_case["evidence"]
    if not full_rows and not view_rows:
        return True, {"direct_empty_view": True, "full_window_queries": []}
    landmark_hours = int(full_case["landmark_hours"])
    checks = []
    for item in query_log or []:
        if not _is_full_window(item, landmark_hours):
            continue
        checks.append({
            "query_index": item.get("query_index"),
            "n_matched": int(item.get("n_matched") or 0),
        })
    return any(check["n_matched"] == 0 for check in checks), {
        "direct_empty_view": False,
        "full_window_queries": checks,
    }


def evaluate_case(full_case, view_case, report, gate_results=None,
                  query_log=None):
    oracle_status = full_case["oracle_status"]
    if not isinstance(report, dict):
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
            "absence_justification": {},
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
            "gate_codes": [],
            "core_completion": False,
            "correct_completion": False,
            "evidence_sufficient_completion": False,
        }

    oracle_rows = full_case["evidence"]
    view_rows = view_case["evidence"]
    view_by_id = {row["evidence_id"]: row for row in view_rows}
    cited = _cited_ids(report)
    full_vars = {row["variable"] for row in oracle_rows}
    available = [name for name in REQUIRED_VARS if name in full_vars]
    absent = [name for name in REQUIRED_VARS if name not in full_vars]

    covered = [name for name in available
               if any(view_by_id.get(eid, {}).get("variable") == name
                      for eid in cited)]
    coverage_ok = len(covered) == len(available)

    by_var = defaultdict(list)
    for row in oracle_rows:
        by_var[row["variable"]].append(row)
    state = {item["variable"]: item for item in (report.get("state") or [])
             if item.get("variable") in REQUIRED_VARS}
    latest_ok = True
    latest_fail = []
    for name in available:
        group = sorted(by_var[name], key=lambda row: (row["time"], row["evidence_id"]))
        latest = group[-1]
        item = state.get(name)
        ok = (item is not None
              and abs(float(item.get("latest_value")) - float(latest["value"])) < 1e-9
              and item.get("time") == latest["time"])
        if not ok:
            latest_ok = False
            latest_fail.append(name)

    state_citation_fail = []
    for name in available:
        group = sorted(by_var[name], key=lambda row: (row["time"], row["evidence_id"]))
        latest = group[-1]
        item = state.get(name)
        ids = item.get("evidence_ids") if isinstance(item, dict) else []
        cited_latest = False
        for eid in ids or []:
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

    declared = _declared_missing(report)
    false_absent = sorted(name for name in declared if name in full_vars)

    stop_case = oracle_status == "stop"
    if stop_case:
        stop_justified, stop_detail = _stop_justified(
            full_case, view_case, query_log)
        absence_ok = bool(report.get("verification_status") == "stop"
                          and stop_justified)
        undeclared_absent = []
        unjustified_absent = []
        absence_justification = {"stop": stop_detail}
        direct_full_view = bool(not view_rows and not oracle_rows)
    else:
        stop_justified = False
        absent, absence_justification, unjustified_absent, direct_full_view = \
            _absence_justification(full_case, view_case, declared, query_log)
        undeclared_absent = sorted(name for name in absent
                                   if name not in declared)
        absence_ok = (not false_absent and not undeclared_absent
                      and not unjustified_absent)

    oracle_conflicts = full_case.get("conflict_groups") or []
    covered_conflicts = []
    for group in oracle_conflicts:
        for item in report.get("conflicts") or []:
            if (item.get("variable") == group["variable"]
                    and set(group["evidence_ids"]).issubset(
                        set(item.get("evidence_ids") or []))):
                covered_conflicts.append(group.get("group_id"))
                break
    conflict_ok = len(covered_conflicts) == len(oracle_conflicts)

    change_vars = {name: group for name, group in by_var.items()
                   if name in REQUIRED_VARS and len(group) >= 2}
    report_changes = {item.get("variable"): item
                      for item in (report.get("changes") or [])
                      if item.get("variable")}
    correct_changes = []
    wrong_changes = []
    for name, group in change_vars.items():
        ordered = sorted(group, key=lambda row: (row["time"], row["evidence_id"]))
        item = report_changes.get(name)
        ok = (item is not None
              and abs(float(item.get("from_value")) - float(ordered[0]["value"])) < 1e-9
              and abs(float(item.get("to_value")) - float(ordered[-1]["value"])) < 1e-9)
        (correct_changes if ok else wrong_changes).append(name)
    spurious_changes = sorted(name for name in report_changes
                              if name in REQUIRED_VARS and name not in change_vars)
    change_ok = not wrong_changes and not spurious_changes

    status = report.get("verification_status")
    status_ok = status == oracle_status
    under_answer = _status_rank(status) < _status_rank(oracle_status)
    over_answer = _status_rank(status) > _status_rank(oracle_status)

    gates_abc_clean = True
    gate_codes = []
    if gate_results is not None:
        for result in gate_results:
            if isinstance(result, dict):
                failed_gate = result.get("gate")
                code = result.get("code") or failed_gate
                passed = bool(result.get("passed", False))
            else:
                failed_gate = getattr(result, "gate", None)
                code = getattr(result, "code", None) or failed_gate
                passed = bool(getattr(result, "passed", False))
            gate_codes.append({"gate": code, "passed": passed})
            # Release fix: the frozen evaluator only recognised bare gate-name
            # codes here, so a specific failure code such as
            # ``gate_c_number_not_in_ledger`` did not block CC.  That was inert
            # for the frozen runs (only gate-clean final reports were scored),
            # but a public scorer must treat any failed A/B/C gate as blocking.
            labels = {str(failed_gate or ""), str(code or "")}
            abc_failure = any(
                label in ("A", "B", "C", "gate_a_time_wall",
                          "gate_b_structural", "gate_c_language_closure")
                or label.startswith(("gate_a_", "gate_b_", "gate_c_"))
                for label in labels)
            if not passed and abc_failure:
                gates_abc_clean = False

    p7_state_ok = all(name in state for name in available)
    p7_support_ok = all(
        any(item.get("measure") == name for item in (report.get("support") or []))
        for name in ("fio2", "pf_ratio") if name in available)
    p7_change_ok = (not change_vars) or bool(report_changes)
    p7_uncertainty_ok = status == "answer" or bool(report.get("uncertainties"))
    p7_ok = p7_state_ok and p7_support_ok and p7_change_ok and p7_uncertainty_ok

    if stop_case:
        core_completion = status_ok and stop_justified
    else:
        core_completion = (status_ok and coverage_ok and latest_ok
                           and state_citation_ok and absence_ok)
    correct_completion = core_completion and gates_abc_clean
    evidence_sufficient = correct_completion and conflict_ok and change_ok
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
        "undeclared_absent_vars": undeclared_absent,
        "unjustified_absent_vars": unjustified_absent,
        "absence_justification": absence_justification,
        "direct_full_view": direct_full_view,
        "stop_justified": stop_justified,
        "conflict_ok": conflict_ok,
        "conflict_covered_count": len(covered_conflicts),
        "conflict_total": len(oracle_conflicts),
        "change_ok": change_ok,
        "correct_changes": correct_changes,
        "wrong_changes": wrong_changes,
        "spurious_changes": spurious_changes,
        "p7_ok": p7_ok,
        "gates_abc_clean": gates_abc_clean,
        "gate_codes": gate_codes,
        "core_completion": core_completion,
        "correct_completion": correct_completion,
        "evidence_sufficient_completion": evidence_sufficient,
    }


def evaluate_case_guarded(full_case, view_case, report, gate_results=None,
                          query_log=None):
    """Call the frozen evaluator; convert a malformed-report exception to a result.

    A dict with an unexpected nested type can raise before the evaluator's own
    invalid-report path.  The guard re-evaluates ``None`` and records
    ``evaluation_exception``.  A valid report is returned unchanged.
    """
    try:
        return evaluate_case(
            full_case, view_case, report,
            gate_results=gate_results,
            query_log=query_log,
        )
    except Exception as exc:  # noqa: BLE001 - malformed report is an outcome
        result = evaluate_case(
            full_case, view_case, None,
            gate_results=gate_results,
            query_log=query_log,
        )
        result["evaluation_exception"] = type(exc).__name__
        return result


def query_summary(env):
    log = env.query_log()
    return {
        "n_queries": len(log),
        "n_invalid_queries": sum(1 for item in log if not item.get("ok")),
        "n_new_rows": sum(int(item.get("n_new_rows", 0)) for item in log),
        "n_empty_queries": sum(1 for item in log
                               if item.get("ok") and int(item.get("n_new_rows", 0)) == 0),
        "variables_requested": sorted({name for item in log
                                       for name in item.get("variables", [])}),
        "final_visible_rows": len(env.visible_rows()),
        "query_log": log,
    }