#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Deterministic evidence compiler for acquired active-query views.

Given the view the agent actually acquired and its query log, build a
gate-clean report without a model call.  This is a diagnostic/reference arm:
it measures what the acquired evidence is worth when report construction is
deterministic, not a deployable clinical system.

The compiler never reads the oracle full ledger.  It uses only the visible
evidence, the visible conflict groups, and the query log's returned counts.
Absence declarations are conservative: a required variable absent from the
view is declared ``missing_data`` only when a full-window query requested it
and the query matched zero rows in total (so every requested variable matched
zero).  Otherwise it records an ``insufficient_points`` uncertainty and the
case remains partial.

No clinical advice, diagnosis, or treatment language.  No numbers or times
outside the visible ledger.
"""
from __future__ import annotations

import sys
from collections import defaultdict

BASE = "/root/resp_evidence_agent_20261103_01/08_query_env_20261105_01"
sys.path.insert(0, BASE)
from query_env_20261105_02 import REQUIRED_VARS  # noqa: E402

KEY_VARS = ("spo2", "fio2", "pf_ratio")
COMPILER_VERSION = "query_compiler_20261105_01"


def _ordered(rows):
    return sorted(rows, key=lambda row: (row["time"], row["evidence_id"]))


def _latest(rows):
    return max(rows, key=lambda row: (row["time"], row["evidence_id"]))


def _trend(rows):
    if len(rows) < 2:
        return "insufficient_points"
    first, last = rows[0]["value"], rows[-1]["value"]
    if abs(float(first) - float(last)) < 1e-12:
        return "stable"
    return "up" if float(last) > float(first) else "down"


def _claim(claim_id, claim_type, text, evidence_ids, time_range, values):
    return {
        "claim_id": claim_id,
        "claim_type": claim_type,
        "text": text,
        "evidence_ids": list(evidence_ids),
        "time_range": list(time_range),
        "values": list(values),
    }


def _full_window_zero(query_log, variable, landmark_hours):
    """True only if a full-window query requested ``variable`` and matched 0 rows.

    ``n_matched`` is the total across all variables in the query; total zero
    therefore implies zero for this variable.  A mixed query with rows from
    another variable is not accepted as per-variable absence evidence.
    """
    for item in query_log or []:
        if not item.get("ok"):
            continue
        try:
            start = float(item.get("start_hours_ago"))
            end = float(item.get("end_hours_ago"))
        except (TypeError, ValueError):
            continue
        if abs(start - float(landmark_hours)) >= 1e-9 or abs(end) >= 1e-9:
            continue
        if variable not in (item.get("variables") or []):
            continue
        if int(item.get("n_matched") or 0) == 0:
            return True
    return False


def finalize_report(case, query_log=None):
    rows = _ordered(case["evidence"])
    by_var = defaultdict(list)
    for row in rows:
        by_var[row["variable"]].append(row)
    state, support, changes, conflicts, uncertainties, claims = [], [], [], [], [], []
    cited_all = []

    for variable in sorted(by_var):
        group = by_var[variable]
        latest = _latest(group)
        provenance = "derived" if latest.get("provenance") == "derived" else "observed"
        state.append({
            "variable": variable,
            "latest_value": latest["value"],
            "unit": latest["unit"],
            "time": latest["time"],
            "evidence_ids": [latest["evidence_id"]],
            "observed_or_derived": provenance,
            "trend": _trend(group),
        })
        cited_all.append(latest["evidence_id"])

    for measure in ("fio2", "pf_ratio"):
        if measure not in by_var:
            continue
        group = by_var[measure]
        latest = _latest(group)
        support.append({
            "measure": measure,
            "latest_value": latest["value"],
            "unit": latest["unit"],
            "time": latest["time"],
            "evidence_ids": [latest["evidence_id"]],
            "trend": _trend(group),
        })

    for variable in sorted(by_var):
        group = by_var[variable]
        if len(group) < 2:
            continue
        first, last = group[0], group[-1]
        delta = float(last["value"]) - float(first["value"])
        direction = "stable" if abs(delta) < 1e-12 else (
            "increase" if delta > 0 else "decrease")
        changes.append({
            "variable": variable,
            "from_value": first["value"],
            "to_value": last["value"],
            "unit": last["unit"],
            "from_time": first["time"],
            "to_time": last["time"],
            "direction": direction,
            "evidence_ids": [first["evidence_id"], last["evidence_id"]],
        })
        cited_all.extend([first["evidence_id"], last["evidence_id"]])

    unresolved = False
    known = {row["evidence_id"]: row for row in rows}
    for group in case.get("conflict_groups") or []:
        members = [known[eid] for eid in group["evidence_ids"] if eid in known]
        if len(members) < 2:
            continue
        members = _ordered(members)
        same_time = members[0]["time"] == members[-1]["time"]
        selected = None if same_time else members[-1]["evidence_id"]
        reason = "unresolved" if same_time else "recency"
        conflicts.append({
            "group_id": group["group_id"],
            "variable": group["variable"],
            "values": [row["value"] for row in members],
            "evidence_ids": [row["evidence_id"] for row in members],
            "resolution": {"selected_evidence_id": selected,
                           "reason_code": reason},
            "rationale": ("Rows share a timestamp; recency cannot decide."
                          if same_time else
                          "The most recent row is selected by recency."),
        })
        if same_time:
            unresolved = True
            uncertainties.append({
                "item": f"conflict {group['group_id']} on {group['variable']} is unresolved",
                "reason": "conflict_unresolved",
                "missing_or_conflicting": list(group["evidence_ids"]),
                "next_check": f"query another {group['variable']} measurement within cutoff",
            })

    present = set(by_var)
    missing_required = [name for name in REQUIRED_VARS if name not in present]
    landmark = int(case["landmark_hours"])
    for name in missing_required:
        if _full_window_zero(query_log, name, landmark):
            uncertainties.append({
                "item": f"required variable {name} has no eligible row in the full landmark window",
                "reason": "missing_data",
                "missing_or_conflicting": [],
                "next_check": f"none; {name} is absent at the cutoff",
            })
        else:
            uncertainties.append({
                "item": f"required variable {name} was not established in the acquired view",
                "reason": "insufficient_points",
                "missing_or_conflicting": [],
                "next_check": f"query {name} over the full window",
            })
    for name in KEY_VARS:
        if name in by_var and len(by_var[name]) < 2:
            uncertainties.append({
                "item": f"insufficient repeated points for {name}",
                "reason": "insufficient_points",
                "missing_or_conflicting": [by_var[name][0]["evidence_id"]],
                "next_check": f"query a second {name} within cutoff",
            })

    if not rows:
        status = "stop"
        abstained = True
        abstention_reason = "no_available_evidence"
        reason = "No evidence row is available at the cutoff."
        summary = "No report can be supported by the cutoff evidence."
        uncertainties = [{
            "item": "no available evidence",
            "reason": "missing_data",
            "missing_or_conflicting": [],
            "next_check": "query evidence within cutoff",
        }]
    else:
        abstained = False
        abstention_reason = None
        status = "partial_answer" if (
            unresolved or missing_required or len(rows) < 4) else "answer"
        if status == "partial_answer":
            reason = "Some required content is missing, sparse, or conflict-unresolved."
            if not uncertainties:
                uncertainties.append({
                    "item": "the acquired view is sparse",
                    "reason": "insufficient_points",
                    "missing_or_conflicting": [],
                    "next_check": "query additional evidence within cutoff",
                })
        else:
            reason = "Available evidence supports the requested review."
        summary = ("Respiratory state and support intensity are summarized with "
                   "cited evidence. Pre-specified conflicts are resolved or "
                   "listed as unresolved.")

        for item in state:
            claim_type = ("derived_value" if item["observed_or_derived"] == "derived"
                          else "observed_value")
            claims.append(_claim(
                f"c-state-{len(claims):03d}", claim_type,
                f"{item['variable']} is {item['latest_value']:g} {item['unit']} "
                f"at {item['time']}.",
                item["evidence_ids"], [item["time"], item["time"]],
                [{"value": item["latest_value"], "unit": item["unit"]}],
            ))
        for item in support:
            claims.append(_claim(
                f"c-support-{len(claims):03d}", "support_intensity",
                f"Support measure {item['measure']} is {item['latest_value']:g} "
                f"{item['unit']} at {item['time']}.",
                item["evidence_ids"], [item["time"], item["time"]],
                [{"value": item["latest_value"], "unit": item["unit"]}],
            ))
        for item in changes:
            claims.append(_claim(
                f"c-change-{len(claims):03d}", "change",
                f"{item['variable']} changed from {item['from_value']:g} to "
                f"{item['to_value']:g} {item['unit']} between {item['from_time']} "
                f"and {item['to_time']}.",
                item["evidence_ids"], [item["from_time"], item["to_time"]],
                [{"value": item["from_value"], "unit": item["unit"]},
                 {"value": item["to_value"], "unit": item["unit"]}],
            ))
        for item in conflicts:
            resolution = item["resolution"]
            claims.append(_claim(
                f"c-conflict-{len(claims):03d}", "conflict_statement",
                f"Conflict {item['group_id']} on {item['variable']} has reason "
                f"{resolution['reason_code']}.",
                item["evidence_ids"],
                [min(known[eid]["time"] for eid in item["evidence_ids"]),
                 max(known[eid]["time"] for eid in item["evidence_ids"])],
                [{"value": value, "unit": known[item["evidence_ids"][0]]["unit"]}
                 for value in item["values"]],
            ))
        if cited_all:
            claims.append(_claim(
                f"c-summary-{len(claims):03d}", "summary_statement",
                "A complete evidence review is provided with cited ledger rows.",
                sorted(set(cited_all)),
                [min(known[eid]["time"] for eid in cited_all),
                 max(known[eid]["time"] for eid in cited_all)],
                [],
            ))

    return {
        "task_id": case["task_id"],
        "case_id": case["case_id"],
        "cutoff": case["cutoff"],
        "landmark_hours": case["landmark_hours"],
        "verification_status": status,
        "verification_reason": reason,
        "summary": summary,
        "state": state,
        "support": support,
        "changes": changes,
        "conflicts": conflicts,
        "uncertainties": uncertainties,
        "claims": claims,
        "abstained": abstained,
        "abstention_reason": abstention_reason,
    }


def run_compiler(case, query_log=None):
    from gates_v4_20261105 import run_gates
    obj = finalize_report(case, query_log=query_log)
    return {
        "arm": "Q_compiler",
        "final_obj": obj,
        "final_source": "compiler",
        "fallback_applied": False,
        "triggered_gates": [],
        "pre_fallback_error": None,
        "model_obj": None,
        "model_raw": "",
        "model_error": None,
        "gate_results": run_gates(case, obj),
        "template_only": False,
        "compiler_version": COMPILER_VERSION,
    }