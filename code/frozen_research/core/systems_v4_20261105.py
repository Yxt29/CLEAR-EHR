#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T, D14 and E14 for the development calibration.

T  deterministic template over the filtered ledger
D  direct 14B output, no gates, no fallback
E  direct 14B output -> gates A/B/C/D -> T fallback -> gates again -> abstain if both fail

No training, no external API.  The raw model output is retained; a parse failure is
an outcome, not repaired.
"""
from __future__ import annotations

import json
from collections import defaultdict

from gates_v4_20261105 import ALLOWED_REASON_CODES, all_passed, run_gates

REQUIRED_VARS = ("resp_rate", "spo2", "fio2", "pf_ratio")
KEY_VARS = ("spo2", "fio2", "pf_ratio")


def _sorted_rows(case):
    return sorted(case["evidence"], key=lambda row: (row["time"], row["evidence_id"]))


def _by_variable(rows):
    out = defaultdict(list)
    for row in rows:
        out[row["variable"]].append(row)
    return out


def _trend(rows):
    if len(rows) < 2:
        return "insufficient_points"
    first, last = rows[0]["value"], rows[-1]["value"]
    if abs(float(first) - float(last)) < 1e-12:
        return "stable"
    return "up" if float(last) > float(first) else "down"


def _latest(rows):
    return max(rows, key=lambda row: (row["time"], row["evidence_id"]))


def _claim(claim_id, claim_type, text, evidence_ids, time_range, values):
    return {
        "claim_id": claim_id,
        "claim_type": claim_type,
        "text": text,
        "evidence_ids": list(evidence_ids),
        "time_range": list(time_range),
        "values": list(values),
    }


def template_response(case):
    """A deterministic, gate-clean report.  This is T and E's fallback."""
    rows = _sorted_rows(case)
    by_var = _by_variable(rows)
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
        direction = "stable" if abs(delta) < 1e-12 else ("increase" if delta > 0 else "decrease")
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
    for group in case["conflict_groups"]:
        members = [known[eid] for eid in group["evidence_ids"] if eid in known]
        if len(members) < 2:
            continue
        members = sorted(members, key=lambda row: (row["time"], row["evidence_id"]))
        same_time = members[0]["time"] == members[-1]["time"]
        selected = None if same_time else members[-1]["evidence_id"]
        reason = "unresolved" if same_time else "recency"
        conflicts.append({
            "group_id": group["group_id"],
            "variable": group["variable"],
            "values": [row["value"] for row in members],
            "evidence_ids": [row["evidence_id"] for row in members],
            "resolution": {"selected_evidence_id": selected, "reason_code": reason},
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
    missing = [name for name in REQUIRED_VARS if name not in present]
    for name in missing:
        uncertainties.append({
            "item": f"missing required variable {name}",
            "reason": "missing_data",
            "missing_or_conflicting": [],
            "next_check": f"query {name} within cutoff",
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
        status = "partial_answer" if (unresolved or missing or len(rows) < 4) else "answer"
        if status == "partial_answer":
            reason = "Some required content is missing, sparse, or conflict-unresolved."
        else:
            reason = "Available evidence supports the requested review."
        summary = ("Recent respiratory state and support intensity are summarized with "
                   "cited evidence. Pre-specified conflicts are resolved or listed as "
                   "unresolved.")

        for item in state:
            claim_type = ("derived_value" if item["observed_or_derived"] == "derived"
                          else "observed_value")
            claims.append(_claim(
                f"c-state-{len(claims):03d}", claim_type,
                f"{item['variable']} is {item['latest_value']:g} {item['unit']} at {item['time']}.",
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


def abstain_response(case, reason="controlled_agent_fallback_failed"):
    return {
        "task_id": case["task_id"],
        "case_id": case["case_id"],
        "cutoff": case["cutoff"],
        "landmark_hours": case["landmark_hours"],
        "verification_status": "stop",
        "verification_reason": "Both the model report and the template fallback failed gates.",
        "summary": "No report can be supported.",
        "state": [],
        "support": [],
        "changes": [],
        "conflicts": [],
        "uncertainties": [{
            "item": "controlled fallback failed",
            "reason": "missing_data",
            "missing_or_conflicting": [],
            "next_check": "manual review",
        }],
        "claims": [],
        "abstained": True,
        "abstention_reason": reason,
    }


def run_template(case):
    obj = template_response(case)
    return {
        "arm": "T",
        "final_obj": obj,
        "final_source": "template",
        "fallback_applied": False,
        "triggered_gates": [],
        "pre_fallback_error": None,
        "model_obj": None,
        "model_raw": "",
        "model_error": None,
        "gate_results": run_gates(case, obj),
        "template_only": True,
    }


def run_direct(case, model_result):
    obj = model_result.get("obj")
    return {
        "arm": "D14",
        "final_obj": obj,
        "final_source": "model" if obj is not None else "parse_failure",
        "fallback_applied": False,
        "triggered_gates": [],
        "pre_fallback_error": model_result.get("error"),
        "model_obj": obj,
        "model_raw": model_result.get("raw", ""),
        "model_error": model_result.get("error"),
        "gate_results": [],
        "template_only": False,
    }


def run_gated(case, model_result):
    model_obj = model_result.get("obj")
    model_gates = run_gates(case, model_obj)
    triggered = [result.gate for result in model_gates if not result.passed]
    pre_error = model_result.get("error")
    if model_obj is None and not pre_error:
        pre_error = "parse_failure"

    if model_obj is not None and all_passed(model_gates):
        return {
            "arm": "E14",
            "final_obj": model_obj,
            "final_source": "model",
            "fallback_applied": False,
            "triggered_gates": [],
            "pre_fallback_error": None,
            "model_obj": model_obj,
            "model_raw": model_result.get("raw", ""),
            "model_error": model_result.get("error"),
            "gate_results": model_gates,
            "template_only": False,
        }

    template_obj = template_response(case)
    template_gates = run_gates(case, template_obj)
    if all_passed(template_gates):
        return {
            "arm": "E14",
            "final_obj": template_obj,
            "final_source": "template",
            "fallback_applied": True,
            "triggered_gates": triggered,
            "pre_fallback_error": pre_error or ",".join(
                result.code or "" for result in model_gates if not result.passed),
            "model_obj": model_obj,
            "model_raw": model_result.get("raw", ""),
            "model_error": model_result.get("error"),
            "gate_results": model_gates + template_gates,
            "template_only": True,
        }

    return {
        "arm": "E14",
        "final_obj": abstain_response(case),
        "final_source": "abstain",
        "fallback_applied": True,
        "triggered_gates": triggered + [result.gate for result in template_gates
                                        if not result.passed],
        "pre_fallback_error": pre_error or "model_gate_failure",
        "model_obj": model_obj,
        "model_raw": model_result.get("raw", ""),
        "model_error": model_result.get("error"),
        "gate_results": model_gates + template_gates,
        "template_only": True,
    }


def strip_volatile(result):
    return {key: value for key, value in result.items()
            if key not in ("model_raw", "latency_seconds")}


def canonical(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))