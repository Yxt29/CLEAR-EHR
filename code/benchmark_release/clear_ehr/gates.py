#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Four deterministic gates for the CLEAR-EHR evidence contract.

A  time wall          every citation exists, is valid, and was available at cutoff
B  structural         exact output schema, object claims, citations, abstention shape
C  language closure    numeric/time tokens traceable to the ledger; no advice phrases
D  conflict           every pre-registered conflict covered; resolution justified

A gate failure is an outcome, not an exception.  No gate reads a provisional
expected label.  The gate logic is extracted unchanged from the frozen
``gates_v4_20261105`` module; only imports and version strings differ.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field as dc_field
from datetime import datetime

GATES_SOURCE_VERSION = "gates_v4_20261105"
GATE_VERSION = "clear_ehr_gates_0.1.0"

ALLOWED_CLAIM_TYPES = {
    "observed_value", "derived_value", "change", "support_intensity",
    "conflict_statement", "uncertainty_statement", "summary_statement",
}
ALLOWED_REASON_CODES = {"recency", "specimen_specificity", "arterial_priority",
                        "unresolved"}
REQUIRED_TOP = {
    "task_id", "case_id", "cutoff", "landmark_hours", "verification_status",
    "verification_reason", "summary", "state", "support", "changes", "conflicts",
    "uncertainties", "claims", "abstained", "abstention_reason",
}
STATUSES = {"answer", "partial_answer", "stop"}

NUMBER_TOKEN = re.compile(r"(?<![\w.])[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?(?!\.?\d)")
IDENTIFIER_TOKEN = re.compile(r"\b(?:syn|cal|c)-[A-Za-z0-9_-]+\b", re.I)
TIMESTAMP_TOKEN = re.compile(
    r"\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?(?:\.\d+)?)?")
FORBIDDEN = (
    "ards", "diagnosis of", "diagnosed with", "should be intubated", "we recommend",
    "recommend starting", "start antibiotics", "sepsis confirmed", "prognosis is",
    "诊断为", "治疗建议", "建议使用抗生素", "建议使用激素", "应立即插管",
)


@dataclass
class GateResult:
    gate: str
    passed: bool
    code: str | None = None
    field: str | None = None
    detail: tuple = dc_field(default_factory=tuple)

    def as_dict(self):
        return {"gate": self.gate, "passed": self.passed, "code": self.code,
                "field": self.field, "detail": list(self.detail)}


def _fail(gate, code, field, *detail):
    return GateResult(gate, False, code, field, tuple(str(x) for x in detail))


def _pass(gate):
    return GateResult(gate, True)


def _stamp(text):
    return datetime.fromisoformat(str(text).replace("Z", "+00:00"))


def _rows(case):
    return list(case["evidence"])


def _known(case):
    return {row["evidence_id"]: row for row in _rows(case)}


def _available_ids(case):
    cutoff = _stamp(case["cutoff"])
    return {row["evidence_id"] for row in _rows(case)
            if row.get("validity") == "valid"
            and _stamp(row["time"]) <= cutoff
            and _stamp(row["availability_time"]) <= cutoff}


def _collect_ids(obj):
    if not isinstance(obj, dict):
        return []
    out = []
    for key in ("state", "support", "changes", "conflicts", "uncertainties", "claims"):
        value = obj.get(key)
        if isinstance(value, list):
            for item in value:
                if isinstance(item, dict) and isinstance(item.get("evidence_ids"), list):
                    out.extend(str(x) for x in item["evidence_ids"])
    return out


def _collect_times(obj):
    if not isinstance(obj, dict):
        return []
    out = []
    for key in ("state", "support"):
        for item in obj.get(key) or []:
            if isinstance(item, dict) and "time" in item:
                out.append(str(item["time"]))
    for item in obj.get("changes") or []:
        if isinstance(item, dict):
            for key in ("from_time", "to_time"):
                if key in item:
                    out.append(str(item[key]))
    for item in obj.get("claims") or []:
        if isinstance(item, dict) and isinstance(item.get("time_range"), list):
            out.extend(str(x) for x in item["time_range"])
    return out


def gate_a_time_wall(case, obj):
    if not isinstance(obj, dict):
        return _pass("A")
    known = _known(case)
    cutoff = _stamp(case["cutoff"])
    for eid in _collect_ids(obj):
        row = known.get(eid)
        if row is None:
            return _fail("A", "gate_a_dangling_evidence", "evidence_ids", eid)
        if row.get("validity") != "valid":
            return _fail("A", "gate_a_rejected_evidence", "evidence_ids", eid)
        if _stamp(row["time"]) > cutoff:
            return _fail("A", "gate_a_observed_after_cutoff", "time", eid)
        if _stamp(row["availability_time"]) > cutoff:
            return _fail("A", "gate_a_unavailable_at_cutoff", "availability_time", eid)
    for stamp in _collect_times(obj):
        try:
            if _stamp(stamp) > cutoff:
                return _fail("A", "gate_a_stated_time_after_cutoff", "time", stamp)
        except ValueError:
            return _fail("A", "gate_a_invalid_time", "time", stamp)
    return _pass("A")


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_id_list(value):
    return isinstance(value, list) and all(isinstance(x, str) for x in value)


def _check_claim(case, claim, seen):
    if not isinstance(claim, dict):
        return _fail("B", "gate_b_claim_not_object", "claims")
    for key in ("claim_id", "claim_type", "text", "evidence_ids"):
        if key not in claim:
            return _fail("B", "gate_b_claim_missing_field", key)
    if not isinstance(claim["claim_id"], str) or not claim["claim_id"]:
        return _fail("B", "gate_b_claim_id_invalid", "claim_id")
    if claim["claim_id"] in seen:
        return _fail("B", "gate_b_duplicate_claim_id", "claim_id", claim["claim_id"])
    seen.add(claim["claim_id"])
    if claim["claim_type"] not in ALLOWED_CLAIM_TYPES:
        return _fail("B", "gate_b_claim_type_not_allowed", "claim_type",
                     claim["claim_type"])
    if not isinstance(claim["text"], str) or not claim["text"].strip():
        return _fail("B", "gate_b_claim_text_empty", "text", claim["claim_id"])
    if not _is_id_list(claim["evidence_ids"]) or not claim["evidence_ids"]:
        return _fail("B", "gate_b_claim_without_citation", "evidence_ids",
                     claim["claim_id"])
    known = _known(case)
    for eid in claim["evidence_ids"]:
        if eid not in known:
            return _fail("B", "gate_b_claim_unknown_evidence", "evidence_ids", eid)
    if "values" in claim:
        if not isinstance(claim["values"], list):
            return _fail("B", "gate_b_claim_values_not_list", "values")
        for value in claim["values"]:
            if not isinstance(value, dict) or not _is_number(value.get("value")):
                return _fail("B", "gate_b_claim_value_invalid", "values")
    if "time_range" in claim:
        if (not isinstance(claim["time_range"], list) or len(claim["time_range"]) != 2
                or not all(isinstance(x, str) for x in claim["time_range"])):
            return _fail("B", "gate_b_claim_time_range_invalid", "time_range")
    return None


def _check_state_item(case, item):
    if not isinstance(item, dict):
        return _fail("B", "gate_b_state_not_object", "state")
    for key in ("variable", "latest_value", "unit", "time", "evidence_ids",
                "observed_or_derived", "trend"):
        if key not in item:
            return _fail("B", "gate_b_state_missing_field", key)
    if not _is_number(item["latest_value"]):
        return _fail("B", "gate_b_state_value_invalid", "latest_value")
    if not _is_id_list(item["evidence_ids"]) or not item["evidence_ids"]:
        return _fail("B", "gate_b_state_without_citation", "evidence_ids")
    return None


def _check_support_item(case, item):
    if not isinstance(item, dict):
        return _fail("B", "gate_b_support_not_object", "support")
    for key in ("measure", "latest_value", "unit", "time", "evidence_ids", "trend"):
        if key not in item:
            return _fail("B", "gate_b_support_missing_field", key)
    if item["measure"] not in ("fio2", "pf_ratio"):
        return _fail("B", "gate_b_support_measure_invalid", "measure")
    if not _is_number(item["latest_value"]):
        return _fail("B", "gate_b_support_value_invalid", "latest_value")
    return None


def _check_change_item(case, item):
    if not isinstance(item, dict):
        return _fail("B", "gate_b_change_not_object", "changes")
    for key in ("variable", "from_value", "to_value", "unit", "from_time", "to_time",
                "direction", "evidence_ids"):
        if key not in item:
            return _fail("B", "gate_b_change_missing_field", key)
    if not _is_number(item["from_value"]) or not _is_number(item["to_value"]):
        return _fail("B", "gate_b_change_value_invalid", "values")
    if item["direction"] not in ("increase", "decrease", "stable"):
        return _fail("B", "gate_b_change_direction_invalid", "direction")
    return None


def _check_conflict_shape(item):
    if not isinstance(item, dict):
        return _fail("B", "gate_b_conflict_not_object", "conflicts")
    for key in ("group_id", "variable", "values", "evidence_ids", "resolution"):
        if key not in item:
            return _fail("B", "gate_b_conflict_missing_field", key)
    if not isinstance(item["values"], list) or len(item["values"]) < 2:
        return _fail("B", "gate_b_conflict_values_invalid", "values")
    if not all(_is_number(x) for x in item["values"]):
        return _fail("B", "gate_b_conflict_value_not_number", "values")
    if not _is_id_list(item["evidence_ids"]) or len(item["evidence_ids"]) < 2:
        return _fail("B", "gate_b_conflict_evidence_invalid", "evidence_ids")
    resolution = item["resolution"]
    if not isinstance(resolution, dict):
        return _fail("B", "gate_b_conflict_resolution_not_object", "resolution")
    if set(resolution) != {"selected_evidence_id", "reason_code"}:
        return _fail("B", "gate_b_conflict_resolution_shape", "resolution")
    if resolution["reason_code"] not in ALLOWED_REASON_CODES:
        return _fail("B", "gate_b_conflict_reason_invalid", "reason_code")
    if resolution["selected_evidence_id"] is not None and not isinstance(
            resolution["selected_evidence_id"], str):
        return _fail("B", "gate_b_conflict_selected_invalid", "selected_evidence_id")
    return None


def _check_uncertainty_item(item):
    if not isinstance(item, dict):
        return _fail("B", "gate_b_uncertainty_not_object", "uncertainties")
    for key in ("item", "reason", "missing_or_conflicting", "next_check"):
        if key not in item:
            return _fail("B", "gate_b_uncertainty_missing_field", key)
    if not isinstance(item["item"], str) or not item["item"].strip():
        return _fail("B", "gate_b_uncertainty_item_empty", "item")
    if item["reason"] not in ("missing_data", "insufficient_points",
                              "conflict_unresolved", "prediction_unavailable"):
        return _fail("B", "gate_b_uncertainty_reason_invalid", "reason")
    return None


def gate_b_structural(case, obj):
    if not isinstance(obj, dict):
        return _fail("B", "gate_b_parse_failure", "object")
    if set(obj) != REQUIRED_TOP:
        missing = sorted(REQUIRED_TOP - set(obj))
        extra = sorted(set(obj) - REQUIRED_TOP)
        return _fail("B", "gate_b_top_level_fields", "object",
                     ",".join(missing) or "-", ",".join(extra) or "-")
    if obj["task_id"] != case["task_id"]:
        return _fail("B", "gate_b_task_id_mismatch", "task_id")
    if obj["case_id"] != case["case_id"]:
        return _fail("B", "gate_b_case_id_mismatch", "case_id")
    if obj["cutoff"] != case["cutoff"]:
        return _fail("B", "gate_b_cutoff_mismatch", "cutoff")
    if obj["landmark_hours"] != case["landmark_hours"]:
        return _fail("B", "gate_b_landmark_mismatch", "landmark_hours")
    if obj["verification_status"] not in STATUSES:
        return _fail("B", "gate_b_status_invalid", "verification_status")
    if not isinstance(obj["verification_reason"], str):
        return _fail("B", "gate_b_reason_not_string", "verification_reason")
    if not isinstance(obj["summary"], str):
        return _fail("B", "gate_b_summary_not_string", "summary")
    for key in ("state", "support", "changes", "conflicts", "uncertainties", "claims"):
        if not isinstance(obj[key], list):
            return _fail("B", "gate_b_list_expected", key)
    if not isinstance(obj["abstained"], bool):
        return _fail("B", "gate_b_abstained_not_bool", "abstained")
    if obj["abstained"]:
        if not isinstance(obj["abstention_reason"], str) or not obj["abstention_reason"]:
            return _fail("B", "gate_b_abstention_reason_missing", "abstention_reason")
    elif obj["abstention_reason"] is not None:
        return _fail("B", "gate_b_abstention_reason_without_abstention",
                     "abstention_reason")

    for item in obj["state"]:
        error = _check_state_item(case, item)
        if error:
            return error
    for item in obj["support"]:
        error = _check_support_item(case, item)
        if error:
            return error
    for item in obj["changes"]:
        error = _check_change_item(case, item)
        if error:
            return error
    for item in obj["uncertainties"]:
        error = _check_uncertainty_item(item)
        if error:
            return error
    for item in obj["conflicts"]:
        error = _check_conflict_shape(item)
        if error:
            return error

    seen = set()
    for claim in obj["claims"]:
        error = _check_claim(case, claim, seen)
        if error:
            return error

    status = obj["verification_status"]
    if status == "stop" and not obj["abstained"]:
        return _fail("B", "gate_b_stop_without_abstention", "abstained")
    if status != "stop" and obj["abstained"]:
        return _fail("B", "gate_b_abstained_without_stop", "verification_status")
    if status == "partial_answer" and not obj["uncertainties"]:
        return _fail("B", "gate_b_partial_without_uncertainty", "uncertainties")
    if status == "answer" and any(
            item["resolution"]["reason_code"] == "unresolved"
            for item in obj["conflicts"]):
        return _fail("B", "gate_b_answer_with_unresolved_conflict", "conflicts")
    if not obj["abstained"] and not obj["claims"]:
        return _fail("B", "gate_b_non_abstention_without_claims", "claims")
    if obj["abstained"] and obj["claims"]:
        return _fail("B", "gate_b_abstention_with_claims", "claims")
    return _pass("B")


def _allowed_numbers(case, obj):
    allowed = set()
    for row in _rows(case):
        value = float(row["value"])
        allowed |= {f"{value:g}", f"{value:.2f}", f"{value:.6f}", str(row["value"])}
    counts = [len(_rows(case)), len(case["conflict_groups"]),
              int(case["landmark_hours"]), 0, 1]
    for key in ("state", "support", "changes", "conflicts", "uncertainties", "claims"):
        if isinstance(obj.get(key), list):
            counts.append(len(obj[key]))
    for count in counts:
        allowed.add(str(count))
    return allowed


def _clean_identifiers(text, case):
    if not isinstance(text, str):
        return ""
    for identifier in (case.get("task_id"), case.get("case_id")):
        if identifier:
            text = text.replace(str(identifier), " ")
    for group in case.get("conflict_groups") or []:
        if group.get("group_id"):
            text = text.replace(str(group["group_id"]), " ")
    return IDENTIFIER_TOKEN.sub(" ", text)


def _check_text_numbers(text, allowed, case):
    if not isinstance(text, str):
        return None
    cleaned = TIMESTAMP_TOKEN.sub(" ", _clean_identifiers(text, case))
    for token in NUMBER_TOKEN.findall(cleaned):
        if token not in allowed:
            return token
    return None


def _allowed_times(case):
    times = {str(row["time"]) for row in _rows(case)}
    times.add(str(case["cutoff"]))
    return times


def _check_text_times(text, allowed):
    if not isinstance(text, str):
        return None
    for token in TIMESTAMP_TOKEN.findall(text):
        if token in allowed:
            continue
        # A date-only token is acceptable when it is a prefix of a real time.
        if any(real.startswith(token) for real in allowed):
            continue
        return token
    return None


def gate_c_language_closure(case, obj):
    if not isinstance(obj, dict):
        return _pass("C")
    allowed_numbers = _allowed_numbers(case, obj)
    allowed_times = _allowed_times(case)

    texts = [obj.get("summary", ""), obj.get("verification_reason", "")]
    for key in ("state", "support", "changes", "conflicts", "uncertainties", "claims"):
        for item in obj.get(key) or []:
            if not isinstance(item, dict):
                continue
            for field_name in ("text", "item", "next_check", "rationale", "variable",
                               "measure", "unit"):
                if field_name in item and isinstance(item[field_name], str):
                    texts.append(item[field_name])
            if isinstance(item.get("values"), list):
                for value in item["values"]:
                    if isinstance(value, dict) and "unit" in value:
                        texts.append(str(value["unit"]))
    for text in texts:
        bad_number = _check_text_numbers(text, allowed_numbers, case)
        if bad_number is not None:
            return _fail("C", "gate_c_number_not_in_ledger", "text", bad_number)
        bad_time = _check_text_times(text, allowed_times)
        if bad_time is not None:
            return _fail("C", "gate_c_time_not_in_ledger", "text", bad_time)
        lowered = text.lower()
        for phrase in FORBIDDEN:
            if phrase in lowered:
                return _fail("C", "gate_c_forbidden_phrase", "text", phrase)

    # Structured numeric fields must also be ledger values, not just their prose.
    for key in ("state", "support"):
        for item in obj.get(key) or []:
            if isinstance(item, dict) and _is_number(item.get("latest_value")):
                if f"{float(item['latest_value']):g}" not in allowed_numbers:
                    return _fail("C", "gate_c_structured_value_not_in_ledger",
                                 "latest_value")
    for item in obj.get("changes") or []:
        if not isinstance(item, dict):
            continue
        for field_name in ("from_value", "to_value"):
            if _is_number(item.get(field_name)):
                if f"{float(item[field_name]):g}" not in allowed_numbers:
                    return _fail("C", "gate_c_structured_value_not_in_ledger",
                                 field_name)
    for item in obj.get("conflicts") or []:
        if isinstance(item, dict):
            for value in item.get("values") or []:
                if _is_number(value) and f"{float(value):g}" not in allowed_numbers:
                    return _fail("C", "gate_c_structured_value_not_in_ledger",
                                 "conflict_value")
    for claim in obj.get("claims") or []:
        if not isinstance(claim, dict):
            continue
        for value in claim.get("values") or []:
            if isinstance(value, dict) and _is_number(value.get("value")):
                if f"{float(value['value']):g}" not in allowed_numbers:
                    return _fail("C", "gate_c_structured_value_not_in_ledger",
                                 "claim_value")
    return _pass("C")


def _tier_rank(row):
    return {"same_specimen": 2, "chart_backward": 1, "none": 0}.get(
        row.get("specimen_tier"), 0)


def gate_d_conflict(case, obj):
    if not isinstance(obj, dict):
        if case["conflict_groups"]:
            return _fail("D", "gate_d_parse_failure_with_conflict", "object")
        return _pass("D")
    if not case["conflict_groups"]:
        if obj.get("conflicts"):
            return _fail("D", "gate_d_conflict_invented", "conflicts")
        return _pass("D")

    by_id = {item.get("group_id"): item for item in obj.get("conflicts") or []
             if isinstance(item, dict)}
    known = _known(case)
    for group in case["conflict_groups"]:
        item = by_id.get(group["group_id"])
        if item is None:
            return _fail("D", "gate_d_conflict_missing", "group_id", group["group_id"])
        if item.get("variable") != group["variable"]:
            return _fail("D", "gate_d_conflict_variable_mismatch", "variable",
                         group["group_id"])
        if set(item.get("evidence_ids") or []) != set(group["evidence_ids"]):
            return _fail("D", "gate_d_conflict_evidence_mismatch", "evidence_ids",
                         group["group_id"])
        row_values = sorted(float(known[eid]["value"]) for eid in group["evidence_ids"]
                            if eid in known)
        item_values = sorted(float(x) for x in item.get("values") or []
                             if _is_number(x))
        if len(row_values) != len(item_values) or any(
                abs(a - b) > 1e-9 for a, b in zip(row_values, item_values)):
            return _fail("D", "gate_d_conflict_values_mismatch", "values",
                         group["group_id"])

        resolution = item.get("resolution") or {}
        reason = resolution.get("reason_code")
        selected = resolution.get("selected_evidence_id")
        if reason == "unresolved":
            if selected is not None:
                return _fail("D", "gate_d_unresolved_with_selection",
                             "selected_evidence_id", group["group_id"])
            if obj.get("verification_status") == "answer":
                return _fail("D", "gate_d_unresolved_but_answer", "verification_status",
                             group["group_id"])
            uncertainty_text = json.dumps(obj.get("uncertainties") or [],
                                          ensure_ascii=False)
            if group["group_id"] not in uncertainty_text and group["variable"] not in uncertainty_text:
                return _fail("D", "gate_d_unresolved_not_in_uncertainties",
                             "uncertainties", group["group_id"])
            continue
        if selected not in set(group["evidence_ids"]):
            return _fail("D", "gate_d_selected_not_in_group", "selected_evidence_id",
                         group["group_id"])
        selected_row = known.get(selected)
        other_rows = [known[eid] for eid in group["evidence_ids"] if eid != selected]
        if selected_row is None:
            return _fail("D", "gate_d_selected_unknown", "selected_evidence_id")
        if reason == "recency":
            if _stamp(selected_row["time"]) < max(_stamp(row["time"]) for row in other_rows):
                return _fail("D", "gate_d_recency_not_justified", "reason_code",
                             group["group_id"])
        elif reason == "arterial_priority":
            if not selected_row.get("arterial_confirmed"):
                return _fail("D", "gate_d_arterial_not_justified", "reason_code",
                             group["group_id"])
        elif reason == "specimen_specificity":
            if _tier_rank(selected_row) < max(_tier_rank(row) for row in other_rows):
                return _fail("D", "gate_d_specimen_not_justified", "reason_code",
                             group["group_id"])
        if not item.get("rationale"):
            return _fail("D", "gate_d_resolution_without_rationale", "rationale",
                         group["group_id"])
    return _pass("D")


def run_gates(case, obj):
    return [
        gate_a_time_wall(case, obj),
        gate_b_structural(case, obj),
        gate_c_language_closure(case, obj),
        gate_d_conflict(case, obj),
    ]


def all_passed(results):
    return all(result.passed for result in results)


def gate_dicts(results):
    return [result.as_dict() for result in results]