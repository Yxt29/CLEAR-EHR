#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Case schema, validation, loading, and view construction.

A case is a JSON object with:

* ``case_key`` / ``case_id`` / ``task_id``
* ``cutoff`` (ISO 8601), ``landmark_hours`` (positive integer)
* ``full_evidence``: the complete eligible ledger at the cutoff
* ``initial_evidence``: the recent first-pass subset shown to the agent
* ``query_policy`` (optional; if present it must match the benchmark policy)

Every row must be the eligible, valid record for the landmark window:
``time`` inside ``[cutoff - landmark_hours, cutoff]``, ``availability_time <=
cutoff``, and ``validity == "valid"``.  Filtering is the data owner's job; the
package validates rather than silently drops rows.

Extra top-level metadata is allowed and ignored.  Labels are recomputed from
the ledger; a remote ``oracle_status`` field is never trusted.
"""
from __future__ import annotations

import copy
import json
import math
from datetime import datetime, timedelta
from pathlib import Path

from .conflicts import build_conflict
from .constants import (
    DEFAULT_QUERY_POLICY,
    REQUIRED_EVIDENCE_FIELDS,
    SCHEMA_VERSION,
    TASK_ID,
    VALID_VARIABLES,
)
from .labels import status_v2

CASE_TOP_REQUIRED = (
    "case_key", "case_id", "task_id", "cutoff", "landmark_hours",
    "full_evidence", "initial_evidence",
)


class CaseValidationError(ValueError):
    """Raised when a case does not satisfy the release schema."""


def fixtures_dir():
    return Path(__file__).resolve().parent / "fixtures"


def load_case(path):
    path = Path(path)
    with path.open(encoding="utf-8") as stream:
        case = json.load(stream)
    if not isinstance(case, dict):
        raise CaseValidationError(f"{path}: top level must be a JSON object")
    return case


def iter_case_paths(path):
    path = Path(path)
    if path.is_file():
        return [path]
    return sorted(p for p in path.glob("*.json") if not p.name.startswith("."))


def load_cases(path):
    return [load_case(p) for p in iter_case_paths(path)]


def normalize_case(case):
    """Return a copy with the default query policy filled in."""
    out = copy.deepcopy(case)
    out["query_policy"] = {**DEFAULT_QUERY_POLICY,
                           **(case.get("query_policy") or {})}
    return out


def _iso(value, where):
    if not isinstance(value, str):
        raise CaseValidationError(f"{where}: timestamp must be a string")
    try:
        return datetime.fromisoformat(value)
    except ValueError as exc:
        raise CaseValidationError(f"{where}: invalid ISO timestamp {value!r}") from exc


def _validate_row(row, where, cutoff, window_start):
    if not isinstance(row, dict):
        raise CaseValidationError(f"{where}: evidence row must be an object")
    for key in REQUIRED_EVIDENCE_FIELDS:
        if key not in row:
            raise CaseValidationError(f"{where}: missing field {key!r}")
    evidence_id = row["evidence_id"]
    if not isinstance(evidence_id, str) or not evidence_id.strip():
        raise CaseValidationError(f"{where}: evidence_id must be a non-empty string")
    if any(ch.isspace() for ch in evidence_id):
        raise CaseValidationError(f"{where}: evidence_id must not contain whitespace")
    if row["variable"] not in VALID_VARIABLES:
        raise CaseValidationError(
            f"{where}: unknown variable {row['variable']!r}")
    value = row["value"]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CaseValidationError(f"{where}: value must be numeric")
    if not math.isfinite(float(value)):
        raise CaseValidationError(f"{where}: value must be finite")
    if not isinstance(row["unit"], str) or not row["unit"].strip():
        raise CaseValidationError(f"{where}: unit must be a non-empty string")
    stamp = _iso(row["time"], f"{where}.time")
    available = _iso(row["availability_time"], f"{where}.availability_time")
    if stamp < window_start or stamp > cutoff:
        raise CaseValidationError(
            f"{where}: time outside the landmark window at cutoff")
    if available > cutoff:
        raise CaseValidationError(
            f"{where}: availability_time after cutoff (future leak)")
    if row["validity"] != "valid":
        raise CaseValidationError(
            f"{where}: ledger rows must be filtered to validity='valid'")
    if not isinstance(row["provenance"], str) or not row["provenance"].strip():
        raise CaseValidationError(f"{where}: provenance must be a non-empty string")
    if not isinstance(row["specimen_tier"], str) or not row["specimen_tier"].strip():
        raise CaseValidationError(f"{where}: specimen_tier must be a non-empty string")
    if not isinstance(row["arterial_confirmed"], bool):
        raise CaseValidationError(f"{where}: arterial_confirmed must be boolean")


def validate_case(case):
    """Validate a case and return it unchanged on success."""
    if not isinstance(case, dict):
        raise CaseValidationError("case must be a JSON object")
    for key in CASE_TOP_REQUIRED:
        if key not in case:
            raise CaseValidationError(f"missing top-level field {key!r}")
    for key in ("case_key", "case_id", "task_id"):
        if not isinstance(case[key], str) or not case[key].strip():
            raise CaseValidationError(f"{key} must be a non-empty string")
    if "schema_version" in case and case["schema_version"] != SCHEMA_VERSION:
        raise CaseValidationError(
            f"unsupported schema_version {case['schema_version']!r}")
    cutoff = _iso(case["cutoff"], "cutoff")
    landmark = case["landmark_hours"]
    if isinstance(landmark, bool) or not isinstance(landmark, int) or landmark <= 0:
        raise CaseValidationError("landmark_hours must be a positive integer")
    window_start = cutoff - timedelta(hours=landmark)

    full = case["full_evidence"]
    initial = case["initial_evidence"]
    if not isinstance(full, list) or not isinstance(initial, list):
        raise CaseValidationError("full_evidence and initial_evidence must be lists")

    seen = set()
    full_by_id = {}
    for index, row in enumerate(full):
        where = f"full_evidence[{index}]"
        _validate_row(row, where, cutoff, window_start)
        if row["evidence_id"] in seen:
            raise CaseValidationError(
                f"{where}: duplicate evidence_id {row['evidence_id']!r}")
        seen.add(row["evidence_id"])
        full_by_id[row["evidence_id"]] = row
    for index, row in enumerate(initial):
        where = f"initial_evidence[{index}]"
        _validate_row(row, where, cutoff, window_start)
        prior = full_by_id.get(row["evidence_id"])
        if prior is None:
            raise CaseValidationError(
                f"{where}: initial row not present in full_evidence")
        if prior != row:
            raise CaseValidationError(
                f"{where}: initial row differs from the full ledger row")

    policy = case.get("query_policy")
    if policy is not None:
        if not isinstance(policy, dict):
            raise CaseValidationError("query_policy must be an object")
        merged = {**DEFAULT_QUERY_POLICY, **policy}
        for key, expected in DEFAULT_QUERY_POLICY.items():
            if merged.get(key) != expected:
                raise CaseValidationError(
                    f"query_policy.{key}={merged.get(key)!r} differs from the "
                    f"benchmark value {expected!r}; a changed budget is a new "
                    "benchmark variant")
    return case


def oracle_case(case, group_id="conf-01"):
    """Full eligible view plus the programmatic oracle labels."""
    case = normalize_case(case)
    rows = sorted(case["full_evidence"],
                  key=lambda row: (row["time"], row["evidence_id"]))
    conflicts = build_conflict(rows, group_id=group_id)
    status, reason = status_v2(rows)
    return {
        "case_key": case["case_key"],
        "case_id": case["case_id"],
        "task_id": case["task_id"],
        "cutoff": case["cutoff"],
        "landmark_hours": int(case["landmark_hours"]),
        "evidence": rows,
        "conflict_groups": conflicts,
        "oracle_status": status,
        "oracle_status_reason": reason,
    }


def initial_case(case, group_id="conf-01"):
    """Initial visible view plus its programmatic label."""
    case = normalize_case(case)
    rows = sorted(case["initial_evidence"],
                  key=lambda row: (row["time"], row["evidence_id"]))
    conflicts = build_conflict(rows, group_id=group_id)
    status, reason = status_v2(rows)
    return {
        "case_key": case["case_key"],
        "case_id": case["case_id"],
        "task_id": case["task_id"],
        "cutoff": case["cutoff"],
        "landmark_hours": int(case["landmark_hours"]),
        "evidence": rows,
        "conflict_groups": conflicts,
        "initial_status": status,
        "initial_status_reason": reason,
    }


def assert_benchmark_identity(case):
    """Official cases use the frozen task id; custom tasks may differ."""
    if case.get("task_id") != TASK_ID:
        raise CaseValidationError(
            f"task_id {case.get('task_id')!r} is not the CLEAR-EHR task id "
            f"{TASK_ID!r}; set task_id explicitly for a new task")
    return case