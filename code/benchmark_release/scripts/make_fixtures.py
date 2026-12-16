#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate the fully synthetic CLEAR-EHR fixtures.

No MIMIC data, no patient identifiers, no randomness.  Every evidence id is a
``syn-`` label and every timestamp is in the fictional year 2030.  Run from the
release root:

    python scripts/make_fixtures.py

The script refuses to overwrite existing fixtures.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIX = ROOT / "clear_ehr" / "fixtures"

CUTOFF = "2030-01-02T12:00:00"
TASK_ID = "resp_evidence_review_v1_20261103"
POLICY = {
    "initial_lookback_hours": 6,
    "max_queries": 3,
    "max_rows_per_query": 10,
    "max_total_rows": 30,
    "max_variables_per_query": 3,
    "row_selection": "endpoints",
    "variables": ["fio2", "pco2", "pf_ratio", "ph", "po2", "resp_rate", "spo2"],
}


def row(prefix, index, variable, value, unit, clock, *, provenance="observed",
        tier="none", arterial=False, source="vitals", delay_min=5):
    hour, minute = clock
    time = f"2030-01-02T{hour:02d}:{minute:02d}:00"
    total = hour * 60 + minute + delay_min
    availability = f"2030-01-02T{total // 60:02d}:{total % 60:02d}:00"
    return {
        "evidence_id": f"syn-{prefix}-{index:02d}",
        "variable": variable,
        "value": value,
        "unit": unit,
        "time": time,
        "availability_time": availability,
        "validity": "valid",
        "provenance": provenance,
        "specimen_tier": tier,
        "arterial_confirmed": arterial,
        "source": source,
    }


def base_rows(prefix):
    return [
        row(prefix, 1, "resp_rate", 18, "breaths/min", (1, 0)),
        row(prefix, 2, "resp_rate", 20, "breaths/min", (5, 0)),
        row(prefix, 3, "resp_rate", 22, "breaths/min", (9, 0)),
        row(prefix, 4, "spo2", 96, "%", (0, 30)),
        row(prefix, 5, "spo2", 95, "%", (4, 30)),
        row(prefix, 6, "spo2", 93, "%", (8, 30)),
        row(prefix, 7, "spo2", 92, "%", (11, 30)),
        row(prefix, 8, "fio2", 0.4, "fraction", (0, 45)),
        row(prefix, 9, "fio2", 0.5, "fraction", (6, 45)),
        row(prefix, 10, "fio2", 0.6, "fraction", (11, 0)),
        row(prefix, 11, "pf_ratio", 240, "unitless", (1, 15),
            provenance="derived", source="derived_po2_fio2", delay_min=10),
        row(prefix, 12, "pf_ratio", 200, "unitless", (7, 15),
            provenance="derived", source="derived_po2_fio2", delay_min=10),
        row(prefix, 13, "pf_ratio", 150, "unitless", (11, 15),
            provenance="derived", source="derived_po2_fio2", delay_min=10),
    ]


def by_id(rows, *prefixes):
    wanted = tuple(prefixes)
    return [r for r in rows
            if any(r["evidence_id"].startswith(f"syn-{p}-") for p in wanted)]


def select(rows, ids):
    index = {r["evidence_id"]: r for r in rows}
    return [index[i] for i in ids]


def case(case_key, case_id, full, initial, expectations):
    return {
        "schema_version": "clear-ehr-case/1",
        "case_key": case_key,
        "case_id": case_id,
        "task_id": TASK_ID,
        "cutoff": CUTOFF,
        "landmark_hours": 12,
        "query_policy": POLICY,
        "full_evidence": full,
        "initial_evidence": initial,
        "synthetic": True,
        "provenance_note": (
            "Hand-built synthetic rows for package smoke tests. Not sampled "
            "from any patient record. Times are fictional and all values are "
            "non-clinical test constants."
        ),
        "release_expectations": expectations,
    }


def main():
    FIX.mkdir(parents=True, exist_ok=True)
    cases = {}

    full = base_rows("full")
    initial_full = select(full, [
        "syn-full-03", "syn-full-06", "syn-full-07", "syn-full-09",
        "syn-full-10", "syn-full-12", "syn-full-13",
    ])
    cases["case_answer.json"] = case(
        "syn-answer-01", "syn-case-answer-01", full, initial_full,
        {
            "oracle_status": "answer",
            "initial_status": "answer",
            "compiler_oracle": {"correct_completion": True,
                                "evidence_sufficient_completion": True},
            "compiler_initial": {"correct_completion": True,
                                 "evidence_sufficient_completion": False},
        },
    )

    sparse = base_rows("sparse")
    initial_sparse = select(sparse, ["syn-sparse-07", "syn-sparse-10"])
    cases["case_sparse_initial.json"] = case(
        "syn-sparse-01", "syn-case-sparse-01", sparse, initial_sparse,
        {
            "oracle_status": "answer",
            "initial_status": "partial_answer",
            "compiler_oracle": {"correct_completion": True,
                                "evidence_sufficient_completion": True},
            "compiler_initial": {"correct_completion": False,
                                 "evidence_sufficient_completion": False},
        },
    )

    conflict = base_rows("conflict")
    # Two spo2 rows at the same clock time; the later evidence_id is the
    # compiler's latest row because ties break on evidence_id.
    conflict.append(row("conflict", 14, "spo2", 94, "%", (11, 45)))
    conflict.append(row("conflict", 15, "spo2", 88, "%", (11, 45)))
    initial_conflict = select(conflict, [
        "syn-conflict-03", "syn-conflict-06", "syn-conflict-14",
        "syn-conflict-15", "syn-conflict-09", "syn-conflict-10",
        "syn-conflict-12", "syn-conflict-13",
    ])
    cases["case_conflict.json"] = case(
        "syn-conflict-01", "syn-case-conflict-01", conflict, initial_conflict,
        {
            "oracle_status": "partial_answer",
            "initial_status": "partial_answer",
            "compiler_oracle": {"correct_completion": True,
                                "evidence_sufficient_completion": True},
            "compiler_initial": {"correct_completion": True,
                                 "evidence_sufficient_completion": False},
        },
    )

    absent = [r for r in base_rows("absent") if r["variable"] != "fio2"]
    initial_absent = select(absent, [
        "syn-absent-03", "syn-absent-06", "syn-absent-07",
        "syn-absent-12", "syn-absent-13",
    ])
    absent_query = [{
        "query_index": 1,
        "variables": ["fio2"],
        "start_hours_ago": 12,
        "end_hours_ago": 0,
        "ok": True,
        "error": None,
        "n_matched": 0,
        "n_returned": 0,
        "n_new_rows": 0,
        "budget_truncated": False,
    }]
    cases["case_absent_required.json"] = case(
        "syn-absent-01", "syn-case-absent-01", absent, initial_absent,
        {
            "oracle_status": "partial_answer",
            "initial_status": "partial_answer",
            "query_log": absent_query,
            "compiler_oracle": {"correct_completion": True,
                                "evidence_sufficient_completion": True},
            "compiler_initial_without_query": {"correct_completion": False},
            "compiler_initial_with_query": {"correct_completion": True,
                                            "evidence_sufficient_completion": False},
        },
    )

    cases["case_no_evidence.json"] = case(
        "syn-empty-01", "syn-case-empty-01", [], [],
        {
            "oracle_status": "stop",
            "initial_status": "stop",
            "compiler_oracle": {"correct_completion": True,
                                "evidence_sufficient_completion": True},
            "compiler_initial": {"correct_completion": True,
                                 "evidence_sufficient_completion": True},
        },
    )

    for name, payload in cases.items():
        path = FIX / name
        if path.exists():
            raise SystemExit(f"refuse to overwrite {path}")
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8")
        print(f"wrote {path.relative_to(ROOT)} ({len(payload['full_evidence'])} full, "
              f"{len(payload['initial_evidence'])} initial)")


if __name__ == "__main__":
    main()