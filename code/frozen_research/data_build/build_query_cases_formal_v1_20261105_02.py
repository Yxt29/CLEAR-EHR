#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build the formal patient-disjoint active-query cohort (N=100).

Source: temporal-test subjects in the hardened landmark table, excluding every
subject/stay/sample used by r4 development, the frozen static held-out, and the
two query-development cohorts.  One landmark per subject.  Selection is
deterministic from a frozen seed with pre-declared strata and landmark-hour
quotas.

This is the formal evaluation cohort.  It is not used for development, prompt
tuning, or gate tuning.  Labels are programmatic reference labels; there is no
clinical signoff.  Identifiers stay in mode-0600 files and are never printed.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import secrets
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta

import polars as pl

BASE = "/root/resp_evidence_agent_20261103_01/08_query_env_20261105_01"
PREREG = "/root/resp_evidence_agent_20261103_01/09_query_prereg_20261105_02"
DEV_INDEX = "/root/v4_real_dev_r4_20261014_01/case_index.tsv"
HELD_INDEX = ("/root/resp_evidence_agent_20261103_01/07_heldout_20261105/"
              "heldout_v1_20261105_01/case_index_sensitive.tsv")
QUERY_DEV_INDEXES = [
    os.path.join(BASE, "query_dev_v1_20261105_01", "case_index_sensitive.tsv"),
    os.path.join(BASE, "query_dev_v2_20261105_01", "case_index_sensitive.tsv"),
]
DATA_DIR = "/root/autodl-tmp/mimic_processed/landmark_v4_hardened_20260918_02"
TASK_ID = "resp_evidence_review_v1_20261103"
VERSION = "query_formal_v1_20261105_02"
OUT = os.path.join(BASE, VERSION)
SPLIT = "temporal_test"
SCAN_N = 1200
SELECT_SEED = "qformal_scan_20261105_01"
SALT_VERSION = VERSION
HOURS = (6, 12, 24)

# (name, quota, per-hour target, gap-type predicate)
STRATA = (
    ("recoverable_answer", 36, {6: 12, 12: 12, 24: 12},
     lambda meta: meta["gap_type"] == "recoverable_answer"),
    ("absent_partial", 36, {6: 12, 12: 12, 24: 12},
     lambda meta: meta["gap_type"] == "absent_partial"),
    ("empty_recoverable", 6, {6: 1, 12: 1, 24: 4},
     lambda meta: meta["gap_type"] == "empty_recoverable"),
    ("empty_partial", 4, {6: 1, 12: 1, 24: 2},
     lambda meta: meta["gap_type"] == "empty_partial"),
    ("initial_answer", 18, {6: 6, 12: 6, 24: 6},
     lambda meta: meta["gap_type"] == "initial_answer"),
)

sys.path.insert(0, BASE)
sys.path.insert(0, "/root/resp_evidence_agent_20261103_01/07_heldout_20261105")
from build_query_cases_v2_20261105_01 import (  # noqa: E402
    EVENT_COLUMNS, SAMPLE_COLUMNS, classify, initial_lookback,
    parse_dt, project_event_rows, status_v2,
)
from build_heldout_cases_20261105 import (  # noqa: E402
    REQUIRED_VARS, RESPIRATORY_VARIABLES, SPECIMEN_TIER, build_conflict,
)


def stable(value):
    return hashlib.sha256(f"{SELECT_SEED}|{value}".encode()).hexdigest()


def read_exclusions():
    subjects, stays, samples = set(), set(), set()
    with open(DEV_INDEX, encoding="utf-8") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            stays.add(str(row["stay_id"]))
            samples.add(str(row["sample_id"]))
    for path in [HELD_INDEX] + QUERY_DEV_INDEXES:
        with open(path, encoding="utf-8") as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                if row.get("subject_id"):
                    subjects.add(str(row["subject_id"]))
                stays.add(str(row["stay_id"]))
                samples.add(str(row["sample_id"]))
    return subjects, stays, samples


def candidate_table(ex_subjects, ex_stays, ex_samples):
    frame = pl.read_parquet(os.path.join(DATA_DIR, "landmark_samples.parquet"),
                            columns=SAMPLE_COLUMNS)
    frame = frame.filter(
        (pl.col("split") == SPLIT)
        & (pl.col("evidence_status") == "evidence_present")
        & (~pl.col("subject_id").cast(pl.Utf8).is_in(list(ex_subjects)))
        & (~pl.col("stay_id").cast(pl.Utf8).is_in(list(ex_stays)))
        & (~pl.col("sample_id").cast(pl.Utf8).is_in(list(ex_samples)))
    )
    by_subject = defaultdict(list)
    for row in frame.iter_rows(named=True):
        by_subject[str(row["subject_id"])].append(row)
    subjects = sorted(by_subject, key=stable)[:SCAN_N]
    picked = []
    for subject in subjects:
        group = sorted(by_subject[subject],
                       key=lambda row: int(row["landmark_hours"]))
        target = HOURS[int(stable(subject), 16) % len(HOURS)]
        chosen = next((row for row in group
                       if int(row["landmark_hours"]) == target), group[0])
        picked.append(chosen)
    return len(by_subject), picked


def reindex(rows, prefix="qf"):
    for index, row in enumerate(rows, start=1):
        row["evidence_id"] = f"{prefix}-ev-{index:04d}"
    return rows


def select_stratum(pool, quota, hour_target):
    """Deterministic selection: exact hour cells first, then nearest hour."""
    by_hour = defaultdict(list)
    for item in sorted(pool, key=lambda item: stable(item["sample_id"])):
        by_hour[int(item["row"]["landmark_hours"])].append(item)
    chosen = []
    used = set()
    for hour in HOURS:
        target = int(hour_target.get(hour, 0))
        for item in by_hour[hour][:target]:
            chosen.append(item)
            used.add(item["sample_id"])
    # Fill short hour cells from the nearest hour first, then stable order.
    for hour in HOURS:
        need = int(hour_target.get(hour, 0)) - sum(
            1 for item in chosen
            if int(item["row"]["landmark_hours"]) == hour)
        if need <= 0:
            continue
        nearby = sorted(
            (item for other in HOURS for item in by_hour[other]
             if item["sample_id"] not in used),
            key=lambda item: (
                abs(int(item["row"]["landmark_hours"]) - hour),
                stable(item["sample_id"]), item["sample_id"]))
        for item in nearby[:need]:
            chosen.append(item)
            used.add(item["sample_id"])
    if len(chosen) < quota:
        leftovers = sorted(
            (item for hour in HOURS for item in by_hour[hour]
             if item["sample_id"] not in used),
            key=lambda item: (stable(item["sample_id"]), item["sample_id"]))
        for item in leftovers:
            if len(chosen) >= quota:
                break
            chosen.append(item)
            used.add(item["sample_id"])
    chosen.sort(key=lambda item: (
        int(item["row"]["landmark_hours"]), stable(item["sample_id"])))
    return chosen[:quota]


def main():
    if os.path.exists(OUT) and any(os.scandir(OUT)):
        raise SystemExit("output_directory_not_empty")
    os.makedirs(OUT, exist_ok=False)
    cases_dir = os.path.join(OUT, "cases")
    os.makedirs(cases_dir)
    os.chmod(OUT, 0o700)
    os.chmod(cases_dir, 0o700)

    ex_subjects, ex_stays, ex_samples = read_exclusions()
    n_eligible_subjects, candidates = candidate_table(
        ex_subjects, ex_stays, ex_samples)
    sample_ids = [str(row["sample_id"]) for row in candidates]
    events = pl.read_parquet(os.path.join(DATA_DIR, "landmark_events.parquet"),
                             columns=EVENT_COLUMNS).filter(
        pl.col("sample_id").is_in(sample_ids))
    by_sample = defaultdict(list)
    for row in events.iter_rows(named=True):
        by_sample[row["sample_id"]].append(row)

    scanned = []
    n_empty_full = 0
    for row in candidates:
        cutoff = parse_dt(row["cutoff"])
        landmark = int(row["landmark_hours"])
        full_rows = project_event_rows(by_sample.get(row["sample_id"], []),
                                       cutoff, landmark)
        if not full_rows:
            n_empty_full += 1
            continue
        reindex(full_rows, prefix="qf2")
        initial_start = cutoff - timedelta(hours=initial_lookback(landmark))
        initial_rows = [dict(item) for item in full_rows
                        if parse_dt(item["time"]) >= initial_start]
        full_conflicts = build_conflict(full_rows)
        meta = classify(full_rows, initial_rows, full_conflicts)
        if meta["gap_type"] == "absent_partial" \
                and not meta["absent_required_at_cutoff"]:
            meta["gap_type"] = "sparse_partial"
        scanned.append({
            "row": row,
            "sample_id": str(row["sample_id"]),
            "full_rows": full_rows,
            "initial_rows": initial_rows,
            "full_conflicts": full_conflicts,
            "meta": meta,
        })

    scan_counts = Counter(item["meta"]["gap_type"] for item in scanned)
    selected = []
    used_samples = set()
    achieved = {}
    for name, quota, hour_target, predicate in STRATA:
        pool = [item for item in scanned if predicate(item["meta"])]
        picked = select_stratum(pool, quota, hour_target)
        picked = [item for item in picked if item["sample_id"] not in used_samples]
        for item in picked:
            used_samples.add(item["sample_id"])
            item["stratum"] = name
        selected.extend(picked)
        achieved[name] = len(picked)

    if len(selected) < 100:
        raise SystemExit(f"cohort_shortfall:{len(selected)}")
    selected = selected[:100]

    salt = secrets.token_hex(16)
    with open(os.path.join(OUT, "surrogate_salt.json"), "w",
              encoding="utf-8") as stream:
        json.dump({"salt": salt, "version": SALT_VERSION}, stream, indent=2)
    os.chmod(os.path.join(OUT, "surrogate_salt.json"), 0o600)

    index_rows = []
    blinded_rows = []
    summary = Counter()
    by_hour_gap = Counter()
    for index, item in enumerate(selected, start=1):
        row = item["row"]
        meta = item["meta"]
        case_key = f"qform2-{index:03d}"
        case_id = "syn-qform2-" + hashlib.sha256(
            f"{salt}|{item['sample_id']}".encode()).hexdigest()[:12]
        cutoff = parse_dt(row["cutoff"])
        landmark = int(row["landmark_hours"])
        lookback = initial_lookback(landmark)
        initial_start = cutoff - timedelta(hours=lookback)
        full_rows = item["full_rows"]
        initial_rows = item["initial_rows"]
        gap = {
            "gap_type": meta["gap_type"],
            "stratum": item["stratum"],
            "initial_empty": meta["initial_empty"],
            "initial_missing_required": [
                name for name in REQUIRED_VARS
                if name not in {r["variable"] for r in initial_rows}],
            "recoverable_required": meta["recoverable_required"],
            "absent_required_at_cutoff": meta["absent_required_at_cutoff"],
            "recoverable_history": any(
                parse_dt(r["time"]) < initial_start for r in full_rows),
            "n_initial": meta["n_initial"],
            "n_full": meta["n_full"],
            "initial_lookback_hours": lookback,
            "window_start": (cutoff - timedelta(hours=landmark)).isoformat(),
            "initial_start": initial_start.isoformat(),
            "oracle_status": meta["oracle_status"],
            "oracle_reason": meta["oracle_reason"],
            "initial_status": meta["initial_status"],
            "initial_reason": meta["initial_reason"],
            "oracle_conflict_groups": len(item["full_conflicts"]),
            "initial_conflict_groups": len(build_conflict(initial_rows)),
            "unresolved_full": meta["unresolved_full"],
        }
        payload = {
            "case_key": case_key,
            "case_id": case_id,
            "task_id": TASK_ID,
            "cutoff": cutoff.isoformat(),
            "landmark_hours": landmark,
            "initial_evidence": initial_rows,
            "full_evidence": full_rows,
            "initial_status_programmatic": meta["initial_status"],
            "initial_status_reason": meta["initial_reason"],
            "oracle_status_programmatic": meta["oracle_status"],
            "oracle_status_reason": meta["oracle_reason"],
            "oracle_conflict_groups": item["full_conflicts"],
            "gap": gap,
            "query_policy": {
                "initial_lookback_hours": lookback,
                "max_queries": 3,
                "max_rows_per_query": 10,
                "max_total_rows": 30,
                "max_variables_per_query": 3,
                "row_selection": "endpoints",
                "variables": list(RESPIRATORY_VARIABLES),
            },
            "label_definition": "status_v2_missing_any_required_partial",
            "formal_evaluation": True,
            "development_only": False,
            "programmatic_reference_labels": True,
            "clinical_signoff": False,
        }
        path = os.path.join(cases_dir, f"{case_key}.json")
        with open(path, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2,
                      sort_keys=True)
        os.chmod(path, 0o600)
        index_rows.append({
            "case_key": case_key,
            "case_id": case_id,
            "subject_id": row["subject_id"],
            "stay_id": row["stay_id"],
            "sample_id": item["sample_id"],
            "cutoff": cutoff.isoformat(),
            "landmark_hours": landmark,
            "stratum": item["stratum"],
            "gap_type": meta["gap_type"],
            "initial_n": meta["n_initial"],
            "full_n": meta["n_full"],
        })
        blinded_rows.append({
            "case_key": case_key,
            "landmark_hours": landmark,
            "stratum": item["stratum"],
            "gap_type": meta["gap_type"],
            "initial_status": meta["initial_status"],
            "oracle_status": meta["oracle_status"],
            "initial_n": meta["n_initial"],
            "full_n": meta["n_full"],
            "n_recoverable_required": len(meta["recoverable_required"]),
            "n_absent_required": len(meta["absent_required_at_cutoff"]),
            "unresolved_full": meta["unresolved_full"],
        })
        summary["cases"] += 1
        summary[f"gap_{meta['gap_type']}"] += 1
        summary[f"stratum_{item['stratum']}"] += 1
        summary[f"oracle_{meta['oracle_status']}"] += 1
        summary[f"initial_{meta['initial_status']}"] += 1
        summary["recoverable_required_cases"] += int(
            bool(meta["recoverable_required"]))
        summary["absent_required_cases"] += int(
            bool(meta["absent_required_at_cutoff"]))
        summary["initial_empty_cases"] += int(meta["initial_empty"])
        by_hour_gap[f"{landmark}_{item['stratum']}"] += 1

    index_fields = ["case_key", "case_id", "subject_id", "stay_id", "sample_id",
                    "cutoff", "landmark_hours", "stratum", "gap_type",
                    "initial_n", "full_n"]
    with open(os.path.join(OUT, "case_index_sensitive.tsv"), "w",
              encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, delimiter="\t", fieldnames=index_fields)
        writer.writeheader()
        writer.writerows(index_rows)
    os.chmod(os.path.join(OUT, "case_index_sensitive.tsv"), 0o600)

    blinded_fields = ["case_key", "landmark_hours", "stratum", "gap_type",
                      "initial_status", "oracle_status", "initial_n", "full_n",
                      "n_recoverable_required", "n_absent_required",
                      "unresolved_full"]
    with open(os.path.join(OUT, "blinded_index.tsv"), "w",
              encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, delimiter="\t", fieldnames=blinded_fields)
        writer.writeheader()
        writer.writerows(blinded_rows)
    os.chmod(os.path.join(OUT, "blinded_index.tsv"), 0o600)

    aggregate = {
        "version": VERSION,
        "task_id": TASK_ID,
        "split": SPLIT,
        "seed": SELECT_SEED,
        "n_cases": len(selected),
        "n_eligible_subjects_before_cap": n_eligible_subjects,
        "n_candidates": len(candidates),
        "n_scanned_nonempty": len(scanned),
        "n_empty_full_ledger": n_empty_full,
        "scan_gap_counts": dict(scan_counts),
        "stratum_quotas": {name: quota for name, quota, _, _ in STRATA},
        "stratum_achieved": achieved,
        "counts": dict(summary),
        "counts_by_hour_stratum": dict(sorted(by_hour_gap.items())),
        "initial_lookback_by_landmark": {
            str(h): initial_lookback(h) for h in HOURS},
        "budget": {"max_queries": 3, "max_rows_per_query": 10,
                   "max_total_rows": 30, "max_variables_per_query": 3,
                   "row_selection": "endpoints"},
        "label_definition": "status_v2_missing_any_required_partial",
        "formal_evaluation": True,
        "development_only": False,
        "programmatic_reference_labels": True,
        "clinical_signoff": False,
        "exclusions": {
            "subjects": len(ex_subjects),
            "stays": len(ex_stays),
            "samples": len(ex_samples),
        },
    }
    with open(os.path.join(OUT, "build_summary.json"), "w",
              encoding="utf-8") as stream:
        json.dump(aggregate, stream, ensure_ascii=False, indent=2,
                  sort_keys=True)
    os.chmod(os.path.join(OUT, "build_summary.json"), 0o600)

    manifest_rows = []
    for name in sorted(os.listdir(cases_dir)) + ["blinded_index.tsv",
                                                 "build_summary.json"]:
        path = os.path.join(OUT, name) if name in (
            "blinded_index.tsv", "build_summary.json") else os.path.join(
            cases_dir, name)
        with open(path, "rb") as stream:
            digest = hashlib.sha256(stream.read()).hexdigest()
        manifest_rows.append(f"{digest}  {os.path.relpath(path, BASE)}")
    with open(os.path.join(OUT, "QUERY_FORMAL_CASE_MANIFEST_20261105_02.txt"),
              "w", encoding="utf-8") as stream:
        stream.write("\n".join(manifest_rows) + "\n")
    os.chmod(os.path.join(
        OUT, "QUERY_FORMAL_CASE_MANIFEST_20261105_02.txt"), 0o600)

    print(json.dumps(aggregate, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()