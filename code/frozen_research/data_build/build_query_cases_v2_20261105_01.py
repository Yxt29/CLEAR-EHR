#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build a gap-stratified development cohort for the active-query pilot.

Source pool: validation split, one landmark per subject, subjects/stays/samples
already used by the r4 development cases or the frozen 60-case held-out are
excluded.  A deterministic 400-subject scan is classified into gap types, then
30 cases are selected with pre-declared quotas and hour balancing.

This is a development cohort.  It is not a held-out test and cannot support
clinical claims.  Raw identifiers stay in mode-0600 files and are never printed.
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
DEV_INDEX = "/root/v4_real_dev_r4_20261014_01/case_index.tsv"
HELD_INDEX = ("/root/resp_evidence_agent_20261103_01/07_heldout_20261105/"
              "heldout_v1_20261105_01/case_index_sensitive.tsv")
DATA_DIR = "/root/autodl-tmp/mimic_processed/landmark_v4_hardened_20260918_02"
TASK_ID = "resp_evidence_review_v1_20261103"
VERSION = "query_dev_v2_20261105_01"
OUT = os.path.join(BASE, VERSION)
SCAN_N = 400
QUOTAS = {
    "recoverable_answer": 16,
    "absent_partial": 8,
    "empty_recoverable": 2,
    "initial_answer": 4,
}
FILL_ORDER = ("recoverable_answer", "absent_partial", "initial_answer",
              "empty_recoverable", "empty_partial", "unresolved_partial")
SEED = "qdev2_20261105_01"

sys.path.insert(0, "/root/resp_evidence_agent_20261103_01/07_heldout_20261105")
from build_heldout_cases_20261105 import (  # noqa: E402
    RESPIRATORY_VARIABLES, SPECIMEN_TIER, REQUIRED_VARS, build_conflict,
)

EVENT_COLUMNS = [
    "sample_id", "event_id", "source", "name", "charttime", "availability_time",
    "value", "unit", "observed_mask", "valid_mask", "derived_mask",
    "po2_event_id", "fio2_event_id", "po2", "fio2", "component_gap_h",
    "component_tier",
]
SAMPLE_COLUMNS = ["sample_id", "subject_id", "stay_id", "split",
                  "landmark_hours", "evidence_status", "cutoff"]


def parse_dt(value):
    return value if isinstance(value, datetime) else datetime.fromisoformat(str(value))


def iso(value):
    return value.isoformat() if isinstance(value, datetime) else str(value)


def stable(value):
    return hashlib.sha256(f"{SEED}|{value}".encode()).hexdigest()


def initial_lookback(landmark_hours):
    return min(6, max(3, int(landmark_hours) // 2))


def status_v2(rows):
    if not rows:
        return "stop", "no_available_evidence"
    missing = [name for name in REQUIRED_VARS
               if name not in {row["variable"] for row in rows}]
    unresolved = any(group["unresolved_by_recency"] for group in build_conflict(rows))
    if unresolved:
        return "partial_answer", "conflict_unresolved"
    if missing or len(rows) < 4:
        return "partial_answer", "sparse_or_incomplete"
    return "answer", "sufficient_available_evidence"


def read_exclusions():
    subjects, stays, samples = set(), set(), set()
    with open(DEV_INDEX, encoding="utf-8") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            stays.add(str(row["stay_id"]))
            samples.add(str(row["sample_id"]))
    with open(HELD_INDEX, encoding="utf-8") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            subjects.add(str(row["subject_id"]))
            stays.add(str(row["stay_id"]))
            samples.add(str(row["sample_id"]))
    return subjects, stays, samples


def candidate_table(ex_subjects, ex_stays, ex_samples):
    frame = pl.read_parquet(os.path.join(DATA_DIR, "landmark_samples.parquet"),
                            columns=SAMPLE_COLUMNS)
    frame = frame.filter(
        (pl.col("split") == "validation")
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
        group = sorted(by_subject[subject], key=lambda row: int(row["landmark_hours"]))
        target = (6, 12, 24)[int(stable(subject), 16) % 3]
        chosen = next((row for row in group
                       if int(row["landmark_hours"]) == target), group[0])
        picked.append(chosen)
    return picked


def project_event_rows(event_rows, cutoff, landmark_hours):
    start = cutoff - timedelta(hours=int(landmark_hours))
    rows = []
    for row in event_rows:
        if not bool(row["valid_mask"]):
            continue
        if row["name"] not in RESPIRATORY_VARIABLES:
            continue
        derived = bool(row["derived_mask"])
        tier = SPECIMEN_TIER.get(row["component_tier"]) if derived else "none"
        if derived and tier is None:
            continue
        charttime = parse_dt(row["charttime"])
        availability = parse_dt(row["availability_time"])
        if charttime < start or charttime > cutoff:
            continue
        if availability > cutoff:
            continue
        rows.append({
            "variable": row["name"],
            "value": float(row["value"]),
            "unit": row["unit"],
            "time": iso(charttime),
            "availability_time": iso(availability),
            "source": row["source"],
            "provenance": "derived" if derived else "observed",
            "specimen_tier": tier,
            "arterial_confirmed": derived,
            "validity": "valid",
            "_event_id": str(row["event_id"]),
        })
    rows.sort(key=lambda item: (item["time"], item["_event_id"]))
    for index, row in enumerate(rows):
        row["evidence_id"] = f"q2-ev-{index:04d}"
        row.pop("_event_id", None)
    return rows


def classify(full_rows, initial_rows, full_conflicts):
    initial_status, initial_reason = status_v2(initial_rows)
    oracle_status, oracle_reason = status_v2(full_rows)
    full_vars = {row["variable"] for row in full_rows}
    initial_vars = {row["variable"] for row in initial_rows}
    recoverable = [name for name in REQUIRED_VARS
                   if name not in initial_vars and name in full_vars]
    absent = [name for name in REQUIRED_VARS if name not in full_vars]
    unresolved = any(group["unresolved_by_recency"] for group in full_conflicts)
    if not initial_rows:
        gap_type = ("empty_recoverable" if oracle_status == "answer"
                    else "empty_partial")
    elif initial_status == "answer" and oracle_status == "answer":
        gap_type = "initial_answer"
    elif oracle_status == "answer":
        gap_type = "recoverable_answer"
    elif unresolved:
        gap_type = "unresolved_partial"
    else:
        gap_type = "absent_partial"
    return {
        "gap_type": gap_type,
        "initial_status": initial_status,
        "initial_reason": initial_reason,
        "oracle_status": oracle_status,
        "oracle_reason": oracle_reason,
        "recoverable_required": recoverable,
        "absent_required_at_cutoff": absent,
        "unresolved_full": unresolved,
        "n_initial": len(initial_rows),
        "n_full": len(full_rows),
        "initial_empty": not initial_rows,
    }


def select_cohort(scanned):
    selected = []
    used = set()
    for gap_type in FILL_ORDER:
        quota = QUOTAS.get(gap_type, 0)
        if gap_type not in QUOTAS:
            continue
        pool = [item for item in scanned if item["meta"]["gap_type"] == gap_type]
        by_hour = defaultdict(list)
        for item in sorted(pool, key=lambda item: stable(item["sample_id"])):
            by_hour[int(item["row"]["landmark_hours"])].append(item)
        order = []
        while any(by_hour.values()):
            for hour in (6, 12, 24):
                if by_hour[hour]:
                    order.append(by_hour[hour].pop(0))
        for item in order:
            if len([x for x in selected if x["meta"]["gap_type"] == gap_type]) >= quota:
                break
            if item["sample_id"] in used:
                continue
            selected.append(item)
            used.add(item["sample_id"])
    # Fill any shortfall from the remaining gap-rich cases, preserving balance.
    target = sum(QUOTAS.values())
    if len(selected) < target:
        leftovers = sorted(
            (item for item in scanned if item["sample_id"] not in used
             and item["meta"]["gap_type"] != "initial_answer"),
            key=lambda item: (stable(item["sample_id"]), item["sample_id"]))
        for item in leftovers:
            selected.append(item)
            used.add(item["sample_id"])
            if len(selected) >= target:
                break
    return selected[:target]


def main():
    if os.path.exists(OUT) and any(os.scandir(OUT)):
        raise SystemExit("output_directory_not_empty")
    os.makedirs(OUT, exist_ok=False)
    cases_dir = os.path.join(OUT, "cases")
    os.makedirs(cases_dir)
    os.chmod(OUT, 0o700)
    os.chmod(cases_dir, 0o700)

    ex_subjects, ex_stays, ex_samples = read_exclusions()
    candidates = candidate_table(ex_subjects, ex_stays, ex_samples)
    sample_ids = [str(row["sample_id"]) for row in candidates]
    events = pl.read_parquet(os.path.join(DATA_DIR, "landmark_events.parquet"),
                             columns=EVENT_COLUMNS).filter(
        pl.col("sample_id").is_in(sample_ids))
    by_sample = defaultdict(list)
    for row in events.iter_rows(named=True):
        by_sample[row["sample_id"]].append(row)

    scanned = []
    for row in candidates:
        cutoff = parse_dt(row["cutoff"])
        landmark = int(row["landmark_hours"])
        full_rows = project_event_rows(by_sample.get(row["sample_id"], []),
                                       cutoff, landmark)
        if not full_rows:
            continue
        lookback = initial_lookback(landmark)
        initial_start = cutoff - timedelta(hours=lookback)
        initial_rows = [dict(item) for item in full_rows
                        if parse_dt(item["time"]) >= initial_start]
        full_conflicts = build_conflict(full_rows)
        meta = classify(full_rows, initial_rows, full_conflicts)
        scanned.append({
            "row": row,
            "sample_id": str(row["sample_id"]),
            "full_rows": full_rows,
            "initial_rows": initial_rows,
            "full_conflicts": full_conflicts,
            "meta": meta,
        })

    scan_counts = Counter(item["meta"]["gap_type"] for item in scanned)
    selected = select_cohort(scanned)
    if len(selected) != sum(QUOTAS.values()):
        raise SystemExit(f"cohort_shortfall:{len(selected)}")

    salt = secrets.token_hex(16)
    with open(os.path.join(OUT, "surrogate_salt.json"), "w", encoding="utf-8") as stream:
        json.dump({"salt": salt, "version": VERSION}, stream, indent=2)
    os.chmod(os.path.join(OUT, "surrogate_salt.json"), 0o600)

    index_rows = []
    blinded_rows = []
    summary = Counter()
    summary_by_hour = Counter()
    for index, item in enumerate(selected, start=1):
        row = item["row"]
        case_key = f"qdev2-{index:03d}"
        case_id = "syn-qdev2-" + hashlib.sha256(
            f"{salt}|{item['sample_id']}".encode()).hexdigest()[:12]
        cutoff = parse_dt(row["cutoff"])
        landmark = int(row["landmark_hours"])
        lookback = initial_lookback(landmark)
        initial_start = cutoff - timedelta(hours=lookback)
        meta = item["meta"]
        gap = {
            "gap_type": meta["gap_type"],
            "initial_empty": meta["initial_empty"],
            "initial_missing_required": [name for name in REQUIRED_VARS
                                         if name not in
                                         {r["variable"] for r in item["initial_rows"]}],
            "recoverable_required": meta["recoverable_required"],
            "absent_required_at_cutoff": meta["absent_required_at_cutoff"],
            "recoverable_history": any(
                parse_dt(r["time"]) < initial_start for r in item["full_rows"]),
            "n_initial": meta["n_initial"],
            "n_full": meta["n_full"],
            "initial_lookback_hours": lookback,
            "window_start": iso(cutoff - timedelta(hours=landmark)),
            "initial_start": iso(initial_start),
            "oracle_status": meta["oracle_status"],
            "oracle_reason": meta["oracle_reason"],
            "initial_status": meta["initial_status"],
            "initial_reason": meta["initial_reason"],
            "oracle_conflict_groups": len(item["full_conflicts"]),
            "initial_conflict_groups": len(build_conflict(item["initial_rows"])),
            "unresolved_full": meta["unresolved_full"],
        }
        payload = {
            "case_key": case_key,
            "case_id": case_id,
            "task_id": TASK_ID,
            "cutoff": iso(cutoff),
            "landmark_hours": landmark,
            "initial_evidence": item["initial_rows"],
            "full_evidence": item["full_rows"],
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
            "development_only": True,
            "programmatic_reference_labels": True,
            "clinical_signoff": False,
        }
        path = os.path.join(cases_dir, f"{case_key}.json")
        with open(path, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True)
        os.chmod(path, 0o600)
        index_rows.append({
            "case_key": case_key,
            "case_id": case_id,
            "subject_id": row["subject_id"],
            "stay_id": row["stay_id"],
            "sample_id": item["sample_id"],
            "cutoff": iso(cutoff),
            "landmark_hours": landmark,
            "gap_type": meta["gap_type"],
            "initial_n": meta["n_initial"],
            "full_n": meta["n_full"],
        })
        blinded_rows.append({
            "case_key": case_key,
            "landmark_hours": landmark,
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
        summary[f"initial_{meta['initial_status']}"] += 1
        summary[f"oracle_{meta['oracle_status']}"] += 1
        summary["recoverable_required_cases"] += int(bool(meta["recoverable_required"]))
        summary["absent_required_cases"] += int(bool(meta["absent_required_at_cutoff"]))
        summary["initial_empty_cases"] += int(meta["initial_empty"])
        summary_by_hour[f"{landmark}_{meta['gap_type']}"] += 1

    index_fields = ["case_key", "case_id", "subject_id", "stay_id", "sample_id",
                    "cutoff", "landmark_hours", "gap_type", "initial_n", "full_n"]
    with open(os.path.join(OUT, "case_index_sensitive.tsv"), "w",
              encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, delimiter="\t", fieldnames=index_fields)
        writer.writeheader()
        writer.writerows(index_rows)
    os.chmod(os.path.join(OUT, "case_index_sensitive.tsv"), 0o600)

    blinded_fields = ["case_key", "landmark_hours", "gap_type", "initial_status",
                      "oracle_status", "initial_n", "full_n",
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
        "n_cases": len(selected),
        "scan_n": len(scanned),
        "scan_gap_counts": dict(scan_counts),
        "quotas": QUOTAS,
        "counts": dict(summary),
        "counts_by_hour_gap": dict(sorted(summary_by_hour.items())),
        "initial_lookback_by_landmark": {
            str(h): initial_lookback(h) for h in (6, 12, 24)
        },
        "budget": {"max_queries": 3, "max_rows_per_query": 10,
                   "max_total_rows": 30, "max_variables_per_query": 3,
                   "row_selection": "endpoints"},
        "label_definition": "status_v2_missing_any_required_partial",
        "development_only": True,
        "programmatic_reference_labels": True,
        "clinical_signoff": False,
    }
    with open(os.path.join(OUT, "build_summary.json"), "w", encoding="utf-8") as stream:
        json.dump(aggregate, stream, ensure_ascii=False, indent=2, sort_keys=True)
    os.chmod(os.path.join(OUT, "build_summary.json"), 0o600)

    manifest_rows = []
    for name in sorted(os.listdir(cases_dir)) + ["blinded_index.tsv", "build_summary.json"]:
        path = os.path.join(OUT, name) if name in ("blinded_index.tsv", "build_summary.json") \
            else os.path.join(cases_dir, name)
        with open(path, "rb") as stream:
            digest = hashlib.sha256(stream.read()).hexdigest()
        manifest_rows.append(f"{digest}  {os.path.relpath(path, BASE)}")
    with open(os.path.join(OUT, "QUERY_DEV2_CASE_MANIFEST_20261105_01.txt"), "w",
              encoding="utf-8") as stream:
        stream.write("\n".join(manifest_rows) + "\n")
    os.chmod(os.path.join(OUT, "QUERY_DEV2_CASE_MANIFEST_20261105_01.txt"), 0o600)

    print(json.dumps(aggregate, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()