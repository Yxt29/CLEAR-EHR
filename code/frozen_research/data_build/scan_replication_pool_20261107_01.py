#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Aggregate-only scan for an independent replication cohort.

Excludes every subject/stay/sample used by the r4 development cases, the frozen
60-case static held-out, both query-development cohorts, and the frozen formal
query cohort (query_formal_v1_20261105_02).  Writes counts only; never writes or
prints subject, stay or sample identifiers.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from datetime import timedelta

import polars as pl

BASE = "/root/resp_evidence_agent_20261103_01/08_query_env_20261105_01"
DEV_INDEX = "/root/v4_real_dev_r4_20261014_01/case_index.tsv"
HELDOUT_INDEX = ("/root/resp_evidence_agent_20261103_01/07_heldout_20261105/"
                 "heldout_v1_20261105_01/case_index_sensitive.tsv")
QUERY_DEV_INDEXES = [
    os.path.join(BASE, "query_dev_v1_20261105_01", "case_index_sensitive.tsv"),
    os.path.join(BASE, "query_dev_v2_20261105_01", "case_index_sensitive.tsv"),
]
FORMAL_INDEX = os.path.join(BASE, "query_formal_v1_20261105_02",
                            "case_index_sensitive.tsv")
DATA_DIR = "/root/autodl-tmp/mimic_processed/landmark_v4_hardened_20260918_02"
OUT = os.path.join(BASE, "REPLICATION_POOL_SCAN_20261107_01.json")
SPLIT = "temporal_test"
SEED = "qrep_scan_20261107_01"
SCAN_N = 1200
HOURS = (6, 12, 24)

sys.path.insert(0, BASE)
sys.path.insert(0, "/root/resp_evidence_agent_20261103_01/07_heldout_20261105")
from build_query_cases_v2_20261105_01 import (  # noqa: E402
    EVENT_COLUMNS, SAMPLE_COLUMNS, classify, initial_lookback,
    parse_dt, project_event_rows,
)
from build_heldout_cases_20261105 import REQUIRED_VARS, build_conflict  # noqa: E402


def stable(value):
    return hashlib.sha256(f"{SEED}|{value}".encode()).hexdigest()


def read_exclusions():
    subjects, stays, samples = set(), set(), set()
    with open(DEV_INDEX, encoding="utf-8") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            stays.add(str(row["stay_id"]))
            samples.add(str(row["sample_id"]))
    for path in [HELDOUT_INDEX] + QUERY_DEV_INDEXES + [FORMAL_INDEX]:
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


def main():
    if os.path.exists(OUT):
        raise SystemExit("output_exists")
    ex_subjects, ex_stays, ex_samples = read_exclusions()
    n_eligible, candidates = candidate_table(ex_subjects, ex_stays, ex_samples)
    sample_ids = [str(row["sample_id"]) for row in candidates]
    events = pl.read_parquet(os.path.join(DATA_DIR, "landmark_events.parquet"),
                             columns=EVENT_COLUMNS).filter(
        pl.col("sample_id").is_in(sample_ids))
    by_sample = defaultdict(list)
    for row in events.iter_rows(named=True):
        by_sample[row["sample_id"]].append(row)

    gap_counts = Counter()
    gap_by_hour = Counter()
    initial_status = Counter()
    oracle_status = Counter()
    missing_hist = Counter()
    recoverable_hist = Counter()
    n_scanned = 0
    n_empty_full = 0
    for row in candidates:
        cutoff = parse_dt(row["cutoff"])
        landmark = int(row["landmark_hours"])
        full_rows = project_event_rows(by_sample.get(row["sample_id"], []),
                                       cutoff, landmark)
        if not full_rows:
            n_empty_full += 1
            continue
        n_scanned += 1
        initial_start = cutoff - timedelta(hours=initial_lookback(landmark))
        initial_rows = [dict(item) for item in full_rows
                        if parse_dt(item["time"]) >= initial_start]
        full_conflicts = build_conflict(full_rows)
        meta = classify(full_rows, initial_rows, full_conflicts)
        gap = meta["gap_type"]
        if gap == "absent_partial" and not meta["absent_required_at_cutoff"]:
            gap = "sparse_partial"
        gap_counts[gap] += 1
        gap_by_hour[f"{landmark}:{gap}"] += 1
        initial_status[meta["initial_status"]] += 1
        oracle_status[meta["oracle_status"]] += 1
        missing_hist[str(len([name for name in REQUIRED_VARS
                              if name not in {r["variable"] for r in full_rows}]))] += 1
        recoverable_hist[str(len(meta["recoverable_required"]))] += 1

    payload = {
        "scan_version": "replication_pool_scan_20261107_01",
        "seed": SEED,
        "split": SPLIT,
        "scan_n": SCAN_N,
        "n_eligible_subjects_before_cap": n_eligible,
        "n_candidates": len(candidates),
        "n_scanned_nonempty": n_scanned,
        "n_empty_full_ledger": n_empty_full,
        "gap_counts": dict(sorted(gap_counts.items())),
        "gap_by_landmark_hour": dict(sorted(gap_by_hour.items())),
        "initial_status": dict(sorted(initial_status.items())),
        "oracle_status": dict(sorted(oracle_status.items())),
        "n_missing_required_at_cutoff_hist": dict(sorted(missing_hist.items())),
        "n_recoverable_required_hist": dict(sorted(recoverable_hist.items())),
        "exclusions": {
            "subjects": len(ex_subjects),
            "stays": len(ex_stays),
            "samples": len(ex_samples),
            "formal_cohort_index": FORMAL_INDEX,
        },
        "boundary": (
            "Absent-at-cutoff means no eligible row in the hardened bitemporal "
            "ledger. The hardened event table is already filtered to "
            "availability_time <= cutoff, so raw-record absence and late-arriving "
            "evidence cannot be distinguished here. Post-cutoff-only is not counted."
        ),
        "development_only": True,
        "clinical_signoff": False,
    }
    with open(OUT, "w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True)
    os.chmod(OUT, 0o600)
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
