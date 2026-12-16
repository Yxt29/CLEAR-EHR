#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build the independent replication cohort (N=100, four key arms).

Frozen by QUERY_PREREG_REPLICATION_20261107_01.  Excludes every subject/stay/
sample used by r4 development, the static held-out, both query-development
cohorts, and the formal query cohort.  One landmark per subject.  Deterministic
stratum selection from the pre-declared seed.  Identifiers stay mode-0600 and
are never printed.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import secrets
import sys
from collections import Counter, defaultdict
from datetime import timedelta

import polars as pl

BASE = "/root/resp_evidence_agent_20261103_01/08_query_env_20261105_01"
PREREG = ("/root/resp_evidence_agent_20261103_01/09_query_prereg_20261107_01/"
          "QUERY_PREREG_REPLICATION_20261107_01.md")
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
TASK_ID = "resp_evidence_review_v1_20261103"
VERSION = "query_replication_v1_20261107_01"
OUT = os.path.join(BASE, VERSION)
SPLIT = "temporal_test"
SCAN_N = 1200
SELECT_SEED = "qrep_scan_20261107_01"
SALT_VERSION = VERSION
HOURS = (6, 12, 24)

STRATA = (
    ("recoverable_answer", 36, {6: 12, 12: 12, 24: 12},
     lambda meta: meta["gap_type"] == "recoverable_answer"),
    ("absent_partial", 36, {6: 12, 12: 12, 24: 12},
     lambda meta: meta["gap_type"] == "absent_partial"),
    ("initial_answer", 18, {6: 6, 12: 6, 24: 6},
     lambda meta: meta["gap_type"] == "initial_answer"),
)
RARE_QUOTA = 10
RARE_HOUR_TARGET = {6: 2, 12: 2, 24: 6}

sys.path.insert(0, BASE)
sys.path.insert(0, "/root/resp_evidence_agent_20261103_01/07_heldout_20261105")
from build_query_cases_v2_20261105_01 import (  # noqa: E402
    EVENT_COLUMNS, SAMPLE_COLUMNS, classify, initial_lookback,
    parse_dt, project_event_rows,
)
from build_heldout_cases_20261105 import (  # noqa: E402
    REQUIRED_VARS, RESPIRATORY_VARIABLES, build_conflict,
)


def stable(value):
    return hashlib.sha256(f"{SELECT_SEED}|{value}".encode()).hexdigest()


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


def reindex(rows, prefix="qr1"):
    for index, row in enumerate(rows, start=1):
        row["evidence_id"] = f"{prefix}-ev-{index:04d}"
    return rows


def select_stratum(pool, quota, hour_target):
    """Deterministic selection: exact hour cells first, then nearest hour."""
    if quota <= 0:
        return []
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
    if not os.path.exists(PREREG):
        raise SystemExit("prereg_missing")
    os.makedirs(OUT, exist_ok=False)
    cases_dir = os.path.join(OUT, "cases")
    os.makedirs(cases_dir)
    os.chmod(OUT, 0o700)
    os.chmod(cases_dir, 0o700)

    ex_subjects, ex_stays, ex_samples = read_exclusions()
    n_eligible, candidates = candidate_table(ex_subjects, ex_stays, ex_samples)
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
        reindex(full_rows, prefix="qr1")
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
            "subject_id": str(row["subject_id"]),
            "full_rows": full_rows,
            "initial_rows": initial_rows,
            "full_conflicts": full_conflicts,
            "meta": meta,
        })

    scan_counts = Counter(item["meta"]["gap_type"] for item in scanned)
    selected = []
    used_samples = set()
    used_subjects = set()
    achieved = {}

    for name, quota, hour_target, predicate in STRATA:
        pool = [item for item in scanned if predicate(item["meta"])]
        picked = select_stratum(pool, quota, hour_target)
        picked = [item for item in picked
                  if item["sample_id"] not in used_samples
                  and item["subject_id"] not in used_subjects]
        for item in picked:
            used_samples.add(item["sample_id"])
            used_subjects.add(item["subject_id"])
            item["stratum"] = name
        selected.extend(picked)
        achieved[name] = len(picked)

    rare_pool = [item for item in scanned
                 if item["meta"]["gap_type"] in ("empty_recoverable",
                                                  "empty_partial")
                 and item["sample_id"] not in used_samples
                 and item["subject_id"] not in used_subjects]
    rare = []

    # Priority 1: all available empty_recoverable, deterministic order.
    empty_rec = sorted(
        (item for item in rare_pool
         if item["meta"]["gap_type"] == "empty_recoverable"),
        key=lambda item: (stable(item["sample_id"]), item["sample_id"]))
    for item in empty_rec:
        if len(rare) >= RARE_QUOTA:
            break
        rare.append(item)
        used_samples.add(item["sample_id"])
        used_subjects.add(item["subject_id"])
    rare_hour_count = Counter(int(item["row"]["landmark_hours"]) for item in rare)
    remaining_target = {
        hour: max(0, RARE_HOUR_TARGET[hour] - rare_hour_count.get(hour, 0))
        for hour in HOURS
    }
    remaining_quota = RARE_QUOTA - len(rare)
    empty_partial = [item for item in rare_pool
                     if item["meta"]["gap_type"] == "empty_partial"
                     and item["sample_id"] not in used_samples
                     and item["subject_id"] not in used_subjects]
    fill = select_stratum(empty_partial, remaining_quota, remaining_target)
    for item in fill:
        if len(rare) >= RARE_QUOTA:
            break
        rare.append(item)
        used_samples.add(item["sample_id"])
        used_subjects.add(item["subject_id"])
    for item in rare:
        item["stratum"] = "rare_combined"
    selected.extend(rare)
    achieved["rare_combined"] = len(rare)
    if len(rare) != RARE_QUOTA:
        raise SystemExit(f"cohort_shortfall:rare_combined:{len(rare)}")

    if len(selected) != 100:
        raise SystemExit(f"cohort_shortfall:{len(selected)}")
    if len({item["sample_id"] for item in selected}) != 100:
        raise SystemExit("duplicate_sample_in_cohort")
    if len({item["subject_id"] for item in selected}) != 100:
        raise SystemExit("duplicate_subject_in_cohort")
    if {item["subject_id"] for item in selected} & ex_subjects:
        raise SystemExit("subject_overlap_with_prior_cohort")

    selected.sort(key=lambda item: (
        int(item["row"]["landmark_hours"]), stable(item["sample_id"])))

    salt = secrets.token_hex(16)
    with open(os.path.join(OUT, "surrogate_salt.json"), "w",
              encoding="utf-8") as stream:
        json.dump({"salt": salt, "version": SALT_VERSION}, stream, indent=2)
    os.chmod(os.path.join(OUT, "surrogate_salt.json"), 0o600)

    index_rows = []
    blinded_rows = []
    summary = Counter()
    by_hour_stratum = Counter()
    for index, item in enumerate(selected, start=1):
        row = item["row"]
        meta = item["meta"]
        case_key = f"qrep1-{index:03d}"
        case_id = "syn-qrep1-" + hashlib.sha256(
            f"{salt}|{item['sample_id']}".encode()).hexdigest()[:12]
        cutoff = parse_dt(row["cutoff"])
        landmark = int(row["landmark_hours"])
        lookback = initial_lookback(landmark)
        initial_start = cutoff - timedelta(hours=lookback)
        gap = {
            "gap_type": meta["gap_type"],
            "stratum": item["stratum"],
            "initial_empty": meta["initial_empty"],
            "initial_missing_required": [
                name for name in REQUIRED_VARS
                if name not in {r["variable"] for r in item["initial_rows"]}],
            "recoverable_required": meta["recoverable_required"],
            "absent_required_at_cutoff": meta["absent_required_at_cutoff"],
            "recoverable_history": any(
                parse_dt(r["time"]) < initial_start for r in item["full_rows"]),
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
            "initial_conflict_groups": len(build_conflict(item["initial_rows"])),
            "unresolved_full": meta["unresolved_full"],
        }
        payload = {
            "case_key": case_key,
            "case_id": case_id,
            "task_id": TASK_ID,
            "cutoff": cutoff.isoformat(),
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
            "formal_evaluation": True,
            "development_only": False,
            "programmatic_reference_labels": True,
            "clinical_signoff": False,
            "replication_cohort": True,
            "replication_of": "query_formal_v1_20261105_02",
            "cohort_role": "independent_replication",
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
        by_hour_stratum[f"{landmark}_{item['stratum']}"] += 1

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
        "n_eligible_subjects_before_cap": n_eligible,
        "n_candidates": len(candidates),
        "n_scanned_nonempty": len(scanned),
        "n_empty_full_ledger": n_empty_full,
        "scan_gap_counts": dict(sorted(scan_counts.items())),
        "stratum_quotas": {
            **{name: quota for name, quota, _, _ in STRATA},
            "rare_combined": RARE_QUOTA,
        },
        "stratum_achieved": achieved,
        "rare_composition": {
            "empty_recoverable": sum(
                1 for item in rare if item["meta"]["gap_type"] == "empty_recoverable"),
            "empty_partial": sum(
                1 for item in rare if item["meta"]["gap_type"] == "empty_partial"),
        },
        "counts": dict(summary),
        "counts_by_hour_stratum": dict(sorted(by_hour_stratum.items())),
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
        "cohort_role": "independent_replication",
        "replication_of": "query_formal_v1_20261105_02",
        "subject_disjoint_checks": {
            "unique_selected_subjects": len({item["subject_id"]
                                             for item in selected}),
            "overlap_with_prior_exclusions": 0,
        },
        "exclusions": {
            "subjects": len(ex_subjects),
            "stays": len(ex_stays),
            "samples": len(ex_samples),
            "formal_cohort_index": FORMAL_INDEX,
        },
        "prereg": PREREG,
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
    with open(os.path.join(
            OUT, "QUERY_REPLICATION_CASE_MANIFEST_20261107_01.txt"),
              "w", encoding="utf-8") as stream:
        stream.write("\n".join(manifest_rows) + "\n")
    os.chmod(os.path.join(
        OUT, "QUERY_REPLICATION_CASE_MANIFEST_20261107_01.txt"), 0o600)

    print(json.dumps(aggregate, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
