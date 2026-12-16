#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build a patient-disjoint held-out cohort from the frozen MIMIC landmark v4 files.

This builder is deliberately separate from the development builder.  It never
reads or edits the development cases and it never writes outside its own
version directory.  The source is the temporal-test split of the hardened
landmark dataset, with every development subject/stay/sample excluded.

What is emitted:

* one case JSON per selected sample, mode 0600, carrying synthetic case ids and
  positional evidence ids only;
* a sensitive index (raw stay/sample ids and the surrogate salt), mode 0600,
  which must never be packaged or sent anywhere;
* a blinded index and a SHA256 manifest that contain no raw identifiers.

The reference labels are programmatic and explicitly provisional.  A
single-author adjudication pass is required before any label is described as
author-adjudicated.  No clinical claim is made by this file.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import secrets
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta

import polars as pl

sys.path.insert(0, "/root/mimic_scripts")
from unit_policy import VALID_UNIT_QUALITIES

DATA_DIR = "/root/autodl-tmp/mimic_processed/landmark_v4_hardened_20260918_02"
DEV_ROOT = "/root/v4_real_dev_r4_20261014_01"
BASE = "/root/resp_evidence_agent_20261103_01/07_heldout_20261105"
TASK_ID = "resp_evidence_review_v1_20261103"
SPLIT = "temporal_test"
SEED = 20261105
CASE_VERSION = "heldout_v1_20261105_01"

REQUIRED_VARS = ("resp_rate", "spo2", "fio2", "pf_ratio")
ALLOWED_CLAIM_TYPES = (
    "observed_value", "derived_value", "change", "support_intensity",
    "conflict_statement", "uncertainty_statement", "summary_statement",
)

SAMPLE_COLUMNS = [
    "subject_id", "stay_id", "sample_id", "split", "landmark_hours", "cutoff",
    "valid_respiratory_count", "analysis_mask", "evidence_eligible_mask",
    "evidence_status", "metadata_time_conflict", "not_observed_at_cutoff",
    "uncertain_prior_ventilation", "prior_recorded_ventilation",
    "death_time_missing",
]
EVENT_COLUMNS = [
    "sample_id", "stay_id", "cutoff", "event_id", "source", "name", "charttime",
    "storetime", "availability_time", "availability_status", "value", "unit",
    "quality_flag", "unit_quality", "observed_mask", "valid_mask", "imputed_mask",
    "derived_mask", "po2_event_id", "fio2_event_id", "po2", "fio2",
    "component_gap_h", "component_tier",
]
DERIVED_COLUMNS = ["po2_event_id", "fio2_event_id", "po2", "fio2",
                   "component_gap_h", "component_tier"]
OPTIONAL_NONNULL = ("value", "unit_quality") + tuple(DERIVED_COLUMNS)
RESPIRATORY_VARIABLES = ("fio2", "pco2", "pf_ratio", "ph", "po2", "resp_rate", "spo2")
SPECIMEN_TIER = {"same_specimen_bg": "same_specimen", "chart_backward_4h": "chart_backward"}
DERIVED_GAP_HOURS = {"same_specimen_bg": 24.0, "chart_backward_4h": 4.0}
EVIDENCE_ROW_LIMIT = 400


def iso(value):
    return value if isinstance(value, str) else value.isoformat()


def stable_priority(sample_id):
    return hashlib.sha256(f"{SEED}|{sample_id}".encode()).hexdigest()


def surrogate_case_id(salt, subject_id, stay_id, sample_id):
    payload = "|".join((salt, str(subject_id), str(stay_id), sample_id))
    return "syn-held-" + hashlib.sha256(payload.encode()).hexdigest()[:12]


def read_dev_exclusions():
    """Read the development index for exclusions only.  Values are never printed."""
    stays, samples, subjects = set(), set(), set()
    path = os.path.join(DEV_ROOT, "case_index.tsv")
    with open(path, encoding="utf-8") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            stays.add(int(row["stay_id"]))
            samples.add(row["sample_id"])
    sample_frame = pl.read_parquet(
        os.path.join(DATA_DIR, "landmark_samples.parquet"),
        columns=["subject_id", "stay_id"],
    )
    subjects = set(sample_frame.filter(
        pl.col("stay_id").is_in(list(stays)))["subject_id"].to_list())
    return stays, samples, subjects


def select_candidates(samples, dev_stays, dev_samples, dev_subjects,
                      per_bucket_hour):
    eligible = samples.filter(
        (pl.col("split") == SPLIT)
        & pl.col("analysis_mask")
        & pl.col("evidence_eligible_mask")
        & (pl.col("evidence_status") == "evidence_present")
        & (pl.col("valid_respiratory_count") >= 1)
        & ~pl.col("stay_id").is_in(list(dev_stays))
        & ~pl.col("sample_id").is_in(list(dev_samples))
        & ~pl.col("subject_id").is_in(list(dev_subjects))
    )
    eligible = eligible.with_columns(
        pl.when(pl.col("valid_respiratory_count") <= 3).then(pl.lit("sparse"))
        .when(pl.col("valid_respiratory_count") < 16).then(pl.lit("medium"))
        .otherwise(pl.lit("rich")).alias("bucket")
    )
    priorities = {sid: stable_priority(sid) for sid in eligible["sample_id"].to_list()}
    eligible = eligible.with_columns(
        pl.col("sample_id").replace_strict(priorities, default=None).alias("priority")
    )
    rows = []
    for bucket in ("rich", "medium", "sparse"):
        for hour in (6, 12, 24):
            part = eligible.filter(
                (pl.col("bucket") == bucket)
                & (pl.col("landmark_hours") == hour)
            ).sort("priority").head(per_bucket_hour)
            rows.extend(part.iter_rows(named=True))
    return eligible, rows


def validate_rows(frame):
    """Batch equivalent of hardened_agent_adapter.load_hardened_window checks."""
    if frame.height == 0:
        return "empty_sample"
    required = [c for c in EVENT_COLUMNS if c not in OPTIONAL_NONNULL]
    if any(frame[c].null_count() for c in required):
        return "null_event_metadata"
    if frame["event_id"].n_unique() != frame.height:
        return "duplicate_event"
    for row in frame.iter_rows(named=True):
        if not (row["cutoff"] - timedelta(hours=24)
                <= row["charttime"] <= row["cutoff"]):
            return "event_time_violation"
        if row["storetime"] > row["cutoff"] or row["availability_time"] > row["cutoff"]:
            return "event_time_violation"
        if row["storetime"] != row["availability_time"]:
            return "availability_mismatch"
        if not row["event_id"] or not row["source"]:
            return "invalid_event_identity"
        if row["imputed_mask"] or row["observed_mask"] == row["derived_mask"]:
            return "invalid_masks"
        expected_avail = ("component_and_specimen_storetime_proxy"
                          if row["derived_mask"]
                          else "storetime_proxy_not_clinician_visibility")
        if row["availability_status"] != expected_avail:
            return "availability_mismatch"
        if row["derived_mask"]:
            if row["source"] != "derived_po2_fio2" or row["name"] != "pf_ratio":
                return "unsupported_derived_source"
            if row["component_tier"] not in DERIVED_GAP_HOURS:
                return "invalid_derived_row"
            if (row["component_gap_h"] is None
                    or row["po2_event_id"] == row["fio2_event_id"]
                    or row["availability_time"] < row["charttime"]):
                return "invalid_derived_row"
            if row["fio2"] is None or row["fio2"] == 0 or row["po2"] is None:
                return "invalid_derived_row"
            if row["component_tier"] == "chart_backward_4h":
                if not (0.0 <= row["component_gap_h"]
                        <= DERIVED_GAP_HOURS["chart_backward_4h"]):
                    return "invalid_derived_row"
            elif abs(row["component_gap_h"]) > DERIVED_GAP_HOURS["same_specimen_bg"]:
                return "invalid_derived_row"
        else:
            if row["source"] not in ("vitals", "labs") or row["name"] == "pf_ratio":
                return "unsupported_observation_source"
        if not row["valid_mask"]:
            if row["value"] is not None:
                return "rejected_value_present"
        else:
            if row["value"] is None:
                return "invalid_usable_value"
            try:
                finite = math.isfinite(float(row["value"]))
            except (TypeError, ValueError):
                finite = False
            if not finite:
                return "invalid_usable_value"
            if row["derived_mask"]:
                if row["value"] != row["po2"] / row["fio2"]:
                    return "derived_value_mismatch"
            elif row["unit_quality"] not in VALID_UNIT_QUALITIES:
                return "unit_mask_mismatch"
    return None


def project_rows(frame):
    """Pure projection matching agent_v4_real_case_adapter.project_evidence."""
    usable = frame.filter(
        pl.col("valid_mask") & pl.col("name").is_in(RESPIRATORY_VARIABLES))
    ordered = usable.sort(["charttime", "event_id"])
    if ordered.height > EVIDENCE_ROW_LIMIT:
        raise ValueError("evidence_row_limit_exceeded")
    items = []
    for index, row in enumerate(ordered.iter_rows(named=True)):
        if row["name"] not in RESPIRATORY_VARIABLES:
            raise ValueError("non_respiratory_row")
        if not row["valid_mask"]:
            raise ValueError("rejected_row_in_ledger")
        if not isinstance(row["unit"], str) or not row["unit"]:
            raise ValueError("missing_unit")
        derived = bool(row["derived_mask"])
        tier = SPECIMEN_TIER.get(row["component_tier"]) if derived else "none"
        if derived and tier is None:
            raise ValueError("unknown_specimen_tier")
        items.append({
            "evidence_id": f"syn-ev-{index:04d}",
            "variable": row["name"],
            "value": float(row["value"]),
            "unit": row["unit"],
            "time": iso(row["charttime"]),
            "availability_time": iso(row["availability_time"]),
            "source": row["source"],
            "provenance": "derived" if derived else "observed",
            "validity": "valid",
            "specimen_tier": tier,
            "arterial_confirmed": derived,
        })
    return items


def build_conflict(rows):
    by_var = defaultdict(list)
    for row in rows:
        by_var[row["variable"]].append(row)
    repeated = {name: group for name, group in by_var.items() if len(group) >= 2}
    if not repeated:
        return []
    variable = sorted(repeated, key=lambda name: (-len(repeated[name]), name))[0]
    ordered = sorted(repeated[variable], key=lambda row: (row["time"], row["evidence_id"]))
    members = ordered[-2:]
    if members[0]["evidence_id"] == members[1]["evidence_id"]:
        return []
    return [{
        "group_id": "ho-conf-01",
        "variable": variable,
        "evidence_ids": [members[0]["evidence_id"], members[1]["evidence_id"]],
        "values": [members[0]["value"], members[1]["value"]],
        "unresolved_by_recency": members[0]["time"] == members[1]["time"],
    }]


def expected_status(rows, conflicts):
    if not rows:
        return "stop", "no_available_evidence"
    missing = [name for name in REQUIRED_VARS
               if name not in {row["variable"] for row in rows}]
    unresolved = any(group["unresolved_by_recency"] for group in conflicts)
    if unresolved:
        return "partial_answer", "conflict_unresolved"
    if len(rows) < 4 or len(missing) >= 2:
        return "partial_answer", "sparse_or_incomplete"
    return "answer", "sufficient_available_evidence"


def stratum(rows, conflicts):
    if len(rows) <= 3 or not conflicts:
        return "S3"
    if len(rows) < 16 or any(group["unresolved_by_recency"] for group in conflicts):
        return "S2"
    return "S1"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=int, default=60)
    parser.add_argument("--per-bucket-hour", type=int, default=90)
    parser.add_argument("--version", default=CASE_VERSION)
    args = parser.parse_args()

    out_dir = os.path.join(BASE, args.version)
    case_dir = os.path.join(out_dir, "cases")
    os.makedirs(case_dir, exist_ok=True)

    dev_stays, dev_samples, dev_subjects = read_dev_exclusions()
    samples = pl.read_parquet(
        os.path.join(DATA_DIR, "landmark_samples.parquet"),
        columns=SAMPLE_COLUMNS,
    )
    eligible, candidates = select_candidates(
        samples, dev_stays, dev_samples, dev_subjects, args.per_bucket_hour)
    candidate_ids = [row["sample_id"] for row in candidates]
    print(json.dumps({
        "eligible_rows": eligible.height,
        "candidate_rows": len(candidates),
        "dev_subjects_excluded": len(dev_subjects),
        "dev_stays_excluded": len(dev_stays),
        "dev_samples_excluded": len(dev_samples),
        "bucket_counts": dict(Counter(row["bucket"] for row in candidates)),
        "hour_counts": dict(Counter(int(row["landmark_hours"]) for row in candidates)),
    }, ensure_ascii=False))

    events = pl.scan_parquet(os.path.join(DATA_DIR, "landmark_events.parquet"))
    frame = events.select(EVENT_COLUMNS).filter(
        pl.col("sample_id").is_in(candidate_ids)).collect()
    print(json.dumps({"candidate_event_rows": frame.height},
                     ensure_ascii=False))

    salt = secrets.token_hex(16)
    by_sample = {}
    for key, part in frame.partition_by("sample_id", as_dict=True).items():
        sid = key[0] if isinstance(key, tuple) else key
        by_sample[sid] = part

    records = []
    errors = Counter()
    seen_candidates = set()
    for candidate in sorted(candidates, key=lambda row: row["priority"]):
        sid = candidate["sample_id"]
        if sid in seen_candidates:
            continue
        seen_candidates.add(sid)
        part = by_sample.get(sid)
        if part is None:
            errors["sample_events_missing"] += 1
            continue
        code = validate_rows(part)
        if code:
            errors[code] += 1
            continue
        try:
            rows = project_rows(part)
        except ValueError as exc:
            errors[str(exc)] += 1
            continue
        conflicts = build_conflict(rows)
        status, reason = expected_status(rows, conflicts)
        layer = stratum(rows, conflicts)
        records.append({
            "candidate": candidate,
            "subject_id": int(candidate["subject_id"]),
            "stay_id": int(candidate["stay_id"]),
            "sample_id": sid,
            "landmark_hours": int(candidate["landmark_hours"]),
            "rows": rows,
            "conflicts": conflicts,
            "status": status,
            "reason": reason,
            "stratum": layer,
        })

    available = Counter((row["stratum"], row["status"]) for row in records)
    available_hours = Counter(row["landmark_hours"] for row in records)
    available_reasons = Counter(row["reason"] for row in records)
    print(json.dumps({
        "valid_candidate_records": len(records),
        "composition": {f"{k[0]}:{k[1]}": v for k, v in sorted(available.items())},
        "reason_counts": dict(sorted(available_reasons.items())),
        "record_hour_counts": dict(sorted(available_hours.items())),
    }, ensure_ascii=False))

    answer_target = round(args.cases * 0.4)
    s1_answer = round(answer_target * 0.83)
    s2_answer = answer_target - s1_answer
    partial_target = args.cases - answer_target
    s3_partial = round(args.cases * 0.2)
    s2_partial = round(args.cases * 0.33)
    s1_partial = partial_target - s3_partial - s2_partial
    targets = [
        ("S1", "answer", s1_answer),
        ("S2", "answer", s2_answer),
        ("S1", "partial_answer", s1_partial),
        ("S2", "partial_answer", s2_partial),
        ("S3", "partial_answer", s3_partial),
    ]
    target_counts = {(s, st): n for s, st, n in targets}
    print(json.dumps({"targets": {f"{s}:{st}": n for s, st, n in targets}},
                     ensure_ascii=False))

    selected = []
    used_subjects = set()
    used_stays = set()
    hour_counts = Counter()
    shortfalls = {}

    def take(records_pool, count):
        taken = 0
        pool = [row for row in records_pool
                if row["subject_id"] not in used_subjects
                and row["stay_id"] not in used_stays]
        pool.sort(key=lambda row: (
            hour_counts[row["landmark_hours"]],
            row["candidate"]["priority"],
        ))
        for row in pool:
            if taken >= count:
                break
            selected.append(row)
            used_subjects.add(row["subject_id"])
            used_stays.add(row["stay_id"])
            hour_counts[row["landmark_hours"]] += 1
            taken += 1
        return taken

    for layer, status, count in targets:
        if count <= 0:
            continue
        pool = [row for row in records
                if row["stratum"] == layer and row["status"] == status]
        got = take(pool, count)
        if got < count:
            shortfalls[f"{layer}:{status}"] = count - got

    if len(selected) < args.cases:
        pool = [row for row in records
                if row["stratum"] != "S3"
                and row["status"] == "answer"]
        got = take(pool, args.cases - len(selected))
        if got:
            shortfalls["fallback_answer"] = got
    if len(selected) < args.cases:
        pool = [row for row in records if row["status"] == "partial_answer"]
        got = take(pool, args.cases - len(selected))
        if got:
            shortfalls["fallback_partial"] = got
    if len(selected) < args.cases:
        raise SystemExit(
            f"selected {len(selected)}/{args.cases}; "
            f"targets={target_counts} shortfalls={shortfalls} "
            f"available={dict(available)} errors={dict(errors)}")

    selected.sort(key=lambda row: row["candidate"]["priority"])
    case_rows = []
    for number, record in enumerate(selected, 1):
        case_key = f"held-{number:03d}"
        candidate = record["candidate"]
        case_id = surrogate_case_id(
            salt, record["subject_id"], record["stay_id"], record["sample_id"])
        payload = {
            "case_key": case_key,
            "case_id": case_id,
            "task_id": TASK_ID,
            "cutoff": iso(candidate["cutoff"]),
            "landmark_hours": record["landmark_hours"],
            "evidence": record["rows"],
            "conflict_groups": record["conflicts"],
            "predictions": [],
            "expected_status_programmatic": record["status"],
            "expected_status_reason": record["reason"],
            "expected_status_is_provisional": True,
            "stratum": record["stratum"],
            "source": "mimic_temporal_test_landmark_v4_hardened",
            "source_split": SPLIT,
            "development_only": False,
            "clinical_signoff": False,
            "author_review_pending": True,
            "allowed_claim_types": list(ALLOWED_CLAIM_TYPES),
            "builder_version": "build_heldout_cases_20261105_v1",
            "cohort_exclusions": "development_subjects_stays_samples_removed",
        }
        path = os.path.join(case_dir, f"{case_key}.json")
        with open(path, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True)
        os.chmod(path, 0o600)
        case_rows.append({
            "case_key": case_key,
            "case_id": case_id,
            "subject_id": record["subject_id"],
            "stay_id": record["stay_id"],
            "sample_id": record["sample_id"],
            "cutoff": iso(candidate["cutoff"]),
            "landmark_hours": record["landmark_hours"],
            "stratum": record["stratum"],
            "n_evidence": len(record["rows"]),
            "n_conflict_groups": len(record["conflicts"]),
            "expected_status_programmatic": record["status"],
            "expected_status_reason": record["reason"],
        })

    case_rows.sort(key=lambda row: row["case_key"])
    sensitive_path = os.path.join(out_dir, "case_index_sensitive.tsv")
    with open(sensitive_path, "w", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, delimiter="\t", fieldnames=list(case_rows[0]))
        writer.writeheader()
        writer.writerows(case_rows)
    os.chmod(sensitive_path, 0o600)

    salt_path = os.path.join(out_dir, "surrogate_salt.json")
    with open(salt_path, "w", encoding="utf-8") as stream:
        json.dump({"salt": salt, "version": args.version,
                   "note": "never package or transmit"}, stream)
    os.chmod(salt_path, 0o600)

    blinded_path = os.path.join(out_dir, "case_index_blinded.tsv")
    with open(blinded_path, "w", encoding="utf-8") as stream:
        stream.write("case_key\tstratum\tn_evidence\tn_conflict_groups\t"
                     "conflict_unresolved\tlandmark_hours\texpected_status\n")
        for row in case_rows:
            stream.write("\t".join((
                row["case_key"],
                row["stratum"],
                str(row["n_evidence"]),
                str(row["n_conflict_groups"]),
                str(int(row["expected_status_reason"] == "conflict_unresolved")),
                str(row["landmark_hours"]),
                row["expected_status_programmatic"],
            )) + "\n")
    os.chmod(blinded_path, 0o644)

    hashes = {}
    for row in case_rows:
        path = os.path.join(case_dir, f"{row['case_key']}.json")
        with open(path, "rb") as stream:
            hashes[row["case_key"]] = hashlib.sha256(stream.read()).hexdigest()
    manifest_path = os.path.join(out_dir, "HELDOUT_CASE_MANIFEST_20261105_01.txt")
    with open(manifest_path, "w", encoding="utf-8") as stream:
        for key in sorted(hashes):
            stream.write(f"{hashes[key]}  cases/{key}.json\n")
    os.chmod(manifest_path, 0o644)

    summary = {
        "version": args.version,
        "task_id": TASK_ID,
        "source": "mimic_temporal_test_landmark_v4_hardened",
        "source_split": SPLIT,
        "n_cases": len(case_rows),
        "strata": dict(Counter(row["stratum"] for row in case_rows)),
        "expected_status": dict(Counter(
            row["expected_status_programmatic"] for row in case_rows)),
        "landmark_hours": dict(Counter(
            int(row["landmark_hours"]) for row in case_rows)),
        "n_evidence": {
            "min": min(row["n_evidence"] for row in case_rows),
            "max": max(row["n_evidence"] for row in case_rows),
            "mean": round(sum(row["n_evidence"] for row in case_rows)
                          / len(case_rows), 2),
        },
        "conflict_groups": dict(Counter(
            row["n_conflict_groups"] for row in case_rows)),
        "unresolved_conflicts": sum(
            1 for row in case_rows
            if row["expected_status_reason"] == "conflict_unresolved"),
        "excluded_development_subjects": len(dev_subjects),
        "excluded_development_stays": len(dev_stays),
        "excluded_development_samples": len(dev_samples),
        "eligible_rows": eligible.height,
        "candidate_rows": len(candidates),
        "candidate_event_rows": frame.height,
        "valid_candidate_records": len(records),
        "candidate_composition": {
            f"{key[0]}:{key[1]}": value
            for key, value in sorted(available.items())},
        "candidate_reasons": dict(sorted(available_reasons.items())),
        "selected_composition": {
            f"{key[0]}:{key[1]}": value
            for key, value in sorted(Counter(
                (row["stratum"], row["expected_status_programmatic"])
                for row in case_rows).items())},
        "selection_targets": {
            f"{layer}:{status}": count for layer, status, count in targets},
        "selection_shortfalls": shortfalls,
        "selection_errors": dict(errors),
        "label_status": "programmatic_provisional_pending_single_author_review",
        "clinical_signoff": False,
        "no_patient_identifiers_in_summary": True,
        "sensitive_files": ["case_index_sensitive.tsv", "surrogate_salt.json"],
        "packagable_files": ["case_index_blinded.tsv",
                             "HELDOUT_CASE_MANIFEST_20261105_01.txt", "cases/"],
    }
    summary_path = os.path.join(out_dir, "build_summary_20261105_01.json")
    with open(summary_path, "w", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2, sort_keys=True)
    os.chmod(summary_path, 0o644)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()