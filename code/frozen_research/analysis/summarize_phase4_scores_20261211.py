#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Phase 4 Qwen3-14B thinking probe: score summary (post-hoc diagnostic).

Pure-CPU, read-only summary built directly from the 200 stored Phase 4 records
and the frozen Formal cohort.  It adds the four requested items to the Phase 4
score table:

1. latest-state view completeness (oracle-ledger definition);
2. raw-core pass on parsed reporter drafts, with an evaluator-alignment check
   against the frozen Formal Q-agent raw-core baseline;
3. per-episode generation time and generated tokens (median/IQR/mean);
4. the R0-R4b evaluator-relaxation ladder for the 8 gate-accepted model
   reports and the 100 parsed drafts.

No model call is made.  No frozen experiment directory is written.  The only
files written are the two outputs under ``outputs/jbi_posthoc/``.

Label: post-hoc diagnostic; exploratory; not confirmatory.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

try:
    os.nice(10)
except OSError:
    pass

ROOT = Path("/root/resp_evidence_agent_20261103_01")
ENV_DIR = ROOT / "08_query_env_20261105_01"
RUN_DIR = (ROOT / "outputs" / "jbi_posthoc" / "qwen3_14b_thinking_formal"
           / "run_20261211_01")
OUT_DIR = ROOT / "outputs" / "jbi_posthoc"
FORMAL_CASES = ENV_DIR / "query_formal_v1_20261105_02" / "cases"
FROZEN_REPORTS = (ENV_DIR / "runs" / "query_formal_run_v1_20261105_01"
                  / "reports.jsonl")
RAW_BASELINE_JSON = (ENV_DIR / "runs" / "raw_content_reanalysis_20261112_01"
                     / "raw_content_reanalysis_20261112_01.json")
RAW_BASELINE_MD = (ENV_DIR / "runs" / "raw_content_reanalysis_20261112_01"
                   / "RAW_MODEL_CONTENT_REANALYSIS_20261112_01.md")
AUDIT_JSON = OUT_DIR / "evaluator_relaxation_audit.json"
EVALUATOR_FROZEN = ENV_DIR / "evaluate_query_20261105_02.py"
EVALUATOR_GUARD = ENV_DIR / "evaluate_query_20261109_01.py"
RUNNER = (ROOT / "scripts" / "jbi_posthoc"
          / "run_qwen3_14b_thinking_formal_phase4_20261211.py")
BACKEND = (ROOT / "scripts" / "jbi_posthoc"
           / "backend_qwen3_14b_thinking_phase4_20261211.py")
MD_OUT = OUT_DIR / "PHASE4_SCORE_SUMMARY.md"
JSON_OUT = OUT_DIR / "PHASE4_SCORE_SUMMARY.json"

VERSION = "PHASE4_SCORE_SUMMARY_20261211_01"

sys.path.insert(0, str(ROOT / "scripts" / "jbi_posthoc"))
sys.path.insert(0, str(ENV_DIR))

import run_evaluator_relaxation_audit as audit  # noqa: E402
import evaluate_query_20261105_02 as frozen_eval  # noqa: E402
import evaluate_query_20261109_01 as guarded_eval  # noqa: E402
from evaluate_query_20261105_02 import REQUIRED_VARS  # noqa: E402
from query_env_20261105_02 import QueryEnvironment  # noqa: E402

FINAL_FIELDS = (
    "status", "status_ok", "under_answer", "over_answer", "coverage_ok",
    "covered_available_required", "latest_ok", "latest_fail_vars",
    "state_citation_ok", "state_citation_fail_vars", "absence_ok",
    "false_absent_vars", "undeclared_absent_vars", "unjustified_absent_vars",
    "absence_justification", "stop_justified", "conflict_ok",
    "conflict_covered_count", "conflict_total", "change_ok", "correct_changes",
    "wrong_changes", "spurious_changes", "p7_ok", "core_completion",
    "correct_completion", "evidence_sufficient_completion", "available_required",
)
RAW_COMPONENTS = (
    "status_ok", "coverage_ok", "latest_ok", "state_citation_ok", "absence_ok",
    "conflict_ok", "change_ok", "correct_completion",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path):
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def load_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def parse_sentinel(path: Path) -> dict:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            out[key.strip()] = value.strip()
    return out


def tree_sha256(path: Path, pattern: str = "*.json"):
    digest = hashlib.sha256()
    count = 0
    for item in sorted(path.glob(pattern)):
        digest.update(item.name.encode())
        digest.update(b"\0")
        digest.update(sha256_file(item).encode())
        digest.update(b"\n")
        count += 1
    return digest.hexdigest(), count


def oracle_case(case: dict) -> dict:
    env = QueryEnvironment(case)
    full = env.oracle_case()
    full["oracle_status"] = env.oracle_status()[0]
    return full


def replay(case: dict, qlog: list):
    env = QueryEnvironment(case)
    for item in qlog:
        env.query(item.get("variables"), item.get("start_hours_ago"),
                  item.get("end_hours_ago"))
    return env, env.report_case()


def eval_equal(a: dict, b: dict) -> bool:
    b_clean = {key: value for key, value in b.items()
               if key != "evaluation_exception"}
    return a == b_clean


def completeness(case: dict, qlog: list) -> dict:
    """Oracle-ledger latest-state view completeness."""
    full = oracle_case(case)
    _, view = replay(case, qlog)
    visible_ids = {row["evidence_id"] for row in view["evidence"]}
    view_vars = {row["variable"] for row in view["evidence"]}
    by_var = defaultdict(list)
    for row in full["evidence"]:
        by_var[row["variable"]].append(row)
    available = [name for name in REQUIRED_VARS if by_var.get(name)]
    missing_vars = []
    latest_not_visible = []
    for name in available:
        latest = sorted(by_var[name], key=lambda row: (
            str(row.get("time")), str(row.get("evidence_id"))))[-1]
        if name not in view_vars:
            missing_vars.append(name)
        elif latest["evidence_id"] not in visible_ids:
            latest_not_visible.append(name)
    return {
        "complete": not missing_vars and not latest_not_visible,
        "missing_vars": sorted(missing_vars),
        "latest_not_visible": sorted(latest_not_visible),
        "visible_rows": len(view["evidence"]),
        "available_required": available,
    }


def raw_eval(case: dict, qlog: list, report, evaluator) -> dict:
    full = oracle_case(case)
    _, view = replay(case, qlog)
    return evaluator.evaluate_case(full, view, report, gate_results=None,
                                   query_log=qlog)


def distribution(values):
    values = sorted(float(value) for value in values)
    n = len(values)
    if n == 0:
        return {"n": 0}
    med = audit.quantile(values, 0.5)
    q1 = audit.quantile(values, 0.25)
    q3 = audit.quantile(values, 0.75)
    return {
        "n": n,
        "median": round(med, 3),
        "q1": round(q1, 3),
        "q3": round(q3, 3),
        "iqr": round(q3 - q1, 3),
        "mean": round(sum(values) / n, 3),
        "sd": round(statistics.stdev(values), 3) if n > 1 else None,
        "min": round(min(values), 3),
        "max": round(max(values), 3),
        "sum": round(sum(values), 3),
    }


def fmt_ci_count(k: int, n: int) -> str:
    ci = audit.wilson_ci(k, n)
    if k == 0:
        return f"{k}/{n} (0.0-{100.0 * ci['upper']:.1f}% exact upper)"
    return f"{k}/{n} ({100.0 * k / n:.1f}%; {audit.fmt_ci(ci)})"


def main() -> int:
    created = datetime.now(timezone.utc).isoformat(timespec="seconds")
    checks = {}

    # ------------------------------------------------------------------
    # Load cases, records, run provenance
    # ------------------------------------------------------------------
    cases = {}
    for path in sorted(FORMAL_CASES.glob("*.json")):
        case = read_json(path)
        cases[case["case_id"]] = case
    if len(cases) != 100:
        raise RuntimeError(f"expected 100 formal cases, got {len(cases)}")

    records = [read_json(path) for path in sorted((RUN_DIR / "records").glob("*.json"))]
    if len(records) != 200:
        raise RuntimeError(f"expected 200 records, got {len(records)}")
    by_arm = defaultdict(list)
    for record in records:
        by_arm[record["arm"]].append(record)
    if set(by_arm) != {"Q_agent_thinking", "Q_compiler_thinking"}:
        raise RuntimeError(f"unexpected arms: {sorted(by_arm)}")
    if any(len(rows) != 100 for rows in by_arm.values()):
        raise RuntimeError("each arm must have 100 records")
    agent_rows = by_arm["Q_agent_thinking"]
    compiler_rows = by_arm["Q_compiler_thinking"]
    agent_by_key = {row["case_key"]: row for row in agent_rows}
    compiler_by_key = {row["case_key"]: row for row in compiler_rows}
    if len(agent_by_key) != 100 or set(agent_by_key) != set(compiler_by_key):
        raise RuntimeError("case-key coverage mismatch between arms")

    sentinel = parse_sentinel(RUN_DIR / "PHASE4_SENTINEL.txt")
    manifest = read_json(RUN_DIR / "PHASE4_RUN_MANIFEST.json")
    run_meta = read_json(RUN_DIR / "run_meta.json")
    manifest_sha = sha256_file(RUN_DIR / "PHASE4_RUN_MANIFEST.json")

    checks["sentinel_status_ok"] = sentinel.get("status") == "ok"
    checks["manifest_status_ok"] = manifest.get("status") == "ok"
    checks["manifest_sha_matches_sentinel"] = (
        sentinel.get("manifest_sha256") == manifest_sha)
    checks["manifest_counts_ok"] = (
        manifest.get("cases") == 100 and manifest.get("records") == 200
        and manifest.get("model_calls") == 292)
    checks["sentinel_counts_ok"] = (
        sentinel.get("cases") == "100" and sentinel.get("records") == "200"
        and sentinel.get("model_calls") == "292")
    checks["run_meta_ok"] = (
        run_meta.get("model_id") == "Qwen/Qwen3-14B-AWQ"
        and run_meta.get("thinking_mode") is True
        and run_meta.get("mode") == "full"
        and run_meta.get("max_new_tokens") == 16384
        and run_meta.get("evaluator_version")
        == "evaluate_query_20261109_01_exception_guard")
    checks["runner_hash_matches_manifest"] = (
        sha256_file(RUNNER) == manifest.get("runner_sha256"))
    checks["backend_hash_matches_manifest"] = (
        sha256_file(BACKEND) == manifest.get("backend_sha256"))

    manifest_files = {item["path"]: item for item in manifest.get("files") or []}
    actual_files = {str(path.relative_to(RUN_DIR)): path
                    for path in (RUN_DIR / "records").glob("*.json")}
    checks["manifest_record_set_matches"] = set(manifest_files) == set(actual_files)
    record_hash_mismatches = []
    for rel, item in manifest_files.items():
        path = RUN_DIR / rel
        if not path.exists() or sha256_file(path) != item["sha256"]:
            record_hash_mismatches.append(rel)
    checks["all_record_hashes_match"] = not record_hash_mismatches
    records_tree_sha = hashlib.sha256()
    for rel in sorted(actual_files):
        records_tree_sha.update(f"{rel}\0{sha256_file(actual_files[rel])}\n".encode())
    records_tree_sha = records_tree_sha.hexdigest()

    case_keys_from_records = {row["case_key"] for row in records}
    checks["case_keys_100"] = (
        len(case_keys_from_records) == 100
        and set(run_meta.get("case_keys") or []) == case_keys_from_records)

    # ------------------------------------------------------------------
    # Table 5-style arm metrics from the stored final evaluations
    # ------------------------------------------------------------------
    def arm_metrics(rows):
        n = len(rows)
        evals = [row["evaluation"] for row in rows]
        counts = {}
        for field in (
                "core_completion", "correct_completion",
                "evidence_sufficient_completion", "status_ok", "coverage_ok",
                "latest_ok", "state_citation_ok", "absence_ok", "conflict_ok",
                "change_ok", "gates_abc_clean", "under_answer", "over_answer"):
            counts[field] = sum(1 for item in evals if item.get(field))
        cc = counts["correct_completion"]
        ci = audit.wilson_ci(cc, n)
        source = Counter(row["final_source"] for row in rows)
        source_cc = Counter()
        for row in rows:
            if row["evaluation"].get("correct_completion"):
                source_cc[row["final_source"]] += 1
        return {
            "n": n,
            "counts": counts,
            "primary_ci": ci,
            "primary_ci_3dp": f"{ci['lower']:.3f}-{ci['upper']:.3f}",
            "source": dict(source),
            "source_correct": dict(source_cc),
            "fallback_applied": sum(1 for row in rows if row["fallback_applied"]),
            "reporter_parse_failures": sum(
                1 for row in rows
                if row["arm"] == "Q_agent_thinking"
                and not row.get("model_parse_ok")),
            "triggered_gates": dict(Counter(
                "+".join(row.get("triggered_gates") or []) or "none"
                for row in rows)),
            "status": dict(Counter(row["evaluation"].get("status")
                                   for row in rows)),
            "mean_queries": round(sum(row["query"]["n_queries"]
                                      for row in rows) / n, 3),
            "mean_new_rows": round(sum(row["query"]["n_new_rows"]
                                       for row in rows) / n, 3),
            "mean_visible_rows": round(sum(row["query"]["final_visible_rows"]
                                           for row in rows) / n, 3),
            "final_gate_clean": sum(
                1 for item in evals if item.get("gates_abc_clean")),
        }

    agent_metrics = arm_metrics(agent_rows)
    compiler_metrics = arm_metrics(compiler_rows)

    checks["agent_final_gate_clean_100"] = (
        agent_metrics["counts"]["gates_abc_clean"] == 100
        and agent_metrics["final_gate_clean"] == 100
        and agent_metrics["counts"]["core_completion"]
        == agent_metrics["counts"]["correct_completion"])
    checks["compiler_final_gate_clean_100"] = (
        compiler_metrics["counts"]["gates_abc_clean"] == 100
        and compiler_metrics["final_gate_clean"] == 100
        and compiler_metrics["counts"]["core_completion"]
        == compiler_metrics["counts"]["correct_completion"])
    checks["source_partition_agent"] = (
        agent_metrics["source"].get("template", 0)
        + agent_metrics["source"].get("model", 0) == 100)
    checks["reporter_parse_all_100"] = (
        agent_metrics["reporter_parse_failures"] == 0)

    # Recompute the stored final evaluation for all 200 records.
    final_recompute_mismatches = []
    final_frozen_guard_diffs = []
    for row in records:
        case = cases[row["case_id"]]
        qlog = row["query"]["query_log"]
        guard_eval = raw_eval(case, qlog, row["final_obj"], guarded_eval)
        frozen = raw_eval(case, qlog, row["final_obj"], frozen_eval)
        stored = row["evaluation"]
        diffs = [field for field in FINAL_FIELDS
                 if stored.get(field) != guard_eval.get(field)]
        if diffs:
            final_recompute_mismatches.append(
                {"case_key": row["case_key"], "arm": row["arm"],
                 "fields": diffs})
        if not eval_equal(frozen, guard_eval):
            final_frozen_guard_diffs.append(
                {"case_key": row["case_key"], "arm": row["arm"]})
    checks["final_evaluation_recompute_200"] = not final_recompute_mismatches
    checks["final_frozen_guard_equal_200"] = not final_frozen_guard_diffs

    # qlog / view identity across arms
    qlog_equal = sum(1 for key in agent_by_key
                     if agent_by_key[key]["query"]["query_log"]
                     == compiler_by_key[key]["query"]["query_log"])
    checks["qlog_identical_across_arms_100"] = qlog_equal == 100

    # ------------------------------------------------------------------
    # Item 1: latest-state view completeness
    # ------------------------------------------------------------------
    completeness_rows = []
    for row in agent_rows:
        info = completeness(cases[row["case_id"]], row["query"]["query_log"])
        if info["visible_rows"] != row["query"]["final_visible_rows"]:
            raise RuntimeError(
                f"view replay length mismatch for {row['case_key']}")
        completeness_rows.append({
            "case_key": row["case_key"],
            "case_id": row["case_id"],
            "complete": info["complete"],
            "missing_vars": info["missing_vars"],
            "latest_not_visible": info["latest_not_visible"],
            "visible_rows": info["visible_rows"],
            "n_queries": row["query"]["n_queries"],
            "n_new_rows": row["query"]["n_new_rows"],
            "final_source": row["final_source"],
            "correct_completion": bool(
                row["evaluation"].get("correct_completion")),
            "triggered_gates": list(row.get("triggered_gates") or []),
        })
    n_complete = sum(1 for item in completeness_rows if item["complete"])
    incomplete = [item for item in completeness_rows if not item["complete"]]
    complete_keys = {item["case_key"] for item in completeness_rows
                     if item["complete"]}
    zero_query = [item for item in completeness_rows if item["n_queries"] == 0]
    zero_query_incomplete = [item for item in zero_query if not item["complete"]]

    # Frozen Formal Q-agent reference under the same definition.
    frozen_rows_all = [row for row in load_jsonl(FROZEN_REPORTS)
                       if row.get("arm") == "Q_agent"]
    frozen_completeness = []
    for row in frozen_rows_all:
        info = completeness(cases[row["case_id"]],
                            (row.get("query") or {}).get("query_log") or [])
        frozen_completeness.append({
            "case_key": row["case_key"],
            "complete": info["complete"],
            "missing_vars": info["missing_vars"],
            "latest_not_visible": info["latest_not_visible"],
        })
    frozen_complete_n = sum(1 for item in frozen_completeness
                            if item["complete"])
    frozen_complete_keys = {item["case_key"] for item in frozen_completeness
                            if item["complete"]}

    checks["view_completeness_count"] = n_complete == 91
    checks["view_incomplete_9"] = len(incomplete) == 9
    checks["view_zero_query_27"] = len(zero_query) == 27
    checks["view_zero_query_incomplete_7"] = len(zero_query_incomplete) == 7
    checks["frozen_view_completeness_96"] = frozen_complete_n == 96

    # Table-8-style partition.
    agent_cc_keys = {row["case_key"] for row in agent_rows
                     if row["evaluation"].get("correct_completion")}
    compiler_cc_keys = {row["case_key"] for row in compiler_rows
                        if row["evaluation"].get("correct_completion")}
    agent_complete_cc = complete_keys & agent_cc_keys
    agent_complete_fail = complete_keys - agent_cc_keys
    compiler_rescues = agent_complete_fail & compiler_cc_keys
    compiler_complete_cc = complete_keys & compiler_cc_keys
    compiler_complete_fail = complete_keys - compiler_cc_keys

    frozen_agent_cc_keys = {row["case_key"] for row in frozen_rows_all
                            if (row.get("evaluation") or {}).get(
                                "correct_completion")}
    frozen_compiler_rows = [row for row in load_jsonl(FROZEN_REPORTS)
                            if row.get("arm") == "Q_compiler"]
    frozen_compiler_cc_keys = {row["case_key"] for row in frozen_compiler_rows
                               if (row.get("evaluation") or {}).get(
                                   "correct_completion")}
    frozen_agent_complete_cc = frozen_complete_keys & frozen_agent_cc_keys
    frozen_agent_complete_fail = frozen_complete_keys - frozen_agent_cc_keys
    frozen_compiler_rescues = (frozen_agent_complete_fail
                               & frozen_compiler_cc_keys)
    frozen_compiler_complete_cc = frozen_complete_keys & frozen_compiler_cc_keys
    frozen_compiler_complete_fail = (frozen_complete_keys
                                     - frozen_compiler_cc_keys)

    checks["agent_cc_all_in_complete_views"] = agent_complete_cc == agent_cc_keys
    checks["table8_partition_sums"] = (
        len(agent_complete_cc) + len(agent_complete_fail) == n_complete)
    checks["compiler_zero_regressions_vs_agent"] = (
        not (agent_cc_keys - compiler_cc_keys))
    checks["frozen_table8_reproduced"] = (
        frozen_complete_n == 96 and len(frozen_agent_complete_cc) == 26
        and len(frozen_agent_complete_fail) == 70
        and len(frozen_compiler_rescues) == 65)

    # ------------------------------------------------------------------
    # Item 2: raw core on parsed drafts, evaluator alignment
    # ------------------------------------------------------------------
    def raw_block(rows):
        out = {
            "n": len(rows),
            "pass": 0,
            "pass_case_keys": [],
            "components": {key: 0 for key in RAW_COMPONENTS},
            "evaluation_exceptions": 0,
            "frozen_guard_diffs": 0,
        }
        for row in rows:
            case = cases[row["case_id"]]
            qlog = row["query"]["query_log"]
            report = row["model_obj"]
            frozen = raw_eval(case, qlog, report, frozen_eval)
            guard = raw_eval(case, qlog, report, guarded_eval)
            if not eval_equal(frozen, guard):
                out["frozen_guard_diffs"] += 1
            if "evaluation_exception" in guard:
                out["evaluation_exceptions"] += 1
            for key in RAW_COMPONENTS:
                out["components"][key] += int(bool(frozen.get(key)))
            if frozen.get("correct_completion"):
                out["pass"] += 1
                out["pass_case_keys"].append(row["case_key"])
        return out

    parsed_drafts = [row for row in agent_rows
                     if isinstance(row.get("model_obj"), dict)]
    accepted = [row for row in agent_rows if row["final_source"] == "model"
                and isinstance(row.get("model_obj"), dict)]
    rejected = [row for row in agent_rows if row["final_source"] != "model"
                and isinstance(row.get("model_obj"), dict)]
    if len(parsed_drafts) != 100 or len(accepted) != 8 or len(rejected) != 92:
        raise RuntimeError("unexpected draft/accepted/rejected partition")

    drafts_raw = raw_block(parsed_drafts)
    accepted_raw = raw_block(accepted)
    rejected_raw = raw_block(rejected)

    accepted_raw_pass = sum(
        1 for row in accepted
        if raw_eval(cases[row["case_id"]], row["query"]["query_log"],
                    row["model_obj"], frozen_eval)["correct_completion"])
    rejected_raw_pass = sum(
        1 for row in rejected
        if raw_eval(cases[row["case_id"]], row["query"]["query_log"],
                    row["model_obj"], frozen_eval)["correct_completion"])

    checks["raw_core_drafts_8"] = drafts_raw["pass"] == 8
    checks["raw_core_accepted_0"] = accepted_raw["pass"] == 0
    checks["raw_core_rejected_8"] = rejected_raw["pass"] == 8
    checks["raw_core_components_same_denominator"] = (
        drafts_raw["components"]["correct_completion"] == drafts_raw["pass"])
    raw_pass_keys = set(drafts_raw["pass_case_keys"])
    checks["raw_pass_all_gate_c"] = all(
        "C" in (agent_by_key[key].get("triggered_gates") or [])
        for key in raw_pass_keys)
    checks["raw_pass_all_template"] = all(
        agent_by_key[key]["final_source"] == "template" for key in raw_pass_keys)
    checks["raw_pass_all_final_cc"] = all(
        bool(agent_by_key[key]["evaluation"].get("correct_completion"))
        for key in raw_pass_keys)
    checks["raw_pass_none_esc"] = all(
        not agent_by_key[key]["evaluation"].get(
            "evidence_sufficient_completion")
        for key in raw_pass_keys)
    checks["accepted_final_equals_model"] = all(
        row["final_obj"] == row["model_obj"] for row in accepted)
    checks["raw_evaluator_equal_drafts"] = drafts_raw["frozen_guard_diffs"] == 0
    checks["raw_evaluator_exceptions_zero"] = (
        drafts_raw["evaluation_exceptions"] == 0)
    checks["raw_evaluator_equal_accepted"] = (
        accepted_raw["frozen_guard_diffs"] == 0)

    # Frozen Formal Q-agent raw-core baseline reproduction.
    frozen_drafts = [row for row in frozen_rows_all
                     if isinstance(row.get("model_obj"), dict)]
    if len(frozen_drafts) != 90:
        raise RuntimeError(f"expected 90 frozen Q_agent drafts, got {len(frozen_drafts)}")
    frozen_raw = {
        "n": len(frozen_drafts),
        "pass": 0,
        "components": {key: 0 for key in RAW_COMPONENTS},
        "frozen_guard_diffs": 0,
        "evaluation_exceptions": 0,
        "pass_case_keys": [],
    }
    for row in frozen_drafts:
        case = cases[row["case_id"]]
        qlog = (row.get("query") or {}).get("query_log") or []
        frozen = raw_eval(case, qlog, row["model_obj"], frozen_eval)
        guard = raw_eval(case, qlog, row["model_obj"], guarded_eval)
        if not eval_equal(frozen, guard):
            frozen_raw["frozen_guard_diffs"] += 1
        if "evaluation_exception" in guard:
            frozen_raw["evaluation_exceptions"] += 1
        for key in RAW_COMPONENTS:
            frozen_raw["components"][key] += int(bool(frozen.get(key)))
        if frozen.get("correct_completion"):
            frozen_raw["pass"] += 1
            frozen_raw["pass_case_keys"].append(row["case_key"])

    stored_baseline = read_json(RAW_BASELINE_JSON)
    stored_arm = stored_baseline["runs"]["formal_qwen3_14b"]["arms"]["Q_agent"]
    stored_components = stored_arm["raw_component_passes"]
    component_order = ("status_ok", "coverage_ok", "latest_ok",
                       "state_citation_ok", "absence_ok", "conflict_ok",
                       "change_ok")
    checks["frozen_raw_core_0_90"] = (
        frozen_raw["pass"] == 0 and frozen_raw["n"] == 90
        and stored_arm["raw_core"]["x"] == 0
        and stored_arm["raw_core"]["n"] == 90)
    checks["frozen_raw_components_match_stored"] = all(
        frozen_raw["components"][key] == stored_components[key]
        for key in component_order)
    checks["frozen_raw_evaluator_equal"] = (
        frozen_raw["frozen_guard_diffs"] == 0
        and frozen_raw["evaluation_exceptions"] == 0)

    raw_cross = {
        "accepted": {
            "n": len(accepted),
            "raw_pass": accepted_raw["pass"],
            "raw_fail": len(accepted) - accepted_raw["pass"],
        },
        "gate_rejected": {
            "n": len(rejected),
            "raw_pass": rejected_raw["pass"],
            "raw_fail": len(rejected) - rejected_raw["pass"],
        },
        "total": {
            "n": len(parsed_drafts),
            "raw_pass": drafts_raw["pass"],
            "raw_fail": len(parsed_drafts) - drafts_raw["pass"],
        },
    }

    # ------------------------------------------------------------------
    # Item 3: per-episode generation time and tokens
    # ------------------------------------------------------------------
    if any(not row.get("episode_generation") for row in agent_rows):
        raise RuntimeError("missing episode_generation on Q_agent record")
    seconds = [row["episode_generation"]["generation_seconds_total"]
               for row in agent_rows]
    tokens = [row["episode_generation"]["generated_tokens_total"]
              for row in agent_rows]
    prompt_tokens = [row["episode_generation"]["prompt_tokens_total"]
                     for row in agent_rows]
    calls = [row["episode_generation"]["n_model_calls"] for row in agent_rows]

    call_distribution = {str(k): sum(1 for value in calls if value == k)
                         for k in sorted(set(calls))}
    cap_episodes = [row for row in agent_rows
                    if row["episode_generation"]["output_cap_hits"] > 0]
    no_cap_episodes = [row for row in agent_rows
                       if row["episode_generation"]["output_cap_hits"] == 0]

    planner_cap_hits = 0
    reporter_cap_hits = 0
    planner_unclosed = 0
    reporter_unclosed = 0
    reporter_parse_ok = 0
    cap_call_parse_ok = 0
    cap_calls = 0
    for row in agent_rows:
        episode_calls = row["episode_generation"]["calls"]
        if len(episode_calls) != row["episode_generation"]["n_model_calls"]:
            raise RuntimeError(f"call count mismatch for {row['case_key']}")
        for index, call in enumerate(episode_calls):
            is_reporter = index == len(episode_calls) - 1
            if call.get("hit_output_cap"):
                if is_reporter:
                    reporter_cap_hits += 1
                else:
                    planner_cap_hits += 1
                    cap_calls += 1
                    cap_call_parse_ok += int(bool(call.get("parse_ok")))
            if not call.get("thinking_closed", True):
                if is_reporter:
                    reporter_unclosed += 1
                else:
                    planner_unclosed += 1
        if not episode_calls:
            raise RuntimeError(f"empty call list for {row['case_key']}")
        reporter_parse_ok += int(bool(episode_calls[-1].get("parse_ok")))

    planner_parse_failures = sum(
        int(row["planner"]["planner_parse_failures"]) for row in agent_rows)

    total_seconds = round(sum(seconds), 3)
    total_tokens = sum(tokens)
    total_prompt_tokens = sum(prompt_tokens)
    total_calls = sum(calls)
    elapsed = float(sentinel.get("elapsed_seconds", "nan"))
    episode_overhead = round(elapsed - total_seconds, 3)

    checks["model_calls_292"] = total_calls == 292 and total_calls == int(
        manifest.get("model_calls"))
    checks["cap_hits_13_planner_only"] = (
        planner_cap_hits == 13 and reporter_cap_hits == 0
        and len(cap_episodes) == 13)
    checks["reporter_thinking_closed_100"] = reporter_unclosed == 0
    checks["reporter_parse_ok_100"] = reporter_parse_ok == 100
    checks["planner_parse_failures_13"] = planner_parse_failures == 13
    checks["cap_calls_unparseable_13"] = cap_calls == 13 and cap_call_parse_ok == 0
    checks["episode_sum_matches_sentinel"] = abs(episode_overhead) <= 5.0
    checks["compiler_no_model_calls"] = all(
        not row.get("episode_generation") for row in compiler_rows)

    # ------------------------------------------------------------------
    # Item 4: R0-R4b ladder
    # ------------------------------------------------------------------
    def ladder_block(rows, selection, cohort_id, label):
        spec = {
            "id": cohort_id,
            "label": label,
            "selection": selection,
            "cases_label": "formal",
        }
        analyzed = [audit.analyze_report(spec, row, cases[row["case_id"]],
                                         "formal") for row in rows]
        summary = audit.summarize_records(spec, analyzed)
        return summary, analyzed

    accepted_ladder, accepted_analyzed = ladder_block(
        accepted, "accepted", "phase4_accepted_8",
        "Phase 4 / Qwen3-14B thinking / gate-accepted model reports")
    drafts_ladder, drafts_analyzed = ladder_block(
        parsed_drafts, "drafts", "phase4_drafts_100",
        "Phase 4 / Qwen3-14B thinking / parsed drafts before gating")
    rejected_ladder, _ = ladder_block(
        rejected, "drafts", "phase4_gate_rejected_92",
        "Phase 4 / Qwen3-14B thinking / gate-rejected parsed drafts")

    case_key_by_id = {row["case_id"]: row["case_key"] for row in agent_rows}
    accepted_r0_keys = {case_key_by_id[rec["case_id"]]
                        for rec in accepted_analyzed
                        if rec["flags"]["R0"]}
    drafts_r0_keys = {case_key_by_id[rec["case_id"]]
                      for rec in drafts_analyzed
                      if rec["flags"]["R0"]}
    checks["accepted_ladder_r0_zero"] = accepted_r0_keys == set()
    checks["drafts_r0_equals_raw_pass"] = drafts_r0_keys == raw_pass_keys
    checks["ladder_r1_r3_no_gain"] = all(
        drafts_ladder["ladder"][level]["n_pass"] == 8
        for level in ("R0", "R1", "R2", "R3"))
    checks["ladder_r4b_equals_r4a"] = all(
        drafts_ladder["ladder"][level]["n_pass"]
        == drafts_ladder["ladder"]["R4a"]["n_pass"]
        for level in ("R4a", "R4b"))
    checks["ladder_accepted_r4a_4"] = (
        accepted_ladder["ladder"]["R4a"]["n_pass"] == 4)

    # Recomputed frozen ladder reference.
    frozen_accepted = [row for row in frozen_rows_all
                       if row.get("final_source") == "model"
                       and isinstance(row.get("model_obj"), dict)]
    frozen_drafts_rows = [row for row in frozen_rows_all
                          if isinstance(row.get("model_obj"), dict)]
    frozen_accepted_ladder, _ = ladder_block(
        frozen_accepted, "accepted", "frozen_formal_accepted_71",
        "Frozen Formal / Qwen3-14B / gate-accepted")
    frozen_drafts_ladder, _ = ladder_block(
        frozen_drafts_rows, "drafts", "frozen_formal_drafts_90",
        "Frozen Formal / Qwen3-14B / parsed drafts")
    stored_audit = read_json(AUDIT_JSON)
    audit_cohorts = {cohort["id"]: cohort for cohort in stored_audit["cohorts"]}
    checks["frozen_ladder_accepted_matches_audit"] = (
        frozen_accepted_ladder["ladder"]["R0"]["n_pass"]
        == audit_cohorts["formal_accepted_14b"]["ladder"]["R0"]["n_pass"]
        and frozen_accepted_ladder["ladder"]["R4a"]["n_pass"]
        == audit_cohorts["formal_accepted_14b"]["ladder"]["R4a"]["n_pass"])
    checks["frozen_ladder_drafts_matches_audit"] = (
        frozen_drafts_ladder["ladder"]["R0"]["n_pass"]
        == audit_cohorts["formal_drafts_14b"]["ladder"]["R0"]["n_pass"]
        and frozen_drafts_ladder["ladder"]["R4a"]["n_pass"]
        == audit_cohorts["formal_drafts_14b"]["ladder"]["R4a"]["n_pass"])

    # ------------------------------------------------------------------
    # Frozen reference arm metrics and paired counts
    # ------------------------------------------------------------------
    def frozen_arm_metrics(arm):
        rows = [row for row in load_jsonl(FROZEN_REPORTS)
                if row.get("arm") == arm]
        n = len(rows)
        evals = [row.get("evaluation") or {} for row in rows]
        cc = sum(1 for item in evals if item.get("correct_completion"))
        return {
            "n": n,
            "cc": cc,
            "esc": sum(1 for item in evals
                       if item.get("evidence_sufficient_completion")),
            "core": sum(1 for item in evals if item.get("core_completion")),
            "gate_clean": sum(1 for item in evals
                              if item.get("gates_abc_clean")),
            "status_ok": sum(1 for item in evals if item.get("status_ok")),
            "coverage_ok": sum(1 for item in evals if item.get("coverage_ok")),
            "latest_ok": sum(1 for item in evals if item.get("latest_ok")),
            "state_citation_ok": sum(1 for item in evals
                                     if item.get("state_citation_ok")),
            "absence_ok": sum(1 for item in evals if item.get("absence_ok")),
            "conflict_ok": sum(1 for item in evals if item.get("conflict_ok")),
            "change_ok": sum(1 for item in evals if item.get("change_ok")),
            "fallback": sum(1 for row in rows if row.get("fallback_applied")),
            "source": dict(Counter(row.get("final_source") for row in rows)),
            "source_correct": dict(Counter(
                row.get("final_source") for row in rows
                if (row.get("evaluation") or {}).get("correct_completion"))),
            "parse_failures": (
                sum(1 for row in rows
                    if arm == "Q_agent" and not row.get("model_parse_ok"))
                if arm == "Q_agent" else 0),
            "mean_queries": round(
                sum(len((row.get("query") or {}).get("query_log") or [])
                    for row in rows) / n, 3),
            "mean_new_rows": round(
                sum((row.get("query") or {}).get("n_new_rows", 0)
                    for row in rows) / n, 3),
            "mean_visible_rows": round(
                sum((row.get("query") or {}).get("final_visible_rows", 0)
                    for row in rows) / n, 3),
        }

    frozen_agent_metrics = frozen_arm_metrics("Q_agent")
    frozen_compiler_metrics = frozen_arm_metrics("Q_compiler")

    def paired_counts(agent_set, other_set, universe):
        both = len(agent_set & other_set)
        agent_only = len(agent_set - other_set)
        other_only = len(other_set - agent_set)
        neither = len(universe - (agent_set | other_set))
        return {"both": both, "agent_only": agent_only,
                "other_only": other_only, "neither": neither}

    universe_keys = set(agent_by_key)
    frozen_paired_cc = paired_counts(agent_cc_keys, frozen_agent_cc_keys,
                                     universe_keys)
    agent_esc_keys = {row["case_key"] for row in agent_rows
                      if row["evaluation"].get("evidence_sufficient_completion")}
    frozen_agent_esc_keys = {row["case_key"] for row in frozen_rows_all
                             if (row.get("evaluation") or {}).get(
                                 "evidence_sufficient_completion")}
    frozen_paired_esc = paired_counts(agent_esc_keys, frozen_agent_esc_keys,
                                      universe_keys)
    phase4_paired_cc = paired_counts(agent_cc_keys, compiler_cc_keys,
                                     universe_keys)
    frozen_compiler_paired_cc = paired_counts(compiler_cc_keys,
                                               frozen_compiler_cc_keys,
                                               universe_keys)

    # ------------------------------------------------------------------
    # Assemble JSON
    # ------------------------------------------------------------------
    input_hashes = {
        "phase4_run_manifest_sha256": manifest_sha,
        "phase4_sentinel_sha256": sha256_file(RUN_DIR / "PHASE4_SENTINEL.txt"),
        "phase4_run_meta_sha256": sha256_file(RUN_DIR / "run_meta.json"),
        "phase4_records_tree_sha256": records_tree_sha,
        "formal_cases_tree_sha256": tree_sha256(FORMAL_CASES)[0],
        "formal_cases_count": tree_sha256(FORMAL_CASES)[1],
        "evaluator_frozen_sha256": sha256_file(EVALUATOR_FROZEN),
        "evaluator_guard_sha256": sha256_file(EVALUATOR_GUARD),
        "phase4_runner_sha256": sha256_file(RUNNER),
        "phase4_backend_sha256": sha256_file(BACKEND),
        "frozen_formal_reports_sha256": sha256_file(FROZEN_REPORTS),
        "frozen_raw_baseline_json_sha256": sha256_file(RAW_BASELINE_JSON),
        "frozen_raw_baseline_md_sha256": sha256_file(RAW_BASELINE_MD),
        "frozen_relaxation_audit_json_sha256": sha256_file(AUDIT_JSON),
        "script_sha256": sha256_file(Path(__file__)),
        "manifest_input_manifest_sha256": manifest.get("input_manifest_sha256"),
        "manifest_cohort_manifest_sha256": manifest.get(
            "cohort_manifest_sha256"),
        "manifest_model_manifest_sha256": manifest.get(
            "model_manifest_sha256"),
    }

    data = {
        "meta": {
            "version": VERSION,
            "created_utc": created,
            "label": "post-hoc diagnostic",
            "confirmatory": False,
            "exploratory": True,
            "no_model_calls": True,
            "run_id": "run_20261211_01",
            "run_dir": str(RUN_DIR),
            "cohort": "query_formal_v1_20261105_02",
            "cases": 100,
            "records": 200,
            "model_id": run_meta.get("model_id"),
            "thinking_mode": run_meta.get("thinking_mode"),
            "max_new_tokens": run_meta.get("max_new_tokens"),
            "evaluator_version": run_meta.get("evaluator_version"),
            "frozen_evaluator": "evaluate_query_20261105_02",
            "definition_sources": {
                "latest_state_view_complete": (
                    "all required variables present in the oracle eligible "
                    "ledger are visible in the replayed final view, and the "
                    "oracle latest row (time, evidence_id ordering) for each "
                    "available variable is visible"),
                "raw_core": (
                    "frozen evaluator with gate_results=None on the stored "
                    "model_obj; status + coverage + latest + state citation "
                    "+ absence; conflict/change remain in ESC"),
                "episode_generation": (
                    "per-case sum over planner calls plus the reporter call of "
                    "generated_tokens_total and generation_seconds_total from "
                    "the stored episode_generation block"),
                "ladder": (
                    "R0 frozen strict CC; R1 numeric/timestamp/tied-ID "
                    "tolerance; R2 explicit absence declarations; R3 "
                    "citation-ID waiver; R4a bare present-variable "
                    "latest-value floor with no fabricated absent numeric "
                    "state; R4b present-only floor"),
            },
        },
        "run_integrity": {
            "sentinel": sentinel,
            "manifest_sha256": manifest_sha,
            "manifest_status": manifest.get("status"),
            "finished_utc": manifest.get("finished_utc"),
            "elapsed_seconds": manifest.get("elapsed_seconds"),
            "model_calls": manifest.get("model_calls"),
            "records_verified": len(manifest_files),
            "record_hash_mismatches": record_hash_mismatches,
            "records_tree_sha256": records_tree_sha,
            "arms": {arm: len(rows) for arm, rows in sorted(by_arm.items())},
            "qlog_identical_across_arms": qlog_equal,
            "recompute": {
                "final_evaluations_recomputed": len(records),
                "final_recompute_mismatches": final_recompute_mismatches,
                "final_frozen_guard_diffs": final_frozen_guard_diffs,
            },
        },
        "arm_scores": {
            "Q_agent_thinking": agent_metrics,
            "Q_compiler_thinking": compiler_metrics,
            "frozen_reference": {
                "Q_agent": frozen_agent_metrics,
                "Q_compiler": frozen_compiler_metrics,
            },
        },
        "latest_state_view_complete": {
            "n_complete": n_complete,
            "denominator": 100,
            "ci_95": audit.fmt_ci(audit.wilson_ci(n_complete, 100)),
            "incomplete": incomplete,
            "zero_query_episodes": len(zero_query),
            "zero_query_incomplete": len(zero_query_incomplete),
            "frozen_formal_q_agent_reference": {
                "n_complete": frozen_complete_n,
                "denominator": 100,
                "ci_95": audit.fmt_ci(
                    audit.wilson_ci(frozen_complete_n, 100)),
                "incomplete": [item for item in frozen_completeness
                               if not item["complete"]],
            },
            "table8_partition": {
                "complete": n_complete,
                "agent_primary_correct": len(agent_cc_keys),
                "complete_and_primary_correct": len(agent_complete_cc),
                "complete_and_primary_fail": len(agent_complete_fail),
                "compiler_correct_on_complete_and_fail": len(compiler_rescues),
                "compiler_primary_correct": len(compiler_cc_keys),
                "compiler_complete_and_primary_correct": len(
                    compiler_complete_cc),
                "compiler_complete_and_primary_fail": len(
                    compiler_complete_fail),
                "agent_only_correct": len(agent_cc_keys - compiler_cc_keys),
                "compiler_only_correct": len(compiler_cc_keys - agent_cc_keys),
                "both_correct": len(agent_cc_keys & compiler_cc_keys),
                "neither_correct": len(universe_keys
                                       - (agent_cc_keys | compiler_cc_keys)),
                "compiler_rescue_cases": sorted(compiler_rescues),
                "frozen_reference": {
                    "complete": frozen_complete_n,
                    "agent_primary_correct": len(frozen_agent_cc_keys),
                    "complete_and_primary_correct": len(
                        frozen_agent_complete_cc),
                    "complete_and_primary_fail": len(
                        frozen_agent_complete_fail),
                    "compiler_correct_on_complete_and_fail": len(
                        frozen_compiler_rescues),
                    "compiler_primary_correct": len(
                        frozen_compiler_cc_keys),
                    "compiler_complete_and_primary_fail": len(
                        frozen_compiler_complete_fail),
                },
            },
        },
        "raw_core": {
            "parsed_drafts": drafts_raw,
            "gate_accepted_model_reports": accepted_raw,
            "gate_rejected_parsed_drafts": rejected_raw,
            "cross_tab": raw_cross,
            "frozen_formal_q_agent_reference": frozen_raw,
            "frozen_stored_baseline": {
                "created_utc": stored_baseline.get("created_utc"),
                "raw_core": stored_arm["raw_core"],
                "raw_component_passes": stored_components,
            },
            "evaluator_alignment": {
                "wrapper_delegates_to_frozen_function": (
                    guarded_eval._evaluate_case is frozen_eval.evaluate_case),
                "phase4_drafts": {
                    "n": drafts_raw["n"],
                    "identical": drafts_raw["n"]
                    - drafts_raw["frozen_guard_diffs"],
                    "exceptions": drafts_raw["evaluation_exceptions"],
                },
                "phase4_final_objects": {
                    "n": len(records),
                    "identical": len(records) - len(final_frozen_guard_diffs),
                    "exceptions": 0,
                },
                "frozen_formal_q_agent_drafts": {
                    "n": frozen_raw["n"],
                    "identical": frozen_raw["n"]
                    - frozen_raw["frozen_guard_diffs"],
                    "exceptions": frozen_raw["evaluation_exceptions"],
                },
                "frozen_baseline_reproduced": {
                    "raw_core": f"{frozen_raw['pass']}/{frozen_raw['n']}",
                    "components": frozen_raw["components"],
                },
            },
        },
        "episode_generation": {
            "arm": "Q_agent_thinking",
            "n": len(agent_rows),
            "seconds": distribution(seconds),
            "generated_tokens": distribution(tokens),
            "prompt_tokens": distribution(prompt_tokens),
            "n_model_calls": distribution(calls),
            "call_count_distribution": call_distribution,
            "total_model_calls": total_calls,
            "total_generated_tokens": total_tokens,
            "total_prompt_tokens": total_prompt_tokens,
            "total_generation_seconds": total_seconds,
            "sentinel_elapsed_seconds": elapsed,
            "sentinel_minus_generation_seconds": episode_overhead,
            "cap_hit_episodes": len(cap_episodes),
            "cap_hit_strata": {
                "cap_hit": {
                    "n": len(cap_episodes),
                    "seconds": distribution(
                        [row["episode_generation"]["generation_seconds_total"]
                         for row in cap_episodes]),
                    "generated_tokens": distribution(
                        [row["episode_generation"]["generated_tokens_total"]
                         for row in cap_episodes]),
                },
                "no_cap": {
                    "n": len(no_cap_episodes),
                    "seconds": distribution(
                        [row["episode_generation"]["generation_seconds_total"]
                         for row in no_cap_episodes]),
                    "generated_tokens": distribution(
                        [row["episode_generation"]["generated_tokens_total"]
                         for row in no_cap_episodes]),
                },
            },
            "planner_cap_hits": planner_cap_hits,
            "reporter_cap_hits": reporter_cap_hits,
            "planner_thinking_unclosed_calls": planner_unclosed,
            "reporter_thinking_unclosed_calls": reporter_unclosed,
            "planner_parse_failures": planner_parse_failures,
            "cap_calls_parse_ok": cap_call_parse_ok,
            "reporter_parse_ok": reporter_parse_ok,
            "compiler_arm": {
                "n": len(compiler_rows),
                "model_calls": 0,
                "episode_generation_present": sum(
                    1 for row in compiler_rows
                    if row.get("episode_generation")),
                "note": "deterministic same-view compiler; no model generation",
            },
        },
        "ladder": {
            "levels": {
                "R0": "frozen strict correct_completion",
                "R1": "R0 plus numeric/timestamp/tied-ID tolerance",
                "R2": "R1 plus explicit absence declarations (query-log "
                      "licensing dropped)",
                "R3": "R2 plus citation-ID waiver",
                "R4a": "bare present-variable latest-value floor; no "
                       "fabricated absent numeric state",
                "R4b": "present-only floor; absent-variable condition dropped",
            },
            "accepted_8": accepted_ladder,
            "accepted_8_per_case": [
                {
                    "case_key": case_key_by_id[rec["case_id"]],
                    "flags": {level: bool(rec["flags"][level])
                              for level in audit.LEVELS},
                    "defect_count": rec["defect_count"],
                }
                for rec in sorted(accepted_analyzed,
                                  key=lambda item: case_key_by_id[
                                      item["case_id"]])
            ],
            "drafts_100": drafts_ladder,
            "drafts_100_pass_sets": {
                level: sorted(case_key_by_id[rec["case_id"]]
                              for rec in drafts_analyzed
                              if rec["flags"][level])
                for level in audit.LEVELS
            },
            "gate_rejected_92": rejected_ladder,
            "frozen_reference": {
                "accepted_71": frozen_accepted_ladder,
                "drafts_90": frozen_drafts_ladder,
            },
        },
        "frozen_descriptive_reference": {
            "paired_cc_thinking_vs_frozen_q_agent": frozen_paired_cc,
            "paired_esc_thinking_vs_frozen_q_agent": frozen_paired_esc,
            "paired_cc_agent_vs_compiler_phase4": phase4_paired_cc,
            "paired_cc_compiler_thinking_vs_frozen_compiler": (
                frozen_compiler_paired_cc),
            "note": "descriptive post-hoc comparison; no p-value and no "
                    "confirmatory claim",
        },
        "checks": checks,
        "inputs_sha256": input_hashes,
    }
    data["checks"]["all_passed"] = all(bool(value) for value in checks.values())

    # ------------------------------------------------------------------
    # Render Markdown
    # ------------------------------------------------------------------
    a = agent_metrics
    c = compiler_metrics
    fa = frozen_agent_metrics
    fc = frozen_compiler_metrics
    t8 = data["latest_state_view_complete"]["table8_partition"]
    t8f = t8["frozen_reference"]
    raw = data["raw_core"]
    ep = data["episode_generation"]
    sec = ep["seconds"]
    tok = ep["generated_tokens"]
    ptok = ep["prompt_tokens"]
    strata = ep["cap_hit_strata"]

    def pct_ci(k, n):
        ci = audit.wilson_ci(k, n)
        return f"{k}/{n} ({100.0 * k / n:.1f}%; {audit.fmt_ci(ci)})"

    def ladder_cell(block, level):
        entry = block["ladder"][level]
        return f"{entry['n_pass']}/{entry['denominator']} ({entry['ci_95']})"

    def fmt_tok(value):
        value = float(value)
        if abs(value - round(value)) < 1e-9:
            return f"{value:.0f}"
        return f"{value:.1f}"

    lines = []
    lines.append("# Phase 4 score summary: Qwen3-14B thinking probe")
    lines.append("")
    lines.append("**Label: post-hoc diagnostic.** Exploratory, not confirmatory. "
                 "No model call was made for this summary; all numbers are "
                 "computed from the 200 stored records and the frozen Formal "
                 "cohort.")
    lines.append("")
    lines.append(f"**Run:** `run_20261211_01`; sentinel `status={sentinel.get('status')}`; "
                 f"100 cases; 200 records; {manifest.get('model_calls')} model calls; "
                 f"manifest `{manifest_sha}`; elapsed {sentinel.get('elapsed_seconds')} s.")
    lines.append("")
    lines.append(f"**Model:** `{run_meta.get('model_id')}`; "
                 f"`enable_thinking={run_meta.get('thinking_mode')}`; greedy; "
                 f"`max_new_tokens={run_meta.get('max_new_tokens')}`. "
                 f"**Evaluator:** `{run_meta.get('evaluator_version')}` "
                 "(delegates to frozen `evaluate_query_20261105_02`).")
    lines.append("")
    lines.append(f"**Files:** this Markdown; JSON `{JSON_OUT.name}` "
                 f"(SHA `__JSON_SHA__`); "
                 f"script `{Path(__file__).name}` (SHA `{input_hashes['script_sha256']}`).")
    lines.append("")

    lines.append("## 1. Main score table (Table 6 alignment)")
    lines.append("")
    lines.append("The column set mirrors the frozen per-arm results table "
                 "(Table 5 in the frozen paper; the table numbered 6 in the "
                 "current manuscript draft). `primary` is "
                 "`correct_completion`; `ESC` is "
                 "`evidence_sufficient_completion`; `gates` is final-object "
                 "A/B/C cleanliness. The component columns count cases "
                 "**satisfying** the component in the final evaluation; "
                 "`mean rows` is mean new rows retrieved per case, the same "
                 "definition as the frozen paper's Table 5.")
    lines.append("")
    lines.append("| Arm | n | core | primary (95% CI) | ESC | status | coverage "
                 "| latest | state cit | absence | conflict | change | gates "
                 "| under | over | mean q | mean rows |")
    lines.append("|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for label, m in (("Q_agent_thinking", a),
                     ("Q_compiler_thinking", c)):
        counts = m["counts"]
        lines.append(
            f"| {label} | {m['n']} | {counts['core_completion']} "
            f"| {counts['correct_completion']} "
            f"({m['primary_ci_3dp']}) "
            f"| {counts['evidence_sufficient_completion']} "
            f"| {counts['status_ok']} | {counts['coverage_ok']} "
            f"| {counts['latest_ok']} | {counts['state_citation_ok']} "
            f"| {counts['absence_ok']} | {counts['conflict_ok']} "
            f"| {counts['change_ok']} | {counts['gates_abc_clean']} "
            f"| {counts['under_answer']} | {counts['over_answer']} "
            f"| {m['mean_queries']:.2f} | {m['mean_new_rows']:.2f} |")
    lines.append("")
    lines.append(f"- `Q_compiler_thinking` is a deterministic same-view "
                 f"compiler, not an independent agent. It makes no model call "
                 f"and has no reporter draft.")
    lines.append(f"- `gates={c['counts']['gates_abc_clean']}/100` for both arms "
                 f"is a system property: the Q-agent falls back to the template "
                 f"on {a['fallback_applied']}/100 cases, and the fallback is "
                 f"gate-clean.")
    lines.append(f"- `coverage` is report-side coverage "
                 f"({a['counts']['coverage_ok']}/100 and "
                 f"{c['counts']['coverage_ok']}/100), not acquisition view "
                 f"completeness. The oracle-ledger view completeness is "
                 f"{n_complete}/100 (Section 2).")
    lines.append(f"- The mean final visible view has "
                 f"{a['mean_visible_rows']:.2f} rows (frozen reference "
                 f"{fa['mean_visible_rows']:.2f}); the `mean rows` column is "
                 f"mean new rows per case, following the paper's Table 5.")
    lines.append(f"- The primary-ESC gap is {a['counts']['correct_completion'] - a['counts']['evidence_sufficient_completion']} "
                 f"points for the Q-agent and {c['counts']['correct_completion'] - c['counts']['evidence_sufficient_completion']} "
                 f"for the compiler. Primary success is not evidence sufficiency.")
    lines.append("")

    lines.append("**Table 2. Primary success by final source.**")
    lines.append("")
    lines.append("| Arm | Primary correct | Model-sourced correct / total | "
                 "Template/compiler correct / total | Reporter parse failures |")
    lines.append("|---|---:|---:|---:|---:|")
    lines.append(
        f"| Q_agent_thinking | {a['counts']['correct_completion']} "
        f"| {a['source_correct'].get('model', 0)}/"
        f"{a['source'].get('model', 0)} "
        f"| {a['source_correct'].get('template', 0)}/"
        f"{a['source'].get('template', 0)} (template) "
        f"| {a['reporter_parse_failures']} |")
    lines.append(
        f"| Q_compiler_thinking | {c['counts']['correct_completion']} "
        f"| - (compiler) "
        f"| {c['source_correct'].get('compiler', 0)}/"
        f"{c['source'].get('compiler', 0)} (compiler) "
        f"| n/a (no reporter) |")
    lines.append("")
    lines.append(f"All {a['counts']['correct_completion']} Q-agent primary "
                 f"successes are template fallbacks; the "
                 f"{a['source'].get('model', 0)} gate-accepted model reports "
                 f"contribute {a['source_correct'].get('model', 0)}. "
                 f"The {a['source'].get('template', 0)} template fallbacks "
                 f"account for the entire Q-agent primary score.")
    lines.append("")

    lines.append("**Table 3. Gate routing and fallback.**")
    lines.append("")
    lines.append("| Arm | Final A/B/C clean | Model-draft gate rejection | "
                 "C only | B+C | none | Fallback |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    trig_a = a["triggered_gates"]
    trig_c = c["triggered_gates"]
    lines.append(
        f"| Q_agent_thinking | {a['final_gate_clean']}/100 | "
        f"{100 - trig_a.get('none', 0)}/100 | {trig_a.get('C', 0)} "
        f"| {trig_a.get('B+C', 0)} | {trig_a.get('none', 0)} "
        f"| {a['fallback_applied']}/100 |")
    lines.append(
        f"| Q_compiler_thinking | {c['final_gate_clean']}/100 | n/a "
        f"(deterministic compiler) | 0 | 0 | {trig_c.get('none', 0)} "
        f"| {c['fallback_applied']}/100 |")
    lines.append("")
    lines.append("A gate rejection is a pre-fallback property of the parsed "
                 "model draft; the final gate-clean count includes the "
                 "template fallback and must not be read as model accuracy.")
    lines.append("")

    lines.append("## 2. Latest-state view completeness (requested item 1)")
    lines.append("")
    lines.append("**Definition.** A case is view-complete when every required "
                 "variable present in the oracle eligible ledger is visible in "
                 "the replayed final view, and the oracle latest row for each "
                 "available variable is visible. This is the oracle-ledger "
                 "definition used in the frozen paper's acquisition analysis; "
                 "it is not the report-side `coverage_ok` field.")
    lines.append("")
    lines.append(f"**Result: {n_complete}/100 view-complete** "
                 f"({audit.fmt_ci(audit.wilson_ci(n_complete, 100))}, Wilson). "
                 f"The two arms share the same query log and view in "
                 f"{qlog_equal}/100 cases, so this is 100 unique case views.")
    lines.append("")
    lines.append("**Table 4. Acquisition completeness and report outcome "
                 "(Table 8-style).**")
    lines.append("")
    lines.append("| Arm | Acquisition complete | Primary correct | "
                 "Complete & primary correct | Complete & primary fail | "
                 "Compiler correct on complete & fail |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    lines.append(
        f"| Q_agent_thinking | {t8['complete']} | "
        f"{t8['agent_primary_correct']} | {t8['complete_and_primary_correct']} "
        f"| {t8['complete_and_primary_fail']} "
        f"| {t8['compiler_correct_on_complete_and_fail']}/"
        f"{t8['complete_and_primary_fail']} |")
    lines.append(
        f"| Q_compiler_thinking | {t8['complete']} | "
        f"{t8['compiler_primary_correct']} | "
        f"{t8['compiler_complete_and_primary_correct']} "
        f"| {t8['compiler_complete_and_primary_fail']} | - (same arm) |")
    lines.append(
        f"| Frozen Formal Q_agent (reference) | {t8f['complete']} | "
        f"{t8f['agent_primary_correct']} | "
        f"{t8f['complete_and_primary_correct']} "
        f"| {t8f['complete_and_primary_fail']} "
        f"| {t8f['compiler_correct_on_complete_and_fail']}/"
        f"{t8f['complete_and_primary_fail']} |")
    lines.append(
        f"| Frozen Formal Q_compiler (reference) | {t8f['complete']} | "
        f"{t8f['compiler_primary_correct']} | "
        f"{t8f['compiler_primary_correct']} "
        f"| {t8f['compiler_complete_and_primary_fail']} | - |")
    lines.append("")
    lines.append(f"All {len(agent_cc_keys)} Q-agent primary successes lie in "
                 f"complete views; the {len(agent_complete_fail)} complete-view "
                 f"failures are the only place a same-view reporter swap can "
                 f"act. The compiler rescues "
                 f"{len(compiler_rescues)}/{len(agent_complete_fail)} of them "
                 f"with {len(agent_cc_keys - compiler_cc_keys)} regressions "
                 f"(agent-only correct cases).")
    lines.append("")
    lines.append("**Incomplete views (9 cases).**")
    lines.append("")
    lines.append("| Case | Final source | Queries | Visible rows | Missing variable(s) | "
                 "Oracle latest row not visible | Triggered gates |")
    lines.append("|---|---|---:|---:|---|---|---|")
    for item in incomplete:
        missing = ", ".join(item["missing_vars"]) or "-"
        latest_missing = ", ".join(item["latest_not_visible"]) or "-"
        trig = ", ".join(item["triggered_gates"]) or "none"
        lines.append(
            f"| {item['case_key']} | {item['final_source']} | "
            f"{item['n_queries']} | {item['visible_rows']} | {missing} | "
            f"{latest_missing} | {trig} |")
    lines.append("")
    lines.append(f"{len(zero_query)} episodes issued zero queries; "
                 f"{len(zero_query_incomplete)} of them are among the 9 "
                 f"incomplete views, and each of those comes from a planner "
                 f"call that hit the 16,384-token cap and failed to parse. "
                 f"The other two incomplete views had queries: `qform2-075` "
                 f"(latest fio2 row not visible) and `qform2-081` (spo2 "
                 f"missing; one query; this is a gate-accepted model report).")
    lines.append("")
    lines.append(f"Frozen Formal Q_agent reference under the same definition: "
                 f"**{frozen_complete_n}/100** view-complete "
                 f"({audit.fmt_ci(audit.wilson_ci(frozen_complete_n, 100))}). "
                 f"The thinking arm is {n_complete}/100, a descriptive "
                 f"difference of {n_complete - frozen_complete_n} cases.")
    lines.append("")

    lines.append("## 3. Raw core on parsed reporter drafts (requested item 2)")
    lines.append("")
    lines.append("**Definition.** Raw core re-evaluates the stored "
                 "`model_obj` with `gate_results=None`: status, coverage, "
                 "latest, state citation, and absence. It bypasses Gates "
                 "A/B/C; conflict and change remain in ESC and are not part "
                 "of raw core. It is a content diagnostic, not an accepted "
                 "endpoint.")
    lines.append("")
    lines.append(f"**Result: {drafts_raw['pass']}/{drafts_raw['n']} parsed "
                 f"drafts pass raw core** "
                 f"({audit.fmt_ci(audit.wilson_ci(drafts_raw['pass'], drafts_raw['n']))}, "
                 f"Wilson). The "
                 f"{accepted_raw['n']} gate-accepted model reports are "
                 f"**{accepted_raw['pass']}/{accepted_raw['n']}**; the "
                 f"{rejected_raw['n']} gate-rejected parsed drafts are "
                 f"**{rejected_raw['pass']}/{rejected_raw['n']}**.")
    lines.append("")
    lines.append("**Table 5. Raw core cross-tab with gate acceptance.**")
    lines.append("")
    lines.append("| Set | Raw core pass | Raw core fail | Total |")
    lines.append("|---|---:|---:|---:|")
    for label, block in (
            ("Gate-accepted model reports (final_source=model)",
             raw_cross["accepted"]),
            ("Gate-rejected parsed drafts (fallback to template)",
             raw_cross["gate_rejected"]),
            ("All parsed reporter drafts", raw_cross["total"])):
        lines.append(f"| {label} | {block['raw_pass']} | {block['raw_fail']} "
                     f"| {block['n']} |")
    lines.append("")
    lines.append(f"The two sets are disjoint: every one of the "
                 f"{drafts_raw['pass']} raw-core passes is a gate-rejected "
                 f"draft, and none of the {accepted_raw['n']} gate-accepted "
                 f"reports passes raw core. All {drafts_raw['pass']} raw-pass "
                 f"drafts carry a Gate-C "
                 f"`gate_c_number_not_in_ledger` failure and all "
                 f"{drafts_raw['pass']} final answers are template fallbacks "
                 f"that are primary-correct; none is ESC.")
    lines.append(f"The raw-core pass cases are "
                 f"{', '.join(sorted(raw_pass_keys))}; the gate-accepted "
                 f"model reports are "
                 f"{', '.join(sorted(row['case_key'] for row in accepted))}.")
    lines.append("")
    lines.append("**Table 6. Raw core component pass counts.**")
    lines.append("")
    lines.append("| Component | Phase 4 drafts (n=100) | Phase 4 accepted (n=8) | "
                 "Frozen Formal Q_agent drafts (n=90) |")
    lines.append("|---|---:|---:|---:|")
    for key in ("status_ok", "coverage_ok", "latest_ok", "state_citation_ok",
                "absence_ok", "correct_completion"):
        lines.append(
            f"| `{key}` | {drafts_raw['components'][key]} "
            f"| {accepted_raw['components'][key]} "
            f"| {frozen_raw['components'][key]} |")
    lines.append("")
    lines.append("**Evaluator alignment check.** The Phase 4 run stores "
                 "`evaluate_query_20261109_01_exception_guard`, a thin wrapper "
                 "that calls the frozen `evaluate_query_20261105_02` "
                 "`evaluate_case` unchanged and only adds an "
                 "`evaluation_exception` key when a malformed report raises.")
    lines.append("")
    lines.append(f"- The wrapper's imported function is the frozen function "
                 f"object: "
                 f"`{raw['evaluator_alignment']['wrapper_delegates_to_frozen_function']}`.")
    lines.append(f"- Phase 4 parsed drafts: frozen and guarded evaluations are "
                 f"identical in "
                 f"{raw['evaluator_alignment']['phase4_drafts']['identical']}/"
                 f"{raw['evaluator_alignment']['phase4_drafts']['n']} cases; "
                 f"exceptions: "
                 f"{raw['evaluator_alignment']['phase4_drafts']['exceptions']}.")
    lines.append(f"- Phase 4 final objects: identical in "
                 f"{raw['evaluator_alignment']['phase4_final_objects']['identical']}/"
                 f"{raw['evaluator_alignment']['phase4_final_objects']['n']} "
                 f"cases; exceptions: 0. The stored final evaluation also "
                 f"recomputes exactly in all "
                 f"{len(records)} cases.")
    lines.append(f"- Frozen Formal Q_agent parsed drafts: identical in "
                 f"{raw['evaluator_alignment']['frozen_formal_q_agent_drafts']['identical']}/"
                 f"{raw['evaluator_alignment']['frozen_formal_q_agent_drafts']['n']} "
                 f"cases; exceptions: "
                 f"{raw['evaluator_alignment']['frozen_formal_q_agent_drafts']['exceptions']}.")
    lines.append(f"- The stored baseline "
                 f"`RAW_MODEL_CONTENT_REANALYSIS_20261112_01` reports raw core "
                 f"{stored_arm['raw_core']['x']}/{stored_arm['raw_core']['n']} "
                 f"and components "
                 f"{stored_components}; the recomputation reproduces "
                 f"{frozen_raw['pass']}/{frozen_raw['n']} and every component "
                 f"count exactly.")
    lines.append("")
    lines.append("**Boundary.** Raw core bypasses the gates. A raw-core pass "
                 "can still be correctly rejected by Gate C, because Gate C "
                 "checks ledger support of every number in the text. These "
                 "results do not show that the thinking model's accepted "
                 "reports are correct; they show that the content-correct "
                 "drafts are not the drafts the gates accept.")
    lines.append("")

    lines.append("## 4. Per-episode generation cost (requested item 3)")
    lines.append("")
    lines.append("**Definition.** A Q-agent episode is all planner calls plus "
                 "the reporter call for one case. `generation_seconds_total` "
                 "is the sum of model-call latencies; "
                 "`generated_tokens_total` is the sum of output tokens. "
                 "Values come directly from the stored `episode_generation` "
                 "block. The compiler arm makes no model calls, so its "
                 "generation cost is not applicable.")
    lines.append("")
    lines.append("**Table 7. Overall per-episode cost (Q_agent_thinking, "
                 f"n={ep['n']}).**")
    lines.append("")
    lines.append("| Quantity | Median (IQR) | Mean | Min | Max | Total |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    lines.append(
        f"| Generation seconds | {sec['median']:.1f} "
        f"({sec['q1']:.1f}-{sec['q3']:.1f}) | {sec['mean']:.1f} "
        f"| {sec['min']:.1f} | {sec['max']:.1f} "
        f"| {sec['sum']:.1f} |")
    lines.append(
        f"| Generated tokens | {fmt_tok(tok['median'])} "
        f"({fmt_tok(tok['q1'])}-{fmt_tok(tok['q3'])}) | {fmt_tok(tok['mean'])} "
        f"| {fmt_tok(tok['min'])} | {fmt_tok(tok['max'])} "
        f"| {fmt_tok(tok['sum'])} |")
    lines.append(
        f"| Prompt tokens | {fmt_tok(ptok['median'])} "
        f"({fmt_tok(ptok['q1'])}-{fmt_tok(ptok['q3'])}) | {fmt_tok(ptok['mean'])} "
        f"| {fmt_tok(ptok['min'])} | {fmt_tok(ptok['max'])} "
        f"| {fmt_tok(ptok['sum'])} |")
    lines.append("")
    lines.append(f"The IQR widths are {sec['iqr']:.1f} s and "
                 f"{tok['iqr']:.0f} tokens. The run-level sentinel elapsed "
                 f"time is {ep['sentinel_elapsed_seconds']:.1f} s; the sum of "
                 f"per-episode generation seconds is "
                 f"{ep['total_generation_seconds']:.1f} s, a difference of "
                 f"{ep['sentinel_minus_generation_seconds']:.1f} s (run "
                 f"overhead).")
    lines.append("")
    lines.append("**Table 8. Cost by planner output-cap stratum.**")
    lines.append("")
    lines.append("| Stratum | n | Seconds median (IQR) | Seconds mean | "
                 "Tokens median (IQR) | Tokens mean |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for label, key in (("Planner cap hit", "cap_hit"),
                       ("No cap hit", "no_cap")):
        block = strata[key]
        lines.append(
            f"| {label} | {block['n']} "
            f"| {block['seconds']['median']:.1f} "
            f"({block['seconds']['q1']:.1f}-{block['seconds']['q3']:.1f}) "
            f"| {block['seconds']['mean']:.1f} "
            f"| {fmt_tok(block['generated_tokens']['median'])} "
            f"({fmt_tok(block['generated_tokens']['q1'])}-"
            f"{fmt_tok(block['generated_tokens']['q3'])}) "
            f"| {fmt_tok(block['generated_tokens']['mean'])} |")
    lines.append("")
    lines.append(f"Call profile: {ep['total_model_calls']} calls "
                 f"({', '.join(f'{value} episodes with {key} calls' for key, value in sorted(ep['call_count_distribution'].items()))}). "
                 f"All {planner_cap_hits} cap hits are planner calls; the "
                 f"reporter hit the cap {reporter_cap_hits} times. All "
                 f"{reporter_parse_ok}/100 reporter outputs parsed, and all "
                 f"reporter thinking blocks closed. The run log's "
                 f"`thinking_unclosed` flag on {planner_unclosed} cases refers "
                 f"to the planner calls (which also account for the "
                 f"{planner_parse_failures} planner parse failures), not to "
                 f"the reporter output.")
    lines.append("")
    lines.append(f"The compiler arm has {ep['compiler_arm']['n']} records "
                 f"with {ep['compiler_arm']['model_calls']} model calls; its "
                 f"`episode_generation` block is absent in all cases. Its "
                 f"time and token cost are therefore not comparable to the "
                 f"Q-agent's.")
    lines.append("")

    lines.append("## 5. R0-R4b ladder (requested item 4)")
    lines.append("")
    lines.append("The ladder is a construct-validity sensitivity analysis, "
                 "not a new endpoint. R0 is the frozen strict CC. R1 adds "
                 "numeric/timestamp/tied-ID tolerance; R2 adds explicit "
                 "absence declarations; R3 waives citation-ID matching; R4a "
                 "is the bare present-variable latest-value floor with no "
                 "fabricated absent numeric state; R4b drops the "
                 "absent-variable condition. Intervals are Wilson 95%; a "
                 "zero numerator uses the exact Clopper-Pearson upper bound.")
    lines.append("")
    lines.append("**Table 9. Ladder results.**")
    lines.append("")
    lines.append("| Level | Gate-accepted model reports (n=8) | "
                 "Parsed drafts (n=100) | Gate-rejected drafts (n=92) |")
    lines.append("|---|---:|---:|---:|")
    for level in audit.LEVELS:
        lines.append(
            f"| {level} | {ladder_cell(accepted_ladder, level)} "
            f"| {ladder_cell(drafts_ladder, level)} "
            f"| {ladder_cell(rejected_ladder, level)} |")
    lines.append("")
    lines.append(f"The {drafts_ladder['ladder']['R0']['n_pass']} R0 drafts "
                 f"are exactly the {drafts_raw['pass']} raw-core passes from "
                 f"Section 3; the accepted set has "
                 f"{accepted_ladder['ladder']['R0']['n_pass']} R0 passes. R1, "
                 f"R2, and R3 add zero passes "
                 f"({drafts_ladder['ladder']['R1']['n_pass']}, "
                 f"{drafts_ladder['ladder']['R2']['n_pass']}, "
                 f"{drafts_ladder['ladder']['R3']['n_pass']} of 100), so "
                 f"numeric tolerance, absence wording, and citation waivers "
                 f"do not rescue the drafts. R4a and R4b are identical: "
                 f"{drafts_ladder['ladder']['R4a']['n_pass']}/100 drafts and "
                 f"{accepted_ladder['ladder']['R4a']['n_pass']}/8 accepted "
                 f"reports pass the bare present-value floor. No fabricated "
                 f"absent numeric state is present, and every R4b failure "
                 f"omits at least one present variable.")
    lines.append("")
    lines.append("**Table 9b. Per-case ladder for the 8 gate-accepted model "
                 "reports.**")
    lines.append("")
    lines.append("| Case | R0 | R1 | R2 | R3 | R4a | R4b | Strict defects |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for rec in sorted(accepted_analyzed,
                      key=lambda item: case_key_by_id[item["case_id"]]):
        flags = rec["flags"]
        cells = ["pass" if flags[level] else "fail"
                 for level in audit.LEVELS]
        lines.append(f"| {case_key_by_id[rec['case_id']]} | "
                     + " | ".join(cells)
                     + f" | {rec['defect_count']} |")
    lines.append("")
    lines.append("**Table 10. Defect multiplicity in the strict contract.**")
    lines.append("")
    lines.append("| Set | 0 defects | 1 defect | 2 defects | 3 defects | "
                 "4 defects | Median |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for label, block in (("Gate-accepted model reports",
                          accepted_ladder),
                         ("Parsed drafts", drafts_ladder)):
        dist = block["defect_distribution"]
        counts = [dist.get(str(k), 0) for k in range(5)]
        analyzed = ([rec for rec in accepted_analyzed]
                    if label.startswith("Gate-accepted")
                    else [rec for rec in drafts_analyzed])
        median = audit.quantile(
            sorted(float(rec["defect_count"]) for rec in analyzed), 0.5)
        lines.append(f"| {label} | " + " | ".join(str(v) for v in counts)
                     + f" | {median:.1f} |")
    lines.append("")
    lines.append(f"Frozen Formal reference (recomputed from the same code): "
                 f"accepted {frozen_accepted_ladder['ladder']['R0']['n_pass']}/"
                 f"{frozen_accepted_ladder['n']} at R0 and "
                 f"{frozen_accepted_ladder['ladder']['R4a']['n_pass']}/"
                 f"{frozen_accepted_ladder['n']} at R4a; drafts "
                 f"{frozen_drafts_ladder['ladder']['R0']['n_pass']}/"
                 f"{frozen_drafts_ladder['n']} at R0 and "
                 f"{frozen_drafts_ladder['ladder']['R4a']['n_pass']}/"
                 f"{frozen_drafts_ladder['n']} at R4a. The recomputation "
                 f"matches the frozen relaxation audit.")
    lines.append("")

    lines.append("## 6. Frozen same-cohort reference (descriptive)")
    lines.append("")
    lines.append("The frozen Formal `Q_agent` and `Q_compiler` arms use the "
                 "same 100 cases without thinking. The comparison below is "
                 "post-hoc and descriptive; there is no randomized contrast "
                 "and no p-value is attached to it.")
    lines.append("")
    lines.append("**Table 11. Phase 4 thinking vs frozen Formal arms.**")
    lines.append("")
    lines.append("| Metric | Phase 4 Q_agent_thinking | Frozen Formal Q_agent | "
                 "Phase 4 Q_compiler_thinking | Frozen Formal Q_compiler |")
    lines.append("|---|---:|---:|---:|---:|")
    rows = [
        ("Primary correct", a["counts"]["correct_completion"], fa["cc"],
         c["counts"]["correct_completion"], fc["cc"]),
        ("ESC", a["counts"]["evidence_sufficient_completion"], fa["esc"],
         c["counts"]["evidence_sufficient_completion"], fc["esc"]),
        ("Core", a["counts"]["core_completion"], fa["core"],
         c["counts"]["core_completion"], fc["core"]),
        ("Final gate clean", a["final_gate_clean"], fa["gate_clean"],
         c["final_gate_clean"], fc["gate_clean"]),
        ("Fallback", a["fallback_applied"], fa["fallback"],
         c["fallback_applied"], fc["fallback"]),
        ("Model-sourced reports",
         a["source"].get("model", 0), fa["source"].get("model", 0), 0, 0),
        ("Model-sourced correct", a["source_correct"].get("model", 0),
         fa["source_correct"].get("model", 0), 0, 0),
        ("Template/compiler correct",
         a["source_correct"].get("template", 0),
         fa["source_correct"].get("template", 0),
         c["source_correct"].get("compiler", 0),
         fc["source_correct"].get("compiler", 0)),
        ("Reporter parse failures", a["reporter_parse_failures"],
         fa["parse_failures"], "n/a", "n/a"),
        ("Acquisition complete", n_complete, frozen_complete_n, n_complete,
         frozen_complete_n),
        ("Mean queries", f"{a['mean_queries']:.2f}", f"{fa['mean_queries']:.2f}",
         f"{c['mean_queries']:.2f}", f"{fc['mean_queries']:.2f}"),
        ("Mean new rows", f"{a['mean_new_rows']:.2f}",
         f"{fa['mean_new_rows']:.2f}", f"{c['mean_new_rows']:.2f}",
         f"{fc['mean_new_rows']:.2f}"),
        ("Raw core, parsed drafts", f"{drafts_raw['pass']}/{drafts_raw['n']}",
         f"{frozen_raw['pass']}/{frozen_raw['n']}", "-", "-"),
        ("Raw core, accepted reports",
         f"{accepted_raw['pass']}/{accepted_raw['n']}",
         f"{stored_arm['accepted_core']['x']}/{stored_arm['accepted_core']['n']}",
         "-", "-"),
        ("R4a, accepted",
         f"{accepted_ladder['ladder']['R4a']['n_pass']}/{accepted_ladder['n']}",
         f"{frozen_accepted_ladder['ladder']['R4a']['n_pass']}/"
         f"{frozen_accepted_ladder['n']}", "-", "-"),
        ("R4a, drafts",
         f"{drafts_ladder['ladder']['R4a']['n_pass']}/{drafts_ladder['n']}",
         f"{frozen_drafts_ladder['ladder']['R4a']['n_pass']}/"
         f"{frozen_drafts_ladder['n']}", "-", "-"),
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    lines.append("")
    lines.append(f"Paired primary counts, thinking vs frozen Q_agent: both "
                 f"{frozen_paired_cc['both']}, thinking only "
                 f"{frozen_paired_cc['agent_only']}, frozen only "
                 f"{frozen_paired_cc['other_only']}, neither "
                 f"{frozen_paired_cc['neither']}. Paired ESC: both "
                 f"{frozen_paired_esc['both']}, thinking only "
                 f"{frozen_paired_esc['agent_only']}, frozen only "
                 f"{frozen_paired_esc['other_only']}, neither "
                 f"{frozen_paired_esc['neither']}. These are descriptive "
                 f"counts, not a confirmatory test.")
    lines.append("")
    lines.append(f"Paired primary counts, Phase 4 Q-agent vs Phase 4 compiler: "
                 f"both {phase4_paired_cc['both']}, agent only "
                 f"{phase4_paired_cc['agent_only']}, compiler only "
                 f"{phase4_paired_cc['other_only']}, neither "
                 f"{phase4_paired_cc['neither']}. Paired primary counts, "
                 f"Phase 4 compiler vs frozen compiler: both "
                 f"{frozen_compiler_paired_cc['both']}, Phase 4 only "
                 f"{frozen_compiler_paired_cc['agent_only']}, frozen only "
                 f"{frozen_compiler_paired_cc['other_only']}, neither "
                 f"{frozen_compiler_paired_cc['neither']}.")
    lines.append("")

    lines.append("## 7. Interpretation boundaries")
    lines.append("")
    lines.append(f"1. **The Q-agent primary score is fallback-driven.** "
                 f"{a['counts']['correct_completion']}/100 primary correct, "
                 f"but {a['source'].get('model', 0)} accepted model reports "
                 f"contribute {a['source_correct'].get('model', 0)}; "
                 f"{a['source_correct'].get('template', 0)}/"
                 f"{a['source'].get('template', 0)} template fallbacks "
                 f"account for the entire score. Do not describe this as "
                 f"improved model reporting.")
    lines.append(f"2. **Raw core does not certify acceptance.** The "
                 f"{drafts_raw['pass']} raw-core passes are all gate-C "
                 f"rejected; the {accepted_raw['n']} gate-accepted reports "
                 f"have {accepted_raw['pass']} raw-core passes.")
    lines.append(f"3. **Primary and ESC diverge.** The Q-agent gap is "
                 f"{a['counts']['correct_completion'] - a['counts']['evidence_sufficient_completion']} "
                 f"points and the compiler gap is "
                 f"{c['counts']['correct_completion'] - c['counts']['evidence_sufficient_completion']} "
                 f"points; neither arm is evidence-sufficient at the strict "
                 f"primary level.")
    lines.append(f"4. **The ladder confirms a contract failure, not a "
                 f"tolerance failure.** R1-R3 add no pass; the first gain is "
                 f"at R4a. Failures are dominated by omission of present "
                 f"variables and by status/absence strictness.")
    lines.append(f"5. **View completeness is high but not universal.** "
                 f"{n_complete}/100 complete, with 9 incomplete views; 7 of "
                 f"the 9 are zero-query episodes caused by planner output-cap "
                 f"and parse failure. The compiler rescue on complete-view "
                 f"failures is {len(compiler_rescues)}/"
                 f"{len(agent_complete_fail)}.")
    lines.append(f"6. **The run log flag needs a role qualifier.** The 13 "
                 f"`thinking_unclosed` cases are planner calls; all 100 "
                 f"reporter calls closed thinking and parsed.")
    lines.append(f"7. **No new model call, no frozen write.** This summary is "
                 f"CPU-only and read-only; it does not change any frozen "
                 f"result or the running GPU record.")
    lines.append("")

    lines.append("## 8. Provenance and reproduction")
    lines.append("")
    lines.append("| Input | SHA-256 |")
    lines.append("|---|---|")
    for key, value in input_hashes.items():
        lines.append(f"| `{key}` | `{value}` |")
    lines.append("")
    lines.append("**Checks (all must pass):**")
    lines.append("")
    failed = [key for key, value in checks.items() if not value]
    lines.append(f"- total checks: {len(checks)}; failed: {len(failed)}"
                 + (f" ({', '.join(failed)})" if failed else ""))
    for key, value in checks.items():
        lines.append(f"- `{key}`: {'PASS' if value else 'FAIL'}")
    lines.append("")
    lines.append("**Reproduce (CPU only; no model call):**")
    lines.append("")
    lines.append("```bash")
    lines.append(f"cd {ROOT}")
    lines.append(f"python3 scripts/jbi_posthoc/{Path(__file__).name}")
    lines.append("```")
    lines.append("")
    lines.append("The script reads the frozen run, cases, evaluators, and "
                 "baseline artifacts read-only and writes only "
                 f"`{MD_OUT.name}` and `{JSON_OUT.name}` under "
                 "`outputs/jbi_posthoc/`.")
    lines.append("")

    md_text = "\n".join(lines)

    # ------------------------------------------------------------------
    # Write JSON then Markdown (atomic, 0600)
    # ------------------------------------------------------------------
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_json = JSON_OUT.with_suffix(".json.tmp")
    with tmp_json.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, sort_keys=True)
    os.chmod(tmp_json, 0o600)
    os.replace(tmp_json, JSON_OUT)
    json_sha = sha256_file(JSON_OUT)
    md_text = md_text.replace("__JSON_SHA__", json_sha)

    tmp_md = MD_OUT.with_suffix(".md.tmp")
    with tmp_md.open("w", encoding="utf-8") as stream:
        stream.write(md_text)
    os.chmod(tmp_md, 0o600)
    os.replace(tmp_md, MD_OUT)
    md_sha = sha256_file(MD_OUT)

    print(f"status={'ok' if data['checks']['all_passed'] else 'FAILED'}")
    print(f"json={JSON_OUT} sha256={json_sha}")
    print(f"md={MD_OUT} sha256={md_sha}")
    print(f"checks_failed={len(failed)}")
    print(f"view_complete={n_complete}/100")
    print(f"raw_core_drafts={drafts_raw['pass']}/{drafts_raw['n']} "
          f"accepted={accepted_raw['pass']}/{accepted_raw['n']} "
          f"frozen={frozen_raw['pass']}/{frozen_raw['n']}")
    print(f"seconds_median_iqr={sec['median']:.1f} "
          f"({sec['q1']:.1f}-{sec['q3']:.1f}) mean={sec['mean']:.1f}")
    print(f"tokens_median_iqr={tok['median']:.0f} "
          f"({tok['q1']:.0f}-{tok['q3']:.0f}) mean={tok['mean']:.0f}")
    print("ladder_accepted=" + str(
        {level: accepted_ladder["ladder"][level]["n_pass"]
         for level in audit.LEVELS}))
    print("ladder_drafts=" + str(
        {level: drafts_ladder["ladder"][level]["n_pass"]
         for level in audit.LEVELS}))
    return 0 if data["checks"]["all_passed"] else 2


if __name__ == "__main__":
    sys.exit(main())