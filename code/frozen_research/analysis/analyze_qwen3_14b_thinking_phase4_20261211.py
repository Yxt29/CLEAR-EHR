#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Phase 4 analysis: Table-6 metrics for Qwen3-14B-AWQ with thinking enabled.

Reads only stored Phase 4 records and frozen case files.  No model calls.
Every reported number is computed here from artifacts; the frozen non-thinking
Q_agent arm is re-scored from its stored records with the same evaluator and
view-completeness definition as a descriptive comparator.

Outputs (under the Phase 4 run directory):
  analysis/phase4_table6.json
  analysis/phase4_table6.md

Post-hoc diagnostic only.  No confirmatory or clinical claim.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone

REPO = "/root/resp_evidence_agent_20261103_01"
BASE = os.path.join(REPO, "08_query_env_20261105_01")
VERSION = "query_formal_v1_20261105_02"
CASES = os.path.join(BASE, VERSION, "cases")
V4_BASE = os.path.join(REPO, "04_pilot", "runner_v4_20261105")
OUT_ROOT = os.path.join(REPO, "outputs", "jbi_posthoc",
                        "qwen3_14b_thinking_formal")
FROZEN_REPORTS = os.path.join(
    BASE, "runs", "query_formal_run_v1_20261105_01", "reports.jsonl")
ARM_AGENT = "Q_agent_thinking"
ARM_COMPILER = "Q_compiler_thinking"

sys.path.insert(0, BASE)
sys.path.insert(0, V4_BASE)

import numpy as np  # noqa: E402
from scipy.stats import beta  # noqa: E402

from gates_v4_20261105 import run_gates  # noqa: E402
from query_env_20261105_02 import QueryEnvironment, REQUIRED_VARS  # noqa: E402
from evaluate_query_20261109_01 import evaluate_case  # noqa: E402
from evaluate_query_20261105_02 import query_summary  # noqa: E402
from run_query_pilot_v3_20261105_01 import evaluate  # noqa: E402

ANALYZER_VERSION = "analyze_qwen3_14b_thinking_phase4_20261211"


def now():
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)


def write_json(path, payload):
    with open(path, "w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2,
                  sort_keys=True)
    os.chmod(path, 0o600)


def cp_interval(x, n, alpha=0.05):
    if n == 0:
        return [None, None]
    lo = 0.0 if x == 0 else float(beta.ppf(alpha / 2, x, n - x + 1))
    hi = 1.0 if x == n else float(beta.ppf(1 - alpha / 2, x + 1, n - x))
    return [lo, hi]


def rate_block(x, n):
    return {
        "x": int(x), "n": int(n),
        "rate": (x / n) if n else None,
        "ci95_exact": cp_interval(x, n),
    }


def load_cases():
    cases = {}
    for name in sorted(os.listdir(CASES)):
        if name.endswith(".json"):
            case = read_json(os.path.join(CASES, name))
            cases[case["case_key"]] = case
    return cases


def full_case_for(case):
    env = QueryEnvironment(case)
    env.visible_ids = {row["evidence_id"] for row in env.full_rows}
    full = env.oracle_case()
    full["oracle_status"] = env.oracle_status()[0]
    return full


def replay_view(case, qlog):
    env = QueryEnvironment(case)
    for item in qlog:
        env.query(item.get("variables"), item.get("start_hours_ago"),
                  item.get("end_hours_ago"))
    return env, env.report_case()


def view_completeness(case, view_case):
    oracle_env = QueryEnvironment(case)
    oracle_rows = oracle_env.oracle_case()["evidence"]
    by_var = defaultdict(list)
    for row in oracle_rows:
        by_var[row["variable"]].append(row)
    available = [name for name in REQUIRED_VARS if by_var.get(name)]
    view_vars = {row["variable"] for row in (view_case.get("evidence") or [])}
    view_ids = {row["evidence_id"] for row in (view_case.get("evidence") or [])}
    latest = {name: max(by_var[name],
                        key=lambda row: (row["time"], row["evidence_id"]))
              for name in available}
    complete = (all(name in view_vars for name in available)
                and all(latest[name]["evidence_id"] in view_ids
                        for name in available))
    return {
        "complete": bool(complete),
        "available_required": available,
        "missing_vars": [name for name in available if name not in view_vars],
        "missing_latest": [name for name in available
                           if latest[name]["evidence_id"] not in view_ids],
    }


def score_final(full, view, report_obj, qlog):
    """Re-score a stored final object with the frozen evaluator + frozen gates."""
    from systems_v4_20261105 import run_gates as rg
    gate_results = rg(view, report_obj) if isinstance(report_obj, dict) else None
    return evaluate_case(full, view, report_obj, gate_results=gate_results,
                         query_log=qlog)


def raw_eval(full, view, obj, qlog):
    if not isinstance(obj, dict):
        return None
    return evaluate_case(full, view, obj, gate_results=None, query_log=qlog)


def summarize_arm(records, cases, agent=True):
    """Compute source-attributed metrics from agent records."""
    n = len(records)
    final_sources = Counter()
    accepted = accepted_cc = 0
    parsed = parse_failures = output_cap_hits = 0
    gate_rejected = 0
    template = template_cc = abstain = 0
    raw_core = raw_esc = raw_status = 0
    raw_n = 0
    view_complete = 0
    system_cc = system_esc = 0
    planner_parse_failures = 0
    gate_trigger = Counter()
    component_pass = Counter()
    per_case = []
    recompute_mismatches = []
    replay_mismatches = []
    episode_calls_consistent = True
    reporter_token_mismatches = []
    for record in records:
        key = record["case_key"]
        case = cases[key]
        qlog = (record.get("query") or {}).get("query_log") or []
        env, view = replay_view(case, qlog)
        if (len(qlog) != (record.get("query") or {}).get("n_queries")
                or len(view["evidence"]) !=
                (record.get("query") or {}).get("final_visible_rows")):
            replay_mismatches.append(key)
        full = full_case_for(case)
        final_obj = record.get("final_obj")
        ev_re = score_final(full, view, final_obj, qlog)
        stored = record.get("evaluation") or {}
        if (bool(ev_re.get("correct_completion")) !=
                bool(stored.get("correct_completion"))
                or bool(ev_re.get("evidence_sufficient_completion")) !=
                bool(stored.get("evidence_sufficient_completion"))):
            recompute_mismatches.append(key)
        ev = ev_re

        source = record.get("final_source")
        final_sources[source] += 1
        if source == "model":
            accepted += 1
            accepted_cc += bool(ev.get("correct_completion"))
        if source == "template":
            template += 1
            template_cc += bool(ev.get("correct_completion"))
        if source == "abstain":
            abstain += 1
        if isinstance(record.get("model_obj"), dict):
            parsed += 1
            raw = raw_eval(full, view, record["model_obj"], qlog)
            if raw is not None:
                raw_n += 1
                raw_core += bool(raw.get("core_completion"))
                raw_esc += bool(raw.get("evidence_sufficient_completion"))
                raw_status += bool(raw.get("status_ok"))
                for field in ("status_ok", "coverage_ok", "latest_ok",
                              "state_citation_ok", "absence_ok",
                              "conflict_ok", "change_ok"):
                    component_pass[field] += bool(raw.get(field))
            if source != "model":
                gate_rejected += 1
        else:
            parse_failures += 1
        if (record.get("timing") or {}).get("hit_output_cap"):
            output_cap_hits += 1
        comp = view_completeness(case, view)
        view_complete += comp["complete"]
        system_cc += bool(ev.get("correct_completion"))
        system_esc += bool(ev.get("evidence_sufficient_completion"))
        planner_parse_failures += int(
            (record.get("planner") or {}).get("planner_parse_failures") or 0)
        for gate in record.get("triggered_gates") or []:
            gate_trigger[str(gate)] += 1

        gen = record.get("episode_generation") or {}
        calls = gen.get("calls") or []
        if calls:
            if len(calls) != int(gen.get("n_model_calls") or 0):
                episode_calls_consistent = False
            reporter = calls[-1]
            if reporter.get("generated_tokens") != (
                    record.get("timing") or {}).get("generated_tokens"):
                reporter_token_mismatches.append(key)
            planner_calls = calls[:-1]
            planner_lat = sum(c["latency_seconds"] for c in planner_calls)
            planner_tok = sum(c["generated_tokens"] for c in planner_calls)
            total_lat = sum(c["latency_seconds"] for c in calls)
            total_tok = sum(c["generated_tokens"] for c in calls)
            episode = {
                "n_calls": len(calls),
                "n_planner_calls": len(planner_calls),
                "planner_latency_seconds": planner_lat,
                "planner_generated_tokens": planner_tok,
                "reporter_latency_seconds": reporter["latency_seconds"],
                "reporter_generated_tokens": reporter["generated_tokens"],
                "total_latency_seconds": total_lat,
                "total_generated_tokens": total_tok,
                "output_cap_hits": sum(
                    1 for c in calls if c["hit_output_cap"]),
                "thinking_unclosed_calls": sum(
                    1 for c in calls
                    if c["thinking_present"] and not c["thinking_closed"]),
            }
        else:
            episode = None
        per_case.append({
            "case_key": key,
            "final_source": source,
            "status": ev.get("status"),
            "oracle_status": ev.get("oracle_status"),
            "correct_completion": bool(ev.get("correct_completion")),
            "evidence_sufficient_completion": bool(
                ev.get("evidence_sufficient_completion")),
            "core_completion": bool(ev.get("core_completion")),
            "model_parse_ok": record.get("model_parse_ok"),
            "hit_output_cap": bool(
                (record.get("timing") or {}).get("hit_output_cap")),
            "gate_rejected_parsed":
                bool(isinstance(record.get("model_obj"), dict)
                     and source != "model"),
            "raw_core": (bool(raw.get("core_completion"))
                         if isinstance(record.get("model_obj"), dict)
                         and raw is not None else None),
            "view_complete": comp["complete"],
            "missing_vars": comp["missing_vars"],
            "missing_latest": comp["missing_latest"],
            "n_queries": len(qlog),
            "planner_parse_failures": int(
                (record.get("planner") or {}).get(
                    "planner_parse_failures") or 0),
            "episode": episode,
        })

    reconciliation = accepted + gate_rejected + parse_failures
    return {
        "n": n,
        "final_source": dict(sorted(final_sources.items())),
        "system_cc": rate_block(system_cc, n),
        "system_esc": rate_block(system_esc, n),
        "accepted": rate_block(accepted, n),
        "accepted_correct": rate_block(accepted_cc, accepted),
        "parsed": rate_block(parsed, n),
        "raw_core": rate_block(raw_core, raw_n),
        "raw_esc": rate_block(raw_esc, raw_n),
        "raw_status": rate_block(raw_status, raw_n),
        "parse_failures": parse_failures,
        "output_cap_hits": output_cap_hits,
        "gate_rejected_parsed": gate_rejected,
        "template": rate_block(template, n),
        "template_correct": rate_block(template_cc, template),
        "abstain": abstain,
        "view_complete": rate_block(view_complete, n),
        "planner_parse_failures": planner_parse_failures,
        "gate_trigger_counts": dict(sorted(gate_trigger.items())),
        "raw_component_passes": dict(sorted(component_pass.items())),
        "reconciliation": {
            "accepted_plus_gate_rejected_parsed_plus_parse_failures":
                reconciliation,
            "expected": n,
            "ok": reconciliation == n,
        },
        "per_case": per_case,
        "verification": {
            "recompute_mismatches": recompute_mismatches,
            "replay_mismatches": replay_mismatches,
            "episode_calls_consistent": episode_calls_consistent,
            "reporter_generated_token_mismatches": reporter_token_mismatches,
        },
    }


def distribution(values):
    if not values:
        return None
    arr = np.asarray(values, dtype=float)
    q1, q3 = np.percentile(arr, [25, 75], method="linear")
    return {
        "n": int(arr.size),
        "median": float(np.median(arr)),
        "q1": float(q1),
        "q3": float(q3),
        "iqr": float(q3 - q1),
        "mean": float(arr.mean()),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "iqr_method": "numpy.percentile linear, Q1-Q3",
    }


def latency_tokens(records):
    fields = {
        "total_latency_seconds": [],
        "total_generated_tokens": [],
        "planner_latency_seconds": [],
        "planner_generated_tokens": [],
        "reporter_latency_seconds": [],
        "reporter_generated_tokens": [],
    }
    n_calls = Counter()
    cap_hits = 0
    unclosed = 0
    for record in records:
        ep = record.get("episode") or {}
        if not ep:
            continue
        for field in fields:
            fields[field].append(ep[field])
        n_calls[ep["n_calls"]] += 1
        cap_hits += ep["output_cap_hits"]
        unclosed += ep["thinking_unclosed_calls"]
    return {
        "per_episode": {name: distribution(vals)
                        for name, vals in fields.items()},
        "model_calls_per_episode_histogram": dict(sorted(n_calls.items())),
        "episode_output_cap_hits_total": cap_hits,
        "thinking_unclosed_calls_total": unclosed,
        "latency_definition": (
            "sum of backend.generate wall-clock across planner and reporter "
            "calls in the episode; excludes model load, warmup, query "
            "execution, gates, evaluator, and compiler"),
        "token_definition": (
            "sum of generated tokens across planner and reporter calls; "
            "includes thinking tokens and answer tokens; each call capped at "
            "16384 new tokens"),
    }


def load_frozen_rows(arm):
    rows = []
    with open(FROZEN_REPORTS, encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                if row.get("arm") == arm:
                    rows.append(row)
    return rows


def frozen_baseline(cases):
    rows = {row["case_key"]: row for row in load_frozen_rows("Q_agent")}
    if len(rows) != 100:
        raise RuntimeError(f"frozen_q_agent_rows:{len(rows)}")
    compiler_rows = {row["case_key"]: row
                     for row in load_frozen_rows("Q_compiler")}
    if len(compiler_rows) != 100:
        raise RuntimeError(f"frozen_q_compiler_rows:{len(compiler_rows)}")
    records = []
    for key in sorted(cases):
        row = dict(rows[key])
        record = {
            "case_key": key,
            "final_source": row.get("final_source"),
            "model_obj": row.get("model_obj"),
            "final_obj": row.get("final_obj"),
            "timing": row.get("timing") or {},
            "query": row.get("query") or {},
            "planner": row.get("planner") or {},
            "triggered_gates": row.get("triggered_gates") or [],
            "model_parse_ok": row.get("model_parse_ok"),
            "evaluation": row.get("evaluation") or {},
            "episode_generation": {},
            "_stored_evaluation": row.get("evaluation") or {},
        }
        case = cases[key]
        qlog = (record.get("query") or {}).get("query_log") or []
        env, view = replay_view(case, qlog)
        full = full_case_for(case)
        ev_re = score_final(full, view, record["final_obj"], qlog)
        record["evaluation"] = ev_re
        records.append(record)
    summary = summarize_arm(records, cases)
    summary["stored_vs_recomputed_mismatches"] = [
        r["case_key"] for r in records
        if (bool(r["_stored_evaluation"].get("correct_completion")) !=
            bool(r["evaluation"].get("correct_completion")))
        or (bool(r["_stored_evaluation"].get(
            "evidence_sufficient_completion")) !=
            bool(r["evaluation"].get("evidence_sufficient_completion")))
    ]
    for record in records:
        record.pop("_stored_evaluation", None)
    compiler_cc = compiler_esc = 0
    compiler_mismatches = []
    for key in sorted(cases):
        row = compiler_rows[key]
        qlog = (row.get("query") or {}).get("query_log") or []
        env, view = replay_view(cases[key], qlog)
        full = full_case_for(cases[key])
        ev = score_final(full, view, row.get("final_obj"), qlog)
        stored = row.get("evaluation") or {}
        if (bool(ev.get("correct_completion")) !=
                bool(stored.get("correct_completion")) or
                bool(ev.get("evidence_sufficient_completion")) !=
                bool(stored.get("evidence_sufficient_completion"))):
            compiler_mismatches.append(key)
        compiler_cc += bool(ev.get("correct_completion"))
        compiler_esc += bool(ev.get("evidence_sufficient_completion"))
    summary["same_view_compiler_cc"] = rate_block(compiler_cc, 100)
    summary["same_view_compiler_esc"] = rate_block(compiler_esc, 100)
    summary["compiler_stored_vs_recomputed_mismatches"] = compiler_mismatches
    # Frozen report-stage timing exists; planner generated tokens were not stored.
    reporter_lat = [float((r["timing"] or {}).get("model_wall_seconds"))
                    for r in records
                    if (r["timing"] or {}).get("model_wall_seconds") is not None]
    reporter_tok = [int((r["timing"] or {}).get("generated_tokens"))
                    for r in records
                    if (r["timing"] or {}).get("generated_tokens") is not None]
    summary["reporter_stage_only"] = {
        "latency_seconds": distribution(reporter_lat),
        "generated_tokens": distribution(reporter_tok),
        "note": ("reporter call only; planner generated-token counts were not "
                 "recorded in the frozen run, so full-episode token totals "
                 "are unavailable for the frozen arm"),
    }
    return summary


def fmt_rate(block, dash_zero_den=True):
    if not block or block.get("n") in (None, 0):
        return "—"
    rate = block.get("rate")
    if rate is None:
        return "—"
    ci = block.get("ci95_exact") or [None, None]
    return (f"{block['x']}/{block['n']} "
            f"({100 * rate:.1f}%; 95% CI {100 * ci[0]:.1f}–{100 * ci[1]:.1f}%)")


def fmt_dist(block):
    if not block:
        return "—"
    return (f"{block['median']:.3f} "
            f"[{block['q1']:.3f}–{block['q3']:.3f}]")


def fmt_dist_tokens(block):
    if not block:
        return "—"
    return f"{block['median']:.1f} [{block['q1']:.1f}–{block['q3']:.1f}]"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default="run_20261211_01")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--skip-baseline", action="store_true")
    args = parser.parse_args()
    run_dir = os.path.join(OUT_ROOT, args.run_id)
    records_dir = os.path.join(run_dir, "records")
    out_dir = args.out_dir or os.path.join(run_dir, "analysis")
    os.makedirs(out_dir, mode=0o700, exist_ok=True)

    cases = load_cases()
    if len(cases) != 100:
        raise RuntimeError(f"formal_case_count:{len(cases)}")
    agent_paths = sorted(
        os.path.join(records_dir, name) for name in os.listdir(records_dir)
        if name.endswith(f"__{ARM_AGENT}.json"))
    compiler_paths = sorted(
        os.path.join(records_dir, name) for name in os.listdir(records_dir)
        if name.endswith(f"__{ARM_COMPILER}.json"))
    if len(agent_paths) != 100 or len(compiler_paths) != 100:
        raise RuntimeError(
            f"record_count agent={len(agent_paths)} compiler={len(compiler_paths)}")

    agent_records = [read_json(path) for path in agent_paths]
    compiler_records = [read_json(path) for path in compiler_paths]
    agent_by_key = {row["case_key"]: row for row in agent_records}
    compiler_by_key = {row["case_key"]: row for row in compiler_records}
    if set(agent_by_key) != set(cases) or set(compiler_by_key) != set(cases):
        raise RuntimeError("case_key_set_mismatch")

    summary = summarize_arm(agent_records, cases)
    compiler_cc = compiler_esc = 0
    compiler_view_complete = 0
    compiler_recompute_mismatches = []
    for key, record in compiler_by_key.items():
        qlog = (record.get("query") or {}).get("query_log") or []
        env, view = replay_view(cases[key], qlog)
        full = full_case_for(cases[key])
        ev = score_final(full, view, record.get("final_obj"), qlog)
        if (bool(ev.get("correct_completion")) !=
                bool((record.get("evaluation") or {}).get(
                    "correct_completion")) or
                bool(ev.get("evidence_sufficient_completion")) !=
                bool((record.get("evaluation") or {}).get(
                    "evidence_sufficient_completion"))):
            compiler_recompute_mismatches.append(key)
        compiler_cc += bool(ev.get("correct_completion"))
        compiler_esc += bool(ev.get("evidence_sufficient_completion"))
        compiler_view_complete += view_completeness(
            cases[key], view)["complete"]

    latency = latency_tokens(summary["per_case"])

    run_meta = read_json(os.path.join(run_dir, "run_meta.json"))
    sentinel_path = os.path.join(run_dir, "PHASE4_SENTINEL.txt")
    sentinel_text = ""
    if os.path.exists(sentinel_path):
        with open(sentinel_path, encoding="utf-8") as stream:
            sentinel_text = stream.read()
    run_manifest_path = os.path.join(run_dir, "PHASE4_RUN_MANIFEST.json")
    run_manifest = (read_json(run_manifest_path)
                    if os.path.exists(run_manifest_path) else None)
    record_sha_ok = None
    if run_manifest:
        listed = {(row["case_key"], row["arm"]): row["sha256"]
                  for row in run_manifest.get("files") or []}
        checked = 0
        mismatches = []
        for key in cases:
            for arm, path in ((ARM_AGENT,
                               os.path.join(records_dir,
                                            f"{key}__{ARM_AGENT}.json")),
                              (ARM_COMPILER,
                               os.path.join(records_dir,
                                            f"{key}__{ARM_COMPILER}.json"))):
                expected = listed.get((key, arm))
                if expected is None or sha256_file(path) != expected:
                    mismatches.append(f"{key}:{arm}")
                checked += 1
        record_sha_ok = {"checked": checked, "mismatches": mismatches}
    model_verification_path = os.path.join(run_dir, "model_verification.json")
    model_verification = (read_json(model_verification_path)
                          if os.path.exists(model_verification_path) else None)

    baseline = None
    if not args.skip_baseline:
        baseline = frozen_baseline(cases)

    table = {
        "analyzer_version": ANALYZER_VERSION,
        "created_utc": now(),
        "posthoc_diagnostic": True,
        "confirmatory": False,
        "run_id": args.run_id,
        "run_meta": run_meta,
        "run_manifest_status": (run_manifest or {}).get("status"),
        "sentinel": sentinel_text,
        "definitions": {
            "system_cc":
                "evaluation.correct_completion on the final object "
                "(model + gates + fallback), N=100",
            "system_esc":
                "evaluation.evidence_sufficient_completion on the final "
                "object, N=100",
            "accepted":
                "final_source == 'model' (parsed and gate-clean), N=100",
            "cc_over_accepted":
                "correct_completion among accepted model reports",
            "raw_core":
                "frozen evaluator on model_obj with gate_results=None; "
                "diagnostic before gate acceptance; denominator = parsed "
                "model objects",
            "parse_cap_failures":
                "model_parse_ok is False, including output-cap hits",
            "gate_rejected_parsed":
                "model_obj is a dict and final_source != 'model'",
            "template_cc":
                "correct_completion among final_source == 'template'",
            "latest_state_view_complete":
                "all available required variables visible and each oracle "
                "latest row visible in the final acquired view",
            "same_view_compiler_cc":
                "frozen compiler on the exact Q_agent final view, N=100",
            "latency_tokens":
                "per-episode sums over planner + reporter backend.generate "
                "calls; includes thinking tokens; excludes load/warmup/query/"
                "gates/evaluator/compiler",
        },
        "thinking_arm": {
            "summary": summary,
            "compiler": {
                "cc": rate_block(compiler_cc, 100),
                "esc": rate_block(compiler_esc, 100),
                "view_complete": rate_block(compiler_view_complete, 100),
                "recompute_mismatches": compiler_recompute_mismatches,
            },
            "latency_tokens": latency,
        },
        "frozen_non_thinking_q_agent_descriptive": baseline,
        "verification": {
            "agent_records": len(agent_records),
            "compiler_records": len(compiler_records),
            "reconciliation_ok": summary["reconciliation"]["ok"],
            "parsed_equals_accepted_plus_gate_rejected":
                summary["parsed"]["x"] == (
                    summary["accepted"]["x"]
                    + summary["gate_rejected_parsed"]),
            "recompute_mismatches": summary["verification"][
                "recompute_mismatches"],
            "compiler_recompute_mismatches": compiler_recompute_mismatches,
            "replay_mismatches": summary["verification"]["replay_mismatches"],
            "episode_calls_consistent":
                summary["verification"]["episode_calls_consistent"],
            "reporter_generated_token_mismatches": summary["verification"][
                "reporter_generated_token_mismatches"],
            "record_sha_check": record_sha_ok,
            "model_files_checked": (
                model_verification or {}).get("files_checked"),
            "model_manifest_digest": (
                model_verification or {}).get("manifest_digest"),
            "baseline_stored_vs_recomputed_mismatches": (
                (baseline or {}).get("stored_vs_recomputed_mismatches")),
        },
    }
    checks = [
        len(agent_records) == 100,
        len(compiler_records) == 100,
        summary["reconciliation"]["ok"],
        summary["parsed"]["x"] == (summary["accepted"]["x"]
                                   + summary["gate_rejected_parsed"]),
        not summary["verification"]["recompute_mismatches"],
        not summary["verification"]["replay_mismatches"],
        summary["verification"]["episode_calls_consistent"],
        not summary["verification"]["reporter_generated_token_mismatches"],
        not compiler_recompute_mismatches,
        (record_sha_ok or {}).get("mismatches") == []
        if record_sha_ok is not None else True,
        (model_verification or {}).get("files_checked") == 13,
        (run_manifest or {}).get("status") == "ok",
        baseline is None
        or not baseline.get("stored_vs_recomputed_mismatches"),
    ]
    table["verification"]["all_checks_passed"] = all(checks)
    table["verification"]["checks"] = checks

    json_path = os.path.join(out_dir, "phase4_table6.json")
    write_json(json_path, table)

    s = summary
    lat = latency["per_episode"]
    lines = []
    lines.append("# Phase 4 — Qwen3-14B-AWQ `Q_agent` with thinking "
                 "(post-hoc diagnostic)")
    lines.append("")
    lines.append(f"- Run: `{args.run_id}`; mode: "
                 f"`{run_meta.get('mode')}`; sentinel status: "
                 f"`{(run_manifest or {}).get('status')}`")
    lines.append(f"- Model: `{run_meta.get('model_id')}`, "
                 f"`enable_thinking=True`, `max_new_tokens=16384`, greedy")
    lines.append(f"- Cohort: frozen formal `{VERSION}`, N=100; prompts, "
                 "3-query budget, gates A–C, fallback, evaluator, and compiler "
                 "unchanged")
    lines.append(f"- Model calls: {(run_manifest or {}).get('model_calls')}; "
                 f"elapsed: {(run_manifest or {}).get('elapsed_seconds')} s")
    lines.append("- This is an exploratory post-hoc diagnostic, not a "
                 "confirmatory or clinical result.")
    lines.append("")
    lines.append("## Table 6. Thinking-arm metrics")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|---|---:|")
    lines.append(f"| End-to-End System CC | {fmt_rate(s['system_cc'])} |")
    lines.append(f"| Gate-Accepted Model Reports | {s['accepted']['x']}/100 |")
    lines.append(f"| CC / Accepted | {fmt_rate(s['accepted_correct'])} |")
    lines.append(f"| Raw Core Pass / Parsed Drafts | "
                 f"{fmt_rate(s['raw_core'])} |")
    lines.append(f"| Parse or Cap Failures | {s['parse_failures']}/100 "
                 f"(output-cap hits {s['output_cap_hits']}) |")
    lines.append(f"| Parsed Gate-Rejected | {s['gate_rejected_parsed']}/100 |")
    lines.append(f"| CC / Fallback Template | "
                 f"{fmt_rate(s['template_correct'])} |")
    lines.append(f"| Latest-State View Complete | "
                 f"{fmt_rate(s['view_complete'])} |")
    lines.append(f"| System ESC | {fmt_rate(s['system_esc'])} |")
    lines.append(f"| Same-View Compiler CC | "
                 f"{fmt_rate(table['thinking_arm']['compiler']['cc'])} |")
    lines.append("")
    lines.append("### Latency and generated tokens per episode")
    lines.append("")
    lines.append("| Quantity | Median [Q1–Q3] | Mean | Min | Max |")
    lines.append("|---|---:|---:|---:|---:|")
    for name, label, fmt in (
        ("total_latency_seconds", "Total generation latency (s)", fmt_dist),
        ("total_generated_tokens", "Total generated tokens",
         fmt_dist_tokens),
        ("planner_latency_seconds", "Planner latency (s)", fmt_dist),
        ("planner_generated_tokens", "Planner generated tokens",
         fmt_dist_tokens),
        ("reporter_latency_seconds", "Reporter latency (s)", fmt_dist),
        ("reporter_generated_tokens", "Reporter generated tokens",
         fmt_dist_tokens),
    ):
        block = lat.get(name)
        if block:
            lines.append(f"| {label} | {fmt(block)} | {block['mean']:.3f} | "
                         f"{block['min']:.3f} | {block['max']:.3f} |")
        else:
            lines.append(f"| {label} | — | — | — | — |")
    lines.append("")
    lines.append(f"- Model calls per episode: "
                 f"{latency['model_calls_per_episode_histogram']}")
    lines.append(f"- Episode output-cap hits: "
                 f"{latency['episode_output_cap_hits_total']}; unclosed "
                 f"thinking calls: {latency['thinking_unclosed_calls_total']}")
    lines.append(f"- {latency['latency_definition']}")
    lines.append(f"- {latency['token_definition']}")
    lines.append("")
    lines.append("## Accounting and integrity")
    lines.append("")
    lines.append(f"- Final source: `{s['final_source']}`")
    reconciliation_n = s["reconciliation"][
        "accepted_plus_gate_rejected_parsed_plus_parse_failures"]
    lines.append(f"- Reconciliation accepted + gate-rejected parsed + "
                 f"parse/cap = {reconciliation_n}/100")
    lines.append(f"- Planner parse failures: {s['planner_parse_failures']}")
    lines.append(f"- Gate trigger counts: `{s['gate_trigger_counts']}`")
    lines.append(f"- Raw component passes: `{s['raw_component_passes']}`")
    lines.append(f"- All analyzer checks passed: "
                 f"`{table['verification']['all_checks_passed']}`")
    lines.append("")
    if baseline:
        b = baseline
        lat_b = b["reporter_stage_only"]
        lines.append("## Descriptive comparison: frozen non-thinking "
                     "Q_agent-14B")
        lines.append("")
        lines.append("Re-scored from the frozen stored records with the same "
                     "evaluator, gate re-run, and view-completeness definition. "
                     "No new model calls. This comparison is descriptive.")
        lines.append("")
        lines.append("| Metric | Non-thinking (frozen) | Thinking "
                     "(post-hoc) |")
        lines.append("|---|---:|---:|")
        rows = [
            ("End-to-End System CC", fmt_rate(b["system_cc"]),
             fmt_rate(s["system_cc"])),
            ("Gate-Accepted Model Reports", f"{b['accepted']['x']}/100",
             f"{s['accepted']['x']}/100"),
            ("CC / Accepted", fmt_rate(b["accepted_correct"]),
             fmt_rate(s["accepted_correct"])),
            ("Raw Core Pass / Parsed", fmt_rate(b["raw_core"]),
             fmt_rate(s["raw_core"])),
            ("Parse or Cap Failures", f"{b['parse_failures']}/100 "
             f"(caps {b['output_cap_hits']})",
             f"{s['parse_failures']}/100 (caps {s['output_cap_hits']})"),
            ("Parsed Gate-Rejected", f"{b['gate_rejected_parsed']}/100",
             f"{s['gate_rejected_parsed']}/100"),
            ("CC / Fallback Template", fmt_rate(b["template_correct"]),
             fmt_rate(s["template_correct"])),
            ("Latest-State View Complete", fmt_rate(b["view_complete"]),
             fmt_rate(s["view_complete"])),
            ("System ESC", fmt_rate(b["system_esc"]),
             fmt_rate(s["system_esc"])),
            ("Same-View Compiler CC", fmt_rate(b["same_view_compiler_cc"]),
             fmt_rate(table["thinking_arm"]["compiler"]["cc"])),
        ]
        for row in rows:
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")
        lines.append(f"- Frozen reporter-stage latency: "
                     f"{fmt_dist(lat_b['latency_seconds'])} s; generated "
                     f"tokens: {fmt_dist_tokens(lat_b['generated_tokens'])} "
                     "(report call only).")
        lines.append(f"- {lat_b['note']}.")
        lines.append("")
    lines.append("## Files")
    lines.append("")
    lines.append(f"- Machine-readable: `{os.path.relpath(json_path, run_dir)}`")
    lines.append(f"- Run manifest: `PHASE4_RUN_MANIFEST.json`")
    lines.append(f"- Model verification: `model_verification.json`")
    lines.append("")
    md_path = os.path.join(out_dir, "phase4_table6.md")
    with open(md_path, "w", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")
    os.chmod(md_path, 0o600)

    print(f"wrote {json_path}")
    print(f"wrote {md_path}")
    print(f"checks_passed={table['verification']['all_checks_passed']}")
    if not table["verification"]["all_checks_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()