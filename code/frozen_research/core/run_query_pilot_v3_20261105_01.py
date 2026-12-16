#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Active-query pilot v3: budgeted endpoint retrieval with absence justification.

v3 adds an evaluator that requires a full-window zero-result query for every
truly absent required variable before a ``missing_data`` declaration counts as
correct.  The planner prompt states the same rule.  The environment and budget
are unchanged from v2.

Arms (30 development cases):
  T_initial  template on the initial recent-window ledger (no query)
  T_full     template on the oracle full ledger (retrieval upper bound, not deployable)
  T_fixed    template after a fixed three-chunk variable schedule over the full window
  T_rule     template after a deterministic gap-driven query rule
  D_initial  ungated 14B report on the initial ledger
  E_initial  gated 14B report + template fallback on the initial ledger
  Q_agent    gap-aware planner -> queries -> gated 14B report + fallback
  Q_nogap    planner without the gap report -> queries -> gated 14B report + fallback

Only local inference.  No training, no external API.  Oracle rows/status are
used by the evaluator only.  Raw model text is written mode-0600; logs contain
counts, case keys and gate codes only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone

BASE = "/root/resp_evidence_agent_20261103_01/08_query_env_20261105_01"
VERSION = "query_dev_v2_20261105_01"
CASES = os.path.join(BASE, VERSION, "cases")
RUN_VERSION = "query_pilot_v3_20261105_01"
RUN_DIR = os.path.join(BASE, "runs", RUN_VERSION)
OUT_DIR = os.path.join(RUN_DIR, "outputs")
LOG_DIR = os.path.join(RUN_DIR, "logs")
SENTINEL = os.path.join(RUN_DIR, "QUERY_PILOT_V3_SENTINEL_20261105_01.txt")
RUN_LOG = os.path.join(LOG_DIR, "run.log")
INPUT_MANIFEST = os.path.join(BASE, "QUERY_PILOT_V3_INPUTS_20261105_01.sha256")
V4_BASE = "/root/resp_evidence_agent_20261103_01/04_pilot/runner_v4_20261105"

sys.path.insert(0, BASE)
sys.path.insert(0, V4_BASE)
from backend_qwen3_14b_v4_20261105 import MAX_NEW_TOKENS, QwenBackend  # noqa: E402
from gates_v4_20261105 import gate_b_structural, run_gates  # noqa: E402
from prompt_schema_v4_20261105 import (  # noqa: E402
    PROMPT_VERSION, extract_json, select_rows,
)
from systems_v4_20261105 import run_direct, run_gated, run_template  # noqa: E402
from query_env_20261105_02 import (  # noqa: E402
    QueryEnvironment, REQUIRED_VARS, VALID_VARIABLES,
)
from query_prompt_20261105_03 import (  # noqa: E402
    QUERY_PROMPT_VERSION, build_query_messages,
)
from evaluate_query_20261105_02 import evaluate_case, query_summary  # noqa: E402


def now():
    return datetime.now(timezone.utc).isoformat()


def log(message):
    line = f"[{now()}] {message}"
    print(line, flush=True)
    with open(RUN_LOG, "a", encoding="utf-8") as stream:
        stream.write(line + "\n")


def write_json(path, payload):
    with open(path, "w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True)
    os.chmod(path, 0o600)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_inputs():
    if not os.path.exists(INPUT_MANIFEST):
        raise RuntimeError("input_manifest_missing")
    checked = 0
    with open(INPUT_MANIFEST, encoding="utf-8") as stream:
        for line in stream:
            line = line.rstrip("\n")
            if not line:
                continue
            expected, rel = line.split("  ", 1)
            path = os.path.join("/root/resp_evidence_agent_20261103_01", rel)
            if sha256_file(path) != expected:
                raise RuntimeError(f"input_hash_mismatch:{rel}")
            checked += 1
    return {"manifest": INPUT_MANIFEST,
            "manifest_sha256": sha256_file(INPUT_MANIFEST),
            "checked_files": checked}


def load_cases(limit=None):
    cases = []
    for name in sorted(os.listdir(CASES)):
        if name.endswith(".json"):
            with open(os.path.join(CASES, name), encoding="utf-8") as stream:
                cases.append(json.load(stream))
    if limit:
        cases = cases[:limit]
    return cases


def fixed_chunks_policy(env):
    """Fixed, gap-blind schedule: three variable chunks over the full window."""
    chunks = (["resp_rate", "spo2", "fio2"],
              ["pf_ratio", "pco2", "ph"],
              ["po2"])
    for chunk in chunks:
        if len(env.query_log()) >= env.max_queries:
            break
        env.query(chunk, env.landmark_hours, 0)
    return env.query_log()


def _chunks(items, size):
    return [items[i:i + size] for i in range(0, len(items), size)]


def gap_rule_policy(env):
    """Deterministic gap-driven rule.  Uses only the visible gap report."""
    report = env.gap_report()
    landmark = env.landmark_hours
    size = env.max_variables
    missing = list(report["missing_required_in_view"])
    for chunk in _chunks(missing, size):
        if len(env.query_log()) >= env.max_queries:
            return env.query_log()
        env.query(chunk, landmark, 0)
    # Extend history for required variables that currently have <2 points.
    report = env.gap_report()
    missing_now = set(report["missing_required_in_view"])
    need_history = [name for name in REQUIRED_VARS
                    if name in report["visible_variables"]
                    and name not in report["required_with_ge2_points"]
                    and name not in missing_now]
    for chunk in _chunks(need_history, size):
        if len(env.query_log()) >= env.max_queries:
            return env.query_log()
        env.query(chunk, landmark, 0)
    # Conflict needs the two most recent rows of the dominant repeated variable.
    if len(env.query_log()) < env.max_queries:
        env.query(["resp_rate"], landmark, 0)
    return env.query_log()


def model_report(backend, case, arm):
    messages, rows, omitted, tokens = select_rows(case, backend.tokenizer,
                                                  allow_truncation=False)
    started = time.perf_counter()
    model_result = backend.generate(messages)
    latency = time.perf_counter() - started
    timing = {
        "prompt_tokens": int(model_result.get("prompt_tokens") or 0),
        "prompt_rows_kept": len(rows),
        "prompt_rows_omitted": int(omitted),
        "generated_tokens": int(model_result.get("generated_tokens") or 0),
        "hit_output_cap": bool(model_result.get("hit_output_cap")),
        "model_wall_seconds": round(latency, 3),
        "final_prompt_tokens": int(tokens),
    }
    result = run_direct(case, model_result) if arm.startswith("D_") \
        else run_gated(case, model_result)
    return result, timing


def planner_loop(backend, env, include_gap):
    history = []
    rounds = []
    parse_failures = 0
    for step in range(env.max_queries):
        if env.max_queries - len(env.query_log()) <= 0:
            break
        messages = build_query_messages(env, history, include_gap=include_gap)
        started = time.perf_counter()
        model_result = backend.generate(messages)
        latency = time.perf_counter() - started
        obj = extract_json(model_result.get("raw", ""))
        action = obj.get("action") if isinstance(obj, dict) else None
        rounds.append({
            "round": step + 1,
            "action": action,
            "parse_ok": isinstance(obj, dict),
            "hit_output_cap": bool(model_result.get("hit_output_cap")),
            "latency_seconds": round(latency, 3),
            "prompt_tokens": int(model_result.get("prompt_tokens") or 0),
        })
        if not isinstance(obj, dict) or action is None:
            parse_failures += 1
            break
        if action == "final":
            break
        if action != "query":
            parse_failures += 1
            break
        variables = obj.get("variables")
        start = obj.get("start_hours_ago")
        end = obj.get("end_hours_ago")
        result = env.query(variables, start, end)
        history.append({
            "round": step + 1,
            "variables": variables if isinstance(variables, list) else [],
            "start_hours_ago": start,
            "end_hours_ago": end,
            "ok": result["ok"],
            "error": result["error"],
            "n_matched": result.get("n_matched", 0),
            "n_returned": result.get("n_returned", 0),
            "n_new_rows": len(result["new_rows"]),
            "queries_remaining": result["queries_remaining"],
        })
    return {
        "planner_rounds": rounds,
        "planner_parse_failures": parse_failures,
        "history": history,
        "include_gap": include_gap,
        "planner_prompt_version": QUERY_PROMPT_VERSION,
    }


def evaluate(final_env, full_case, final_case, result, initial_env=None):
    qsummary = query_summary(final_env)
    gate_results = run_gates(final_case, result["final_obj"]) \
        if isinstance(result.get("final_obj"), dict) else None
    evaluation = evaluate_case(full_case, final_case, result["final_obj"],
                               gate_results=gate_results,
                               query_log=qsummary["query_log"])
    return evaluation, qsummary


def base_record(case, arm, result, evaluation, qsummary, timing=None,
                planner=None, oracle_arm=False):
    return {
        "case_key": case["case_key"],
        "case_id": case["case_id"],
        "task_id": case["task_id"],
        "gap_type": case["gap"]["gap_type"],
        "landmark_hours": int(case["landmark_hours"]),
        "arm": arm,
        "final_source": result["final_source"],
        "fallback_applied": bool(result["fallback_applied"]),
        "triggered_gates": list(result["triggered_gates"]),
        "pre_fallback_error": result["pre_fallback_error"],
        "template_only": bool(result["template_only"]),
        "model_parse_ok": result.get("model_obj") is not None,
        "model_error": result.get("model_error"),
        "gate_results": [item.as_dict() for item in result.get("gate_results", [])],
        "evaluation": evaluation,
        "query": qsummary,
        "planner": planner,
        "timing": timing or {},
        "oracle_retrieval_arm": oracle_arm,
        "final_obj": result["final_obj"],
        "model_obj": result.get("model_obj"),
        "model_raw": result.get("model_raw", ""),
        "development_only": True,
        "programmatic_reference_labels": True,
        "clinical_signoff": False,
    }


def append_report(record, reports_path, out_dir):
    path = os.path.join(out_dir, f"{record['case_key']}__{record['arm']}.json")
    write_json(path, record)
    with open(reports_path, "a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if bool(args.limit) != bool(args.smoke):
        raise SystemExit("--limit requires --smoke; frozen run uses neither")

    global RUN_VERSION, RUN_DIR, OUT_DIR, LOG_DIR, SENTINEL, RUN_LOG
    if args.smoke:
        RUN_VERSION = "query_pilot_v3_smoke_20261105_01"
        RUN_DIR = os.path.join(BASE, "runs", RUN_VERSION)
        OUT_DIR = os.path.join(RUN_DIR, "outputs")
        LOG_DIR = os.path.join(RUN_DIR, "logs")
        SENTINEL = os.path.join(RUN_DIR, "QUERY_PILOT_V3_SENTINEL_20261105_01.txt")
        RUN_LOG = os.path.join(LOG_DIR, "run.log")
    if os.path.exists(RUN_DIR):
        raise SystemExit(f"run_dir_not_empty:{RUN_VERSION}")
    os.makedirs(OUT_DIR)
    os.makedirs(LOG_DIR)
    os.chmod(OUT_DIR, 0o700)
    os.chmod(LOG_DIR, 0o700)
    open(RUN_LOG, "a", encoding="utf-8").close()
    os.chmod(RUN_LOG, 0o600)

    cases = load_cases(limit=args.limit or None)
    log(f"start run_version={RUN_VERSION} cases={len(cases)} arms=8")
    log("development_pilot=true; programmatic_labels=true; no_clinical_signoff=true")
    try:
        inputs = verify_inputs()
        log(f"inputs_verified files={inputs['checked_files']} "
            f"manifest_sha256={inputs['manifest_sha256']}")
    except Exception as exc:
        log(f"input_verification_failed error={type(exc).__name__}:{exc}")
        with open(SENTINEL, "w", encoding="utf-8") as stream:
            stream.write("status=input_verification_failed\n")
        os.chmod(SENTINEL, 0o600)
        raise

    try:
        if MAX_NEW_TOKENS != 4096:
            raise RuntimeError("max_new_tokens_not_4096")
        backend = QwenBackend(max_new_tokens=MAX_NEW_TOKENS)
        backend.load()
        warm = backend.warmup()
        log(f"backend_loaded load_seconds={backend.load_seconds:.3f} "
            f"warmup_seconds={warm['warmup_seconds']:.3f}")
        manifest = backend.describe()
        manifest.update({"run_version": RUN_VERSION,
                         "version": VERSION,
                         "input_manifest": inputs,
                         "prompt_version": PROMPT_VERSION,
                         "query_prompt_version": QUERY_PROMPT_VERSION})
        write_json(os.path.join(RUN_DIR, "backend_manifest.json"), manifest)
    except Exception as exc:
        log(f"backend_load_failed error={type(exc).__name__}:{exc}")
        with open(SENTINEL, "w", encoding="utf-8") as stream:
            stream.write("status=backend_load_failed\n")
        os.chmod(SENTINEL, 0o600)
        raise

    reports_path = os.path.join(RUN_DIR, "reports.jsonl")
    open(reports_path, "a", encoding="utf-8").close()
    os.chmod(reports_path, 0o600)
    count = 0
    runtime_failure = None
    for case in cases:
        try:
            initial_env = QueryEnvironment(case)
            initial_case = initial_env.report_case()
            full_env = QueryEnvironment(case)
            full_env.visible_ids = {row["evidence_id"] for row in full_env.full_rows}
            full_case = full_env.oracle_case()
            full_case["oracle_status"] = full_env.oracle_status()[0]

            # Template arms.
            for arm, policy in (("T_initial", None),
                                ("T_full", "full"),
                                ("T_fixed", fixed_chunks_policy),
                                ("T_rule", gap_rule_policy)):
                env = QueryEnvironment(case)
                if policy == "full":
                    env.visible_ids = {row["evidence_id"] for row in env.full_rows}
                elif policy:
                    policy(env)
                view = env.report_case()
                result = run_template(view)
                evaluation, qsummary = evaluate(env, full_case, view, result, initial_env)
                record = base_record(case, arm, result, evaluation, qsummary,
                                     oracle_arm=(arm == "T_full"))
                append_report(record, reports_path, OUT_DIR)
                count += 1
                log(f"case={case['case_key']} arm={arm} source={result['final_source']} "
                    f"status={evaluation['status']} oracle={evaluation['oracle_status']} "
                    f"cc={int(evaluation['correct_completion'])} "
                    f"queries={qsummary['n_queries']}")

            # Shared generation for D_initial and E_initial.
            initial_model_result, initial_timing = model_report(
                backend, initial_case, "D_initial")
            # model_report ran run_direct; recover the raw model_result for E.
            # Re-generate is forbidden, so E must be built from the same object.
            # run_direct stores the parsed object and raw text; run_gated needs the
            # original model_result dict.  Reconstruct it without a model call.
            shared_model_result = {
                "obj": initial_model_result.get("model_obj"),
                "raw": initial_model_result.get("model_raw", ""),
                "error": initial_model_result.get("model_error"),
                "prompt_tokens": initial_timing["prompt_tokens"],
                "generated_tokens": initial_timing["generated_tokens"],
                "hit_output_cap": initial_timing["hit_output_cap"],
            }
            e_result = run_gated(initial_case, shared_model_result)
            for arm, result in (("D_initial", initial_model_result),
                                ("E_initial", e_result)):
                evaluation, qsummary = evaluate(initial_env, full_case, initial_case,
                                                result, initial_env)
                record = base_record(case, arm, result, evaluation, qsummary,
                                     timing=initial_timing)
                append_report(record, reports_path, OUT_DIR)
                count += 1
                log(f"case={case['case_key']} arm={arm} source={result['final_source']} "
                    f"status={evaluation['status']} oracle={evaluation['oracle_status']} "
                    f"cc={int(evaluation['correct_completion'])} "
                    f"fallback={int(result['fallback_applied'])}")

            # Planner arms.
            for arm, include_gap in (("Q_agent", True), ("Q_nogap", False)):
                env = QueryEnvironment(case)
                planner = planner_loop(backend, env, include_gap=include_gap)
                view = env.report_case()
                result, timing = model_report(backend, view, arm)
                evaluation, qsummary = evaluate(env, full_case, view, result, initial_env)
                record = base_record(case, arm, result, evaluation, qsummary,
                                     timing=timing, planner=planner)
                append_report(record, reports_path, OUT_DIR)
                count += 1
                log(f"case={case['case_key']} arm={arm} source={result['final_source']} "
                    f"status={evaluation['status']} oracle={evaluation['oracle_status']} "
                    f"cc={int(evaluation['correct_completion'])} "
                    f"queries={qsummary['n_queries']} "
                    f"planner_parse_fail={planner['planner_parse_failures']}")
        except Exception as exc:
            log(f"case_runtime_failure case={case['case_key']} "
                f"error={type(exc).__name__}")
            runtime_failure = f"{type(exc).__name__}:{case['case_key']}"
            break

    status = "ok" if runtime_failure is None else "runtime_failure"
    with open(SENTINEL, "w", encoding="utf-8") as stream:
        stream.write(f"status={status}\nreports={count}\narms=8\n"
                     f"cases={len(cases)}\nrun_version={RUN_VERSION}\n")
        if runtime_failure:
            stream.write(f"failure={runtime_failure}\n")
    os.chmod(SENTINEL, 0o600)
    log(f"finished status={status} reports={count}")
    if runtime_failure:
        sys.exit(2)


if __name__ == "__main__":
    main()