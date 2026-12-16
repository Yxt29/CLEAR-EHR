#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Formal active-query run (9 arms, N=100).

Arms:
  T_initial, T_full, T_fixed, T_rule
  D_initial, E_initial
  Q_agent, Q_compiler (shares the Q_agent planner run and final view),
  Q_nogap

`Q_compiler` is a deterministic evidence compiler on the Q_agent acquired view;
it uses no additional model call and is a diagnostic/reference arm, not one of
the three confirmatory comparisons.

Only local inference.  No training, no external API.  Oracle rows/status are
used by the evaluator only.  Raw model text is written mode-0600; logs contain
counts, case keys and gate codes only.  Sensitive indices are never read here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timedelta, timezone

BASE = "/root/resp_evidence_agent_20261103_01/08_query_env_20261105_01"
REPO = "/root/resp_evidence_agent_20261103_01"
VERSION = "query_formal_v1_20261105_02"
CASES = os.path.join(BASE, VERSION, "cases")
DEV_CASES = os.path.join(BASE, "query_dev_v2_20261105_01", "cases")
RUN_VERSION = "query_formal_run_v1_20261105_01"
RUN_DIR = os.path.join(BASE, "runs", RUN_VERSION)
OUT_DIR = os.path.join(RUN_DIR, "outputs")
LOG_DIR = os.path.join(RUN_DIR, "logs")
SENTINEL = os.path.join(RUN_DIR, "QUERY_FORMAL_RUN_SENTINEL_20261105_01.txt")
RUN_LOG = os.path.join(LOG_DIR, "run.log")
INPUT_MANIFEST = os.path.join(BASE, "QUERY_FORMAL_RUN_INPUTS_20261105_01.sha256")
COHORT_MANIFEST = os.path.join(
    BASE, VERSION, "QUERY_FORMAL_CASE_MANIFEST_20261105_02.txt")
PREREG = os.path.join(
    REPO, "09_query_prereg_20261105_02", "QUERY_PREREG_FROZEN_20261105_02.md")
V4_BASE = os.path.join(REPO, "04_pilot", "runner_v4_20261105")

sys.path.insert(0, BASE)
sys.path.insert(0, V4_BASE)
from backend_qwen3_14b_v4_20261105 import MAX_NEW_TOKENS, QwenBackend  # noqa: E402
from systems_v4_20261105 import run_gated, run_template  # noqa: E402
from query_env_20261105_02 import (  # noqa: E402
    QueryEnvironment, REQUIRED_VARS, VALID_VARIABLES,
)
from query_compiler_20261105_01 import COMPILER_VERSION, run_compiler  # noqa: E402
from run_query_pilot_v3_20261105_01 import (  # noqa: E402
    append_report, base_record, evaluate, fixed_chunks_policy,
    gap_rule_policy, model_report, planner_loop,
)

ARMS = ("T_initial", "T_full", "T_fixed", "T_rule",
        "D_initial", "E_initial", "Q_agent", "Q_compiler", "Q_nogap")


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


def verify_manifest(path, base_dir, expected_count=None):
    if not os.path.exists(path):
        raise RuntimeError(f"manifest_missing:{path}")
    checked = 0
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            line = line.rstrip("\n")
            if not line:
                continue
            expected, rel = line.split("  ", 1)
            file_path = os.path.join(base_dir, rel)
            if sha256_file(file_path) != expected:
                raise RuntimeError(f"input_hash_mismatch:{rel}")
            checked += 1
    if expected_count is not None and checked != expected_count:
        raise RuntimeError(f"manifest_count_mismatch:{checked}!={expected_count}")
    return checked


def verify_inputs():
    checked = verify_manifest(INPUT_MANIFEST, REPO)
    cohort_checked = verify_manifest(COHORT_MANIFEST, BASE, expected_count=102)
    return {
        "input_manifest": INPUT_MANIFEST,
        "input_manifest_sha256": sha256_file(INPUT_MANIFEST),
        "input_files": checked,
        "cohort_manifest": COHORT_MANIFEST,
        "cohort_manifest_sha256": sha256_file(COHORT_MANIFEST),
        "cohort_files": cohort_checked,
        "prereg": PREREG,
        "prereg_sha256": sha256_file(PREREG),
    }


def verify_case(case):
    if not case.get("formal_evaluation") or case.get("development_only"):
        raise RuntimeError(f"case_not_formal:{case.get('case_key')}")
    cutoff = datetime.fromisoformat(case["cutoff"])
    landmark = int(case["landmark_hours"])
    start = cutoff - timedelta(hours=landmark)
    full = case["full_evidence"]
    initial = case["initial_evidence"]
    full_ids = {row["evidence_id"] for row in full}
    if len(full_ids) != len(full):
        raise RuntimeError(f"duplicate_evidence_id:{case['case_key']}")
    if not {row["evidence_id"] for row in initial} <= full_ids:
        raise RuntimeError(f"initial_not_subset:{case['case_key']}")
    for row in full + initial:
        if row["variable"] not in VALID_VARIABLES:
            raise RuntimeError(f"unknown_variable:{case['case_key']}")
        charttime = datetime.fromisoformat(row["time"])
        availability = datetime.fromisoformat(row["availability_time"])
        if charttime < start or charttime > cutoff:
            raise RuntimeError(f"charttime_outside_window:{case['case_key']}")
        if availability > cutoff:
            raise RuntimeError(f"availability_after_cutoff:{case['case_key']}")
    policy = case.get("query_policy") or {}
    if policy.get("max_queries") != 3 or policy.get("max_rows_per_query") != 10:
        raise RuntimeError(f"query_policy_changed:{case['case_key']}")
    if policy.get("max_total_rows") != 30 or policy.get("max_variables_per_query") != 3:
        raise RuntimeError(f"query_policy_changed:{case['case_key']}")
    if policy.get("row_selection") != "endpoints":
        raise RuntimeError(f"query_policy_changed:{case['case_key']}")


def load_cases(cases_dir, limit=None):
    cases = []
    for name in sorted(os.listdir(cases_dir)):
        if name.endswith(".json"):
            with open(os.path.join(cases_dir, name), encoding="utf-8") as stream:
                cases.append(json.load(stream))
    if limit:
        cases = cases[:limit]
    return cases


def compile_record(case, result, evaluation, qsummary, planner):
    record = base_record(case, "Q_compiler", result, evaluation, qsummary,
                         timing={}, planner=planner)
    record["model_parse_ok"] = None
    record["model_error"] = None
    record["compiler_version"] = COMPILER_VERSION
    record["development_only"] = False
    record["formal_evaluation"] = True
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if args.smoke and not args.limit:
        raise SystemExit("--smoke requires --limit")
    if not args.smoke and args.limit:
        raise SystemExit("--limit requires --smoke; the frozen run uses all cases")

    global CASES, RUN_VERSION, RUN_DIR, OUT_DIR, LOG_DIR, SENTINEL, RUN_LOG
    cases_dir = CASES
    if args.smoke:
        cases_dir = DEV_CASES
        RUN_VERSION = "query_formal_runner_dev_smoke_20261105_02"
        RUN_DIR = os.path.join(BASE, "runs", RUN_VERSION)
        OUT_DIR = os.path.join(RUN_DIR, "outputs")
        LOG_DIR = os.path.join(RUN_DIR, "logs")
        SENTINEL = os.path.join(
            RUN_DIR, "QUERY_FORMAL_RUN_SMOKE_SENTINEL_20261105_02.txt")
        RUN_LOG = os.path.join(LOG_DIR, "run.log")
    if os.path.exists(RUN_DIR):
        raise SystemExit(f"run_dir_not_empty:{RUN_VERSION}")
    os.makedirs(OUT_DIR)
    os.makedirs(LOG_DIR)
    os.chmod(OUT_DIR, 0o700)
    os.chmod(LOG_DIR, 0o700)
    open(RUN_LOG, "a", encoding="utf-8").close()
    os.chmod(RUN_LOG, 0o600)

    cases = load_cases(cases_dir, limit=args.limit or None)
    rotations = [case.get("case_key") for case in cases]
    if len(set(rotations)) != len(rotations):
        raise SystemExit("duplicate_case_key")
    log(f"start run_version={RUN_VERSION} cases={len(cases)} arms=9 "
        f"cohort={VERSION}")
    log("formal_evaluation=true; programmatic_labels=true; no_clinical_signoff=true")
    try:
        inputs = verify_inputs()
        log(f"inputs_verified files={inputs['input_files']} "
            f"cohort_files={inputs['cohort_files']} "
            f"prereg_sha256={inputs['prereg_sha256']}")
        if not args.smoke:
            if len(cases) != 100:
                raise RuntimeError(f"formal_case_count:{len(cases)}")
            for case in cases:
                verify_case(case)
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
        manifest.update({
            "run_version": RUN_VERSION,
            "cohort_version": VERSION,
            "input_manifest": inputs,
            "input_manifest_sha256": inputs["input_manifest_sha256"],
            "prereg_sha256": inputs["prereg_sha256"],
            "compiler_version": COMPILER_VERSION,
            "arms": list(ARMS),
        })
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
                evaluation, qsummary = evaluate(env, full_case, view, result,
                                                initial_env)
                record = base_record(case, arm, result, evaluation, qsummary,
                                     oracle_arm=(arm == "T_full"))
                record["development_only"] = False
                record["formal_evaluation"] = True
                append_report(record, reports_path, OUT_DIR)
                count += 1
                log(f"case={case['case_key']} arm={arm} "
                    f"source={result['final_source']} "
                    f"status={evaluation['status']} "
                    f"oracle={evaluation['oracle_status']} "
                    f"cc={int(evaluation['correct_completion'])} "
                    f"queries={qsummary['n_queries']}")

            # D_initial and E_initial share one model generation.
            initial_model_result, initial_timing = model_report(
                backend, initial_case, "D_initial")
            if initial_timing["final_prompt_tokens"] > 20000:
                raise RuntimeError("prompt_over_20000")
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
                evaluation, qsummary = evaluate(initial_env, full_case,
                                                initial_case, result, initial_env)
                record = base_record(case, arm, result, evaluation, qsummary,
                                     timing=initial_timing)
                record["development_only"] = False
                record["formal_evaluation"] = True
                append_report(record, reports_path, OUT_DIR)
                count += 1
                log(f"case={case['case_key']} arm={arm} "
                    f"source={result['final_source']} "
                    f"status={evaluation['status']} "
                    f"oracle={evaluation['oracle_status']} "
                    f"cc={int(evaluation['correct_completion'])} "
                    f"fallback={int(result['fallback_applied'])}")

            # Q_agent planner and Q_compiler share the exact same view.
            env = QueryEnvironment(case)
            planner = planner_loop(backend, env, include_gap=True)
            if any(int(round_.get("prompt_tokens") or 0) > 20000
                   for round_ in planner["planner_rounds"]):
                raise RuntimeError("planner_prompt_over_20000")
            view = env.report_case()
            q_result, q_timing = model_report(backend, view, "Q_agent")
            if q_timing["final_prompt_tokens"] > 20000:
                raise RuntimeError("prompt_over_20000")
            evaluation, qsummary = evaluate(env, full_case, view, q_result,
                                            initial_env)
            record = base_record(case, "Q_agent", q_result, evaluation, qsummary,
                                 timing=q_timing, planner=planner)
            record["development_only"] = False
            record["formal_evaluation"] = True
            append_report(record, reports_path, OUT_DIR)
            count += 1
            log(f"case={case['case_key']} arm=Q_agent "
                f"source={q_result['final_source']} "
                f"status={evaluation['status']} "
                f"oracle={evaluation['oracle_status']} "
                f"cc={int(evaluation['correct_completion'])} "
                f"queries={qsummary['n_queries']} "
                f"planner_parse_fail={planner['planner_parse_failures']}")

            compiler_result = run_compiler(view, query_log=env.query_log())
            c_eval, c_qsummary = evaluate(env, full_case, view,
                                          compiler_result, initial_env)
            c_record = compile_record(case, compiler_result, c_eval,
                                      c_qsummary, planner)
            append_report(c_record, reports_path, OUT_DIR)
            count += 1
            log(f"case={case['case_key']} arm=Q_compiler "
                f"source={compiler_result['final_source']} "
                f"status={c_eval['status']} "
                f"oracle={c_eval['oracle_status']} "
                f"cc={int(c_eval['correct_completion'])} "
                f"queries={c_qsummary['n_queries']}")

            # Q_nogap planner and report.
            env = QueryEnvironment(case)
            planner_ng = planner_loop(backend, env, include_gap=False)
            if any(int(round_.get("prompt_tokens") or 0) > 20000
                   for round_ in planner_ng["planner_rounds"]):
                raise RuntimeError("planner_prompt_over_20000")
            view_ng = env.report_case()
            ng_result, ng_timing = model_report(backend, view_ng, "Q_nogap")
            if ng_timing["final_prompt_tokens"] > 20000:
                raise RuntimeError("prompt_over_20000")
            ng_eval, ng_qsummary = evaluate(env, full_case, view_ng, ng_result,
                                            initial_env)
            ng_record = base_record(case, "Q_nogap", ng_result, ng_eval,
                                    ng_qsummary, timing=ng_timing,
                                    planner=planner_ng)
            ng_record["development_only"] = False
            ng_record["formal_evaluation"] = True
            append_report(ng_record, reports_path, OUT_DIR)
            count += 1
            log(f"case={case['case_key']} arm=Q_nogap "
                f"source={ng_result['final_source']} "
                f"status={ng_eval['status']} "
                f"oracle={ng_eval['oracle_status']} "
                f"cc={int(ng_eval['correct_completion'])} "
                f"queries={ng_qsummary['n_queries']} "
                f"planner_parse_fail={planner_ng['planner_parse_failures']}")
        except Exception as exc:
            log(f"case_runtime_failure case={case['case_key']} "
                f"error={type(exc).__name__}")
            runtime_failure = f"{type(exc).__name__}:{case['case_key']}"
            break

    status = "ok" if runtime_failure is None else "runtime_failure"
    model_calls = None
    if runtime_failure is None:
        planner_rounds = 0
        with open(reports_path, encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("arm") in ("Q_agent", "Q_nogap"):
                    planner_rounds += len(
                        (row.get("planner") or {}).get("planner_rounds") or [])
        model_calls = len(cases) * 3 + planner_rounds
    with open(SENTINEL, "w", encoding="utf-8") as stream:
        stream.write(f"status={status}\nreports={count}\narms=9\n"
                     f"cases={len(cases)}\nrun_version={RUN_VERSION}\n"
                     f"prereg_sha256={inputs['prereg_sha256']}\n"
                     f"cohort_manifest_sha256={inputs['cohort_manifest_sha256']}\n"
                     f"compiler_version={COMPILER_VERSION}\n")
        if model_calls is not None:
            stream.write(f"model_calls={model_calls}\n")
        if runtime_failure:
            stream.write(f"failure={runtime_failure}\n")
    os.chmod(SENTINEL, 0o600)
    log(f"finished status={status} reports={count} model_calls={model_calls}")
    if runtime_failure:
        sys.exit(2)


if __name__ == "__main__":
    main()