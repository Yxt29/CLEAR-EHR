#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Exploratory cross-family run on the frozen 100-case formal cohort.

Models:
  deepseek  -> deepseek-ai/DeepSeek-R1-Distill-Llama-8B (Llama backbone, R1 distill)
  qwen3_8b  -> Qwen/Qwen3-8B (same-size Qwen control)

Arms per model:
  D_initial_<short>, E_initial_<short>, Q_agent_<short>, Q_compiler_<short>

D/E share one generation.  Q_compiler_<short> is deterministic on the
Q_agent_<short> view and makes no additional model call.

Only local inference.  No training, no external API.  Raw model text and
per-case reports are mode-0600; logs contain counts, case keys, arm names,
source labels and gate codes only.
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
RUN_VERSION = None
RUN_DIR = None
OUT_DIR = None
LOG_DIR = None
SENTINEL = None
RUN_LOG = None
SENTINEL_NAME = "QUERY_CROSSFAMILY_SENTINEL_20261111_01.txt"
SMOKE_SENTINEL_NAME = "QUERY_CROSSFAMILY_SMOKE_SENTINEL_20261111_01.txt"
INPUT_MANIFEST = os.path.join(BASE, "QUERY_FORMAL_RUN_INPUTS_20261105_01.sha256")
COHORT_MANIFEST = os.path.join(
    BASE, VERSION, "QUERY_FORMAL_CASE_MANIFEST_20261105_02.txt")
PREREG = os.path.join(
    REPO, "09_query_prereg_20261106_01",
    "QUERY_PREREG_CROSSFAMILY_V1_20261111_01.md")
PREREG_SHA256 = "fb4c6eb80d9560570dc8616be1329d069e9ff662559d28f936429f10f629a7b4"
FROZEN_REPORTS = os.path.join(
    BASE, "runs", "query_formal_run_v1_20261105_01", "reports.jsonl")
FROZEN_REPORTS_SHA256 = (
    "3baf73a307f4b23215fe17c6ce90ba36dc5e4ed5070ce6b08b81a65e7f6f9a4e")
V4_BASE = os.path.join(REPO, "04_pilot", "runner_v4_20261105")

sys.path.insert(0, BASE)
sys.path.insert(0, V4_BASE)
from backend_crossfamily_v1_20261111 import (  # noqa: E402
    MAX_NEW_TOKENS, MODEL_CONFIGS, CrossFamilyBackend,
)
import systems_v4_20261105 as systems_v4  # noqa: E402
from systems_v4_20261105 import run_direct, run_gated  # noqa: E402
from query_env_20261105_02 import (  # noqa: E402
    QueryEnvironment, VALID_VARIABLES,
)
from query_compiler_20261105_01 import COMPILER_VERSION, run_compiler  # noqa: E402
from evaluate_query_20261105_02 import query_summary  # noqa: E402
from evaluate_query_20261109_01 import (  # noqa: E402
    EVALUATOR_VERSION, evaluate_case as safe_evaluate_case,
)
from gates_v4_20261109_01 import GATE_VERSION, run_gates as safe_run_gates  # noqa: E402
from run_query_pilot_v3_20261105_01 import (  # noqa: E402
    append_report, base_record, model_report, planner_loop,
)

# ``run_gated`` resolves ``run_gates`` in its defining module's globals.  The
# original module and the frozen 14B/32B analyses remain untouched; this binding
# is local to the cross-family exploratory process.
systems_v4.run_gates = safe_run_gates

ARMS = ()
MODEL_KEY = None
MODEL_ID = None
MODEL_FAMILY = None
SHORT = None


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
    if sha256_file(PREREG) != PREREG_SHA256:
        raise RuntimeError("prereg_hash_mismatch")
    if sha256_file(FROZEN_REPORTS) != FROZEN_REPORTS_SHA256:
        raise RuntimeError("frozen_14b_reports_mismatch")
    return {
        "input_manifest": INPUT_MANIFEST,
        "input_manifest_sha256": sha256_file(INPUT_MANIFEST),
        "input_files": checked,
        "cohort_manifest": COHORT_MANIFEST,
        "cohort_manifest_sha256": sha256_file(COHORT_MANIFEST),
        "cohort_files": cohort_checked,
        "prereg": PREREG,
        "prereg_sha256": PREREG_SHA256,
        "frozen_14b_reports": FROZEN_REPORTS,
        "frozen_14b_reports_sha256": FROZEN_REPORTS_SHA256,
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


def mark(record, smoke):
    record["development_only"] = False
    record["formal_evaluation"] = False
    record["formal_cohort"] = True
    record["exploratory_crossfamily"] = True
    record["confirmatory"] = False
    record["model_scale"] = "8B"
    record["model_key"] = MODEL_KEY
    record["model_id"] = MODEL_ID
    record["model_family"] = MODEL_FAMILY
    record["model_short"] = SHORT
    record["dtype"] = "bfloat16"
    record["smoke"] = bool(smoke)
    record["gate_version"] = GATE_VERSION
    record["evaluator_version"] = EVALUATOR_VERSION
    return record


def compile_record(case, result, evaluation, qsummary, planner, smoke):
    record = base_record(case, f"Q_compiler_{SHORT}", result, evaluation, qsummary,
                         timing={}, planner=planner)
    record["model_parse_ok"] = None
    record["model_error"] = None
    record["compiler_version"] = COMPILER_VERSION
    return mark(record, smoke)


def evaluate(final_env, full_case, final_case, result, initial_env=None):
    """Evaluator wrapper using the guarded gates and evaluator.

    Mirrors ``run_query_pilot_v3_20261105_01.evaluate`` exactly, except that a
    malformed model object becomes a gate/evaluation failure instead of killing
    the run.
    """
    qsummary = query_summary(final_env)
    final_obj = result.get("final_obj")
    gate_results = safe_run_gates(final_case, final_obj) \
        if isinstance(final_obj, dict) else None
    evaluation = safe_evaluate_case(
        full_case, final_case, final_obj,
        gate_results=gate_results,
        query_log=qsummary["query_log"],
    )
    return evaluation, qsummary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=sorted(MODEL_CONFIGS))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--case", action="append", default=[],
        help="smoke-only case key; repeat to select specific cases")
    args = parser.parse_args()
    if args.smoke and not args.limit and not args.case:
        raise SystemExit("--smoke requires --limit or --case")
    if not args.smoke and args.limit:
        raise SystemExit("--limit requires --smoke; the frozen run uses all cases")
    if not args.smoke and args.case:
        raise SystemExit("--case requires --smoke; the frozen run uses all cases")

    global RUN_VERSION, RUN_DIR, OUT_DIR, LOG_DIR, SENTINEL, RUN_LOG
    global ARMS, MODEL_KEY, MODEL_ID, MODEL_FAMILY, SHORT
    MODEL_KEY = args.model
    config = MODEL_CONFIGS[MODEL_KEY]
    MODEL_ID = config["model_id"]
    MODEL_FAMILY = config["model_family"]
    SHORT = config["model_short"]
    ARMS = tuple(f"{name}_{SHORT}" for name in
                 ("D_initial", "E_initial", "Q_agent", "Q_compiler"))
    scope = "smoke" if args.smoke else "full"
    RUN_VERSION = f"query_{MODEL_KEY}_crossfamily_{scope}_v1_20261111_01"
    RUN_DIR = os.path.join(BASE, "runs", RUN_VERSION)
    OUT_DIR = os.path.join(RUN_DIR, "outputs")
    LOG_DIR = os.path.join(RUN_DIR, "logs")
    SENTINEL = os.path.join(
        RUN_DIR, SMOKE_SENTINEL_NAME if args.smoke else SENTINEL_NAME)
    RUN_LOG = os.path.join(LOG_DIR, "run.log")
    if os.path.exists(RUN_DIR):
        raise SystemExit(f"run_dir_not_empty:{RUN_VERSION}")
    os.makedirs(OUT_DIR)
    os.makedirs(LOG_DIR)
    os.chmod(OUT_DIR, 0o700)
    os.chmod(LOG_DIR, 0o700)
    open(RUN_LOG, "a", encoding="utf-8").close()
    os.chmod(RUN_LOG, 0o600)

    cases = load_cases(CASES)
    if args.case:
        if len(set(args.case)) != len(args.case):
            raise SystemExit("duplicate_case_selection")
        by_key = {case["case_key"]: case for case in cases}
        missing = [key for key in args.case if key not in by_key]
        if missing:
            raise SystemExit(f"case_selection_unknown:{','.join(missing)}")
        cases = [by_key[key] for key in args.case]
    elif args.limit:
        cases = cases[:args.limit]
    rotations = [case.get("case_key") for case in cases]
    if len(set(rotations)) != len(rotations):
        raise SystemExit("duplicate_case_key")
    log(f"start run_version={RUN_VERSION} cases={len(cases)} arms={len(ARMS)} "
        f"cohort={VERSION} scope={'smoke' if args.smoke else 'full'}")
    log(f"exploratory_crossfamily=true; model={MODEL_KEY}; "
        f"model_id={MODEL_ID}; confirmatory=false; "
        "programmatic_labels=true; no_clinical_signoff=true")
    log(f"exception_guard=true gate_version={GATE_VERSION} "
        f"evaluator_version={EVALUATOR_VERSION} "
        "crossfamily_prereg=true")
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
        backend = CrossFamilyBackend(MODEL_KEY, max_new_tokens=MAX_NEW_TOKENS)
        backend.load()
        warm = backend.warmup()
        log(f"backend_loaded load_seconds={backend.load_seconds:.3f} "
            f"warmup_seconds={warm['warmup_seconds']:.3f}")
        manifest = backend.describe()
        manifest.update({
            "run_version": RUN_VERSION,
            "cohort_version": VERSION,
            "run_scope": "smoke" if args.smoke else "full",
            "exploratory_crossfamily": True,
            "confirmatory": False,
            "model_key": MODEL_KEY,
            "model_scale": "8B",
            "input_manifest": inputs,
            "input_manifest_sha256": inputs["input_manifest_sha256"],
            "prereg_sha256": inputs["prereg_sha256"],
            "compiler_version": COMPILER_VERSION,
            "gate_version": GATE_VERSION,
            "evaluator_version": EVALUATOR_VERSION,
            "exception_guard": True,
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
            full_env.visible_ids = {row["evidence_id"]
                                    for row in full_env.full_rows}
            full_case = full_env.oracle_case()
            full_case["oracle_status"] = full_env.oracle_status()[0]

            initial_model_result, initial_timing = model_report(
                backend, initial_case, f"D_initial_{SHORT}")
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
            for arm, result in ((f"D_initial_{SHORT}", initial_model_result),
                                (f"E_initial_{SHORT}", e_result)):
                evaluation, qsummary = evaluate(initial_env, full_case,
                                                initial_case, result,
                                                initial_env)
                record = base_record(case, arm, result, evaluation, qsummary,
                                     timing=initial_timing)
                mark(record, args.smoke)
                append_report(record, reports_path, OUT_DIR)
                count += 1
                log(f"case={case['case_key']} arm={arm} "
                    f"source={result['final_source']} "
                    f"status={evaluation['status']} "
                    f"oracle={evaluation['oracle_status']} "
                    f"cc={int(evaluation['correct_completion'])} "
                    f"fallback={int(result['fallback_applied'])}")

            env = QueryEnvironment(case)
            planner = planner_loop(backend, env, include_gap=True)
            if any(int(round_.get("prompt_tokens") or 0) > 20000
                   for round_ in planner["planner_rounds"]):
                raise RuntimeError("planner_prompt_over_20000")
            view = env.report_case()
            q_result, q_timing = model_report(backend, view, f"Q_agent_{SHORT}")
            if q_timing["final_prompt_tokens"] > 20000:
                raise RuntimeError("prompt_over_20000")
            evaluation, qsummary = evaluate(env, full_case, view, q_result,
                                            initial_env)
            record = base_record(case, f"Q_agent_{SHORT}", q_result, evaluation,
                                 qsummary, timing=q_timing, planner=planner)
            mark(record, args.smoke)
            append_report(record, reports_path, OUT_DIR)
            count += 1
            log(f"case={case['case_key']} arm=Q_agent_{SHORT} "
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
                                      c_qsummary, planner, args.smoke)
            append_report(c_record, reports_path, OUT_DIR)
            count += 1
            log(f"case={case['case_key']} arm=Q_compiler_{SHORT} "
                f"source={compiler_result['final_source']} "
                f"status={c_eval['status']} "
                f"oracle={c_eval['oracle_status']} "
                f"cc={int(c_eval['correct_completion'])} "
                f"queries={c_qsummary['n_queries']}")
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
                if row.get("arm") == f"Q_agent_{SHORT}":
                    planner_rounds += len(
                        (row.get("planner") or {}).get("planner_rounds") or [])
        model_calls = len(cases) * 2 + planner_rounds
    with open(SENTINEL, "w", encoding="utf-8") as stream:
        stream.write(f"status={status}\nreports={count}\narms={len(ARMS)}\n"
                     f"cases={len(cases)}\nrun_version={RUN_VERSION}\n"
                     f"scope={'smoke' if args.smoke else 'full'}\n"
                     f"exploratory_crossfamily=true\nconfirmatory=false\n"
                     f"model_key={MODEL_KEY}\nmodel_id={MODEL_ID}\n"
                     f"model_scale=8B\ndtype=bfloat16\n"
                     f"quantization=none\n"
                     f"thinking_disabled={backend.thinking_disabled}\n"
                     f"prereg_sha256={PREREG_SHA256}\n"
                     f"cohort_manifest_sha256={inputs['cohort_manifest_sha256']}\n"
                     f"frozen_14b_reports_sha256={FROZEN_REPORTS_SHA256}\n"
                     f"compiler_version={COMPILER_VERSION}\n"
                     f"gate_version={GATE_VERSION}\n"
                     f"evaluator_version={EVALUATOR_VERSION}\n"
                     f"exception_guard=true\n")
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
