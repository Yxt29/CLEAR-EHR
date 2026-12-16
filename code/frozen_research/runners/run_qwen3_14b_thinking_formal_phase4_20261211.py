#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Phase 4 post-hoc diagnostic: Qwen3-14B-AWQ Q-agent with thinking enabled.

Formal cohort (N=100), frozen cases, prompts, 3-query budget, gates A-C,
template fallback, same-view compiler, and the frozen evaluator semantics.
The only intervention is the reporter/planner backend: Qwen3-14B-AWQ with
``enable_thinking=True`` and ``max_new_tokens=16384``; the `` thinking...`` block
is stripped before the frozen balanced-JSON extractor.

This is NOT a pre-registered confirmatory arm.  Outputs are labelled
``posthoc_diagnostic`` and live only under
``outputs/jbi_posthoc/qwen3_14b_thinking_formal/``.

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
import traceback
from datetime import datetime, timedelta, timezone

REPO = "/root/resp_evidence_agent_20261103_01"
BASE = os.path.join(REPO, "08_query_env_20261105_01")
VERSION = "query_formal_v1_20261105_02"
CASES = os.path.join(BASE, VERSION, "cases")
V4_BASE = os.path.join(REPO, "04_pilot", "runner_v4_20261105")
SCRIPTS = os.path.join(REPO, "scripts", "jbi_posthoc")
OUT_ROOT = os.path.join(REPO, "outputs", "jbi_posthoc",
                        "qwen3_14b_thinking_formal")
INPUT_MANIFEST = os.path.join(BASE, "QUERY_FORMAL_RUN_INPUTS_20261105_01.sha256")
COHORT_MANIFEST = os.path.join(
    BASE, VERSION, "QUERY_FORMAL_CASE_MANIFEST_20261105_02.txt")
PREREG = os.path.join(
    REPO, "09_query_prereg_20261105_02", "QUERY_PREREG_FROZEN_20261105_02.md")
MODEL_MANIFEST = os.path.join(
    REPO, "05_backbone", "model_download_manifest_Qwen3-14B-AWQ_20261103_01.json")
MODEL_DIR = "/dev/shm/qwen3_14b_awq_phase4_20261211"
MAX_NEW_TOKENS = 16384
ARM_AGENT = "Q_agent_thinking"
ARM_COMPILER = "Q_compiler_thinking"

sys.path.insert(0, SCRIPTS)
sys.path.insert(0, BASE)
sys.path.insert(0, V4_BASE)

from backend_qwen3_14b_thinking_phase4_20261211 import (  # noqa: E402
    MAX_NEW_TOKENS as BACKEND_MAX_NEW_TOKENS,
    MODEL_ID,
    QwenThinkingBackend,
)
from gates_v4_20261105 import run_gates  # noqa: E402
from prompt_schema_v4_20261105 import PROMPT_VERSION  # noqa: E402
from query_env_20261105_02 import QueryEnvironment, VALID_VARIABLES  # noqa: E402
from query_compiler_20261105_01 import (  # noqa: E402
    COMPILER_VERSION, run_compiler,
)
from query_prompt_20261105_03 import QUERY_PROMPT_VERSION  # noqa: E402
from evaluate_query_20261109_01 import (  # noqa: E402
    EVALUATOR_VERSION, evaluate_case as guarded_evaluate_case,
)
from evaluate_query_20261105_02 import query_summary  # noqa: E402
from run_query_pilot_v3_20261105_01 import (  # noqa: E402
    base_record, model_report, planner_loop,
)

RUNNER_VERSION = "run_qwen3_14b_thinking_formal_phase4_20261211"
PROMPT_TOKEN_GUARD = 20000


def now():
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json_atomic(path, payload):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True)
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)


def read_json(path):
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)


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
            if sha256_file(os.path.join(base_dir, rel)) != expected:
                raise RuntimeError(f"input_hash_mismatch:{rel}")
            checked += 1
    if expected_count is not None and checked != expected_count:
        raise RuntimeError(f"manifest_count_mismatch:{checked}!={expected_count}")
    return checked


def verify_model(model_dir, manifest_path):
    manifest = read_json(manifest_path)
    rows = []
    digest = hashlib.sha256()
    for item in manifest["files"]:
        path = os.path.join(model_dir, item["path"])
        if not os.path.exists(path):
            raise RuntimeError(f"model_file_missing:{item['path']}")
        size = os.path.getsize(path)
        if size != item["size"]:
            raise RuntimeError(f"model_size_mismatch:{item['path']}:"
                               f"{size}!={item['size']}")
        sha = sha256_file(path)
        if sha != item["sha256"]:
            raise RuntimeError(f"model_sha_mismatch:{item['path']}")
        rows.append({"path": item["path"], "size": size, "sha256": sha})
        digest.update(f"{item['path']}\0{size}\0{sha}\n".encode())
    return {
        "model_id": manifest.get("model_id"),
        "manifest_path": manifest_path,
        "manifest_sha256": sha256_file(manifest_path),
        "files_checked": len(rows),
        "files": rows,
        "manifest_digest": digest.hexdigest(),
    }


def load_cases(limit=None):
    cases = []
    for name in sorted(os.listdir(CASES)):
        if name.endswith(".json"):
            cases.append(read_json(os.path.join(CASES, name)))
    if limit:
        cases = cases[:limit]
    return cases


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
    expected = {
        "max_queries": 3, "max_rows_per_query": 10,
        "max_total_rows": 30, "max_variables_per_query": 3,
        "row_selection": "endpoints",
    }
    for key, value in expected.items():
        if policy.get(key) != value:
            raise RuntimeError(f"query_policy_changed:{case['case_key']}:{key}")


def evaluate(final_env, full_case, final_case, result, initial_env=None):
    """Frozen evaluator semantics plus the frozen exception guard wrapper."""
    qsummary = query_summary(final_env)
    gate_results = run_gates(final_case, result["final_obj"]) \
        if isinstance(result.get("final_obj"), dict) else None
    evaluation = guarded_evaluate_case(
        full_case, final_case, result["final_obj"],
        gate_results=gate_results,
        query_log=qsummary["query_log"],
    )
    return evaluation, qsummary


def prepare_case(case):
    full_env = QueryEnvironment(case)
    full_env.visible_ids = {row["evidence_id"] for row in full_env.full_rows}
    full_case = full_env.oracle_case()
    full_case["oracle_status"] = full_env.oracle_status()[0]
    return full_case


def augment_record(record, case, episode=None):
    record["posthoc_diagnostic"] = True
    record["exploratory"] = True
    record["confirmatory"] = False
    record["cohort_version"] = VERSION
    record["cohort_split"] = "formal"
    record["formal_evaluation"] = False
    record["development_only"] = False
    record["thinking_mode"] = True
    record["model_label"] = "Qwen3-14B-AWQ-thinking"
    record["model_id"] = MODEL_ID
    record["max_new_tokens"] = MAX_NEW_TOKENS
    record["prompt_version"] = PROMPT_VERSION
    record["query_prompt_version"] = QUERY_PROMPT_VERSION
    record["evaluator_version"] = EVALUATOR_VERSION
    record["compiler_version"] = COMPILER_VERSION
    record["runner_version"] = RUNNER_VERSION
    if episode is not None:
        record["episode_generation"] = episode
        record["planner_model_calls"] = max(
            0, episode["n_model_calls"] - 1)
        record["reporter_model_calls"] = min(1, episode["n_model_calls"])
        if episode["calls"]:
            reporter = episode["calls"][-1]
            record["reporter_generation"] = {
                "generated_tokens": reporter["generated_tokens"],
                "latency_seconds": reporter["latency_seconds"],
                "hit_output_cap": reporter["hit_output_cap"],
                "thinking_present": reporter["thinking_present"],
                "thinking_closed": reporter["thinking_closed"],
                "thinking_chars": reporter["thinking_chars"],
            }
            planner_calls = episode["calls"][:-1]
            record["planner_generation"] = {
                "generated_tokens": sum(
                    call["generated_tokens"] for call in planner_calls),
                "latency_seconds": round(sum(
                    call["latency_seconds"] for call in planner_calls), 3),
                "output_cap_hits": sum(
                    1 for call in planner_calls if call["hit_output_cap"]),
            }
    return record


def record_valid(path, arm, case_key):
    if not os.path.exists(path):
        return False
    try:
        record = read_json(path)
    except Exception:
        return False
    evaluation = record.get("evaluation")
    return (
        record.get("case_key") == case_key
        and record.get("arm") == arm
        and isinstance(evaluation, dict)
        and isinstance(evaluation.get("correct_completion"), bool)
        and record.get("thinking_mode") is True
    )


def write_record(run_dir, record):
    path = os.path.join(run_dir, "records",
                        f"{record['case_key']}__{record['arm']}.json")
    write_json_atomic(path, record)
    return path


def build_compiler_record(case, q_record):
    """Recompute only the deterministic compiler on a stored agent view."""
    env = QueryEnvironment(case)
    for item in (q_record.get("query") or {}).get("query_log") or []:
        env.query(item.get("variables"), item.get("start_hours_ago"),
                  item.get("end_hours_ago"))
    view = env.report_case()
    qlog = env.query_log()
    compiler_result = run_compiler(view, query_log=qlog)
    full_case = prepare_case(case)
    c_eval, c_qsummary = evaluate(env, full_case, view, compiler_result)
    c_record = base_record(case, ARM_COMPILER, compiler_result, c_eval,
                           c_qsummary, timing={},
                           planner=q_record.get("planner"))
    c_record["model_parse_ok"] = None
    c_record["model_error"] = None
    c_record["compiler_version"] = COMPILER_VERSION
    return augment_record(c_record, case)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--model-dir", default=MODEL_DIR)
    args = parser.parse_args()
    if args.smoke and not args.limit:
        raise SystemExit("--smoke requires --limit")
    if not args.smoke and args.limit:
        raise SystemExit("--limit requires --smoke; full run uses all 100 cases")
    if not args.smoke and not args.run_id:
        args.run_id = "run_20261211_01"
    if args.smoke and not args.run_id:
        args.run_id = f"smoke_20261211_01_n{args.limit}"

    if BACKEND_MAX_NEW_TOKENS != MAX_NEW_TOKENS:
        raise SystemExit("backend_budget_mismatch")

    run_dir = os.path.join(OUT_ROOT, args.run_id)
    records_dir = os.path.join(run_dir, "records")
    logs_dir = os.path.join(run_dir, "logs")
    run_log = os.path.join(logs_dir, "run.log")
    sentinel = os.path.join(run_dir, "PHASE4_SENTINEL.txt")
    meta_path = os.path.join(run_dir, "run_meta.json")
    if os.path.exists(run_dir) and not args.resume:
        raise SystemExit(f"run_dir_exists_use_resume:{run_dir}")
    if args.resume and not os.path.exists(meta_path):
        raise SystemExit(f"resume_meta_missing:{meta_path}")
    if not os.path.exists(run_dir):
        os.makedirs(records_dir)
        os.makedirs(logs_dir)
        os.chmod(run_dir, 0o700)
        os.chmod(records_dir, 0o700)
        os.chmod(logs_dir, 0o700)
    open(run_log, "a", encoding="utf-8").close()
    os.chmod(run_log, 0o600)

    def log(message):
        line = f"[{now()}] {message}"
        print(line, flush=True)
        with open(run_log, "a", encoding="utf-8") as stream:
            stream.write(line + "\n")

    cases = load_cases(limit=args.limit or None)
    case_keys = [case["case_key"] for case in cases]
    if len(set(case_keys)) != len(case_keys):
        raise SystemExit("duplicate_case_key")
    if not args.smoke:
        if len(cases) != 100:
            raise SystemExit(f"formal_case_count:{len(cases)}")
        for case in cases:
            verify_case(case)
    mode = "smoke" if args.smoke else "full"

    identity = {
        "runner_version": RUNNER_VERSION,
        "run_id": args.run_id,
        "mode": mode,
        "cohort_version": VERSION,
        "case_keys": case_keys,
        "model_id": MODEL_ID,
        "model_dir": args.model_dir,
        "thinking_mode": True,
        "max_new_tokens": MAX_NEW_TOKENS,
        "prompt_version": PROMPT_VERSION,
        "query_prompt_version": QUERY_PROMPT_VERSION,
        "evaluator_version": EVALUATOR_VERSION,
        "compiler_version": COMPILER_VERSION,
        "runner_sha256": sha256_file(os.path.abspath(__file__)),
        "backend_sha256": sha256_file(os.path.join(
            SCRIPTS, "backend_qwen3_14b_thinking_phase4_20261211.py")),
    }
    if args.resume:
        meta = read_json(meta_path)
        for key, value in identity.items():
            if meta.get(key) != value:
                raise SystemExit(f"resume_identity_mismatch:{key}")
        log(f"resume run_id={args.run_id} mode={mode}")
    else:
        identity["created_utc"] = now()
        write_json_atomic(meta_path, identity)

    log(f"start runner={RUNNER_VERSION} run_id={args.run_id} mode={mode} "
        f"cases={len(cases)} arms=2 model={MODEL_ID} thinking=true "
        f"max_new_tokens={MAX_NEW_TOKENS}")
    log("posthoc_diagnostic=true; confirmatory=false; no_external_api=true")

    try:
        input_files = verify_manifest(INPUT_MANIFEST, REPO)
        cohort_files = verify_manifest(COHORT_MANIFEST, BASE,
                                       expected_count=102)
        if sha256_file(PREREG) != (
                "3d5d00d201a14d85be3f80aa47e08bf3090ada8832cc86c6aa718e5643e2e1a4"):
            raise RuntimeError("prereg_sha_mismatch")
        model_info = verify_model(args.model_dir, MODEL_MANIFEST)
        model_info["verified_utc"] = now()
        model_info["model_dir"] = args.model_dir
        write_json_atomic(os.path.join(run_dir, "model_verification.json"),
                          model_info)
        log(f"inputs_verified input_files={input_files} "
            f"cohort_files={cohort_files} model_files={model_info['files_checked']} "
            f"model_manifest_digest={model_info['manifest_digest'][:16]} "
            f"prereg_sha256={sha256_file(PREREG)}")
    except Exception as exc:
        log(f"input_verification_failed error={type(exc).__name__}:{exc}")
        with open(sentinel, "w", encoding="utf-8") as stream:
            stream.write(f"status=input_verification_failed\n"
                         f"error={type(exc).__name__}\n"
                         f"run_id={args.run_id}\n")
        os.chmod(sentinel, 0o600)
        raise

    try:
        backend = QwenThinkingBackend(model_dir=args.model_dir,
                                      max_new_tokens=MAX_NEW_TOKENS)
        backend.load()
        warm = backend.warmup()
        log(f"backend_loaded load_seconds={backend.load_seconds:.3f} "
            f"warmup_seconds={warm['warmup_seconds']:.3f} "
            f"warmup_prompt_tokens={warm['prompt_tokens']}")
        manifest = backend.describe()
        manifest.update({
            "run_id": args.run_id,
            "cohort_version": VERSION,
            "input_manifest_sha256": sha256_file(INPUT_MANIFEST),
            "cohort_manifest_sha256": sha256_file(COHORT_MANIFEST),
            "prereg_sha256": sha256_file(PREREG),
            "compiler_version": COMPILER_VERSION,
            "evaluator_version": EVALUATOR_VERSION,
            "arms": [ARM_AGENT, ARM_COMPILER],
            "posthoc_diagnostic": True,
        })
        write_json_atomic(os.path.join(run_dir, "backend_manifest.json"),
                          manifest)
    except Exception as exc:
        log(f"backend_load_failed error={type(exc).__name__}:{exc}")
        with open(sentinel, "w", encoding="utf-8") as stream:
            stream.write(f"status=backend_load_failed\n"
                         f"error={type(exc).__name__}\n"
                         f"run_id={args.run_id}\n")
        os.chmod(sentinel, 0o600)
        raise

    started_utc = now()
    started_clock = time.perf_counter()
    report_paths = []
    skipped = 0
    compiler_only = 0
    model_calls = 0
    runtime_failure = None

    for case in cases:
        key = case["case_key"]
        agent_path = os.path.join(records_dir, f"{key}__{ARM_AGENT}.json")
        compiler_path = os.path.join(records_dir, f"{key}__{ARM_COMPILER}.json")
        try:
            if (record_valid(agent_path, ARM_AGENT, key)
                    and record_valid(compiler_path, ARM_COMPILER, key)):
                q_record = read_json(agent_path)
                model_calls += int(
                    (q_record.get("episode_generation") or {}).get(
                        "n_model_calls") or 0)
                report_paths.extend([agent_path, compiler_path])
                skipped += 1
                if skipped == 1 or skipped % 10 == 0:
                    log(f"resume_skip_completed skipped={skipped}")
                continue

            if record_valid(agent_path, ARM_AGENT, key):
                q_record = read_json(agent_path)
                model_calls += int(
                    (q_record.get("episode_generation") or {}).get(
                        "n_model_calls") or 0)
                c_record = build_compiler_record(case, q_record)
                c_path = write_record(run_dir, c_record)
                report_paths.extend([agent_path, c_path])
                compiler_only += 1
                log(f"resume_compiler_only case={key} "
                    f"cc={int(c_record['evaluation']['correct_completion'])}")
                continue

            full_case = prepare_case(case)
            env = QueryEnvironment(case)
            backend.reset_calls()
            planner = planner_loop(backend, env, include_gap=True)
            if any(int(round_.get("prompt_tokens") or 0) > PROMPT_TOKEN_GUARD
                   for round_ in planner["planner_rounds"]):
                raise RuntimeError("planner_prompt_over_20000")
            view = env.report_case()
            q_result, q_timing = model_report(backend, view, ARM_AGENT)
            if q_timing["final_prompt_tokens"] > PROMPT_TOKEN_GUARD:
                raise RuntimeError("prompt_over_20000")
            evaluation, qsummary = evaluate(env, full_case, view, q_result)
            episode = backend.episode_summary()
            q_record = base_record(case, ARM_AGENT, q_result, evaluation,
                                   qsummary, timing=q_timing,
                                   planner=planner)
            q_record = augment_record(q_record, case, episode=episode)
            q_path = write_record(run_dir, q_record)
            report_paths.append(q_path)
            model_calls += episode["n_model_calls"]
            log(f"case={key} arm={ARM_AGENT} "
                f"source={q_result['final_source']} "
                f"status={evaluation['status']} "
                f"oracle={evaluation['oracle_status']} "
                f"cc={int(evaluation['correct_completion'])} "
                f"esc={int(evaluation['evidence_sufficient_completion'])} "
                f"queries={qsummary['n_queries']} "
                f"planner_parse_fail={planner['planner_parse_failures']} "
                f"calls={episode['n_model_calls']} "
                f"gen_tokens={episode['generated_tokens_total']} "
                f"cap_hits={episode['output_cap_hits']} "
                f"thinking_unclosed={episode['thinking_unclosed_calls']}")

            compiler_result = run_compiler(view, query_log=env.query_log())
            c_eval, c_qsummary = evaluate(env, full_case, view,
                                          compiler_result)
            c_record = base_record(case, ARM_COMPILER, compiler_result,
                                   c_eval, c_qsummary, timing={},
                                   planner=planner)
            c_record["model_parse_ok"] = None
            c_record["model_error"] = None
            c_record["compiler_version"] = COMPILER_VERSION
            c_record = augment_record(c_record, case)
            c_path = write_record(run_dir, c_record)
            report_paths.append(c_path)
            log(f"case={key} arm={ARM_COMPILER} "
                f"source={compiler_result['final_source']} "
                f"status={c_eval['status']} "
                f"cc={int(c_eval['correct_completion'])} "
                f"esc={int(c_eval['evidence_sufficient_completion'])}")
        except Exception as exc:
            with open(os.path.join(logs_dir, "traceback.log"), "a",
                      encoding="utf-8") as stream:
                stream.write(f"--- {now()} case={key} ---\n")
                stream.write(traceback.format_exc() + "\n")
            log(f"case_runtime_failure case={key} "
                f"error={type(exc).__name__}")
            runtime_failure = f"{type(exc).__name__}:{key}"
            break

    elapsed = round(time.perf_counter() - started_clock, 1)
    status = "ok" if runtime_failure is None else "runtime_failure"
    manifest_path = os.path.join(run_dir, "PHASE4_RUN_MANIFEST.json")
    if runtime_failure is None:
        missing = []
        file_rows = []
        for case in cases:
            key = case["case_key"]
            for arm in (ARM_AGENT, ARM_COMPILER):
                path = os.path.join(records_dir, f"{key}__{arm}.json")
                if not record_valid(path, arm, key):
                    missing.append(f"{key}:{arm}")
                    continue
                file_rows.append({
                    "case_key": key,
                    "arm": arm,
                    "path": os.path.relpath(path, run_dir),
                    "bytes": os.path.getsize(path),
                    "sha256": sha256_file(path),
                })
        if missing:
            runtime_failure = f"incomplete_records:{len(missing)}"
            status = "runtime_failure"
        else:
            manifest = {
                "runner_version": RUNNER_VERSION,
                "run_id": args.run_id,
                "mode": mode,
                "status": status,
                "posthoc_diagnostic": True,
                "confirmatory": False,
                "cohort_version": VERSION,
                "created_utc": started_utc,
                "finished_utc": now(),
                "elapsed_seconds": elapsed,
                "cases": len(cases),
                "records": len(file_rows),
                "arms": [ARM_AGENT, ARM_COMPILER],
                "model_calls": model_calls,
                "skipped_on_resume": skipped,
                "compiler_only_on_resume": compiler_only,
                "model_id": MODEL_ID,
                "model_dir": args.model_dir,
                "thinking_mode": True,
                "max_new_tokens": MAX_NEW_TOKENS,
                "prompt_version": PROMPT_VERSION,
                "query_prompt_version": QUERY_PROMPT_VERSION,
                "evaluator_version": EVALUATOR_VERSION,
                "compiler_version": COMPILER_VERSION,
                "runner_sha256": identity["runner_sha256"],
                "backend_sha256": identity["backend_sha256"],
                "input_manifest_sha256": sha256_file(INPUT_MANIFEST),
                "cohort_manifest_sha256": sha256_file(COHORT_MANIFEST),
                "prereg_sha256": sha256_file(PREREG),
                "model_manifest_sha256": sha256_file(MODEL_MANIFEST),
                "files": file_rows,
            }
            write_json_atomic(manifest_path, manifest)

    with open(sentinel, "w", encoding="utf-8") as stream:
        stream.write(f"status={status}\n")
        stream.write(f"run_id={args.run_id}\n")
        stream.write(f"mode={mode}\n")
        stream.write(f"cases={len(cases)}\n")
        stream.write(f"records={len(report_paths)}\n")
        stream.write(f"model_calls={model_calls}\n")
        stream.write(f"skipped_on_resume={skipped}\n")
        stream.write(f"compiler_only_on_resume={compiler_only}\n")
        stream.write("posthoc_diagnostic=true\n")
        stream.write("confirmatory=false\n")
        stream.write(f"elapsed_seconds={elapsed}\n")
        if runtime_failure is None:
            stream.write(
                f"manifest_sha256={sha256_file(manifest_path)}\n")
        else:
            stream.write(f"failure={runtime_failure}\n")
    os.chmod(sentinel, 0o600)
    log(f"finished status={status} records={len(report_paths)} "
        f"model_calls={model_calls} skipped={skipped} "
        f"compiler_only={compiler_only} elapsed_seconds={elapsed}")
    if runtime_failure:
        sys.exit(2)


if __name__ == "__main__":
    main()