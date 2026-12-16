#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Offline parser-sensitivity audit for model-sourced reports.

Primary extraction in the frozen pipeline is the first balanced JSON object
(`prompt_schema_v4_20261105.extract_json`).  This script re-extracts the last
balanced JSON object from the same stored `model_raw` text, replays the frozen
gates/evaluator on the reconstructed view, and counts cases whose primary
correctness changes.

Candidate order matches the frozen extractor: fenced body first, then the
whole text; within a candidate, the last parseable top-level object is used.
No model calls, no modification of stored runs.

The script also replays the stored `model_obj` through the same path.  If that
replay does not reproduce stored source/correctness, the reconstructed view is
not faithful and the sensitivity result is not interpretable.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict

BASE = "/root/resp_evidence_agent_20261103_01/08_query_env_20261105_01"
REPO = "/root/resp_evidence_agent_20261103_01"
V4_BASE = os.path.join(REPO, "04_pilot", "runner_v4_20261105")
sys.path.insert(0, BASE)
sys.path.insert(0, V4_BASE)

import analyze_query_formal_v1_20261105_01 as fa  # noqa: E402
import run_query_crossfamily_v1_20261111_01 as runner  # noqa: E402
from prompt_schema_v4_20261105 import _object_spans  # noqa: E402
from query_env_20261105_02 import QueryEnvironment  # noqa: E402
from systems_v4_20261105 import run_direct, run_gated  # noqa: E402

OUT_VERSION = "parser_sensitivity_crossfamily_v1_20261111_01"


def extract_json_last(text):
    """Last parseable balanced JSON object, preserving frozen fence order."""
    if not isinstance(text, str):
        return None
    candidates = []
    fence = text.find("```")
    if fence >= 0:
        body = text[fence + 3:]
        if body.startswith("json"):
            body = body[4:]
        end = body.find("```")
        if end >= 0:
            candidates.append(body[:end])
    candidates.append(text)
    for candidate in candidates:
        for start, stop in reversed(_object_spans(candidate)):
            try:
                parsed = json.loads(candidate[start:stop])
            except ValueError:
                continue
            if isinstance(parsed, dict):
                return parsed
    return None


def replay_env(case, query_log):
    env = QueryEnvironment(case)
    for item in query_log or []:
        env.query(item.get("variables"), item.get("start_hours_ago"),
                  item.get("end_hours_ago"))
    return env


def full_case_for(case):
    env = QueryEnvironment(case)
    env.visible_ids = {row["evidence_id"] for row in env.full_rows}
    full_case = env.oracle_case()
    full_case["oracle_status"] = env.oracle_status()[0]
    return full_case


def outcome_for(case, row, obj, error):
    arm = row["arm"]
    qlog = (row.get("query") or {}).get("query_log") or []
    if arm.startswith("Q_agent"):
        env = replay_env(case, qlog)
        view = env.report_case()
        eval_env = env
    else:
        env = QueryEnvironment(case)
        view = env.report_case()
        eval_env = env
    full_case = full_case_for(case)
    initial_env = QueryEnvironment(case)
    model_result = {"obj": obj, "raw": row.get("model_raw", ""),
                    "error": error}
    result = (run_direct(view, model_result)
              if arm.startswith("D_") else run_gated(view, model_result))
    evaluation, _ = runner.evaluate(
        eval_env, full_case, view, result, initial_env)
    return {
        "source": result.get("final_source"),
        "fallback": bool(result.get("fallback_applied")),
        "cc": bool(evaluation.get("correct_completion")),
        "esc": bool(evaluation.get("evidence_sufficient_completion")),
        "model_obj_present": result.get("model_obj") is not None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--suffix", default="",
                        help="arm suffix: '', '_DS8B', or '_Q8B'")
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    suffix = args.suffix
    model_arms = {f"D_initial{suffix}", f"E_initial{suffix}",
                  f"Q_agent{suffix}"}
    rows = []
    with open(os.path.join(args.run_dir, "reports.jsonl"),
              encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                rows.append(json.loads(line))
    cases = fa.load_cases()
    selected = [row for row in rows if row.get("arm") in model_arms]
    if len(selected) != 3 * 100:
        raise SystemExit(
            f"model_rows_not_300:got_{len(selected)}_arms_"
            f"{sorted({row.get('arm') for row in selected})}")
    if len({row["case_key"] for row in selected}) != 100:
        raise SystemExit("case_count_not_100")

    replay_mismatch = 0
    parse_change = 0
    source_change = 0
    cc_change = 0
    details = []
    agg = defaultdict(lambda: {
        "n": 0, "stored_cc": 0, "alt_cc": 0, "stored_parse_ok": 0,
        "alt_parse_ok": 0, "cc_changed": 0, "parse_changed": 0,
        "source_changed": 0, "alt_parse_fail": 0, "alt_cap": 0,
    })
    for row in selected:
        case = cases[row["case_key"]]
        arm = row["arm"]
        stored_obj = row.get("model_obj")
        stored_error = row.get("model_error")
        stored = row.get("evaluation") or {}
        frozen = outcome_for(case, row, stored_obj, stored_error)
        replay_bad = (
            frozen["source"] != row.get("final_source")
            or frozen["cc"] != bool(stored.get("correct_completion")))
        if replay_bad:
            replay_mismatch += 1
        alt_obj = extract_json_last(row.get("model_raw", ""))
        cap = bool((row.get("timing") or {}).get("hit_output_cap"))
        alt_error = None if alt_obj is not None else (
            "hit_output_cap" if cap else "parse_failure")
        alt = outcome_for(case, row, alt_obj, alt_error)
        parse_changed = (stored_obj is not None) != (alt_obj is not None)
        source_changed = alt["source"] != row.get("final_source")
        changed = alt["cc"] != bool(stored.get("correct_completion"))
        bucket = agg[arm]
        bucket["n"] += 1
        bucket["stored_cc"] += int(bool(stored.get("correct_completion")))
        bucket["alt_cc"] += int(alt["cc"])
        bucket["stored_parse_ok"] += int(stored_obj is not None)
        bucket["alt_parse_ok"] += int(alt_obj is not None)
        bucket["cc_changed"] += int(changed)
        bucket["parse_changed"] += int(parse_changed)
        bucket["source_changed"] += int(source_changed)
        bucket["alt_parse_fail"] += int(alt_obj is None)
        bucket["alt_cap"] += int(cap and alt_obj is None)
        parse_change += int(parse_changed)
        source_change += int(source_changed)
        cc_change += int(changed)
        if changed or parse_changed:
            details.append({
                "case_key": row["case_key"],
                "arm": arm,
                "stored_parse_ok": stored_obj is not None,
                "alt_parse_ok": alt_obj is not None,
                "stored_cc": bool(stored.get("correct_completion")),
                "alt_cc": bool(alt["cc"]),
                "stored_source": row.get("final_source"),
                "alt_source": alt["source"],
                "hit_output_cap": cap,
                "alt_error": alt_error,
                "replay_mismatch": replay_bad,
            })
    q_arm = f"Q_agent{suffix}"
    q_changed = agg[q_arm]["cc_changed"] if q_arm in agg else 0
    payload = {
        "audit_version": OUT_VERSION,
        "run_dir": args.run_dir,
        "suffix": suffix,
        "rows": len(selected),
        "cases": 100,
        "per_arm": dict(agg),
        "replay_mismatch": replay_mismatch,
        "parse_changes": parse_change,
        "source_changes": source_change,
        "cc_changes": cc_change,
        "q_agent_cc_changes": q_changed,
        "parser_sensitive_by_prereg": q_changed >= 10,
        "details": details,
        "primary_parser": "first_balanced_json (frozen)",
        "sensitivity_parser": ("last_balanced_json, fenced body first, "
                               "then whole text; last parseable top-level "
                               "object within each candidate"),
        "no_model_calls": True,
    }
    if not os.path.isdir(args.out_dir):
        os.makedirs(args.out_dir)
        os.chmod(args.out_dir, 0o700)
    out_json = os.path.join(args.out_dir, f"{OUT_VERSION}.json")
    out_md = os.path.join(args.out_dir, f"{OUT_VERSION}.md")
    if os.path.exists(out_json) or os.path.exists(out_md):
        raise SystemExit("parser_sensitivity_output_exists")
    with open(out_json, "w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True)
    os.chmod(out_json, 0o600)
    lines = [
        "# Parser-sensitivity audit",
        "",
        f"- run_dir: `{args.run_dir}`",
        f"- model rows: {len(selected)}",
        f"- replay mismatches: {replay_mismatch}",
        f"- Q_agent cases with changed correctness: {q_changed}",
        f"- parser-sensitive by prereg (>=10): **{q_changed >= 10}**",
        "",
        "| arm | n | stored parse ok | alt parse ok | stored CC | alt CC | "
        "CC changed | parse changed | source changed |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for arm in sorted(agg):
        item = agg[arm]
        lines.append(
            f"| {arm} | {item['n']} | {item['stored_parse_ok']} | "
            f"{item['alt_parse_ok']} | {item['stored_cc']} | "
            f"{item['alt_cc']} | {item['cc_changed']} | "
            f"{item['parse_changed']} | {item['source_changed']} |")
    lines += ["", "Changes are listed by case key in the JSON; raw model text "
              "is not printed.", ""]
    with open(out_md, "w", encoding="utf-8") as stream:
        stream.write("\n".join(lines))
    os.chmod(out_md, 0o600)
    print("\n".join(lines))


if __name__ == "__main__":
    main()