#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Synthetic acceptance tests for the v4 calibration runner (no patient data).

A1 instruction-preserving truncation path + sentinel (synthetic only)
A2 schema: object claims / four gates on the template
A3 three-state template coverage
A4 cutoff wall rejects a cited future row
A5 failure retention: parse failure is kept, E falls back to T
A6 conflict contract and member details are present; expected status is absent
A7 no-truncation guard raises on an over-budget prompt
A8 backend output budget is 4096
A9 v4 format contract is present with the required exemplars
A10 the template's unresolved uncertainty satisfies Gate D
A11 v4 claim_type vocabulary and latest_value rule are present
A12 v4 forbids HH:MM time-only prose
"""
from __future__ import annotations

import json
import sys

from transformers import AutoTokenizer

from backend_qwen3_14b_v4_20261105 import MAX_NEW_TOKENS
from gates_v4_20261105 import (
    NUMBER_TOKEN, gate_a_time_wall, gate_b_structural, gate_d_conflict, run_gates,
)
from prompt_schema_v4_20261105 import (
    CONFLICT_CONTRACT_TEXT, FORMAT_CONTRACT_TEXT, TASK_SENTINEL,
    build_messages, select_rows,
)
from systems_v4_20261105 import run_direct, run_gated, run_template

MODEL_DIR = "/root/autodl-tmp/models/Qwen3-14B-AWQ"
TASK_ID = "resp_evidence_review_v1_20261103"


def row(number, time, availability=None, value=90.0, variable="spo2", unit="%"):
    return {
        "evidence_id": f"syn-ev-{number:04d}",
        "variable": variable,
        "value": value,
        "unit": unit,
        "time": time,
        "availability_time": availability or time,
        "source": "SYNTHETIC",
        "provenance": "observed",
        "specimen_tier": "none",
        "arterial_confirmed": False,
        "validity": "valid",
    }


def case(rows, conflicts=None, cutoff="2026-01-02T08:00:00", key="syn-test"):
    return {
        "case_key": key,
        "case_id": key,
        "task_id": TASK_ID,
        "cutoff": cutoff,
        "landmark_hours": 12,
        "evidence": rows,
        "conflict_groups": conflicts or [],
        "predictions": [],
        "stratum": "SYNTH",
        "expected_status_programmatic": "answer",
        "development_only": True,
    }


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=False)
    checks = {}

    # A1: a long synthetic ledger; instruction and sentinel survive truncation.
    long_rows = [row(i, f"2026-01-01T{i // 60:02d}:{i % 60:02d}:00",
                     value=90.0 + (i % 5)) for i in range(300)]
    long_case = case(long_rows)
    messages, kept, omitted, tokens = select_rows(
        long_case, tokenizer, allow_truncation=True)
    checks["A1"] = {
        "passed": omitted > 0 and TASK_SENTINEL in messages[-1]["content"],
        "omitted": omitted, "kept": len(kept), "tokens": tokens,
    }

    # A2/A3: answer, partial, stop templates pass gates.
    answer_rows = [
        row(1, "2026-01-02T02:00:00", value=95.0),
        row(2, "2026-01-02T04:00:00", value=96.0),
        row(3, "2026-01-02T06:00:00", value=97.0),
        row(4, "2026-01-02T03:00:00", value=40.0, variable="fio2", unit="fraction"),
        row(5, "2026-01-02T05:00:00", value=0.42, variable="fio2", unit="fraction"),
        row(6, "2026-01-02T04:00:00", value=20.0, variable="resp_rate",
            unit="breaths/min"),
        row(7, "2026-01-02T06:00:00", value=250.0, variable="pf_ratio", unit="mmHg"),
    ]
    answer_case = case(answer_rows)
    partial_case = case([row(1, "2026-01-02T02:00:00", value=90.0)])
    stop_case = case([])
    a2 = run_template(answer_case)["final_obj"]
    a3_statuses = [run_template(partial_case)["final_obj"]["verification_status"],
                   run_template(stop_case)["final_obj"]["verification_status"]]
    checks["A2"] = {
        "passed": gate_b_structural(answer_case, a2).passed
        and all(g.passed for g in run_gates(answer_case, a2)),
        "claims_objects": sum(isinstance(x, dict) for x in a2["claims"]),
        "claim_strings": sum(isinstance(x, str) for x in a2["claims"]),
    }
    checks["A3"] = {
        "passed": a2["verification_status"] == "answer"
        and a3_statuses == ["partial_answer", "stop"],
        "statuses": [a2["verification_status"]] + a3_statuses,
    }

    # A4: a future row is rejected when cited.
    future_rows = answer_rows + [row(99, "2026-01-02T09:00:00", value=80.0)]
    future_case = case(future_rows)
    bad = run_template(answer_case)["final_obj"]
    bad["state"][0]["evidence_ids"] = ["syn-ev-0099"]
    a4_gate = gate_a_time_wall(future_case, bad)
    checks["A4"] = {"passed": (not a4_gate.passed)
                    and a4_gate.code == "gate_a_observed_after_cutoff",
                    "code": a4_gate.code}

    # A5: parse failure is retained; E falls back and records the trigger.
    failure = {"obj": None, "raw": "", "error": "parse_failure",
               "prompt_tokens": 10, "generated_tokens": 1,
               "hit_output_cap": False, "latency_seconds": 0.0}
    direct = run_direct(answer_case, failure)
    gated = run_gated(answer_case, failure)
    checks["A5"] = {
        "passed": direct["final_source"] == "parse_failure"
        and gated["final_source"] == "template"
        and gated["fallback_applied"] and "B" in gated["triggered_gates"],
        "direct_source": direct["final_source"],
        "gated_source": gated["final_source"],
        "triggered": gated["triggered_gates"],
    }

    # A6: conflict member details and the null rule are in the prompt, but the
    # provisional expected status is not.
    conflict_rows = [
        row(11, "2026-01-02T03:00:00", value=90.0),
        row(12, "2026-01-02T05:00:00", value=94.0),
    ]
    conflict_case = case(conflict_rows, conflicts=[{
        "group_id": "syn-conf-1", "variable": "spo2",
        "evidence_ids": ["syn-ev-0011", "syn-ev-0012"],
    }])
    prompt = build_messages(conflict_case, conflict_case["evidence"])[-1]["content"]
    checks["A6"] = {
        "passed": all(token in prompt for token in (
            '"members"', "syn-conf-1", "selected_evidence_id 必须为 null",
            TASK_SENTINEL,
        )) and "expected_status_programmatic" not in prompt
        and CONFLICT_CONTRACT_TEXT in prompt
        and FORMAT_CONTRACT_TEXT in prompt,
        "has_members": '"members"' in prompt,
        "has_null_rule": "selected_evidence_id 必须为 null" in prompt,
        "has_expected_status": "expected_status_programmatic" in prompt,
        "has_sentinel": TASK_SENTINEL in prompt,
        "has_format_contract": FORMAT_CONTRACT_TEXT in prompt,
    }

    # A9: the v4 format contract carries the required exemplars.
    required_phrases = (
        "2026-01-02T08:00:00",
        "conflict <group_id> on <variable> is unresolved",
        "禁止用连字符",
        "next_check 不得含数字或时间",
        "不要把示例里的数字写进报告",
        "顶层 task_id、case_id、cutoff、landmark_hours 按输入原样复制",
    )
    checks["A9"] = {
        "passed": FORMAT_CONTRACT_TEXT in prompt
        and all(phrase in FORMAT_CONTRACT_TEXT for phrase in required_phrases),
        "missing": [phrase for phrase in required_phrases
                    if phrase not in FORMAT_CONTRACT_TEXT],
    }

    # A10: the template's unresolved uncertainty satisfies Gate D.
    unresolved_rows = [
        row(21, "2026-01-02T04:00:00", value=90.0),
        row(22, "2026-01-02T04:00:00", value=94.0),
    ]
    unresolved_case = case(unresolved_rows, conflicts=[{
        "group_id": "syn-conf-2", "variable": "spo2",
        "evidence_ids": ["syn-ev-0021", "syn-ev-0022"],
    }])
    unresolved_obj = run_template(unresolved_case)["final_obj"]
    unresolved_text = json.dumps(unresolved_obj["uncertainties"], ensure_ascii=False)
    a10_gate = gate_d_conflict(unresolved_case, unresolved_obj)
    checks["A10"] = {
        "passed": a10_gate.passed
        and "syn-conf-2" in unresolved_text and "spo2" in unresolved_text
        and all(not NUMBER_TOKEN.search(item["next_check"])
                for item in unresolved_obj["uncertainties"]),
        "gate_d": a10_gate.as_dict(),
        "status": unresolved_obj["verification_status"],
        "has_group_and_variable": "syn-conf-2" in unresolved_text
        and "spo2" in unresolved_text,
    }

    # A11: v4 claim_type vocabulary and latest_value rule are in the prompt.
    claim_type_phrases = (
        '变更类一律写 "change"',
        '禁止 "change_statement"',
        "latest_value 与 support[].latest_value 必须逐字等于",
        "不得计算、平均、差分",
    )
    checks["A11"] = {
        "passed": FORMAT_CONTRACT_TEXT in prompt
        and all(phrase in FORMAT_CONTRACT_TEXT for phrase in claim_type_phrases),
        "missing": [phrase for phrase in claim_type_phrases
                    if phrase not in FORMAT_CONTRACT_TEXT],
    }

    # A12: v4 explicitly forbids HH:MM time-only prose.
    hhmm_phrases = (
        "禁止 HH:MM",
        "门禁会把 08:00 读成数字 08 和 00",
        "所有字符串字段都不得写 HH:MM",
    )
    checks["A12"] = {
        "passed": FORMAT_CONTRACT_TEXT in prompt
        and all(phrase in FORMAT_CONTRACT_TEXT for phrase in hhmm_phrases),
        "missing": [phrase for phrase in hhmm_phrases
                    if phrase not in FORMAT_CONTRACT_TEXT],
    }

    # A7: no-truncation guard raises on the long synthetic prompt.
    a7_raised = False
    a7_error = None
    try:
        select_rows(long_case, tokenizer, allow_truncation=False)
    except RuntimeError as exc:
        a7_raised = True
        a7_error = str(exc)
    checks["A7"] = {"passed": a7_raised,
                    "error": a7_error}

    # A8: backend default output budget.
    checks["A8"] = {"passed": MAX_NEW_TOKENS == 4096,
                    "max_new_tokens": MAX_NEW_TOKENS}

    report = {"synthetic_only": True, "checks": checks,
              "all_passed": all(item["passed"] for item in checks.values())}
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    sys.exit(0 if report["all_passed"] else 1)


if __name__ == "__main__":
    main()