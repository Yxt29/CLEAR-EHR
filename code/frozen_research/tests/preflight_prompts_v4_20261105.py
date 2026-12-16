#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v4 prompt-budget preflight: no model, no generation, no clinical output.

Builds every real-case prompt with truncation disabled, asserts the sentinel and
the absence of the provisional expected status, and writes only case keys,
token counts and row counts.
"""
from __future__ import annotations

import json
import os

from transformers import AutoTokenizer

from prompt_schema_v4_20261105 import (
    MAX_PROMPT_TOKENS, PROMPT_VERSION, TASK_SENTINEL, select_rows,
)

MODEL_DIR = "/root/autodl-tmp/models/Qwen3-14B-AWQ"
CASES = "/root/resp_evidence_agent_20261103_01/04_pilot/runner_v1_20261104/cases"
OUT = ("/root/resp_evidence_agent_20261103_01/04_pilot/runner_v4_20261105/"
       "runs/calibration_v4_20261105_01/preflight_prompt_manifest_v4_20261105_01.json")


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=False)
    rows = []
    for name in sorted(os.listdir(CASES)):
        if not name.endswith(".json"):
            continue
        with open(os.path.join(CASES, name), encoding="utf-8") as stream:
            case = json.load(stream)
        messages, kept, omitted, tokens = select_rows(
            case, tokenizer, allow_truncation=False)
        content = messages[-1]["content"]
        assert omitted == 0
        assert TASK_SENTINEL in content
        assert "expected_status_programmatic" not in content
        if tokens > MAX_PROMPT_TOKENS:
            raise RuntimeError(f"prompt_over_budget:{case['case_key']}")
        rows.append({"case_key": case["case_key"], "prompt_tokens": tokens,
                     "rows_kept": len(kept), "rows_omitted": omitted})
    payload = {"prompt_version": PROMPT_VERSION,
               "max_prompt_tokens": MAX_PROMPT_TOKENS,
               "no_truncation": True,
               "all_fit": True,
               "cases": rows}
    with open(OUT, "w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True)
    os.chmod(OUT, 0o600)
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()