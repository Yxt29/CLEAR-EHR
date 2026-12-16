#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Structural feasibility check for the formal absence-justification rule.

No model calls.  Replays the deterministic T_rule policy on the formal cohort
and counts, for each truly absent required variable, whether the agent's query
log supplies the evidence the evaluator requires:

* a full-window query requesting the variable with total matched rows == 0
  (the only absence evidence observable under the current v3 environment), or
* a full-window query requesting the variable with per-variable matched rows
  == 0 (would be observable if the environment returned per-variable counts), or
* direct observation of the complete ledger.

Aggregate counts only; no identifiers or clinical rows are printed.
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta

BASE = "/root/resp_evidence_agent_20261103_01/08_query_env_20261105_01"
CASES = os.path.join(BASE, "query_formal_v1_20261105_02", "cases")

sys.path.insert(0, BASE)
from query_env_20261105_02 import QueryEnvironment, REQUIRED_VARS  # noqa: E402
from run_query_pilot_v3_20261105_01 import gap_rule_policy  # noqa: E402


def _matched_for(full_rows, variable, start_hours_ago, end_hours_ago, cutoff):
    start = cutoff - timedelta(hours=float(start_hours_ago))
    end = cutoff - timedelta(hours=float(end_hours_ago))
    count = 0
    for row in full_rows:
        if row.get("variable") != variable:
            continue
        t = datetime.fromisoformat(row["time"])
        if start <= t <= end:
            count += 1
    return count


def main():
    cases = []
    for name in sorted(os.listdir(CASES)):
        if name.endswith(".json"):
            with open(os.path.join(CASES, name), encoding="utf-8") as stream:
                cases.append(json.load(stream))
    stats = Counter()
    by_stratum = defaultdict(Counter)
    for case in cases:
        env = QueryEnvironment(case)
        gap_rule_policy(env)
        view = env.report_case()
        full_rows = case["full_evidence"]
        full_ids = {row["evidence_id"] for row in full_rows}
        view_ids = {row["evidence_id"] for row in view["evidence"]}
        full_vars = {row["variable"] for row in full_rows}
        absent = [name for name in REQUIRED_VARS if name not in full_vars]
        direct_full = full_ids == view_ids
        landmark = int(case["landmark_hours"])
        cutoff = datetime.fromisoformat(case["cutoff"])
        log = env.query_log()
        stats["cases"] += 1
        stats["absent_vars_total"] += len(absent)
        stratum = case["gap"]["stratum"]
        by_stratum[stratum]["cases"] += 1
        by_stratum[stratum]["absent_vars"] += len(absent)
        for variable in absent:
            total_zero = False
            per_var_zero = False
            single_var_zero = False
            for item in log:
                if not item.get("ok"):
                    continue
                try:
                    start = float(item["start_hours_ago"])
                    end = float(item["end_hours_ago"])
                except (KeyError, TypeError, ValueError):
                    continue
                if abs(start - float(landmark)) >= 1e-9 or abs(end) >= 1e-9:
                    continue
                if variable not in (item.get("variables") or []):
                    continue
                if int(item.get("n_matched") or 0) == 0:
                    total_zero = True
                if _matched_for(full_rows, variable, start, end, cutoff) == 0:
                    per_var_zero = True
                if item.get("variables") == [variable] and \
                        _matched_for(full_rows, variable, start, end,
                                     cutoff) == 0:
                    single_var_zero = True
            if direct_full or total_zero:
                stats["justified_current"] += 1
                by_stratum[stratum]["justified_current"] += 1
            if direct_full or per_var_zero:
                stats["justified_per_variable"] += 1
                by_stratum[stratum]["justified_per_variable"] += 1
            if direct_full or single_var_zero:
                stats["justified_single_var_query"] += 1
                by_stratum[stratum]["justified_single_var_query"] += 1
    payload = {
        "check_version": "formal_absence_feasibility_20261105_01",
        "cohort": "query_formal_v1_20261105_02",
        "n_cases": len(cases),
        "policy": "T_rule deterministic gap-driven rule",
        "stats": dict(stats),
        "by_stratum": {key: dict(value) for key, value in by_stratum.items()},
        "boundary": (
            "Structural feasibility only; no model outputs. 'justified_current' "
            "uses total n_matched == 0, the only per-query absence signal in v3. "
            "'justified_per_variable' would require the environment to return "
            "per-variable match counts. 'justified_single_var_query' would "
            "require one query per variable."),
        "development_only": False,
        "clinical_signoff": False,
    }
    out = os.path.join(BASE, "09_formal_absence_feasibility_20261105_01.json")
    with open(out, "w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True)
    os.chmod(out, 0o600)
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()