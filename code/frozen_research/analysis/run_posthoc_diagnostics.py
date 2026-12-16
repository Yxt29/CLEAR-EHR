#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Deterministic post-hoc diagnostics for the CLEAR-EHR JBI supplement.

Label: post-hoc diagnostic.  This script never calls a model and never writes
inside a frozen run directory.  It reads the frozen formal and replication
cohorts and report logs, replays stored query logs into fresh environments,
reruns the frozen deterministic policies/compiler, and writes one aggregate
JSON under ``outputs/jbi_posthoc/``.

Checks that fail loudly (no silent continuation):
  * every stored Q-agent query log must replay to the stored visible-row count;
  * every rerun Q-compiler must reproduce the stored Q-compiler CC and ESC;
  * the formal T-fixed rerun must reproduce the stored T-fixed CC and ESC;
  * the paired Newcombe implementation must reproduce the statsmodels method-10
    reference example for table [[10, 5], [2, 20]].
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone

from scipy.stats import binomtest

REPO = "/root/resp_evidence_agent_20261103_01"
BASE = os.path.join(REPO, "08_query_env_20261105_01")
V4_BASE = os.path.join(REPO, "04_pilot", "runner_v4_20261105")
FORMAL_VERSION = "query_formal_v1_20261105_02"
REP_VERSION = "query_replication_v1_20261107_01"
FORMAL_RUN = "query_formal_run_v1_20261105_01"
REP_RUN = "query_replication_run_v1_20261107_01"
OUT_PATH = os.path.join(REPO, "outputs", "jbi_posthoc", "posthoc_metrics.json")

sys.path.insert(0, BASE)
sys.path.insert(0, V4_BASE)

from query_env_20261105_02 import QueryEnvironment, REQUIRED_VARS  # noqa: E402
from query_compiler_20261105_01 import run_compiler  # noqa: E402
from systems_v4_20261105 import run_template  # noqa: E402
from run_query_pilot_v3_20261105_01 import (  # noqa: E402
    fixed_chunks_policy,
    evaluate,
)

Z = 1.959963984540054
POSTHOC_LABEL = "post-hoc diagnostic"


# ---------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------
def wilson_ci(k, n):
    """Unrounded Wilson score interval for k/n."""
    if n == 0:
        return None, None
    p = k / n
    den = 1.0 + Z * Z / n
    centre = (p + Z * Z / (2.0 * n)) / den
    half = Z * math.sqrt(p * (1.0 - p) / n + Z * Z / (4.0 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def newcombe_paired(table):
    """Newcombe method 10 for paired proportions.

    table = [[n11, n12], [n21, n22]], rows = arm 1 success/failure,
    columns = arm 2 success/failure.  Exact transcription of statsmodels
    ``confint_proportions_paired`` (method="newcomb").
    """
    n11, n12, n21, n22 = (int(table[0][0]), int(table[0][1]),
                          int(table[1][0]), int(table[1][1]))
    n = n11 + n12 + n21 + n22
    if n <= 0:
        raise ValueError("empty paired table")
    p1 = (n11 + n12) / n
    p2 = (n11 + n21) / n
    diff = p1 - p2
    l1, u1 = wilson_ci(n11 + n12, n)
    l2, u2 = wilson_ci(n11 + n21, n)
    marg_prod = ((n11 + n12) * (n21 + n22)
                 * (n11 + n21) * (n12 + n22))
    if marg_prod == 0:
        phi = 0.0
    else:
        cov = n11 * n22 - n12 * n21
        if cov > 0:
            cov = max(cov - n / 2.0, 0.0)
        phi = cov / math.sqrt(marg_prod)
    low = diff - math.sqrt(
        (p1 - l1) ** 2 - 2.0 * phi * (p1 - l1) * (u2 - p2)
        + (u2 - p2) ** 2)
    upp = diff + math.sqrt(
        (u1 - p1) ** 2 - 2.0 * phi * (u1 - p1) * (p2 - l2)
        + (p2 - l2) ** 2)
    return low, upp


def mcnemar_exact(b, c):
    """Exact two-sided McNemar p-value from discordant counts b and c."""
    total = b + c
    if total == 0:
        return 1.0
    return float(binomtest(min(b, c), total, 0.5).pvalue)


def paired_block(arm1, arm2, keyed1, keyed2, metric):
    both = only1 = only2 = neither = 0
    n = 0
    for key in sorted(keyed1):
        if key not in keyed2:
            raise RuntimeError(f"pairing_missing:{key}")
        a = bool(keyed1[key].get(metric))
        b = bool(keyed2[key].get(metric))
        n += 1
        if a and b:
            both += 1
        elif a and not b:
            only1 += 1
        elif b and not a:
            only2 += 1
        else:
            neither += 1
    table = [[both, only1], [only2, neither]]
    low, upp = newcombe_paired(table)
    rate1 = (both + only1) / n if n else None
    rate2 = (both + only2) / n if n else None
    return {
        "n": n,
        "metric": metric,
        "table": {
            "both": both,
            "only_arm1": only1,
            "only_arm2": only2,
            "neither": neither,
        },
        "rate_arm1": rate1,
        "rate_arm2": rate2,
        "paired_difference_arm1_minus_arm2": (rate1 - rate2) if n else None,
        "newcombe_method10_ci95": [low, upp],
        "mcnemar_exact_two_sided_p": mcnemar_exact(only1, only2),
    }


# ---------------------------------------------------------------------------
# data loading / replay
# ---------------------------------------------------------------------------
def load_cases(version):
    path = os.path.join(BASE, version, "cases")
    cases = {}
    for name in sorted(os.listdir(path)):
        if not name.endswith(".json"):
            continue
        with open(os.path.join(path, name), encoding="utf-8") as stream:
            case = json.load(stream)
        cases[case["case_key"]] = case
    return cases


def load_reports(run_version):
    path = os.path.join(BASE, "runs", run_version, "reports.jsonl")
    arms = defaultdict(dict)
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            arms[row["arm"]][row["case_key"]] = row
    return arms, path


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def case_context(case):
    initial_env = QueryEnvironment(case)
    initial_case = initial_env.report_case()
    full_env = QueryEnvironment(case)
    full_env.visible_ids = {row["evidence_id"] for row in full_env.full_rows}
    full_case = full_env.oracle_case()
    full_case["oracle_status"] = full_env.oracle_status()[0]
    return initial_env, initial_case, full_case


def replay_environment(case, query_log):
    env = QueryEnvironment(case)
    for item in query_log or []:
        env.query(item.get("variables"), item.get("start_hours_ago"),
                  item.get("end_hours_ago"))
    return env


def replay_with_selection(case, query_log):
    """Replay a query log and record each successful query's matched/selected IDs."""
    env = QueryEnvironment(case)
    records = []
    pending = {}
    original_select = env._select

    def recording_select(matched):
        selected = original_select(matched)
        records.append({
            "query_index": len(env.query_log()) + 1,
            "variables": list(pending.get("variables") or []),
            "start_hours_ago": pending.get("start_hours_ago"),
            "end_hours_ago": pending.get("end_hours_ago"),
            "matched_ids": {row["evidence_id"] for row in matched},
            "selected_ids": {row["evidence_id"] for row in selected},
            "n_matched": len(matched),
            "n_selected": len(selected),
            "cap_limited": len(matched) > len(selected),
        })
        return selected

    env._select = recording_select
    for item in query_log or []:
        pending = item
        env.query(item.get("variables"), item.get("start_hours_ago"),
                  item.get("end_hours_ago"))
    return env, records


def view_completeness(case, view_case, visible_ids):
    oracle_env = QueryEnvironment(case)
    oracle_rows = oracle_env.oracle_case()["evidence"]
    by_var = defaultdict(list)
    for row in oracle_rows:
        by_var[row["variable"]].append(row)
    available = [name for name in REQUIRED_VARS if by_var.get(name)]
    view_vars = {row["variable"] for row in (view_case.get("evidence") or [])}
    latest = {name: max(by_var[name],
                        key=lambda row: (row["time"], row["evidence_id"]))
              for name in available}
    complete = (all(name in view_vars for name in available)
                and all(latest[name]["evidence_id"] in visible_ids
                        for name in available))
    return {
        "complete": bool(complete),
        "available_required": available,
        "missing_vars": [name for name in available if name not in view_vars],
        "missing_latest": [name for name in available
                           if latest[name]["evidence_id"] not in visible_ids],
    }


def result_view_metrics(case, env, view_case, full_case, initial_env, result):
    evaluation, query_summary = evaluate(
        env, full_case, view_case, result, initial_env)
    completeness = view_completeness(
        case, view_case, {row["evidence_id"] for row in view_case["evidence"]})
    return evaluation, query_summary, completeness


def run_tfixed(case):
    initial_env, _, full_case = case_context(case)
    env = QueryEnvironment(case)
    fixed_chunks_policy(env)
    view_case = env.report_case()
    result = run_template(view_case)
    evaluation, qsummary, completeness = result_view_metrics(
        case, env, view_case, full_case, initial_env, result)
    compiler_result = run_compiler(view_case, query_log=env.query_log())
    compiler_evaluation, _, _ = result_view_metrics(
        case, env, view_case, full_case, initial_env, compiler_result)
    return {
        "evaluation": evaluation,
        "query_summary": qsummary,
        "view_completeness": completeness,
        "compiler_evaluation": compiler_evaluation,
        "template_gate_failures": sum(
            1 for gate in result.get("gate_results") or [] if not gate.passed),
        "query_log": env.query_log(),
        "view_rows": len(view_case["evidence"]),
    }


# ---------------------------------------------------------------------------
# Diagnostic 2A
# ---------------------------------------------------------------------------
def diagnostic_2a(formal_cases, rep_cases, formal_arms, rep_arms):
    # Formal rerun must reproduce the stored T-fixed arm exactly.
    formal_tfixed = {}
    stored_mismatches = []
    for key, case in formal_cases.items():
        item = run_tfixed(case)
        formal_tfixed[key] = item
        stored = formal_arms["T_fixed"][key]["evaluation"]
        for metric in ("correct_completion",
                       "evidence_sufficient_completion"):
            if bool(item["evaluation"].get(metric)) != bool(stored.get(metric)):
                stored_mismatches.append({
                    "case_key": key, "metric": metric,
                    "rerun": bool(item["evaluation"].get(metric)),
                    "stored": bool(stored.get(metric)),
                })
    if stored_mismatches:
        raise RuntimeError(f"formal_tfixed_stored_mismatch:{stored_mismatches[:5]}")

    rep_tfixed = {}
    rep_view_incomplete = []
    for key, case in rep_cases.items():
        item = run_tfixed(case)
        rep_tfixed[key] = item
        if not item["view_completeness"]["complete"]:
            rep_view_incomplete.append({
                "case_key": key,
                "missing_vars": item["view_completeness"]["missing_vars"],
                "missing_latest": item["view_completeness"]["missing_latest"],
            })

    def metric_summary(items, key_name):
        n = len(items)
        cc = sum(bool(item["evaluation"].get("correct_completion"))
                 for item in items.values())
        esc = sum(bool(item["evaluation"].get("evidence_sufficient_completion"))
                  for item in items.values())
        complete = sum(bool(item["view_completeness"]["complete"])
                       for item in items.values())
        compiler_cc = sum(bool(item["compiler_evaluation"].get("correct_completion"))
                          for item in items.values())
        compiler_esc = sum(
            bool(item["compiler_evaluation"].get("evidence_sufficient_completion"))
            for item in items.values())
        gate_failures = sum(item["template_gate_failures"]
                            for item in items.values())
        return {
            key_name: n,
            "cc": cc,
            "cc_rate": cc / n if n else None,
            "cc_wilson_ci95": list(wilson_ci(cc, n)),
            "esc": esc,
            "esc_rate": esc / n if n else None,
            "esc_wilson_ci95": list(wilson_ci(esc, n)),
            "latest_state_view_complete": complete,
            "latest_state_view_complete_rate": complete / n if n else None,
            "same_view_compiler_cc": compiler_cc,
            "same_view_compiler_cc_rate": compiler_cc / n if n else None,
            "same_view_compiler_cc_wilson_ci95": list(wilson_ci(compiler_cc, n)),
            "same_view_compiler_esc": compiler_esc,
            "same_view_compiler_esc_rate": compiler_esc / n if n else None,
            "template_gate_failures": gate_failures,
        }

    formal_trule_eval = {k: row["evaluation"]
                         for k, row in formal_arms["T_rule"].items()}
    rep_trule_eval = {k: row["evaluation"]
                      for k, row in rep_arms["T_rule"].items()}
    formal_tfixed_eval = {k: item["evaluation"]
                          for k, item in formal_tfixed.items()}
    rep_tfixed_eval = {k: item["evaluation"]
                       for k, item in rep_tfixed.items()}

    paired = {}
    for cohort, trule, tfixed in (
            ("formal", formal_trule_eval, formal_tfixed_eval),
            ("replication", rep_trule_eval, rep_tfixed_eval)):
        paired[cohort] = {
            "cc": paired_block("T_rule", "T_fixed", trule, tfixed,
                               "correct_completion"),
            "esc": paired_block("T_rule", "T_fixed", trule, tfixed,
                                "evidence_sufficient_completion"),
        }

    return {
        "formal_tfixed": metric_summary(formal_tfixed, "n"),
        "replication_tfixed": metric_summary(rep_tfixed, "n"),
        "formal_tfixed_stored_mismatches": stored_mismatches,
        "replication_view_incomplete_cases": rep_view_incomplete,
        "paired_trule_vs_tfixed": paired,
        "policy_ranking_note": (
            "T-rule has higher CC and lower ESC than T-fixed in both cohorts; "
            "the CC/ESC ranking reversal is descriptive and the two endpoints "
            "are not interchangeable."),
    }


# ---------------------------------------------------------------------------
# Diagnostic 2B
# ---------------------------------------------------------------------------
def _uncertainty_reasons(obj, names=REQUIRED_VARS):
    out = {}
    for item in (obj or {}).get("uncertainties") or []:
        text = " ".join(str(item.get(k, "")) for k in ("item", "next_check"))
        for name in names:
            if name in text:
                out.setdefault(name, []).append(item.get("reason"))
    return out


def diagnostic_2b(cases, arms, cohort):
    qagent = arms["Q_agent"]
    compiler_stored = arms["Q_compiler"]
    records = {}
    replay_mismatches = []
    compiler_mismatches = []
    template_gate_failures = 0

    for key, case in cases.items():
        row = qagent[key]
        qlog = (row.get("query") or {}).get("query_log") or []
        env = replay_environment(case, qlog)
        view_case = env.report_case()
        visible_ids = {r["evidence_id"] for r in view_case["evidence"]}
        expected_rows = int((row.get("query") or {}).get("final_visible_rows"))
        if len(view_case["evidence"]) != expected_rows:
            replay_mismatches.append({
                "case_key": key,
                "replayed_rows": len(view_case["evidence"]),
                "stored_rows": expected_rows,
            })

        _, _, full_case = case_context(case)
        initial_env = QueryEnvironment(case)
        template_result = run_template(view_case)
        template_gate_failures += sum(
            1 for gate in template_result.get("gate_results") or []
            if not gate.passed)
        template_eval, _, _ = result_view_metrics(
            case, env, view_case, full_case, initial_env, template_result)

        compiler_result = run_compiler(view_case, query_log=env.query_log())
        compiler_eval, _, _ = result_view_metrics(
            case, env, view_case, full_case, initial_env, compiler_result)
        stored_eval = compiler_stored[key]["evaluation"]
        for metric in ("correct_completion",
                       "evidence_sufficient_completion"):
            if bool(compiler_eval.get(metric)) != bool(stored_eval.get(metric)):
                compiler_mismatches.append({
                    "case_key": key, "metric": metric,
                    "rerun": bool(compiler_eval.get(metric)),
                    "stored": bool(stored_eval.get(metric)),
                })

        records[key] = {
            "template_eval": template_eval,
            "compiler_eval": compiler_eval,
            "template_obj": template_result.get("final_obj"),
            "compiler_obj": compiler_result.get("final_obj"),
            "view_rows": len(view_case["evidence"]),
            "visible_ids": visible_ids,
            "query_log": qlog,
        }

    if replay_mismatches:
        raise RuntimeError(f"{cohort}_qagent_replay_mismatch:{replay_mismatches[:5]}")
    if compiler_mismatches:
        raise RuntimeError(
            f"{cohort}_compiler_rerun_mismatch:{compiler_mismatches[:5]}")

    def two_by_two(metric):
        cells = Counter()
        diffs = []
        for key, rec in records.items():
            t = bool(rec["template_eval"].get(metric))
            c = bool(rec["compiler_eval"].get(metric))
            if t and c:
                cells["both_pass"] += 1
            elif t and not c:
                cells["template_only"] += 1
                diffs.append(key)
            elif c and not t:
                cells["compiler_only"] += 1
                diffs.append(key)
            else:
                cells["both_fail"] += 1
        return dict(cells), sorted(diffs)

    cc_cells, cc_diffs = two_by_two("correct_completion")
    esc_cells, esc_diffs = two_by_two("evidence_sufficient_completion")
    n = len(records)
    template_cc = sum(bool(r["template_eval"].get("correct_completion"))
                      for r in records.values())
    template_esc = sum(bool(r["template_eval"].get(
        "evidence_sufficient_completion")) for r in records.values())

    case_diffs = []
    for key in sorted(set(cc_diffs) | set(esc_diffs)):
        rec = records[key]
        te = rec["template_eval"]
        ce = rec["compiler_eval"]
        absent = [name for name in REQUIRED_VARS
                  if name in te.get("absence_justification", {})]
        absence_detail = {}
        for name in absent:
            item = te["absence_justification"][name]
            absence_detail[name] = {
                "template_reasons": _uncertainty_reasons(
                    rec["template_obj"]).get(name),
                "compiler_reasons": _uncertainty_reasons(
                    rec["compiler_obj"]).get(name),
                "direct_full_view": item.get("direct_full_view"),
                "full_window_queries": item.get("full_window_queries"),
                "query_justified": item.get("query_justified"),
                "justified": item.get("justified"),
            }
        case_diffs.append({
            "case_key": key,
            "template_cc": bool(te.get("correct_completion")),
            "compiler_cc": bool(ce.get("correct_completion")),
            "template_esc": bool(te.get("evidence_sufficient_completion")),
            "compiler_esc": bool(ce.get("evidence_sufficient_completion")),
            "template_absence_ok": bool(te.get("absence_ok")),
            "compiler_absence_ok": bool(ce.get("absence_ok")),
            "absent_required_variables": absent,
            "absence_detail": absence_detail,
            "view_rows": rec["view_rows"],
        })

    return {
        "cohort": cohort,
        "n": n,
        "template_cc": template_cc,
        "template_cc_rate": template_cc / n,
        "template_cc_wilson_ci95": list(wilson_ci(template_cc, n)),
        "template_esc": template_esc,
        "template_esc_rate": template_esc / n,
        "template_esc_wilson_ci95": list(wilson_ci(template_esc, n)),
        "template_gate_failures": template_gate_failures,
        "compiler_rerun_mismatches": compiler_mismatches,
        "qagent_replay_mismatches": replay_mismatches,
        "cc_concordance_vs_qcompiler": cc_cells,
        "cc_disagreement_case_keys": cc_diffs,
        "esc_concordance_vs_qcompiler": esc_cells,
        "esc_disagreement_case_keys": esc_diffs,
        "case_level_diffs": case_diffs,
        "note": (
            "Template replay simulates 100% gate rejection on the exact stored "
            "Q-agent acquired view; no model call and no new retrieval."),
    }


# ---------------------------------------------------------------------------
# Diagnostic 2C
# ---------------------------------------------------------------------------
def _hours_ago(cutoff, time_text):
    return (cutoff - datetime.fromisoformat(time_text)).total_seconds() / 3600.0


def _covered_by_query(baseline_time, variable, record, cutoff):
    if variable not in (record.get("variables") or []):
        return False
    try:
        start = float(record.get("start_hours_ago"))
        end = float(record.get("end_hours_ago"))
    except (TypeError, ValueError):
        return False
    hours = _hours_ago(cutoff, baseline_time)
    return end - 1e-9 <= hours <= start + 1e-9


def _classify_baseline(case, baseline, variable, visible_ids, selections):
    baseline_id = baseline["evidence_id"]
    if baseline_id in visible_ids:
        return "visible_baseline"
    cutoff = datetime.fromisoformat(case["cutoff"])
    covering = [rec for rec in selections
                if _covered_by_query(baseline["time"], variable, rec, cutoff)]
    if any(baseline_id in rec["selected_ids"] for rec in covering):
        return "selected_but_not_visible"
    if any(baseline_id in rec["matched_ids"] for rec in covering):
        return "ii_endpoint_cap_drop"
    if covering:
        return "coverage_query_no_match"
    lookback = int((case.get("query_policy") or {}).get(
        "initial_lookback_hours") or 0)
    if _hours_ago(cutoff, baseline["time"]) > lookback + 1e-9:
        return "i_unqueried_early"
    return "unqueried_recent"


def _conflict_covered(group, report):
    for item in (report or {}).get("conflicts") or []:
        if (item.get("variable") == group.get("variable")
                and set(group.get("evidence_ids") or []).issubset(
                    set(item.get("evidence_ids") or []))):
            return True
    return False


def diagnostic_2c(cases, arms, cohort):
    qagent = arms["Q_agent"]
    compiler_rows = arms["Q_compiler"]
    esc_failures = []
    cc_prerequisite = []
    details = []
    cause_counts = Counter()
    change_case_subtypes = Counter()
    wrong_subtypes = Counter()
    conflict_group_counts = Counter()
    conflict_case_counts = Counter()
    change_failing_cases = 0
    wrong_instances = 0
    spurious_instances = 0

    for key, case in cases.items():
        qlog = (qagent[key].get("query") or {}).get("query_log") or []
        env, selections = replay_with_selection(case, qlog)
        view_case = env.report_case()
        visible_ids = {row["evidence_id"] for row in view_case["evidence"]}
        compiler_result = run_compiler(view_case, query_log=env.query_log())
        _, _, full_case = case_context(case)
        initial_env = QueryEnvironment(case)
        evaluation, _, _ = result_view_metrics(
            case, env, view_case, full_case, initial_env, compiler_result)
        stored = compiler_rows[key]["evaluation"]
        if (bool(evaluation.get("correct_completion"))
                != bool(stored.get("correct_completion"))
                or bool(evaluation.get("evidence_sufficient_completion"))
                != bool(stored.get("evidence_sufficient_completion"))):
            raise RuntimeError(f"compiler_2c_mismatch:{cohort}:{key}")
        if evaluation.get("evidence_sufficient_completion"):
            continue
        esc_failures.append(key)
        if not evaluation.get("correct_completion"):
            cc_prerequisite.append(key)
            cause_counts["cc_prerequisite"] += 1
            continue

        change_ok = bool(evaluation.get("change_ok"))
        conflict_ok = bool(evaluation.get("conflict_ok"))
        if not change_ok and not conflict_ok:
            cause_counts["both"] += 1
            cause = "both"
        elif not change_ok:
            cause_counts["change_only"] += 1
            cause = "change_only"
        elif not conflict_ok:
            cause_counts["conflict_only"] += 1
            cause = "conflict_only"
        else:
            raise RuntimeError(f"esc_failure_without_cause:{cohort}:{key}")

        report = compiler_result.get("final_obj") or {}
        oracle_rows = full_case["evidence"]
        by_var = defaultdict(list)
        for row in oracle_rows:
            by_var[row["variable"]].append(row)
        change_vars = {name: sorted(group,
                                     key=lambda r: (r["time"], r["evidence_id"]))
                       for name, group in by_var.items()
                       if name in REQUIRED_VARS and len(group) >= 2}
        report_changes = {item.get("variable"): item
                          for item in report.get("changes") or []
                          if item.get("variable")}

        case_subtypes = set()
        wrong_rows = []
        for name in evaluation.get("wrong_changes") or []:
            wrong_instances += 1
            group = change_vars[name]
            baseline = group[0]
            outcome = _classify_baseline(
                case, baseline, name, visible_ids, selections)
            if outcome == "i_unqueried_early":
                subtype = "i_unqueried_early"
            elif outcome == "ii_endpoint_cap_drop":
                subtype = "ii_endpoint_cap_drop"
            else:
                subtype = outcome
            wrong_subtypes[subtype] += 1
            case_subtypes.add(subtype)
            wrong_rows.append({
                "variable": name,
                "report_change_present": name in report_changes,
                "baseline_evidence_id": baseline["evidence_id"],
                "baseline_time": baseline["time"],
                "baseline_value": baseline["value"],
                "oracle_latest_value": group[-1]["value"],
                "baseline_in_VA": baseline["evidence_id"] in visible_ids,
                "subtype": subtype,
            })

        spurious_rows = []
        for name in evaluation.get("spurious_changes") or []:
            spurious_instances += 1
            wrong_subtypes["iii_spurious_change"] += 1
            case_subtypes.add("iii_spurious_change")
            spurious_rows.append({"variable": name, "subtype": "iii_spurious_change"})

        if case_subtypes:
            change_failing_cases += 1
            for subtype in case_subtypes:
                change_case_subtypes[subtype] += 1

        oracle_groups = full_case.get("conflict_groups") or []
        failed_groups = []
        for group in oracle_groups:
            if _conflict_covered(group, report):
                continue
            members = set(group.get("evidence_ids") or [])
            all_visible = members.issubset(visible_ids)
            same_time = bool(group.get("unresolved_by_recency"))
            conflict_group_counts["failed_groups"] += 1
            if all_visible:
                conflict_group_counts["all_members_visible_in_VA"] += 1
            else:
                conflict_group_counts["any_member_outside_VA"] += 1
            if same_time:
                conflict_group_counts["same_timestamp_unresolved"] += 1
            else:
                conflict_group_counts["recency_resolvable"] += 1
            failed_groups.append({
                "group_id": group.get("group_id"),
                "variable": group.get("variable"),
                "evidence_ids": list(group.get("evidence_ids") or []),
                "all_members_visible_in_VA": all_visible,
                "any_member_outside_VA": not all_visible,
                "same_timestamp_unresolved": same_time,
            })
        if failed_groups:
            conflict_case_counts["conflict_failing_cases"] += 1
            if any(g["any_member_outside_VA"] for g in failed_groups):
                conflict_case_counts["at_least_one_group_outside_VA"] += 1
            if any(g["same_timestamp_unresolved"] for g in failed_groups):
                conflict_case_counts["at_least_one_same_timestamp_group"] += 1

        details.append({
            "case_key": key,
            "cause": cause,
            "change_ok": change_ok,
            "conflict_ok": conflict_ok,
            "wrong_change_instances": len(wrong_rows),
            "spurious_change_instances": len(spurious_rows),
            "wrong_changes": wrong_rows,
            "spurious_changes": spurious_rows,
            "conflict_groups_failed": failed_groups,
        })

    if sum(cause_counts.values()) != len(esc_failures):
        raise RuntimeError(
            f"2c_cause_partition_mismatch:{cohort}:"
            f"{sum(cause_counts.values())}!={len(esc_failures)}")
    if len(cc_prerequisite) + len(details) != len(esc_failures):
        raise RuntimeError(f"2c_detail_partition_mismatch:{cohort}")

    n = len(cases)
    return {
        "cohort": cohort,
        "n": n,
        "esc_failures": len(esc_failures),
        "esc_passes": n - len(esc_failures),
        "cause_partition": dict(cause_counts),
        "cc_prerequisite": {
            "n": len(cc_prerequisite),
            "case_keys": sorted(cc_prerequisite),
        },
        "cc_pass_esc_fail": {
            "n": len(details),
            "case_keys": sorted(d["case_key"] for d in details),
        },
        "change_fidelity": {
            "failing_cases": change_failing_cases,
            "case_subtype_counts": dict(change_case_subtypes),
            "wrong_change_variable_instances": wrong_instances,
            "wrong_change_subtype_counts": dict(wrong_subtypes),
            "spurious_change_instances": spurious_instances,
            "operational_definitions": {
                "i_unqueried_early": (
                    "oracle earliest baseline row is outside the initial "
                    "lookback and no stored query covered its variable/time"),
                "ii_endpoint_cap_drop": (
                    "a stored query covered the baseline variable/time and "
                    "matched the baseline row, but endpoint selection did not "
                    "return it"),
                "iii_spurious_change": (
                    "report emitted a change for a required variable with fewer "
                    "than two oracle rows"),
                "visible_baseline": (
                    "baseline row was already visible but the report change was "
                    "missing or wrong; reported separately, not an endpoint-cap "
                    "failure"),
            },
        },
        "conflict_coverage": {
            "failing_cases": conflict_case_counts["conflict_failing_cases"],
            "failed_groups": conflict_group_counts["failed_groups"],
            "all_members_visible_in_VA": conflict_group_counts[
                "all_members_visible_in_VA"],
            "any_member_outside_VA": conflict_group_counts[
                "any_member_outside_VA"],
            "same_timestamp_unresolved_groups": conflict_group_counts[
                "same_timestamp_unresolved"],
            "recency_resolvable_groups": conflict_group_counts[
                "recency_resolvable"],
            "case_counts": dict(conflict_case_counts),
        },
        "details": details,
    }


# ---------------------------------------------------------------------------
# T-full template vs compiler absence-rule diagnostic
# ---------------------------------------------------------------------------
def tfull_compiler_diagnostic(formal_cases, formal_arms):
    stored_tfull = formal_arms["T_full"]
    stored_template_cc = sum(
        bool(row["evaluation"].get("correct_completion"))
        for row in stored_tfull.values())
    failures = []
    cc = 0
    esc = 0
    other_failure_fields = Counter()
    for key, case in formal_cases.items():
        initial_env, _, full_case = case_context(case)
        env = QueryEnvironment(case)
        env.visible_ids = {row["evidence_id"] for row in env.full_rows}
        view_case = env.oracle_case()
        result = run_compiler(view_case, query_log=[])
        evaluation, _, _ = result_view_metrics(
            case, env, view_case, full_case, initial_env, result)
        if evaluation.get("correct_completion"):
            cc += 1
            esc += int(bool(evaluation.get(
                "evidence_sufficient_completion")))
            continue
        failure_fields = [field for field in (
            "status_ok", "coverage_ok", "latest_ok", "state_citation_ok",
            "absence_ok", "conflict_ok", "change_ok") if not evaluation.get(field)]
        for field in failure_fields:
            other_failure_fields[field] += 1
        failures.append({
            "case_key": key,
            "failure_fields": failure_fields,
            "absent_required_variables": [
                name for name in REQUIRED_VARS
                if name not in {row["variable"] for row in view_case["evidence"]}],
            "compiler_uncertainty_reasons": _uncertainty_reasons(
                result.get("final_obj")),
        })
    if cc + len(failures) != len(formal_cases):
        raise RuntimeError("tfull_compiler_count_mismatch")
    all_absence_only = all(
        item["failure_fields"] == ["absence_ok"] for item in failures)
    return {
        "cohort": "formal",
        "n": len(formal_cases),
        "stored_tfull_template_cc": stored_template_cc,
        "tfull_compiler_cc": cc,
        "tfull_compiler_esc": esc,
        "tfull_compiler_failures": len(failures),
        "failure_field_counts": dict(other_failure_fields),
        "all_failures_absence_only": all_absence_only,
        "failure_case_keys": [item["case_key"] for item in failures],
        "explanation": (
            "The compiler declares missing_data only after a full-window query "
            "with total n_matched == 0. The oracle full view has no query log, "
            "so truly absent required variables are emitted as "
            "insufficient_points and the evaluator marks undeclared absence. "
            "The template declares every absent variable as missing_data "
            "unconditionally, and the direct full view justifies those "
            "declarations. This is a compiler-limitation diagnostic, not a "
            "reporter-quality comparison."),
    }


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    # Reference test for the exact paired Newcombe implementation.
    ref_low, ref_upp = newcombe_paired([[10, 5], [2, 20]])
    if (abs(ref_low - (-0.06439260507116965)) > 1e-12
            or abs(ref_upp - 0.22111601789582339) > 1e-12):
        raise RuntimeError(f"newcombe_selftest_failed:{ref_low},{ref_upp}")

    formal_cases = load_cases(FORMAL_VERSION)
    rep_cases = load_cases(REP_VERSION)
    if len(formal_cases) != 100 or len(rep_cases) != 100:
        raise RuntimeError("cohort_size_not_100")
    formal_arms, formal_reports_path = load_reports(FORMAL_RUN)
    rep_arms, rep_reports_path = load_reports(REP_RUN)
    for name, arms in (("formal", formal_arms), ("replication", rep_arms)):
        for arm in ("T_rule", "Q_agent", "Q_compiler"):
            if len(arms.get(arm) or {}) != 100:
                raise RuntimeError(f"arm_count:{name}:{arm}")

    diag_2a = diagnostic_2a(formal_cases, rep_cases, formal_arms, rep_arms)
    diag_2b_formal = diagnostic_2b(formal_cases, formal_arms, "formal")
    diag_2b_rep = diagnostic_2b(rep_cases, rep_arms, "replication")
    diag_2c_formal = diagnostic_2c(formal_cases, formal_arms, "formal")
    diag_2c_rep = diagnostic_2c(rep_cases, rep_arms, "replication")
    tfull = tfull_compiler_diagnostic(formal_cases, formal_arms)

    # Hard verification against the prior deterministic prototype.
    checks = {
        "replication_tfixed_cc_74": (
            diag_2a["replication_tfixed"]["cc"] == 74),
        "replication_tfixed_esc_58": (
            diag_2a["replication_tfixed"]["esc"] == 58),
        "replication_tfixed_view_complete_74": (
            diag_2a["replication_tfixed"]["latest_state_view_complete"] == 74),
        "replication_tfixed_compiler_cc_32": (
            diag_2a["replication_tfixed"]["same_view_compiler_cc"] == 32),
        "formal_replay_clean": (
            not diag_2a["formal_tfixed_stored_mismatches"]),
        "formal_fallback_cc_92": (
            diag_2b_formal["template_cc"] == 92),
        "rep_fallback_cc_95": (
            diag_2b_rep["template_cc"] == 95),
        "formal_compiler_rerun_clean": (
            not diag_2b_formal["compiler_rerun_mismatches"]),
        "rep_compiler_rerun_clean": (
            not diag_2b_rep["compiler_rerun_mismatches"]),
        "formal_2c_esc_failures_91": (
            diag_2c_formal["esc_failures"] == 91),
        "rep_2c_esc_failures_81": (
            diag_2c_rep["esc_failures"] == 81),
        "formal_2c_cc_prereq_9": (
            diag_2c_formal["cc_prerequisite"]["n"] == 9),
        "rep_2c_cc_prereq_5": (
            diag_2c_rep["cc_prerequisite"]["n"] == 5),
        "formal_2c_change_cases_73": (
            diag_2c_formal["change_fidelity"]["failing_cases"] == 73),
        "rep_2c_change_cases_75": (
            diag_2c_rep["change_fidelity"]["failing_cases"] == 75),
        "formal_2c_wrong_instances_153": (
            diag_2c_formal["change_fidelity"][
                "wrong_change_variable_instances"] == 153),
        "rep_2c_wrong_instances_156": (
            diag_2c_rep["change_fidelity"][
                "wrong_change_variable_instances"] == 156),
        "formal_2c_conflict_groups_31": (
            diag_2c_formal["conflict_coverage"]["failed_groups"] == 31),
        "rep_2c_conflict_groups_25": (
            diag_2c_rep["conflict_coverage"]["failed_groups"] == 25),
        "tfull_template_cc_100": (tfull["stored_tfull_template_cc"] == 100),
        "tfull_compiler_cc_60": (tfull["tfull_compiler_cc"] == 60),
    }
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise RuntimeError(f"verification_failed:{failed}")

    payload = {
        "artifact": "CLEAR_EHR_JBI_POSTHOC_METRICS",
        "label": POSTHOC_LABEL,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "scope": (
            "Deterministic CPU-only replay of frozen CLEAR-EHR active-query "
            "artifacts; no model call, no new retrieval, no frozen file write."),
        "provenance": {
            "repo": REPO,
            "script": os.path.abspath(__file__),
            "formal_cases": os.path.join(BASE, FORMAL_VERSION, "cases"),
            "replication_cases": os.path.join(BASE, REP_VERSION, "cases"),
            "formal_reports": formal_reports_path,
            "formal_reports_sha256": sha256_file(formal_reports_path),
            "replication_reports": rep_reports_path,
            "replication_reports_sha256": sha256_file(rep_reports_path),
            "formal_build_summary_sha256": sha256_file(os.path.join(
                BASE, FORMAL_VERSION, "build_summary.json")),
            "replication_build_summary_sha256": sha256_file(os.path.join(
                BASE, REP_VERSION, "build_summary.json")),
            "newcombe_selftest": {
                "table": [[10, 5], [2, 20]],
                "low": ref_low,
                "upp": ref_upp,
            },
        },
        "verification": {
            "all_checks_passed": True,
            "checks": checks,
        },
        "diagnostic_2a": diag_2a,
        "diagnostic_2b": {
            "formal": diag_2b_formal,
            "replication": diag_2b_rep,
        },
        "diagnostic_2c": {
            "formal": diag_2c_formal,
            "replication": diag_2c_rep,
        },
        "tfull_compiler_absence_diagnostic": tfull,
    }
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True)
    os.chmod(OUT_PATH, 0o600)
    print(f"wrote {OUT_PATH}")
    print(json.dumps({
        "2a_replication_tfixed": diag_2a["replication_tfixed"],
        "2b_formal_cc": diag_2b_formal["template_cc"],
        "2b_rep_cc": diag_2b_rep["template_cc"],
        "2c_formal_causes": diag_2c_formal["cause_partition"],
        "2c_rep_causes": diag_2c_rep["cause_partition"],
        "tfull_compiler_cc": tfull["tfull_compiler_cc"],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
