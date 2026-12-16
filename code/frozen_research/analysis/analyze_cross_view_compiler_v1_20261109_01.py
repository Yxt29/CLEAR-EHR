#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Cross-view compiler analysis for the active-query benchmark.

Applies the frozen deterministic evidence compiler to every existing acquired
view in the formal run and to the four replication views.  The compiler is a
reporter swap on a fixed view: it receives only the visible evidence, visible
conflict groups, and the stored query log.  It never reads the oracle ledger.

The analysis is post-hoc and descriptive.  It does not change the frozen run,
cohort, labels, gates, or primary endpoint, and it makes no clinical claim.

No model call, no network, no new data, no patient identifiers.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from collections import Counter, defaultdict

from scipy.stats import binomtest

BASE = "/root/resp_evidence_agent_20261103_01/08_query_env_20261105_01"
V4_BASE = "/root/resp_evidence_agent_20261103_01/04_pilot/runner_v4_20261105"
sys.path.insert(0, BASE)
sys.path.insert(0, V4_BASE)

import analyze_query_formal_v1_20261105_01 as fa  # noqa: E402
from evaluate_query_20261105_02 import evaluate_case  # noqa: E402
from gates_v4_20261105 import run_gates  # noqa: E402
from query_compiler_20261105_01 import (  # noqa: E402
    COMPILER_VERSION,
    run_compiler,
)
from query_env_20261105_02 import REQUIRED_VARS  # noqa: E402

OUT_DIR = os.path.join(BASE, "runs", "cross_view_compiler_20261109_01")
OUT_JSON = os.path.join(
    OUT_DIR, "analysis_cross_view_compiler_v1_20261109_01.json")
OUT_MD = os.path.join(
    OUT_DIR, "analysis_cross_view_compiler_v1_20261109_01.md")

FORMAL = {
    "cohort": "formal",
    "run_version": "query_formal_run_v1_20261105_01",
    "case_version": "query_formal_v1_20261105_02",
    "sentinel": "QUERY_FORMAL_RUN_SENTINEL_20261105_01.txt",
    "expected_reports": 900,
    "arms": ("T_initial", "T_full", "T_fixed", "T_rule",
             "D_initial", "E_initial", "Q_agent", "Q_compiler", "Q_nogap"),
}
REPLICATION = {
    "cohort": "replication",
    "run_version": "query_replication_run_v1_20261107_01",
    "case_version": "query_replication_v1_20261107_01",
    "sentinel": "QUERY_REPLICATION_RUN_SENTINEL_20261107_01.txt",
    "expected_reports": 400,
    "arms": ("T_rule", "E_initial", "Q_agent", "Q_compiler"),
}
COHORTS = (FORMAL, REPLICATION)
PRIMARY_COMPONENTS = ("status_ok", "coverage_ok", "latest_ok",
                      "state_citation_ok", "absence_ok", "gates_abc_clean")
ALL_COMPONENTS = PRIMARY_COMPONENTS + ("core_completion", "correct_completion",
                                       "evidence_sufficient_completion",
                                       "conflict_ok", "change_ok", "p7_ok",
                                       "under_answer", "over_answer")


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_sentinel(run_dir, name):
    path = os.path.join(run_dir, name)
    sentinel = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as stream:
            for line in stream:
                if "=" in line:
                    key, value = line.strip().split("=", 1)
                    sentinel[key] = value
    return sentinel, path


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


def case_manifest_sha(version):
    path = os.path.join(BASE, version, "cases")
    lines = []
    for name in sorted(os.listdir(path)):
        if name.endswith(".json"):
            lines.append(f"{name} {sha256_file(os.path.join(path, name))}")
    return sha256_text("\n".join(lines))


def load_reports(run_version):
    run_dir = os.path.join(BASE, "runs", run_version)
    path = os.path.join(run_dir, "reports.jsonl")
    rows = []
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                rows.append(json.loads(line))
    return run_dir, path, rows


def full_case(case):
    _, oracle = fa.oracle_view(case)
    return {
        "evidence": oracle["evidence"],
        "conflict_groups": oracle["conflict_groups"],
        "oracle_status": case["oracle_status_programmatic"],
        "landmark_hours": int(case["landmark_hours"]),
        "cutoff": case["cutoff"],
    }


def view_for(case, row):
    qlog = (row.get("query") or {}).get("query_log") or []
    if row.get("oracle_retrieval_arm"):
        return fa.oracle_view(case) + (qlog,)
    return fa.replay_view(case, qlog) + (qlog,)


def view_diagnostic(case, view_case):
    """Oracle-ledger view completeness, same definition as v03 audit."""
    oracle_rows = case["full_evidence"]
    by_var = defaultdict(list)
    for rec in oracle_rows:
        by_var[rec["variable"]].append(rec)
    available = [name for name in REQUIRED_VARS if by_var.get(name)]
    view_rows = view_case.get("evidence") or []
    view_ids = {rec["evidence_id"] for rec in view_rows}
    view_vars = {rec["variable"] for rec in view_rows}
    latest = {
        name: max(by_var[name],
                  key=lambda rec: (rec["time"], rec["evidence_id"]))["evidence_id"]
        for name in available
    }
    return {
        "complete": (all(name in view_vars for name in available)
                     and all(eid in view_ids for eid in latest.values())),
        "available_required": available,
        "missing_vars": [name for name in available if name not in view_vars],
        "missing_latest": [name for name in available
                           if latest[name] not in view_ids],
        "n_view_rows": len(view_rows),
        "n_oracle_rows": len(oracle_rows),
        "view_vars": sorted(view_vars),
    }


def paired_counts(original, compiler):
    out = Counter()
    for key in original:
        a = bool(original[key])
        b = bool(compiler[key])
        out["both"] += int(a and b)
        out["original_only"] += int(a and not b)
        out["compiler_only"] += int(b and not a)
        out["neither"] += int(not a and not b)
    out["n"] = len(original)
    out["discordant"] = out["original_only"] + out["compiler_only"]
    if out["discordant"]:
        out["mcnemar_exact_p"] = float(binomtest(
            min(out["original_only"], out["compiler_only"]),
            out["discordant"], 0.5, alternative="two-sided").pvalue)
    else:
        out["mcnemar_exact_p"] = 1.0
    b = out["original_only"]
    c = out["compiler_only"]
    n = out["n"]
    d = (c - b) / n
    var = (b + c - (c - b) ** 2 / n) / (n ** 2)
    se = math.sqrt(max(var, 0.0))
    out["difference_compiler_minus_original"] = round(d, 4)
    out["difference_ci95"] = [
        round(d - 1.959963984540054 * se, 4),
        round(d + 1.959963984540054 * se, 4),
    ]
    return dict(out)


def full_window_requests(qlog, variable, landmark_hours):
    out = []
    for item in qlog or []:
        if not item.get("ok"):
            continue
        try:
            start = float(item.get("start_hours_ago"))
            end = float(item.get("end_hours_ago"))
        except (TypeError, ValueError):
            continue
        if abs(start - float(landmark_hours)) >= 1e-9:
            continue
        if abs(end) >= 1e-9:
            continue
        if variable not in (item.get("variables") or []):
            continue
        out.append(item)
    return out


def absence_diagnostic(case, view_case, evaluation, qlog):
    """Decompose compiler primary failures, with no change to the compiler."""
    if evaluation.get("correct_completion"):
        return {"applicable": False}
    non_absence = [name for name in PRIMARY_COMPONENTS
                   if name != "absence_ok" and not evaluation.get(name)]
    if non_absence or evaluation.get("absence_ok"):
        return {"applicable": False, "other_component_failures": non_absence}
    view_rows = view_case.get("evidence") or []
    view_vars = {rec["variable"] for rec in view_rows}
    oracle_vars = {rec["variable"] for rec in case["full_evidence"]}
    missing = [name for name in REQUIRED_VARS if name not in view_vars]
    truly_absent = [name for name in missing if name not in oracle_vars]
    unresolved = [name for name in (evaluation.get("undeclared_absent_vars") or [])
                  if name in truly_absent]
    landmark = int(case["landmark_hours"])
    inferable = []
    no_full_window = []
    requested_but_not_inferable = []
    for name in unresolved:
        requests = full_window_requests(qlog, name, landmark)
        if not requests:
            no_full_window.append(name)
            continue
        # If a full-window query requested the variable, returned every matched
        # row, and the variable is absent from the entire view, the agent can
        # infer zero matches for that variable without oracle access.
        if any(int(item.get("n_matched") or 0) > 0
               and int(item.get("n_matched") or 0)
               == int(item.get("n_returned") or 0)
               for item in requests):
            inferable.append(name)
        else:
            requested_but_not_inferable.append(name)
    return {
        "applicable": True,
        "truly_absent_missing": truly_absent,
        "unresolved_missing": unresolved,
        "inferable_from_query_log": inferable,
        "no_full_window_query": no_full_window,
        "requested_but_not_inferable": requested_but_not_inferable,
        "fully_inferable": bool(unresolved)
        and len(inferable) == len(unresolved),
    }


def analyze_cohort(spec):
    run_dir, reports_path, reports = load_reports(spec["run_version"])
    sentinel, sentinel_path = load_sentinel(run_dir, spec["sentinel"])
    cases = load_cases(spec["case_version"])
    arms = spec["arms"]

    if sentinel.get("status") != "ok":
        raise SystemExit(f"sentinel_not_ok:{spec['cohort']}")
    if len(reports) != spec["expected_reports"]:
        raise SystemExit(
            f"reports_count:{spec['cohort']}:{len(reports)}")
    if len(cases) != 100:
        raise SystemExit(f"cases_count:{spec['cohort']}:{len(cases)}")
    if {row["case_key"] for row in reports} != set(cases):
        raise SystemExit(f"case_coverage:{spec['cohort']}")
    if {row["arm"] for row in reports} != set(arms):
        raise SystemExit(f"arm_set:{spec['cohort']}")
    if len({(row["arm"], row["case_key"]) for row in reports}) != len(reports):
        raise SystemExit(f"duplicate_report:{spec['cohort']}")

    by = {(row["arm"], row["case_key"]): row for row in reports}
    full_cases = {key: full_case(case) for key, case in cases.items()}
    stored_mismatches = []
    view_count_mismatches = []
    qcompiler_mismatches = []
    qlog_mismatches = []
    view_id_mismatches = []
    initial_obj_mismatches = []
    original_evals = {}
    compiler_evals = {}
    view_diags = {}
    qlogs = {}

    for row in reports:
        case = cases[row["case_key"]]
        full = full_cases[row["case_key"]]
        visible, view_case, qlog = view_for(case, row)
        qlogs[(row["arm"], row["case_key"])] = qlog
        diag = view_diagnostic(case, view_case)
        view_diags[(row["arm"], row["case_key"])] = diag
        stored_count = (row.get("query") or {}).get("final_visible_rows")
        if stored_count is not None and int(stored_count) != diag["n_view_rows"]:
            view_count_mismatches.append(
                (row["arm"], row["case_key"], int(stored_count),
                 diag["n_view_rows"]))
        fresh = evaluate_case(
            full, view_case, row["final_obj"],
            run_gates(view_case, row["final_obj"]), qlog)
        if fresh != row["evaluation"]:
            keys = sorted(key for key in set(fresh) | set(row["evaluation"])
                          if fresh.get(key) != (row["evaluation"] or {}).get(key))
            stored_mismatches.append((row["arm"], row["case_key"], keys))
        original_evals[(row["arm"], row["case_key"])] = fresh
        compiler = run_compiler(view_case, qlog)
        compiled = evaluate_case(
            full, view_case, compiler["final_obj"],
            compiler["gate_results"], qlog)
        compiler_evals[(row["arm"], row["case_key"])] = compiled

    if stored_mismatches:
        raise SystemExit(
            f"stored_evaluation_mismatch:{spec['cohort']}:"
            f"{len(stored_mismatches)}:{stored_mismatches[:3]}")
    if view_count_mismatches:
        raise SystemExit(
            f"view_count_mismatch:{spec['cohort']}:"
            f"{len(view_count_mismatches)}:{view_count_mismatches[:3]}")

    if "Q_agent" in arms and "Q_compiler" in arms:
        for case_key in sorted(cases):
            agent = by[("Q_agent", case_key)]
            compiler_row = by[("Q_compiler", case_key)]
            qa = qlogs[("Q_agent", case_key)]
            qc = qlogs[("Q_compiler", case_key)]
            if qa != qc:
                qlog_mismatches.append(case_key)
            view_a = fa.replay_view(cases[case_key], qa)[1]
            view_c = fa.replay_view(cases[case_key], qc)[1]
            ids_a = {rec["evidence_id"] for rec in view_a["evidence"]}
            ids_c = {rec["evidence_id"] for rec in view_c["evidence"]}
            if ids_a != ids_c:
                view_id_mismatches.append(case_key)
            fresh_obj = run_compiler(
                fa.replay_view(cases[case_key], qa)[1], qa)["final_obj"]
            if fresh_obj != compiler_row["final_obj"]:
                qcompiler_mismatches.append(
                    (case_key, "final_obj"))
            fresh_eval = compiler_evals[("Q_agent", case_key)]
            if fresh_eval != compiler_row["evaluation"]:
                qcompiler_mismatches.append(
                    (case_key, "evaluation"))
        if qlog_mismatches or view_id_mismatches or qcompiler_mismatches:
            raise SystemExit(
                f"qcompiler_validation_failed:{spec['cohort']}:"
                f"qlog={qlog_mismatches[:3]} view={view_id_mismatches[:3]} "
                f"obj={qcompiler_mismatches[:3]}")

    if spec["cohort"] == "formal":
        for case_key in sorted(cases):
            objs = []
            for arm in ("T_initial", "D_initial", "E_initial"):
                qlog = qlogs[(arm, case_key)]
                view_case = fa.replay_view(cases[case_key], qlog)[1]
                objs.append(run_compiler(view_case, qlog)["final_obj"])
            if not (objs[0] == objs[1] == objs[2]):
                initial_obj_mismatches.append(case_key)
        if initial_obj_mismatches:
            raise SystemExit(
                "initial_view_compiler_invariance_failed:"
                f"{initial_obj_mismatches[:5]}")

    arm_stats = {}
    for arm in arms:
        keys = sorted(cases)
        original_primary = {
            key: bool(original_evals[(arm, key)]["correct_completion"])
            for key in keys
        }
        compiler_primary = {
            key: bool(compiler_evals[(arm, key)]["correct_completion"])
            for key in keys
        }
        original_esc = {
            key: bool(original_evals[(arm, key)][
                "evidence_sufficient_completion"])
            for key in keys
        }
        compiler_esc = {
            key: bool(compiler_evals[(arm, key)][
                "evidence_sufficient_completion"])
            for key in keys
        }
        paired = paired_counts(original_primary, compiler_primary)
        paired_esc = paired_counts(original_esc, compiler_esc)
        complete_keys = [key for key in keys
                         if view_diags[(arm, key)]["complete"]]
        incomplete_keys = [key for key in keys if key not in complete_keys]
        rescue = [key for key in complete_keys
                  if not original_primary[key] and compiler_primary[key]]
        regression = [key for key in complete_keys
                      if original_primary[key] and not compiler_primary[key]]
        both_fail_complete = [key for key in complete_keys
                              if not original_primary[key]
                              and not compiler_primary[key]]
        component_counts = {}
        for label, evals in (("original", original_evals),
                             ("compiler", compiler_evals)):
            component_counts[label] = {
                name: sum(1 for key in keys if evals[(arm, key)].get(name))
                for name in ALL_COMPONENTS
            }
        absence = {"total_failures": 0, "applicable": 0, "inferable": 0,
                   "no_full_window": 0, "absence_other": 0,
                   "non_absence": 0, "cases": []}
        for key in keys:
            ev = compiler_evals[(arm, key)]
            if ev.get("correct_completion"):
                continue
            absence["total_failures"] += 1
            diag = absence_diagnostic(
                cases[key],
                fa.replay_view(cases[key], qlogs[(arm, key)])[1]
                if not by[(arm, key)].get("oracle_retrieval_arm")
                else fa.oracle_view(cases[key])[1],
                ev, qlogs[(arm, key)])
            if not diag.get("applicable"):
                absence["non_absence"] += 1
                continue
            absence["applicable"] += 1
            if diag["fully_inferable"]:
                absence["inferable"] += 1
            elif diag["no_full_window_query"]:
                absence["no_full_window"] += 1
            else:
                absence["absence_other"] += 1
            absence["cases"].append({
                "case_key": key,
                "missing": diag["truly_absent_missing"],
                "unresolved": diag["unresolved_missing"],
                "inferable": diag["inferable_from_query_log"],
                "no_full_window": diag["no_full_window_query"],
                "requested_but_not_inferable":
                    diag["requested_but_not_inferable"],
            })
        q = [by[(arm, key)].get("query") or {} for key in keys]
        arm_stats[arm] = {
            "n": len(keys),
            "view_complete": len(complete_keys),
            "view_incomplete": len(incomplete_keys),
            "original_primary": sum(original_primary.values()),
            "compiler_primary": sum(compiler_primary.values()),
            "delta_primary_cases": (
                sum(compiler_primary.values()) - sum(original_primary.values())),
            "delta_primary_rate": (
                (sum(compiler_primary.values()) - sum(original_primary.values()))
                / len(keys)),
            "original_esc": sum(original_esc.values()),
            "compiler_esc": sum(compiler_esc.values()),
            "paired_primary": paired,
            "paired_esc": paired_esc,
            "complete_view": {
                "n": len(complete_keys),
                "original_correct": sum(original_primary[key] for key in complete_keys),
                "compiler_correct": sum(compiler_primary[key] for key in complete_keys),
                "original_fail_compiler_correct": len(rescue),
                "original_correct_compiler_fail": len(regression),
                "both_fail": len(both_fail_complete),
            },
            "incomplete_view": {
                "n": len(incomplete_keys),
                "original_correct": sum(original_primary[key] for key in incomplete_keys),
                "compiler_correct": sum(compiler_primary[key] for key in incomplete_keys),
            },
            "mean_queries": round(
                sum(int(item.get("n_queries") or 0) for item in q) / len(q), 3),
            "mean_new_rows": round(
                sum(int(item.get("n_new_rows") or 0) for item in q) / len(q), 3),
            "mean_visible_rows": round(
                sum(view_diags[(arm, key)]["n_view_rows"] for key in keys)
                / len(keys), 3),
            "original_components": component_counts["original"],
            "compiler_components": component_counts["compiler"],
            "compiler_absence_diagnostic": absence,
            "rescue_cases": rescue,
            "regression_cases": regression,
        }

    total_incomplete_correct = sum(
        item["incomplete_view"]["original_correct"]
        + item["incomplete_view"]["compiler_correct"]
        for item in arm_stats.values())
    return {
        "cohort": spec["cohort"],
        "run_version": spec["run_version"],
        "case_version": spec["case_version"],
        "sentinel": sentinel,
        "sentinel_path": sentinel_path,
        "reports": len(reports),
        "cases": len(cases),
        "arms": list(arms),
        "validation": {
            "stored_evaluations_exact": len(reports),
            "view_count_mismatches": view_count_mismatches,
            "q_agent_q_compiler_qlog_mismatches": qlog_mismatches,
            "q_agent_q_compiler_view_mismatches": view_id_mismatches,
            "q_compiler_final_object_mismatches": qcompiler_mismatches,
            "initial_view_compiler_object_mismatches": initial_obj_mismatches,
            "correct_outcomes_on_incomplete_views": total_incomplete_correct,
        },
        "arm_stats": arm_stats,
        "input_sha256": {
            "reports_jsonl": sha256_file(reports_path),
            "cases_manifest": case_manifest_sha(spec["case_version"]),
            "query_compiler": sha256_file(
                os.path.join(BASE, "query_compiler_20261105_01.py")),
            "evaluator": sha256_file(
                os.path.join(BASE, "evaluate_query_20261105_02.py")),
            "gates": sha256_file(
                os.path.join(V4_BASE, "gates_v4_20261105.py")),
            "analysis_helper": sha256_file(
                os.path.join(BASE, "analyze_query_formal_v1_20261105_01.py")),
        },
    }


def md_table_row(stats, arm):
    item = stats["arm_stats"][arm]
    cv = item["complete_view"]
    return (
        f"| {arm}{' †' if arm == 'T_full' else ''} | {item['n']} | "
        f"{item['view_complete']} | {item['original_primary']} | "
        f"{item['compiler_primary']} | {item['delta_primary_cases']:+d} | "
        f"{cv['n'] - cv['original_correct']} | "
        f"{cv['n'] - cv['compiler_correct']} | "
        f"{cv['original_fail_compiler_correct']} | "
        f"{cv['original_correct_compiler_fail']} | "
        f"{item['original_esc']} | {item['compiler_esc']} | "
        f"{item['mean_queries']:.2f} | {item['mean_new_rows']:.2f} |")


def md_component_row(stats, arm):
    item = stats["arm_stats"][arm]
    original = item["original_components"]
    compiler = item["compiler_components"]
    return (
        f"| {arm} | {item['original_primary']} | {item['compiler_primary']} | "
        f"{original['status_ok']}/{compiler['status_ok']} | "
        f"{original['coverage_ok']}/{compiler['coverage_ok']} | "
        f"{original['latest_ok']}/{compiler['latest_ok']} | "
        f"{original['state_citation_ok']}/{compiler['state_citation_ok']} | "
        f"{original['absence_ok']}/{compiler['absence_ok']} | "
        f"{original['conflict_ok']}/{compiler['conflict_ok']} | "
        f"{original['change_ok']}/{compiler['change_ok']} | "
        f"{item['original_esc']}/{item['compiler_esc']} |")


def markdown(payload):
    formal = payload["formal"]
    repl = payload["replication"]
    lines = [
        "# Cross-view compiler analysis — results",
        "",
        "**Date:** 2026-11-09  ",
        "**Status:** post-hoc descriptive diagnostic; frozen compiler; no model "
        "calls, no new data, no change to the primary endpoint.  ",
        "**Label:** active-query engineering evaluation; programmatic labels; "
        "no clinical signoff.",
        "",
        "This analysis applies the same frozen compiler "
        f"(`{COMPILER_VERSION}`) to each existing acquired view.  It is a "
        "reporter swap on a **fixed** view: the compiler sees only the visible "
        "evidence, visible conflict groups, and stored query log.  It never "
        "sees the oracle ledger.  `T_full` is an oracle-view diagnostic, not a "
        "deployable baseline.",
        "",
        "## Validation",
        "",
        f"- Formal: {formal['validation']['stored_evaluations_exact']}/900 "
        "stored evaluations reproduced exactly from the frozen reports; "
        f"{len(formal['validation']['view_count_mismatches'])} view-count "
        "mismatches; Q_agent/Q_compiler query-trace mismatches "
        f"{len(formal['validation']['q_agent_q_compiler_qlog_mismatches'])}; "
        "Q_agent/Q_compiler view-ID mismatches "
        f"{len(formal['validation']['q_agent_q_compiler_view_mismatches'])}; "
        "Q_compiler final-object mismatches "
        f"{len(formal['validation']['q_compiler_final_object_mismatches'])}.",
        f"- Replication: {repl['validation']['stored_evaluations_exact']}/400 "
        "stored evaluations reproduced exactly; "
        f"{len(repl['validation']['view_count_mismatches'])} view-count "
        "mismatches; Q_agent/Q_compiler query-trace mismatches "
        f"{len(repl['validation']['q_agent_q_compiler_qlog_mismatches'])}; "
        "Q_agent/Q_compiler view-ID mismatches "
        f"{len(repl['validation']['q_agent_q_compiler_view_mismatches'])}; "
        "Q_compiler final-object mismatches "
        f"{len(repl['validation']['q_compiler_final_object_mismatches'])}.",
        "- The initial-view arms `T_initial`, `D_initial`, and `E_initial` "
        "share one view per case; the compiler produced identical final "
        "objects across them in 100/100 formal cases.",
        "- Correct outcomes on incomplete views: "
        f"formal {formal['validation']['correct_outcomes_on_incomplete_views']}, "
        f"replication "
        f"{repl['validation']['correct_outcomes_on_incomplete_views']}.  "
        "This is consistent with the evaluator's construction, not a new "
        "causal result.",
        "",
        "## Formal cohort (N=100)",
        "",
        "| View | N | View complete | Orig. primary | Compiler primary | Δ | "
        "CV orig. fail | CV comp. fail | Rescue | Regress | Orig. ESC | "
        "Comp. ESC | Mean q | Mean new rows |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for arm in FORMAL["arms"]:
        lines.append(md_table_row(formal, arm))
    lines += [
        "",
        "`CV` = complete-view cases.  `Rescue` = complete-view original "
        "failure that the compiler gets right.  `Regress` = complete-view "
        "original success that the compiler gets wrong.  Δ is compiler minus "
        "original, in cases.  Mean new rows counts newly retrieved rows, not "
        "total visible rows.",
        "",
        "**† `T_full` caveat.**  The `T_full` view is the oracle full ledger and "
        "has no query log.  The compiler declares a missing required variable "
        "as `missing_data` only after a full-window query with zero matches; "
        "without such a query it emits `insufficient_points`.  All 40 compiler "
        "primary failures in `T_full` are absence-only and therefore reflect "
        "this conservative rule, not a reporter-quality comparison.  The "
        "`T_full` row is a compiler-limitation diagnostic only.",
        "",
        "## Replication cohort (N=100)",
        "",
        "| View | N | View complete | Orig. primary | Compiler primary | Δ | "
        "CV orig. fail | CV comp. fail | Rescue | Regress | Orig. ESC | "
        "Comp. ESC | Mean q | Mean new rows |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for arm in REPLICATION["arms"]:
        lines.append(md_table_row(repl, arm))
    lines += [
        "",
        "The formal and replication cohorts show the same reporter-swap "
        "direction for every shared arm: Q_agent +65/+67, T_rule −8/−10, "
        "E_initial +11/+11, Q_compiler 0/0.  Q_agent is the only arm with a "
        "large positive compiler gain in both cohorts.",
        "",
        "### Paired discordance (descriptive)",
        "",
        "| Cohort | View | Δ (cases) | 95% CI | Exact McNemar p |",
        "|---|---|---|---|---|",
    ]
    for stats in (formal, repl):
        for arm in stats["arms"]:
            item = stats["arm_stats"][arm]
            pair = item["paired_primary"]
            lo, hi = pair["difference_ci95"]
            p = pair["mcnemar_exact_p"]
            p_text = f"{p:.2e}" if p < 0.001 else f"{p:.4f}"
            lines.append(
                f"| {stats['cohort']} | {arm} | "
                f"{item['delta_primary_cases']:+d} | "
                f"{lo:+.3f} to {hi:+.3f} | {p_text} |")
    lines += [
        "",
        "These p-values are descriptive; the cross-view analysis is post-hoc "
        "and not a new confirmatory family.",
        "",
        "## Q_agent component profile",
        "",
        "| Component | Formal orig. | Formal comp. | Repl. orig. | Repl. comp. |",
        "|---|---|---|---|---|",
    ]
    for key in ("correct_completion", "evidence_sufficient_completion",
                "status_ok", "coverage_ok", "latest_ok",
                "state_citation_ok", "absence_ok", "conflict_ok",
                "change_ok", "gates_abc_clean"):
        lines.append(
            f"| `{key}` | "
            f"{formal['arm_stats']['Q_agent']['original_components'][key]} | "
            f"{formal['arm_stats']['Q_agent']['compiler_components'][key]} | "
            f"{repl['arm_stats']['Q_agent']['original_components'][key]} | "
            f"{repl['arm_stats']['Q_agent']['compiler_components'][key]} |")
    lines += [
        "",
        "The compiler fixes status, coverage, latest-row, and citation "
        "failures; gates A/B/C were already clean in both arms.  It does "
        "**not** fix change fidelity: `change_ok` remains 20/100 in both "
        "cohorts, so ESC stays far below primary.  The gain is a "
        "report-construction gain, not evidence sufficiency.",
        "",
        "## Compiler failure decomposition",
        "",
        "| Cohort | View | Total failures | Absence-only | Inferable | "
        "No full-window | Other absence-only | Non-absence |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for stats in (formal, repl):
        for arm in stats["arms"]:
            item = stats["arm_stats"][arm]
            if item["compiler_primary"] == item["n"]:
                continue
            absence = item["compiler_absence_diagnostic"]
            lines.append(
                f"| {stats['cohort']} | {arm} | "
                f"{absence['total_failures']} | {absence['applicable']} | "
                f"{absence['inferable']} | {absence['no_full_window']} | "
                f"{absence['absence_other']} | "
                f"{absence['non_absence']} |")
    lines += [
        "",
        "`Absence-only` means every non-absence primary component passed and "
        "the only failure was `absence_ok`.  `Inferable from qlog` counts cases "
        "where a full-window query requested the truly absent variable, "
        "returned all matched rows (`n_matched == n_returned`), and the "
        "variable is absent from the entire view; the agent could infer zero "
        "matches without oracle access.  This is a post-hoc diagnosis of the "
        "frozen compiler's deliberately conservative absence rule; the "
        "compiler was not changed.",
        "",
        "## Key readings",
        "",
        "1. **All correct outcomes are on complete views.**  Across both "
        "cohorts and every arm, the original and compiler reports have zero "
        "correct completions on view-incomplete cases.  Acquisition remains a "
        "necessary condition under this evaluator.",
        "2. **Complete view is not sufficient; the reporter matters.**  On the "
        "formal Q_agent view, 96/100 cases are complete, but the model report "
        "is correct on only 26; the compiler is correct on 91, rescuing 65 of "
        "70 complete-view failures with no regressions.  In replication, "
        "99/100 are complete, 28 are correct, and the compiler rescues 67 of "
        "71 with no regressions.  The five formal and four replication residual "
        "complete-view compiler failures are all absence-only; only one formal "
        "case has a fully returned full-window query for the missing variable, "
        "so most residual failures reflect missing absence evidence rather "
        "than report construction.",
        "3. **The compiler is not a universal upgrade.**  On strong "
        "template/rule views it is worse: T_rule 98→90 formal and 100→90 "
        "replication; T_fixed 81→45 formal.  These losses are dominated by the "
        "conservative absence rule (formal 8/10 and replication 10/10 T_rule "
        "failures; 36/55 T_fixed failures are absence-only).  Only 5/8 and "
        "5/10 T_rule absence-only failures are fully recoverable from a fully "
        "returned full-window query; the rest involve truncated or mixed "
        "queries.  The claim supported by this matrix is about the **model "
        "reporter** on Q_agent, not about deterministic compilation in "
        "general.",
        "4. **Primary rescue does not transfer to ESC.**  Q_agent ESC moves "
        "only 2→9 formal and 4→19 replication; change fidelity stays at "
        "20/100.  The acquired view does not expose the full-window first/last "
        "values that ESC requires, so a better reporter cannot reconstruct "
        "them; this is consistent with an acquisition/representation limit, "
        "not only a lexical one.",
        "5. **Incomplete views cap all reporters.**  Q_nogap (69/100 complete) "
        "moves 15→46; E_initial (50/100 complete) moves 7→18; D_initial "
        "(50/100 complete) moves 0→18.  A better reporter helps, but cannot "
        "recover missing evidence.",
        "",
        "## Boundaries and interpretation",
        "",
        "- Post-hoc diagnostic, not a new pre-registered arm.  No multiplicity "
        "adjustment; McNemar p-values are descriptive and secondary to the "
        "paired counts.",
        "- The compiler is a deterministic reference, not a deployable "
        "clinical system.  `T_full` is an oracle upper bound.",
        "- The conservative absence rule is a deliberate compiler design "
        "choice.  A per-variable refinement could recover the subset of "
        "T_rule/T_fixed absence-only losses where a full-window query was "
        "fully returned (5/8 and 5/10 T_rule; 11/36 T_fixed), but it would be "
        "a new compiler version and is **not** part of the frozen `Q_compiler` "
        "arm.",
        "- Do not describe the cross-view compiler as a method victory over "
        "T_rule; on T_rule's own view the template is stronger.  Do not "
        "describe the Q_agent rescue as evidence sufficiency; ESC says "
        "otherwise.",
        "- No clinical correctness, utility, workflow, or deployment claim.",
        "",
        "## Suggested paper insertion (not applied)",
        "",
        "A short reporter-by-view paragraph can state: “On the model-generated "
        "Q_agent view, a frozen deterministic reporter rescues 65/70 formal and "
        "67/71 replication complete-view primary failures with zero "
        "regressions, while the same reporter does not improve on the strong "
        "T_rule template (98→90 formal; 100→90 replication).  The pattern "
        "localizes the Q_agent loss to report construction, not acquisition, "
        "and does not claim that deterministic compilation is universally "
        "superior.  The rescue does not transfer to ESC (2→9 and 4→19), where "
        "change fidelity remains 20/100.”",
        "",
        "**No clinical signoff; programmatic reference labels.**",
        "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args()
    payload = {
        "analysis_version": "analysis_cross_view_compiler_v1_20261109_01",
        "date": "2026-11-09",
        "compiler_version": COMPILER_VERSION,
        "scope": "post-hoc cross-view compiler diagnostic; frozen inputs; no model call",
        "formal": analyze_cohort(FORMAL),
        "replication": analyze_cohort(REPLICATION),
        "label": ("active-query engineering evaluation; programmatic labels; "
                  "no clinical signoff"),
        "clinical_signoff": False,
        "programmatic_reference_labels": True,
        "development_only": False,
    }
    text = markdown(payload)
    if not args.no_write:
        os.makedirs(OUT_DIR, exist_ok=True)
        with open(OUT_JSON, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2,
                      sort_keys=True)
        os.chmod(OUT_JSON, 0o600)
        with open(OUT_MD, "w", encoding="utf-8") as stream:
            stream.write(text)
        os.chmod(OUT_MD, 0o600)
        print(text)
    else:
        print(json.dumps(payload, ensure_ascii=False, indent=2)[:2000])


if __name__ == "__main__":
    main()