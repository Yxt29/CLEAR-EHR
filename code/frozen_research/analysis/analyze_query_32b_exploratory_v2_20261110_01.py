#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Aggregate analysis for the exploratory 32B model-scale run v2.

Reads the frozen 14B formal run and the clean 100-case 32B v2 run, verifies
both sentinels and report completeness, recomputes gates A/B/C/D from each
stored final object, and writes aggregate JSON/Markdown.  No model call, no
modification of either run.

All 32B comparisons are exploratory.  No Holm adjustment, no confirmatory
claim, no clinical claim.  Aggregate output only; raw model text and patient
rows are never printed.
"""
from __future__ import annotations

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
from query_env_20261105_02 import QueryEnvironment, REQUIRED_VARS  # noqa: E402

RUN14 = "query_formal_run_v1_20261105_01"
SENTINEL14 = "QUERY_FORMAL_RUN_SENTINEL_20261105_01.txt"
RUN32 = "query_32b_exploratory_run_v2_20261109_01"
SENTINEL32 = "QUERY_32B_EXPLORATORY_V2_SENTINEL_20261109_01.txt"
CASE_VERSION = "query_formal_v1_20261105_02"

ARMS32 = ("D_initial_32B", "E_initial_32B", "Q_agent_32B", "Q_compiler_32B")
ARMS14 = ("D_initial", "E_initial", "Q_agent", "Q_compiler", "T_rule")
MODEL32 = ("D_initial_32B", "E_initial_32B", "Q_agent_32B")
MODEL14 = ("D_initial", "E_initial", "Q_agent")
PAIRS = (
    ("Q_agent_32B", "Q_agent_14B", "model-scale, gap-aware agent"),
    ("Q_compiler_32B", "Q_compiler_14B", "deterministic compiler on 32B vs 14B view"),
    ("E_initial_32B", "E_initial_14B", "static initial-view model report"),
    ("D_initial_32B", "D_initial_14B", "raw model object on initial view"),
    ("Q_agent_32B", "Q_compiler_32B", "32B model report vs compiler on same view"),
    ("Q_agent_32B", "E_initial_32B", "32B acquisition effect"),
    ("Q_agent_32B", "T_rule", "32B agent vs frozen deterministic rule (14B-independent)"),
    ("Q_compiler_32B", "T_rule", "32B-view compiler vs frozen deterministic rule"),
)


def load_reports(run_dir):
    path = os.path.join(run_dir, "reports.jsonl")
    rows = []
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def summary(rows, model_arms):
    n = len(rows)
    item = {"n": n}
    for metric in fa.METRICS:
        item[metric] = sum(
            1 for row in rows
            if (row.get("evaluation") or {}).get(metric))
    item["primary_ci95"] = fa.wilson(item["correct_completion"], n)
    item["esc_ci95"] = fa.wilson(item["evidence_sufficient_completion"], n)
    sources = Counter(row.get("final_source") for row in rows)
    item["final_source"] = dict(sources)
    item["model_sourced_total"] = sources.get("model", 0)
    item["model_sourced_correct"] = sum(
        1 for row in rows
        if row.get("final_source") == "model"
        and (row.get("evaluation") or {}).get("correct_completion"))
    item["template_total"] = sources.get("template", 0)
    item["template_correct"] = sum(
        1 for row in rows
        if row.get("final_source") == "template"
        and (row.get("evaluation") or {}).get("correct_completion"))
    item["compiler_total"] = sources.get("compiler", 0)
    item["compiler_correct"] = sum(
        1 for row in rows
        if row.get("final_source") == "compiler"
        and (row.get("evaluation") or {}).get("correct_completion"))
    item["fallback_applied"] = sum(
        1 for row in rows if row.get("fallback_applied"))
    item["model_parse_failures"] = sum(
        1 for row in rows
        if row.get("arm") in model_arms and not row.get("model_parse_ok"))
    item["output_cap_hits"] = sum(
        1 for row in rows
        if (row.get("timing") or {}).get("hit_output_cap"))
    item["abstained"] = sum(
        1 for row in rows if (row.get("final_obj") or {}).get("abstained"))
    item["gate_failures"] = dict(Counter(
        failure.get("gate") for row in rows
        for failure in ((row.get("evaluation") or {}).get("gate_codes") or [])
        if not failure.get("passed")))
    q = [row.get("query") or {} for row in rows]
    item["mean_queries"] = fa.mean([row.get("n_queries", 0) for row in q])
    item["median_queries"] = fa.median([row.get("n_queries", 0) for row in q])
    item["mean_new_rows"] = fa.mean([row.get("n_new_rows", 0) for row in q])
    item["invalid_queries"] = sum(row.get("n_invalid_queries", 0) for row in q)
    item["empty_queries"] = sum(row.get("n_empty_queries", 0) for row in q)
    item["planner_calls"] = sum(
        len(((row.get("planner") or {}).get("planner_rounds")) or [])
        for row in rows)
    item["planner_parse_failures"] = sum(
        ((row.get("planner") or {}).get("planner_parse_failures") or 0)
        for row in rows)
    item["mean_report_seconds"] = fa.mean([
        (row.get("timing") or {}).get("model_wall_seconds") for row in rows
        if (row.get("timing") or {}).get("model_wall_seconds") is not None])
    item["mean_generated_tokens"] = fa.mean([
        int((row.get("timing") or {}).get("generated_tokens") or 0)
        for row in rows if row.get("timing")])
    item["mean_prompt_tokens"] = fa.mean([
        int((row.get("timing") or {}).get("prompt_tokens") or 0)
        for row in rows if row.get("timing")])
    return item


def acquisition_diag(case, row):
    """Same definition as diagnostic_acquisition_vs_report_20261106_01."""
    qlog = (row.get("query") or {}).get("query_log") or []
    visible, view_case = fa.replay_view(case, qlog)
    _, oracle_case = fa.oracle_view(case)
    oracle_rows = oracle_case.get("evidence") or []
    by_var = defaultdict(list)
    for rec in oracle_rows:
        by_var[rec["variable"]].append(rec)
    available = [name for name in REQUIRED_VARS if by_var.get(name)]
    view_vars = {rec["variable"] for rec in (view_case.get("evidence") or [])}
    latest = {}
    for name in available:
        latest[name] = max(by_var[name], key=lambda rec: rec["time"])["evidence_id"]
    vars_present = all(name in view_vars for name in available)
    latest_visible = all(eid in visible for eid in latest.values())
    return {
        "available_required_vars": len(available),
        "vars_present": vars_present,
        "latest_visible": latest_visible,
        "acquisition_complete": vars_present and latest_visible,
        "primary_correct": bool(
            (row.get("evaluation") or {}).get("correct_completion")),
    }


def acquisition_summary(rows):
    n = len(rows)
    complete = sum(1 for row in rows if row["_acq"]["acquisition_complete"])
    both = sum(1 for row in rows
               if row["_acq"]["acquisition_complete"]
               and row["_acq"]["primary_correct"])
    return {
        "n": n,
        "acquisition_complete": complete,
        "acquisition_complete_and_primary": both,
        "acquisition_complete_and_primary_fail": complete - both,
        "vars_present_fail": sum(
            1 for row in rows if not row["_acq"]["vars_present"]),
        "latest_visible_fail": sum(
            1 for row in rows if not row["_acq"]["latest_visible"]),
        "primary_correct": sum(
            1 for row in rows if row["_acq"]["primary_correct"]),
        "final_source_counts": dict(Counter(
            row.get("final_source") for row in rows)),
        "model_sourced_total": sum(
            1 for row in rows if row.get("final_source") == "model"),
        "model_sourced_correct": sum(
            1 for row in rows if row.get("final_source") == "model"
            and row["_acq"]["primary_correct"]),
        "template_total": sum(
            1 for row in rows if row.get("final_source") == "template"),
        "template_correct": sum(
            1 for row in rows if row.get("final_source") == "template"
            and row["_acq"]["primary_correct"]),
    }


def strip_pairs(pair):
    out = dict(pair)
    out.pop("a_only_cases", None)
    out.pop("b_only_cases", None)
    return out


def markdown(payload):
    s32 = payload["summary_32b"]
    s14 = payload["summary_14b"]
    lines = [
        "# Exploratory 32B model-scale run — aggregate analysis",
        "",
        f"- Run: `{RUN32}`",
        f"- Sentinel: `status={payload['sentinel_32b'].get('status')}`, "
        f"reports={payload['sentinel_32b'].get('reports')}",
        f"- Cohort: `{CASE_VERSION}` (N=100, paired with the frozen 14B run)",
        "- **Exploratory / secondary. Not confirmatory. No clinical signoff.**",
        "- Labels are programmatic reference labels; no clinical accuracy claim.",
        "",
        "## Arms (correct completion / evidence-sufficient completion)",
        "",
        "| Arm | n | core | CC (95% Wilson) | ESC | model-sourced CC | template CC | compiler CC | gates A/B/C clean |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for arm in ARMS14 + ARMS32:
        item = s32.get(arm) or s14.get(arm)
        if not item:
            continue
        ci = item["primary_ci95"]
        if arm in ARMS32:
            ms = f"{item['model_sourced_correct']}/{item['model_sourced_total']}"
            ts = f"{item['template_correct']}/{item['template_total']}"
            cs = f"{item['compiler_correct']}/{item['compiler_total']}"
        elif arm in MODEL14:
            ms = f"{item['model_sourced_correct']}/{item['model_sourced_total']}"
            ts = f"{item['template_correct']}/{item['template_total']}"
            cs = f"{item['compiler_correct']}/{item['compiler_total']}"
        else:
            ms = "—"
            ts = f"{item['template_correct']}/{item['template_total']}"
            cs = "—"
        lines.append(
            f"| {arm} | {item['n']} | {item['core_completion']} | "
            f"{item['correct_completion']} ({ci[0]:.3f}–{ci[1]:.3f}) | "
            f"{item['evidence_sufficient_completion']} | {ms} | {ts} | {cs} | "
            f"{item['gates_abc_clean']} |")
    lines += ["", "## Paired comparisons (correct completion, exact McNemar)",
              "",
              "All p-values are exploratory; no multiplicity adjustment and no "
              "confirmatory claim.",
              "",
              "| Comparison | A only | B only | Both | Neither | Diff (A−B) | p |",
              "|---|---|---|---|---|---|---|"]
    for pair in payload["paired"]:
        lines.append(
            f"| {pair['arm_a']} vs {pair['arm_b']} | {pair['a_only']} | "
            f"{pair['b_only']} | {pair['both']} | {pair['neither']} | "
            f"{pair['difference_a_minus_b']:+.3f} | "
            f"{pair['mcnemar_exact_p']:.4g} |")
    lines += ["", "## Acquisition diagnostic (Q_agent view)",
              "",
              "| Arm | complete | complete & CC | complete & fail | vars-present fail | latest-visible fail | model-sourced CC | template CC |",
              "|---|---|---|---|---|---|---|---|"]
    for arm in ("Q_agent_32B", "Q_agent_14B", "Q_compiler_32B", "Q_compiler_14B"):
        item = payload["acquisition"].get(arm)
        if not item:
            continue
        lines.append(
            f"| {arm} | {item['acquisition_complete']}/{item['n']} | "
            f"{item['acquisition_complete_and_primary']} | "
            f"{item['acquisition_complete_and_primary_fail']} | "
            f"{item['vars_present_fail']} | {item['latest_visible_fail']} | "
            f"{item['model_sourced_correct']}/{item['model_sourced_total']} | "
            f"{item['template_correct']}/{item['template_total']} |")
    lines += ["", "## Gate failures and parsing",
              "",
              "| Arm | gate failures (A/B/C/D) | parse failures | output-cap hits | fallback | abstained | mean generated tokens |",
              "|---|---|---|---|---|---|---|"]
    for arm in ARMS14 + ARMS32:
        item = s32.get(arm) or s14.get(arm)
        if not item:
            continue
        gf = item["gate_failures"]
        lines.append(
            f"| {arm} | A={gf.get('A',0)} B={gf.get('B',0)} "
            f"C={gf.get('C',0)} D={gf.get('D',0)} | "
            f"{item['model_parse_failures']} | {item['output_cap_hits']} | "
            f"{item['fallback_applied']} | {item['abstained']} | "
            f"{item['mean_generated_tokens']} |")
    lines += ["", "**Exploratory only.** The frozen 14B formal primary results "
              "remain the paper's confirmatory analysis; this table cannot be "
              "used for clinical or efficacy claims.", ""]
    return "\n".join(lines)


def main():
    run14 = os.path.join(BASE, "runs", RUN14)
    run32 = os.path.join(BASE, "runs", RUN32)
    sent14, _ = fa.load_sentinel(run14, SENTINEL14)
    sent32, _ = fa.load_sentinel(run32, SENTINEL32)
    rows14 = load_reports(run14)
    rows32 = load_reports(run32)
    cases = fa.load_cases()

    completeness = {
        "14b": {
            "sentinel_status": sent14.get("status"),
            "reports": len(rows14),
            "expected_reports": 100 * 9,
            "cases": len({row["case_key"] for row in rows14}),
            "arms": sorted({row["arm"] for row in rows14}),
        },
        "32b": {
            "sentinel_status": sent32.get("status"),
            "reports": len(rows32),
            "expected_reports": 100 * len(ARMS32),
            "cases": len({row["case_key"] for row in rows32}),
            "arms": sorted({row["arm"] for row in rows32}),
        },
    }
    if (completeness["14b"]["sentinel_status"] != "ok"
            or completeness["14b"]["reports"] != 900
            or completeness["14b"]["cases"] != 100):
        raise SystemExit("frozen_14b_run_incomplete")
    if (completeness["32b"]["sentinel_status"] != "ok"
            or completeness["32b"]["reports"] != 400
            or completeness["32b"]["cases"] != 100
            or completeness["32b"]["arms"] != sorted(ARMS32)):
        raise SystemExit("32b_run_incomplete")
    keys14 = {row["case_key"] for row in rows14}
    keys32 = {row["case_key"] for row in rows32}
    if keys14 != keys32:
        raise SystemExit("case_sets_differ")

    for row in rows14:
        row["_analysis"] = fa.evaluate_case(
            cases[row["case_key"]], row, True)
    for row in rows32:
        row["_analysis"] = fa.evaluate_case(
            cases[row["case_key"]], row, True)

    for row in rows32:
        row["_acq"] = acquisition_diag(cases[row["case_key"]], row)
    for row in rows14:
        if row["arm"] in ("Q_agent", "Q_compiler"):
            row["_acq"] = acquisition_diag(cases[row["case_key"]], row)

    summary_32b = {arm: summary([row for row in rows32 if row["arm"] == arm],
                                MODEL32)
                   for arm in ARMS32}
    summary_14b = {arm: summary([row for row in rows14 if row["arm"] == arm],
                                MODEL14)
                   for arm in ARMS14}

    acquisition = {}
    for arm, rows in (("Q_agent_32B", [r for r in rows32 if r["arm"] == "Q_agent_32B"]),
                      ("Q_compiler_32B", [r for r in rows32 if r["arm"] == "Q_compiler_32B"]),
                      ("Q_agent_14B", [r for r in rows14 if r["arm"] == "Q_agent"]),
                      ("Q_compiler_14B", [r for r in rows14 if r["arm"] == "Q_compiler"])):
        acquisition[arm] = acquisition_summary(rows)

    map14 = {
        "D_initial": "D_initial_14B",
        "E_initial": "E_initial_14B",
        "Q_agent": "Q_agent_14B",
        "Q_compiler": "Q_compiler_14B",
        "Q_nogap": "Q_nogap_14B",
    }
    combined = []
    for row in rows14:
        copy = dict(row)
        copy["arm"] = map14.get(row["arm"], row["arm"])
        combined.append(copy)
    combined.extend(rows32)
    paired = [strip_pairs(fa.paired(combined, a, b)) for a, b, _ in PAIRS]
    for pair, (_, _, label) in zip(paired, PAIRS):
        pair["label"] = label

    payload = {
        "analysis_version": "analysis_query_32b_exploratory_v2_20261110_01",
        "run_14b": RUN14,
        "run_32b": RUN32,
        "cohort": CASE_VERSION,
        "label": ("exploratory model-scale check; programmatic labels; "
                  "no clinical signoff; not confirmatory"),
        "sentinel_14b": sent14,
        "sentinel_32b": sent32,
        "completeness": completeness,
        "summary_14b": summary_14b,
        "summary_32b": summary_32b,
        "paired": paired,
        "acquisition": acquisition,
        "exploratory": True,
        "confirmatory": False,
        "programmatic_reference_labels": True,
        "clinical_signoff": False,
        "gate_recompute": True,
    }
    out_json = os.path.join(run32, "analysis_query_32b_exploratory_v2_20261110_01.json")
    out_md = os.path.join(run32, "analysis_query_32b_exploratory_v2_20261110_01.md")
    with open(out_json, "w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True)
    os.chmod(out_json, 0o600)
    text = markdown(payload)
    with open(out_md, "w", encoding="utf-8") as stream:
        stream.write(text)
    os.chmod(out_md, 0o600)
    print(text)


if __name__ == "__main__":
    main()
