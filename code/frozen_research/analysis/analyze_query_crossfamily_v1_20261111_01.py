#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Aggregate analysis for the exploratory cross-family 8B run.

Reads the frozen 14B formal run and the two completed 8B runs (DeepSeek-R1
Distill Llama-8B and Qwen3-8B), verifies sentinels and completeness, recomputes
gates from each stored final object, and writes aggregate JSON/Markdown.

No model calls, no modification of any run.  All cross-family comparisons are
exploratory, unadjusted, and non-confirmatory.  Aggregate output only; raw
model text and patient rows are never printed.
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

BASE = "/root/resp_evidence_agent_20261103_01/08_query_env_20261105_01"
REPO = "/root/resp_evidence_agent_20261103_01"
V4_BASE = os.path.join(REPO, "04_pilot", "runner_v4_20261105")
sys.path.insert(0, BASE)
sys.path.insert(0, V4_BASE)

import analyze_query_formal_v1_20261105_01 as fa  # noqa: E402
from query_env_20261105_02 import REQUIRED_VARS  # noqa: E402

RUN14 = "query_formal_run_v1_20261105_01"
SENTINEL14 = "QUERY_FORMAL_RUN_SENTINEL_20261105_01.txt"
RUN_DS = "query_deepseek_crossfamily_full_v1_20261111_01"
RUN_Q8 = "query_qwen3_8b_crossfamily_full_v1_20261111_01"
SENTINEL_X = "QUERY_CROSSFAMILY_SENTINEL_20261111_01.txt"
CASE_VERSION = "query_formal_v1_20261105_02"
OUT_VERSION = "crossfamily_analysis_v1_20261111_02"

ARMS14 = ("D_initial", "E_initial", "Q_agent", "Q_compiler", "T_rule")
ARMS_DS = ("D_initial_DS8B", "E_initial_DS8B", "Q_agent_DS8B",
           "Q_compiler_DS8B")
ARMS_Q8 = ("D_initial_Q8B", "E_initial_Q8B", "Q_agent_Q8B",
           "Q_compiler_Q8B")
MODEL14 = ("D_initial", "E_initial", "Q_agent")
MODEL_DS = ("D_initial_DS8B", "E_initial_DS8B", "Q_agent_DS8B")
MODEL_Q8 = ("D_initial_Q8B", "E_initial_Q8B", "Q_agent_Q8B")
MAP14 = {
    "D_initial": "D_initial_14B",
    "E_initial": "E_initial_14B",
    "Q_agent": "Q_agent_14B",
    "Q_compiler": "Q_compiler_14B",
    "T_rule": "T_rule_14B",
}
PAIRS = (
    ("Q_agent_DS8B", "Q_agent_Q8B",
     "cross-family DeepSeek vs same-size Qwen control"),
    ("Q_agent_DS8B", "Q_agent_14B",
     "cross-family 8B vs frozen Qwen3-14B"),
    ("Q_agent_Q8B", "Q_agent_14B",
     "same-size Qwen3-8B vs frozen Qwen3-14B"),
    ("Q_compiler_DS8B", "Q_compiler_Q8B",
     "compiler on DeepSeek vs Qwen3-8B view"),
    ("Q_compiler_DS8B", "Q_compiler_14B",
     "compiler on DeepSeek view vs frozen 14B view"),
    ("Q_agent_DS8B", "Q_compiler_DS8B",
     "DeepSeek model report vs compiler on same view"),
    ("Q_agent_Q8B", "Q_compiler_Q8B",
     "Qwen3-8B model report vs compiler on same view"),
    ("E_initial_DS8B", "E_initial_Q8B",
     "initial-view model report, DeepSeek vs Qwen3-8B"),
    ("D_initial_DS8B", "D_initial_Q8B",
     "raw initial object, DeepSeek vs Qwen3-8B"),
)


def load_reports(run_dir):
    rows = []
    with open(os.path.join(run_dir, "reports.jsonl"), encoding="utf-8") as stream:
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
        gate for row in rows
        for gate in (row.get("triggered_gates") or [])))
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


def row_for(summary_map, arm):
    return summary_map.get(arm)


def markdown(payload):
    s14 = payload["summary_14b"]
    sds = payload["summary_deepseek_8b"]
    sq8 = payload["summary_qwen3_8b"]
    lines = [
        "# Exploratory cross-family 8B run — aggregate analysis",
        "",
        f"- DeepSeek run: `{RUN_DS}`",
        f"- Qwen3-8B run: `{RUN_Q8}`",
        f"- Cohort: `{CASE_VERSION}` (N=100, paired with the frozen 14B run)",
        "- **Exploratory / secondary. Not confirmatory. No clinical signoff.**",
        "- Labels are programmatic reference labels; no clinical accuracy claim.",
        "",
        "## Arms (correct completion / evidence-sufficient completion)",
        "",
        "| Arm | n | core | CC (95% Wilson) | ESC | model-sourced CC | template CC | compiler CC | gates A/B/C clean |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for arm in ARMS14 + ARMS_DS + ARMS_Q8:
        item = sds.get(arm) or sq8.get(arm) or s14.get(arm)
        if not item:
            continue
        ci = item["primary_ci95"]
        if arm in MODEL14 or arm in MODEL_DS or arm in MODEL_Q8:
            ms = f"{item['model_sourced_correct']}/{item['model_sourced_total']}"
            ts = f"{item['template_correct']}/{item['template_total']}"
            cs = f"{item['compiler_correct']}/{item['compiler_total']}"
        else:
            ms = "—"
            ts = f"{item['template_correct']}/{item['template_total']}"
            cs = f"{item['compiler_correct']}/{item['compiler_total']}"
        lines.append(
            f"| {arm} | {item['n']} | {item['core_completion']} | "
            f"{item['correct_completion']} ({ci[0]:.3f}–{ci[1]:.3f}) | "
            f"{item['evidence_sufficient_completion']} | {ms} | {ts} | {cs} | "
            f"{item['gates_abc_clean']} |")

    lines += ["", "## Cross-family readout (Q_agent)", "",
              "| Model | system CC | model-sourced CC | model-sourced total | "
              "template CC | parse failures | output-cap hits | acquisition complete |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for label, arm, acq_arm in (
            ("DeepSeek-R1-Distill-Llama-8B", "Q_agent_DS8B", "Q_agent_DS8B"),
            ("Qwen3-8B", "Q_agent_Q8B", "Q_agent_Q8B"),
            ("Qwen3-14B (frozen)", "Q_agent_14B", "Q_agent_14B")):
        if arm.endswith("_14B"):
            item = s14.get(arm[:-4])
        else:
            item = sds.get(arm) or sq8.get(arm)
        acq = payload["acquisition"].get(acq_arm) or {}
        lines.append(
            f"| {label} | {item['correct_completion']}/100 | "
            f"{item['model_sourced_correct']}/{item['model_sourced_total']} | "
            f"{item['model_sourced_total']} | "
            f"{item['template_correct']}/{item['template_total']} | "
            f"{item['model_parse_failures']} | {item['output_cap_hits']} | "
            f"{acq.get('acquisition_complete', '—')}/100 |")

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

    lines += ["", "## Acquisition diagnostic (Q_agent view)", "",
              "| Arm | complete | complete & CC | complete & fail | "
              "vars-present fail | latest-visible fail | model-sourced CC | template CC |",
              "|---|---|---|---|---|---|---|---|"]
    for arm in ("Q_agent_DS8B", "Q_agent_Q8B", "Q_agent_14B",
                "Q_compiler_DS8B", "Q_compiler_Q8B", "Q_compiler_14B"):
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

    lines += ["", "## Gate failures and parsing", "",
              "| Arm | gate failures (A/B/C/D) | parse failures | output-cap hits | "
              "fallback | abstained | mean generated tokens |",
              "|---|---|---|---|---|---|---|"]
    for arm in ARMS14 + ARMS_DS + ARMS_Q8:
        item = sds.get(arm) or sq8.get(arm) or s14.get(arm)
        if not item:
            continue
        gf = item["gate_failures"]
        lines.append(
            f"| {arm} | A={gf.get('A',0)} B={gf.get('B',0)} "
            f"C={gf.get('C',0)} D={gf.get('D',0)} | "
            f"{item['model_parse_failures']} | {item['output_cap_hits']} | "
            f"{item['fallback_applied']} | {item['abstained']} | "
            f"{item['mean_generated_tokens']} |")

    lines += ["", "## Independent gate replay", "",
              "| Run | n | gate mismatch true | gate mismatch false | "
              "mismatch none | cited-not-visible sum |",
              "|---|---:|---:|---:|---:|---:|"]
    for label in ("14b", "deepseek_8b", "qwen3_8b"):
        item = payload["recompute"][label]
        lines.append(
            f"| {label} | {item['n']} | {item['gate_mismatch_true']} | "
            f"{item['gate_mismatch_false']} | {item['gate_mismatch_none']} | "
            f"{item['cited_ids_not_visible_sum']} |")

    lines += ["", "**Exploratory only.** The frozen 14B formal primary results "
              "remain the paper's confirmatory analysis; this table cannot be "
              "used for clinical or efficacy claims. Interpretation follows the "
              "pre-registered rules in `QUERY_PREREG_CROSSFAMILY_V1_20261111_01`.",
              ""]
    return "\n".join(lines)


def main():
    run14 = os.path.join(BASE, "runs", RUN14)
    run_ds = os.path.join(BASE, "runs", RUN_DS)
    run_q8 = os.path.join(BASE, "runs", RUN_Q8)
    sent14, _ = fa.load_sentinel(run14, SENTINEL14)
    sent_ds, _ = fa.load_sentinel(run_ds, SENTINEL_X)
    sent_q8, _ = fa.load_sentinel(run_q8, SENTINEL_X)
    rows14 = load_reports(run14)
    rows_ds = load_reports(run_ds)
    rows_q8 = load_reports(run_q8)
    cases = fa.load_cases()

    completeness = {
        "14b": {
            "sentinel_status": sent14.get("status"),
            "reports": len(rows14),
            "expected_reports": 100 * 9,
            "cases": len({row["case_key"] for row in rows14}),
            "arms": sorted({row["arm"] for row in rows14}),
        },
        "deepseek_8b": {
            "sentinel_status": sent_ds.get("status"),
            "reports": len(rows_ds),
            "expected_reports": 100 * len(ARMS_DS),
            "cases": len({row["case_key"] for row in rows_ds}),
            "arms": sorted({row["arm"] for row in rows_ds}),
        },
        "qwen3_8b": {
            "sentinel_status": sent_q8.get("status"),
            "reports": len(rows_q8),
            "expected_reports": 100 * len(ARMS_Q8),
            "cases": len({row["case_key"] for row in rows_q8}),
            "arms": sorted({row["arm"] for row in rows_q8}),
        },
    }
    if (completeness["14b"]["sentinel_status"] != "ok"
            or completeness["14b"]["reports"] != 900
            or completeness["14b"]["cases"] != 100):
        raise SystemExit("frozen_14b_run_incomplete")
    if (completeness["deepseek_8b"]["sentinel_status"] != "ok"
            or completeness["deepseek_8b"]["reports"] != 400
            or completeness["deepseek_8b"]["cases"] != 100
            or completeness["deepseek_8b"]["arms"] != sorted(ARMS_DS)):
        raise SystemExit("deepseek_run_incomplete")
    if (completeness["qwen3_8b"]["sentinel_status"] != "ok"
            or completeness["qwen3_8b"]["reports"] != 400
            or completeness["qwen3_8b"]["cases"] != 100
            or completeness["qwen3_8b"]["arms"] != sorted(ARMS_Q8)):
        raise SystemExit("qwen3_8b_run_incomplete")
    keys = {row["case_key"] for row in rows14}
    if keys != {row["case_key"] for row in rows_ds}:
        raise SystemExit("deepseek_case_set_differs")
    if keys != {row["case_key"] for row in rows_q8}:
        raise SystemExit("qwen3_8b_case_set_differs")

    for row in rows14:
        row["_analysis"] = fa.evaluate_case(cases[row["case_key"]], row, True)
    for row in rows_ds:
        row["_analysis"] = fa.evaluate_case(cases[row["case_key"]], row, True)
    for row in rows_q8:
        row["_analysis"] = fa.evaluate_case(cases[row["case_key"]], row, True)

    for row in rows_ds:
        row["_acq"] = acquisition_diag(cases[row["case_key"]], row)
    for row in rows_q8:
        row["_acq"] = acquisition_diag(cases[row["case_key"]], row)
    for row in rows14:
        if row["arm"] in ("Q_agent", "Q_compiler"):
            row["_acq"] = acquisition_diag(cases[row["case_key"]], row)

    summary_14b = {arm: summary([row for row in rows14 if row["arm"] == arm],
                                MODEL14)
                   for arm in ARMS14}
    summary_ds = {arm: summary([row for row in rows_ds if row["arm"] == arm],
                               MODEL_DS)
                  for arm in ARMS_DS}
    summary_q8 = {arm: summary([row for row in rows_q8 if row["arm"] == arm],
                               MODEL_Q8)
                  for arm in ARMS_Q8}

    recompute = {}
    for label, rows in (("14b", rows14), ("deepseek_8b", rows_ds),
                        ("qwen3_8b", rows_q8)):
        diagnostics = [row.get("_analysis") or {} for row in rows]
        recompute[label] = {
            "n": len(rows),
            "gate_mismatch_true": sum(
                1 for item in diagnostics
                if item.get("gate_mismatch") is True),
            "gate_mismatch_false": sum(
                1 for item in diagnostics
                if item.get("gate_mismatch") is False),
            "gate_mismatch_none": sum(
                1 for item in diagnostics
                if item.get("gate_mismatch") is None),
            "cited_ids_not_visible_sum": sum(
                int(item.get("cited_ids_not_visible") or 0)
                for item in diagnostics),
        }

    acquisition = {}
    for arm, rows in (
            ("Q_agent_DS8B", [r for r in rows_ds if r["arm"] == "Q_agent_DS8B"]),
            ("Q_compiler_DS8B", [r for r in rows_ds if r["arm"] == "Q_compiler_DS8B"]),
            ("Q_agent_Q8B", [r for r in rows_q8 if r["arm"] == "Q_agent_Q8B"]),
            ("Q_compiler_Q8B", [r for r in rows_q8 if r["arm"] == "Q_compiler_Q8B"]),
            ("Q_agent_14B", [r for r in rows14 if r["arm"] == "Q_agent"]),
            ("Q_compiler_14B", [r for r in rows14 if r["arm"] == "Q_compiler"])):
        acquisition[arm] = acquisition_summary(rows)

    combined = []
    for row in rows14:
        copy = dict(row)
        copy["arm"] = MAP14.get(row["arm"], row["arm"])
        combined.append(copy)
    combined.extend(rows_ds)
    combined.extend(rows_q8)
    available = {row["arm"] for row in combined}
    paired = []
    for a, b, label in PAIRS:
        if a not in available or b not in available:
            continue
        pair = strip_pairs(fa.paired(combined, a, b))
        pair["label"] = label
        paired.append(pair)

    payload = {
        "analysis_version": f"analysis_query_{OUT_VERSION}",
        "run_14b": RUN14,
        "run_deepseek_8b": RUN_DS,
        "run_qwen3_8b": RUN_Q8,
        "cohort": CASE_VERSION,
        "label": ("exploratory cross-family check; programmatic labels; "
                  "no clinical signoff; not confirmatory"),
        "sentinel_14b": sent14,
        "sentinel_deepseek_8b": sent_ds,
        "sentinel_qwen3_8b": sent_q8,
        "completeness": completeness,
        "summary_14b": summary_14b,
        "summary_deepseek_8b": summary_ds,
        "summary_qwen3_8b": summary_q8,
        "recompute": recompute,
        "paired": paired,
        "acquisition": acquisition,
        "exploratory": True,
        "confirmatory": False,
        "programmatic_reference_labels": True,
        "clinical_signoff": False,
        "gate_recompute": True,
    }
    out_dir = os.path.join(BASE, "runs", OUT_VERSION)
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)
        os.chmod(out_dir, 0o700)
    out_json = os.path.join(out_dir, f"{OUT_VERSION}.json")
    out_md = os.path.join(out_dir, f"{OUT_VERSION}.md")
    if os.path.exists(out_json) or os.path.exists(out_md):
        raise SystemExit("analysis_output_exists")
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