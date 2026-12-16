#!/usr/bin/env python3
"""Post-hoc raw model-content reanalysis for the frozen query runs.

No model calls.  The script reads stored ``reports.jsonl`` rows and evaluates
the stored ``model_obj`` with the frozen evaluator under
``gate_results=None``.  That yields ``core_completion`` (status, coverage,
latest, state citation, absence) without A/B/C gate acceptance, separately from
the primary accepted-report endpoint (``final_source == "model"``).

The script also reconciles the three mutually exclusive model-attempt classes:

    accepted (final_source == "model")
  + gate-rejected parsed (model_obj is a dict, final_source != "model")
  + parse/cap failure (model_parse_ok is false)
  = 100 for every model-call arm

Outputs are aggregate only (case keys and booleans; no report text, no patient
identifiers).  This is a post-hoc technical audit, not a pre-registered arm.
"""
from __future__ import annotations

import json
import math
import os
import sys
from collections import Counter
from datetime import datetime

from scipy.stats import beta

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from query_env_20261105_02 import QueryEnvironment  # noqa: E402
from evaluate_query_20261109_01 import evaluate_case as evaluate  # noqa: E402


def cp_interval(x: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Two-sided Clopper-Pearson interval."""
    if n == 0:
        return (float("nan"), float("nan"))
    lo = 0.0 if x == 0 else float(beta.ppf(alpha / 2, x, n - x + 1))
    hi = 1.0 if x == n else float(beta.ppf(1 - alpha / 2, x + 1, n - x))
    return lo, hi


def load_cases(version: str) -> dict[str, dict]:
    case_dir = os.path.join(HERE, version, "cases")
    cases = {}
    for name in sorted(os.listdir(case_dir)):
        if not name.endswith(".json"):
            continue
        with open(os.path.join(case_dir, name), encoding="utf-8") as stream:
            case = json.load(stream)
        cases[case["case_key"]] = case
    return cases


def raw_eval(case: dict, row: dict) -> dict | None:
    """Re-evaluate the stored model object without gate_results."""
    obj = row.get("model_obj")
    if not isinstance(obj, dict):
        return None
    qlog = (row.get("query") or {}).get("query_log") or []
    env = QueryEnvironment(case)
    full = env.oracle_case()
    full["oracle_status"] = env.oracle_status()[0]
    view_env = QueryEnvironment(case)
    for item in qlog:
        view_env.query(
            item.get("variables"),
            item.get("start_hours_ago"),
            item.get("end_hours_ago"),
        )
    view = view_env.report_case()
    return evaluate(full, view, obj, gate_results=None, query_log=qlog)


def gate_failures(row: dict) -> list[str]:
    """Gate failures on the raw model object, before fallback.

    ``evaluation.gate_codes`` is the gate run on the final object (often the
    template after fallback), so it cannot be used for model gate attrition.
    ``triggered_gates`` records the pre-fallback failures.
    """
    triggered = row.get("triggered_gates")
    if triggered:
        return [str(item) for item in triggered]
    return []


def analyze_arm(cases: dict[str, dict], rows: list[dict], arm: str) -> dict:
    arm_rows = [row for row in rows if row.get("arm") == arm]
    if not arm_rows:
        raise KeyError(f"arm not found: {arm}")

    n_total = len(arm_rows)
    final_sources = Counter(row.get("final_source") for row in arm_rows)
    accepted_rows = [row for row in arm_rows if row.get("final_source") == "model"]
    parsed_rows = [row for row in arm_rows if isinstance(row.get("model_obj"), dict)]
    parse_failures = [
        row for row in arm_rows
        if row.get("model_parse_ok") is False
    ]
    output_caps = [
        row for row in arm_rows
        if (row.get("timing") or {}).get("hit_output_cap")
    ]

    accepted_correct = sum(
        1 for row in accepted_rows
        if (row.get("evaluation") or {}).get("correct_completion")
    )
    accepted_core = sum(
        1 for row in accepted_rows
        if (row.get("evaluation") or {}).get("core_completion")
    )
    gate_rejected = [
        row for row in parsed_rows
        if row.get("final_source") != "model"
    ]

    raw_rows = []
    raw_errors = 0
    core_cases = []
    core_details = []
    component_pass = Counter()
    for row in parsed_rows:
        try:
            ev = raw_eval(cases[row["case_key"]], row)
        except Exception:
            raw_errors += 1
            continue
        raw_rows.append((row, ev))
        if ev.get("core_completion"):
            core_cases.append(row["case_key"])
            core_details.append({
                "case_key": row["case_key"],
                "final_source": row.get("final_source"),
                "model_parse_ok": row.get("model_parse_ok"),
                "fallback_applied": row.get("fallback_applied"),
                "raw_components": {
                    field: bool(ev.get(field))
                    for field in (
                        "status_ok", "coverage_ok", "latest_ok",
                        "state_citation_ok", "absence_ok", "conflict_ok",
                        "change_ok", "evidence_sufficient_completion",
                    )
                },
                "gate_codes": (row.get("evaluation") or {}).get("gate_codes"),
                "triggered_gates": row.get("triggered_gates"),
                "pre_fallback_error": row.get("pre_fallback_error"),
                "pre_fallback_gate_failures": [
                    gate for gate in (row.get("gate_results") or [])
                    if not gate.get("passed")
                ],
                "stored_final_source": row.get("final_source"),
                "stored_final_correct_completion":
                    (row.get("evaluation") or {}).get("correct_completion"),
                "stored_final_core_completion":
                    (row.get("evaluation") or {}).get("core_completion"),
            })
        for field in (
            "status_ok", "coverage_ok", "latest_ok", "state_citation_ok",
            "absence_ok", "conflict_ok", "change_ok",
        ):
            component_pass[field] += bool(ev.get(field))

    raw_core = sum(1 for _, ev in raw_rows if ev.get("core_completion"))
    raw_status = sum(1 for _, ev in raw_rows if ev.get("status_ok"))
    raw_esc = sum(
        1 for _, ev in raw_rows
        if ev.get("evidence_sufficient_completion")
    )
    raw_n = len(raw_rows)

    def stats(x: int, n: int) -> dict:
        lo, hi = cp_interval(x, n)
        return {
            "x": x, "n": n, "rate": (x / n) if n else None,
            "ci95_exact": [lo, hi],
        }

    gate_trigger = Counter()
    for row in arm_rows:
        for gate in gate_failures(row):
            gate_trigger[gate] += 1

    return {
        "arm": arm,
        "n_total": n_total,
        "final_source": dict(sorted(final_sources.items())),
        "accepted": stats(len(accepted_rows), n_total),
        "accepted_correct": stats(accepted_correct, len(accepted_rows)),
        "accepted_core": stats(accepted_core, len(accepted_rows)),
        "parse_failures": len(parse_failures),
        "output_cap_hits": len(output_caps),
        "parsed_model_objects": len(parsed_rows),
        "gate_rejected_parsed": len(gate_rejected),
        "reconciliation": {
            "accepted_plus_gate_rejected_parsed_plus_parse_failures":
                len(accepted_rows) + len(gate_rejected) + len(parse_failures),
            "expected": n_total,
        },
        "raw_parsed": stats(raw_n, raw_n),
        "raw_core": stats(raw_core, raw_n),
        "raw_status": stats(raw_status, raw_n),
        "raw_esc": stats(raw_esc, raw_n),
        "raw_core_cases": core_cases,
        "raw_core_details": core_details,
        "raw_component_passes": dict(component_pass),
        "raw_eval_errors": raw_errors,
        "gate_trigger_counts": dict(sorted(gate_trigger.items())),
    }


def main() -> int:
    outdir = os.path.join(
        HERE, "runs", "raw_content_reanalysis_20261112_01"
    )
    os.makedirs(outdir, mode=0o700, exist_ok=True)

    configs = [
        {
            "id": "formal_qwen3_14b",
            "cohort": "query_formal_v1_20261105_02",
            "reports": "runs/query_formal_run_v1_20261105_01/reports.jsonl",
            "arms": ["Q_agent", "Q_nogap", "E_initial", "D_initial"],
        },
        {
            "id": "replication_qwen3_14b",
            "cohort": "query_replication_v1_20261107_01",
            "reports": "runs/query_replication_run_v1_20261107_01/reports.jsonl",
            "arms": ["Q_agent", "E_initial"],
        },
        {
            "id": "formal_qwen3_32b",
            "cohort": "query_formal_v1_20261105_02",
            "reports": "runs/query_32b_exploratory_run_v2_20261109_01/reports.jsonl",
            "arms": ["Q_agent_32B", "E_initial_32B", "D_initial_32B"],
        },
        {
            "id": "formal_qwen3_8b",
            "cohort": "query_formal_v1_20261105_02",
            "reports": "runs/query_qwen3_8b_crossfamily_full_v1_20261111_01/reports.jsonl",
            "arms": ["Q_agent_Q8B", "E_initial_Q8B", "D_initial_Q8B"],
        },
        {
            "id": "formal_deepseek_8b",
            "cohort": "query_formal_v1_20261105_02",
            "reports": "runs/query_deepseek_crossfamily_full_v1_20261111_01/reports.jsonl",
            "arms": ["Q_agent_DS8B", "E_initial_DS8B", "D_initial_DS8B"],
        },
    ]

    result = {
        "script": "raw_reanalysis_20261112_01.py",
        "created_utc": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "definition": {
            "accepted": "final_source == 'model' (parsed and A/B/C clean)",
            "gate_rejected_parsed": (
                "model_obj is a dict and final_source != 'model'; "
                "parsed report rejected by A/B/C and routed to fallback"
            ),
            "parse_failure": "model_parse_ok is false",
            "raw_parsed": "model_obj is a dict, regardless of gates",
            "raw_core": (
                "frozen evaluator with gate_results=None; core_completion "
                "includes status, coverage, latest, state citation, absence; "
                "conflict/change remain in ESC"
            ),
        },
        "runs": {},
    }

    for config in configs:
        cases = load_cases(config["cohort"])
        reports_path = os.path.join(HERE, config["reports"])
        with open(reports_path, encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
        run_out = {}
        for arm in config["arms"]:
            run_out[arm] = analyze_arm(cases, rows, arm)
        result["runs"][config["id"]] = {
            "cohort": config["cohort"],
            "reports": config["reports"],
            "arms": run_out,
        }

    expected = {
        ("formal_qwen3_14b", "Q_agent"): (71, 10, 19, 90, 0),
        ("formal_qwen3_14b", "Q_nogap"): (71, 10, 19, 90, 0),
        ("formal_qwen3_14b", "E_initial"): (73, 12, 15, 88, 0),
        ("formal_qwen3_14b", "D_initial"): (88, 12, 0, 88, 0),
        ("replication_qwen3_14b", "Q_agent"): (69, 11, 20, 89, 0),
        ("replication_qwen3_14b", "E_initial"): (61, 15, 24, 85, 0),
        ("formal_qwen3_32b", "Q_agent_32B"): (48, 14, 38, 86, 0),
        ("formal_qwen3_8b", "Q_agent_Q8B"): (75, 5, 20, 95, 0),
        ("formal_deepseek_8b", "Q_agent_DS8B"): (2, 1, 97, 99, 1),
    }
    checks = []
    for (run_id, arm), (acc, parse, gate_rej, raw_n, raw_core) in expected.items():
        item = result["runs"][run_id]["arms"][arm]
        got = (
            item["accepted"]["x"], item["parse_failures"],
            item["gate_rejected_parsed"], item["raw_parsed"]["n"],
            item["raw_core"]["x"],
        )
        checks.append({
            "run": run_id, "arm": arm,
            "expected": [acc, parse, gate_rej, raw_n, raw_core],
            "observed": list(got), "pass": list(got) == [acc, parse, gate_rej, raw_n, raw_core],
        })
    result["expected_count_checks"] = checks
    if not all(item["pass"] for item in checks):
        for item in checks:
            if not item["pass"]:
                print(json.dumps(item, ensure_ascii=False))
        raise SystemExit("expected count check failed; refusing to write outputs")

    json_path = os.path.join(outdir, "raw_content_reanalysis_20261112_01.json")
    with open(json_path, "w", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    os.chmod(json_path, 0o600)

    lines = [
        "# Raw model-content reanalysis (post hoc, no model calls)",
        "",
        "**Version:** `RAW_MODEL_CONTENT_REANALYSIS_20261112_01`  ",
        f"**Created (UTC):** {result['created_utc']}  ",
        "**Status:** post-hoc technical audit; not a pre-registered arm.  ",
        "**Scope:** stored `model_obj` only; frozen evaluator with `gate_results=None`; "
        "no model calls, no new data, no changes to frozen runs.",
        "",
        "## Definitions",
        "",
        "- **Accepted:** `final_source == \"model\"` (parsed and A/B/C clean).",
        "- **Gate-rejected parsed:** `model_obj` is a dict and `final_source != \"model\"`; "
        "the parsed report was rejected by A/B/C and routed to fallback.",
        "- **Parse/cap failure:** `model_parse_ok` is false.",
        "- **Raw parsed:** every `model_obj` dict, regardless of gates.",
        "- **Raw core:** frozen evaluator with `gate_results=None`; includes status, coverage, "
        "latest, state citation, and absence; conflict/change remain in ESC.",
        "",
        "Every model-call arm satisfies `accepted + gate-rejected parsed + parse/cap = N`.",
        "",
        "## Results",
        "",
        "| Run | Arm | Accepted | Parse/cap | Gate-rejected parsed | Raw parsed | Raw core | Raw core 95% CI |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for run_id, run in result["runs"].items():
        for arm, item in run["arms"].items():
            ci = item["raw_core"]["ci95_exact"]
            lines.append(
                f"| {run_id} | {arm} | {item['accepted']['x']}/{item['n_total']} | "
                f"{item['parse_failures']} | {item['gate_rejected_parsed']} | "
                f"{item['raw_parsed']['n']} | {item['raw_core']['x']}/{item['raw_parsed']['n']} | "
                f"{ci[0]*100:.2f}–{ci[1]*100:.2f}% |"
            )
    lines += [
        "",
        "## Accepted-report correctness",
        "",
        "| Run | Arm | Accepted correct / accepted | Exact 95% CI |",
        "|---|---|---:|---:|",
    ]
    for run_id, run in result["runs"].items():
        for arm, item in run["arms"].items():
            ci = item["accepted_correct"]["ci95_exact"]
            lines.append(
                f"| {run_id} | {arm} | {item['accepted_correct']['x']}/{item['accepted_correct']['n']} | "
                f"{ci[0]*100:.2f}–{ci[1]*100:.2f}% |"
            )
    lines += [
        "",
        "## Raw core cases",
        "",
    ]
    any_cases = False
    for run_id, run in result["runs"].items():
        for arm, item in run["arms"].items():
            for detail in item["raw_core_details"]:
                any_cases = True
                lines.extend([
                    f"### `{run_id}` / `{arm}` / `{detail['case_key']}`",
                    "",
                    f"- final source: `{detail['final_source']}`; "
                    f"parse_ok: `{detail['model_parse_ok']}`; "
                    f"fallback: `{detail['fallback_applied']}`",
                    f"- raw components: `{json.dumps(detail['raw_components'], ensure_ascii=False)}`",
                    f"- stored final CC: `{detail['stored_final_correct_completion']}`; "
                    f"stored final core: `{detail['stored_final_core_completion']}`",
                    f"- pre-fallback triggered gates: `{json.dumps(detail['triggered_gates'], ensure_ascii=False)}`; "
                    f"error: `{detail['pre_fallback_error']}`",
                    f"- pre-fallback failures: `{json.dumps(detail['pre_fallback_gate_failures'], ensure_ascii=False)}`",
                    f"- final-object gate codes (template after fallback): "
                    f"`{json.dumps(detail['gate_codes'], ensure_ascii=False)}`",
                    "",
                ])
    if not any_cases:
        lines.append("- None.")
    lines += [
        "",
        "## Boundary",
        "",
        "- The primary endpoint in the frozen papers is accepted-report `correct_completion`; "
        "raw core is a post-hoc content diagnostic and does not replace it.",
        "- `raw core` does not certify ledger support: gate C checks numbers against the visible "
        "ledger, and gate B checks the support measure. A raw-core-correct report can still be "
        "correctly rejected by the gates.",
        "- No patient identifiers are present; only case keys and aggregate counts.",
        "",
    ]
    md_path = os.path.join(outdir, "RAW_MODEL_CONTENT_REANALYSIS_20261112_01.md")
    with open(md_path, "w", encoding="utf-8") as stream:
        stream.write("\n".join(lines))
    os.chmod(md_path, 0o600)

    print(json_path)
    print(md_path)
    print("count_checks=all_pass")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())