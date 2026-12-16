#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Non-independent implementation cross-check for the audit replay.

This is deliberately separate from ``audit_independent_metrics_20261109_01.py``:
it imports the frozen ``QueryEnvironment`` and therefore is *not* part of the
independent metric audit.  It checks that the audit's stdlib-only replay
reconstructs the same visible rows, ID-for-ID, as the frozen environment on
every non-oracle report.  It makes no model calls and writes no patient data.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

BASE = Path("/root/resp_evidence_agent_20261103_01/08_query_env_20261105_01")
AUDIT = BASE / "audit_independent_metrics_20261109_01.py"
OUT = BASE / "runs" / "independent_metric_audit_20261109_01"
sys.path.insert(0, str(BASE))
from query_env_20261105_02 import QueryEnvironment  # noqa: E402

spec = importlib.util.spec_from_file_location("audit_metrics", AUDIT)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    report = {
        "check_version": "view_id_crosscheck_20261109_01",
        "label": "non-independent implementation cross-check",
        "independent": False,
        "boundary": [
            "Imports the frozen QueryEnvironment; this is not an independent metric audit.",
            "It only checks that the audit's replay reconstructs the same visible rows.",
            "No model calls, no network, no new data; no patient identifiers.",
        ],
        "cohorts": {},
    }
    problems = []
    for cohort, cfg in audit.COHORTS.items():
        reports = audit.load_reports(cfg["run"])
        by_id, by_key = audit.load_cases(cfg["cases"])
        checked = 0
        id_matches = 0
        row_matches = 0
        examples = []
        for row in reports:
            if row.get("oracle_retrieval_arm"):
                continue
            case = by_id.get(row.get("case_id")) or by_key.get(row.get("case_key"))
            qlog = (row.get("query") or {}).get("query_log") or []
            our_rows, _ = audit.replay_view(case, qlog)
            env = QueryEnvironment(case)
            for q in qlog:
                env.query(q.get("variables"), q.get("start_hours_ago"),
                          q.get("end_hours_ago"))
            frozen_rows = env.report_case()["evidence"]
            checked += 1
            our_ids = {r["evidence_id"] for r in our_rows}
            frozen_ids = {r["evidence_id"] for r in frozen_rows}
            if our_ids == frozen_ids:
                id_matches += 1
            elif len(examples) < 5:
                examples.append({
                    "case_key": row["case_key"],
                    "arm": row["arm"],
                    "symmetric_difference": sorted(our_ids ^ frozen_ids)[:10],
                })
            our_sorted = sorted(our_rows, key=lambda r: (r["time"], r["evidence_id"]))
            frozen_sorted = sorted(frozen_rows, key=lambda r: (r["time"], r["evidence_id"]))
            if our_sorted == frozen_sorted:
                row_matches += 1
        report["cohorts"][cohort] = {
            "run_dir": str(cfg["run"]),
            "reports_sha256": sha256_file(cfg["run"] / "reports.jsonl"),
            "cases_sha256": audit.dir_manifest_sha256(cfg["cases"]),
            "non_oracle_reports": checked,
            "id_set_matches": id_matches,
            "row_exact_matches": row_matches,
            "mismatch_examples": examples,
        }
        if id_matches != checked or row_matches != checked:
            problems.append(f"{cohort}: id {id_matches}/{checked}, rows {row_matches}/{checked}")
    report["problems"] = problems
    report["status"] = "PASS" if not problems else "FAIL"
    (OUT / "VIEW_ID_CROSSCHECK_20261109_01.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# View-ID implementation cross-check (2026-11-09)\n\n",
        f"**Status: {report['status']}**\n\n",
        "This is **not** part of the independent metric audit. It imports the "
        "frozen `QueryEnvironment` and checks that the audit's stdlib-only replay "
        "reconstructs the same visible rows. No model calls, no network, no new "
        "data; no patient identifiers.\n\n",
        "| Cohort | Non-oracle reports | ID-set matches | Exact-row matches |\n",
        "|---|---:|---:|---:|\n",
    ]
    for cohort, b in report["cohorts"].items():
        lines.append(f"| {cohort} | {b['non_oracle_reports']} | {b['id_set_matches']} | "
                     f"{b['row_exact_matches']} |\n")
    lines.append("\n")
    if problems:
        lines.append("Problems: " + "; ".join(problems) + "\n")
    else:
        lines.append("All non-oracle views match the frozen environment exactly, "
                     "both as ID sets and as sorted row objects.\n")
    (OUT / "VIEW_ID_CROSSCHECK_20261109_01.md").write_text(
        "".join(lines), encoding="utf-8")

    hashes = []
    for name in ("VIEW_ID_CROSSCHECK_20261109_01.md",
                 "VIEW_ID_CROSSCHECK_20261109_01.json"):
        hashes.append(f"{sha256_file(OUT / name)}  {name}\n")
    (OUT / "SHA256_VIEW_ID_CROSSCHECK_20261109_01.txt").write_text(
        "".join(hashes), encoding="utf-8")

    print(json.dumps({
        "status": report["status"],
        "problems": problems,
        "cohorts": {c: {k: b[k] for k in ("non_oracle_reports", "id_set_matches",
                                          "row_exact_matches")}
                    for c, b in report["cohorts"].items()},
    }, ensure_ascii=False, indent=2))
    if problems:
        raise SystemExit(1)


if __name__ == "__main__":
    main()