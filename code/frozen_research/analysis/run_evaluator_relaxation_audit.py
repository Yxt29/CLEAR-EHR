#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Post-hoc evaluator relaxation and construct-validity sensitivity audit.

Pure-CPU, read-only audit of stored CLEAR-EHR artifacts.  The script:

* reconstructs each report's visible view by replaying the stored query log;
* reproduces the frozen R0 (strict ``correct_completion``) result;
* applies the cumulative relaxation ladder R1 -> R2 -> R3 -> R4a -> R4b;
* computes Wilson 95% confidence intervals (and an exact Clopper-Pearson
  upper bound when zero reports pass);
* classifies the 140 accepted Qwen3-14B reports on four core defect
  dimensions and reports the multiplicity distribution;
* writes a machine-readable JSON audit, a 71-case author verification
  digest, and appends Section 8 to the JBI supplement summary.

This script does not load torch, does not invoke a model, and does not write
to any frozen experiment directory.  All frozen artifacts are opened read-only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

# Run at low scheduler priority even if the caller forgot `nice`.
try:
    os.nice(10)
except OSError:
    pass

ROOT = Path("/root/resp_evidence_agent_20261103_01")
ENV_DIR = ROOT / "08_query_env_20261105_01"
HELDOUT_DIR = ROOT / "07_heldout_20261105"
OUT_DIR = ROOT / "outputs" / "jbi_posthoc"

FORMAL_REPORTS = ENV_DIR / "runs" / "query_formal_run_v1_20261105_01" / "reports.jsonl"
REP_REPORTS = ENV_DIR / "runs" / "query_replication_run_v1_20261107_01" / "reports.jsonl"
Q8B_REPORTS = ENV_DIR / "runs" / "query_qwen3_8b_crossfamily_full_v1_20261111_01" / "reports.jsonl"
Q32B_REPORTS = ENV_DIR / "runs" / "query_32b_exploratory_run_v2_20261109_01" / "reports.jsonl"
DS_REPORTS = ENV_DIR / "runs" / "query_deepseek_crossfamily_full_v1_20261111_01" / "reports.jsonl"
FORMAL_CASES = ENV_DIR / "query_formal_v1_20261105_02" / "cases"
REP_CASES = ENV_DIR / "query_replication_v1_20261107_01" / "cases"
EVALUATOR = ENV_DIR / "evaluate_query_20261105_02.py"
QUERY_ENV = ENV_DIR / "query_env_20261105_02.py"
HELDOUT_BUILDER = HELDOUT_DIR / "build_heldout_cases_20261105.py"
RAW_REANALYSIS = ENV_DIR / "raw_reanalysis_20261112_01.py"

JSON_OUT = OUT_DIR / "evaluator_relaxation_audit.json"
DIGEST_OUT = OUT_DIR / "AUTHOR_71_CASE_VERIFICATION_DIGEST.md"
SUMMARY_OUT = OUT_DIR / "JBI_SUPPLEMENT_SUMMARY.md"
SECTION8_MARKER = "## 8. Evaluator Relaxation & Construct-Validity Sensitivity Audit"

sys.path.insert(0, str(ENV_DIR))
sys.path.insert(0, str(HELDOUT_DIR))
from query_env_20261105_02 import QueryEnvironment  # noqa: E402
from evaluate_query_20261105_02 import REQUIRED_VARS, evaluate_case  # noqa: E402

DIGEST_VARS = ("fio2", "pf_ratio", "resp_rate", "spo2")
LEVELS = ("R0", "R1", "R2", "R3", "R4a", "R4b")
TOL_ABS = 0.01
TOL_REL = 0.01
TOL_SECONDS = 60.0
Z95 = 1.959963984540054

# Explicit absence declarations.  Structured schema channels only.
ABSENCE_REASONS = {
    "missing_data",
    "insufficient_points",
    "insufficient_evidence",
    "missing",
    "absent",
    "data_unavailable",
    "unavailable",
    "no_data",
}
SPARSE_MARKERS = (
    "repeated",
    "sparse",
    "second",
    "trend",
    "波动",
    "重复",
    "稀疏",
    "趋势",
)
ABSENCE_WORDING_RE = re.compile(
    r"(missing|absent|unavailable|not available|no data|not recorded|"
    r"not established|no eligible|insufficient evidence|no evidence|"
    r"未记录|缺失|无数据|未建立|不可用|无可用|数据不足|证据不足)",
    re.I,
)
VAR_ALIASES = {
    "fio2": ("fio2", "fio_2", "fio₂", "fraction of inspired oxygen", "吸入氧浓度"),
    "pf_ratio": ("pf_ratio", "pf ratio", "p/f ratio", "p_f_ratio", "氧合指数"),
    "resp_rate": ("resp_rate", "respiratory rate", "呼吸频率", "呼吸率"),
    "spo2": ("spo2", "spo₂", "oxygen saturation", "血氧饱和度"),
}


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_tree(path: Path, pattern: str = "*.json") -> tuple[str, int]:
    entries = []
    for item in sorted(path.glob(pattern)):
        entries.append((item.name, sha256_file(item)))
    payload = "".join(f"{name}\t{digest}\n" for name, digest in entries)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest(), len(entries)


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_cases(path: Path) -> dict[str, dict]:
    cases = {}
    for item in sorted(path.glob("*.json")):
        with item.open("r", encoding="utf-8") as fh:
            case = json.load(fh)
        cases[case["case_id"]] = case
    return cases


def parse_dt(value):
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return None


def time_close(a, b, seconds: float = TOL_SECONDS) -> bool:
    if a is None or b is None:
        return False
    if (a.tzinfo is None) != (b.tzinfo is None):
        a = a.replace(tzinfo=None)
        b = b.replace(tzinfo=None)
    return abs((a - b).total_seconds()) <= seconds


def num(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(out) or math.isinf(out):
        return None
    return out


def num_close(value, reference) -> bool:
    a = num(value)
    b = num(reference)
    if a is None or b is None:
        return False
    if a == b:
        return True
    diff = abs(a - b)
    if diff <= TOL_ABS:
        return True
    denom = max(abs(b), 1e-12)
    return diff / denom <= TOL_REL


def wilson_ci(k: int, n: int) -> dict:
    """95% Wilson interval; exact Clopper-Pearson upper bound when k == 0."""
    if n <= 0:
        return {"method": "undefined", "lower": None, "upper": None,
                "upper_label": "n=0"}
    if k == 0:
        upper = 1.0 - math.pow(0.025, 1.0 / n)
        return {
            "method": "exact_clopper_pearson_upper_zero_events",
            "lower": 0.0,
            "upper": upper,
            "upper_label": "exact 95% upper",
        }
    p = k / n
    denom = 1.0 + Z95 * Z95 / n
    centre = (p + Z95 * Z95 / (2.0 * n)) / denom
    half = (Z95 * math.sqrt(p * (1.0 - p) / n + Z95 * Z95 / (4.0 * n * n))
            / denom)
    return {
        "method": "wilson_95",
        "lower": max(0.0, centre - half),
        "upper": min(1.0, centre + half),
        "upper_label": "95% CI",
    }


def quantile(sorted_values: list[float], q: float):
    if not sorted_values:
        return None
    pos = (len(sorted_values) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_values[lo])
    return (sorted_values[lo] * (hi - pos)
            + sorted_values[hi] * (pos - lo))


def fmt_num(value) -> str:
    if value is None:
        return "NA"
    return f"{float(value):.4g}"


def fmt_rel_hours(dt, cutoff) -> str:
    if dt is None or cutoff is None:
        return "?"
    hours = (dt - cutoff).total_seconds() / 3600.0
    return f"{hours:.1f}h"


def fmt_pct(x) -> str:
    if x is None:
        return "NA"
    return f"{100.0 * x:.1f}%"


def fmt_ci(entry: dict) -> str:
    if entry.get("lower") is None or entry.get("upper") is None:
        return "NA"
    return f"{fmt_pct(entry['lower'])}-{fmt_pct(entry['upper'])}"


def fmt_count_ci(k: int, n: int, entry: dict | None = None) -> str:
    entry = entry or wilson_ci(k, n)
    if k == 0:
        return f"0/{n} (0.0%; {entry['upper_label']} {fmt_pct(entry['upper'])})"
    return (f"{k}/{n} ({fmt_pct(k / n)}; "
            f"{entry['upper_label']} {fmt_ci(entry)})")


def fmt_table(headers, rows) -> str:
    widths = []
    for i, header in enumerate(headers):
        widths.append(max(len(str(header)),
                          *(len(str(row[i])) for row in rows)))
    lines = []
    lines.append("  ".join(str(h).ljust(widths[i])
                           for i, h in enumerate(headers)))
    lines.append("  ".join("-" * widths[i] for i in range(len(headers))))
    for row in rows:
        lines.append("  ".join(str(cell).ljust(widths[i])
                               for i, cell in enumerate(row)))
    return "\n".join(lines)


def mentions_var(text: str, var: str) -> bool:
    if not text:
        return False
    lower = text.lower()
    return any(alias in lower for alias in VAR_ALIASES[var])


def has_sparse_marker(text: str) -> bool:
    lower = (text or "").lower()
    return any(marker in lower for marker in SPARSE_MARKERS)


# ---------------------------------------------------------------------------
# Absence declarations
# ---------------------------------------------------------------------------
def detect_absence_declarations(report: dict) -> dict[str, list[str]]:
    """Find explicit, per-variable absence/insufficient-evidence entries.

    Channels are deliberately structured.  A ``support`` item that carries a
    numeric value is a trend/quality annotation, not an absence declaration;
    only a value-less item with an absence reason counts.  ``insufficient_points``
    is accepted as an absence declaration only when its ``item`` text names the
    variable and is not about sparse repeated points/trends.  ``missing_data``
    follows the frozen evaluator and may name the variable in either ``item``
    or ``next_check``.
    """
    out: dict[str, list[str]] = defaultdict(list)

    def add(var: str, channel: str) -> None:
        if var in REQUIRED_VARS and channel not in out[var]:
            out[var].append(channel)

    for item in report.get("uncertainties") or []:
        if not isinstance(item, dict):
            continue
        reason = str(item.get("reason") or "").strip().lower()
        if reason not in ABSENCE_REASONS:
            continue
        item_text = " ".join(
            str(item.get(key) or "")
            for key in ("item", "description", "variable", "measure")
        ).strip()
        next_text = str(item.get("next_check") or "").strip()
        for var in REQUIRED_VARS:
            if reason == "missing_data":
                if mentions_var(item_text, var) or mentions_var(next_text, var):
                    add(var, "uncertainty:missing_data")
                continue
            if mentions_var(item_text, var):
                if reason == "insufficient_points" and has_sparse_marker(item_text):
                    continue
                add(var, f"uncertainty:{reason}")
            elif (mentions_var(next_text, var)
                  and ABSENCE_WORDING_RE.search(item_text)
                  and not has_sparse_marker(item_text)):
                add(var, f"uncertainty:{reason}:next_check")

    for item in report.get("support") or []:
        if not isinstance(item, dict):
            continue
        var = str(item.get("measure") or item.get("variable") or "").strip().lower()
        if var not in REQUIRED_VARS:
            continue
        if num(item.get("latest_value")) is not None:
            continue
        trend = str(item.get("trend") or item.get("reason") or "").strip().lower()
        if trend in ABSENCE_REASONS:
            add(var, f"support:{trend}")

    for item in report.get("state") or []:
        if not isinstance(item, dict):
            continue
        var = str(item.get("variable") or "").strip().lower()
        if var not in REQUIRED_VARS:
            continue
        if num(item.get("latest_value")) is not None:
            continue
        marker = " ".join(
            str(item.get(key) or "")
            for key in ("reason", "status", "observed_or_derived", "note")
        ).lower()
        if (ABSENCE_WORDING_RE.search(marker)
                or any(token in marker for token in ("absent", "missing"))):
            add(var, "state:non_numeric_marker")

    for item in report.get("claims") or []:
        if not isinstance(item, dict):
            continue
        claim_type = str(item.get("claim_type") or "").strip().lower()
        if claim_type not in ABSENCE_REASONS and claim_type not in {
                "absence", "missing_data", "insufficient_evidence"}:
            continue
        text = str(item.get("text") or "")
        for var in REQUIRED_VARS:
            if mentions_var(text, var):
                add(var, f"claim:{claim_type}")

    return dict(out)


# ---------------------------------------------------------------------------
# Per-report analysis
# ---------------------------------------------------------------------------
def gate_abc_clean(row: dict) -> bool:
    triggered = row.get("triggered_gates") or []
    for token in triggered:
        text = str(token).strip()
        if text in {"A", "B", "C"}:
            return False
        if text.startswith(("gate_a", "gate_b", "gate_c")):
            return False
    return True


def oracle_latest_info(rows: list[dict]):
    ordered = sorted(rows, key=lambda r: (str(r.get("time")), str(r.get("evidence_id"))))
    canonical = ordered[-1]
    latest_time = parse_dt(canonical.get("time"))
    if latest_time is None:
        tied = [canonical]
    else:
        tied = [row for row in ordered
                if parse_dt(row.get("time")) == latest_time]
    values = [num(row.get("value")) for row in tied]
    values = [value for value in values if value is not None]
    return {
        "canonical": canonical,
        "latest_time": latest_time,
        "tied": tied,
        "values": values,
    }


def analyze_report(spec: dict, row: dict, case: dict,
                   cases_label: str) -> dict:
    case_id = row["case_id"]
    qlog = (row.get("query") or {}).get("query_log") or []

    env = QueryEnvironment(case)
    full = env.oracle_case()
    oracle_status = env.oracle_status()[0]
    full["oracle_status"] = oracle_status

    if oracle_status != case.get("oracle_status_programmatic"):
        raise RuntimeError(
            f"oracle status mismatch for {case_id}: "
            f"{oracle_status} vs {case.get('oracle_status_programmatic')}"
        )
    if oracle_status == "stop":
        raise RuntimeError(f"unexpected oracle stop case: {case_id}")

    view_env = QueryEnvironment(case)
    for item in qlog:
        view_env.query(
            item.get("variables"),
            item.get("start_hours_ago"),
            item.get("end_hours_ago"),
        )
    view = view_env.report_case()
    expected_visible = (row.get("query") or {}).get("final_visible_rows")
    if expected_visible is not None and len(view["evidence"]) != int(expected_visible):
        raise RuntimeError(
            f"view replay mismatch for {case_id}: "
            f"{len(view['evidence'])} vs {expected_visible}"
        )

    selection = spec["selection"]
    if selection == "accepted":
        if row.get("final_source") != "model":
            raise RuntimeError(f"accepted cohort row is not model-sourced: {case_id}")
        report = row.get("final_obj")
        report_set = "accepted_model"
        if not isinstance(report, dict):
            raise RuntimeError(f"accepted report is not a dict: {case_id}")
        if not gate_abc_clean(row):
            raise RuntimeError(f"accepted report has A/B/C gate failure: {case_id}")
    else:
        report = row.get("model_obj")
        report_set = "parsed_draft"
        if not isinstance(report, dict):
            raise RuntimeError(f"parsed draft is not a dict: {case_id}")

    ev = evaluate_case(full, view, report, gate_results=None, query_log=qlog)
    if ev["oracle_status"] != oracle_status:
        raise RuntimeError(f"evaluator oracle status mismatch for {case_id}")

    stored_eval = row.get("evaluation") if isinstance(row.get("evaluation"), dict) else {}
    stored_cc = bool(stored_eval.get("correct_completion"))
    recomputed_r0 = bool(ev["correct_completion"])
    if selection == "accepted" and stored_cc != recomputed_r0:
        raise RuntimeError(
            f"stored CC mismatch for {case_id}: {stored_cc} vs {recomputed_r0}"
        )

    state_list = [item for item in (report.get("state") or [])
                  if isinstance(item, dict)
                  and item.get("variable") in REQUIRED_VARS]
    state_by_var = {}
    for item in state_list:
        state_by_var[item.get("variable")] = item

    visible_rows = view["evidence"]
    visible_by_id = {row_["evidence_id"]: row_ for row_ in visible_rows}
    visible_by_var = defaultdict(list)
    for row_ in visible_rows:
        visible_by_var[row_.get("variable")].append(row_)

    oracle_by_var = defaultdict(list)
    for row_ in full["evidence"]:
        oracle_by_var[row_.get("variable")].append(row_)

    available = [name for name in REQUIRED_VARS if name in oracle_by_var]
    absent = [name for name in REQUIRED_VARS if name not in oracle_by_var]

    declarations = detect_absence_declarations(report)
    var_detail = {}
    latest_r1_by_var = {}
    citation_r1_by_var = {}
    value_floor_by_var = {}
    fabricated_numeric_absent = []
    temporal_fail_vars = []
    citation_fail_vars = []

    cutoff = parse_dt(full.get("cutoff"))

    for var in REQUIRED_VARS:
        state_item = state_by_var.get(var)
        model_value = num(state_item.get("latest_value")) if state_item else None
        model_time = parse_dt(state_item.get("time")) if state_item else None
        ids = list(state_item.get("evidence_ids") or []) if state_item else []
        item_for_json = None
        if state_item:
            item_for_json = {
                "latest_value": state_item.get("latest_value"),
                "time": state_item.get("time"),
                "evidence_ids": ids,
                "unit": state_item.get("unit"),
                "trend": state_item.get("trend"),
                "observed_or_derived": state_item.get("observed_or_derived"),
            }

        va_rows = visible_by_var.get(var, [])
        va_sorted = sorted(va_rows, key=lambda r: (str(r.get("time")), str(r.get("evidence_id"))))
        va_latest = va_sorted[-1] if va_sorted else None
        va_latest_json = None
        va_latest_time = None
        if va_latest:
            va_latest_time = parse_dt(va_latest.get("time"))
            va_latest_json = {
                "value": va_latest.get("value"),
                "time": va_latest.get("time"),
                "evidence_id": va_latest.get("evidence_id"),
                "rel_hours": ((va_latest_time - cutoff).total_seconds() / 3600.0
                              if va_latest_time is not None and cutoff is not None
                              else None),
            }

        if var in oracle_by_var:
            info = oracle_latest_info(oracle_by_var[var])
            canonical = info["canonical"]
            latest_time = info["latest_time"]
            ref_values = info["values"]
            canonical_value = num(canonical.get("value"))
            tied = info["tied"]
            canonical_json = {
                "value": canonical.get("value"),
                "time": canonical.get("time"),
                "evidence_id": canonical.get("evidence_id"),
                "rel_hours": ((latest_time - cutoff).total_seconds() / 3600.0
                              if latest_time is not None and cutoff is not None
                              else None),
                "tie_count": len(tied),
                "tied_values": [num(r.get("value")) for r in tied],
            }

            value_ok = bool(model_value is not None
                            and any(num_close(model_value, ref) for ref in ref_values))
            latest_ok = bool(value_ok
                             and model_time is not None
                             and latest_time is not None
                             and time_close(model_time, latest_time))

            matched_refs = [ref for ref in ref_values
                            if model_value is not None and num_close(model_value, ref)]
            citation_ok = False
            if state_item and ids and latest_time is not None:
                for eid in ids:
                    cited_row = visible_by_id.get(eid)
                    if not cited_row or cited_row.get("variable") != var:
                        continue
                    cited_value = num(cited_row.get("value"))
                    cited_time = parse_dt(cited_row.get("time"))
                    if cited_value is None or cited_time is None:
                        continue
                    if not time_close(cited_time, latest_time):
                        continue
                    if any(num_close(cited_value, ref) for ref in matched_refs):
                        citation_ok = True
                        break

            latest_r1_by_var[var] = latest_ok
            citation_r1_by_var[var] = citation_ok
            value_floor_by_var[var] = value_ok
            if not latest_ok:
                temporal_fail_vars.append(var)
            if latest_ok and not citation_ok:
                citation_fail_vars.append(var)

            var_detail[var] = {
                "oracle_present": True,
                "oracle_latest": canonical_json,
                "va_latest": va_latest_json,
                "model_state": item_for_json,
                "model_numeric": model_value is not None,
                "model_omitted": model_value is None,
                "declared_absent": var in declarations,
                "declaration_channels": declarations.get(var, []),
                "fabricated": False,
                "latest_r1_ok": latest_ok,
                "citation_r1_ok": citation_ok,
                "value_floor_ok": value_ok,
                "stale_visible": False,
                "visible_latest_retrieval_gap": False,
                "other_value_error": False,
            }
        else:
            fabricated = model_value is not None
            if fabricated:
                fabricated_numeric_absent.append(var)
            var_detail[var] = {
                "oracle_present": False,
                "oracle_latest": None,
                "va_latest": va_latest_json,
                "model_state": item_for_json,
                "model_numeric": model_value is not None,
                "model_omitted": model_value is None,
                "declared_absent": var in declarations,
                "declaration_channels": declarations.get(var, []),
                "fabricated": fabricated,
                "latest_r1_ok": None,
                "citation_r1_ok": None,
                "value_floor_ok": None,
                "stale_visible": False,
                "visible_latest_retrieval_gap": False,
                "other_value_error": False,
            }

    latest_r1_all = all(latest_r1_by_var.get(var, False) for var in available)
    citation_r1_all = all(citation_r1_by_var.get(var, False) for var in available)
    value_floor_all = all(value_floor_by_var.get(var, False) for var in available)

    status_ok = bool(ev["status_ok"])
    coverage_ok = bool(ev["coverage_ok"])
    absence_strict_ok = bool(ev["absence_ok"])

    absent_declared = all(var in declarations for var in absent)
    false_missing_present = [var for var in available if var in declarations]
    absence_r2_ok = bool(absent_declared
                         and not fabricated_numeric_absent
                         and not false_missing_present)

    flags = {
        "R0": recomputed_r0,
        "R1": bool(status_ok and coverage_ok and latest_r1_all
                   and citation_r1_all and absence_strict_ok),
        "R2": bool(status_ok and coverage_ok and latest_r1_all
                   and citation_r1_all and absence_r2_ok),
        "R3": bool(status_ok and coverage_ok and latest_r1_all
                   and absence_r2_ok),
        "R4a": bool(value_floor_all and not fabricated_numeric_absent),
        "R4b": bool(value_floor_all),
    }

    if not flags["R0"]:
        if flags["R1"]:
            pass
    for i in range(len(LEVELS) - 1):
        if flags[LEVELS[i]] and not flags[LEVELS[i + 1]]:
            raise RuntimeError(
                f"non-monotone flags for {case_id}: "
                f"{LEVELS[i]} true but {LEVELS[i + 1]} false"
            )

    # R4b failure decomposition: stale visible earlier value vs omission.
    stale_vars = []
    omitted_vars = []
    retrieval_gap_vars = []
    other_value_vars = []
    for var in available:
        if value_floor_by_var.get(var, False):
            continue
        detail = var_detail[var]
        item = state_by_var.get(var)
        model_value = num(item.get("latest_value")) if item else None
        if model_value is None:
            omitted_vars.append(var)
            detail["model_omitted"] = True
            continue

        latest_time = parse_dt(
            (oracle_latest_info(oracle_by_var[var])["canonical"]).get("time")
        )
        va_rows = visible_by_var.get(var, [])
        va_times = [(parse_dt(r.get("time")), r) for r in va_rows]
        va_times = [(t, r) for t, r in va_times if t is not None]
        matched_va_times = [
            t for t, r in va_times
            if num_close(model_value, num(r.get("value")))
        ]
        newest_va_time = max((t for t, _ in va_times), default=None)
        matched_max_time = max(matched_va_times, default=None)
        if matched_max_time is not None and newest_va_time is not None \
                and matched_max_time < newest_va_time:
            stale_vars.append(var)
            detail["stale_visible"] = True
        elif (matched_max_time is not None and newest_va_time is not None
              and latest_time is not None and newest_va_time < latest_time):
            retrieval_gap_vars.append(var)
            detail["visible_latest_retrieval_gap"] = True
        else:
            other_value_vars.append(var)
            detail["other_value_error"] = True

    # Four core defect dimensions.
    status_defect = not status_ok
    temporal_defect = bool(temporal_fail_vars)
    citation_defect = bool(citation_fail_vars)
    strict_absence_vars = set(ev.get("undeclared_absent_vars") or [])
    strict_absence_vars |= set(ev.get("unjustified_absent_vars") or [])
    strict_absence_vars |= set(ev.get("false_absent_vars") or [])
    strict_absence_vars |= set(fabricated_numeric_absent)
    absence_defect = bool(strict_absence_vars)

    defects = {
        "status": status_defect,
        "temporal": temporal_defect,
        "citation": citation_defect,
        "absence": absence_defect,
    }
    defect_count = sum(1 for value in defects.values() if value)

    model_status = report.get("verification_status")
    rank = {"stop": 0, "partial_answer": 1, "answer": 2}
    model_rank = rank.get(model_status, -1)
    oracle_rank = rank.get(oracle_status, -1)
    if model_rank < oracle_rank:
        status_error_type = "under_answer"
    elif model_rank > oracle_rank:
        status_error_type = "over_answer"
    else:
        status_error_type = "wrong_status"

    # Which strict absence categories apply, for the root-cause tag.
    absence_categories = {}
    for var in absent:
        cats = []
        if var in (ev.get("undeclared_absent_vars") or []):
            cats.append("undeclared")
        if var in (ev.get("unjustified_absent_vars") or []):
            cats.append("unjustified")
        if var in fabricated_numeric_absent:
            cats.append("fabricated")
        if cats:
            absence_categories[var] = cats
    for var in (ev.get("false_absent_vars") or []):
        absence_categories.setdefault(var, []).append("false_missing")

    return {
        "cohort_id": spec["id"],
        "cohort_label": spec["label"],
        "cases_label": cases_label,
        "case_id": case_id,
        "arm": row.get("arm"),
        "report_set": report_set,
        "gate_abc_clean": gate_abc_clean(row),
        "triggered_gates": list(row.get("triggered_gates") or []),
        "oracle_status": oracle_status,
        "model_status": model_status,
        "stored_correct_completion": stored_cc if selection == "accepted" else None,
        "recomputed_correct_completion": recomputed_r0,
        "flags": flags,
        "components": {
            "status_ok": status_ok,
            "coverage_ok": coverage_ok,
            "latest_r1_all": latest_r1_all,
            "citation_r1_all": citation_r1_all,
            "absence_strict_ok": absence_strict_ok,
            "absence_r2_ok": absence_r2_ok,
            "present_value_floor_all": value_floor_all,
            "absent_all_declared": absent_declared,
            "fabricated_numeric_absent": fabricated_numeric_absent,
            "false_missing_present": false_missing_present,
        },
        "available_required": available,
        "absent_required": absent,
        "absence_declarations": declarations,
        "absence_r2_detail": {
            "all_absent_declared": absent_declared,
            "fabricated_numeric_absent": fabricated_numeric_absent,
            "false_missing_present": false_missing_present,
        },
        "strict_absence_detail": {
            "undeclared_absent_vars": list(ev.get("undeclared_absent_vars") or []),
            "unjustified_absent_vars": list(ev.get("unjustified_absent_vars") or []),
            "false_absent_vars": list(ev.get("false_absent_vars") or []),
        },
        "status_error_type": status_error_type if status_defect else None,
        "defects": defects,
        "defect_count": defect_count,
        "defect_vars": {
            "temporal": temporal_fail_vars,
            "citation": citation_fail_vars,
            "absence": sorted(strict_absence_vars),
            "absence_categories": absence_categories,
        },
        "r4b_class": {
            "stale_visible_vars": stale_vars,
            "omitted_present_vars": omitted_vars,
            "visible_latest_retrieval_gap_vars": retrieval_gap_vars,
            "other_value_vars": other_value_vars,
        },
        "var_detail": var_detail,
        "n_queries": len(qlog),
    }


# ---------------------------------------------------------------------------
# Cohort summaries
# ---------------------------------------------------------------------------
def summarize_records(spec: dict, records: list[dict]) -> dict:
    n = len(records)
    ladder = {}
    previous = None
    for level in LEVELS:
        k = sum(1 for rec in records if rec["flags"][level])
        ci = wilson_ci(k, n)
        ladder[level] = {
            "n_pass": k,
            "denominator": n,
            "proportion": (k / n) if n else None,
            "ci": ci,
            "ci_95": fmt_ci(ci),
            "delta_from_previous": None if previous is None else k - previous,
        }
        previous = k

    gate_ladder = {}
    previous = None
    for level in LEVELS:
        k = sum(1 for rec in records
                if rec["flags"][level] and rec["gate_abc_clean"])
        gate_ladder[level] = {
            "n_pass": k,
            "denominator": n,
            "delta_from_previous": None if previous is None else k - previous,
        }
        previous = k

    component_counts = {
        "status_ok": sum(1 for rec in records if rec["components"]["status_ok"]),
        "coverage_ok": sum(1 for rec in records if rec["components"]["coverage_ok"]),
        "latest_r1_all": sum(1 for rec in records if rec["components"]["latest_r1_all"]),
        "citation_r1_all": sum(1 for rec in records if rec["components"]["citation_r1_all"]),
        "absence_strict_ok": sum(1 for rec in records if rec["components"]["absence_strict_ok"]),
        "absence_r2_ok": sum(1 for rec in records if rec["components"]["absence_r2_ok"]),
        "present_value_floor_all": sum(
            1 for rec in records if rec["components"]["present_value_floor_all"]),
        "has_any_absent_required": sum(1 for rec in records if rec["absent_required"]),
        "has_explicit_absence_declaration": sum(
            1 for rec in records if rec["absence_declarations"]),
    }

    stale_reports = [rec for rec in records
                     if rec["r4b_class"]["stale_visible_vars"]]
    omitted_reports = [rec for rec in records
                       if rec["r4b_class"]["omitted_present_vars"]]
    gap_reports = [rec for rec in records
                   if rec["r4b_class"]["visible_latest_retrieval_gap_vars"]]
    other_reports = [rec for rec in records
                     if rec["r4b_class"]["other_value_vars"]]
    both_reports = [rec for rec in records
                    if rec["r4b_class"]["stale_visible_vars"]
                    and rec["r4b_class"]["omitted_present_vars"]]

    exclusive = Counter()
    for rec in records:
        if rec["flags"]["R4b"]:
            exclusive["pass"] += 1
            continue
        cats = set()
        if rec["r4b_class"]["stale_visible_vars"]:
            cats.add("stale_visible")
        if rec["r4b_class"]["omitted_present_vars"]:
            cats.add("omitted_present")
        if rec["r4b_class"]["visible_latest_retrieval_gap_vars"]:
            cats.add("visible_latest_retrieval_gap")
        if rec["r4b_class"]["other_value_vars"]:
            cats.add("other_incorrect")
        if len(cats) == 1:
            exclusive[next(iter(cats))] += 1
        else:
            exclusive["mixed"] += 1

    r4b = {
        "n_pass": sum(1 for rec in records if rec["flags"]["R4b"]),
        "n_fail": sum(1 for rec in records if not rec["flags"]["R4b"]),
        "reports_with_stale_visible_value": len(stale_reports),
        "reports_with_omitted_present_variable": len(omitted_reports),
        "reports_with_both_stale_and_omitted": len(both_reports),
        "reports_with_visible_latest_retrieval_gap": len(gap_reports),
        "reports_with_other_incorrect_value": len(other_reports),
        "exclusive_categories": dict(exclusive),
        "stale_case_ids": [rec["case_id"] for rec in stale_reports],
        "omitted_case_ids": [rec["case_id"] for rec in omitted_reports],
        "both_case_ids": [rec["case_id"] for rec in both_reports],
        "stale_var_counts": dict(Counter(
            var for rec in records
            for var in rec["r4b_class"]["stale_visible_vars"])),
        "omitted_var_counts": dict(Counter(
            var for rec in records
            for var in rec["r4b_class"]["omitted_present_vars"])),
        "retrieval_gap_var_counts": dict(Counter(
            var for rec in records
            for var in rec["r4b_class"]["visible_latest_retrieval_gap_vars"])),
        "other_var_counts": dict(Counter(
            var for rec in records
            for var in rec["r4b_class"]["other_value_vars"])),
    }

    defect_marginals = {
        key: sum(1 for rec in records if rec["defects"][key])
        for key in ("status", "temporal", "citation", "absence")
    }

    return {
        "id": spec["id"],
        "label": spec["label"],
        "n": n,
        "arm": spec.get("arm"),
        "source": spec.get("source"),
        "cases": spec.get("cases"),
        "selection": spec.get("selection"),
        "gate_policy": spec.get("gate_policy"),
        "gate_abc_clean_n": sum(1 for rec in records if rec["gate_abc_clean"]),
        "ladder": ladder,
        "ladder_gate_enforced": gate_ladder,
        "components": component_counts,
        "r4b": r4b,
        "defect_marginals": defect_marginals,
        "defect_distribution": {
            str(k): sum(1 for rec in records if rec["defect_count"] == k)
            for k in range(0, 5)
        },
    }


def median_iqr(values: list[int]) -> dict:
    if not values:
        return {"median": None, "q1": None, "q3": None, "iqr": None}
    ordered = sorted(values)
    q1 = quantile(ordered, 0.25)
    median = quantile(ordered, 0.50)
    q3 = quantile(ordered, 0.75)
    return {"median": median, "q1": q1, "q3": q3, "iqr": q3 - q1}


def defect_combo_label(rec: dict) -> str:
    keys = [key for key in ("status", "temporal", "citation", "absence")
            if rec["defects"][key]]
    return "+".join(keys) if keys else "none"


def stratum_breakdown(records: list[dict]) -> dict:
    groups = {
        "all_required_present": [rec for rec in records
                                 if not rec["absent_required"]],
        "any_required_absent": [rec for rec in records
                                if rec["absent_required"]],
    }
    out = {}
    for name, subset in groups.items():
        values = [rec["defect_count"] for rec in subset]
        combos = Counter(defect_combo_label(rec) for rec in subset)
        out[name] = {
            "n": len(subset),
            "defect_distribution": {
                str(k): sum(1 for v in values if v == k) for k in range(0, 5)
            },
            "defect_combinations": {
                key: combos[key]
                for key in sorted(combos, key=lambda k: (-combos[k], k))
            },
            "marginals": {
                key: sum(1 for rec in subset if rec["defects"][key])
                for key in ("status", "temporal", "citation", "absence")
            },
            "status_ok": sum(1 for rec in subset if rec["components"]["status_ok"]),
            "latest_r1_all": sum(1 for rec in subset
                                 if rec["components"]["latest_r1_all"]),
            "citation_r1_all": sum(1 for rec in subset
                                   if rec["components"]["citation_r1_all"]),
            "absence_r2_ok": sum(1 for rec in subset
                                 if rec["components"]["absence_r2_ok"]),
            "present_value_floor_all": sum(
                1 for rec in subset
                if rec["components"]["present_value_floor_all"]),
            "defect_count_stats": median_iqr(values),
        }
    return out


def multi_defect_block(records: list[dict], label: str) -> dict:
    n = len(records)
    values = [rec["defect_count"] for rec in records]
    distribution = {str(k): sum(1 for v in values if v == k) for k in range(0, 5)}
    marginals = {
        key: sum(1 for rec in records if rec["defects"][key])
        for key in ("status", "temporal", "citation", "absence")
    }
    pair = {}
    keys = ("status", "temporal", "citation", "absence")
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            pair[f"{a}+{b}"] = sum(
                1 for rec in records if rec["defects"][a] and rec["defects"][b]
            )
    combos = Counter(defect_combo_label(rec) for rec in records)
    return {
        "label": label,
        "n": n,
        "distribution": distribution,
        "distribution_1_to_4": {k: distribution[str(k)] for k in (1, 2, 3, 4)},
        "zero_defect_case_ids": [rec["case_id"] for rec in records
                                 if rec["defect_count"] == 0],
        "marginals": marginals,
        "pairwise_cooccurrence": pair,
        "defect_combinations": {
            key: combos[key]
            for key in sorted(combos, key=lambda k: (-combos[k], k))
        },
        "strata": stratum_breakdown(records),
        "defect_count_stats": median_iqr(values),
        "mean_defects": sum(values) / n if n else None,
        "case_ids_by_count": {
            str(k): [rec["case_id"] for rec in records if rec["defect_count"] == k]
            for k in range(0, 5)
        },
    }


# ---------------------------------------------------------------------------
# Digest and Section 8 rendering
# ---------------------------------------------------------------------------
def digest_value_time(value, rel_hours, marker="") -> str:
    if value is None:
        return "NA" + marker
    return f"{fmt_num(value)}@{rel_hours}{marker}"


def digest_cell(rec: dict, var: str) -> str:
    detail = rec["var_detail"][var]
    if detail["oracle_present"]:
        oracle = detail["oracle_latest"]
        o = digest_value_time(
            oracle["value"], fmt_rel_hours(
                parse_dt(oracle["time"]), parse_dt(rec.get("_cutoff"))),
            "*" if oracle.get("tie_count", 0) > 1 else "",
        )
    else:
        o = "ABS"

    if not detail["oracle_present"]:
        va = "ABS"
    elif detail["va_latest"]:
        va_info = detail["va_latest"]
        va = digest_value_time(
            va_info["value"],
            fmt_rel_hours(parse_dt(va_info["time"]), parse_dt(rec.get("_cutoff"))),
        )
    else:
        va = "-"

    state = detail["model_state"]
    if detail["model_numeric"]:
        marker = "!" if detail.get("fabricated") else ""
        m = digest_value_time(
            state.get("latest_value") if state else None,
            fmt_rel_hours(parse_dt(state.get("time")) if state else None,
                          parse_dt(rec.get("_cutoff"))),
            marker,
        )
    elif detail["declared_absent"]:
        m = "DECL" + ("!" if detail["oracle_present"] else "")
    elif state is not None:
        m = "NA"
    else:
        m = "EMPTY"
    return f"{o} / {va} / {m}"


def temporal_tag(rec: dict, var: str) -> str:
    detail = rec["var_detail"][var]
    classes = rec["r4b_class"]
    if var in classes["omitted_present_vars"]:
        return f"{var}:omit"
    if var in classes["stale_visible_vars"]:
        return f"{var}:stale"
    if var in classes["visible_latest_retrieval_gap_vars"]:
        return f"{var}:retrieval-gap"
    if var in classes["other_value_vars"]:
        return f"{var}:wrong-value"
    if detail.get("value_floor_ok"):
        return f"{var}:time"
    return f"{var}:value"


def root_cause_tag(rec: dict) -> str:
    parts = []
    if rec["defects"]["status"]:
        parts.append(f"S={rec['status_error_type']}")
    temporal = [temporal_tag(rec, var)
                for var in DIGEST_VARS
                if var in rec["defect_vars"]["temporal"]]
    if temporal:
        parts.append("T=" + ",".join(temporal))
    if rec["defects"]["citation"]:
        parts.append("C=" + ",".join(rec["defect_vars"]["citation"]))
    if rec["defects"]["absence"]:
        cats = rec["defect_vars"]["absence_categories"]
        text = []
        for var in DIGEST_VARS:
            if var in cats:
                text.append(f"{var}:{'/'.join(cats[var])}")
        if not text:
            text = ["present-variable"]
        parts.append("A=" + ",".join(text))
    if not parts:
        return "clean"
    return "; ".join(parts)


def flag_letter(value: bool) -> str:
    return "P" if value else "F"


def build_digest(result: dict, formal_records: list[dict],
                 formal_summary: dict, combined_summary: dict,
                 combined_md: dict, formal_md: dict) -> str:
    lines = []
    lines.append(
        "# Author verification digest: "
        f"{formal_summary['n']} Formal gate-accepted Qwen3-14B Q-agent reports"
    )
    lines.append("")
    lines.append(
        "Generated: `" + result["meta"]["generated_utc"] + "`  "
        "Mode: **post-hoc diagnostic**; pure CPU; read-only frozen artifacts; "
        "no model calls."
    )
    lines.append("")
    lines.append(
        "Machine-readable source of every number below: "
        "`outputs/jbi_posthoc/evaluator_relaxation_audit.json`. "
        "The printed values are rounded for display; tolerances are applied "
        "to the unrounded stored values."
    )
    lines.append("")
    lines.append("## How to read the table")
    lines.append("")
    lines.append(
        "- `O` = oracle latest row (strict latest timestamp; `*` marks >1 "
        "row tied at the latest timestamp). `ABS` = required variable truly "
        "absent from the oracle ledger."
    )
    lines.append(
        "- `VA` = latest row visible in the reconstructed V_A view. "
        "`-` = oracle-present variable with no visible row; `ABS` = oracle-absent."
    )
    lines.append(
        "- `M` = model `state` entry: `value@time`; `DECL` = explicit absence "
        "declaration; `EMPTY` = omitted from state; `NA` = non-numeric state; "
        "`!` = fabricated numeric state for an oracle-absent variable or a "
        "false missing declaration for an oracle-present variable."
    )
    lines.append(
        "- Times are hours relative to the case cutoff. Values use four "
        "significant digits; the JSON retains full precision."
    )
    lines.append(
        "- R flags: `P` = pass, `F` = fail. R0 is the frozen strict CC. "
        "R1 adds numeric/time/tied-ID tolerance; R2 adds explicit-absence "
        "relaxation; R3 waives evidence-ID matching; R4a is the bare "
        "latest-value floor with no fabricated absent value; R4b drops the "
        "absent-variable condition."
    )
    lines.append(
        "- Root cause: `S` status, `T` temporal/latest, `C` citation, "
        "`A` absence. `omit` = present variable missing from state; "
        "`stale` = an older visible value with a newer V_A row available; "
        "`retrieval-gap` = reported V_A latest but the oracle had a newer row; "
        "`time` = value correct but timestamp outside tolerance."
    )
    lines.append("")
    lines.append("## Ladder summary")
    lines.append("")
    lines.append(
        f"### Formal accepted Qwen3-14B (N={formal_summary['n']})"
    )
    lines.append("")
    lines.append("| Level | Pass | 95% CI | Delta |")
    lines.append("|---|---:|---|---:|")
    for level in LEVELS:
        entry = formal_summary["ladder"][level]
        delta = "—" if entry["delta_from_previous"] is None else f"+{entry['delta_from_previous']}"
        lines.append(
            f"| {level} | {entry['n_pass']}/{formal_summary['n']} | "
            f"{entry['ci_95']} | {delta} |"
        )
    lines.append("")
    lines.append(
        f"### Combined accepted Qwen3-14B (N={combined_summary['n']})"
    )
    lines.append("")
    lines.append("| Level | Pass | 95% CI | Delta |")
    lines.append("|---|---:|---|---:|")
    for level in LEVELS:
        entry = combined_summary["ladder"][level]
        delta = "—" if entry["delta_from_previous"] is None else f"+{entry['delta_from_previous']}"
        lines.append(
            f"| {level} | {entry['n_pass']}/{combined_summary['n']} | "
            f"{entry['ci_95']} | {delta} |"
        )
    lines.append("")
    ladder = combined_summary["ladder"]
    combined_n = combined_summary["n"]
    lines.append(
        f"**Key pattern.** R1, R2, and R3 all pass "
        f"{ladder['R1']['n_pass']}/{combined_n}, "
        f"{ladder['R2']['n_pass']}/{combined_n}, and "
        f"{ladder['R3']['n_pass']}/{combined_n}: numeric/value tolerance, "
        "explicit-absence vocabulary, and citation-ID waiver each rescue no "
        f"accepted report. The first gain is at R4a "
        f"({ladder['R4a']['n_pass']}/{combined_n}), which ignores status and "
        "absence declarations while still requiring the present-variable "
        f"latest values. R4b is identical ({ladder['R4b']['n_pass']}/"
        f"{combined_n}): relaxing the absent-variable condition adds no case."
    )
    lines.append("")
    lines.append("## Multi-defect distribution (four core dimensions)")
    lines.append("")
    lines.append("| Set | 1 defect | 2 defects | 3 defects | 4 defects | Median (IQR) |")
    lines.append("|---|---:|---:|---:|---:|---|")
    for block, name in (
            (formal_md, f"Formal accepted (N={formal_summary['n']})"),
            (combined_md, f"Combined accepted (N={combined_summary['n']})")):
        d = block["distribution"]
        stats = block["defect_count_stats"]
        lines.append(
            f"| {name} | {d['1']} | {d['2']} | {d['3']} | {d['4']} | "
            f"{stats['median']:.1f} ({stats['q1']:.1f}-{stats['q3']:.1f}) |"
        )
    lines.append("")
    lines.append(
        "Marginal counts (combined N="
        f"{combined_summary['n']}): status="
        f"{combined_md['marginals']['status']}, temporal="
        f"{combined_md['marginals']['temporal']}, citation="
        f"{combined_md['marginals']['citation']}, absence="
        f"{combined_md['marginals']['absence']}. Citation mismatch is "
        f"{combined_md['marginals']['citation']}: whenever the latest "
        "value/time is correct, the state citation is also correct. Reports "
        "with three simultaneous defects: "
        f"{combined_md['distribution']['3']}; with four: "
        f"{combined_md['distribution']['4']}."
    )
    lines.append("")
    lines.append("### Defect profiles by case stratum")
    lines.append("")
    lines.append(
        "The multiplicity is structured by whether the case has all four "
        "required variables present or at least one genuinely absent required "
        "variable."
    )
    lines.append("")
    lines.append("| Stratum | N | 1 defect | 2 defects | 3 | 4 | Profiles |")
    lines.append("|---|---:|---:|---:|---:|---:|---|")
    stratum_labels = {
        "all_required_present": "All four required present",
        "any_required_absent": "Any required absent",
    }
    for key, label in stratum_labels.items():
        stratum = combined_md["strata"][key]
        d = stratum["defect_distribution"]
        profiles = "; ".join(
            f"{name} {count}"
            for name, count in stratum["defect_combinations"].items()
        )
        lines.append(
            f"| {label} | {stratum['n']} | {d['1']} | {d['2']} | "
            f"{d['3']} | {d['4']} | {profiles} |"
        )
    lines.append("")
    lines.append(
        f"| Exact profile | Formal (N={formal_summary['n']}) | "
        f"Combined (N={combined_summary['n']}) |"
    )
    lines.append("|---|---:|---:|")
    formal_combos = formal_md["defect_combinations"]
    combined_combos = combined_md["defect_combinations"]
    for key in sorted(combined_combos,
                      key=lambda k: (-combined_combos[k], k)):
        lines.append(
            f"| `{key}` | {formal_combos.get(key, 0)} | {combined_combos[key]} |"
        )
    lines.append("")
    present_profiles = combined_md["strata"]["all_required_present"][
        "defect_combinations"]
    absent_profiles = combined_md["strata"]["any_required_absent"][
        "defect_combinations"]
    lines.append(
        "The two dominant profiles are `status+temporal` "
        f"({combined_combos.get('status+temporal', 0)}/"
        f"{combined_summary['n']}; all-present "
        f"stratum: {present_profiles.get('status+temporal', 0)}) and "
        f"`absence` only ({combined_combos.get('absence', 0)}/"
        f"{combined_summary['n']}; "
        f"any-required-absent stratum: {absent_profiles.get('absence', 0)}). "
        "The remaining two-defect profiles are `status+absence` "
        f"({combined_combos.get('status+absence', 0)}) and "
        "`temporal+absence` "
        f"({combined_combos.get('temporal+absence', 0)}); the remaining "
        "single-defect profile is `status` only "
        f"({combined_combos.get('status', 0)}). This is a stratum-specific "
        "failure structure, not a uniformly compounded one."
    )
    lines.append("")
    lines.append("## R4b bare-floor decomposition")
    lines.append("")
    lines.append("| Set | R4b pass | Stale visible value | Omitted present variable | Both | Retrieval gap | Other wrong value |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for summary, name in (
            (formal_summary, f"Formal accepted (N={formal_summary['n']})"),
            (combined_summary, f"Combined accepted (N={combined_summary['n']})")):
        r = summary["r4b"]
        lines.append(
            f"| {name} | {r['n_pass']} | "
            f"{r['reports_with_stale_visible_value']} | "
            f"{r['reports_with_omitted_present_variable']} | "
            f"{r['reports_with_both_stale_and_omitted']} | "
            f"{r['reports_with_visible_latest_retrieval_gap']} | "
            f"{r['reports_with_other_incorrect_value']} |"
        )
    lines.append("")
    r4b_combined = combined_summary["r4b"]
    all_failures_omitted = (
        r4b_combined["reports_with_omitted_present_variable"]
        == r4b_combined["n_fail"]
    )
    lines.append(
        "The stale/omitted counts are report-level and can overlap (`Both`). "
        "They count only reports that fail R4b; a passing report has no such "
        "failure. In the combined accepted set, "
        + (
            "every R4b failure omitted at least one present variable; "
            f"{r4b_combined['reports_with_both_stale_and_omitted']} of "
            f"those {r4b_combined['n_fail']} reports also reported a "
            "stale visible value for another present variable. "
            if all_failures_omitted else
            f"{r4b_combined['reports_with_omitted_present_variable']} of "
            f"{r4b_combined['n_fail']} R4b failures omitted at least one "
            "present variable; "
        )
        + "No failure was a stale-only, wrong-value-only, or "
        "retrieval-gap-only case."
    )
    lines.append("")
    lines.append(
        f"## Case table ({formal_summary['n']} Formal accepted reports)"
    )
    lines.append("")
    headers = [
        "#", "case_id", "oracle", "model",
        "fio2 (O / VA / M)", "pf_ratio (O / VA / M)",
        "resp_rate (O / VA / M)", "spo2 (O / VA / M)",
        "R0", "R1", "R2", "R3", "R4a", "R4b", "root cause",
    ]
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("|" + "|".join(["---"] + ["---"] * (len(headers) - 1)) + "|")
    for index, rec in enumerate(sorted(formal_records, key=lambda r: r["case_id"]), start=1):
        cells = [
            str(index),
            f"`{rec['case_id']}`",
            rec["oracle_status"],
            str(rec["model_status"]),
            digest_cell(rec, "fio2"),
            digest_cell(rec, "pf_ratio"),
            digest_cell(rec, "resp_rate"),
            digest_cell(rec, "spo2"),
        ]
        cells.extend(flag_letter(rec["flags"][level]) for level in LEVELS)
        cells.append(root_cause_tag(rec))
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("## Verification notes")
    lines.append("")
    cohort_map = {cohort["id"]: cohort for cohort in result["cohorts"]}
    rep_summary = cohort_map["replication_accepted_14b"]
    lines.append(
        "- R0 reproduced the stored frozen CC for every accepted report in "
        f"this cohort: {formal_summary['ladder']['R0']['n_pass']}/"
        f"{formal_summary['n']}. The combined 14B accepted cohort reproduced "
        f"{combined_summary['ladder']['R0']['n_pass']}/"
        f"{combined_summary['n']} and the replication cohort "
        f"{rep_summary['ladder']['R0']['n_pass']}/{rep_summary['n']}."
    )
    lines.append(
        "- The visible view was reconstructed from each stored query log; "
        "replayed visible-row counts matched `query.final_visible_rows` for "
        "all audited reports."
    )
    lines.append(
        "- Oracle latest is the strict frozen latest row for display; R1/R4 "
        "accept any row tied at the latest timestamp."
    )
    lines.append(
        "- Absence declarations are recognized only in structured channels "
        "(`uncertainties`, value-less `support`, marked non-numeric `state`, "
        "absence-typed `claims`). Mere omission is not a declaration."
    )
    lines.append(
        "- This digest is an author-verification aid, not a new source of "
        "truth. The JSON is canonical."
    )
    lines.append("")
    return "\n".join(lines)


def build_section8(result: dict, json_sha: str, digest_sha: str,
                   section_info: dict) -> str:
    cohorts = {cohort["id"]: cohort for cohort in result["cohorts"]}
    formal = cohorts["formal_accepted_14b"]
    rep = cohorts["replication_accepted_14b"]
    q8b = cohorts["qwen3_8b_accepted_formal"]
    q32b = cohorts["qwen3_32b_accepted_formal"]
    ds = cohorts["deepseek_r1_8b_accepted_formal"]
    combined_acc = cohorts["combined_accepted_14b"]
    combined_drafts = cohorts["combined_drafts_14b"]
    formal_drafts = cohorts["formal_drafts_14b"]
    rep_drafts = cohorts["replication_drafts_14b"]

    md140 = result["multi_defect"]["combined_accepted_14b"]
    md71 = result["multi_defect"]["formal_accepted_14b"]

    def cohort_cells(summary, level):
        entry = summary["ladder"][level]
        return f"{entry['n_pass']}/{summary['n']}"

    lines = []
    lines.append(SECTION8_MARKER)
    lines.append("")
    lines.append(
        "**Status.** Completed " + result["meta"]["generated_utc"] +
        " as a post-hoc diagnostic. Pure CPU, read-only audit of stored "
        "artifacts; no model calls; no frozen experiment, report, query-log, "
        "or cohort artifact was modified. The running GPU process "
        "`PID 33184` was not touched."
    )
    lines.append("")
    lines.append(
        "**Role in the manuscript.** This post-hoc programmatic "
        "evaluator-relaxation sensitivity audit tests whether the 0% "
        "accepted-model rate reflects overly strict reference thresholds "
        "rather than substantive reporting defects, measuring structured "
        "contract compliance against the closed ledger rather than "
        "clinician-judged narrative quality."
    )
    lines.append("")
    lines.append("### 8.1 Scope and ladder definitions")
    lines.append("")
    lines.append(
        "Gates A-C were held fixed. For accepted reports all A-C gates were "
        "clean. The strict evaluator (`evaluate_query_20261105_02.py`) was "
        "used unchanged for R0. Only the CC reference checks were relaxed:"
    )
    lines.append("")
    lines.append(
        "- **R0:** frozen strict `correct_completion`.\n"
        "- **R1:** numeric tolerance `abs_diff <= 0.01` or `rel_diff <= 0.01`; "
        "timestamp within 60 s of the oracle latest; any visible V_A row with "
        "matching variable, value, and time is accepted, including a different "
        "tied `evidence_id`.\n"
        "- **R2:** R1 plus explicit absence declarations (`missing_data`, "
        "`insufficient_points`, or a structured schema-equivalent absence "
        "entry); query-log licensing is dropped. A numeric state for an "
        "oracle-absent variable, or a false missing declaration for an "
        "oracle-present variable, still fails.\n"
        "- **R3:** R2 plus complete waiver of `state.evidence_ids` matching; "
        "status, latest value+time, and absence conditions remain.\n"
        "- **R4a:** bare present-variable latest-value floor (status, "
        "citations, timestamps ignored; no fabricated numeric state for "
        "oracle-absent variables).\n"
        "- **R4b:** present-variable-only latest-value floor; absent-variable "
        "conditions dropped."
    )
    lines.append("")
    lines.append(
        "For the 179 parsed pre-gating 14B drafts, the ladder is computed "
        "without gate enforcement (the point of the pre-gating cohort). The "
        "gate-enforced sensitivity is also stored in the JSON; because every "
        "gate-clean draft is one of the accepted reports, it equals the "
        "accepted cohort ladder."
    )
    lines.append("")
    lines.append("### 8.2 Ladder results")
    lines.append("")
    lines.append("| Cohort | N | R0 | R1 | R2 | R3 | R4a | R4b |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    cohort_rows = [
        ("Formal, Qwen3-14B, accepted", formal),
        ("Replication, Qwen3-14B, accepted", rep),
        ("Combined, Qwen3-14B, accepted", combined_acc),
        ("Formal, Qwen3-14B, parsed drafts", formal_drafts),
        ("Replication, Qwen3-14B, parsed drafts", rep_drafts),
        ("Combined, Qwen3-14B, parsed drafts", combined_drafts),
        ("Qwen3-8B, formal accepted", q8b),
        ("Qwen3-32B, formal accepted", q32b),
        ("DeepSeek-R1-Distill-Llama-8B, formal accepted", ds),
    ]
    for label, summary in cohort_rows:
        cells = [label, str(summary["n"])]
        cells += [cohort_cells(summary, level) for level in LEVELS]
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    lines.append(
        "**Primary cohort (combined accepted 14B, "
        f"N={combined_acc['n']}) with 95% CIs**"
    )
    lines.append("")
    lines.append("| Level | Pass | 95% CI | Delta |")
    lines.append("|---|---:|---|---:|")
    for level in LEVELS:
        entry = combined_acc["ladder"][level]
        delta = "—" if entry["delta_from_previous"] is None else f"+{entry['delta_from_previous']}"
        lines.append(
            f"| {level} | {entry['n_pass']}/{combined_acc['n']} | "
            f"{entry['ci_95']} | {delta} |"
        )
    lines.append("")
    lines.append("### 8.3 Multi-defect multiplicity")
    lines.append("")
    lines.append(
        "The four core defect dimensions were status error, temporal "
        "staleness/omission, citation mismatch conditional on a correct "
        "latest value/time, and absence accounting error. Distribution of "
        f"simultaneous defects among the {combined_acc['n']} accepted 14B "
        "reports:"
    )
    lines.append("")
    lines.append(
        f"| Defects | Formal (N={formal['n']}) | "
        f"Replication (N={rep['n']}) | Combined (N={combined_acc['n']}) |"
    )
    lines.append("|---:|---:|---:|---:|")
    # Formal/replication distributions are derived from the combined and
    # per-cohort blocks below.
    formal_block = result["multi_defect"]["formal_accepted_14b"]
    rep_block = result["multi_defect"]["replication_accepted_14b"]
    for k in (1, 2, 3, 4):
        lines.append(
            f"| {k} | {formal_block['distribution'][str(k)]} | "
            f"{rep_block['distribution'][str(k)]} | "
            f"{md140['distribution'][str(k)]} |"
        )
    stats = md140["defect_count_stats"]
    lines.append(
        f"| **Median (IQR)** | {formal_block['defect_count_stats']['median']:.1f} "
        f"({formal_block['defect_count_stats']['q1']:.1f}-"
        f"{formal_block['defect_count_stats']['q3']:.1f}) | "
        f"{rep_block['defect_count_stats']['median']:.1f} "
        f"({rep_block['defect_count_stats']['q1']:.1f}-"
        f"{rep_block['defect_count_stats']['q3']:.1f}) | "
        f"{stats['median']:.1f} ({stats['q1']:.1f}-{stats['q3']:.1f}) |"
    )
    lines.append("")
    lines.append(
        "Marginal counts in the combined accepted set: status "
        f"{md140['marginals']['status']}/{combined_acc['n']}, temporal "
        f"{md140['marginals']['temporal']}/{combined_acc['n']}, citation "
        f"{md140['marginals']['citation']}/{combined_acc['n']}, absence "
        f"{md140['marginals']['absence']}/{combined_acc['n']}. Citation "
        f"mismatch is {md140['marginals']['citation']}: whenever the latest "
        "value/time is correct, the state citation is also correct. Reports "
        f"with three simultaneous defects: "
        f"{md140['distribution']['3']}; with four: "
        f"{md140['distribution']['4']}."
    )
    lines.append("")
    lines.append(
        "The multiplicity is structured by case stratum rather than spread "
        "uniformly across reports:"
    )
    lines.append("")
    lines.append("| Stratum | N | 1 defect | 2 defects | 3 | 4 | Profiles |")
    lines.append("|---|---:|---:|---:|---:|---:|---|")
    stratum_labels = {
        "all_required_present": "All four required present",
        "any_required_absent": "Any required absent",
    }
    for key, label in stratum_labels.items():
        stratum = md140["strata"][key]
        d = stratum["defect_distribution"]
        profiles = "; ".join(
            f"{name} {count}"
            for name, count in stratum["defect_combinations"].items()
        )
        lines.append(
            f"| {label} | {stratum['n']} | {d['1']} | {d['2']} | "
            f"{d['3']} | {d['4']} | {profiles} |"
        )
    lines.append("")
    lines.append("### 8.4 Bare-floor failure decomposition")
    lines.append("")
    lines.append(
        "Among reports failing R4b, the table separates a stale earlier value "
        "that was visible in V_A while a newer V_A row existed, from omission "
        "of an oracle-present required variable, from a retrieval gap (the "
        "report used the latest visible row but the oracle had a newer row). "
        "Categories can overlap."
    )
    lines.append("")
    lines.append("| Set | R4b pass | Stale visible | Omitted present | Both | Retrieval gap | Other wrong value |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for label, summary in (("Formal accepted", formal),
                           ("Replication accepted", rep),
                           ("Combined accepted", combined_acc)):
        r = summary["r4b"]
        lines.append(
            f"| {label} | {r['n_pass']}/{summary['n']} | "
            f"{r['reports_with_stale_visible_value']} | "
            f"{r['reports_with_omitted_present_variable']} | "
            f"{r['reports_with_both_stale_and_omitted']} | "
            f"{r['reports_with_visible_latest_retrieval_gap']} | "
            f"{r['reports_with_other_incorrect_value']} |"
        )
    lines.append("")
    r4b_acc = combined_acc["r4b"]
    all_failures_omitted = (
        r4b_acc["reports_with_omitted_present_variable"] == r4b_acc["n_fail"]
    )
    lines.append(
        "In the combined accepted set, "
        + (
            f"all {r4b_acc['n_fail']} R4b failures omitted at least one "
            "present variable; "
            if all_failures_omitted else
            f"{r4b_acc['reports_with_omitted_present_variable']} of "
            f"{r4b_acc['n_fail']} R4b failures omitted at least one present "
            "variable; "
        )
        + f"{r4b_acc['reports_with_both_stale_and_omitted']} of them also "
        "reported a stale visible value for another present variable. "
        "No failure was a stale-only, wrong-value-only, or "
        "retrieval-gap-only case. The physiological reporting failure is "
        "therefore omission/staleness, not arithmetic fabrication."
    )
    lines.append("")
    lines.append("### 8.5 Interpretation")
    lines.append("")
    r0 = combined_acc["ladder"]["R0"]
    r1 = combined_acc["ladder"]["R1"]
    r2 = combined_acc["ladder"]["R2"]
    r3 = combined_acc["ladder"]["R3"]
    r4a = combined_acc["ladder"]["R4a"]
    r4b = combined_acc["ladder"]["R4b"]
    strata_present = md140["strata"]["all_required_present"]
    strata_absent = md140["strata"]["any_required_absent"]
    present_profiles = strata_present["defect_combinations"]
    absent_profiles = strata_absent["defect_combinations"]
    n_acc = combined_acc["n"]
    formal_r0 = formal["ladder"]["R0"]["n_pass"]
    rep_r0 = rep["ladder"]["R0"]["n_pass"]
    lines.append(
        f"At R0, **{r0['n_pass']}/{n_acc}** accepted Qwen3-14B reports pass "
        f"strict CC (Formal {formal_r0}/{formal['n']}; Replication "
        f"{rep_r0}/{rep['n']}). R1 remains **{r1['n_pass']}/{n_acc}** "
        f"(delta +{r1['n_pass'] - r0['n_pass']}); R2 remains "
        f"**{r2['n_pass']}/{n_acc}** (delta +{r2['n_pass'] - r1['n_pass']}); "
        f"R3 remains **{r3['n_pass']}/{n_acc}** "
        f"(delta +{r3['n_pass'] - r2['n_pass']}). "
        f"The first gain is at R4a: **{r4a['n_pass']}/{n_acc}** (delta "
        f"+{r4a['n_pass'] - r3['n_pass']}); R4b is identical "
        f"**{r4b['n_pass']}/{n_acc}** (delta +{r4b['n_pass'] - r4a['n_pass']})."
    )
    lines.append(
        "Numeric value/time/tied-ID tolerance (R1), explicit absence "
        "vocabulary (R2), and citation-ID waiver (R3) each rescue no accepted "
        "report. The first rescue requires dropping the status requirement and "
        "the absence declaration requirement (R4a). R4b adds nothing: no "
        "accepted report has a fabricated numeric state for an oracle-absent "
        "variable, so R4a and R4b coincide in this cohort."
    )
    lines.append(
        "The accepted reports contain zero recognized explicit absence "
        "declarations. The absence failure is therefore omission of an absence "
        "statement, not the evaluator's `missing_data` vocabulary or query-log "
        "licensing."
    )
    lines.append(
        f"Citation mismatch is {md140['marginals']['citation']}/{n_acc}: whenever "
        "the latest value/time is correct, the state citation is also correct. "
        "Citation is not an independent failure dimension in this cohort."
    )
    lines.append(
        f"Defect multiplicity is {md140['distribution']['1']} single-defect, "
        f"{md140['distribution']['2']} two-defect, and "
        f"{md140['distribution']['3'] + md140['distribution']['4']} "
        f"three/four-defect reports (median {stats['median']:.1f}, IQR "
        f"{stats['q1']:.1f}-{stats['q3']:.1f}). The multiplicity is "
        "stratum-specific rather than uniformly compound. Among the "
        f"{strata_present['n']} cases with all four required variables present, "
        f"{strata_present['marginals']['status']} have a status error; "
        f"{present_profiles.get('status+temporal', 0)} carry `status+temporal` "
        f"and {present_profiles.get('status', 0)} carry `status` only. Among "
        f"the {strata_absent['n']} cases with at least one genuinely absent "
        f"required variable, {absent_profiles.get('absence', 0)} carry "
        f"`absence` only, {absent_profiles.get('status+absence', 0)} carry "
        f"`status+absence`, and {absent_profiles.get('temporal+absence', 0)} "
        "carry `temporal+absence`."
    )
    lines.append(
        f"Even the bare present-latest-value floor leaves "
        f"**{n_acc - r4b['n_pass']}/{n_acc}** reports failing at R4b. "
        + (
            "Every R4b failure omits at least one present required "
            "variable; "
            if all_failures_omitted else
            f"{r4b_acc['reports_with_omitted_present_variable']} of "
            f"{r4b_acc['n_fail']} R4b failures omit at least one present "
            "required variable; "
        )
        + f"{r4b_acc['reports_with_both_stale_and_omitted']} also report a "
        "stale earlier visible value. The pattern is a "
        "stratum-specific combination of status miscalibration, temporal "
        "omission, and absence-accounting omission, not numeric-formatting "
        "noise. It is not, however, a uniform three- or four-defect compound."
    )
    if md140["zero_defect_case_ids"]:
        lines.append(
            "Warning: at least one accepted report has zero classified defects; "
            "see the JSON for the exact case IDs. This would be inconsistent "
            "with the frozen CC=0 and should be inspected before manuscript "
            "use."
        )
    lines.append("")
    lines.append(
        "These results do **not** show that the evaluator is the cause of the "
        "model failures. They quantify how far the frozen evaluator's strict "
        "reference contract can be relaxed while the stored reports still "
        "fail, and they localize the failure to substantive status, temporal, "
        "and absence-accounting content, measuring structured contract "
        "compliance against the closed ledger rather than clinician-judged "
        "narrative quality."
    )
    lines.append("")
    lines.append("### 8.6 Machine checks")
    lines.append("")
    checks = result["checks"]
    check_rows = [
        (f"R0 reproduces {formal_r0}/{formal['n']} Formal accepted",
         checks["r0_formal_zero"]),
        (f"R0 reproduces {rep_r0}/{rep['n']} Replication accepted",
         checks["r0_replication_zero"]),
        ("R0 == 0 on every Qwen3 accepted arm", checks["r0_zero_qwen3_accepted"]),
        ("Stored frozen CC matches recomputed R0", checks["stored_cc_matches"]),
        ("Ladder monotone per report", checks["monotone_per_report"]),
        ("Ladder monotone per cohort", checks["monotone_per_cohort"]),
        ("Query-log replay matches stored visible-row counts", checks["replay_matches"]),
        ("Oracle status matches stored programmatic status", checks["oracle_status_matches"]),
        ("No oracle stop cases in audited cohorts", checks["no_oracle_stop"]),
        ("Every accepted 14B report has >=1 classified defect", checks["accepted_no_zero_defects"]),
        ("Every combined R4b failure omits at least one present variable",
         checks["r4b_failures_all_omitted"]),
        ("No fabricated numeric state for any oracle-absent variable",
         checks["no_fabricated_absent_numeric"]),
        ("No torch import / CPU-only path", checks["no_torch"]),
    ]
    lines.append("| Check | Result |")
    lines.append("|---|---|")
    for label, passed in check_rows:
        lines.append(f"| {label} | {'PASS' if passed else 'FAIL'} |")
    lines.append("")
    lines.append("### 8.7 Artifacts")
    lines.append("")
    lines.append("| Artifact | SHA-256 |")
    lines.append("|---|---|")
    lines.append(f"| `outputs/jbi_posthoc/evaluator_relaxation_audit.json` | `{json_sha}` |")
    lines.append(f"| `outputs/jbi_posthoc/AUTHOR_71_CASE_VERIFICATION_DIGEST.md` | `{digest_sha}` |")
    for name, digest in result["inputs_sha256"].items():
        lines.append(f"| `{name}` | `{digest}` |")
    lines.append("")
    if section_info.get("mode") == "append":
        placement = (
            "the pre-existing summary was preserved unchanged and Section 8 "
            "was appended at EOF"
        )
    else:
        placement = (
            "sections 1-7 of the pre-existing summary were preserved and the "
            "prior Section 8 was replaced in place"
        )
    prefix_value = section_info.get("prefix_preserved")
    prefix_text = (str(prefix_value).lower()
                   if isinstance(prefix_value, bool) else str(prefix_value))
    lines.append(
        f"Section 8 was written with mode `{section_info.get('mode')}`; "
        f"{placement} (prefix check: `{prefix_text}`)."
    )
    lines.append("")
    lines.append("### 8.8 Summary text")
    lines.append("")
    lines.append(
        "> To test whether the 0% accepted-model rate reflects thresholds "
        "that are too strict rather than substantive reporting errors, we "
        "performed a post-hoc evaluator-relaxation sensitivity audit on the "
        "frozen reports. We "
        "replayed each stored query log to reconstruct the visible view and "
        "held Gates A-C fixed. At the strict frozen endpoint, "
        f"{formal_r0}/{formal['n']} Formal and {rep_r0}/{rep['n']} "
        "Replication accepted Qwen3-14B reports passed. Relaxing numeric "
        "precision, timestamp matching, evidence-ID citation, and "
        "absence-declaration vocabulary (R1-R3) left the combined pass count at "
        f"{r3['n_pass']}/{n_acc}. The first gain occurred at R4a "
        f"({r4a['n_pass']}/{n_acc}), which ignores status and absence "
        "declarations while still requiring every present-variable latest "
        f"value; R4b was identical ({r4b['n_pass']}/{n_acc}). Defect "
        "multiplicity was "
        f"{md140['distribution']['1']} single-defect, "
        f"{md140['distribution']['2']} two-defect, and "
        f"{md140['distribution']['3'] + md140['distribution']['4']} "
        f"three/four-defect reports (median {stats['median']:.1f}, IQR "
        f"{stats['q1']:.1f}-{stats['q3']:.1f}). The two-defect mode was "
        "stratum-specific: among "
        f"{strata_present['n']} all-present cases, "
        f"{present_profiles.get('status+temporal', 0)} combined status error "
        "with temporal staleness/omission; among "
        f"{strata_absent['n']} cases with an absent required variable, "
        f"{absent_profiles.get('absence', 0)} had absence accounting as the "
        "sole defect. Citation mismatch was "
        f"{md140['marginals']['citation']}. The failures are substantive "
        "status, temporal, and absence-accounting failures rather than numeric "
        "formatting technicalities, but they are concentrated in two "
        "stratum-specific profiles rather than uniformly compound. "
        "Evaluation in CLEAR-EHR therefore measures structured contract "
        "compliance against the closed ledger rather than clinician-judged "
        "narrative quality."
    )
    lines.append("")
    lines.append("### 8.9 Reproduction")
    lines.append("")
    lines.append("```bash")
    lines.append("cd /root/resp_evidence_agent_20261103_01")
    lines.append("nice -n 19 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \\")
    lines.append("  MKL_NUM_THREADS=1 python3 scripts/jbi_posthoc/run_evaluator_relaxation_audit.py")
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Summary-file append/replace
# ---------------------------------------------------------------------------
def update_summary(path: Path, section_text: str) -> dict:
    old_text = path.read_text(encoding="utf-8")
    marker = SECTION8_MARKER
    if marker in old_text:
        start = old_text.index(marker)
        next_heading = old_text.find("\n## ", start + len(marker))
        end = len(old_text) if next_heading == -1 else next_heading + 1
        new_text = old_text[:start].rstrip() + "\n\n" + section_text.strip() + "\n"
        if end < len(old_text):
            new_text += "\n" + old_text[end:].lstrip("\n")
        mode = "replace_existing_section8"
    else:
        new_text = old_text.rstrip() + "\n\n" + section_text.strip() + "\n"
        mode = "append"

    if mode == "append":
        prefix_preserved = new_text.startswith(old_text.rstrip())
        if not prefix_preserved:
            raise RuntimeError(
                "append safety check failed: existing bytes changed")
    else:
        prefix = old_text[:start].rstrip()
        prefix_preserved = new_text.startswith(prefix)
        if not prefix_preserved:
            raise RuntimeError(
                "replace safety check failed: bytes before Section 8 changed")

    fd, tmp_name = tempfile.mkstemp(prefix=".JBI_SUPPLEMENT_SUMMARY.",
                                    suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(new_text)
        os.chmod(tmp_name, 0o600)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)

    return {
        "mode": mode,
        "prefix_preserved": prefix_preserved,
        "sha256_before": hashlib.sha256(old_text.encode("utf-8")).hexdigest(),
        "sha256_after": hashlib.sha256(new_text.encode("utf-8")).hexdigest(),
        "bytes_before": len(old_text.encode("utf-8")),
        "bytes_after": len(new_text.encode("utf-8")),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json-out", type=Path, default=JSON_OUT)
    parser.add_argument("--digest-out", type=Path, default=DIGEST_OUT)
    parser.add_argument("--summary-out", type=Path, default=SUMMARY_OUT)
    args = parser.parse_args()

    if "torch" in sys.modules:
        raise RuntimeError("torch was imported; this audit must stay CPU-only")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    formal_cases = load_cases(FORMAL_CASES)
    rep_cases = load_cases(REP_CASES)

    input_paths = {
        "evaluate_query_20261105_02.py": EVALUATOR,
        "query_env_20261105_02.py": QUERY_ENV,
        "build_heldout_cases_20261105.py": HELDOUT_BUILDER,
        "raw_reanalysis_20261112_01.py": RAW_REANALYSIS,
        "query_formal_run_v1_20261105_01/reports.jsonl": FORMAL_REPORTS,
        "query_replication_run_v1_20261107_01/reports.jsonl": REP_REPORTS,
        "query_qwen3_8b_crossfamily_full_v1_20261111_01/reports.jsonl": Q8B_REPORTS,
        "query_32b_exploratory_run_v2_20261109_01/reports.jsonl": Q32B_REPORTS,
        "query_deepseek_crossfamily_full_v1_20261111_01/reports.jsonl": DS_REPORTS,
    }
    input_hashes = {name: sha256_file(path)
                    for name, path in input_paths.items()}
    formal_cases_sha, formal_case_n = sha256_tree(FORMAL_CASES)
    rep_cases_sha, rep_case_n = sha256_tree(REP_CASES)
    input_hashes["formal_cases_tree_sha256"] = formal_cases_sha
    input_hashes["replication_cases_tree_sha256"] = rep_cases_sha
    input_hashes["script_sha256"] = sha256_file(Path(__file__))

    specs = [
        {
            "id": "formal_accepted_14b",
            "label": "Formal / Qwen3-14B / gate-accepted model reports",
            "source": "runs/query_formal_run_v1_20261105_01/reports.jsonl",
            "arm": "Q_agent",
            "selection": "accepted",
            "cases": "query_formal_v1_20261105_02",
            "gate_policy": "accepted; A/B/C asserted clean",
            "expected_n": 71,
            "reports": FORMAL_REPORTS,
            "cases_map": formal_cases,
            "cases_label": "formal",
        },
        {
            "id": "replication_accepted_14b",
            "label": "Replication / Qwen3-14B / gate-accepted model reports",
            "source": "runs/query_replication_run_v1_20261107_01/reports.jsonl",
            "arm": "Q_agent",
            "selection": "accepted",
            "cases": "query_replication_v1_20261107_01",
            "gate_policy": "accepted; A/B/C asserted clean",
            "expected_n": 69,
            "reports": REP_REPORTS,
            "cases_map": rep_cases,
            "cases_label": "replication",
        },
        {
            "id": "formal_drafts_14b",
            "label": "Formal / Qwen3-14B / parsed drafts before gating",
            "source": "runs/query_formal_run_v1_20261105_01/reports.jsonl",
            "arm": "Q_agent",
            "selection": "drafts",
            "cases": "query_formal_v1_20261105_02",
            "gate_policy": "not enforced (pre-gating); gate-enforced sensitivity stored",
            "expected_n": 90,
            "reports": FORMAL_REPORTS,
            "cases_map": formal_cases,
            "cases_label": "formal",
        },
        {
            "id": "replication_drafts_14b",
            "label": "Replication / Qwen3-14B / parsed drafts before gating",
            "source": "runs/query_replication_run_v1_20261107_01/reports.jsonl",
            "arm": "Q_agent",
            "selection": "drafts",
            "cases": "query_replication_v1_20261107_01",
            "gate_policy": "not enforced (pre-gating); gate-enforced sensitivity stored",
            "expected_n": 89,
            "reports": REP_REPORTS,
            "cases_map": rep_cases,
            "cases_label": "replication",
        },
        {
            "id": "qwen3_8b_accepted_formal",
            "label": "Qwen3-8B / formal / gate-accepted model reports",
            "source": "runs/query_qwen3_8b_crossfamily_full_v1_20261111_01/reports.jsonl",
            "arm": "Q_agent_Q8B",
            "selection": "accepted",
            "cases": "query_formal_v1_20261105_02",
            "gate_policy": "accepted; A/B/C asserted clean",
            "expected_n": 75,
            "reports": Q8B_REPORTS,
            "cases_map": formal_cases,
            "cases_label": "formal",
        },
        {
            "id": "qwen3_32b_accepted_formal",
            "label": "Qwen3-32B / formal / gate-accepted model reports",
            "source": "runs/query_32b_exploratory_run_v2_20261109_01/reports.jsonl",
            "arm": "Q_agent_32B",
            "selection": "accepted",
            "cases": "query_formal_v1_20261105_02",
            "gate_policy": "accepted; A/B/C asserted clean",
            "expected_n": 48,
            "reports": Q32B_REPORTS,
            "cases_map": formal_cases,
            "cases_label": "formal",
        },
        {
            "id": "deepseek_r1_8b_accepted_formal",
            "label": "DeepSeek-R1-Distill-Llama-8B / formal / gate-accepted model reports",
            "source": "runs/query_deepseek_crossfamily_full_v1_20261111_01/reports.jsonl",
            "arm": "Q_agent_DS8B",
            "selection": "accepted",
            "cases": "query_formal_v1_20261105_02",
            "gate_policy": "accepted; A/B/C asserted clean",
            "expected_n": 2,
            "reports": DS_REPORTS,
            "cases_map": formal_cases,
            "cases_label": "formal",
        },
    ]

    records_by_id: dict[str, list[dict]] = {}
    cohorts = []
    for spec in specs:
        rows = [row for row in load_jsonl(spec["reports"])
                if row.get("arm") == spec["arm"]]
        if spec["selection"] == "accepted":
            rows = [row for row in rows if row.get("final_source") == "model"]
        else:
            rows = [row for row in rows if isinstance(row.get("model_obj"), dict)]
        if len(rows) != spec["expected_n"]:
            raise RuntimeError(
                f"{spec['id']}: expected {spec['expected_n']} rows, got {len(rows)}"
            )
        records = []
        for row in rows:
            case = spec["cases_map"].get(row["case_id"])
            if case is None:
                raise RuntimeError(f"{spec['id']}: missing case {row['case_id']}")
            records.append(analyze_report(spec, row, case, spec["cases_label"]))
        records_by_id[spec["id"]] = records
        summary = summarize_records(spec, records)
        cohorts.append(summary)

    # Derived combined cohorts.
    combined_specs = [
        {
            "id": "combined_accepted_14b",
            "label": "Combined Formal+Replication / Qwen3-14B / gate-accepted",
            "arm": "Q_agent",
            "source": "formal+replication accepted",
            "cases": "formal+replication",
            "selection": "accepted",
            "gate_policy": "accepted; A/B/C clean",
            "records": (records_by_id["formal_accepted_14b"]
                        + records_by_id["replication_accepted_14b"]),
            "derived_from": ["formal_accepted_14b",
                             "replication_accepted_14b"],
        },
        {
            "id": "combined_drafts_14b",
            "label": "Combined Formal+Replication / Qwen3-14B / parsed drafts",
            "arm": "Q_agent",
            "source": "formal+replication drafts",
            "cases": "formal+replication",
            "selection": "drafts",
            "gate_policy": "not enforced (pre-gating)",
            "records": (records_by_id["formal_drafts_14b"]
                        + records_by_id["replication_drafts_14b"]),
            "derived_from": ["formal_drafts_14b",
                             "replication_drafts_14b"],
        },
    ]
    for spec in combined_specs:
        records_by_id[spec["id"]] = spec["records"]
        summary = summarize_records(spec, spec["records"])
        summary["derived_from"] = spec["derived_from"]
        cohorts.append(summary)

    # Attach cutoff to records for digest rendering (not serialized).
    for records in records_by_id.values():
        for rec in records:
            source_case = None
            # cutoff lookup is cheap and safe; cases are already in memory
            if rec["cases_label"] == "formal":
                source_case = formal_cases.get(rec["case_id"])
            else:
                source_case = rep_cases.get(rec["case_id"])
            rec["_cutoff"] = (source_case or {}).get("cutoff")

    by_id = {cohort["id"]: cohort for cohort in cohorts}

    formal_records = records_by_id["formal_accepted_14b"]
    formal_md = multi_defect_block(formal_records, "Formal accepted Qwen3-14B")
    rep_md = multi_defect_block(records_by_id["replication_accepted_14b"],
                                "Replication accepted Qwen3-14B")
    combined_md = multi_defect_block(records_by_id["combined_accepted_14b"],
                                     "Combined accepted Qwen3-14B")
    exploratory_records = (records_by_id["qwen3_8b_accepted_formal"]
                           + records_by_id["qwen3_32b_accepted_formal"]
                           + records_by_id["deepseek_r1_8b_accepted_formal"])
    exploratory_md = multi_defect_block(exploratory_records,
                                        "Exploratory accepted (8B/32B/DS)")

    multi_defect = {
        "formal_accepted_14b": formal_md,
        "replication_accepted_14b": rep_md,
        "combined_accepted_14b": combined_md,
        "exploratory_accepted_formal": exploratory_md,
        "defect_definitions": {
            "status": "verification_status != oracle status",
            "temporal": "any oracle-present required variable omitted from state "
                        "or failing the R1 latest value+time check",
            "citation": "for a present variable whose latest value/time passes R1, "
                        "state.evidence_ids contain no visible V_A row with the "
                        "same variable and an R1-matching value+time; variables "
                        "already counted as temporal are not double-counted",
            "absence": "any strict undeclared or unjustified absent variable, any "
                       "false missing declaration for a present variable, or any "
                       "fabricated numeric state for an absent variable",
        },
    }

    # Checks.
    accepted_qwen3_ids = [
        "formal_accepted_14b",
        "replication_accepted_14b",
        "qwen3_8b_accepted_formal",
        "qwen3_32b_accepted_formal",
    ]
    r0_zero_qwen3 = all(
        by_id[cohort_id]["ladder"]["R0"]["n_pass"] == 0
        for cohort_id in accepted_qwen3_ids
    )

    monotone_per_report = all(
        all(not rec["flags"][LEVELS[i]] or rec["flags"][LEVELS[i + 1]]
            for i in range(len(LEVELS) - 1))
        for records in records_by_id.values()
        for rec in records
    )
    monotone_per_cohort = all(
        all(cohort["ladder"][LEVELS[i]]["n_pass"]
            <= cohort["ladder"][LEVELS[i + 1]]["n_pass"]
            for i in range(len(LEVELS) - 1))
        for cohort in cohorts
    )

    stored_cc_mismatches = [
        rec["case_id"] for records in records_by_id.values()
        for rec in records
        if rec["stored_correct_completion"] is not None
        and rec["stored_correct_completion"] != rec["recomputed_correct_completion"]
    ]

    replay_mismatches = []
    oracle_status_mismatches = []
    for spec in specs:
        # analyze_report already raises on these; kept as explicit counters.
        for rec in records_by_id[spec["id"]]:
            if rec["oracle_status"] not in {"answer", "partial_answer"}:
                oracle_status_mismatches.append(rec["case_id"])

    no_oracle_stop = all(
        rec["oracle_status"] != "stop"
        for records in records_by_id.values() for rec in records
    )

    accepted_no_zero_defects = all(
        rec["defect_count"] >= 1
        for rec in records_by_id["combined_accepted_14b"]
    )

    # Gate-enforced drafts must equal the accepted cohort ladder.
    gate_enforced_equal = {}
    for draft_id, accepted_id in (
            ("formal_drafts_14b", "formal_accepted_14b"),
            ("replication_drafts_14b", "replication_accepted_14b")):
        draft_ladder = by_id[draft_id]["ladder_gate_enforced"]
        accepted_ladder = by_id[accepted_id]["ladder"]
        gate_enforced_equal[draft_id] = all(
            draft_ladder[level]["n_pass"] == accepted_ladder[level]["n_pass"]
            for level in LEVELS
        )

    r4b_acc = by_id["combined_accepted_14b"]["r4b"]
    r4b_failures_all_omitted = (
        r4b_acc["reports_with_omitted_present_variable"] == r4b_acc["n_fail"]
    )
    no_fabricated_absent_numeric = not any(
        detail.get("fabricated")
        for rec in records_by_id["combined_accepted_14b"]
        for detail in rec["var_detail"].values()
    )

    formal_r0 = by_id["formal_accepted_14b"]["ladder"]["R0"]["n_pass"]
    rep_r0 = by_id["replication_accepted_14b"]["ladder"]["R0"]["n_pass"]
    checks = {
        "denominators_match": (
            by_id["formal_accepted_14b"]["n"] == 71
            and by_id["replication_accepted_14b"]["n"] == 69
            and by_id["formal_drafts_14b"]["n"] == 90
            and by_id["replication_drafts_14b"]["n"] == 89
            and by_id["qwen3_8b_accepted_formal"]["n"] == 75
            and by_id["qwen3_32b_accepted_formal"]["n"] == 48
            and by_id["deepseek_r1_8b_accepted_formal"]["n"] == 2
            and by_id["combined_accepted_14b"]["n"] == 140
            and by_id["combined_drafts_14b"]["n"] == 179
        ),
        "r0_formal_zero": formal_r0 == 0,
        "r0_replication_zero": rep_r0 == 0,
        "r0_zero_qwen3_accepted": bool(r0_zero_qwen3),
        "stored_cc_matches": not stored_cc_mismatches,
        "monotone_per_report": bool(monotone_per_report),
        "monotone_per_cohort": bool(monotone_per_cohort),
        "replay_matches": not replay_mismatches,
        "oracle_status_matches": not oracle_status_mismatches,
        "no_oracle_stop": bool(no_oracle_stop),
        "accepted_no_zero_defects": bool(accepted_no_zero_defects),
        "r4b_failures_all_omitted": bool(r4b_failures_all_omitted),
        "no_fabricated_absent_numeric": bool(no_fabricated_absent_numeric),
        "gate_enforced_equals_accepted": gate_enforced_equal,
        "no_torch": "torch" not in sys.modules,
        "gpu_process_note": "PID 33184 was not inspected, signalled, paused, or otherwise touched by this script",
    }
    critical_keys = [
        "denominators_match",
        "r0_formal_zero",
        "r0_replication_zero",
        "r0_zero_qwen3_accepted",
        "stored_cc_matches",
        "monotone_per_report",
        "monotone_per_cohort",
        "replay_matches",
        "oracle_status_matches",
        "no_oracle_stop",
        "accepted_no_zero_defects",
        "r4b_failures_all_omitted",
        "no_fabricated_absent_numeric",
        "no_torch",
    ]
    checks["all_passed"] = all(checks[key] for key in critical_keys)
    checks["stored_cc_mismatches"] = stored_cc_mismatches
    checks["replay_mismatches"] = replay_mismatches
    checks["oracle_status_mismatches"] = oracle_status_mismatches

    # Report-level records for the JSON (without the private _cutoff field).
    # Only the seven base cohorts are serialized; derived combined cohorts
    # reference the same record objects and would otherwise duplicate rows.
    serializable_records = []
    for spec in specs:
        for rec in records_by_id[spec["id"]]:
            item = {key: value for key, value in rec.items()
                    if not key.startswith("_")}
            serializable_records.append(item)

    result = {
        "meta": {
            "generated_utc": generated,
            "mode": "post-hoc diagnostic",
            "cpu_only": True,
            "read_only_frozen_inputs": True,
            "model_calls": 0,
            "no_torch_import": "torch" not in sys.modules,
            "nice_value": os.nice(0),
            "script": str(Path(__file__)),
            "python": sys.version.split()[0],
            "section8_marker": SECTION8_MARKER,
        },
        "inputs_sha256": input_hashes,
        "input_counts": {
            "formal_cases": formal_case_n,
            "replication_cases": rep_case_n,
        },
        "parameters": {
            "required_variables": list(REQUIRED_VARS),
            "numeric_tolerance": {
                "absolute": TOL_ABS,
                "relative": TOL_REL,
                "rule": "abs(a-b) <= 0.01 or abs(a-b)/abs(oracle) <= 0.01",
            },
            "timestamp_tolerance_seconds": TOL_SECONDS,
            "tie_rule": "all rows at the maximum oracle timestamp are treated as "
                        "latest; a citation must support the same tied value as the "
                        "reported state",
            "absence_declaration_rule": {
                "reasons": sorted(ABSENCE_REASONS),
                "channels": [
                    "uncertainties[reason] with variable attribution",
                    "value-less support[trend/reason]",
                    "non-numeric state with absence marker",
                    "absence-typed claims",
                ],
                "sparse_exclusion": "insufficient_points items about repeated "
                                    "points/sparse trends do not count as absence",
                "licensing": "query-log licensing dropped at R2",
                "failure_conditions": [
                    "oracle-absent variable has numeric state",
                    "oracle-present variable is declared missing",
                ],
            },
            "gate_policy": "Gates A-C fixed; accepted cohorts asserted clean; "
                           "pre-gating drafts evaluated without gate enforcement, "
                           "with gate-enforced sensitivity also stored",
            "ci_method": "Wilson 95%; exact Clopper-Pearson upper bound when k=0 "
                         "(1 - 0.025^(1/n))",
        },
        "cohorts": cohorts,
        "multi_defect": multi_defect,
        "checks": checks,
        "report_level": serializable_records,
    }

    # Build and write digest.
    digest_text = build_digest(
        result,
        formal_records,
        by_id["formal_accepted_14b"],
        by_id["combined_accepted_14b"],
        combined_md,
        formal_md,
    )
    digest_tmp_fd, digest_tmp = tempfile.mkstemp(
        prefix=".AUTHOR_71_CASE_VERIFICATION_DIGEST.", suffix=".tmp",
        dir=str(args.digest_out.parent))
    with os.fdopen(digest_tmp_fd, "w", encoding="utf-8") as fh:
        fh.write(digest_text)
    os.chmod(digest_tmp, 0o600)
    os.replace(digest_tmp, args.digest_out)
    digest_sha = sha256_file(args.digest_out)
    result["outputs"] = {
        "digest_path": str(args.digest_out),
        "digest_sha256": digest_sha,
        "digest_bytes": len(digest_text.encode("utf-8")),
    }

    # Write JSON with a placeholder section8 plan; after hashing, append
    # Section 8 using the actual JSON hash.
    result["section8"] = {
        "marker": SECTION8_MARKER,
        "summary_path": str(args.summary_out),
        "planned": bool(checks["all_passed"]),
    }
    json_tmp_fd, json_tmp = tempfile.mkstemp(
        prefix=".evaluator_relaxation_audit.", suffix=".tmp",
        dir=str(args.json_out.parent))
    with os.fdopen(json_tmp_fd, "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    os.chmod(json_tmp, 0o600)
    os.replace(json_tmp, args.json_out)
    json_sha = sha256_file(args.json_out)

    # Append/replace Section 8 only when all critical checks pass.
    section_info = {}
    if checks["all_passed"]:
        section_text = build_section8(result, json_sha, digest_sha, {
            "mode": "__SECTION8_MODE__",
            "prefix_preserved": "__SECTION8_PREFIX__",
        })
        section_info = update_summary(args.summary_out, section_text)
        # Replace the mode/prefix placeholders with the actual outcome.
        old_text = args.summary_out.read_text(encoding="utf-8")
        if ("__SECTION8_MODE__" not in old_text
                or "__SECTION8_PREFIX__" not in old_text):
            raise RuntimeError(
                "Section 8 mode placeholders were not found after writing")
        fixed_text = old_text.replace(
            "__SECTION8_MODE__", section_info["mode"]).replace(
            "__SECTION8_PREFIX__",
            str(section_info["prefix_preserved"]).lower())
        if fixed_text != old_text:
            fd, tmp_name = tempfile.mkstemp(
                prefix=".JBI_SUPPLEMENT_SUMMARY.", suffix=".tmp",
                dir=str(args.summary_out.parent))
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(fixed_text)
            os.chmod(tmp_name, 0o600)
            os.replace(tmp_name, args.summary_out)
        section_info["sha256_after"] = sha256_file(args.summary_out)
    else:
        section_info = {
            "mode": "skipped",
            "prefix_preserved": True,
            "reason": "critical checks failed",
        }

    # Terminal summary.
    print("")
    print("=" * 104)
    print("CLEAR-EHR post-hoc evaluator relaxation audit "
          "(CPU-only, read-only, post-hoc diagnostic)")
    print("Generated:", generated)
    combined_cohort = by_id["combined_accepted_14b"]
    print("Strict R0 reproduced: "
          f"Formal {formal_r0}/{by_id['formal_accepted_14b']['n']}, "
          f"Replication {rep_r0}/{by_id['replication_accepted_14b']['n']}; "
          f"combined accepted {combined_cohort['ladder']['R0']['n_pass']}/"
          f"{combined_cohort['n']}")
    print("=" * 104)
    print("")
    headers = ["cohort", "N"] + list(LEVELS)
    rows = []
    for cohort in cohorts:
        row = [cohort["id"], str(cohort["n"])]
        row += [f"{cohort['ladder'][level]['n_pass']}/{cohort['n']}"
                for level in LEVELS]
        rows.append(row)
    print(fmt_table(headers, rows))
    print("")
    print("Primary cohort (combined accepted Qwen3-14B, "
          f"N={combined_cohort['n']}), 95% CIs:")
    ci_rows = []
    for level in LEVELS:
        entry = combined_cohort["ladder"][level]
        ci_rows.append([
            level,
            f"{entry['n_pass']}/{combined_cohort['n']}",
            entry["ci_95"],
            "—" if entry["delta_from_previous"] is None
            else f"+{entry['delta_from_previous']}",
        ])
    print(fmt_table(["level", "pass", "95% CI", "delta"], ci_rows))
    print("")
    print(f"Multi-defect distribution (N={combined_cohort['n']} accepted 14B):")
    dist = combined_md["distribution"]
    stats = combined_md["defect_count_stats"]
    print(f"  1 defect: {dist['1']}   2 defects: {dist['2']}   "
          f"3 defects: {dist['3']}   4 defects: {dist['4']}")
    print(f"  median {stats['median']:.1f}, IQR {stats['q1']:.1f}-"
          f"{stats['q3']:.1f}, mean {combined_md['mean_defects']:.2f}")
    print("")
    print(f"R4b bare-floor decomposition (N={combined_cohort['n']}):")
    r4b = combined_cohort["r4b"]
    print(f"  pass {r4b['n_pass']}/{combined_cohort['n']}; stale visible "
          f"{r4b['reports_with_stale_visible_value']}; omitted present "
          f"{r4b['reports_with_omitted_present_variable']}; both "
          f"{r4b['reports_with_both_stale_and_omitted']}; retrieval gap "
          f"{r4b['reports_with_visible_latest_retrieval_gap']}; other wrong "
          f"value {r4b['reports_with_other_incorrect_value']}")
    print("")
    print("Checks:")
    for key, value in checks.items():
        if key in ("stored_cc_mismatches", "replay_mismatches",
                   "oracle_status_mismatches", "gate_enforced_equals_accepted"):
            continue
        print(f"  {key}: {value}")
    print("  gate_enforced_equals_accepted: "
          f"{checks['gate_enforced_equals_accepted']}")
    print("")
    print("Outputs:")
    print(f"  JSON:   {args.json_out}  sha256={json_sha}")
    print(f"  Digest: {args.digest_out}  sha256={digest_sha}")
    print(f"  Summary Section 8: {args.summary_out}  "
          f"mode={section_info.get('mode')}  "
          f"sha256={section_info.get('sha256_after', 'NA')}")
    print("")

    if not checks["all_passed"]:
        failed = [key for key in critical_keys if not checks.get(key)]
        print("CRITICAL CHECK FAILURE(S):", ", ".join(failed))
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())