#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Budgeted, time-indexed query environment (v2) for active evidence acquisition.

Compared with v1:

* a query returns at most ``max_rows_per_query`` rows and, when the window has
  more matching rows, returns the earliest and latest rows (endpoint sample)
  rather than a time-truncated head;
* ``max_variables_per_query`` (default 3) forces variable prioritisation;
* total newly retrieved rows are capped, so breadth is not free;
* the gap report exposes only what the agent can know from the visible view:
  visible variables, required-variable gaps, query/row budget, and visible time
  span.  Whether a missing variable exists anywhere in the record is never
  disclosed.

The oracle full ledger is used only by the evaluator, never by the agent.
This module prints nothing.
"""
from __future__ import annotations

import sys
from datetime import datetime, timedelta

sys.path.insert(0, "/root/resp_evidence_agent_20261103_01/07_heldout_20261105")
from build_heldout_cases_20261105 import build_conflict, REQUIRED_VARS  # noqa: E402

VALID_VARIABLES = ("fio2", "pco2", "pf_ratio", "ph", "po2", "resp_rate", "spo2")


def status_v2(rows):
    """Spec-consistent three-state label: any missing required variable is partial.

    The frozen held-out ``expected_status`` treats one missing required variable
    as ``answer``; task-spec P6 says an answer must not have undeclared missing
    content.  The active-query line therefore uses this stricter function and
    re-registers it; the frozen held-out labels are not modified.
    """
    if not rows:
        return "stop", "no_available_evidence"
    missing = [name for name in REQUIRED_VARS
               if name not in {row["variable"] for row in rows}]
    unresolved = any(group["unresolved_by_recency"] for group in build_conflict(rows))
    if unresolved:
        return "partial_answer", "conflict_unresolved"
    if missing or len(rows) < 4:
        return "partial_answer", "sparse_or_incomplete"
    return "answer", "sufficient_available_evidence"


class QueryEnvironment:
    def __init__(self, case):
        self.case = case
        self.case_key = case["case_key"]
        self.cutoff = datetime.fromisoformat(case["cutoff"])
        self.landmark_hours = int(case["landmark_hours"])
        self.full_rows = list(case["full_evidence"])
        self.full_by_id = {row["evidence_id"]: row for row in self.full_rows}
        self.visible_ids = {row["evidence_id"] for row in case["initial_evidence"]}
        policy = case.get("query_policy", {})
        self.max_queries = int(policy.get("max_queries", 3))
        self.max_rows_per_query = int(policy.get("max_rows_per_query", 10))
        self.max_total_rows = int(policy.get("max_total_rows", 30))
        self.max_variables = int(policy.get("max_variables_per_query", 3))
        self.selection = policy.get("row_selection", "endpoints")
        self.landmark_start = self.cutoff - timedelta(hours=self.landmark_hours)
        self.initial_lookback = int(policy.get("initial_lookback_hours", 6))
        self.queries = []
        self.error_count = 0
        self.total_new_rows = 0

    # ---- views ---------------------------------------------------------
    def visible_rows(self):
        rows = [self.full_by_id[eid] for eid in self.visible_ids]
        rows.sort(key=lambda row: (row["time"], row["evidence_id"]))
        return rows

    def conflict_groups(self):
        return build_conflict(self.visible_rows())

    def report_case(self):
        rows = self.visible_rows()
        return {
            "case_key": self.case_key,
            "case_id": self.case["case_id"],
            "task_id": self.case["task_id"],
            "cutoff": self.case["cutoff"],
            "landmark_hours": self.landmark_hours,
            "evidence": rows,
            "conflict_groups": build_conflict(rows),
        }

    def oracle_case(self):
        rows = sorted(self.full_rows, key=lambda row: (row["time"], row["evidence_id"]))
        return {
            "case_key": self.case_key,
            "case_id": self.case["case_id"],
            "task_id": self.case["task_id"],
            "cutoff": self.case["cutoff"],
            "landmark_hours": self.landmark_hours,
            "evidence": rows,
            "conflict_groups": build_conflict(rows),
        }

    def oracle_status(self):
        rows = self.oracle_case()["evidence"]
        return status_v2(rows)

    def initial_status(self):
        return status_v2(list(self.case["initial_evidence"]))

    # ---- gap report ----------------------------------------------------
    def gap_report(self):
        rows = self.visible_rows()
        visible_vars = {row["variable"] for row in rows}
        by_var = {}
        for row in rows:
            by_var.setdefault(row["variable"], []).append(row)
        conflicts = build_conflict(rows)
        unresolved = [group for group in conflicts
                      if group.get("unresolved_by_recency")]
        earliest = rows[0]["time"] if rows else None
        latest = rows[-1]["time"] if rows else None
        span_hours = None
        if rows:
            span_hours = round(
                (datetime.fromisoformat(latest) - datetime.fromisoformat(earliest))
                .total_seconds() / 3600.0, 2)
        return {
            "n_visible_rows": len(rows),
            "visible_variables": sorted(visible_vars),
            "required_variables": list(REQUIRED_VARS),
            "missing_required_in_view": [name for name in REQUIRED_VARS
                                         if name not in visible_vars],
            "required_with_ge2_points": sorted(
                name for name in REQUIRED_VARS
                if len(by_var.get(name, [])) >= 2),
            "required_with_1_point": sorted(
                name for name in REQUIRED_VARS
                if len(by_var.get(name, [])) == 1),
            "visible_earliest_time": earliest,
            "visible_latest_time": latest,
            "visible_span_hours": span_hours,
            # Existence of a missing variable anywhere is deliberately hidden.
            "conflict_groups_in_view": len(conflicts),
            "unresolved_conflict_groups_in_view": len(unresolved),
            "queries_used": len(self.queries),
            "queries_remaining": max(0, self.max_queries - len(self.queries)),
            "new_rows_used": self.total_new_rows,
            "new_rows_remaining": max(0, self.max_total_rows - self.total_new_rows),
            "max_variables_per_query": self.max_variables,
            "earlier_window_available": True,
            "initial_lookback_hours": self.initial_lookback,
            "landmark_hours": self.landmark_hours,
            "hint": (
                "The view is a recent first-pass subset. Earlier windows and "
                "unseen respiratory variables may be queryable. A query returns "
                "at most the row budget and, for crowded windows, the earliest "
                "and latest matching rows. No new rows still consumes a query."
            ),
        }

    # ---- query ---------------------------------------------------------
    def _window(self, start_hours_ago, end_hours_ago):
        start = self.cutoff - timedelta(hours=float(start_hours_ago))
        end = self.cutoff - timedelta(hours=float(end_hours_ago))
        return start, end

    def validate_query(self, variables, start_hours_ago, end_hours_ago):
        if len(self.queries) >= self.max_queries:
            return "query_budget_exhausted"
        if self.total_new_rows >= self.max_total_rows:
            return "row_budget_exhausted"
        if not isinstance(variables, list) or not variables:
            return "variables_empty"
        if any(not isinstance(name, str) for name in variables):
            return "variables_not_strings"
        if len(set(variables)) != len(variables):
            return "variables_duplicated"
        if len(variables) > self.max_variables:
            return "too_many_variables"
        unknown = [name for name in variables if name not in VALID_VARIABLES]
        if unknown:
            return "unknown_variable"
        try:
            start = float(start_hours_ago)
            end = float(end_hours_ago)
        except (TypeError, ValueError):
            return "window_not_numeric"
        if start != start or end != end:  # NaN
            return "window_not_numeric"
        if end < 0:
            return "window_after_cutoff"
        if start <= end:
            return "window_empty_or_inverted"
        if start > self.landmark_hours:
            return "window_before_landmark"
        return None

    def _select(self, matched):
        matched.sort(key=lambda row: (row["time"], row["evidence_id"]))
        cap = min(self.max_rows_per_query,
                  max(0, self.max_total_rows - self.total_new_rows))
        if len(matched) <= cap:
            return list(matched)
        if self.selection == "recent":
            return list(matched[-cap:])
        if self.selection == "earliest":
            return list(matched[:cap])
        # endpoint sample: earliest half + latest half
        head = cap // 2
        tail = cap - head
        selected = list(matched[:head])
        seen = {row["evidence_id"] for row in selected}
        for row in matched[-tail:]:
            if row["evidence_id"] not in seen:
                selected.append(row)
                seen.add(row["evidence_id"])
        return selected

    def query(self, variables, start_hours_ago, end_hours_ago):
        code = self.validate_query(variables, start_hours_ago, end_hours_ago)
        if code:
            self.error_count += 1
            self.queries.append({
                "query_index": len(self.queries) + 1,
                "variables": list(variables) if isinstance(variables, list) else [],
                "start_hours_ago": start_hours_ago,
                "end_hours_ago": end_hours_ago,
                "ok": False,
                "error": code,
                "n_matched": 0,
                "n_returned": 0,
                "n_new_rows": 0,
            })
            return {"ok": False, "error": code, "new_rows": [],
                    "queries_remaining": max(0, self.max_queries - len(self.queries))}
        start, end = self._window(start_hours_ago, end_hours_ago)
        wanted = set(variables)
        matched = []
        for row in self.full_rows:
            if row["variable"] not in wanted:
                continue
            t = datetime.fromisoformat(row["time"])
            if start <= t <= end:
                matched.append(row)
        selected = self._select(matched)
        new_rows = [row for row in selected if row["evidence_id"] not in self.visible_ids]
        remaining = max(0, self.max_total_rows - self.total_new_rows)
        truncated = len(new_rows) > remaining
        if truncated:
            new_rows = new_rows[:remaining]
        for row in new_rows:
            self.visible_ids.add(row["evidence_id"])
        self.total_new_rows += len(new_rows)
        self.queries.append({
            "query_index": len(self.queries) + 1,
            "variables": list(variables),
            "start_hours_ago": start_hours_ago,
            "end_hours_ago": end_hours_ago,
            "ok": True,
            "error": None,
            "n_matched": len(matched),
            "n_returned": len(selected),
            "n_new_rows": len(new_rows),
            "budget_truncated": truncated,
        })
        return {
            "ok": True,
            "error": None,
            "new_rows": new_rows,
            "n_matched": len(matched),
            "n_returned": len(selected),
            "queries_remaining": max(0, self.max_queries - len(self.queries)),
            "new_rows_remaining": max(0, self.max_total_rows - self.total_new_rows),
        }

    def query_log(self):
        return list(self.queries)