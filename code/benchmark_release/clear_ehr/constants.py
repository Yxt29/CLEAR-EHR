#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Constants shared by the CLEAR-EHR release package.

The values here are the frozen task parameters of the active-query benchmark
line.  Changing a budget changes the benchmark variant and breaks comparability
with the published runs; do not tune them per model.
"""
from __future__ import annotations

RELEASE_VERSION = "0.1.0"
SCHEMA_VERSION = "clear-ehr-case/1"

TASK_ID = "resp_evidence_review_v1_20261103"

# Required report content.  A report must cover every required variable that is
# available at the cutoff and justify every required variable that is absent.
REQUIRED_VARS = ("resp_rate", "spo2", "fio2", "pf_ratio")

# Variables a query may request.  The four required variables are a subset.
VALID_VARIABLES = ("fio2", "pco2", "pf_ratio", "ph", "po2", "resp_rate", "spo2")

# Variables checked for repeated-point / change reporting.
KEY_VARS = ("spo2", "fio2", "pf_ratio")

DEFAULT_QUERY_POLICY = {
    "max_queries": 3,
    "max_rows_per_query": 10,
    "max_total_rows": 30,
    "max_variables_per_query": 3,
    "row_selection": "endpoints",
    "initial_lookback_hours": 6,
}

REQUIRED_EVIDENCE_FIELDS = (
    "evidence_id", "variable", "value", "unit", "time", "availability_time",
    "validity", "provenance", "specimen_tier", "arterial_confirmed",
)

STATUSES = ("answer", "partial_answer", "stop")

REPORT_FIELDS = (
    "task_id", "case_id", "cutoff", "landmark_hours", "verification_status",
    "verification_reason", "summary", "state", "support", "changes", "conflicts",
    "uncertainties", "claims", "abstained", "abstention_reason",
)