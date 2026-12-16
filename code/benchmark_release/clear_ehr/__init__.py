#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CLEAR-EHR: a bitemporal, budget-constrained longitudinal EHR agent benchmark.

This package contains the task environment, deterministic evidence compiler,
report-contract gates, programmatic evaluator, and synthetic fixtures.  It
contains no patient data and no model weights.  See ``README.md`` and
``docs/`` for scope and data-access boundaries.
"""
from .constants import RELEASE_VERSION, SCHEMA_VERSION, TASK_ID
from .environment import QueryEnvironment
from .evaluator import evaluate_case, evaluate_case_guarded
from .compiler import finalize_report, run_compiler
from .baseline import run_template, template_response
from .task import (
    CaseValidationError,
    fixtures_dir,
    initial_case,
    load_case,
    load_cases,
    normalize_case,
    oracle_case,
    validate_case,
)

__version__ = RELEASE_VERSION

__all__ = [
    "RELEASE_VERSION", "SCHEMA_VERSION", "TASK_ID",
    "QueryEnvironment",
    "evaluate_case", "evaluate_case_guarded",
    "finalize_report", "run_compiler",
    "run_template", "template_response",
    "CaseValidationError", "fixtures_dir", "initial_case", "load_case",
    "load_cases", "normalize_case", "oracle_case", "validate_case",
]