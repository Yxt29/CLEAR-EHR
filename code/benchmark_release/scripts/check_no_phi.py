#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Guardrail scan for the CLEAR-EHR release package.

Checks that the package has no patient identifier fields, no row-level data
files other than the synthetic fixtures, no model weights, no notebooks, no
network/model-library imports, and no absolute workspace paths outside the
maintainer-only parity script.

This is a guardrail, not a certification.  Run it from the release root:

    python scripts/check_no_phi.py
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SELF = Path(__file__).resolve()
PACKAGE = ROOT / "clear_ehr"
FIXTURES = PACKAGE / "fixtures"

FORBIDDEN_DATA_SUFFIXES = {
    ".jsonl", ".csv", ".tsv", ".parquet", ".feather", ".pkl", ".pickle",
    ".npy", ".npz", ".h5", ".hdf5", ".safetensors", ".bin", ".pt", ".pth",
    ".gguf", ".onnx", ".ipynb", ".parquet",
}
FORBIDDEN_KEYS = {
    "subject_id", "hadm_id", "stay_id", "row_id", "patient_id", "patientid",
    "mrn", "ssn", "dob", "date_of_birth", "first_name", "last_name",
    "address", "phone", "email",
}
FORBIDDEN_IMPORTS = re.compile(
    r"^\s*(?:import|from)\s+("
    r"requests|urllib|urllib3|http|socket|openai|anthropic|transformers|torch|"
    r"polars|tensorflow|jax|vllm|huggingface_hub)\b",
    re.MULTILINE,
)
ABSOLUTE_PATH = re.compile(r"(/root/|/autodl-tmp|autodl)", re.IGNORECASE)

failures = []
checks = 0


def fail(message):
    failures.append(message)


def text_files():
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        if any(part in {".git", "__pycache__", ".mypy_cache", ".pytest_cache"}
               for part in path.parts):
            continue
        yield path


def check_tree():
    global checks
    for path in ROOT.rglob("*"):
        checks += 1
        if path.is_symlink():
            fail(f"symlink not allowed: {path.relative_to(ROOT)}")
    for path in sorted(ROOT.rglob("*")):
        if path.is_file():
            size = path.stat().st_size
            if size > 5 * 1024 * 1024:
                fail(f"file larger than 5 MiB: {path.relative_to(ROOT)} ({size} bytes)")


def check_data_files():
    global checks
    for path in text_files():
        suffix = path.suffix.lower()
        if suffix in FORBIDDEN_DATA_SUFFIXES:
            fail(f"forbidden data/weights file: {path.relative_to(ROOT)}")
        if suffix == ".json":
            in_fixtures = FIXTURES in path.parents
            is_manifest = path.name.startswith("MANIFEST")
            if not in_fixtures and not is_manifest:
                fail(f"unexpected JSON data file: {path.relative_to(ROOT)}")
            if in_fixtures:
                check_fixture(path)


def check_fixture(path):
    global checks
    payload = json.loads(path.read_text(encoding="utf-8"))
    checks += 1
    if not isinstance(payload, dict):
        fail(f"{path.name}: fixture must be an object")
        return
    for key in ("case_key", "case_id"):
        if not str(payload.get(key, "")).startswith("syn-"):
            fail(f"{path.name}: {key} must start with syn-")
    for section in ("full_evidence", "initial_evidence"):
        rows = payload.get(section)
        if not isinstance(rows, list):
            fail(f"{path.name}: {section} must be a list")
            continue
        for index, row in enumerate(rows):
            checks += 1
            if not isinstance(row, dict):
                fail(f"{path.name}: {section}[{index}] is not an object")
                continue
            if not str(row.get("evidence_id", "")).startswith("syn-"):
                fail(f"{path.name}: {section}[{index}] evidence_id is not syn-")
            if not str(row.get("time", "")).startswith("2030-"):
                fail(f"{path.name}: {section}[{index}] time is not fictional 2030")
            banned = FORBIDDEN_KEYS & set(row)
            if banned:
                fail(f"{path.name}: {section}[{index}] has identifier keys {sorted(banned)}")


def check_python():
    global checks
    for path in sorted(ROOT.rglob("*.py")):
        if any(part in {"__pycache__"} for part in path.parts):
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        checks += 1
        match = FORBIDDEN_IMPORTS.search(text)
        if match:
            fail(f"{path.relative_to(ROOT)}: forbidden import {match.group(1)}")
        if path != SELF and ABSOLUTE_PATH.search(text):
            fail(f"{path.relative_to(ROOT)}: absolute workspace path")
        if path != SELF and re.search(r"\bsubject_id\b|\bhadm_id\b|\bstay_id\b", text):
            fail(f"{path.relative_to(ROOT)}: patient identifier variable name")


def check_required_files():
    global checks
    required = [
        ROOT / "README.md", ROOT / "pyproject.toml",
        ROOT / "clear_ehr" / "__init__.py",
        ROOT / "clear_ehr" / "cli.py",
        ROOT / "docs" / "TASK_SPEC.md",
        ROOT / "docs" / "SCORING.md",
        ROOT / "docs" / "DATA_ACCESS.md",
        ROOT / "docs" / "BENCHMARK_CARD.md",
        ROOT / "docs" / "FROZEN_PROVENANCE.md",
    ]
    for path in required:
        checks += 1
        if not path.exists():
            fail(f"required file missing: {path.relative_to(ROOT)}")
    if len(list(FIXTURES.glob("*.json"))) != 5:
        fail("expected exactly five synthetic fixtures")


def main():
    check_tree()
    check_data_files()
    check_python()
    check_required_files()
    fixture_count = len(list(FIXTURES.glob("*.json")))
    if failures:
        print("PHI/DATA SCAN FAILED", file=sys.stderr)
        for item in failures:
            print(f"  - {item}", file=sys.stderr)
        return 1
    print(f"PHI/data scan OK: {checks} checks; {fixture_count} synthetic fixtures; "
          "no patient identifiers, row-level data, weights, notebooks, network "
          "imports, or workspace paths in package code")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())