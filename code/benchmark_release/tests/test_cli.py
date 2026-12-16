#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from helpers import FIXTURES

from clear_ehr.cli import main


def run(argv):
    out = io.StringIO()
    err = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(argv)
    return code, out.getvalue(), err.getvalue()


class CliTest(unittest.TestCase):
    def test_smoke(self):
        code, out, err = run(["smoke"])
        self.assertEqual(code, 0, err)
        self.assertIn("smoke OK", out)
        self.assertIn("C/O", out)

    def test_validate(self):
        code, out, err = run(["validate"])
        self.assertEqual(code, 0, err)
        self.assertEqual(out.count("OK   "), 5)

    def test_compile_and_score_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            report_path = Path(td) / "report.json"
            code, out, err = run([
                "compile", "--case", str(FIXTURES / "case_answer.json"),
                "--view", "oracle", "--out", str(report_path),
            ])
            self.assertEqual(code, 0, err)
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["verification_status"], "answer")

            code, out, err = run([
                "score", "--case", str(FIXTURES / "case_answer.json"),
                "--report", str(report_path), "--view", "oracle",
            ])
            self.assertEqual(code, 0, err)
            payload = json.loads(out)
            self.assertTrue(payload["evaluation"]["correct_completion"])
            self.assertTrue(payload["evaluation"]["evidence_sufficient_completion"])

    def test_compile_with_query_log(self):
        case_path = FIXTURES / "case_absent_required.json"
        case = json.loads(case_path.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as td:
            qlog = Path(td) / "qlog.json"
            qlog.write_text(json.dumps(case["release_expectations"]["query_log"]),
                            encoding="utf-8")
            report_path = Path(td) / "report.json"
            code, out, err = run([
                "compile", "--case", str(case_path), "--view", "initial",
                "--query-log", str(qlog), "--out", str(report_path),
            ])
            self.assertEqual(code, 0, err)
            report = json.loads(report_path.read_text(encoding="utf-8"))
            reasons = {item["reason"] for item in report["uncertainties"]}
            self.assertIn("missing_data", reasons)

    def test_labels_and_baseline(self):
        case_path = str(FIXTURES / "case_sparse_initial.json")
        code, out, err = run(["labels", "--case", case_path])
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertEqual(payload["oracle"]["status"], "answer")
        self.assertEqual(payload["initial"]["status"], "partial_answer")

        with tempfile.TemporaryDirectory() as td:
            report_path = Path(td) / "template.json"
            code, out, err = run([
                "baseline", "--case", case_path, "--view", "oracle",
                "--out", str(report_path),
            ])
            self.assertEqual(code, 0, err)
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["verification_status"], "answer")

    def test_invalid_case_fails_validation(self):
        with tempfile.TemporaryDirectory() as td:
            bad = json.loads((FIXTURES / "case_answer.json").read_text(encoding="utf-8"))
            bad["full_evidence"][0]["availability_time"] = "2031-01-01T00:00:00"
            path = Path(td) / "bad.json"
            path.write_text(json.dumps(bad), encoding="utf-8")
            code, out, err = run(["validate", "--cases", str(path)])
            self.assertEqual(code, 1)
            self.assertIn("FAIL", err)


if __name__ == "__main__":
    unittest.main()