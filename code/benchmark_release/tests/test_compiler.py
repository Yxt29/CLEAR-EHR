#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import copy
import unittest

from helpers import evaluated, evidence_row, fixture

from clear_ehr.compiler import finalize_report, run_compiler
from clear_ehr.environment import QueryEnvironment
from clear_ehr.task import initial_case, oracle_case


class CompilerTest(unittest.TestCase):
    def test_fixture_expectations(self):
        for name in ("case_answer.json", "case_sparse_initial.json",
                     "case_conflict.json", "case_no_evidence.json"):
            case = fixture(name)
            expected = case["release_expectations"]
            with self.subTest(name=name, view="oracle"):
                _, result, evaluation = evaluated(case, "oracle")
                self.assertEqual(result["final_obj"]["verification_status"],
                                 expected["oracle_status"])
                for key, want in expected["compiler_oracle"].items():
                    self.assertIs(evaluation[key], want)
                self.assertTrue(all(g.passed for g in result["gate_results"]))
            with self.subTest(name=name, view="initial"):
                _, result, evaluation = evaluated(case, "initial")
                self.assertEqual(result["final_obj"]["verification_status"],
                                 expected["initial_status"])
                for key, want in expected["compiler_initial"].items():
                    self.assertIs(evaluation[key], want)

    def test_absence_requires_query_justification(self):
        case = fixture("case_absent_required.json")
        expected = case["release_expectations"]
        query_log = expected["query_log"]

        _, result, evaluation = evaluated(case, "initial", None)
        fio2 = [item for item in result["final_obj"]["uncertainties"]
                if "fio2" in item["item"]]
        self.assertEqual(fio2[0]["reason"], "insufficient_points")
        self.assertFalse(evaluation["absence_ok"])
        self.assertEqual(evaluation["undeclared_absent_vars"], ["fio2"])
        self.assertFalse(evaluation["correct_completion"])

        _, result, evaluation = evaluated(case, "initial", query_log)
        fio2 = [item for item in result["final_obj"]["uncertainties"]
                if "fio2" in item["item"]]
        self.assertEqual(fio2[0]["reason"], "missing_data")
        self.assertTrue(evaluation["absence_ok"])
        self.assertTrue(evaluation["correct_completion"])
        self.assertFalse(evaluation["evidence_sufficient_completion"])

    def test_compiler_never_reads_unseen_full_rows(self):
        case = fixture("case_answer.json")
        env = QueryEnvironment(case)
        report_before = finalize_report(env.report_case())

        modified = copy.deepcopy(case)
        modified["full_evidence"].append(
            evidence_row("syn-hidden-99", "resp_rate", 35, "breaths/min", (10, 30)))
        env_after = QueryEnvironment(modified)
        report_after = finalize_report(env_after.report_case())
        self.assertEqual(report_before, report_after)

    def test_compiler_is_deterministic(self):
        case = fixture("case_conflict.json")
        view = initial_case(case)
        first = run_compiler(view, query_log=None)["final_obj"]
        second = run_compiler(view, query_log=None)["final_obj"]
        self.assertEqual(first, second)

    def test_stop_case_shape(self):
        case = fixture("case_no_evidence.json")
        view = oracle_case(case)
        report = finalize_report(view)
        self.assertEqual(report["verification_status"], "stop")
        self.assertTrue(report["abstained"])
        self.assertEqual(report["state"], [])
        self.assertEqual(report["claims"], [])
        self.assertTrue(report["uncertainties"])

    def test_partial_report_always_carries_uncertainty(self):
        for name, view in (("case_sparse_initial.json", "initial"),
                           ("case_conflict.json", "oracle"),
                           ("case_absent_required.json", "oracle")):
            case = fixture(name)
            view_case = initial_case(case) if view == "initial" else oracle_case(case)
            report = finalize_report(view_case)
            self.assertEqual(report["verification_status"], "partial_answer")
            self.assertTrue(report["uncertainties"])


if __name__ == "__main__":
    unittest.main()