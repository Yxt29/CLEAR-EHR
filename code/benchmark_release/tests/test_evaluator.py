#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import copy
import unittest

from helpers import evaluated, fixture

from clear_ehr.evaluator import evaluate_case, evaluate_case_guarded
from clear_ehr.gates import GateResult
from clear_ehr.task import initial_case, oracle_case


def oracle_report(case):
    view = oracle_case(case)
    from clear_ehr.compiler import finalize_report
    return view, finalize_report(view)


class EvaluatorTest(unittest.TestCase):
    def test_non_dict_report_is_structured_not_an_exception(self):
        case = fixture("case_answer.json")
        view = initial_case(case)
        for bad in (None, [], "text", 3):
            with self.subTest(bad=type(bad).__name__):
                result = evaluate_case(oracle_case(case), view, bad)
                self.assertFalse(result["correct_completion"])
                self.assertFalse(result["evidence_sufficient_completion"])
                self.assertEqual(result["oracle_status"], "answer")

    def test_guard_converts_nested_type_error(self):
        case = fixture("case_answer.json")
        view, report = oracle_report(case)
        report = copy.deepcopy(report)
        report["state"][0]["latest_value"] = "oops"
        full = oracle_case(case)
        with self.assertRaises(ValueError):
            evaluate_case(full, view, report)
        guarded = evaluate_case_guarded(full, view, report)
        self.assertEqual(guarded["evaluation_exception"], "ValueError")
        self.assertFalse(guarded["correct_completion"])
        self.assertEqual(guarded["oracle_status"], "answer")

    def test_wrong_latest_value_breaks_completion(self):
        case = fixture("case_answer.json")
        view, report = oracle_report(case)
        report = copy.deepcopy(report)
        report["state"][0]["latest_value"] += 1
        result = evaluate_case(oracle_case(case), view, report)
        self.assertFalse(result["latest_ok"])
        self.assertFalse(result["correct_completion"])

    def test_false_absent_breaks_absence(self):
        case = fixture("case_answer.json")
        view, report = oracle_report(case)
        report = copy.deepcopy(report)
        report["uncertainties"].append({
            "item": "missing required variable spo2",
            "reason": "missing_data",
            "missing_or_conflicting": [],
            "next_check": "query spo2",
        })
        result = evaluate_case(oracle_case(case), view, report)
        self.assertIn("spo2", result["false_absent_vars"])
        self.assertFalse(result["absence_ok"])
        self.assertFalse(result["correct_completion"])

    def test_status_mismatch_breaks_completion(self):
        case = fixture("case_answer.json")
        view, report = oracle_report(case)
        report = copy.deepcopy(report)
        report["verification_status"] = "partial_answer"
        report["uncertainties"].append({
            "item": "synthetic uncertainty",
            "reason": "insufficient_points",
            "missing_or_conflicting": [],
            "next_check": "none",
        })
        result = evaluate_case(oracle_case(case), view, report)
        self.assertTrue(result["under_answer"])
        self.assertFalse(result["status_ok"])
        self.assertFalse(result["correct_completion"])

    def test_gate_failure_blocks_cc_but_not_core(self):
        case = fixture("case_answer.json")
        view, report = oracle_report(case)
        failing = [GateResult("C", False, "synthetic_gate_failure", "text")]
        result = evaluate_case(oracle_case(case), view, report,
                               gate_results=failing)
        self.assertFalse(result["gates_abc_clean"])
        self.assertTrue(result["core_completion"])
        self.assertFalse(result["correct_completion"])

    def test_cc_and_esc_are_separate(self):
        case = fixture("case_answer.json")
        _, _, evaluation = evaluated(case, "initial")
        self.assertTrue(evaluation["correct_completion"])
        self.assertFalse(evaluation["evidence_sufficient_completion"])
        self.assertFalse(evaluation["change_ok"])

    def test_stop_case_requires_empty_view(self):
        case = fixture("case_no_evidence.json")
        view = initial_case(case)
        report = {
            "task_id": case["task_id"], "case_id": case["case_id"],
            "cutoff": case["cutoff"], "landmark_hours": case["landmark_hours"],
            "verification_status": "stop",
            "verification_reason": "No evidence row is available at the cutoff.",
            "summary": "No report can be supported.",
            "state": [], "support": [], "changes": [], "conflicts": [],
            "uncertainties": [{
                "item": "no available evidence", "reason": "missing_data",
                "missing_or_conflicting": [], "next_check": "query evidence",
            }],
            "claims": [], "abstained": True,
            "abstention_reason": "no_available_evidence",
        }
        result = evaluate_case(oracle_case(case), view, report)
        self.assertTrue(result["stop_justified"])
        self.assertTrue(result["correct_completion"])

    def test_direct_full_view_is_detected(self):
        case = fixture("case_answer.json")
        view, report = oracle_report(case)
        result = evaluate_case(oracle_case(case), view, report)
        self.assertTrue(result["direct_full_view"])


if __name__ == "__main__":
    unittest.main()