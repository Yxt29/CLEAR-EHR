#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import copy
import unittest

from helpers import fixture

from clear_ehr.compiler import finalize_report
from clear_ehr.gates import all_passed, gate_dicts, run_gates
from clear_ehr.task import initial_case, oracle_case


def gates_by_name(results):
    return {result.gate: result for result in results}


class GateTest(unittest.TestCase):
    def test_compiler_oracle_reports_pass_all_gates(self):
        for name in ("case_answer.json", "case_sparse_initial.json",
                     "case_conflict.json", "case_absent_required.json",
                     "case_no_evidence.json"):
            with self.subTest(name=name):
                view = oracle_case(fixture(name))
                report = finalize_report(view)
                results = run_gates(view, report)
                self.assertTrue(all_passed(results),
                                [r.as_dict() for r in results])
                self.assertEqual([r.gate for r in results], ["A", "B", "C", "D"])

    def test_structured_value_not_in_ledger_fails_c(self):
        view = oracle_case(fixture("case_answer.json"))
        report = copy.deepcopy(finalize_report(view))
        report["state"][0]["latest_value"] += 1000
        results = gates_by_name(run_gates(view, report))
        self.assertFalse(results["C"].passed)
        self.assertEqual(results["C"].code, "gate_c_structured_value_not_in_ledger")

    def test_dangling_citation_fails_a(self):
        view = oracle_case(fixture("case_answer.json"))
        report = copy.deepcopy(finalize_report(view))
        report["claims"][0]["evidence_ids"].append("syn-dangling-99")
        results = gates_by_name(run_gates(view, report))
        self.assertFalse(results["A"].passed)
        self.assertEqual(results["A"].code, "gate_a_dangling_evidence")

    def test_extra_top_level_field_fails_b(self):
        view = oracle_case(fixture("case_answer.json"))
        report = copy.deepcopy(finalize_report(view))
        report["extra"] = True
        results = gates_by_name(run_gates(view, report))
        self.assertFalse(results["B"].passed)
        self.assertEqual(results["B"].code, "gate_b_top_level_fields")

    def test_forbidden_phrase_fails_c(self):
        view = oracle_case(fixture("case_answer.json"))
        report = copy.deepcopy(finalize_report(view))
        report["summary"] += " We recommend starting antibiotics."
        results = gates_by_name(run_gates(view, report))
        self.assertFalse(results["C"].passed)
        self.assertEqual(results["C"].code, "gate_c_forbidden_phrase")

    def test_unresolved_conflict_cannot_be_an_answer(self):
        view = oracle_case(fixture("case_conflict.json"))
        report = copy.deepcopy(finalize_report(view))
        self.assertEqual(report["verification_status"], "partial_answer")
        report["verification_status"] = "answer"
        results = gates_by_name(run_gates(view, report))
        self.assertFalse(results["B"].passed)
        self.assertEqual(results["B"].code, "gate_b_answer_with_unresolved_conflict")
        self.assertFalse(results["D"].passed)
        self.assertEqual(results["D"].code, "gate_d_unresolved_but_answer")

    def test_missing_conflict_report_fails_d(self):
        view = oracle_case(fixture("case_conflict.json"))
        report = copy.deepcopy(finalize_report(view))
        report["conflicts"] = []
        results = gates_by_name(run_gates(view, report))
        self.assertFalse(results["D"].passed)
        self.assertEqual(results["D"].code, "gate_d_conflict_missing")

    def test_unavailable_citation_fails_a(self):
        view = oracle_case(fixture("case_answer.json"))
        report = finalize_report(view)
        cited = report["state"][0]["evidence_ids"][0]
        view = copy.deepcopy(view)
        for row in view["evidence"]:
            if row["evidence_id"] == cited:
                row["availability_time"] = "2030-01-02T12:01:00"
        results = gates_by_name(run_gates(view, report))
        self.assertFalse(results["A"].passed)
        self.assertEqual(results["A"].code, "gate_a_unavailable_at_cutoff")

    def test_gate_dicts_are_json_safe(self):
        view = initial_case(fixture("case_sparse_initial.json"))
        report = finalize_report(view)
        payload = gate_dicts(run_gates(view, report))
        self.assertEqual([item["gate"] for item in payload], ["A", "B", "C", "D"])
        self.assertTrue(all(isinstance(item["detail"], list) for item in payload))


if __name__ == "__main__":
    unittest.main()