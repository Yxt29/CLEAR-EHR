#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import copy
import unittest

from helpers import base_case, fixture

from clear_ehr.task import (
    CaseValidationError,
    initial_case,
    normalize_case,
    oracle_case,
    validate_case,
)


class TaskValidationTest(unittest.TestCase):
    def test_all_fixtures_validate(self):
        for name in ("case_answer.json", "case_sparse_initial.json",
                     "case_conflict.json", "case_absent_required.json",
                     "case_no_evidence.json"):
            with self.subTest(name=name):
                validate_case(fixture(name))

    def test_duplicate_evidence_id_rejected(self):
        case = base_case()
        case["full_evidence"].append(copy.deepcopy(case["full_evidence"][0]))
        with self.assertRaises(CaseValidationError):
            validate_case(case)

    def test_initial_not_subset_rejected(self):
        case = base_case()
        case["initial_evidence"].append(
            copy.deepcopy(case["full_evidence"][-1]))
        case["initial_evidence"][-1]["evidence_id"] = "syn-t-not-in-full"
        with self.assertRaises(CaseValidationError):
            validate_case(case)

    def test_initial_row_mismatch_rejected(self):
        case = base_case()
        case["initial_evidence"][0]["value"] = 99
        with self.assertRaises(CaseValidationError):
            validate_case(case)

    def test_availability_after_cutoff_rejected(self):
        case = base_case()
        case["full_evidence"][0]["availability_time"] = "2030-01-02T12:01:00"
        with self.assertRaises(CaseValidationError):
            validate_case(case)

    def test_charttime_outside_window_rejected(self):
        case = base_case()
        case["full_evidence"][0]["time"] = "2030-01-01T23:59:00"
        case["full_evidence"][0]["availability_time"] = "2030-01-02T00:04:00"
        with self.assertRaises(CaseValidationError):
            validate_case(case)

    def test_rejected_validity_row_rejected(self):
        case = base_case()
        case["full_evidence"][0]["validity"] = "rejected"
        with self.assertRaises(CaseValidationError):
            validate_case(case)

    def test_unknown_variable_rejected(self):
        case = base_case()
        case["full_evidence"][0]["variable"] = "temperature"
        with self.assertRaises(CaseValidationError):
            validate_case(case)

    def test_non_finite_value_rejected(self):
        case = base_case()
        case["full_evidence"][0]["value"] = float("nan")
        with self.assertRaises(CaseValidationError):
            validate_case(case)

    def test_changed_budget_rejected(self):
        case = base_case()
        case["query_policy"] = {"max_queries": 5}
        with self.assertRaises(CaseValidationError):
            validate_case(case)

    def test_missing_field_rejected(self):
        case = base_case()
        del case["full_evidence"][0]["arterial_confirmed"]
        with self.assertRaises(CaseValidationError):
            validate_case(case)

    def test_oracle_status_is_recomputed_not_trusted(self):
        case = base_case()
        case["oracle_status"] = "stop"  # remote label must be ignored
        self.assertEqual(oracle_case(case)["oracle_status"], "answer")
        self.assertEqual(initial_case(case)["initial_status"], "partial_answer")

    def test_normalize_fills_default_policy_without_mutating(self):
        case = base_case()
        normalized = normalize_case(case)
        self.assertNotIn("query_policy", case)
        self.assertEqual(normalized["query_policy"]["max_queries"], 3)


if __name__ == "__main__":
    unittest.main()