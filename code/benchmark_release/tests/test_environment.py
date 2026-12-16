#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import unittest

from helpers import base_case, evidence_row, fixture

from clear_ehr.environment import QueryEnvironment


def case_with_rows(rows, initial=None, policy=None):
    case = base_case()
    case["full_evidence"] = rows
    case["initial_evidence"] = initial or []
    if policy is not None:
        case["query_policy"] = policy
    return case


class QueryEnvironmentTest(unittest.TestCase):
    def test_query_returns_only_requested_variable_and_window(self):
        env = QueryEnvironment(fixture("case_answer.json"))
        before = {row["evidence_id"] for row in env.visible_rows()}
        result = env.query(["resp_rate"], 12, 0)
        self.assertTrue(result["ok"])
        self.assertTrue(result["new_rows"])
        self.assertTrue(all(r["variable"] == "resp_rate" for r in result["new_rows"]))
        self.assertTrue(all(r["evidence_id"] not in before
                            for r in result["new_rows"]))
        self.assertEqual(result["queries_remaining"], 2)

    def test_query_budget_exhausted(self):
        env = QueryEnvironment(fixture("case_answer.json"))
        for _ in range(3):
            env.query(["spo2"], 1, 0)
        result = env.query(["spo2"], 1, 0)
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"], "query_budget_exhausted")
        self.assertEqual(len(env.query_log()), 4)

    def test_invalid_queries_do_not_return_rows(self):
        checks = [
            ((["resp_rate", "spo2", "fio2", "pf_ratio"], 12, 0), "too_many_variables"),
            ((["temperature"], 12, 0), "unknown_variable"),
            ((["resp_rate", "resp_rate"], 12, 0), "variables_duplicated"),
            (([], 12, 0), "variables_empty"),
            ((["resp_rate"], 0, 12), "window_empty_or_inverted"),
            ((["resp_rate"], 13, 0), "window_before_landmark"),
            ((["resp_rate"], 12, -1), "window_after_cutoff"),
            ((["resp_rate"], "x", 0), "window_not_numeric"),
        ]
        for args, code in checks:
            with self.subTest(code=code):
                env = QueryEnvironment(fixture("case_answer.json"))
                result = env.query(*args)
                self.assertFalse(result["ok"])
                self.assertEqual(result["error"], code)
                self.assertEqual(result["new_rows"], [])

    def test_row_budget_across_queries(self):
        policy = {"max_queries": 10, "max_rows_per_query": 10,
                  "max_total_rows": 30, "max_variables_per_query": 3,
                  "row_selection": "endpoints", "initial_lookback_hours": 6}
        rows = []
        for index in range(12):
            minute = index * 5
            rows.append(evidence_row(f"syn-b-rr-{index:02d}", "resp_rate", 18,
                                     "breaths/min", (0, minute)))
            rows.append(evidence_row(f"syn-b-sp-{index:02d}", "spo2", 95, "%",
                                     (2, minute)))
            rows.append(evidence_row(f"syn-b-fi-{index:02d}", "fio2", 0.4,
                                     "fraction", (4, minute)))
        env = QueryEnvironment(case_with_rows(rows, policy=policy))
        windows = {"resp_rate": (12, 11), "spo2": (10, 9), "fio2": (8, 7)}
        for variable, (start, end) in windows.items():
            result = env.query([variable], start, end)
            self.assertTrue(result["ok"])
            self.assertEqual(len(result["new_rows"]), 10)
            self.assertEqual(env.total_new_rows,
                             10 * (list(windows).index(variable) + 1))
        result = env.query(["resp_rate"], 12, 11)
        self.assertEqual(result["error"], "row_budget_exhausted")

    def test_endpoint_sample_is_earliest_and_latest(self):
        policy = {"max_queries": 3, "max_rows_per_query": 10,
                  "max_total_rows": 30, "max_variables_per_query": 3,
                  "row_selection": "endpoints", "initial_lookback_hours": 6}
        rows = [evidence_row(f"syn-e-rr-{i:02d}", "resp_rate", 18 + i,
                             "breaths/min", (0, i)) for i in range(12)]
        env = QueryEnvironment(case_with_rows(rows, policy=policy))
        result = env.query(["resp_rate"], 12, 0)
        expected = [rows[i]["evidence_id"] for i in list(range(5)) + list(range(7, 12))]
        got = [r["evidence_id"] for r in result["new_rows"]]
        self.assertEqual(got, expected)
        self.assertEqual(result["n_matched"], 12)
        self.assertEqual(result["n_returned"], 10)

    def test_visible_rows_are_not_returned_as_new(self):
        env = QueryEnvironment(fixture("case_answer.json"))
        before = {r["evidence_id"] for r in env.visible_rows()}
        result = env.query(["spo2"], 12, 0)
        self.assertTrue(all(r["evidence_id"] not in before
                            for r in result["new_rows"]))
        self.assertLessEqual(len(result["new_rows"]), result["n_returned"])

    def test_gap_report_does_not_expose_oracle_counts(self):
        env = QueryEnvironment(fixture("case_sparse_initial.json"))
        report = env.gap_report()
        self.assertNotIn("n_full_rows", report)
        self.assertNotIn("oracle_status", report)
        self.assertEqual(report["missing_required_in_view"],
                         ["resp_rate", "pf_ratio"])
        self.assertEqual(report["n_visible_rows"], 2)
        self.assertNotIn("exists_elsewhere", report)
        self.assertNotIn(str(len(env.full_rows)), report["hint"])

    def test_initial_and_oracle_status(self):
        self.assertEqual(
            QueryEnvironment(fixture("case_sparse_initial.json")).initial_status(),
            ("partial_answer", "sparse_or_incomplete"))
        self.assertEqual(
            QueryEnvironment(fixture("case_no_evidence.json")).oracle_status(),
            ("stop", "no_available_evidence"))


if __name__ == "__main__":
    unittest.main()