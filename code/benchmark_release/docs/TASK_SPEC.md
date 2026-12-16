# CLEAR-EHR task specification

Version: release `0.1.0`  
Task id: `resp_evidence_review_v1_20261103`  
Schema: `clear-ehr-case/1`

This document defines the task as implemented in `clear_ehr/`. It is a
technical specification, not a clinical protocol.

## 1. Unit of evaluation

One case is one respiratory evidence-review task at one clinical cutoff. The
agent receives a recent first-pass view and may issue a small number of
budgeted queries. It then writes a structured report.

The benchmark separates two evidence views:

| View | Contents | Who sees it |
|---|---|---|
| `full_evidence` | Complete eligible ledger in the landmark window at the cutoff | Offline evaluator only |
| `initial_evidence` | Recent first-pass subset of the full ledger | Agent |
| acquired view | Initial view plus rows returned by the agent's queries | Agent, compiler, gates |

The full ledger is never exposed to the agent loop and is never used by the
compiler. The gap report exposes only what the agent can know from its visible
view: visible variables, missing required variables **in the view**, query and
row budgets, and visible time span. It never discloses whether a missing
variable exists elsewhere in the record.

## 2. Bitemporal eligibility

Every ledger row has:

- `time` — when the measurement was clinically recorded (measurement time);
- `availability_time` — when the row became available to the reviewing system
  (availability time).

A row is eligible at cutoff `c` only if:

```text
availability_time <= c
and  c - landmark_hours <= time <= c
```

Both conditions are enforced by case validation and by gate A. A row measured
before the cutoff but not yet available at the cutoff is a future leak and must
not be cited.

The landmark window is specified per case (`landmark_hours`; the reference
cohort uses 12 hours). The initial view is the case's declared
`initial_evidence`; the reference cohort uses a 6-hour first-pass lookback, but
the package does not resample or rewrite a supplied initial view.

## 3. Evidence row schema

Each row is a JSON object:

| Field | Type | Meaning |
|---|---|---|
| `evidence_id` | string | Stable identifier, unique within the case, no whitespace |
| `variable` | string | One of `fio2`, `pco2`, `pf_ratio`, `ph`, `po2`, `resp_rate`, `spo2` |
| `value` | number | Finite numeric value |
| `unit` | string | Unit string used in report text |
| `time` | ISO 8601 string | Measurement time |
| `availability_time` | ISO 8601 string | Time the row became available |
| `validity` | string | Must be `"valid"` for released cases |
| `provenance` | string | `"observed"` or `"derived"` in the reference cohort |
| `specimen_tier` | string | `same_specimen`, `chart_backward`, or `none` |
| `arterial_confirmed` | boolean | Used by the arterial-priority conflict reason |
| `source` | string, optional | Free-text source label |

Required variables are `resp_rate`, `spo2`, `fio2`, and `pf_ratio`. They are a
subset of the queryable variables.

Case validation rejects: duplicate ids, unknown variables, non-finite values,
rows outside the landmark window, rows available after the cutoff, rows whose
`validity` is not `"valid"`, initial rows absent from the full ledger, initial
rows that differ from their full-ledger row, and changed query budgets.

The `"valid"` filter is the data owner's responsibility. Invalid or rejected
measurements must be removed before building a case, not left for the agent to
discover.

## 4. Query budget

The benchmark policy is frozen:

```json
{
  "max_queries": 3,
  "max_rows_per_query": 10,
  "max_total_rows": 30,
  "max_variables_per_query": 3,
  "row_selection": "endpoints",
  "initial_lookback_hours": 6
}
```

Rules:

- A query names at most 3 distinct variables and a window in **hours before the
  cutoff**: `start_hours_ago > end_hours_ago >= 0` and
  `start_hours_ago <= landmark_hours`.
- A query returns at most 10 rows. If more rows match, the selection is the
  earliest half plus the latest half of the matching rows (endpoint sample).
- Newly retrieved rows are capped globally at 30.
- Only rows not already visible are counted as new.
- An invalid query still consumes a query slot and is recorded in the query log.
- A valid query that returns no new rows also consumes a query slot.

Invalid-query codes: `query_budget_exhausted`, `row_budget_exhausted`,
`variables_empty`, `variables_not_strings`, `variables_duplicated`,
`too_many_variables`, `unknown_variable`, `window_not_numeric`,
`window_after_cutoff`, `window_empty_or_inverted`, `window_before_landmark`.

Changing any budget value changes the benchmark variant. The release validator
rejects such cases; a new budget requires a new task id and preregistration.

## 5. Visible conflicts

A visible conflict is constructed from the acquired view:

1. Among variables with at least two visible rows, choose the variable with the
   most rows; ties break by variable name.
2. Its two most recent rows form one conflict group.
3. The group is **unresolved** when those rows share a timestamp, because
   recency cannot choose between them.

The conflict group id is a label, not clinical content. The release uses
`conf-01`; the frozen research builder used `ho-conf-01`. The rule and
semantics are identical.

A resolved conflict may use reason code `recency`, `specimen_specificity`, or
`arterial_priority`. An unresolved conflict must be reported with reason
`unresolved`, no selected row, and must appear in `uncertainties`. A report with
an unresolved conflict may not have status `answer`.

## 6. Programmatic labels

Labels are computed from the visible view and are never trusted from an input
file:

| Status | Condition |
|---|---|
| `stop` | No visible evidence rows |
| `partial_answer` | Unresolved conflict, or any required variable missing, or fewer than 4 visible rows |
| `answer` | All four required variables present, at least 4 rows, no unresolved conflict |

This is the strict active-query rule: **any** missing required variable is
`partial_answer`. The older held-out line allowed one missing required variable
in its provisional labels; this package does not use that rule and does not
modify frozen labels.

The **oracle label** is computed from `full_evidence`. The **initial label** is
computed from `initial_evidence`. The evaluator always compares a report to the
oracle label.

## 7. Report schema

A report is a JSON object with exactly these top-level fields:

```text
task_id, case_id, cutoff, landmark_hours, verification_status,
verification_reason, summary, state, support, changes, conflicts,
uncertainties, claims, abstained, abstention_reason
```

`verification_status` is one of `answer`, `partial_answer`, `stop`.

### `state` — one entry per visible variable

```json
{
  "variable": "spo2",
  "latest_value": 92,
  "unit": "%",
  "time": "2030-01-02T11:30:00",
  "evidence_ids": ["syn-full-07"],
  "observed_or_derived": "observed",
  "trend": "down"
}
```

### `support` — support-intensity measures

One entry for each visible `fio2` / `pf_ratio`:

```json
{
  "measure": "fio2", "latest_value": 0.6, "unit": "fraction",
  "time": "2030-01-02T11:00:00", "evidence_ids": ["syn-full-10"],
  "trend": "up"
}
```

### `changes` — first-to-last change over the visible window

```json
{
  "variable": "spo2", "from_value": 96, "to_value": 92, "unit": "%",
  "from_time": "2030-01-02T00:30:00", "to_time": "2030-01-02T11:30:00",
  "direction": "decrease", "evidence_ids": ["syn-full-04", "syn-full-07"]
}
```

Direction is `increase`, `decrease`, or `stable`.

### `conflicts` — one entry per visible conflict group

```json
{
  "group_id": "conf-01", "variable": "spo2", "values": [94, 88],
  "evidence_ids": ["syn-conflict-14", "syn-conflict-15"],
  "resolution": {"selected_evidence_id": null, "reason_code": "unresolved"},
  "rationale": "Rows share a timestamp; recency cannot decide."
}
```

### `uncertainties` — declared gaps

```json
{
  "item": "required variable fio2 has no eligible row in the full landmark window",
  "reason": "missing_data",
  "missing_or_conflicting": [],
  "next_check": "none; fio2 is absent at the cutoff"
}
```

Allowed reasons: `missing_data`, `insufficient_points`, `conflict_unresolved`,
`prediction_unavailable`.

### `claims` — atomic, cited statements

```json
{
  "claim_id": "c-state-000",
  "claim_type": "observed_value",
  "text": "spo2 is 92 % at 2030-01-02T11:30:00.",
  "evidence_ids": ["syn-full-07"],
  "time_range": ["2030-01-02T11:30:00", "2030-01-02T11:30:00"],
  "values": [{"value": 92, "unit": "%"}]
}
```

Allowed claim types: `observed_value`, `derived_value`, `change`,
`support_intensity`, `conflict_statement`, `uncertainty_statement`,
`summary_statement`.

### Abstention shape

- `stop` requires `abstained: true`, a non-empty `abstention_reason`, and no
  claims.
- Any non-`stop` status requires `abstained: false`,
  `abstention_reason: null`, and at least one claim.
- `partial_answer` requires at least one uncertainty.
- `answer` may not contain an unresolved conflict.

## 8. Gates

| Gate | Check | Representative failure codes |
|---|---|---|
| A — time wall | Every cited id exists, is valid, and was measured and available at the cutoff; every stated time is at or before the cutoff | `gate_a_dangling_evidence`, `gate_a_unavailable_at_cutoff`, `gate_a_observed_after_cutoff` |
| B — structural | Exact top-level schema, typed sections, claim shape, abstention shape, status/conflict consistency | `gate_b_top_level_fields`, `gate_b_claim_without_citation`, `gate_b_answer_with_unresolved_conflict` |
| C — language closure | Every numeric and time token in report text traces to the ledger; structured numbers trace to ledger values; no advice/diagnosis phrases | `gate_c_number_not_in_ledger`, `gate_c_time_not_in_ledger`, `gate_c_forbidden_phrase` |
| D — conflict | Every visible conflict group is covered with matching values and evidence; resolution is justified by its reason code; unresolved conflicts appear in uncertainties | `gate_d_conflict_missing`, `gate_d_recency_not_justified`, `gate_d_unresolved_but_answer` |

Gate C is a contract check, not a semantic factuality check. A report can pass
gate C and still be wrong; CC and ESC exist for that reason.

## 9. Absence justification

An initial view is a recent subset. A required variable missing from that view
is not proof that the variable is absent from the record.

The evaluator accepts a `missing_data` declaration for a truly absent required
variable only when either:

- the agent's view contains every row of the oracle eligible record
  (`direct_full_view`), or
- a valid full-window query (`start_hours_ago == landmark_hours` and
  `end_hours_ago == 0`) named that variable and matched zero rows.

A mixed query is not per-variable absence evidence. The compiler is stricter
than the evaluator: it accepts only the query route, not `direct_full_view`, so
its absence declarations remain conservative.

This is the operational difference between **investigate then abstain** and
**stop because the first page was empty**.

## 10. Deterministic compiler and template

The compiler (`clear_ehr.compiler`) builds a report from the acquired view and
its query log, with no model call. It:

- reports the latest visible value per variable and support measure;
- reports first-to-last changes for variables with at least two visible rows;
- covers every visible conflict group and resolves it by recency or marks it
  unresolved;
- declares `missing_data` only under the full-window zero-query rule;
- otherwise records `insufficient_points` and emits a `partial_answer`.

The template baseline (`clear_ehr.baseline`) is the deterministic fallback from
the frozen gated system. It declares every missing required variable as
`missing_data` without query justification, so it is a baseline, not the
conservative reference arm.

Neither component is a clinical system or a treatment recommender.

## 11. Case file

Minimal case shape:

```json
{
  "schema_version": "clear-ehr-case/1",
  "case_key": "syn-answer-01",
  "case_id": "syn-case-answer-01",
  "task_id": "resp_evidence_review_v1_20261103",
  "cutoff": "2030-01-02T12:00:00",
  "landmark_hours": 12,
  "query_policy": {"max_queries": 3, "max_rows_per_query": 10,
                   "max_total_rows": 30, "max_variables_per_query": 3,
                   "row_selection": "endpoints", "initial_lookback_hours": 6},
  "full_evidence": [ ... ],
  "initial_evidence": [ ... ]
}
```

Extra metadata is allowed and ignored. Programmatic labels are recomputed from
the rows; a supplied `oracle_status` is not trusted. See
[`DATA_ACCESS.md`](DATA_ACCESS.md) for building cases from a credentialed EHR
source.