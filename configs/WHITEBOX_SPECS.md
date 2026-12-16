# CLEAR-EHR white-box specification extract

**Output label: post-hoc diagnostic.** Generated from the frozen repository code and stored artifacts on 2026-12-11. No model call, no GPU, no frozen-file write.

This document answers the JBI Phase-1 extraction request: runtime gate routing, cohort and variable mapping, exact algorithmic rules, and verbatim prompt/schema blocks.

## 1. Runtime Gate C routing verification

**Requested check.** In the live accept/fallback branch, did the pipeline test
each per-gate flag, or the evaluator's aggregate `gates_abc_clean` summary?

**Finding.** The runtime branch tests individual `GateResult.passed` flags.
The aggregate summary is computed only by the offline evaluator and is never
read by `run_gated`. The summary contains a subcode-matching defect: it tests
gate names and three full gate function names, but actual failures carry
subcodes such as `gate_c_number_not_in_ledger`, so a Gate C subcode failure can
leave the summary `True`. That defect does **not** reach runtime acceptance.

Runtime source (`systems_v4_20261105.py`, `run_gated`):

````python
model_gates = run_gates(case, model_obj)
triggered = [result.gate for result in model_gates if not result.passed]
...
if model_obj is not None and all_passed(model_gates):
    ... final_source="model" ...
template_obj = template_response(case)
template_gates = run_gates(case, template_obj)
if all_passed(template_gates):
    ... final_source="template", fallback_applied=True ...
````

`all_passed` is `all(result.passed for result in results)`. Each `GateResult`
is produced by the gate functions with its own `passed` boolean. No branch
references `evaluation.gates_abc_clean`, `gate_codes`, or any summary object.

Offline evaluator source (`evaluate_query_20261105_02.py`), the defective
aggregate:

````python
for result in gate_results:
    code = getattr(result, "code", None) or getattr(result, "gate", None)
    passed = bool(getattr(result, "passed", False))
    gate_codes.append({"gate": code, "passed": passed})
    if not passed and code in ("A", "B", "C", "gate_a_time_wall",
                               "gate_b_structural", "gate_c_language_closure"):
        gates_abc_clean = False
````

The tuple does not contain the subcodes actually emitted by the gates (for
example `gate_c_number_not_in_ledger`, `gate_a_dangling_evidence`,
`gate_b_parse_failure`). Among the stored artifacts, the defect is observable
in the ungated `D_initial` arm, whose final object is the model draft and whose
stored `evaluation.gate_codes` therefore expose the model's own per-gate
results: **15 / 88**
parsed Formal `D_initial` drafts have a failing Gate C subcode while the stored
aggregate `gates_abc_clean` is `True` (all are
`gate_c_number_not_in_ledger`). `D_initial` is not runtime-gated, so this
demonstrates the evaluator defect without affecting acceptance.

**Cross-check of stored gated outputs.** For the gated arms, the first four
stored `gate_results` are the model-draft gates; template gates, when present,
are appended after them. The table counts parsed drafts (`model_obj` present),
accepted model reports (`final_source == "model"`), and the two requested
inconsistency counts.

| Cohort | Arm | Records | Parsed drafts | Accepted model | Accepted with per-gate C fail | Parsed with per-gate C fail | Parsed C fail but aggregate summary True |
|---|---|---|---|---|---|---|---|
| Formal | Q_agent | 100 | 90 | 71 | 0 | 18 | 18 |
| Formal | Q_nogap | 100 | 90 | 71 | 0 | 19 | 19 |
| Formal | E_initial | 100 | 88 | 73 | 0 | 15 | 15 |
| Formal | D_initial | 100 | 88 | 88 | 15 | 15 | 15 |
| Replication | Q_agent | 100 | 89 | 69 | 0 | 20 | 20 |
| Replication | E_initial | 100 | 85 | 61 | 0 | 24 | 24 |

**Critical count requested.** In both cohorts, the number of accepted model
reports whose aggregate summary is `True` while the same draft has a per-gate
Gate C failure is **0 of 71 accepted model reports (0 of 100 episodes; Formal Q-agent)** and
**0 of 69 accepted model reports (0 of 100 episodes; Replication Q-agent)**. The count is zero because the
runtime rejects any draft with a failing per-gate result. The `D_initial` row is
an ungated diagnostic arm: its accepted drafts are direct model objects, so its
Gate C failures are visible there by design and are the evidence for the
evaluator-summary defect, not runtime acceptance. The parsed drafts that
the defective aggregate would have called clean (Formal Q-agent
18;
Replication Q-agent
20) were
all routed to the fallback template at runtime. This is direct behavioural
evidence that the live path used per-gate flags, not the aggregate.

**Scope note.** The stored final-object `evaluation.gates_abc_clean` is `True`
for all 100 Q-agent rows in both cohorts because the final object after fallback
is the gate-clean template. It must not be interpreted as the model draft's gate
status. The draft status is in `gate_results` / the ungated `D_initial`
`evaluation.gate_codes`.


## 2. MIMIC-IV v3.1 cohort and variable mapping

### 2.1 Source, base cohort, and split

- Substrate: MIMIC-IV **v3.1** (`/root/autodl-tmp/mimic_data/mimic-iv-3.1`),
  transformed into the hardened landmark release
  `/root/autodl-tmp/mimic_processed/landmark_v4_hardened_20260918_02`.
- Base cohort (`extract_mimic.py`): merge `icu/icustays` with
  `hosp/admissions` and `hosp/patients`; keep `anchor_age >= 18`; sort by
  `subject_id, admittime, intime` and keep the **first ICU stay per subject**.
- Landmark samples (`build_landmark_dataset.py`): cross join every stay with
  `landmark_hours in {6, 12, 24}`; `cutoff = intime + landmark_hours`;
  `sample_id = stay_id + "_" + landmark_hours`.
- Observed event window: `charttime >= intime` and `charttime <= outtime` and
  `charttime <= intime + 24 h`; storetime/availability is additionally bounded
  by the sample cutoff in the hardened builder. Rows with missing storetime, or
  storetime after cutoff, or charttime after cutoff, are excluded.
- Split (`split_metadata`): calendar interval derived from `anchor_year_group`
  plus `intime.year - anchor_year`.
  - `temporal_test` if the lower bound is `>= 2017`;
  - `validation` if the upper bound is `< 2017` and
    `subject_id.hash(seed=42) % 5 == 0`;
  - `train` otherwise under the earlier interval;
  - `split_uncertain` on overlap; retained but excluded from analysis.
- Unit/P/F hardening: `unit_policy_v2_item_magnitude_fio2` plus two-tier P/F
  (`pf_construction.build_pf`). The fail-closed recorded-unit policy is retained
  as sensitivity arm B in `pf_policy_arms.parquet`, which is not a consumer
  input.

### 2.2 Variable table (exact itemids, units, bounds, specimen rule)

| Variable | Source | Itemid(s) | Recorded/expected unit | Published unit | Plausibility screen | Normalization | Specimen rule |
|---|---|---|---|---|---|---|---|
| resp_rate | chartevents | 220210 | insp/min | breaths/min | [1.0, 100.0] | identity | none; chartevents only |
| spo2 | chartevents | 220277 | % | % | [1.0, 100.0] | identity | none; chartevents only |
| fio2 (chart) | chartevents | 223835 | dictionary unit unresolved | fraction | [0.21, 1.0] | percent_to_fraction when recorded % 21-100; item band when unit missing | chart FiO2; P/F Tier B fallback |
| fio2 (blood gas) | labevents | 50816 | % | fraction | [0.21, 1.0] | percent_to_fraction 20<v<=100; identity 0.2<v<=1 | same-specimen FiO2; P/F Tier A |
| po2 | labevents | 50821 | mm Hg | mmHg | [1.0, 1000.0] | identity | specimen metadata attached; observed po2 not specimen-filtered |
| pco2 | labevents | 50818 | mm Hg | mmHg | [1.0, 250.0] | identity | no specimen filter |
| ph | labevents | 50820 | units | unitless | [6.0, 8.0] | identity | no specimen filter |
| pf_ratio | derived | po2 / fio2 | mm Hg | mmHg | [1.0, 1500.0] | po2/fio2 | Tier A same-specimen arterial; Tier B chart backward 4h |

**Important provenance distinction.** All observed `po2`, `pco2`, and `ph`
rows are published without a specimen filter. Specimen classification is
attached to blood-gas rows, and it is used to restrict the **po2 input of the
derived P/F ratio** to `confirmed_arterial_recorded_type`. It does not remove a
venous/capillary `po2` row from the observed evidence ledger. `fio2` is the only
variable with two sources (chart `223835` and same-specimen blood gas `50816`).

### 2.3 FiO2 unit policy v2 (exact bands)

| Item | Condition | Transform / outcome |
|---|---|---|
| 223835 | valueuom missing **and** `0.2 < v <= 1` | fraction identity |
| 223835 | valueuom missing **and** `20 <= v <= 100` | percent to fraction (`v/100`) |
| 223835 | valueuom missing **and** `1 < v < 20` | rejected: suspected O2 flow |
| 223835 | valueuom `%` and `21 <= v <= 100` | percent to fraction |
| 223835 | valueuom `fraction` and `0.21 <= v <= 1` | fraction identity |
| 50816 | `20 < v <= 100` | percent to fraction |
| 50816 | `0.2 < v <= 1` | fraction identity |
| any other value | — | rejected by the band |

The published SQL stores FiO2 as a percentage; this pipeline stores a fraction,
so the `0.2 < v <= 1` band is an identity transform. The frozen `RANGES['fio2']`
screen `(0.21, 1.0]` is applied after the item band. The boundary residue at
exactly 20 is recorded, not worked around. Under the fail-closed v1 policy, a
missing unit is rejected; the FiO2 item bands are the only item-level magnitude
relaxations, and the `50816` band applies even when a unit is recorded.

### 2.4 P/F construction (exact two-tier rule)

````text
Tier A  same_specimen_bg
  input po2: valid_mask, specimen_status == "confirmed_arterial_recorded_type",
             specimen_id not null,
             specimen_storetime <= cutoff and specimen_charttime <= cutoff
  FiO2: itemid 50816, valid_mask, joined on
        (sample_id, subject_id, hadm_id, specimen_id)
  P/F = po2 / fio2
  availability_time = max(po2_storetime, fio2_storetime, specimen_storetime)
  determinism: sort by po2_event_id/time/storetime/raw_row and
               fio2_time/storetime/raw_row; keep first row per po2 event

Tier B  chart_backward_4h (only if Tier A has zero candidates for that po2)
  FiO2: itemid 223835, valid_mask, same stay_id, at or before po2_time,
        within 4 hours (inclusive); polars join_asof backward
  P/F = po2 / fio2
  availability_time = max(po2_storetime, fio2_storetime, specimen_storetime)

Both tiers: 1 <= P/F <= 1500 mmHg; otherwise invalid.

````

Tier A is the priority whenever a same-specimen blood-gas FiO2 exists for a
confirmed arterial po2. Tier B is a fallback, never a replacement. The 4-hour
tolerance and backward direction follow MIT-LCP `bg.sql`; the join is tightened
to `stay_id`.

### 2.5 Specimen classification vocabulary

`attach_specimens` groups itemid `52033` by
`(subject_id, hadm_id, specimen_id)` and assigns, in priority order:

1. `missing_specimen_identity` — any key null;
2. `unmatched_specimen_identity` — no type record;
3. `missing_type_value` — a null/empty type value;
4. `conflicting_types` — more than one distinct type;
5. `missing_type_time` — charttime or storetime missing;
6. `nonarterial_type` — type is not exactly `ART.`;
7. `confirmed_arterial_recorded_type` — exactly and only `ART.`.

Only status 7 is accepted for the P/F po2 input. For FiO2, blood-gas `50816`
joins on the specimen key; chart `223835` joins on `stay_id`. The specimen
classification clock must itself be available at the cutoff.

### 2.6 Active-query cohort selection

**Candidate filter (both cohorts).** Rows from `landmark_samples.parquet` with
`split == "temporal_test"` and `evidence_status == "evidence_present"`; exclude
all stays and samples listed in the r4 development index, and all subjects,
stays, and samples in the frozen 60-case held-out index and the two
query-development cohorts. Formal uses seed `qformal_scan_20261105_01`;
replication uses seed `qrep_scan_20261107_01` and additionally excludes all
subjects, stays, and samples in the entire formal cohort.

**Ordering and one-per-subject rule.** Sort eligible subjects by
`sha256("<seed>|<subject_id>")`, take the first `SCAN_N = 1200`, and keep one
landmark sample per subject. The target hour is
`HOURS[int(sha256("<seed>|<subject_id>"), 16) % 3]`; if that hour is absent for
the subject, take the first available group.

**Quotas (exact).**

| Cohort | Stratum | Quota | Hour target 6/12/24 |
|---|---|---|---|
| Formal | recoverable_answer | 36 | 12/12/12 |
| Formal | absent_partial | 36 | 12/12/12 |
| Formal | empty_recoverable | 6 | 1/1/4 |
| Formal | empty_partial | 4 | 1/1/2 |
| Formal | initial_answer | 18 | 6/6/6 |
| Replication | recoverable_answer | 36 | 12/12/12 |
| Replication | absent_partial | 36 | 12/12/12 |
| Replication | initial_answer | 18 | 6/6/6 |
| Replication | rare_combined | 10 | 2/2/6 |

- Initial lookback: `min(6, max(3, landmark_hours // 2))` → 3 h for L=6,
  6 h for L=12, 6 h for L=24.
- Formal achieved: 100 cases; strata
  recoverable 36, absent 36, empty_recoverable 6, empty_partial 4,
  initial_answer 18. Replication achieved: 100
  cases; recoverable 36, absent 36, initial_answer 18, rare_combined 10
  (composition: 1
  empty_recoverable + 9
  empty_partial).
- Achieved hour totals are 32 / 32 / 36 (6 h / 12 h / 24 h) in **both**
  cohorts; the formal hour×stratum table below sums to these totals.
- Formal scan counts: recoverable 153, absent 808, empty_recoverable 7,
  empty_partial 64, initial_answer 168; exclusions 90 subjects / 98 stays /
  102 samples; eligible subjects before the 1200 cap: 25,343.
- Replication scan counts: recoverable 128, absent 816,
  empty_recoverable 1, empty_partial 69, initial_answer 186; exclusions
  190 subjects / 198 stays / 202 samples; eligible subjects before the 1200
  cap: 25,243; selected subjects are 100 unique and patient-disjoint.
- Case-level oracle labels: 60 answer /
  40 partial in Formal;
  55 answer /
  45 partial in Replication.
  Labels are programmatic `status_v2` labels, not clinical signoff.

**Formal hour × stratum counts.**

| Hour | Stratum | n |
|---|---|---|
| 6 | recoverable_answer | 12 |
| 6 | absent_partial | 12 |
| 6 | empty_recoverable | 1 |
| 6 | empty_partial | 1 |
| 6 | initial_answer | 6 |
| 12 | recoverable_answer | 12 |
| 12 | absent_partial | 12 |
| 12 | empty_recoverable | 1 |
| 12 | empty_partial | 1 |
| 12 | initial_answer | 6 |
| 24 | recoverable_answer | 12 |
| 24 | absent_partial | 12 |
| 24 | empty_recoverable | 4 |
| 24 | empty_partial | 2 |
| 24 | initial_answer | 6 |

**Replication hour × stratum counts.**

| Hour | Stratum | n |
|---|---|---|
| 6 | recoverable_answer | 12 |
| 6 | absent_partial | 12 |
| 6 | initial_answer | 6 |
| 6 | rare_combined | 2 |
| 12 | recoverable_answer | 12 |
| 12 | absent_partial | 12 |
| 12 | initial_answer | 6 |
| 12 | rare_combined | 2 |
| 24 | recoverable_answer | 12 |
| 24 | absent_partial | 12 |
| 24 | initial_answer | 6 |
| 24 | rare_combined | 6 |

**Query budget (both cohorts).** `max_queries=3`, `max_rows_per_query=10`,
`max_total_rows=30`, `max_variables_per_query=3`,
`row_selection="endpoints"`. Every query, including an invalid query, consumes
one query slot. The queries are time-indexed as
`[cutoff - start_hours_ago, cutoff - end_hours_ago]`, with
`0 <= end_hours_ago < start_hours_ago <= landmark_hours`.


## 3. Algorithmic rules and side-by-side comparison

### 3.1 T-fixed

````text
T-FIXED(env):
  chunks = (["resp_rate", "spo2", "fio2"],
            ["pf_ratio", "pco2", "ph"],
            ["po2"])
  for chunk in chunks:
      if len(env.query_log()) >= env.max_queries: break
      env.query(chunk, env.landmark_hours, 0)   # window [c-L, c]
  view = env.report_case()
  return run_template(view)

Observation: the variable subsets do not change with L in {6, 12, 24}.
Only the window length changes: every query is [c-L, c] for the case's L.

````

### 3.2 T-rule

````text
T-RULE(env):
  report = env.gap_report()
  missing = report["missing_required_in_view"]          # REQUIRED_VARS order
  for chunk in chunks(missing, size=3):
      if budget exhausted: return log
      env.query(chunk, env.landmark_hours, 0)           # full window [c-L, c]

  report = env.gap_report()
  still_missing = set(report["missing_required_in_view"])
  need_history = [v for v in REQUIRED_VARS
                  if v in report["visible_variables"]
                  and v not in report["required_with_ge2_points"]
                  and v not in still_missing]
  for chunk in chunks(need_history, size=3):
      if budget exhausted: return log
      env.query(chunk, env.landmark_hours, 0)

  if budget remains:                                     # at most one query left
      env.query(["resp_rate"], env.landmark_hours, 0)
  view = env.report_case()
  return run_template(view)

All T-rule queries are full-window [c-L, c], not staged sub-intervals.

````

### 3.3 Planner gap report: Q-agent vs Q-nogap

The planner payload always contains:
`task_id`, `case_id`, `cutoff`, `landmark_hours`, `initial_lookback_hours`,
`visible_evidence`, `visible_variables`, `required_variables`,
`visible_earliest_time`, `visible_latest_time`, `visible_span_hours`,
`queries_remaining`, `new_rows_remaining`, `max_variables_per_query`, and
`query_history`.

With `include_gap=True` (Q-agent), the payload additionally contains
`gap_report` and the user text says “当前证据视图、缺口报告和查询历史”. The
`gap_report` object contains:
`n_visible_rows`, `visible_variables`, `required_variables`,
`missing_required_in_view`, `required_with_ge2_points`,
`required_with_1_point`, `visible_earliest_time`, `visible_latest_time`,
`visible_span_hours`, `conflict_groups_in_view`,
`unresolved_conflict_groups_in_view`, `queries_used`, `queries_remaining`,
`new_rows_used`, `new_rows_remaining`, `max_variables_per_query`,
`earlier_window_available`, `initial_lookback_hours`, `landmark_hours`, and
`hint`.

With `include_gap=False` (Q-nogap), the entire `gap_report` key is absent and
the phrase “、缺口报告” is absent; the summary fields repeated outside the gap
report remain visible. The no-gap planner can still see budget, visible
variables, required variables, time span, and query history. It cannot see the
precomputed missing/`>=2` point classification, conflict counts, or the
explanatory hint. Existence of a missing variable anywhere in the record is
never exposed in either variant.

### 3.4 Fallback template vs deterministic compiler

| Dimension | Fallback template | Deterministic compiler | Consequence |
|---|---|---|---|
| Construction | Deterministic Python function | Deterministic Python function | No model call in either arm |
| Missing required variable | Declared `missing_data` unconditionally whenever the variable has no row in the visible view | Declared `missing_data` only if a stored full-window query requested the variable and that query's **total** `n_matched == 0`; otherwise `insufficient_points` | The template asserts absence; the compiler requires query-log evidence |
| Absence justification | Accepted by the evaluator when the view is the direct full oracle view, or when a full-window query matched zero rows for that variable | Same evaluator rule; the compiler emits the needed declaration only when its own full-window-zero rule fires | Identical evaluator; different declaration logic |
| Status | `stop` if no rows; `partial_answer` if unresolved conflict, any missing required variable, or fewer than 4 rows; otherwise `answer` | `stop` if no rows; `partial_answer` if unresolved conflict, any required variable absent from the view, or fewer than 4 rows; otherwise `answer` | The status rule is identical. The difference is the absence *reason*: the template emits `missing_data`, the compiler emits `insufficient_points` unless a full-window zero-row query licenses absence |
| Changes | For every visible variable with >=2 rows: first vs last visible row | For every visible variable with >=2 rows: first vs last visible row | Identical generation; both are visible-view first/last, not necessarily oracle full-window first/last |
| Conflicts | For every visible conflict group: members sorted by (time, id); same timestamp -> unresolved/null; otherwise latest by recency | For every visible conflict group: members sorted by (time, id); same timestamp -> unresolved/null; otherwise latest by recency | Identical visible-view rule |
| Gate A/B/C output | Always passes the frozen gates on the constructed object | Always passes the frozen gates on the constructed object | Both are gate-clean by construction |
| T-full (oracle view, no query log) | 100/100 CC: every truly absent required variable is declared `missing_data` and the evaluator accepts the direct full view | 60/100 CC: the 40 truly-absent-variable cases become `insufficient_points` because there is no full-window zero-row query to license `missing_data`; evaluator marks undeclared absence | All 40 compiler failures are absence-only; verified in `posthoc_metrics.json` |

Compiler full-window-zero rule:

````text
FULL_WINDOW_ZERO(query_log, variable, landmark_hours):
  for item in query_log:
      if not item.ok: continue
      if item.start != landmark_hours or item.end != 0: continue
      if variable not in item.variables: continue
      if item.n_matched == 0: return True
  return False

The compiler checks the query's TOTAL matched count, not a per-variable
breakdown. A mixed query that requested several variables and returned rows
for another variable cannot license per-variable absence.

````

**Verified T-full accounting.** Stored T-full template CC is
100/100. The compiler run on the same
oracle full view with an empty query log reaches CC
60/100, ESC
60/100. The
40 failures have failure field(s)
`absence_ok` only
(`all_failures_absence_only = True`);
each is a truly absent required variable that the template declares
`missing_data` and the compiler leaves as `insufficient_points`. This is a
compiler-limitation diagnostic, not a reporter-quality comparison.

### 3.5 Fixed 10-row endpoint sampling

````text
SELECT(matched):
  matched.sort(key=(time, evidence_id))
  cap = min(max_rows_per_query,
            max(0, max_total_rows - total_new_rows))
  if len(matched) <= cap: return matched
  head = cap // 2
  tail = cap - head
  selected = matched[:head]
  for row in matched[-tail:]:
      if row.evidence_id not in selected_ids:
          selected.append(row)
  return selected

For cap=10: the 5 earliest and the 5 latest rows; if head/tail overlap,
the overlap is de-duplicated and the return is shorter than 10.
New rows are then filtered against the already-visible set, and the total
new-row budget is applied. A crowded window is therefore not a time-truncated
head: both endpoints are represented.

````

### 3.6 Visible conflict-group construction

````text
BUILD_CONFLICT(rows):
  group rows by variable
  repeated = variables with >= 2 rows
  if none: return []
  variable = max by (count, then variable name ascending)
  ordered = rows of variable sorted by (time, evidence_id)
  members = last two rows
  if members are the same evidence id: return []
  return one group:
      group_id = "ho-conf-01"
      variable = variable
      evidence_ids = [members[0].id, members[1].id]
      values = [members[0].value, members[1].value]
      unresolved_by_recency = (members[0].time == members[1].time)

The visible group is rebuilt from the acquired view at every step. The oracle
group is rebuilt from the full oracle ledger by the same function.

````

### 3.7 Query validation

A query is rejected (and still consumes a query slot) when: the query budget or
row budget is exhausted; variables are not a nonempty list of distinct strings;
more than 3 variables; any variable outside
`fio2, pco2, pf_ratio, ph, po2, resp_rate, spo2`; the window is non-numeric,
has `end < 0`, has `start <= end`, or has `start > landmark_hours`. Empty
results consume a query. Rows are selected by the endpoint rule above, then
filtered to new evidence ids and truncated to the remaining total-row budget.

### 3.8 Endpoints and the two reference endpoints

- **CC (primary):** status equals the spec-consistent oracle three-state label;
  every available required variable is cited and its state entry cites the
  visible latest row with matching value and time; every truly absent required
  variable is declared `missing_data` and justified (direct full view or a
  full-window zero-row query); no available required variable is falsely
  declared absent; Gates A/B/C are clean.
- **ESC (secondary):** CC plus oracle conflict coverage (each oracle group is
  covered by a report conflict with the same variable and an evidence-id
  superset) plus full-window required-variable change fidelity (report
  from/to equals oracle full-window first/last) and no spurious required-var
  changes.
- The two endpoints are reported separately and are not collapsed.

### 3.9 Verified Phase-2 values referenced here

- Replication T-fixed: CC 74/100
  (0.6463-
  0.8160 Wilson),
  ESC 58/100,
  latest-state view complete
  74/100,
  same-view compiler CC
  32/100.
- 100% fallback replay: Formal CC 92/100,
  ESC 9/100; Replication CC
  95/100, ESC
  19/100.
- Q-compiler ESC failure decomposition: Formal
  91 failures
  ({'both': 22, 'cc_prerequisite': 9, 'change_only': 51, 'conflict_only': 9}); Replication
  81 failures
  ({'both': 24, 'cc_prerequisite': 5, 'change_only': 51, 'conflict_only': 1}).
  Every wrong-change instance is `i_unqueried_early`; there are zero
  endpoint-cap drops and zero spurious changes in both cohorts.
- All values above are recomputed from stored artifacts by
  `scripts/jbi_posthoc/run_posthoc_diagnostics.py`; the machine checks are in
  `posthoc_metrics.json`.


## 4. Verbatim prompts and target JSON schema

All blocks below are imported from the frozen modules and inserted without
rewording. Sentinel strings are part of the prompt and must remain.

### 4.1 Reporter (final report) prompt

`PROMPT_VERSION = 'prompt_v4_20261105'`
`TASK_SENTINEL = 'TASK_SENTINEL_RESP_EVIDENCE_REVIEW_V1_20261103'`
`MAX_PROMPT_TOKENS = 20000`

**System prompt (verbatim):**

````text
你是临床证据复核助手。只依据给定证据账本和截止时间作答；不得使用截止时间之后的信息，不得推断账本中没有的装置、模式、诊断或治疗。只输出一个 JSON 对象，不要 Markdown 代码块，不要额外文字。
````

**User content builder (verbatim source):**

````python
def build_user_content(case, rows, omitted=0):
    payload = public_case(case, rows, omitted)
    ledger = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                        separators=(",", ":"))
    assert "expected_status_programmatic" not in ledger
    return (
        "请完成一次呼吸证据复核。\n"
        f"截止时间：{case['cutoff']}\n"
        f"地标窗口：{case['landmark_hours']} 小时\n"
        "任务：整理近期呼吸状态与呼吸支持强度变化；逐条给出证据；"
        "列出证据冲突及处理；说明仍无法确认的内容；给出三态判断。\n\n"
        "病例与证据账本（JSON）：\n"
        f"{ledger}\n\n"
        f"{CONFLICT_CONTRACT_TEXT}\n\n"
        f"{FORMAT_CONTRACT_TEXT}\n\n"
        f"{SCHEMA_TEXT}\n"
        f"{TASK_SENTINEL}"
    )
````

The ledger payload is
`task_id, case_id, cutoff, landmark_hours, evidence, conflict_groups`; each
conflict group carries `group_id, variable, evidence_ids, members`, and each
member carries `evidence_id, variable, value, unit, time, availability_time,
provenance, specimen_tier, arterial_confirmed, validity`. The ledger never
contains `expected_status_programmatic` or any scoring field.

**Target JSON schema (verbatim `SCHEMA_TEXT`):**

````text
输出必须是一个 JSON 对象，字段如下（不得增删顶层字段）：
{
  "task_id": "resp_evidence_review_v1_20261103",
  "case_id": "<与输入一致>",
  "cutoff": "<与输入一致>",
  "landmark_hours": <与输入一致>,
  "verification_status": "answer|partial_answer|stop",
  "verification_reason": "<为什么选这个状态>",
  "summary": "<2-4 句，不得含未引用数字>",
  "state": [
    {"variable": "<变量>", "latest_value": <数字>, "unit": "<单位>",
     "time": "<ISO8601>", "evidence_ids": ["<id>"],
     "observed_or_derived": "observed|derived",
     "trend": "up|down|stable|insufficient_points"}
  ],
  "support": [
    {"measure": "fio2|pf_ratio", "latest_value": <数字>, "unit": "<单位>",
     "time": "<ISO8601>", "evidence_ids": ["<id>"],
     "trend": "up|down|stable|insufficient_points"}
  ],
  "changes": [
    {"variable": "<变量>", "from_value": <数字>, "to_value": <数字>,
     "unit": "<单位>", "from_time": "<ISO8601>", "to_time": "<ISO8601>",
     "direction": "increase|decrease|stable", "evidence_ids": ["<id>", "<id>"]}
  ],
  "conflicts": [
    {"group_id": "<冲突组 id>", "variable": "<变量>",
     "values": [<数字>, <数字>], "evidence_ids": ["<id>", "<id>"],
     "resolution": {"selected_evidence_id": "<id>|null",
                    "reason_code": "recency|specimen_specificity|arterial_priority|unresolved"},
     "rationale": "<一句理由>"}
  ],
  "uncertainties": [
    {"item": "<无法确认的内容>",
     "reason": "missing_data|insufficient_points|conflict_unresolved|prediction_unavailable",
     "missing_or_conflicting": ["<id>"],
     "next_check": "query ... within cutoff（不得含数字或时间）"}
  ],
  "claims": [
    {"claim_id": "<唯一 id>",
     "claim_type": "observed_value|derived_value|change|support_intensity|conflict_statement|uncertainty_statement|summary_statement",
     "text": "<陈述>", "evidence_ids": ["<id>"],
     "time_range": ["<ISO8601>", "<ISO8601>"],
     "values": [{"value": <数字>, "unit": "<单位>"}]}
  ],
  "abstained": false,
  "abstention_reason": null
}

硬规则：
1. claims 必须是对象数组；每个元素必须有 claim_id、claim_type、text、evidence_ids；
   字符串 claim 一律无效。每个 claim 至少引用一个账本 evidence_id。
   claim_type 只能逐字取 schema 列出的 7 个值之一；变更类必须写 "change"，
   禁止 "change_statement" 或任何变体。
2. state[].latest_value 与 support[].latest_value 必须逐字复制对应 variable/measure
   在账本中 time 最新一行的 value；不得计算、平均、差分、四舍五入或单位换算。
3. 所有数值、单位、时间必须与账本逐字对应；不得做单位换算或四舍五入；
   不得用连字符连接两个数值表示区间。
4. state/support/changes/conflicts 只能使用截止时可得证据；不得引用 cutoff 后证据。
5. 每个 conflicts 组都要覆盖且只覆盖输入给出的组；reason_code 只能取允许值。
   若无法消解，必须 reason_code="unresolved"、selected_evidence_id=null，
   verification_status 不能是 answer，必须在 uncertainties 中说明；
   uncertainty 的 item 必须逐字包含该组 group_id 与 variable，next_check 不得含数字或时间。
6. stop 必须 abstained=true 且给 abstention_reason；partial_answer 必须列 uncertainties；
   answer 不得含未解冲突。
7. 不得给出诊断、治疗建议、处置指令，也不得推断呼吸机模式或氧疗装置。
8. conflicts[].evidence_ids 必须与输入该 conflict group 的 evidence_ids 集合完全一致；
   不得增删、替换成 state/support 里的其他证据 id。
9. selected_evidence_id 必须是该组成员（输入 evidence_ids 之一）或 null；
   不得引用组外证据 id。
10. recency 只有在成员时间可区分、且最新成员唯一时使用；
    时间相同且无其他依据时必须 unresolved。specimen_specificity / arterial_priority
    只有在账本明确支持对应依据时使用，不得编造。

````

**Conflict contract (verbatim `CONFLICT_CONTRACT_TEXT`):**

````text
冲突处理契约（必须逐条遵守）：
- 输入 conflict_groups 每组含 group_id、variable、evidence_ids、members；
  members 给出每个成员的值、单位、时间、availability_time、provenance 等字段。
- 输出 conflicts 必须覆盖每个输入组，group_id 原样使用，不得新增组。
- conflicts[].evidence_ids 必须与输入该组的 evidence_ids 集合完全一致（顺序可不同）。
- selected_evidence_id 只能取该组 evidence_ids 中的 id，或 null；
  不得引用 state/support/changes 中的其他 id。
- reason_code 只能是 recency|specimen_specificity|arterial_priority|unresolved。
- 若 reason_code="unresolved"：selected_evidence_id 必须为 null；
  verification_status 不得为 "answer"；必须在 uncertainties 中列出该组。
- recency 只有成员时间可区分且最新成员唯一时使用；时间相同且无其他依据时必须 unresolved。
- specimen_specificity / arterial_priority 只有在账本明确支持对应依据时使用，不得编造。

合成示例（不是患者数据，仅示范字段关系）：
A) 可消解：组 g-ex-1 的成员 ex-1（时间较早，值 10）与 ex-2（时间较晚，值 12），
   只有 ex-2 是最新：
   {"group_id":"g-ex-1","evidence_ids":["ex-1","ex-2"],
    "resolution":{"selected_evidence_id":"ex-2","reason_code":"recency"}}
   此时 verification_status 可为 answer。
B) 不可消解：组 g-ex-2 的成员 ex-3 与 ex-4 时间相同且无其他依据：
   {"group_id":"g-ex-2","evidence_ids":["ex-3","ex-4"],
    "resolution":{"selected_evidence_id":null,"reason_code":"unresolved"}}
   此时 verification_status 必须为 partial_answer 或 stop，并在 uncertainties 中说明。

````

**Format contract (verbatim `FORMAT_CONTRACT_TEXT`):**

````text
格式契约（必须逐条遵守；违反任一条会被门禁拒绝）：
1. 时间：所有字符串字段里的日期/时间，只能逐字复制账本行的 time 或 availability_time，
   或等于 cutoff；必须写成完整 ISO8601，形如 2026-01-02T08:00:00。
   禁止 HH:MM、HH:MM:SS、中文日期（如 2026年1月2日）、空格分隔、缺秒、只有日期、
   未来时间或自编时间。summary、verification_reason、claims[].text、rationale、
   item、next_check 等所有字符串字段都不得写 HH:MM；门禁会把 08:00 读成数字 08 和 00。
2. 数字：所有正文数字必须逐字复制账本行的 value；禁止差值、均值、范围、比值、
   四舍五入、单位换算、百分比换算。不要写账本中没有的数字，包括数量、次数、时间差。
   禁止用连字符/短横线连接两个数字表示区间；如需区间，写“A 到 B”或分成两句话。
   每个正文数字都要能在账本中找到原文；不要把示例里的数字写进报告。
   顶层 task_id、case_id、cutoff、landmark_hours 按输入原样复制，不受本条限制。
3. support：只在账本存在该 measure 的 evidence 行时输出；
   账本没有 pf_ratio 行时，不得用 po2/fio2 计算，必须省略该 support 项；
   宁可 support 为空数组，也不得添加账本没有的 measure。
4. unresolved 的 uncertainty 固定写法（每个未解冲突一条）：
   {"item":"conflict <group_id> on <variable> is unresolved",
    "reason":"conflict_unresolved",
    "missing_or_conflicting":[<该组全部 evidence_id>],
    "next_check":"query another <variable> measurement within cutoff"}
   item 必须逐字包含输入 group_id 和 variable；
   missing_or_conflicting 必须等于该组 evidence_ids 集合；
   next_check 不得含数字或时间。
5. 其他 uncertainty 的 next_check 也不得含数字或时间；只写 query ... within cutoff。
6. 输出前自检：逐字段扫描字符串，任何数字/日期/时间 token 若不能在账本或 cutoff 中找到原文，
   就删除或改写；不要把示例里的数字写进报告。
7. claim_type 词表（只能逐字取以下 7 个值）：
   observed_value、derived_value、change、support_intensity、conflict_statement、
   uncertainty_statement、summary_statement。
   变更类一律写 "change"；禁止 "change_statement"、"change event"、"change_record"
   或任何其他变体。写错词表会被门禁 B 拒绝。
8. state[].latest_value 与 support[].latest_value 必须逐字等于该 variable/measure
   在账本中 time 最新一行的 value 原文；不得计算、平均、差分、四舍五入或单位换算。
   如果无法确定最新行，不要输出该 state/support 项。

合成示例（不是患者数据，仅示范格式）：
A) 未解冲突：group_id="g-ex-3"，variable="spo2"，evidence_ids=["ex-5","ex-6"]。
   uncertainty 应写成：
   {"item":"conflict g-ex-3 on spo2 is unresolved",
    "reason":"conflict_unresolved",
    "missing_or_conflicting":["ex-5","ex-6"],
    "next_check":"query another spo2 measurement within cutoff"}
B) 时间与区间：账本有 time="2026-01-02T08:00:00"、value=10，
   以及 time="2026-01-02T12:00:00"、value=12。
   claim 只能写 "2026-01-02T08:00:00 到 2026-01-02T12:00:00，值从 10 到 12"；
   不得写 "08:00"、"2026年1月2日" 或 "10-12"。

````

### 4.2 Planner (query planner) prompt

`QUERY_PROMPT_VERSION = 'query_planner_v3_20261105'`
`QUERY_SENTINEL = 'TASK_SENTINEL_QUERY_PLANNER_V3_20261105'`

**System prompt (verbatim):**

````text
你是证据补查规划器。你的任务不是写最终报告，而是判断当前证据视图是否足以支撑任务要求的必填要素；若不足，选择一个最有价值的查询动作。缺失必须经完整窗口查询确认，不能只凭近期视图没有就断言缺失。只输出一个 JSON 对象，不要 Markdown，不要额外文字。不得使用截止时间之后的信息，不得编造字段或数值。
````

**Planner schema (verbatim `QUERY_SCHEMA_TEXT`):**

````text
只输出以下两种动作之一：
1) 查询：
{"action":"query","variables":["po2","fio2"],"start_hours_ago":12,"end_hours_ago":6}
2) 结束补查，准备最终报告：
{"action":"final","reason":"<一句理由>"}

约束：
- variables 只能取 fio2、pco2、pf_ratio、ph、po2、resp_rate、spo2，每次最多 3 个。
- 查询窗口按“距 cutoff 多少小时”表示：窗口 = [cutoff - start_hours_ago, cutoff - end_hours_ago]；
  必须满足 0 <= end_hours_ago < start_hours_ago <= landmark_hours。
- 每次查询最多返回 10 行；窗口内行多时返回最早与最晚的行（端点样本），
  中间行可能不返回。总新增行预算最多 30 行；查询次数最多 3 次。
- 每次查询都消耗一次查询预算；无新行也消耗预算；预算用尽后必须 final。
- 不要重复查询已经覆盖过的同一变量与窗口；先看 query_history。
- 只查询能补上具体缺口的变量/窗口：缺少必填变量、缺少足够时间点、
  冲突缺少另一条成员、或需要更早的基线。不要为了“多看一点”而查询。
- 若要声称某个必填变量缺失（最终报告写 missing_data），必须对该变量执行一次
  覆盖整个 landmark 窗口的查询（start_hours_ago = landmark_hours, end_hours_ago = 0），
  且该查询不返回该变量的任何行。仅因近期初始窗口没有该变量，不足以断言缺失。
- 优先级：先对当前视图中缺失的必填变量做全窗口查询；若预算仍够，
  再补只有一个时间点的必填变量的历史，最后处理冲突或更早基线。
- 如果当前视图已足够，或查询预算不足，输出 final。
- 只输出动作 JSON，不要输出最终报告，不要输出解释性段落。
- 所有时间只用数字小时表示，不要写 ISO 时间。

````

**Planner message builder (verbatim source):**

````python
def build_query_messages(env, history, include_gap=True):
    rows = env.visible_rows()
    report = env.gap_report()
    payload = {
        "task_id": env.case["task_id"],
        "case_id": env.case["case_id"],
        "cutoff": env.case["cutoff"],
        "landmark_hours": env.landmark_hours,
        "initial_lookback_hours": env.initial_lookback,
        "visible_evidence": rows,
        "visible_variables": report["visible_variables"],
        "required_variables": report["required_variables"],
        "visible_earliest_time": report["visible_earliest_time"],
        "visible_latest_time": report["visible_latest_time"],
        "visible_span_hours": report["visible_span_hours"],
        "queries_remaining": report["queries_remaining"],
        "new_rows_remaining": report["new_rows_remaining"],
        "max_variables_per_query": report["max_variables_per_query"],
        "query_history": history,
    }
    if include_gap:
        payload["gap_report"] = report
    content = (
        "请根据下面的当前证据视图"
        + ("、缺口报告" if include_gap else "")
        + "和查询历史，选择一个补查动作。\n"
        "当前证据视图（JSON）：\n"
        f"{json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(',', ':'))}\n\n"
        f"{QUERY_SCHEMA_TEXT}\n"
        f"{QUERY_SENTINEL}"
    )
    return [
        {"role": "system", "content": QUERY_SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]
````

### 4.3 Post-processing contract

Both planner and reporter use the same balanced-object extractor: the first
balanced `Ellipsis` JSON object is accepted, tolerating one Markdown code fence
and surrounding prose; otherwise the draft is a parse failure. The reporter
prompt is capped at 20,000 tokens with **no truncation** (a prompt that exceeds
the cap raises rather than dropping evidence rows). The planner does not write
the final report; the reporter never sees the oracle ledger or the query log
internals beyond the visible evidence.


## 5. Provenance and audit trail

**Label.** This entire document is a **post-hoc diagnostic** extraction. It is
not a new experiment, not a preregistered run, and not a clinical validation.

**Source-file hashes (SHA-256).**

| Source file | SHA-256 |
|---|---|
| `/root/resp_evidence_agent_20261103_01/04_pilot/runner_v4_20261105/systems_v4_20261105.py` | `3ae958f5c93cc7d77f4cdba9b7bd78f0eb0f183b4c0c22fb1b8eac28a11ee4c2` |
| `/root/resp_evidence_agent_20261103_01/04_pilot/runner_v4_20261105/gates_v4_20261105.py` | `204b58a434d28d53d64175297880f7309990f035918ea985d6c64d878b1f6e99` |
| `/root/resp_evidence_agent_20261103_01/04_pilot/runner_v4_20261105/prompt_schema_v4_20261105.py` | `576b8504837b87d5fed502be8a9509b7f4c9faec6e719fd1918e98d8e50c5e3f` |
| `/root/resp_evidence_agent_20261103_01/08_query_env_20261105_01/query_env_20261105_02.py` | `e10ec0bb217383631b464e3636b424578c6c99fe2361643ea888308732a57c4e` |
| `/root/resp_evidence_agent_20261103_01/08_query_env_20261105_01/query_compiler_20261105_01.py` | `bb26e12478ae214c84b1b1fa08cafa9462ca32cf102d7615334041e8d10a67ce` |
| `/root/resp_evidence_agent_20261103_01/08_query_env_20261105_01/query_prompt_20261105_03.py` | `f073a7d5edfdab3a801e311f4bc9280ea643d6477a07d662a24499d9e4a055cb` |
| `/root/resp_evidence_agent_20261103_01/08_query_env_20261105_01/evaluate_query_20261105_02.py` | `72acdb6618cbddf16c2cf6a2a58fc4b03ffd811a50f369abff33e868c20e80c3` |
| `/root/resp_evidence_agent_20261103_01/08_query_env_20261105_01/run_query_pilot_v3_20261105_01.py` | `78aa8899e491d7e5c2c9dd4053669eb18cde2f720329f9dcbafcff5801374185` |
| `/root/resp_evidence_agent_20261103_01/08_query_env_20261105_01/build_query_cases_formal_v1_20261105_02.py` | `8d949b909757d815822db4f352056330fb856cb4c4253b7b0e1c574795a89372` |
| `/root/resp_evidence_agent_20261103_01/08_query_env_20261105_01/build_query_replication_cohort_v1_20261107_01.py` | `4caf2e423e00a80fcb13c26108caaffeff468a30db75bc23787f2b1f88017191` |
| `/root/resp_evidence_agent_20261103_01/08_query_env_20261105_01/build_query_cases_v2_20261105_01.py` | `611bd50fdda1786443b3cf45a196076731da991bf107b893d4b39aa74c9d6be3` |
| `/root/resp_evidence_agent_20261103_01/07_heldout_20261105/build_heldout_cases_20261105.py` | `a220aac816cb38b8939ad38ae86c99b16c316803b574de5c4173965bc0da10b7` |
| `/root/mimic_scripts/extract_mimic.py` | `dc05f6ccd73568ec1ae84fe1c4e9213b9451a530c7243bf018a0bf98b5b68b55` |
| `/root/mimic_scripts/build_landmark_dataset.py` | `64c37f3eba9e25ea797d899cfbfcfeb7cf91a97ee16edd67502e47b59c1ee105` |
| `/root/mimic_scripts/landmark_v3_hardening.py` | `4999ce1efda8c5199a8752157119c50671bc7a133fddf74dffc689a78886ef90` |
| `/root/mimic_scripts/unit_policy.py` | `e68c1ce9402937799695c27d59747f4b3ac1d1878366240232964ce20b29f0c3` |
| `/root/mimic_scripts/pf_construction.py` | `f7ad4c1164c0e6857ab2efb822ec41203ab6a4b0cefc102ad447eccaea2e2def` |
| `/root/mimic_scripts/build_landmark_v4_hardened.py` | `3a30f4b4a5a730cb1afc8535d2609a4c6da99c115c6deeefdee5238088490642` |
| `/root/mimic_scripts/build_landmark_v3.py` | `b218210e5f9d5918d0f9096a43cd87b7eb008e445eba58a0dc492a89a4fc09b7` |

**Data and run artifacts.**

| Artifact | Path | SHA-256 |
|---|---|---|
| Formal cases | `/root/resp_evidence_agent_20261103_01/08_query_env_20261105_01/query_formal_v1_20261105_02/cases` | directory (100 JSON files) |
| Replication cases | `/root/resp_evidence_agent_20261103_01/08_query_env_20261105_01/query_replication_v1_20261107_01/cases` | directory (100 JSON files) |
| Formal reports | `/root/resp_evidence_agent_20261103_01/08_query_env_20261105_01/runs/query_formal_run_v1_20261105_01/reports.jsonl` | `3baf73a307f4b23215fe17c6ce90ba36dc5e4ed5070ce6b08b81a65e7f6f9a4e` |
| Replication reports | `/root/resp_evidence_agent_20261103_01/08_query_env_20261105_01/runs/query_replication_run_v1_20261107_01/reports.jsonl` | `f93189cafda947cdcce6cb1b7510a6c0fb1aaed156845302aba12357d5fa1ee5` |
| Formal build summary | `/root/resp_evidence_agent_20261103_01/08_query_env_20261105_01/query_formal_v1_20261105_02/build_summary.json` | `f9093b2c3496429d850eca62b790782d0e2697c14d29561174e95a9548638bea` |
| Replication build summary | `/root/resp_evidence_agent_20261103_01/08_query_env_20261105_01/query_replication_v1_20261107_01/build_summary.json` | `afb07d85900c6e51ee900f3e206ed8a109ae9362b6229f2a2bf674e4fad8c4a8` |
| Phase-2 diagnostics | `/root/resp_evidence_agent_20261103_01/outputs/jbi_posthoc/posthoc_metrics.json` | `b986e71965063e0c170ea72d877ddce19a40439eab3a5179979c6ce707146d13` |

**Reproduction commands.**

````bash
cd /root/resp_evidence_agent_20261103_01
python3 scripts/jbi_posthoc/run_posthoc_diagnostics.py
python3 scripts/jbi_posthoc/export_whitebox_specs.py
````

No frozen experiment output, raw model response, query log, or cohort file
was modified. All new files live under
`scripts/jbi_posthoc/` and `outputs/jbi_posthoc/`.
