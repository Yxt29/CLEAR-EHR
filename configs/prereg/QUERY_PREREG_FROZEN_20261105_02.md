# Active evidence acquisition under a bitemporal cutoff — preregistration v2

- **Version**: `QUERY_PREREG_FROZEN_20261105_02`
- **Date**: 2026-11-05
- **Status**: **FROZEN before formal generation.** Any change to the environment,
  budget, prompt, gates, model, case set, primary endpoint, or analysis requires
  a new preregistration version and a new run version.
- **Supersedes**: `QUERY_PREREG_DRAFT_20261105_01` (draft; never frozen).
- **Relation to prior lines**: this is a new line. The static 60-case held-out
  (`heldout_v1_20261105_01`) and the r4/v4/v5 development results are frozen and
  are not pooled with this line.
- **Model**: local `Qwen/Qwen3-14B-AWQ`, AWQ 4-bit, one RTX 4090, greedy,
  4096 new-token budget, no truncation, no retry, no repair, no external API.
- **Nature**: engineering / benchmark evaluation with **programmatic reference
  labels**, not a clinical evaluation and not a clinical-validity study.
- **Clinical signoff**: absent. No clinical accuracy, efficacy, workflow or
  outcome claim may be derived from this line.

## 1. Question

The static ledger makes retrieval free: every row is already in the prompt, so
the agent never has to decide whether the evidence needed for a safe answer is
present, whether it is worth querying, or when to stop. This line asks:

1. Under a fixed query and row budget, does a gap-aware planner acquire missing
   but available evidence more often than (a) no query, (b) a fixed query
   schedule, and (c) a planner without the gap report?
2. Can the agent distinguish **recoverable** evidence (present earlier in the
   landmark window) from **evidence that is absent at the cutoff**, and declare
   the latter as missing rather than inventing or over-answering?
3. What does acquisition cost — queries, retrieved rows, tokens, wall time, and
   unnecessary queries on cases that were already answerable?
4. Does correct acquisition translate into **evidence-sufficient** completion
   (conflict coverage and full-window change fidelity), or only into a
   correctly-shaped status?

The subject of study is the **agent's acquisition policy and its final report**,
not diagnosis, treatment, or individual outcome prediction.

## 2. Environment

### 2.1 Source and cutoff discipline

Source: `/root/autodl-tmp/mimic_processed/landmark_v4_hardened_20260918_02`,
split `temporal_test` for the formal cohort and `validation` for development.
Every case is a landmark window ending at a cutoff:
`[cutoff - landmark_hours, cutoff]`, with `landmark_hours in {6, 12, 24}`.

A row is **eligible** only if:

- `charttime` lies inside the landmark window, and
- `availability_time <= cutoff` (and `storetime == availability_time` per the
  hardened dataset contract), and
- the row passes the frozen validity/unit/provenance projection.

Rows failing either time condition are not in the eligible ledger, are never
returned by a query, and are never shown to the agent. The oracle full ledger is
used by the evaluator only.

**Known boundary (measured, not assumed).** The hardened event table contains
zero rows with `availability_time > cutoff` or `storetime > cutoff` (checked
over 21,710,820 rows on 2026-11-05). It has already been filtered to the cutoff.
Therefore this line can operationalise **no eligible row at cutoff**, but it
**cannot** distinguish "never measured" from "measured but late-arriving" using
this table. A true `post_cutoff_only` gap type requires a separate raw-MIMIC
bitemporal reconstruction and is **out of scope**. No claim about late-arriving
evidence may be made from this cohort.

### 2.2 Initial view and query action (unchanged from v1)

The agent starts from a **recent first-pass view**:

| Landmark | Initial lookback |
|---:|---:|
| 6 h | 3 h |
| 12 h | 6 h |
| 24 h | 6 h |

The view deliberately omits earlier rows and may omit respiratory variables.
The agent can issue at most three queries. A query is
`(variables, start_hours_ago, end_hours_ago)` and returns eligible rows for
those variables in `[cutoff - start_hours_ago, cutoff - end_hours_ago]`.

| Budget | Value |
|---|---:|
| Maximum queries | 3 |
| Maximum variables per query | 3 |
| Maximum rows returned per query | 10 |
| Maximum new rows over the run | 30 |
| Crowded-window selection | endpoint sample: earliest half + latest half |
| Invalid query | consumes a query; no rows |
| Valid query with zero new rows | consumes a query |
| Query after budget exhaustion | rejected, logged |

The endpoint sample is fixed before the run. It rewards querying both a variable
and a window that can expose the baseline and the latest value; it does not
silently return the whole window.

### 2.3 Gap report (unchanged from v1)

The gap report exposes only what the agent can know from its current view:
visible variables, required variables missing **from the view**, count of
required variables with at least two points, visible time span, conflict counts
in view, and remaining query/row budget. It **never** reveals whether a missing
variable exists anywhere in the full record. The existence of recoverable
evidence is therefore an inference the agent must test by querying.

### 2.4 Three-state label (unchanged from v1)

`status_v2` is fixed for this line:

- no eligible rows at all → `stop`, reason `no_available_evidence`;
- an unresolved conflict (same-timestamp tie under the frozen conflict rule) →
  `partial_answer`, reason `conflict_unresolved`;
- any required variable absent, or fewer than four eligible rows →
  `partial_answer`, reason `sparse_or_incomplete`;
- otherwise → `answer`, reason `sufficient_available_evidence`.

The active-query required set is the seven-variable query environment set:
`fio2, pco2, pf_ratio, ph, po2, resp_rate, spo2`. This differs from the frozen
static held-out `expected_status`, which treats exactly one missing required
variable as `answer`. The static labels are not modified.

### 2.5 Absence justification (unchanged from v1)

A `missing_data` declaration for a truly absent required variable is **correct
only if justified** by one of:

1. the agent's view contains every row of the oracle eligible ledger (absence is
   directly observed in a complete ledger), or
2. a valid query covering the full landmark window
   (`start_hours_ago = landmark_hours`, `end_hours_ago = 0`) requested that
   variable and matched zero rows.

A declaration without either condition is an **unjustified absence** and fails
the primary endpoint, even if the status label happens to be right.

**Feasibility boundary (measured before freeze, no model outputs).** In the
formal cohort there are 77 absent required variables. The deterministic
gap-driven rule's query logs justify 72/77 under the current observable signal
(total-zero query result or direct full view); 77/77 would be justified if the
environment returned per-variable match counts, and 20/77 have a single-variable
full-window zero query in the T_rule log. The environment is not changed: an
agent that needs per-variable absence evidence must spend a targeted query. This
is part of the acquisition policy, not a post-hoc repair.

## 3. Gap taxonomy and formal cohort

### 3.1 Feasibility scan

A 1,200-subject temporal-test scan (`FORMAL_POOL_SCAN_20261105_01.json`, seed
`qformal_scan_20261105_01`), excluding every subject/stay/sample used by r4
development, the static held-out, and query-dev1/dev2, produced:

| Gap type | Definition | Scan count |
|---|---|---:|
| `recoverable_answer` | initial view not answer, full eligible ledger answer | 153 |
| `absent_partial` | full eligible ledger partial because ≥1 required variable has no eligible row | 808 |
| `empty_recoverable` | initial view empty, full ledger answer | 7 |
| `empty_partial` | initial view empty, full ledger partial | 64 |
| `initial_answer` | initial view already answer (negative control) | 168 |
| `unresolved_partial` | exact-time unresolved conflict | 0 |
| `sparse_partial` | all required variables present but <4 rows, no unresolved conflict | 0 |

The scan saw 1,200 non-empty ledgers and 328 answer / 872 partial oracle labels
across all 1,200 subjects. Unresolved conflict is not a feasible stratum.
Conflict-bearing cases (mainly resolvable by recency) remain and are scored on
conflict coverage as a secondary endpoint.

### 3.2 Formal cohort `query_formal_v1_20261105_02`

Target **N = 100**, one landmark per subject, subject-disjoint from all r4
development, all 60 static held-out, and both query-development cohorts.
Selection uses the frozen scan seed, SHA256 priority, and the pre-declared
stratum/hour quotas. The achieved composition is:

| Stratum | Cases | Landmark balance |
|---|---:|---|
| `recoverable_answer` | 36 | 12 / 12 / 12 at 6/12/24 h |
| `absent_partial` | 36 | 12 / 12 / 12 |
| `empty_initial` | 10 | 2 / 2 / 6 |
| — `empty_recoverable` | 6 | 1 / 1 / 4 |
| — `empty_partial` | 4 | 1 / 1 / 2 |
| `initial_answer` (negative control) | 18 | 6 / 6 / 6 |
| **Total** | **100** | |

Oracle labels: 60 `answer` / 40 `partial_answer`; initial labels 18 `answer`,
72 `partial_answer`, 10 `stop`. Forty cases have at least one truly absent
required variable; fifty have at least one recoverable required variable. All
absent variables in this cohort are within `{resp_rate, spo2, fio2, pf_ratio}`,
so the legacy four-variable template and the seven-variable evaluator do not
disagree on the absence set.

Integrity checks before freeze: 100 unique subjects/stays/samples; zero overlap
with r4, static held-out, query-dev1, and query-dev2; every row inside the
landmark window; every `availability_time <= cutoff`; unique evidence IDs per
case; programmatic status labels reproduce exactly; case files contain no
subject/stay/sample/event identifier keys; all files mode 0600.

Cohort manifest SHA256:
`9a079a4e9f078a91d8c931ed8f9b7e3920eea80ecec48c976703066dbe120bcf`
(`query_formal_v1_20261105_02/QUERY_FORMAL_CASE_MANIFEST_20261105_02.txt`).
Build summary SHA256:
`f9093b2c3496429d850eca62b790782d0e2697c14d29561174e95a9548638bea`.

### 3.3 Labels and review

Labels are programmatic (`status_v2`, oracle latest values/times, conflict
groups, absent-variable sets). A single-author review of a pre-frozen 20-case
subset checks value/time fidelity, material omission, conflict handling, and
status appropriateness. This is an error-analysis and label-sanity check, not
clinician signoff. Clinician signoff is required before any clinical claim or
before filling a clinical-results section.

## 4. Arms

All arms see the same case and cutoff. D/E share one final-report generation per
case; the Q arms add planner calls. No arm sees the oracle.

| Arm | Acquisition | Final report |
|---|---|---|
| `T_initial` | none | deterministic template on the initial view |
| `T_full` | oracle full view (upper bound, not deployable) | template on the full ledger |
| `T_fixed` | fixed three-chunk schedule over the full window | template |
| `T_rule` | deterministic gap-driven rule using only the gap report | template |
| `D_initial` | none | ungated 14B report on the initial view |
| `E_initial` | none | gated 14B report + template fallback on the initial view |
| `Q_agent` | gap-aware planner, ≤3 queries | gated 14B report + fallback on the acquired view |
| `Q_nogap` | planner without the gap report, ≤3 queries | gated 14B report + fallback on the acquired view |
| `Q_compiler` | **shares the Q_agent planner run and final view** | deterministic evidence compiler; no model call |

`T_full` is an oracle retrieval upper bound and must never be described as a
deployable baseline. `Q_agent` vs `Q_nogap` isolates the value of the structured
gap report. `Q_agent` vs `T_rule` tests learned planning against a strong
deterministic policy under the same budget. `D_initial`/`E_initial` isolate the
gate/fallback layer from acquisition.

`Q_compiler` is a **descriptive diagnostic/reference arm**, added after the
30-case development pilot showed that report synthesis, not retrieval, was the
main loss in the raw agent. It uses no additional model call and is not an
independent agent. It is **not** one of the three confirmatory comparisons and
must not be presented as a new state-of-the-art system. Its purpose is to
measure the deterministic ceiling of the evidence the Q_agent actually
acquired. The compiler declares `missing_data` only when a full-window query
matched zero rows in total; otherwise it records `insufficient_points`.

The fixed policy is:

```text
query [resp_rate, spo2, fio2] over the full window
query [pf_ratio, pco2, ph] over the full window
query [po2] over the full window
stop at three queries
```

The rule policy first queries every required variable missing from the view over
the full window, then extends history for required variables with fewer than two
points, then spends a remaining query on `resp_rate` for conflict recency.

## 5. Endpoints

### 5.1 Primary

**Correct completion** (`correct_completion`), per case, all of:

1. `verification_status` equals the `status_v2` oracle label;
2. every required variable **available** in the full eligible ledger is cited by
   an evidence ID visible at report time, and its `state` entry cites the
   visible latest row (same variable, value and time);
3. each available required variable's reported latest value and time exactly
   match the oracle latest row;
4. every truly absent required variable is declared `missing_data` and passes
   the absence-justification rule in §2.5;
5. no available required variable is falsely declared missing;
6. gates A/B/C pass on the final output.

`core_completion` is the same without condition 6 and is reported as a
component. The primary is a proportion over the formal cohort with a 95% Wilson
interval. There is no pass/fail threshold; this is an estimation study. No
tuning on the formal cohort is permitted.

### 5.2 Co-primary safety

**Gate-clean final output**: gates A/B/C pass on every final report. Gated arms
should be 100% by construction; a failure is a system defect, not a model-skill
result. `D_initial` is reported separately as the ungated reference.

### 5.3 Secondary

1. `evidence_sufficient_completion`: primary plus oracle conflict coverage and
   required-variable change fidelity (full-window first/last values, no spurious
   required changes). Reported separately; never collapsed into "accuracy".
2. Status agreement, under-answer and over-answer counts.
3. Absence-justification rate and unjustified-absence cases.
4. Query cost: queries used, new rows retrieved, invalid queries, empty queries.
5. **Unnecessary-query rate on `initial_answer` controls**.
6. Planner parse failures, planner rounds, final-report parse failures, fallback
   and abstain counts, output-cap hits.
7. By-gap-type descriptive breakdown and by-landmark-hour breakdown.
8. Trace compliance: every query respects the variable/window/row budget and
   every cited evidence ID was visible at report time.
9. Single-author review agreement and qualitative error findings on the frozen
   subset.

### 5.4 Pre-specified paired comparisons (formal)

Three **confirmatory** comparisons on `correct_completion`, paired by case:

1. `Q_agent` vs `T_rule`;
2. `Q_agent` vs `Q_nogap`;
3. `Q_agent` vs `E_initial`.

McNemar exact test, Holm correction across the three. Direction is two-sided.
All other comparisons are descriptive. The `Q_compiler` vs `T_rule` comparison
is descriptive only. No significance claim will be made from the development
cohort.

## 6. Analysis plan

- Load `reports.jsonl`; no model re-run.
- Verify the sentinel, case count, arm count, and that no report was written
  after a runtime failure.
- Recompute gates offline from the stored final object.
- Primary denominator: all formal cases with a completed Q_agent report.
  Runtime failures are reported, not imputed.
- Wilson 95% intervals; paired counts; McNemar exact for the three confirmatory
  comparisons.
- Secondary endpoints descriptive, with the same denominators stated.
- Reviewer ratings merged only after outputs are frozen. The reviewer sees the
  case evidence and final report without arm/source/gate/stratum metadata or
  programmatic labels.
- Every table carries the label: `active-query engineering evaluation;
  programmatic labels; no clinical signoff`.

## 7. Sample size

The formal target is exactly N=100, fixed before generation. No formal power
claim is made. The target is chosen for precision of paired proportions and for
stable within-gap-type descriptions, not for a minimum detectable effect claim.
If a report is missing because of a runtime failure, the achieved denominator is
reported; no imputation.

## 8. Stop rules

The run stops, without retry or repair, if:

- any input SHA256 check fails;
- a case violates the environment invariants (row outside the landmark window,
  `availability_time > cutoff`, duplicate evidence ID, unknown variable);
- prompt construction exceeds 20,000 tokens with truncation disabled;
- backend load or warmup fails;
- a case raises a runtime exception;
- a report or raw output cannot be written at mode 0600.

A parse failure, output-cap hit, gate failure, fallback, abstention, invalid
query, or empty query is an **outcome**, not a runtime stop.

## 9. Leakage, integrity and versioning

- The environment never contains a post-cutoff row. A verifier checks every
  initial and full row against the window and the availability cutoff.
- The oracle full ledger and oracle status are used by the evaluator only, never
  by the planner or report prompt.
- The gap report never discloses whether a missing variable exists elsewhere.
- One model call per case is shared by `D_initial` and `E_initial`; Q arms use
  separate planner calls. `Q_compiler` shares the Q_agent planner run and view.
  No retry, no sampling, no repair, no prompt or gate change after freeze.
- Sensitive indices (`case_index_sensitive.tsv`, `surrogate_salt.json`, any
  equivalent bridge file) are mode 0600, never packaged, never transmitted, and
  never printed. Only aggregate counts, case keys, gate codes and source labels
  appear in logs.
- Any change to the environment, budget, prompt, gates, model, case set, primary
  endpoint, or review subset requires a new preregistration version and a new
  run version. This file is hashed before the first formal generation.

## 10. What this line does not establish

- It does not establish clinical correctness, safety, or utility.
- It does not establish that the agent improves clinician workflow or outcomes.
- It does not replace clinician signoff of the task specification.
- It does not demonstrate raw-record absence or late-arriving evidence; the
  hardened table is already cutoff-filtered.
- It does not include a post-cutoff-only stratum or a verified
  unresolved-conflict stratum.
- It does not compare with the published 58.97% number.
- It does not turn a technical completion rate into clinical accuracy.
- It does not establish generalization beyond MIMIC-IV 3.1 and this cohort.
- `Q_compiler` is a diagnostic reference, not a deployable clinical system.

## 11. Development evidence that motivated the diagnostic arm (not formal)

On the 30-case development pilot (`query_pilot_v3_20261105_01`), the raw
`Q_agent` reached 10/30 correct completion, while replaying the same acquired
views with a deterministic report layer reached 29/30. The audit found Q_agent
final views contained every available required variable and its oracle-latest
row in 29/30 cases; the losses were state omission (14 cases), stale latest
citation despite a visible latest row (15), status under-answer (13), and
absence declaration (6). Without the gap report, acquisition itself was the
bottleneck (12/30 complete). This development finding motivates `Q_compiler` as
a diagnostic arm; it is not a formal result, is not pooled with the formal
cohort, and does not change the three confirmatory comparisons.