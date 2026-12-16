# Pre-registration: independent replication cohort for the respiratory evidence-review benchmark

**Version:** `QUERY_PREREG_REPLICATION_20261107_01`
**Frozen:** 2026-11-07, before cohort construction and before any model run on the new cohort.
**Task:** `resp_evidence_review_v1_20261103`
**Cohort:** `query_replication_v1_20261107_01`
**Model:** local `Qwen/Qwen3-14B-AWQ`, greedy decoding, `MAX_NEW_TOKENS=4096`.
**Status:** pre-registered independent replication. The original formal cohort
(`query_formal_v1_20261105_02`, N=100) remains the primary formal analysis. This
cohort does not replace, extend, or retrospectively modify it.

## 1. Purpose

The original formal cohort has 100 patient-disjoint cases. The main paired
negative result is statistically strong, but the benchmark scale and some
stratum-specific estimates are limited. This replication adds a second,
patient-disjoint cohort drawn from the same data source and the same task
definition. It tests whether the central pattern reproduces in new patients.

The unit of independence is the patient episode. Reports are paired
measurements within a case, not independent observations. The two cohorts are
never described as one random sample of 200 without also reporting the
cohort-stratified results.

## 2. Fixed design elements (unchanged)

- Data source: the frozen hardened MIMIC landmark table
  `landmark_v4_hardened_20260918_02`, split `temporal_test`.
- Task, initial view, full view, bitemporal cutoff rule, query budget, endpoint
  row selection, evaluator, gates A/B/C/D, prompt versions, and backend code are
  identical to the formal run.
- Query budget: at most 3 queries, at most 3 variables per query, at most 10
  rows per query, at most 30 new rows total; invalid or empty queries consume
  budget.
- Labels: programmatic reference labels, no clinical signoff. No clinical
  claims are permitted.
- Local inference only. No training, no external LLM API, no prompt tuning on
  the replication cohort.

## 3. Cohort construction (frozen before build)

- Candidate pool: `temporal_test`, `evidence_status=evidence_present`.
- Exclusions (subject, stay and sample identifiers as available): r4
  development cases, the frozen 60-case static held-out cohort, query
  development v1 and v2, and the frozen formal query cohort
  `query_formal_v1_20261105_02`.
- Scan seed: `qrep_scan_20261107_01`. Candidate cap: 1,200 subjects, ordered by
  `sha256("qrep_scan_20261107_01|<subject_id>")`. One landmark per subject:
  target hour `(6,12,24)[int(sha256(seed|subject_id),16) % 3]`, falling back to
  the subject's first available landmark if the target hour is absent.
- Cohort seed for stratum selection: `qrep_scan_20261107_01`.
- Strata and quotas:
  - `recoverable_answer`: 36 cases, hour targets 12/12/12 for 6/12/24 h.
  - `absent_partial`: 36 cases, hour targets 12/12/12 for 6/12/24 h.
  - `initial_answer`: 18 cases, hour targets 6/6/6 for 6/12/24 h.
  - `rare_combined`: 10 cases, hour targets 2/2/6 for 6/12/24 h.
    - Priority 1: all available `empty_recoverable` cases (the scan found 1).
    - Priority 2: fill the remaining rare slots from `empty_partial`.
    - No main-stratum case may fill a rare slot; no rare case may fill a main
      stratum slot.
- Selection within each stratum is deterministic: exact hour cells first, then
  nearest-hour fill, then stable-hash order. Selected subjects must be unique.
- If any stratum is short, the build stops with `cohort_shortfall`; quotas are
  not silently changed.
- Pool scan (aggregate only, no identifiers), version
  `replication_pool_scan_20261107_01`, 1,200 candidates:
  `recoverable_answer=128`, `absent_partial=816`, `initial_answer=186`,
  `empty_recoverable=1`, `empty_partial=69`, `sparse_partial=0`.
- Because only one `empty_recoverable` case remains after excluding the formal
  cohort, the replication rare stratum is deliberately `1 empty_recoverable +
  9 empty_partial`, not a mirror of the original 6+4 split. This is a known
  cohort-composition difference and is reported explicitly.

## 4. Arms (four)

1. `T_rule`: deterministic gap-driven query rule, then the deterministic
   evidence template.
2. `E_initial`: one gated 14B report on the initial view, with template
   fallback and abstain if both fail.
3. `Q_agent`: gap-aware planner, up to the query budget, then one gated 14B
   report on the acquired view, with the same fallback chain.
4. `Q_compiler`: deterministic evidence compiler on the exact same acquired
   view as `Q_agent`; no additional model call; diagnostic/reference arm.

Not run in this replication: `T_initial`, `T_full`, `T_fixed`, `D_initial`,
`Q_nogap`. This is a key-arm replication, not a full nine-arm benchmark
replication. The original formal cohort remains the only source for those arms.

## 5. Endpoints and attribution

- Primary: `correct_completion` (CC).
- Secondary: `evidence_sufficient_completion` (ESC).
- Attribution: only `final_source="model"` counts as model contribution.
  Template fallback, abstention, and compiler output are reported separately.
- Also reported: gate A/B/C/D outcomes, query counts, acquisition completeness,
  report-side failures conditional on complete acquisition, and parse/cap
  failures.
- All four arms are reported; no arm is dropped or relabelled after seeing
  results.

## 6. Hypotheses and analysis

**H1 (primary replication).** In the new cohort, `Q_agent` has a lower CC rate
than `T_rule` (paired patient-level difference `Q_agent - T_rule < 0`), matching
the original formal negative result.

**H2 (secondary).** `Q_agent` differs from `E_initial` on CC.

**H3 (secondary).** `Q_compiler` differs from `Q_agent` on CC.

Analysis:

- Proportions with Wilson 95% confidence intervals.
- Exact McNemar test on paired case-level outcomes, with discordant-pair
  counts and the paired risk difference.
- H1 uses a two-sided exact McNemar test at alpha=0.05; the direction is
  reported alongside the test.
- H2 and H3 use Holm adjustment across the two secondary comparisons.
- Replication interpretation:
  - **Consistent:** H1 risk difference is negative and its 95% CI excludes 0.
  - **Directionally consistent, inconclusive:** risk difference is negative but
    the 95% CI includes 0.
  - **Not replicated:** risk difference is zero or positive.
  - A non-significant replication is not reported as evidence that the original
    result is false.
- Pre-specified secondary pooled analysis: the 200 patient episodes from the
  formal and replication cohorts, analyzed with exact McNemar on the pooled
  paired outcomes and reported alongside per-cohort results. Pooled results are
  secondary and must not be presented as a single 200-patient random sample.
- Stratum-specific rates are descriptive. No inferential claim is made for the
  10-case rare stratum or for empty subsets.
- No pooling with the static 60-case held-out cohort; no report-level N; no
  significance claim for unplanned subgroups.

## 7. Smoke, stopping and failure handling

- After the cohort and input manifest are frozen, a smoke run on the first 3
  cohort cases with all four arms is allowed. The smoke must show valid JSON,
  expected gate execution, and no runtime exception. The full run repeats those
  cases from case 1; smoke outputs are not used as results.
- Any OOM, runtime exception, prompt-token cap breach, manifest mismatch, or
  case-verification failure stops the run immediately. The sentinel records
  `runtime_failure` or the verification status; no retry, repair, case
  replacement, prompt change, or partial-cohort result is permitted.
- If the run stops early, the partial output is preserved but is not written as
  a replication result.

## 8. Data governance

- No patient identifiers in logs or console output. Case-level files and
  sensitive indices are mode 0600. Sensitive indices are never packaged or
  transmitted.
- No external LLM API is called. The model is local. No training.
- Outputs remain development-only with programmatic labels and no clinical
  signoff. No clinical-decision, workflow, or outcome claims.

## 9. Deviation policy

Any deviation from this pre-registration is recorded in a dated deviation note
before the affected analysis is run. The original and replication cohorts are
never silently merged, trimmed, or reweighted. Quotas are not changed after
seeing outcomes.
