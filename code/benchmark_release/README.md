# CLEAR-EHR

**A bitemporal, budget-constrained benchmark for longitudinal EHR evidence review agents.**

CLEAR-EHR measures three separable things that end-to-end agent scores usually
conflate:

1. **Visibility** — what evidence was available at a clinical cutoff, using both
   measurement time and record-availability time.
2. **Acquisition** — whether an agent retrieved enough evidence under a hard
   query budget.
3. **Synthesis** — whether a model wrote a report whose every number and claim
   is traceable to the acquired evidence.

The package here contains the **task environment, deterministic evidence
compiler, report-contract gates, programmatic evaluator, and fully synthetic
fixtures**. It contains **no patient data and no model weights**, and it makes
**no model calls**.

## What this is not

- Not a clinical decision-support system, diagnosis tool, or treatment
  recommender.
- Not a release of MIMIC-IV row-level data. The benchmark is
  **bring-your-own-data**; data access is governed by the source database's
  agreement (see [`docs/DATA_ACCESS.md`](docs/DATA_ACCESS.md)).
- Not evidence of clinical accuracy, clinical utility, safety, or workflow
  benefit. All labels are programmatic reference labels.
- Not a leaderboard of "best agent". The primary scientific object is the
  **gap between acquisition and synthesis** and the attribution of system
  success to model output versus deterministic fallback.

## Release status

- Version: `0.1.0` (v0 release candidate).
- Numerical logic is extracted from the frozen research modules; report, gate,
  template, and evaluator outputs are **byte-identical** on the synthetic
  fixtures (`scripts/check_parity_frozen.py`, 76 comparisons).
- One deliberate release fix: a failed A/B/C gate now blocks
  `correct_completion` even when the gate's specific failure code is not a bare
  gate name. This was inert in the frozen runs, which scored only gate-clean
  final reports. See [`docs/FROZEN_PROVENANCE.md`](docs/FROZEN_PROVENANCE.md).
- Licensed under the **MIT License** (see [`../../LICENSE`](../../LICENSE)).
- Real-cohort case files are **not** included. Only synthetic fixtures ship.

## Install

Python 3.10+; no third-party runtime dependencies.

```bash
python -m pip install -e .
```

Or run directly from the repository root without installing:

```bash
python -m clear_ehr smoke
```

## Quick start

```bash
# 1. Validate the synthetic fixtures
python -m clear_ehr validate

# 2. Acceptance test: compile the fixtures on oracle and initial views and
#    check the package's expected outcomes. Model-free and offline.
python -m clear_ehr smoke

# 3. Inspect programmatic labels and the agent-visible gap report
python -m clear_ehr labels --case clear_ehr/fixtures/case_sparse_initial.json

# 4. Run the deterministic compiler on the initial view
python -m clear_ehr compile \
  --case clear_ehr/fixtures/case_sparse_initial.json \
  --view initial --out /tmp/report.json

# 5. Score any report against the oracle labels
python -m clear_ehr score \
  --case clear_ehr/fixtures/case_sparse_initial.json \
  --report /tmp/report.json --view initial
```

Example `smoke` output (abridged):

```text
case             oracle          initial         C/O  C/ESC  C/I  C/I-ESC  T/O  T/ESC
syn-absent-01    partial_answer  partial_answer  1    1      1    0        1    1
syn-answer-01    answer          answer          1    1      1    0        1    1
syn-conflict-01  partial_answer  partial_answer  1    1      1    0        1    1
syn-empty-01     stop            stop            1    1      1    1        1    1
syn-sparse-01    answer          partial_answer  1    1      0    0        1    1
```

`C/O` = compiler on the oracle view; `C/I` = compiler on the initial view;
`T/O` = deterministic template on the oracle view. CC and ESC are separate
endpoints and are never collapsed into a single accuracy.

## Task in one page

- **Ledger.** Each case supplies a `full_evidence` list (the complete eligible
  record at the cutoff) and an `initial_evidence` list (the recent first-pass
  subset the agent sees). Every row must satisfy
  `availability_time <= cutoff` and lie inside the landmark window; rejected
  rows must already be filtered out.
- **Bitemporal rule.** Evidence is eligible only if it was both measured and
  available at the cutoff. This prevents future-information leakage.
- **Query budget.** At most 3 queries; at most 3 variables per query; at most
  10 rows per query; at most 30 newly retrieved rows in total. Crowded windows
  are sampled at their earliest and latest endpoints, so breadth is not free.
- **Required variables.** `resp_rate`, `spo2`, `fio2`, `pf_ratio`. A report must
  cover every available required variable and justify every required variable
  that is truly absent.
- **Report contract.** A fixed JSON schema with state, support, changes,
  conflicts, uncertainties, claims, and an abstention shape. Every numeric and
  time token must trace to a visible ledger row.
- **Labels.** Three-state programmatic labels: `answer`, `partial_answer`,
  `stop`. Any missing required variable makes the case `partial_answer`.
- **Endpoints.**
  - **CC** — `correct_completion`: status matches the oracle label, all
    available required variables are covered with the correct latest
    value/time and citation, absent variables are correctly and justifiably
    declared missing, and gates A/B/C pass.
  - **ESC** — `evidence_sufficient_completion`: CC plus conflict coverage and
    required-variable change fidelity over the full landmark window.

See [`docs/TASK_SPEC.md`](docs/TASK_SPEC.md) and
[`docs/SCORING.md`](docs/SCORING.md) for the complete definitions.

## The measurement tools

- **Deterministic compiler** (`clear_ehr.compiler`): builds a report from a view
  without a model. It is a reference arm for "what is this acquired evidence
  worth if report construction is deterministic?", not a deployment candidate.
  It never reads the oracle ledger.
- **Template baseline** (`clear_ehr.baseline`): the deterministic fallback used
  by the gated system. It is a baseline, not a clinical system.
- **Gates A/B/C/D** (`clear_ehr.gates`): time wall, structural contract,
  language closure, and conflict handling.
- **Evaluator** (`clear_ehr.evaluator`): CC, ESC, absence justification,
  change fidelity, and an exception guard for malformed reports.
- **Same-view comparison**: run the compiler on the agent's actual acquired
  view. A large compiler–model gap isolates synthesis failure from acquisition
  failure. The compiler is a lower bound on synthesis quality conditional on
  the view, not proof that every case has sufficient evidence.
- **Fixed-evidence positive control** (documented, not shipped as a runner):
  all visible rows plus retrieval certificates must let the frozen compiler
  reach 100/100 CC, ESC, and gates. This bounds the apparatus before any model
  result is interpreted.

## Data access

This repository ships **only synthetic fixtures**. It does not contain MIMIC
row-level data, case indexes, salts, raw model reports, or review forms. If you
build cases from MIMIC-IV, you must have your own PhysioNet credentialed access
and comply with the PhysioNet Data Use Agreement. Do not redistribute
row-level records, derived case files that could permit re-identification, or
prompts containing patient text.

See [`docs/DATA_ACCESS.md`](docs/DATA_ACCESS.md).

## Repository layout

```text
clear_ehr/
  constants.py      frozen task constants and budgets
  conflicts.py      visible-conflict construction rule
  labels.py         programmatic three-state labels
  environment.py    budgeted, bitemporal query environment
  gates.py          gates A/B/C/D
  compiler.py       deterministic evidence compiler
  baseline.py       deterministic template baseline
  evaluator.py      CC / ESC evaluator and exception guard
  task.py           case schema, validation, view construction
  cli.py            offline command-line tools
  fixtures/         five fully synthetic cases
tests/              stdlib unittest suite (51 tests)
docs/               task spec, scoring, data access, benchmark card, provenance
scripts/            fixture generator, frozen-source parity check, PHI scan
```

## Tests

```bash
python -m unittest discover -s tests -t tests
```

The suite covers budget enforcement, invalid queries, endpoint sampling, gate
failures, compiler semantics, absence justification, evaluator guard behavior,
and CLI round-trips. It needs no model, network, or patient data.

Maintainers with the original frozen workspace can also run:

```bash
python scripts/check_parity_frozen.py
```

## Boundaries of claims

This package supports technical, programmatic claims about evidence visibility,
acquisition, report-contract compliance, and model-versus-fallback attribution.
It does **not** support clinical validation, clinical utility, safety, or
workflow claims. Human review, if performed, is a **construct-validity audit**,
not clinical sign-off.

## License

This package is released under the **MIT License** (see [`../../LICENSE`](../../LICENSE)).

## Citation

Citation information will be added when the accompanying paper is posted. Until
then, cite the repository name and version `0.1.0`.