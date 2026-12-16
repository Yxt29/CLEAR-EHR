# CLEAR-EHR benchmark card

Version: release `0.1.0`  
Task id: `resp_evidence_review_v1_20261103`

## Overview

CLEAR-EHR evaluates whether a longitudinal EHR agent can acquire evidence under
a bitemporal cutoff and a hard query budget, and whether a language model can
turn the acquired evidence into a report whose numbers, times, and claims are
traceable to that evidence.

The benchmark's distinctive measurement is **source attribution**: a system
score is decomposed into model output, deterministic template fallback, and
deterministic compiler output. A high system score produced by fallback is not
evidence of model capability.

## Composition

| Item | Value |
|---|---|
| Task | Respiratory evidence review over a longitudinal EHR ledger |
| Required variables | `resp_rate`, `spo2`, `fio2`, `pf_ratio` |
| Query budget | 3 queries; 3 variables/query; 10 rows/query; 30 new rows total |
| Landmark window | 12 hours in the reference cohort (case-specified) |
| Initial view | Recent first-pass subset (6-hour lookback in the reference cohort) |
| Labels | Programmatic three-state labels: `answer`, `partial_answer`, `stop` |
| Endpoints | CC (primary), ESC (secondary), model-source CC, raw core |
| Gates | A time wall, B structural, C language closure, D conflict |
| Reference cohort | 100 formal cases plus 100 patient-disjoint replication cases, not shipped |
| Shipped cases | 5 fully synthetic fixtures, no patient data |

The package does not ship the real-cohort cases. Users build their own cases
under their own data agreement (`docs/DATA_ACCESS.md`).

## Intended use

- Research on evidence acquisition and report synthesis in clinical agents.
- Measurement of system-versus-model attribution under fallback.
- Reproducibility and auditing of report-contract compliance.
- Method development for bitemporal, budget-constrained evaluation.

## Out-of-scope use

- Clinical decision support, diagnosis, triage, or treatment selection.
- Clinical validation, safety certification, or regulatory submission.
- Ranking models as clinically better or worse.
- Redistributing source EHR data.

## Metrics

- **CC** — status, coverage, latest value/time, state citation, absence
  justification, gates A/B/C.
- **ESC** — CC plus conflict coverage and required-variable change fidelity.
- **Model-source CC** — correct reports whose `final_source` is `model`.
- **Raw core** — content diagnostic with gates disabled.
- **Same-view compiler CC** — deterministic report construction on the
  agent's acquired view.
- **Fixed-evidence control** — apparatus ceiling check before model runs.

See `docs/SCORING.md`.

## Validation performed for this release

- Report, gate, template, and evaluator logic extracted from frozen research
  modules.
- 76 parity comparisons on the synthetic fixtures: byte-identical report
  objects, gate results, template reports, and evaluator outputs
  (`scripts/check_parity_frozen.py`).
- 51 stdlib tests covering budgets, invalid queries, endpoint sampling, gate
  failures, compiler semantics, absence justification, evaluator guards, and
  CLI round-trips.
- Synthetic smoke suite over five cases: full evidence, sparse initial view,
  unresolved conflict, absent required variable, empty record.
- No model calls, no weight downloads, no network access in the package.

## Known limitations

1. **Programmatic labels are not clinical truth.** They operationalize a report
   contract and a three-state sufficiency rule. They do not establish that a
   report is clinically correct.
2. **Single-source reference cohort.** External validity across sites, versions,
   and care settings has not been established. A temporal or external cohort
   requires a separate preregistration.
3. **Conflict construction is one operationalization.** The visible-conflict
   rule selects the most frequent repeated variable and its two most recent
   rows. Other clinically meaningful conflicts may exist.
4. **Gate C is lexical closure, not entailment.** It checks that numbers and
   times appear in the ledger and that a fixed list of advice phrases is absent.
   It does not prove that prose is semantically supported.
5. **Absence is query-log dependent.** A model can be marked unjustified when it
   declared absence without a full-window query, even if the variable is truly
   absent. This is intentional: abstention must be investigated, not assumed.
6. **The compiler is a lower bound.** Its score on a view does not prove that
   the view was sufficient; it measures what deterministic construction can do.
7. **Fixtures are synthetic and small.** They test code paths, not model
   generalization. Do not tune models on them and report the result as a
   benchmark score.
8. **Fallback can inflate system scores.** Always report model-source counts and
   fallback counts separately.

## Ethical and data considerations

- No patient data, patient identifiers, or model weights are included.
- Real-cohort users must follow the source database's data use agreement and
  keep case files, prompts, and reports access-controlled.
- The benchmark is not a clinical device and must not be used to guide care.
- Reporting should avoid language that equates a programmatic score with
  clinical competence.
- Human review, if performed, is a construct-validity audit, not clinical
  sign-off.

## Versioning and maintenance

- The query budget, required variables, and endpoint definitions are frozen for
  a task id. Changing them creates a new benchmark variant and requires a new
  task id.
- Code changes that alter numerical behavior require a new release version and,
  for research claims, a new preregistration.
- Deprecated fields should be documented in `FROZEN_PROVENANCE.md`.
- Public releases should include a DOI, a license, and a hash manifest.

## Contact

Add the maintainer contact and repository URL before public release.