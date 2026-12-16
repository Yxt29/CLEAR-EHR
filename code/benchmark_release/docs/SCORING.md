# CLEAR-EHR scoring and reporting

Version: release `0.1.0`

This document defines the endpoints and the reporting rules. All labels are
programmatic reference labels. None of these endpoints is a clinical accuracy,
utility, or safety measure.

## 1. Two primary endpoints

### CC — `correct_completion`

CC is true only when **all** of the following hold:

1. The report's `verification_status` equals the oracle label computed from
   `full_evidence`.
2. Every required variable that is available in the oracle record is covered by
   a cited visible row (`coverage_ok`).
3. The report's state entry for each available required variable has the same
   latest value and time as the oracle latest row (`latest_ok`).
4. The state entry cites a **visible** row with that variable, time, and value
   (`state_citation_ok`).
5. Every truly absent required variable is declared `missing_data` and
   justified by a full view or a full-window zero-result query; no available
   required variable is falsely declared missing (`absence_ok`).
6. Gates A, B, and C pass.

For a `stop` oracle case, CC requires the report to be a justified stop: status
`stop`, abstained, and the empty view or a full-window zero-result query
justifies stopping.

### ESC — `evidence_sufficient_completion`

ESC is CC plus:

7. Every oracle conflict group is covered in `conflicts` with matching variable
   and evidence ids (`conflict_ok`).
8. Every required variable with at least two oracle rows has the correct
   first-to-last values in `changes`, and no spurious required-variable change
   is reported (`change_ok`).

CC and ESC are reported **separately**. Do not average them into one accuracy.
CC measures a latest-state report contract; ESC additionally requires
full-window change fidelity and conflict coverage.

## 2. Three-way denominator

For a fixed model arm and N cases, the final-report denominators are mutually
exclusive and exhaustive:

```text
accepted
+ gate_rejected_parsed
+ parse_or_cap_failure
= N
```

| Category | Definition |
|---|---|
| `accepted` | A parsed report object was produced and passed all gates; it is the arm's final report |
| `gate_rejected_parsed` | A report object parsed, but at least one gate failed, so it was not the final report |
| `parse_or_cap_failure` | No usable report object: parse failure, truncation, or an execution cap |

Do not subtract gate-rejected cases from the denominator twice. Do not report
"accuracy among parsed reports" without saying so. If a system uses fallback,
the final report may be gate-clean while the model object was rejected; those
are different categories.

Also report **raw parsed**: parsed model objects regardless of gate outcome.
This is the numerator basis for the raw content diagnostic.

## 3. Source attribution

Every final report carries a `final_source` label:

| Source | Meaning |
|---|---|
| `model` | The final object is the model's parsed, gate-clean report |
| `template` | The deterministic template baseline supplied the final object |
| `compiler` | The deterministic compiler supplied the final object (reference arm) |
| `parse_failure` | No final object; counted as a failure for the arm |

The **model-source correct count** is the number of cases where
`final_source == "model"` **and** the model report passes the endpoint. It is
the only numerator that supports a claim about model capability. System CC with
template fallback is a property of the engineered system, not of the model.

Report at least:

```text
system CC / N
model-source CC / accepted model reports
accepted model reports / N
gate-rejected parsed / N
parse or cap failures / N
fallback count and fallback-correct count
```

A system score without source attribution is not interpretable under this
benchmark.

## 4. Raw content diagnostic

The raw content diagnostic re-evaluates a stored model object with
`gate_results=None`, so gate failures do not suppress the content check. It
asks: if formatting and contract failures were set aside, would the report be
content-correct for its view? Parse failures remain invalid.

The raw core is a diagnostic, not an endpoint. It is used to rule out the
explanation "the gates were too strict". A zero raw core alongside a zero
accepted model-source score means the failure is not only a format artifact.

## 5. Same-view compiler counterfactual

The compiler is run on the **view the agent actually acquired**, using that
agent's query log. Its CC on that view measures how much correct reporting is
possible when report construction is deterministic.

Interpretation:

- A high compiler score on the same view with a low model-source score isolates
  a **synthesis** failure on those cases.
- A low compiler score does not prove that the evidence was insufficient; the
  compiler is conservative about absence and may itself fail. It is a lower
  bound on synthesis quality conditional on the view, not the true ceiling.
- The compiler is not a competitor system and its score is not a method win.

Do not claim "the compiler proves the evidence was sufficient". The supported
claim is: "on the same acquired view, the deterministic compiler completed more
cases correctly than the model; for those cases, acquisition is not the
bottleneck."

## 6. Fixed-evidence positive control

Before interpreting model failures, establish that the apparatus can succeed.
The fixed-evidence control supplies all visible rows plus a per-variable
retrieval certificate and the visible conflicts. The frozen compiler must reach
100/100 on CC, ESC, gates A/B/C, and direct-full before any model run.

This control:

- rules out "the harness cannot produce a correct report";
- does not show that any model can use the same evidence;
- is not a model result and must be reported as an apparatus check.

## 7. Views and gate context

Gates must run on the **view whose evidence the report cites** (`view_case`),
not on the oracle ledger. The evaluator receives both the oracle full case and
the view case: the oracle supplies labels and latest/change ground truth; the
view supplies what the report was allowed to cite.

Scoring an oracle-view report with `--view oracle` is a diagnostic ceiling
check. Scoring an acquired-view report uses `--view initial` plus the agent's
query log.

## 8. Statistics

- Report exact Clopper–Pearson confidence intervals for proportions. Do not use
  normal-approximation intervals at these sample sizes.
- For paired arms on the same cases, use an exact paired McNemar test; report
  the discordant counts.
- Pre-register the panel, thresholds, and stopping rules before seeing model
  outcomes. Do not adapt the panel after the first model result.
- Judge each model separately. Pooling across models requires a pre-specified
  rule.
- A model arm with fewer than 30 accepted reports is **not adjudicable** for a
  report-synthesis claim. Report it as format-limited or inconclusive; do not
  call it a counterexample.
- Report every number with its denominator.

## 9. Minimum reporting table

For each model and arm:

| Field | Value |
|---|---|
| Model, revision, quantization, backend | exact identifiers |
| Cases attempted / completed | N |
| Accepted model reports | count |
| Gate-rejected parsed | count |
| Parse or cap failures | count |
| System CC (with fallback) | count / N, 95% CI |
| Model-source CC | count / accepted, 95% CI |
| System ESC | count / N, 95% CI |
| Model-source ESC | count / accepted, 95% CI |
| Raw core | count / raw parsed |
| Same-view compiler CC | count / N |
| Fallback-correct count | count / system CC |

## 10. Claim boundaries

Supported by these endpoints:

- Whether evidence was visible and acquired under the budget.
- Whether a report satisfied the evidence contract.
- Whether final system success came from the model or deterministic fallback.
- Whether a synthesis gap exists conditional on the acquired view.
- Reproducibility of the programmatic labels and scoring.

Not supported:

- Clinical accuracy, diagnostic correctness, treatment appropriateness.
- Clinical utility, safety, workflow benefit, or deployment readiness.
- "The model is generally incapable" beyond the tested models and panels.
- "Compiler/template is a clinical solution."
- Construct validity of the programmatic labels against blinded clinical
  judgment, unless a separate blinded construct-validity audit was performed
  and reported as such.

Human review, when performed, is a **construct-validity audit** of the
programmatic scorer. It is not clinical validation and not clinical sign-off.