# Exploratory 32B model-scale run — v2 preregistration

**Version:** `QUERY_PREREG_32B_EXPLORATORY_V2_20261109_01`
**Status (public release update):** the protocol was frozen before execution. The v2 run completed with `status=ok`, 400 reports across 100 cases, and 481 model calls (see `REPRODUCE.md`).
**Parent:** `QUERY_PREREG_32B_EXPLORATORY_20261106_01` (v1), SHA256
`4990a7be2bf186559b1830941358f049b2bc71d27fce4cdc27e30ac36865ad16`.
**Scope:** exploratory / secondary. Not confirmatory, not a revision of the
frozen 14B formal analysis, and not a clinical result.
**Clinical signoff:** none. All labels remain programmatic reference labels.

## 1. Reason for v2

The v1 full run stopped at `qform2-066` with `status=runtime_failure` after 65
complete cases (260 reports). The runner logged only the exception type
(`TypeError`) and the case key; it did not preserve a traceback or a report for
that case. The 65 partial cases are not a 100-case result and are not pooled
with v2.

Static inspection shows that the frozen gates contain set-membership checks on
model-provided values. If a model emits a JSON list/dict where a string is
expected, those checks can raise `TypeError: unhashable type: 'list'` instead of
returning an ordinary gate failure. The frozen evaluator can also raise on a
malformed nested report object. The exact field at `qform2-066` is unrecoverable
from the preserved v1 artifacts; v2 fixes the failure class, not a guessed field.

## 2. What changes in v2

Only the exception handling around the frozen rules changes:

| Component | v1 | v2 |
|---|---|---|
| Cohort | formal 100 | same formal 100, same order |
| Arms | D/E/Q_agent/Q_compiler 32B | same four arms |
| Model | Qwen3-32B-AWQ, greedy, 4096 | same |
| Prompts | `prompt_v4_20261105`, `query_planner_v3_20261105` | same |
| Query environment / budgets | inherited | same |
| Compiler | `query_compiler_20261105_01` | same |
| Frozen gates | `gates_v4_20261105` | `gates_v4_20261109_01` exception guard |
| Frozen evaluator | `evaluate_query_20261105_02` | `evaluate_query_20261109_01` exception guard |

The guarded gate calls the four frozen gate functions unchanged. If one gate
raises on malformed model output, the guard records that gate as failed with
`field=exception:<TypeName>` and continues to the next gate. The guarded
evaluator calls the frozen evaluator unchanged; if it raises on a malformed
report, the guard re-evaluates `None` (the evaluator's own invalid-report path)
and adds `evaluation_exception=<TypeName>`.

This is a robustness change, not a scoring change. The offline differential
validation must show identical gate and evaluation results for every valid
frozen 14B report before the 32B v2 run is admissible:

- formal 900/900: 0 gate exceptions, 0 gate mismatches, 0 evaluation
  mismatches, 0 stored-evaluation mismatches;
- replication 400/400: same;
- synthetic malformed objects: old path raises or changes behavior; guarded
  path returns a gate failure or an invalid evaluation.

Validation artifact:
`08_query_env_20261105_01/runs/query_32b_v2_diagnostic_20261109_01/OFFLINE_GUARD_VALIDATION_20261109_01.json`.

## 3. Design and endpoints (unchanged from v1)

- Cohort: the same 100 patient-disjoint formal cases, same order, same
  cutoff/availability contract, no new cases, no exclusions, no re-sampling.
- Arms:
  - `D_initial_32B` — raw 32B object on the initial view (diagnostic).
  - `E_initial_32B` — gated 32B report on the initial view.
  - `Q_agent_32B` — 32B gap-aware planner + gated 32B report.
  - `Q_compiler_32B` — deterministic compiler on the `Q_agent_32B` view; no
    additional model call.
- D/E share one generation per case.
- Deterministic `T_*` arms are not rerun; the frozen 14B `T_rule` remains the
  reference.
- Primary exploratory endpoint: `correct_completion` (CC) for `E_initial_32B`,
  `Q_agent_32B`, and `Q_compiler_32B`; count/100 with Wilson 95% interval.
- Secondary: ESC, `final_source` distribution, model-sourced CC, gate
  cleanliness, acquisition completeness, paired 2x2 versus the frozen 14B
  counterparts. All descriptive; no confirmatory claim, no multiplicity-adjusted
  claim, no clinical claim.

## 4. Execution preconditions

The v2 run may start only when all of the following hold:

1. The exact v1 32B weights are present locally and their per-file SHA256 match
   `qwen32b_model_files_20261106_01.sha256`.
2. A GPU with at least 24 GB is available; the v1 preflight peak was 21.012 GiB
   allocated / 21.262 GiB reserved on an RTX 4090. A 12 GB GPU is not sufficient
   for the same configuration.
3. The v2 runner is frozen, its prereg SHA256 matches, and the offline guard
   validation is `admissible=true`.
4. A smoke run on three cases, including `qform2-066`, completes with
   `status=ok` and writes all 12 reports.

Current environment check (2026-11-09): **not met**. The available GPU is an
RTX 3080 Ti with 12,288 MiB; the 32B weights are absent; `/dev/shm` has 15 GB
and the root filesystem has 5.9 GB free. The run is therefore prepared but not
started. No down-scaling, CPU-offload surrogate, or different quantization may
be substituted without a new preregistration.

## 5. Stopping and deviation rules

- Any CUDA OOM, model-load failure, parser/runtime exception outside the guarded
  gate/evaluator path, or prompt over 20,000 tokens: write
  `status=runtime_failure`, stop, preserve partial reports, and report the
  exact count. No retry, no prompt repair, no case replacement.
- A gate or evaluator exception inside the guarded path is an outcome, not a
  run failure. It must be counted and reported; it may not be silently discarded.
- No changes to cohort, arms, prompts, gates, evaluator, or compiler after this
  freeze. Any deviation is recorded in a deviation note with timestamp and reason.
- v1's 65 partial cases are reported separately as an incomplete engineering
  run only. They are never pooled with v2, never used for a 100-case endpoint,
  and never merged into the frozen 14B analysis.

## 6. Analysis and reporting

- Analyze all 100 cases and all v2 reports; no exclusions.
- If v2 stops early, report the exact count and do not impute missing arms.
- Report v1 and v2 side by side only as exploratory engineering records; the
  paper's primary tables remain the frozen 14B results.
- The paper may add an "Exploratory model-scale check" subsection and table. It
  must label the run exploratory, paired, N=100, and not clinically validated.
- Raw reports and per-case outputs stay mode-0600 and local. Logs and paper text
  contain aggregate counts, case keys, arm names, source labels, gate codes, and
  exception type names only — no patient IDs, no row-level clinical values.
- No answer key or patient data is packaged or transmitted.

## 7. Freeze

This file is frozen by SHA256 in the v2 run manifest and sentinel. Any later
edit creates a new version; this version is never overwritten.

**No clinical signoff; programmatic reference labels.**