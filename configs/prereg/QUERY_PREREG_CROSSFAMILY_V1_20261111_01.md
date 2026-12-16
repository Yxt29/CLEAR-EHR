# Exploratory cross-family run — preregistration

**Version:** `QUERY_PREREG_CROSSFAMILY_V1_20261111_01`
**Status:** frozen before execution; no full run has been started.
**Parent:** `QUERY_PREREG_32B_EXPLORATORY_V2_20261109_01`, SHA256
`669e8476b21b4acca3a3d5897769b12f1b760d7b34715186d1fa4af2555f6edd`.
**Scope:** exploratory / secondary. Not confirmatory, not a revision of the
frozen 14B formal analysis, and not a clinical result.
**Clinical signoff:** none. All labels remain programmatic reference labels.

## 1. Question

The frozen Qwen3-14B formal and replication runs show a dissociated result:
the gap-aware agent acquires a complete required-variable view in most cases,
but no model-sourced report passes the primary endpoint; every system-level
success is a deterministic template fallback. The exploratory Qwen3-32B check
raises the system score but again produces zero correct model-sourced reports.

This run asks whether that model-sourced failure is specific to Qwen3, or
whether it also appears in a non-Qwen model at a matched 8B size. It is a
cross-family replication of the attribution pattern, not a new benchmark and
not a clinical evaluation.

## 2. Models and roles

| Role | Model | Resolved revision | Backbone | Precision | Thinking switch |
|---|---|---|---|---|---|
| Cross-family arm | `deepseek-ai/DeepSeek-R1-Distill-Llama-8B` | `6a6f4aa4197940add57724a7707d069478df56b1` | Llama (DeepSeek-R1 distillation) | BF16, no quantization | no explicit switch in the chat template |
| Size/family control | `Qwen/Qwen3-8B` | `b968826d9c46dd6066d109eabc6255188de91218` | Qwen3 | BF16, no quantization | `enable_thinking=False` where the template exposes it |

The DeepSeek model is a DeepSeek-released R1 distillation on a Llama backbone.
It is deliberately not described as a native DeepSeek architecture: it changes
both pretraining family and post-training recipe relative to Qwen3, which is
the relevant contrast for the "only Qwen?" question. A native-architecture
DeepSeek-V2-Lite check is not part of this run because its 2.4B active
parameter count would confound family with capacity.

Both models run locally. No external API, no training, no model-weight
modification, and no quantization, CPU offload, or down-scaling.

## 3. Design

- Cohort: the same 100 patient-disjoint formal cases, same order, same
  cutoff/availability contract, no new cases, no exclusions, no re-sampling.
- Arms per model (the suffix is `DS8B` for DeepSeek and `Q8B` for Qwen3-8B):
  - `D_initial_<suffix>` — raw model object on the initial view (diagnostic).
  - `E_initial_<suffix>` — gated model report on the initial view.
  - `Q_agent_<suffix>` — gap-aware planner + gated model report.
  - `Q_compiler_<suffix>` — deterministic compiler on the `Q_agent_<suffix>`
    view; no additional model call.
- D/E share one generation per case.
- Deterministic `T_*` arms are not rerun. The frozen 14B `T_rule` remains the
  reference; the frozen 14B `Q_agent` remains the primary historical comparator.
- Prompt content, query environment, budgets (3 queries, 10 rows per query,
  30 new rows, 3 variables per query), compiler (`query_compiler_20261105_01`),
  gates (`gates_v4_20261109_01_exception_guard`), and evaluator
  (`evaluate_query_20261109_01_exception_guard`) are inherited unchanged.
- Decoding: greedy, `max_new_tokens=4096`, no retry, no repair, no
  model-specific prompt edit. Only the tokenizer chat template differs by
  model; that difference is recorded in the backend manifest.
- The DeepSeek chat template has no explicit thinking switch. Its reasoning
  traces are therefore not suppressed. This is part of the model's behavior and
  is reported, not hidden. Qwen3-8B uses the frozen `enable_thinking=False`
  path where available.

## 4. Endpoints

Primary descriptive endpoint for each model's `Q_agent` arm:

- model-sourced correct completions / model-sourced reports (parsed outputs
  whose final source is `model`), with Wilson 95% CI;
- system-level `correct_completion` / 100 (descriptive);
- template-fallback correct completions / template reports;
- acquisition-complete count / 100;
- parse-failure and output-cap counts.

Secondary: `evidence_sufficient_completion`, `final_source` distribution,
gate cleanliness, mean queries/new rows, and paired 2x2 comparisons versus the
Qwen3-8B control and the frozen Qwen3-14B arm on the same cases (exact McNemar;
exploratory, unadjusted).

The Qwen3-8B arm is a size/family control, not a second primary. It separates
"8B capacity is too small" from "the failure is Qwen3-specific." The DeepSeek
arm is the cross-family test.

## 5. Pre-specified interpretation rules

These rules are fixed before execution and are descriptive, not a formal
non-inferiority test.

1. If the `Q_agent` model-sourced total is **>= 50/100** and model-sourced
   correct is **0**, report "cross-family consistent with the negative result."
   Rationale: 0/50 has a Wilson 95% upper bound near 7%; 0/71 (the 14B arm) is
   tighter, but 50 parsed outputs is the minimum this run treats as adequately
   informative.
2. If the model-sourced total is **30–49/100** and correct is **0**, report
   "directional but underpowered"; do not use the phrase "replicates."
3. If the model-sourced total is **< 30/100**, report "format-limited /
   inconclusive for report synthesis." The run may still describe pipeline
   compatibility and parse/cap behavior, but it cannot adjudicate whether the
   model can construct a correct report.
4. If model-sourced correct is **> 0**, report the count, Wilson CI, and the
   gap-stratum distribution as a **counterexample**. The Qwen3-only negative
   result is then explicitly bounded, not generalized.

Parser sensitivity: the frozen first-balanced-JSON extraction is primary. An
offline sensitivity re-extracts the last balanced JSON object from the same raw
model outputs. If at least 10 cases change correctness under the last-JSON
rule, the run is labeled **parser-sensitive** and no cross-family claim is made
from the primary extraction.

Budget sensitivity: if the smoke run shows output-cap or parse failure above
50% for `Q_agent`, the full 100-case run still uses 4096 as the primary
protocol. After the full run, a paired 20-case 8192-token diagnostic may be run
for both models; it is reported separately and cannot replace the primary.

## 6. Execution preconditions

The full run may start only when all of the following hold:

1. Both model directories are present at `/dev/shm/models/`, their per-file
   SHA256 are recorded, and the resolved revisions match Section 2.
2. A GPU with at least 24 GB is available. Both models are BF16 and must fit
   without quantization or CPU offload; a smaller GPU is a stop condition, not
   a reason to down-scale.
3. The runner and this prereg are frozen; the runner's `PREREG_SHA256` matches
   this file.
4. A smoke run on three formal cases, including `qform2-066`, completes with
   `status=ok` and writes all 12 reports for each model. Smoke runs use separate
   run directories and are never pooled with the full run.
5. No full run is started for the second model until the first model's full run
   has a sentinel and its report count is complete.

## 7. Stopping and deviation rules

- Any CUDA OOM, model-load failure, parser/runtime exception outside the guarded
  gate/evaluator path, or prompt over 20,000 tokens: write
  `status=runtime_failure`, stop, preserve partial reports, and report the exact
  count. No retry, no prompt repair, no case replacement, no down-scaling.
- A gate or evaluator exception inside the guarded path is an outcome, not a
  run failure. It must be counted and reported; it may not be silently discarded.
- No changes to cohort, arms, prompts, gates, evaluator, compiler, precision,
  or token budget after this freeze. Any deviation requires a dated deviation
  note and a new run version; it may not be patched into a running process.
- If a model cannot be loaded at BF16 on the available GPU, the run stops. A
  quantized or offloaded substitute requires a new preregistration.
- The 32B v1 partial run and the 32B v2 run are not pooled with this run. This
  run is a separate exploratory family.

## 8. Analysis and reporting

- Analyze all 100 cases and all reports; no exclusions, no imputation.
- If a run stops early, report the exact count and do not analyze missing arms
  as if they were complete.
- Report the DeepSeek and Qwen3-8B runs side by side, and report both against
  the frozen Qwen3-14B arm. All comparisons are exploratory and unadjusted.
- Raw model text and per-case reports stay in the controlled run directory,
  mode 0600. Aggregate outputs only in any package or paper table.
- Any integration into the paper is a new version (v07); the frozen v06 paper
  and the frozen 14B/32B analyses are not modified.

## 9. Data and claim boundary

- Programmatic reference labels only; no clinical accuracy, utility, workflow,
  or patient-outcome claim.
- No patient identifiers in logs, manifests, or package artifacts.
- Local inference only. Sending MIMIC-derived prompts to an external API is not
  permitted by the current data-use and local-inference boundary.
- This prereg does not assert that DeepSeek or Qwen3-8B will succeed or fail;
  it fixes the design and the interpretation rules before execution.