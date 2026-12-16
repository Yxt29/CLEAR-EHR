# Fixed-evidence cross-family preregistration v3 — panel-expansion amendment

**Version:** `QUERY_PREREG_FIXED_EVIDENCE_V3_20261112_01`  
**Status:** frozen before any new model generation. No v2/v3 model run has
started. v2 remains frozen and unmodified.  
**Parent:** `QUERY_PREREG_FIXED_EVIDENCE_V2_20261112_01`, SHA256
`fcb2f2eadad26266f59a69e839d77d88114e39b2e2d87ff3b665b1d51f5e1e97`.  
**Amendment type:** pre-outcome panel expansion. No v2/v3 outcome has been
observed. This amendment changes only the model panel and the engineering
reserve rule; every other v2 provision remains in force.  
**Scope:** prospective, pre-registered benchmark/engineering study with
pre-specified decision thresholds. It is not a confirmatory clinical trial,
not clinical validation, and not a patient-outcome study.  
**Clinical signoff:** none. All labels remain programmatic reference labels.  
**Data boundary:** local inference only. No external LLM API. No
MIMIC-derived prompt may be sent to an external service.

---

## 1. Why this amendment exists

The v2 panel has three primary models: Qwen3-8B, Llama-3.1-8B-Instruct, and
Mistral-7B-Instruct-v0.3. Two of the three were released in 2024. A
three-family, one-scale panel is enough to answer the narrow v2 question, but
it is thin for a top-tier benchmark paper: reviewers will ask whether the
finding survives a fourth independent family and a newer model generation.

The host has one RTX 4090 with 24 GB and the frozen apparatus forbids
quantization and CPU offload. Under BF16, a 7–9B model is the practical ceiling:
weights are about 14–18 GB, leaving room for the 15k-token prompt and 4096
generated tokens. A 12B or 14B BF16 model does not fit; the existing 32B-AWQ
run is quantized and historical and cannot enter this panel.

This amendment therefore:

1. adds **one matched-scale independent family**, GLM-4-9B-0414 (9B, 2025,
   MIT), making the primary matched-scale panel four independent families;
2. adds **two newer small models**, Phi-4-mini-instruct (3.8B, 2025, MIT) and
   Gemma-3-4B-it (4B, 2025), as secondary models that test whether the pattern
   persists in a newer generation at a smaller scale;
3. adds an optional **within-family generation update**, Ministral-8B-Instruct-2410,
   as a secondary descriptive comparison against Mistral-7B-Instruct-v0.3;
4. pre-specifies an **engineering reserve list** for model-load/OOM/license
   failures, with a fixed order and no outcome-based substitution.

The primary family claim is still restricted to the matched 7–9B panel. The
small models and the generation update cannot support a matched-scale family
claim, and none of the new models can turn the study into a model-population
or frontier-model claim.

## 2. Model panel

All models run locally, in BF16, with no quantization, no CPU offload, greedy
decoding, and `max_new_tokens=4096`. Each model uses its native chat template.
`enable_thinking=False` is passed only when the template exposes that argument;
the template behavior and hash are recorded per model. The same frozen report
prompt, schema, format contract, conflict contract, and sentinel are used for
every model. No model-specific hint, repair, retry, or output post-processing is
allowed.

### 2.1 Primary matched-scale panel (7–9B class, four independent families)

| Role | Model ID | Family | Params | Release | License | Precision |
|---|---|---|---:|---|---|---|
| Qwen reference/control | `Qwen/Qwen3-8B` | Alibaba Qwen | 8.2B | 2025-04 | Apache-2.0 | BF16 |
| Primary non-Qwen | `meta-llama/Llama-3.1-8B-Instruct` | Meta Llama | 8.0B | 2024-07 | Llama 3.1 Community License | BF16 |
| Primary non-Qwen | `mistralai/Mistral-7B-Instruct-v0.3` | Mistral AI | 7.2B | 2024-05 | Apache-2.0 | BF16 |
| Primary non-Qwen | `zai-org/GLM-4-9B-0414` (historical alias `THUDM/GLM-4-9B-0414`) | Zhipu GLM | 9B | 2025-04 | MIT | BF16 |

The label “matched-scale” means the 7–9B class, not exact parameter matching.
GLM is about 0.8–1.8B larger than the other three; this is recorded as a
limitation, not adjusted away.

Qwen3-8B is the local reference and uses revision
`b968826d9c46dd6066d109eabc6255188de91218`. The other three revisions must be
resolved to full 40-hex commits and recorded, with per-file SHA256, in the
pre-run `MODEL_VERIFICATION_MANIFEST` addendum before Stage 1. No floating
branch, tag, or `main` revision is allowed.

### 2.2 Secondary small/newer models (not matched scale)

| Role | Model ID | Family | Params | Release | License | Precision |
|---|---|---|---:|---|---|---|
| Secondary small/newer | `microsoft/Phi-4-mini-instruct` | Microsoft Phi | 3.8B | 2025-02 | MIT | BF16 |
| Secondary small/newer | `google/gemma-3-4b-it` | Google Gemma | 4B | 2025-03 | Gemma Terms of Use | BF16 |

These models answer a different, secondary question: does the same
report-synthesis failure appear in a newer, smaller generation? They are not
pooled with the 7–9B panel, cannot substitute for a primary family, and cannot
support a family-general claim. Their scale is a confound and is reported as
such.

Gemma is gated and requires acceptance of the Gemma Terms. If access is not
available before Stage 1, it is recorded as not evaluable. It is not replaced
by a different Gemma size, a quantized copy, or an unlicensed mirror.

### 2.3 Secondary Llama-backbone model (unchanged)

| Role | Model ID | Family | Params | Release | License | Precision |
|---|---|---|---:|---|---|---|
| Secondary only | `deepseek-ai/DeepSeek-R1-Distill-Llama-8B` | DeepSeek R1 distill on Llama backbone | 8B | 2025-01 | MIT | BF16 |

DeepSeek is not an independent pretraining family and cannot enter the primary
family claim. It remains a secondary comparison, as in v2.

### 2.4 Optional within-family generation update

| Role | Model ID | Family | Params | Release | License | Precision |
|---|---|---|---:|---|---|---|
| Secondary generation update | `mistralai/Ministral-8B-Instruct-2410` | Mistral AI | 8B | 2024-10 | Mistral Research License | BF16 |

This model is run only after the primary Stage 2 is complete and only if
compute and storage allow. It is compared descriptively with
Mistral-7B-Instruct-v0.3; it is not an independent family and is not pooled
with the primary panel. It cannot be used to rescue or replace Mistral-7B.

### 2.5 Engineering reserve list (fixed order)

A primary model that cannot be loaded or run at BF16 may be replaced **before
any outcome is observed** by the next model on this fixed list:

1. `tiiuae/Falcon3-7B-Instruct` (TII Falcon, 7B, 2024-12)
2. `internlm/internlm2_5-7b-chat` (Shanghai AI Lab, 7.8B, 2024-07)

Rules:

- Reserve substitution is allowed only for a documented engineering failure:
  model load failure, BF16 OOM at the longest dev prompt plus 4096 generated
  tokens, tokenizer/prompt-template failure, or license/access failure before
  any outcome.
- The failed model, the failure reason, the reserve model, and all engineering
  logs are reported. The reserve model is then analyzed as a primary
  matched-scale model.
- No substitution is allowed after any outcome is observed, after a partial
  primary run, or because a model’s results are uninteresting.
- If more than one primary model fails and the reserve list is exhausted, the
  panel is reported as reduced; the study does not add an unlisted model.
- This engineering-reserve rule amends only v2’s “not replaced by a smaller,
  quantized, or different model” sentence. It applies only to documented
  pre-outcome engineering/access failures; it does not permit outcome-based
  substitution.

### 2.6 Explicit exclusions

- 12B/14B BF16 models: do not fit on 24 GB with the frozen prompt and output
  budget. They are not quantized to fit.
- Qwen3-14B and Qwen3-32B: historical only. The 32B model is AWQ (4-bit) and
  cannot be pooled with the BF16 panel. Neither enters the primary or secondary
  v3 panel.
- Frontier/API models: excluded by the PhysioNet DUA and the local-inference
  boundary. No MIMIC-derived prompt is sent to an external service.
- Any model requiring quantization, CPU offload, a reduced context, prompt
  truncation, or a model-specific prompt to fit: not evaluable, not replaced
  outside the reserve rule.

## 3. What stays identical to v2

The following are unchanged and remain governed by v2:

- Primary cohort `query_replication_v1_20261107_01`, N=100, patient-disjoint,
  sorted filename order; no new cases, no exclusions, no re-sampling.
- Development set `query_dev_v2_20261105_01`, first 20 sorted cases
  (`qdev2-001`–`qdev2-020`), engineering only; outcomes never pooled.
- V*: all eligible full-ledger rows, sorted, plus visible conflict groups; no
  oracle status or labels.
- Retrieval certificate: one full-window entry per required variable
  (`resp_rate`, `spo2`, `fio2`, `pf_ratio`), `n_matched` equal to the V* row
  count for that variable, zero when absent.
- Arms: `R_fixed` primary report-only (no planner, no fallback);
  `Q_agent` end-to-end secondary; `E_initial`, `D_initial`, `Q_compiler`
  secondary; `R_fixed_control` deterministic; `R_fixed_constrained` not run.
- Frozen prompt `prompt_v4_20261105`, schema, contracts, sentinel.
- Frozen gates, evaluator, compiler, and query environment.
- Three metrics and denominators: ① model-sourced correct / all; ②
  gate-accepted / all; ③ gate-accepted and correct / gate-accepted, using
  all-four-gate acceptance with an A/B/C-clean sensitivity and a D-only
  failure count.
- Exact Clopper–Pearson intervals; common accepted subset; no pooling of a
  family for the primary claim.
- Thresholds: upper <10% = frequent failure; upper <5% = near-zero; lower >10%
  = not established as frequent; otherwise indeterminate. At least 30 accepted
  reports are required for a directional read; 0/30 is directional only; 0/72
  is needed to support upper <5%.
- No adaptive rules: no outcome-dependent model addition/removal, no
  outcome-dependent N, no case selection, no “one correct means the family
  works,” no “one failure means all LLMs fail.”
- Stopping, deviation, reporting, and claim-boundary rules in v2, as amended in
  Sections 2.5 and 7 below for model-level engineering failures.

## 4. Engineering preconditions before any outcome

For each candidate model, on the 20-case dev set:

1. Load in BF16 on the 4090 with `device_map="auto"`; assert every parameter is
   on `cuda:0` and no CPU/disk offload is present.
2. Tokenize the longest dev prompt with the model’s own tokenizer; record
   prompt tokens. Require `prompt_tokens + 4096 <= model_max_context`.
3. Generate on at least one dev case with greedy decoding and
   `max_new_tokens=4096`; record peak GPU memory, load seconds, generation
   seconds, parse outcome, and template hash.
4. Confirm the frozen parser can read the output without repair. Parse failure
   is a result, not an engineering failure; only load/OOM/tokenizer/template/
   context failures count as engineering failures.
5. Record the exact model revision (40-hex), per-file SHA256, license, tokenizer
   hash, chat-template hash, and `enable_thinking` behavior in
   `MODEL_VERIFICATION_MANIFEST_20261112_01.json`.

If a model fails any engineering precondition, it is not run on the primary
cohort. The failed check and the reserve decision are reported before any
outcome is inspected.

## 5. Metrics, analysis, and interpretation

The primary endpoint remains metric ③: among gate-accepted model reports, the
proportion that is correct. The primary panel is the four matched-scale models
in Section 2.1 (or a reserve substitution made under Section 2.5 before any
outcome). Each model gets its own exact 95% interval and its own threshold
statement. There is no pooled four-family estimate and no formal between-model
significance test for the primary claim; the study is descriptive at the model
level.

The primary question is:

> In each of the four matched-scale model families, when all models receive the
> same confirmed-sufficient evidence view and the same absence-declaration
> basis, is report-synthesis failure frequent (exact upper bound <10%)?

Secondary analyses:

- Metric ① and metric ② for every model.
- Raw-parsed core completion (frozen evaluator with `gate_results=None`), as a
  post-hoc content diagnostic only.
- Parse/cap failures, gate-rejected parsed reports, and D-only failures.
- Small-model results (Phi, Gemma), reported separately; no matched-scale or
  family claim.
- Ministral generation update, descriptive only.
- `Q_agent` system-level completion, fallback reliance, acquisition
  completeness, and ESC, as secondary system-level outcomes.
- Engineering failures and reserve substitutions, reported in full.

No outcome-dependent model selection. All four primary models are run
regardless of each other’s results. A model that is not evaluable is reported;
the others continue. A model that is evaluable but has a zero numerator is a
result, not a reason to add or drop a family.

## 6. Execution stages

**Stage 0 — completed.** V* positive control: CC 100/100, ESC 100/100,
A/B/C-clean 100/100, direct-full-view 100/100. Artifacts:
`08_query_env_20261105_01/runs/fixed_evidence_control_20261112_01/` (JSON SHA256
`804e723f99a4f2d0e02d952ee534272f79c351c9bea7dccf8d488bffc16bb5c7`).

**Stage 1 — dev engineering (N=20, no outcome analysis).** Run all candidate
models through Section 4. This stage may not choose the panel by outcome; it
only records engineering feasibility and can trigger the reserve rule.

**Stage 2 — primary `R_fixed`, full N=100.** Run the four matched-scale models.
Run all four unless a model failed engineering. No model is skipped because
another model’s result is already known.

**Stage 2b — secondary small models, full N=100.** Run Phi-4-mini and Gemma-3-4B
with `R_fixed`. These are separate from the primary panel.

**Stage 2c — optional generation update, full N=100.** Ministral-8B, only after
Stage 2 is frozen and only if compute/storage allow.

**Stage 3 — `Q_agent`, full N=100, secondary system-level.** Run for the four
primary models only after Stage 2 outputs are frozen. This tests whether the
end-to-end agent still relies on template fallback after the family expansion.

**Stage 4 — DeepSeek, optional.** Existing secondary backbone comparison; not
part of the primary or secondary v3 panel.

Case order is the sorted filename order. No case is selected by outcome. All 100
cases are analyzed for every model that reaches Stage 2.

## 7. Stopping and deviation rules

- **Model-level engineering failure:** stop that model, preserve partial
  reports, do not retry, do not downscale, do not quantize, do not change the
  context or token cap, do not alter the prompt. Apply the reserve rule only if
  no outcome has been observed.
- **Model-level runtime failure during Stage 2:** stop that model, preserve
  partial reports, do not retry or substitute; report the partial run as not
  evaluable for the 100-case endpoint. Other models may continue.
- **Study-level pause:** if more than one primary model fails engineering and
  the reserve list is exhausted, pause and report; do not add an unlisted model.
- **No post-freeze changes** to the panel, cohort, V*, certificate, prompt,
  gates, evaluator, compiler, precision, token cap, metrics, thresholds, or
  analysis after the first outcome is observed.
- Model weights are not run artifacts. They may be deleted after a run to free
  space; the revision, per-file SHA256, and manifest are retained.

## 8. Reporting and claim boundary

Every model report includes: model ID, family, parameter count, release date,
license, revision, tokenizer/template hashes, precision, prompt tokens, peak
GPU memory, accepted/parse/gate-rejected/raw counts, metric ①/②/③ with exact
95% intervals, raw-core diagnostic, system-level CC/ESC/fallback/acquisition
where applicable, and any engineering failure.

The claim boundary is:

- The primary claim covers **four independent model families in the 7–9B
  class**, under one frozen harness, one frozen evidence view, and one frozen
  evaluator. It does not cover the model population, frontier/API models,
  12B+ BF16 models, quantized models, or clinical practice.
- The small models are secondary and confounded by scale. They cannot support a
  family-general claim.
- DeepSeek is not an independent family. Ministral is not an independent
  family.
- This is a programmatic benchmark audit. It is not clinical validation, not a
  patient-outcome study, and not a claim of clinical utility or safety.
- A zero numerator in one family is not evidence that all LLMs fail; a nonzero
  numerator in one family is not evidence that the family “works.”

## 9. Publication positioning (not part of the endpoint)

Panel expansion is necessary but not sufficient for a top-tier submission. The
highest-leverage additional components are:

1. **External cohort.** A second database or care setting (for example eICU or
   a temporally/site-separated MIMIC cohort) would test transportability. This
   requires a separate preregistration and data-access review; it is not part
   of v3.
2. **Benchmark release.** Code, task generator, frozen evaluator, synthetic
   example cases, and a reproducibility package with no PHI. MIMIC-derived
   row-level data cannot be released.
3. **Blinded clinician reader study.** A stratified sample rated by clinicians
   for construct validity, explicitly not clinical validation or signoff.
4. **Agent-scaffold ablation.** A separate preregistration per v2 Section 12,
   holding models, V*, gates, evaluator, decoding, and budget fixed and varying
   only the scaffold.

Realistic venues include Q1 medical-informatics journals (JAMIA, npj Digital
Medicine, JBI/JBHI) and CS benchmark tracks. No venue is guaranteed; the panel
alone does not create a Q1 contribution.

## 10. Frozen references and audit trail

- v2 prereg: `QUERY_PREREG_FIXED_EVIDENCE_V2_20261112_01.md`, SHA256
  `fcb2f2eadad26266f59a69e839d77d88114e39b2e2d87ff3b665b1d51f5e1e97`.
- Denominator erratum: `10_paper_20261105_01/CLEAR_EHR_DENOMINATOR_ERRATUM_20261112_01.md`,
  SHA256 `dc93bf35d895fd46c9538760be4c928a4df1b1a787ecafd99400fcdced1f6407`.
- V* positive control JSON: SHA256
  `804e723f99a4f2d0e02d952ee534272f79c351c9bea7dccf8d488bffc16bb5c7`.
- This v3 file is frozen at the SHA256 recorded in its companion `.sha256`
  file and in the supplement manifest.
- The pre-run `MODEL_VERIFICATION_MANIFEST_20261112_01.json` may record
  resolved revisions, per-file hashes, license/access status, tokenizer and
  template hashes, and dev engineering results. It may not change model IDs,
  the primary panel, the reserve order, the cohort, the arms, the metrics, or
  the thresholds.

---

## 中文摘要（关键决定）

- **v3 只扩模型面板，不改 v2 的队列、V*、臂、提示、门禁、评测器、指标、阈值与停止规则。** v2 保持冻结；本文件在任何新模型生成前冻结。
- **主面板四个独立家族（7–9B）**：Qwen3-8B、Llama-3.1-8B-Instruct、Mistral-7B-Instruct-v0.3、GLM-4-9B-0414。这样“换家族”从 3 个家族增至 4 个，且全部 BF16、无量化、无 offload。
- **次要小模型**：Phi-4-mini-instruct（3.8B）、Gemma-3-4B-it（4B）。它们检验“新一代小模型是否仍出现同样瓶颈”，但**不与 7–9B 主面板合并**，不能支撑家族级结论；尺度是混杂因素。
- **可选代际更新**：Ministral-8B-Instruct-2410 对 Mistral-7B-v0.3 的描述性比较；同家族，不能当独立家族。
- **DeepSeek 仍是次要**：Llama 骨干蒸馏，不是独立家族。
- **24GB 硬约束**：BF16 下 7–9B 是上限；12B/14B 装不下，不量化、不 offload、不截断提示。32B-AWQ 是历史量化结果，不并入。
- **工程预备模型**：Falcon3-7B-Instruct、InternLM2.5-7B-Chat，固定顺序；只在**看到任何结果之前**因加载/OOM/许可失败替换，且失败模型与替换原因全部报告；看到结果后不得替换。
- **主判据不变**：每个主模型单独算指标③（门禁接受且正确/门禁接受）与精确 95% CI；upper <10% 为 frequent failure，<5% 为 near-zero，lower >10% 为 not established，否则 indeterminate；≥30 accepted 才可读方向，0/72 才支持 <5%。
- **不设自适应**：四个主模型无论彼此结果如何都跑；不因一例正确/失败增减家族；不按结果改 N 或选病例。
- **一区现实**：加模型是必要补丁，不是充分条件。更高杠杆是外部队列、benchmark 发布、盲法临床阅读研究、agent scaffold 消融；这些需另行预注册。
- **未启动任何模型 run、未调用 API、未下载权重。** 等明确授权后再做 Stage 1 dev 工程检查。