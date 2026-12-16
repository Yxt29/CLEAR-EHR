# Fixed-evidence cross-family preregistration v2

**Version:** `QUERY_PREREG_FIXED_EVIDENCE_V2_20261112_01`  
**Status:** frozen before any new model generation. No model run has been started.  
**Parent:** `QUERY_PREREG_CROSSFAMILY_V1_20261111_01`,
`QUERY_PREREG_32B_EXPLORATORY_V2_20261109_01`.  
**Scope:** prospective, pre-registered benchmark/engineering study with
pre-specified decision thresholds. It is not a confirmatory clinical trial,
not clinical validation, and not a patient-outcome study.  
**Clinical signoff:** none. All labels remain programmatic reference labels.  
**Data boundary:** local inference only. No external LLM API. No
MIMIC-derived prompt may be sent to an external service.

---

## 1. Why this run exists

The v07 papers report that every Qwen3 model-sourced report fails the primary
endpoint, while template fallback supplies all system-level successes. The v07
denominator note was wrong: it treated parse/cap failures as part of the
model-sourced denominator. The corrected accounting is frozen in
`10_paper_20261105_01/CLEAR_EHR_DENOMINATOR_ERRATUM_20261112_01.md` and
`08_query_env_20261105_01/runs/raw_content_reanalysis_20261112_01/`.

The correction changes no correctness numerator, but it sharpens the question.
Across the frozen Qwen3 formal and replication arms, key accepted model-report
correctness counts are 0/71, 0/69, 0/73, 0/88, 0/61, 0/75, and 0/48; key raw
parsed correctness counts include 0/90, 0/89, 0/88, 0/85, 0/95, and 0/86, with
0/271 when the three Qwen3 formal sizes are pooled. The zero is not a
gate-subtraction artifact. In the DeepSeek-R1-Distill-Llama-8B
arm, accepted reports are 0/2 (too few to adjudicate), but one of 99 parsed
reports (`qform2-008`) is raw-core correct and is rejected by gates B and C.

This prereg asks the next question without adaptive model selection:

> When all models receive the same evidence view that is confirmed sufficient,
> and the absence-declaration basis is explicit, do Llama-3.1-8B and
> Mistral-7B-Instruct-v0.3 still show frequent failure of report synthesis?

A second, secondary question is whether the end-to-end agent still relies on
template fallback after the family swap. A future agent-scaffold extension is
recorded in Section 12; it is not part of this run.

## 2. Models and panel

The panel is fixed now. No model is added, removed, or substituted based on an
observed outcome.

| Role | Model ID | Revisions | Precision | Thinking switch |
|---|---|---|---|---|
| Qwen3 reference/control | `Qwen/Qwen3-8B` | local `b968826d9c46dd6066d109eabc6255188de91218` | BF16, no quantization | `enable_thinking=False` where the chat template exposes it |
| Primary non-Qwen | `meta-llama/Llama-3.1-8B-Instruct` | resolved 40-hex commit recorded before Stage 1; no floating revision | BF16, no quantization | no explicit switch; record the template behavior |
| Primary non-Qwen | `mistralai/Mistral-7B-Instruct-v0.3` | resolved 40-hex commit recorded before Stage 1; no floating revision | BF16, no quantization | no explicit switch; record the template behavior |
| Secondary only | `deepseek-ai/DeepSeek-R1-Distill-Llama-8B` | local `6a6f4aa4197940add57724a7707d069478df56b1` | BF16, no quantization | no explicit switch; reasoning traces are part of its behavior |

Rules:

- All models run locally, greedy decoding, `max_new_tokens=4096`, no retry,
  no repair, no model-specific prompt hint, no quantization, no CPU offload.
- The DeepSeek arm is a secondary Llama-backbone comparison. It cannot
  substitute for Llama or Mistral, and it is not used for the primary family
  claim.
- The old Qwen3-8B formal result (0/75 accepted, 0/95 raw parsed) is historical.
  It is not pooled with the new replication result. The new Qwen3-8B run is a
  fresh same-cohort reference.
- The Qwen3-14B replication arm is historical only. It is not used to make a
  cross-family claim and is not pooled with the primary panel.
- A model that cannot be loaded at BF16, or whose tokenizer cannot reproduce
  the prompt without corruption, is reported as not evaluable. It is not
  replaced by a smaller, quantized, or different model.

Exact revisions for Llama and Mistral must be recorded in a pre-run
`MODEL_VERIFICATION_MANIFEST` addendum with per-file SHA256. This prereg is not
executable for a full run until that addendum exists. The addendum may record
the resolved commits; it may not change the model IDs.

## 3. Cohort and development set

**Primary cohort:** `query_replication_v1_20261107_01`, 100 patient-disjoint
cases, already frozen and patient-disjoint from the formal cohort. It is new to
the three primary models: Qwen3-8B has only formal results; Llama and Mistral have no
results. The Qwen3-14B replication arm exists on this cohort but is historical
and is not a primary comparator.

This is the frozen replication cohort, not a third cohort. The reason to use it
is that it is patient-disjoint, already audited, unexposed to the three primary
models, and its full-ledger report prompt fits the existing 20k budget on the
Qwen tokenizer (maximum 15,093 tokens before the small fixed certificate). The
formal cohort has a 22,303-token full-ledger case; using it would require a
separate uniform prompt-cap decision. No case is selected by outcome.

No new cases, no exclusions, no re-sampling, no case replacement. Case order is
the sorted filename order. All 100 cases are analyzed; no imputation.

**Development set:** `query_dev_v2_20261105_01` has 30 cases. The fixed
engineering subset is the first 20 sorted case keys (`qdev2-001` through
`qdev2-020`) for interface, tokenizer, VRAM, prompt-length, parse, and
evaluability checks. Development outcomes are never pooled with the primary
cohort and are never used to choose a model or threshold. The remaining 10 dev
cases are not analyzed.

## 4. V*: fixed evidence view and retrieval certificate

For each primary-cohort case, V* is built deterministically:

1. Load the case with the frozen `QueryEnvironment`.
2. Set the visible set to every row in `full_evidence`. The cohort verifier
   asserts `availability_time <= cutoff` and
   `cutoff - landmark_hours <= time <= cutoff` for every row.
3. Build `view = env.report_case()`. This returns all eligible rows sorted by
   `(time, evidence_id)` and the visible conflict groups built from those rows.
4. Do not add oracle status, expected labels, scoring fields, or rows after the
   cutoff. V* contains only what the full eligible record contains.

The required variables are the frozen four:
`resp_rate`, `spo2`, `fio2`, `pf_ratio`. The other visible variables (`pco2`,
`ph`, `po2`) may appear in the report but are not required by the evaluator.

**Retrieval certificate.** For each of the four required variables, build one
entry for the full landmark window `[cutoff - landmark_hours, cutoff]`:

```json
{"query_index": 1, "variables": ["resp_rate"],
 "start_hours_ago": 6, "end_hours_ago": 0, "ok": true,
 "error": null, "n_matched": 14, "n_returned": 14, "n_new_rows": 14}
```

`n_matched` is the number of rows for that variable in V*, and is `0` exactly
when the variable is absent from the full eligible record. This is a retrieval
certificate, not a model-generated query trace and not a deployable budget
trace. It exists so that absence declarations have an explicit, identical
basis for every model. The same certificate is stored for every model.

**Positive control (already run, deterministic, no model calls).** The frozen
compiler on V* plus the certificate reached:

- CC **100/100**
- ESC **100/100**
- A/B/C-clean **100/100**
- direct-full-view **100/100**

Artifacts:

- `08_query_env_20261105_01/fixed_evidence_control_20261112_01.py`,
  SHA256 `9c84b8a7321bab334ad5276c50ea7c0ff142023a5001223a748a15663b20f044`
- `runs/fixed_evidence_control_20261112_01/FIXED_EVIDENCE_CONTROL_20261112_01.json`,
  SHA256 `804e723f99a4f2d0e02d952ee534272f79c351c9bea7dccf8d488bffc16bb5c7`
- `.../FIXED_EVIDENCE_CONTROL_20261112_01.md`,
  SHA256 `112453e9290444ff53f2fe0cf58f39bf0609df986b2cc37606ffb597b5559719`
- `.../FIXED_EVIDENCE_CONTROL_MANIFEST_20261112_01.json`,
  SHA256 `b44ff122ee29bbef7ce9b1edcecb1a441efcbffd8b1efc47348128522b8e12b6`

If the V* construction, certificate, cohort, compiler, gates, or evaluator is
changed, the control must be rerun. If it is not 100/100 on all four checks,
no model run starts. The control is an engineering check; it does not prove
that a model will synthesize correctly.

**Fixed-evidence prompt.** The frozen report prompt
`prompt_v4_20261105` is used unchanged for system/user framing, schema, format
contract, conflict contract, and sentinel. A single uniform certificate block
is appended to the user content for every model:

```text
Fixed-evidence certificate:
- This ledger is the complete eligible record for the landmark window, not a
  recent first-pass subset. It contains every row with availability_time <= cutoff.
- Required variables: resp_rate, spo2, fio2, pf_ratio.
- Present required variables: <sorted list from V*>.
- Absent required variables: <sorted list from V*> (possibly empty).
- For each absent required variable, include an uncertainty with
  reason="missing_data" and an item that names the variable. Do not declare a
  present variable missing.
- No further eligible row exists and no query is available. next_check may say
  that no further eligible row exists within the cutoff.
- Use only the rows above. All other schema, format, conflict, number, time,
  citation, and language rules are unchanged.
```

The block is identical for all models except the two case-specific variable
lists, which are computed from V* and do not contain labels. It is task
metadata, not an oracle answer. The model still must find the latest rows,
copy values and times, cover available required variables, handle conflicts,
and declare the correct status.

**Prompt cap.** Stage 1 measures the exact V*-plus-certificate prompt length
for each model tokenizer. A single common cap is chosen as the smallest value
that (a) covers every primary-cohort case, (b) is at most each model's context
minus 4096 generation tokens, and (c) is identical across the three models. If
one model cannot fit a case under the common cap, that case is not truncated:
the model is recorded as format-limited for that case and the run is not
analyzed as complete. No evidence rows are silently dropped.

## 5. Arms

### 5.1 Fixed-evidence arms (primary question)

For each model (`Q8B`, `L8B`, `M7B`; DeepSeek `DS8B` secondary):

- **`R_fixed_<short>`** — V* + certificate, one report generation. No planner,
  no query, no template fallback. `final_source` is `model` if the object is
  parsed, otherwise `parse_failure`. All four gate results are stored. The
  report is evaluated as-is; a gate failure is an outcome, not a reason to
  replace the report.
- **`R_fixed_control`** — the frozen compiler on V* + certificate. No model
  call. This is the positive control, not a model arm.

No `R_fixed_constrained` arm is run under this prereg. If a structured-output
comparison is added later, it requires a dated amendment that applies one
uniform field/type constraint to all models, keeps the numeric/temporal/
citation/absence checks, and uses no model-specific coercion. It cannot replace
the primary arm.

### 5.2 End-to-end arms (secondary question)

For each model:

- **`Q_agent_<short>`** — frozen gap-aware planner, budgeted queries, gated
  report, deterministic template fallback. Primary system-level arm.
- **`E_initial_<short>`** — initial view, gated report, fallback. Secondary.
- **`D_initial_<short>`** — initial view, raw model object, no gates, no
  fallback. Secondary diagnostic; the initial view may lack evidence.
- **`Q_compiler_<short>`** — frozen deterministic compiler on the
  `Q_agent_<short>` view. No additional model call. Secondary.

`D_initial` and `E_initial` share one generation per case. `Q_agent` adds the
planner calls and one report call. Fixed-evidence `R_fixed` is one report call.
The frozen `T_rule` and all prior run artifacts are not modified or rerun.

## 6. Metrics and denominators

For every arm and every model, report the following. All are over all 100
primary-cohort cases unless stated.

Let, for case *i*:

- `parsed_i` = a dict model object was parsed.
- `abc_i` = gates A/B/C all pass on the model object.
- `all_i` = gates A/B/C/D all pass on the model object.
- `cc_i` = frozen evaluator `correct_completion` on the evaluated object.
- `model_source_i` = `final_source == "model"`.
- `model_correct_i` = `model_source_i and cc_i` (for arms with fallback);
  for `R_fixed`, `model_correct_i = cc_i` because there is no fallback.

**Primary three metrics (as requested):**

1. **Model-sourced correct / all cases:** `sum(model_correct_i) / 100`.
   This answers how often the whole system actually relies on a correct model
   report.
2. **Gate-accepted model reports / all cases:** `sum(all_i) / 100` for
   `R_fixed`; `sum(model_source_i) / 100` for `Q_agent`/`E_initial` (their
   final-source model is equivalent to all gates passing). This answers how
   many model reports pass the current interface/validation.
3. **Gate-accepted and correct / gate-accepted:** `sum(all_i and cc_i) /
   sum(all_i)` for `R_fixed`; `sum(model_source_i and cc_i) /
   sum(model_source_i)` for `Q_agent`/`E_initial`. This is the primary
   conditional success rate for report synthesis. The case composition can
   differ by model; it is not a matched-case comparison.

Because `cc_i` formally requires A/B/C but not D, also report **A/B/C-clean
sensitivity**: `sum(abc_i and cc_i) / sum(abc_i)`, and flag any D-only
failures. The primary metric 3 uses all-four-gate acceptance; the sensitivity
shows whether the D gate alone changes the interpretation.

**Additional metrics:**

4. **Raw parsed content:** `sum(raw_core_i for parsed_i) / sum(parsed_i)`,
   where raw core is the frozen evaluator called with `gate_results=None`.
   This is a content diagnostic, not gate acceptance and not evidence-contract
   correctness. It must not be described as a primary endpoint.
5. **Parse/cap failures:** `sum(not parsed_i) / 100`.
6. **Gate-rejected parsed:** `sum(parsed_i and not all_i) / 100` for `R_fixed`;
   for `Q_agent`/`E_initial`, parsed but final source not model.
7. **System-level CC:** `sum(cc_i on the final object) / 100`. For
   `Q_agent`/`E_initial` this includes template fallback; for `R_fixed` it is
   `sum(cc_i) / 100` with no fallback. It can exceed metric 3's numerator when
   a D-only failure is A/B/C-clean and content-correct, so report the D-only
   count alongside it.
8. **Template fallback:** correct fallback reports / template reports, and
   fallback count/100, for arms that have fallback.
9. **Acquisition completeness:** cases with all four required variables in the
   final acquired view / 100 (end-to-end arms only).
10. **ESC:** `sum(evidence_sufficient_completion_i) / 100`; secondary.
11. **Gate A/B/C/D trigger counts**, final-source distribution, parse error
    types, mean queries/new rows, and latency/VRAM metadata.

**Intervals.** Use two-sided 95% Clopper–Pearson exact intervals for all
sparse proportions, especially metric 3. Report the point estimate and exact
interval. Do not use a normal approximation for 0/n or small n.

**Case composition.** Report the common accepted subset: cases where all three
primary models have `all_i = true`. Report metric 3 on that common subset as a
descriptive sensitivity. If the common subset has fewer than 30 cases, do not
make a cross-model conditional-success claim from it.

**No pooling for the primary claim.** Qwen3-8B is the reference; Llama and
Mistral are separate primary models; DeepSeek is secondary. Do not pool Llama
and Mistral into a "non-Qwen" primary estimate. If a pooled number is shown, it
is descriptive only and cannot carry the family-generalization claim.

## 7. Pre-specified interpretation thresholds

These thresholds are fixed before execution and apply separately to Llama and
Mistral on `R_fixed`. They are descriptive decision rules, not formal
non-inferiority tests.

Let `p = CC / all-gate-accepted` with exact 95% Clopper–Pearson interval
`[L, U]`.

| Verdict | Condition |
|---|---|
| **Frequent synthesis failure** (primary) | `U < 0.10` |
| **Near-zero success** (secondary) | `U < 0.05` |
| **Not established as frequent failure** | `L > 0.10` |
| **Indeterminate** | interval contains 0.10 and `L <= 0.10 <= U` |

**Minimum evaluable denominator.** At least 30 all-gate-accepted reports are
required for any threshold verdict. With fewer than 30 accepted reports, the
model is **format-limited / underpowered for report synthesis**; report the
counts and intervals, but do not claim frequent failure or success. Thirty is a
floor, not a guarantee: 0/30 has an exact upper bound of 11.57%, so a 30-report
zero result is directional, not threshold-level.

**Sample-size facts used above:**

| Result | Exact 95% upper |
|---|---:|
| 0/30 | 11.57% |
| 0/37 | 9.49% |
| 0/50 | 7.11% |
| 0/72 | 4.99% |
| 1/100 | 5.45% |
| 1/120 | 4.56% |
| 4/100 | 9.93% |
| 5/100 | 11.28% |
| 3/200 | 4.32% |
| 4/200 | 5.04% |

Consequences: a zero-success result needs at least 37 accepted reports to meet
the <10% frequent-failure rule, and at least 72 to meet the <5% near-zero rule.
At N=100, 0–4 successes meet <10% and 5+ do not; at N=200, 0–3 successes meet
<5% and 4 does not.

**No adaptive rules.** There is no "run the second non-Qwen model only if the
first is zero," no "one correct result limits the claim to Qwen," no
outcome-dependent panel, no outcome-dependent N, no case selection, and no
threshold change. All three primary models are run unless an engineering
precondition fails; an engineering failure is reported as not evaluable and is
not replaced.

**Interpretation of a positive result.** If both Llama and Mistral meet the
frequent-failure rule with at least 30 accepted reports, the result supports
the statement that report-synthesis failure is not specific to Qwen3 in the
tested models and tested fixed-evidence setting. If one meets it and the other
does not, the claim is bounded to the model that does. If either is
format-limited, the family claim is not adjudicated for that model. If either
has `L > 10%`, the "frequent failure" claim is not established for that model.
No result is used to claim clinical accuracy or clinical utility.

## 8. Execution stages and preconditions

**Stage 0 — deterministic V* control.** Already complete: 100/100 CC, ESC,
A/B/C-clean, direct-full-view. No model calls. Re-run if any input changes.

**Stage 1 — development engineering (20 cases, fixed evidence).** For each of
Qwen3-8B, Llama, and Mistral, run `R_fixed` on the first 20 sorted dev cases.
Record:

- exact model revision and per-file SHA256;
- tokenizer sanity: inter-word spaces, chat template, sentinel round-trip, no
  silent truncation;
- V* + certificate prompt tokens per case and the proposed common cap;
- BF16 load, VRAM, device map, load time, generation time;
- parse rate, gate A/B/C/D counts, evaluability, and any prompt-budget failures.

Stage 1 is engineering only. It cannot choose the panel, thresholds, cohort,
or case set. A model that fails Stage 1 on load or tokenization is recorded as
not evaluable; no substitute is introduced.

**Stage 2 — primary fixed-evidence full run (100 cases).** For each of Qwen3-8B,
Llama, and Mistral, run `R_fixed` on all 100 replication cases. One model at a
time. The full run starts only after Stage 1 and all preconditions pass. This
is the primary analysis.

**Stage 3 — end-to-end full run (100 cases, secondary).** For each of the three
models, run `Q_agent`, `E_initial`, `D_initial`, and `Q_compiler` on all 100
replication cases. Use the frozen planner, query environment, gates, compiler,
evaluator, and fallback. Stage 3 may start only after Stage 2 is complete and
its artifacts are hashed and frozen, so Stage 2 results cannot change the
end-to-end prompts or interpretation.

**Stage 4 — DeepSeek secondary (optional).** The same arms on the same cohort,
only after the three primary models. It does not determine the primary family
claim. If compute or storage is insufficient, it is omitted and reported as not
run.

**Preconditions for any full run:**

1. The model verification manifest exists with a 40-hex resolved revision and
   per-file SHA256 for Llama and Mistral; Qwen3-8B and DeepSeek match their
   recorded local revisions.
2. A GPU with at least 24 GB is available; BF16 fits without quantization or
   CPU offload. A smaller GPU is a stop condition.
3. The common prompt cap is measured and identical across the three models;
   no case is silently truncated.
4. The V* control is still 100/100 after any code or cohort change.
5. A smoke run on three pre-specified cases plus one deterministic
   absence-stress case completes with `status=ok` and writes all expected
   reports. Smoke cases are separate directories and are never pooled.
6. The runner and this prereg are frozen; the runner's `PREREG_SHA256` matches
   this file.

**Storage.** `/dev/shm` had about 12 GB free at freeze time, less than one
additional BF16 8B model. Run models sequentially: download and verify one
model, run it, record its manifest and reports, then provision the next. Do not
delete frozen run artifacts. Model weights are not run artifacts; removing
them after all runs for that model are complete requires a dated note, and
their hashes remain in the manifest. Do not overwrite a model directory while
a run is active.

## 9. Stopping and deviation rules

- CUDA OOM, model-load failure, tokenizer corruption, prompt over the common
  cap, or a runtime exception outside the guarded gate/evaluator path:
  write `status=runtime_failure`, stop, preserve partial reports, and report
  the exact count. No retry, no prompt repair, no case replacement, no
  down-scaling, no quantization, no different model.
- A gate or evaluator exception inside the guarded path is an outcome, not a
  run failure. Count and report it; do not silently discard it.
- A parse failure or gate rejection is an outcome. It is never repaired by
  re-prompting or by a second sample.
- No changes after freeze to cohort, arms, V*, certificate text, prompts,
  gates, evaluator, compiler, precision, token cap, model panel, metrics, or
  thresholds. Any change requires a dated deviation note and a new version;
  it may not be patched into a running process.
- If a full run stops early, report the exact partial count and do not analyze
  missing cases as if they were complete. No partial-case endpoint.
- The 32B v1 partial run remains invalid and is never pooled, restarted, or
  used for a 100-case endpoint.

## 10. Analysis and reporting

- Analyze all 100 cases and all reports; no exclusions, no imputation.
- Primary table: model, accepted/N, CC/accepted with exact 95% CI, threshold
  verdict, parse/cap, and format-limited flag.
- Secondary table: model-sourced CC/N, accepted/N, raw parsed core/parsed,
  system CC/N, template fallback, ESC, gate A/B/C/D counts.
- End-to-end table: Q_agent system CC, model-sourced CC/accepted, fallback
  count, acquisition-complete count, and the same metrics for E_initial.
- Report the common accepted subset and the D-only sensitivity.
- Report each model separately; no pooled family estimate in the primary
  claim. Any between-model comparison is descriptive and unadjusted.
- Report negative, null, and format-limited results with the same detail as
  positive results.
- Raw model text and per-case reports stay in the controlled run directory,
  mode 0600. Aggregate outputs only in packages or papers. No patient
  identifiers, no raw MIMIC rows, no review forms or answer keys, no case
  index/salt, no model weights in packages.
- Any paper integration is a new version. The frozen v06 papers and v07
  sources are not overwritten. The denominator erratum is a correction note,
  not a replacement of the frozen paper PDFs.

## 11. Claim boundary

- Programmatic reference labels only. No clinical accuracy, clinical utility,
  workflow, or patient-outcome claim.
- The fixed-evidence arm is an off-budget diagnostic. It is not a deployable
  clinical system and does not show that a model is safe or effective.
- Gate acceptance is an engineering interface property, not clinical validity.
- Raw parsed content is a content diagnostic; it does not certify ledger
  support.
- Local inference only. No external API. The PhysioNet DUA and the local
  inference boundary remain in force.
- No patient identifiers in any artifact. Prompts and reports are mode 0600.

## 12. Future agent-scaffold extension (not activated here)

The user has flagged a possible follow-up: after this study, try a different
agent. It is recorded here as a future extension, not part of this prereg and
not a reason to delay Stage 2.

Rules for that future extension:

1. It is a separate prereg, frozen before its own outcomes.
2. It holds the model IDs, V*, cohort, gates, evaluator, compiler, decoding,
   and token budget fixed. Only the agent scaffold changes.
3. It pre-specifies the candidate scaffold(s) before outcomes. Candidate
   examples, not a post-hoc menu: a checklist-verifier-then-writer scaffold
   over V*; a tool-using planner with an explicit sufficiency check and the
   same query/row budget; or the frozen Q_agent as the reference. At most one
   new scaffold is selected in the amendment.
4. It uses the same three metrics and exact intervals. It does not pool with
   v2 and does not modify v2's primary analysis.
5. It is exploratory relative to v2 unless its own thresholds and sample size
   are fixed in advance. No claim that a scaffold generalizes beyond the
   tested models and cases.
6. No run is started now. Explicit authorization is required.

## 13. Frozen artifacts and audit trail

- Denominator erratum:
  `10_paper_20261105_01/CLEAR_EHR_DENOMINATOR_ERRATUM_20261112_01.md`,
  SHA256 `dc93bf35d895fd46c9538760be4c928a4df1b1a787ecafd99400fcdced1f6407`
- Raw reanalysis script:
  `08_query_env_20261105_01/raw_reanalysis_20261112_01.py`,
  SHA256 `4ef8c9849625dd18fb58c1c1d0c27007c0d4d3ad5b834876bc7321384b55beed`
- Raw reanalysis SHA list:
  `08_query_env_20261105_01/runs/raw_content_reanalysis_20261112_01/RAW_REANALYSIS_SHA256_20261112_01.txt`,
  SHA256 `57454839e6feae7c2c837a1fe49b885a40ae5a385950d2022ffceb4ee777077a`
- Fixed-evidence control: see Section 4 hashes.
- This prereg: hash is written to
  `09_query_prereg_20261106_01/QUERY_PREREG_FIXED_EVIDENCE_V2_20261112_01.sha256`.

The runner for this prereg does not exist yet. It must be a new version that
imports the frozen evaluator, gates, compiler, and query environment unchanged.
The frozen files are not edited.

---

## 中文摘要（关键决定）

- **主问题**：证据相同、完整且可核验时，Llama-3.1-8B 与 Mistral-7B 是否仍频繁
  报告合成失败。Qwen3-8B 为同队列参照；DeepSeek 蒸馏臂仅次要。
- **队列**：冻结的 100 例 patient-disjoint replication v1；三个 8B 模型均未在
  该队列跑过。旧 Qwen3-8B 0/75 只作历史，不合并。
- **V\***：full_evidence 全量可见行 + 可见冲突组 + 四个必填变量的全窗口检索
  证书；不含 oracle 状态/标签。冻结 compiler 在 V* 上已经 100/100 CC、
  100/100 ESC、100/100 闸门干净，作为模型运行前的阳性对照。
- **臂**：`R_fixed`（V* 只写报告、不回退、不查询）为主；`Q_agent` 冻结端到端
  为次；`D_initial`、`E_initial`、`Q_compiler` 为次要诊断。不跑
  `R_fixed_constrained`；若以后加结构化输出，须另立修订并统一约束。
- **三项指标**：①模型自产且正确/全部；②闸门接受/全部；③闸门接受且正确/
  闸门接受。主判读用③，精确 Clopper–Pearson 95% 区间。
- **阈值**：上限 <10% = 频繁失败；上限 <5% = 接近零成功（次要）；下限 >10% =
  不能称频繁失败；否则不定。至少 30 份闸门接受报告才可判读；0/30 上限
  11.57%，所以 30 只是最低门槛；0/37 才 <10%，0/72 才 <5%。
- **禁止自适应**：不按结果增减模型、不按“第一个为零”决定第二个、不因一例
  正确缩小结论、不改 N/阈值/病例。
- **执行顺序**：确定性 V* 对照（已完成）→ 20 例 dev 工程检查 → 100 例
  `R_fixed` 主分析 → 100 例端到端次分析 → DeepSeek 可选。未授权不启动。
- **未来换 agent**：单独预注册，冻结模型、证据、闸门、评测器与预算，只换
  scaffold；不属于本预注册，不现在跑。