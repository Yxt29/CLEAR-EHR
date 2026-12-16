# Cross-family run — pre-execution tokenizer preflight note

**Version:** `CROSSFAMILY_PREFLIGHT_NOTE_20261111_01`
**Recorded:** 2026-11-10 23:58 CST (UTC+8)
**Status:** pre-execution; no smoke or full run had been started when this
note was written.

## Finding

On this host, `transformers 5.17.0` loads the official
`deepseek-ai/DeepSeek-R1-Distill-Llama-8B` tokenizer incorrectly through
`AutoTokenizer` / `LlamaTokenizerFast`. Inter-word spaces are dropped and
words are merged across the space:

| Text | Correct tokens (Rust tokenizer / `PreTrainedTokenizerFast`) | `AutoTokenizer` output |
|---|---|---|
| `You are a test harness.` | `['You', 'Ġare', 'Ġa', 'Ġtest', 'Ġharness', '.']` | `['You', 'are', 'atest', 'h', 'arness', '.']` |
| `Hello world` | `['Hello', 'Ġworld']` | `['H', 'elloworld']` |
| `The patient has fever.` | `['The', 'Ġpatient', 'Ġhas', 'Ġfever', '.']` | `['The', 'patient', 'has', 'fe', 'ver', '.']` |

The underlying `tokenizers` library (0.23.2), `Tokenizer.from_file`, and
`PreTrainedTokenizerFast(tokenizer_file=...)` all produce the correct token
stream and decode back to the original text. The defect is in the
transformers 5.17 `AutoTokenizer`/Llama fast-tokenizer wrapper path, not in
the model repository files.

Using the broken path would feed the model a corrupted prompt and invalidate
every DeepSeek result. The tokenizer fix is therefore a required
pre-execution compatibility correction, not a design change.

## Change made

`backend_crossfamily_v1_20261111.py` now loads the DeepSeek tokenizer with
`PreTrainedTokenizerFast(tokenizer_file=<model_dir>/tokenizer.json)` and
attaches the official chat template and special tokens from the repository's
`tokenizer_config.json`. Qwen3-8B continues to use `AutoTokenizer`; its
tokenizer family is the one used by the frozen Qwen3-14B/32B runs and does
not show this defect.

Unchanged: cohort, case order, arms, prompt content, chat template source,
greedy decoding, `max_new_tokens=4096`, gates, evaluator, compiler, budgets,
precision (BF16, no quantization/offload), and the pre-registered
interpretation rules.

## Audit values

- Prereg SHA256: `fb4c6eb80d9560570dc8616be1329d069e9ff662559d28f936429f10f629a7b4`
- Runner SHA256: `dfdf7104517b2d5afb2c0df28140da741099b3d7cc77973362aa99cfbd08692c`
- Backend SHA256 (after tokenizer fix):
  `c55db06c2b5e3908c5924c786d241ada910db470580b795d5594bae7f50e2f82`
- Tokenizer files are recorded again in the per-run `backend_manifest.json`.

## Verification still required before the full run

1. Complete model downloads and verify per-file SHA256 and revisions.
2. Run the 3-case smoke for each model (including `qform2-066`), 4 arms =
   12 reports, `status=ok`.
3. Confirm the backend manifest records
   `tokenizer_backend = PreTrainedTokenizerFast(tokenizer_file) ...` for
   DeepSeek, and that prompt token counts are in the expected range.

No model call, smoke, or full run was executed before this note.

## Post-preflight addendum — 2026-11-11 00:40 CST

Two changes landed after the section above was written; neither touches
prompts, decoding, arms, gates, evaluator, or the prereg.

1. **Device guard.** `backend_crossfamily_v1_20261111.py` now records
   `parameter_devices` in `describe()` and raises
   `cpu_offload_detected:<devices>` if any parameter is not on CUDA.
   Backend SHA256 after this edit (current frozen value):
   `ce650af7ef99d57373b8070f4b931f1f9e23f6c9e30313efe04c081f6ccaabc5`
   (the earlier tokenizer-only value `c55db06c…` is superseded).
2. **Smoke inspector correction.** `inspect_crossfamily_smoke_v1_20261111_01.py`
   initially required nonempty `model_raw` on every arm, which fails by
   design for the deterministic `Q_compiler` arm (no model call). Check
   version `_02` evaluates raw-text presence only on model-call arms
   (`D_initial`, `E_initial`, `Q_agent`); the `_01` output is retained as a
   superseded check artifact. Inspector SHA256:
   `f76f259ee1ffa96ff1e43bf7ea9025077e62cc0e795d636353750f402ae02d6e`.

Execution status at this addendum:

- DeepSeek weights: complete and verified; revision
  `6a6f4aa4197940add57724a7707d069478df56b1`, 12 files,
  16,070,463,724 bytes; per-file SHA manifest in
  `model_verification_20261111_01/`.
- DeepSeek smoke (`query_deepseek_crossfamily_smoke_v1_20261111_01`):
  `status=ok`, 12 reports, 3 cases, 4 arms; all checks pass in
  `runs/crossfamily_smoke_check_20261111_02/`. Per-arm parse 3/3, output-cap
  hits 0; mean generation 1210 tokens (D/E) and 1623 (Q_agent), max 2084;
  mean wall 26.9 s and 36.3 s. `D_initial` source=model 3/3, CC 0/3.
- DeepSeek full run launched 2026-11-11 00:37 CST
  (`query_deepseek_crossfamily_full_v1_20261111_01`), detached, PID 50344,
  independent sentinel.
- Qwen3-8B weights: complete and verified; revision
  `b968826d9c46dd6066d109eabc6255188de91218`, 19 files,
  16,397,460,191 bytes, all local and mirror-SHA checks true
  (`model_verification_20261111_02/`). Qwen smoke/full will not start until
  the DeepSeek full run has a sentinel and complete reports (prereg
  precondition 5).

Other frozen script SHA256 values at this addendum:

- Runner: `dfdf7104517b2d5afb2c0df28140da741099b3d7cc77973362aa99cfbd08692c`
- Aggregate analysis: `eca9d61dbd5b87615cc89603bfd8de5a0dc9e36ea33d6810f356f1ef77a0549e`
- Parser-sensitivity audit: `f638831ed536f5b69c79e11ff754c7dc75319a588422b3abf57e3c97b0427deb`
## Post-run addendum — 2026-11-11 (cross-family results and paper v07)

Both full runs completed with frozen inputs and independent sentinels; no
retry, no down-scaling, and no configuration change after launch.

- DeepSeek full: `query_deepseek_crossfamily_full_v1_20261111_01`,
  `status=ok`, 400 reports, 100 cases, 4 arms, 489 model calls. `Q_agent_DS8B`
  = 67/100 (95% CI 0.573–0.754); final source model 2, template 98;
  model-sourced correct 0/2; `Q_compiler_DS8B` = 68/100; acquisition complete
  87/100. Under prereg interpretation rule 3 (<30 model-sourced Q_agent
  reports), this arm is **format-limited / inconclusive**, not a cross-family
  replication and not a counterexample.
- Qwen3-8B full: `query_qwen3_8b_crossfamily_full_v1_20261111_01`,
  `status=ok`, 400 reports, 100 cases, 4 arms, 500 model calls.
  `Q_agent_Q8B` = 14/100 (95% CI 0.085–0.221); final source model 75,
  template 25; model-sourced correct 0/75; `Q_compiler_Q8B` = 45/100;
  acquisition complete 77/100. This is a same-family size control, not
  cross-family evidence.
- Qwen3 family model-sourced Q_agent correct: 0/75 (8B), 0/71 (14B),
  0/48 (32B); descriptive pooled 0/194 on the same formal cases.
- Parser-sensitivity replay (first-balanced vs last-balanced JSON, preserving
  fence order) on both 8B runs: 300 model rows each, 0 replay mismatches,
  0 Q_agent primary changes, `parser_sensitive_by_prereg=False` for both.
- Aggregate analysis v02 (current): `runs/crossfamily_analysis_v1_20261111_02/crossfamily_analysis_v1_20261111_02.json`
  SHA256 `2955d1939c9db48e053298bf1218522c2ed5155ee00946f847bb59f34b116463`;
  `.md` SHA256 `d04f79b5c50358be98a18d86381a7899c99fd4dd04dc336f8c66d132d35d56fd`.
  The aggregate analysis script SHA256 is
  `229f95b3391f99ae211fd05d310768cce243080cffbbc431e432e6e63a9d1c57`
  (supersedes the pre-fix `eca9d61d…` value above; output `_01` is retained
  as a superseded artifact).
- Paper v07 (English and Chinese) is built separately from the frozen v06
  papers; the v06 PDFs and sources are unchanged.
