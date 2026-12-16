# Step-by-Step Reproduction Guide

> **Important Note on Reproducibility Tiers:**
> - **Tier 1 (Offline Synthetic Benchmark, §1 below)** runs out of the box on any machine with Python 3.10+ standard library only.
> - **Tier 2 (Aggregate Verification)** can be inspected directly in `evidence/aggregates/*.json` (7 de-identified count-level files covering Tables 1–9, including `posthoc_diagnostics_summary.json` for Replication `T-fixed`).
> - **Tier 3 (Full MIMIC-IV v3.1 & GPU Pipeline, §§2–7 below)** preserves the verbatim frozen research scripts under `code/frozen_research/`. Those scripts retain the original run-host `/root/...` path constants for audit provenance and depend on unshipped PhysioNet-restricted inputs (raw MIMIC-IV v3.1 CSVs, historical development `case_index.tsv` exclusions, and the random case-ID `salt`). Consequently, external researchers can run the full pipeline on their own MIMIC-IV extraction by adapting the top-of-file path constants, but **cannot regenerate byte-identical 100-case cohort hashes** without the withheld patient mapping and salt.

## 0. Path conventions

The frozen repository root is:

```text
/root/resp_evidence_agent_20261103_01
```

The scripts below assume that path. If you extract the package elsewhere,
either:

1. create the same directory and place the package code there, or
2. edit only the path constants at the top of each script (look for `BASE`,
   `REPO`, `DATA_DIR`, `MODEL_DIR`, `CASES`, `RUN_DIR`).

Do **not** edit the numerical logic. The frozen runs are identified by the frozen directory names and SHA-256 hashes documented in `README.md` and `configs/WHITEBOX_SPECS.md`.

Two Python environments are used:

- `PY_BENCH` — Python 3.10+, standard library only, for the benchmark release.
- `PY_GPU` — Python 3.10.20 with torch 2.11.0+cu128 and transformers 5.17.0,
  for model runs.

The analysis scripts need `scipy`; the data builders need `polars`; the figure
scripts need `matplotlib`.

## 1. Minimal reproduction (no MIMIC, no GPU)

```bash
cd code/benchmark_release
python3 -m unittest discover -s tests -v
python3 -m clear_ehr validate
python3 -m clear_ehr smoke
```

Expected: `Ran 51 tests ... OK` and `smoke OK: 5 fixtures`.

A single-case compile/score cycle:

```bash
python3 -m clear_ehr compile \
  --case clear_ehr/fixtures/case_sparse_initial.json \
  --view initial --out /tmp/clear_ehr_report.json
python3 -m clear_ehr score \
  --case clear_ehr/fixtures/case_sparse_initial.json \
  --report /tmp/clear_ehr_report.json --view initial
```

## 2. Data build (requires MIMIC-IV 3.1 under the PhysioNet DUA)

### 2.1 Raw extraction

```bash
cd /root/mimic_scripts
$PY_GPU extract_mimic.py
```

Reads `chartevents.csv`, `labevents.csv`, `patients.csv`, `admissions.csv`,
`icustays.csv` from `/root/autodl-tmp/mimic_data/mimic-iv-3.1` and writes
`static.csv`, `vitals.parquet`, `labs.parquet`, and `vent_text.parquet` under
`/root/autodl-tmp/mimic_processed`.

### 2.2 Landmark construction

The frozen chain is:

```bash
# 1. v2 parent samples (pass explicit --output-dir instead of the default timestamped folder)
$PY_GPU build_landmark_dataset.py \
  --output-dir /root/autodl-tmp/mimic_processed/landmark_v2_20260917_01

# 2. v3 raw provenance (produces raw_vitals_provenance.parquet & raw_labs_provenance.parquet)
$PY_GPU build_landmark_v3.py \
  --output-dir /root/autodl-tmp/mimic_processed/landmark_v3_20260917_01

# 3. v4 raw provenance (reuses v3 vitals + full labevents rescan adding itemid 50816)
$PY_GPU landmark_v4_raw.py \
  --output-dir /root/autodl-tmp/mimic_processed/landmark_v4_raw_20260918_01 \
  --reuse-vitals-from /root/autodl-tmp/mimic_processed/landmark_v3_20260917_01 \
  --parent /root/autodl-tmp/mimic_processed/landmark_v2_20260917_01

# 4. v4 hardened evidence table (published main analysis)
$PY_GPU build_landmark_v4_hardened.py \
  --output-dir /root/autodl-tmp/mimic_processed/landmark_v4_hardened_20260918_02 \
  --raw-dir /root/autodl-tmp/mimic_processed/landmark_v4_raw_20260918_01 \
  --parent /root/autodl-tmp/mimic_processed/landmark_v2_20260917_01
```

The headers of `build_landmark_v4_hardened.py`, `landmark_v4_raw.py`, and
`build_landmark_v3_hardened.py` document the invariants: v3 vitals are reused by
absolute path and hash, labs are rescanned to add same-specimen FiO2, and the v3
item subset is reproduced row-for-row before the build proceeds.

Expected final table: `landmark_samples.parquet`, `landmark_events.parquet`,
`pf_policy_arms.parquet`, and the unit/specimen count CSVs under the output
directory.

### 2.3 Case construction

```bash
cd /root/resp_evidence_agent_20261103_01

# held-out pool and patient-disjoint candidate index
$PY_GPU 07_heldout_20261105/build_heldout_cases_20261105.py --cases 60

# formal cohort, N=100
$PY_GPU 08_query_env_20261105_01/build_query_cases_formal_v1_20261105_02.py

# replication cohort, N=100, subject-disjoint from formal
$PY_GPU 08_query_env_20261105_01/build_query_replication_cohort_v1_20261107_01.py
```

**Sensitive files.** `build_heldout_cases_20261105.py` writes a sensitive index
(`case_index_sensitive.tsv`) and a surrogate salt (`surrogate_salt.json`).
These must never be packaged or shared. The scripts also write a blinded index
and a case manifest that contain no raw identifiers.

Expected cohort manifests:

- formal: `9a079a4e9f078a91d8c931ed8f9b7e3920eea80ecec48c976703066dbe120bcf`
- replication: `00836f00ef06748955095cf6e53d15c70529f58fffef033ca583f1d954cfb385`

## 3. Formal run (9 arms × 100 cases)

```bash
cd /root/resp_evidence_agent_20261103_01/08_query_env_20261105_01
PYTHONPATH=/root/resp_evidence_agent_20261103_01/04_pilot/runner_v4_20261105 \
  $PY_GPU run_query_formal_v1_20261105_02.py
```

- Model: `Qwen/Qwen3-14B-AWQ`, greedy, 4,096 new tokens.
- Arms: `T_initial`, `T_full`, `T_fixed`, `T_rule`, `D_initial`, `E_initial`,
  `Q_agent`, `Q_compiler`, `Q_nogap`.
- Output: `runs/query_formal_run_v1_20261105_01/` with `reports.jsonl` (900
  records), `backend_manifest.json`, and a sentinel.
- Expected sentinel: `status=ok`, `reports=900`, `arms=9`, `cases=100`.
- The full run refuses a non-empty run directory. Use `--smoke` for a small
  development check; smoke output goes to a separate directory.

## 4. Replication run (4 arms × 100 cases)

```bash
cd /root/resp_evidence_agent_20261103_01/08_query_env_20261105_01
PYTHONPATH=/root/resp_evidence_agent_20261103_01/04_pilot/runner_v4_20261105 \
  $PY_GPU run_query_replication_v1_20261107_01.py
```

- Arms: `T_rule`, `E_initial`, `Q_agent`, `Q_compiler`.
- Output: 400 reports under `runs/query_replication_run_v1_20261107_01/`.
- Expected sentinel: `status=ok`, `reports=400`, `arms=4`, `cases=100`.

## 5. Frozen analyses

```bash
cd /root/resp_evidence_agent_20261103_01/08_query_env_20261105_01

# formal, 9 arms
PYTHONPATH=/root/resp_evidence_agent_20261103_01/04_pilot/runner_v4_20261105 \
  $PY_GPU analyze_query_formal_v1_20261105_01.py

# replication, 4 arms
PYTHONPATH=/root/resp_evidence_agent_20261103_01/04_pilot/runner_v4_20261105 \
  $PY_GPU analyze_query_replication_v1_20261107_03.py

# independent metric recomputation (read-only)
PYTHONPATH=/root/resp_evidence_agent_20261103_01/04_pilot/runner_v4_20261105 \
  $PY_GPU audit_independent_metrics_20261109_01.py

# cross-view compiler diagnostic
$PY_GPU analyze_cross_view_compiler_v1_20261109_01.py
```

Expected analysis JSON/MD files are written next to the run directories. The
package ships count-level extracts in `evidence/aggregates/`, not the full
analysis JSONs (which contain per-case failure lists).

## 6. Post-hoc diagnostics

### 6.1 Fallback-template replay

```bash
cd /root/resp_evidence_agent_20261103_01/08_query_env_20261105_01/runs/fallback_replay_20261113_01
$PY_GPU fallback_replay_20261113_01.py
```

Replays the stored query log of 400 cases (8B, 14B, 32B, DeepSeek) on a fresh
query environment and scores the frozen template on the reconstructed view.
No model calls, no network. Expected: 400/400 view-row matches and 204/204
fallback-object matches.

### 6.2 16k thinking probe

```bash
cd /root/resp_evidence_agent_20261103_01
$PY_GPU scripts/jbi_posthoc/run_qwen3_14b_thinking_formal_phase4_20261211.py \
  --run-id <new_run_id>
```

- Model: `Qwen/Qwen3-14B-AWQ`, `enable_thinking=True`, `max_new_tokens=16384`,
  greedy.
- Output: `outputs/jbi_posthoc/qwen3_14b_thinking_formal/<run_id>/`.
- Expected: 100 cases, 200 records (Q-agent + compiler), sentinel `status=ok`.
- Summarize with:

```bash
$PY_GPU scripts/jbi_posthoc/summarize_phase4_scores_20261211.py
```

### 6.3 Evaluator-relaxation audit

```bash
cd /root/resp_evidence_agent_20261103_01
nice -n 19 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  $PY_GPU scripts/jbi_posthoc/run_evaluator_relaxation_audit.py
```

CPU-only and read-only. It reads the five frozen `reports.jsonl` files and the
formal/replication cases, replays the query logs, and writes
`outputs/jbi_posthoc/evaluator_relaxation_audit.json` plus the 71-case digest
and supplement summary. The digest contains case-level keys and must not be
packaged.

### 6.4 Post-hoc deterministic metrics

```bash
cd code/frozen_research/analysis
$PY_GPU run_posthoc_diagnostics.py
$PY_GPU export_whitebox_specs.py
```

`run_posthoc_diagnostics.py` produces `posthoc_metrics.json` (T-fixed,
100% fallback replay, compiler failure decomposition, T-full). It makes no model
call.

## 7. Figures

```bash
cd code/frozen_research/figure
$PY_GPU make_figures_20261109_01.py          # Base v03 empirical panels (restyled in final JBI manuscript; post-hoc panels use evidence/aggregates/*.json)
```

## 8. Expected sentinels and hashes

| Run | Sentinel | Reports | Model calls |
|---|---|---:|---:|
| Formal 14B | `status=ok` | 900 | 843 |
| Replication 14B | `status=ok` | 400 | 490 |
| 32B v2 | `status=ok` | 400 | 481 |
| 16k thinking | `status=ok` | 200 records | 292 |

Key input hashes:

- formal `reports.jsonl`: `3baf73a307f4b23215fe17c6ce90ba36dc5e4ed5070ce6b08b81a65e7f6f9a4e`
- replication `reports.jsonl`: `f93189cafda947cdcce6cb1b7510a6c0fb1aaed156845302aba12357d5fa1ee5`
- formal cohort manifest: `9a079a4e9f078a91d8c931ed8f9b7e3920eea80ecec48c976703066dbe120bcf`
- replication cohort manifest: `00836f00ef06748955095cf6e53d15c70529f58fffef033ca583f1d954cfb385`

## 9. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `ModuleNotFoundError: gates_v4_20261105` | Add `04_pilot/runner_v4_20261105` to `PYTHONPATH`. |
| `run_dir_not_empty` | The runner refuses to overwrite a frozen run. Use a new run version or `--smoke`. |
| `TypeError` in a gate | Use `gates_v4_20261109_01_exception_guard` for exploratory runs; it converts malformed drafts to failures without changing rules. |
| `FileNotFoundError` on `landmark_*.parquet` | Build the processed landmark table first; the raw MIMIC CSVs are not shipped. |
| `CUDA out of memory` | The frozen runs used a 24 GB RTX 4090 with AWQ checkpoints. Do not substitute a larger context or batch. |
| Empty `evidence/aggregates` fields | The package ships only count-level extracts; run the analysis scripts against your own frozen reports for full output. |