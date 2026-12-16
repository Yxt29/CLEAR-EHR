# Frozen provenance

Version: release `0.1.0`  
Extraction date: 2026-11-12

This package was extracted from the frozen development modules of the CLEAR-EHR
active-query line. The numerical logic is unchanged on gate-clean inputs. No
frozen run, case, label, gate, evaluator, compiler, or paper artifact was
modified.

## 1. Source files and hashes

| Role | Frozen source | SHA256 |
|---|---|---|
| Query environment | `query_env_20261105_02.py` | `e10ec0bb217383631b464e3636b424578c6c99fe2361643ea888308732a57c4e` |
| Compiler | `query_compiler_20261105_01.py` | `bb26e12478ae214c84b1b1fa08cafa9462ca32cf102d7615334041e8d10a67ce` |
| Evaluator | `evaluate_query_20261105_02.py` | `72acdb6618cbddf16c2cf6a2a58fc4b03ffd811a50f369abff33e868c20e80c3` |
| Evaluator exception guard | `evaluate_query_20261109_01.py` | `a66951a7b82c96fe65b0d9fd9e24eb98576d5a0470590ed894021cfc8330bdb2` |
| Gates | `gates_v4_20261105.py` | `204b58a434d28d53d64175297880f7309990f035918ea985d6c64d878b1f6e99` |
| Gate exception wrapper | `gates_v4_20261109_01.py` | `b4fceb78db1ee83c9577b0719490885eac3e8efd799eae169f262da7de65dc51` |
| Template baseline | `systems_v4_20261105.py` | `3ae958f5c93cc7d77f4cdba9b7bd78f0eb0f183b4c0c22fb1b8eac28a11ee4c2` |
| Conflict rule | `build_heldout_cases_20261105.py` | `a220aac816cb38b8939ad38ae86c99b16c316803b574de5c4173965bc0da10b7` |

## 2. Parity evidence

`scripts/check_parity_frozen.py` imports the frozen modules from the adjacent
workspace directories and compares them with this package on the five synthetic
fixtures, on both the oracle and initial views, with and without a query log
where applicable.

Result at extraction:

```text
parity OK: 76 comparisons across 5 fixtures;
report, gates, template, evaluator all identical
```

Compared objects:

- `finalize_report` report dictionary (exact equality);
- gate result dictionaries (exact equality);
- `template_response` report dictionary (exact equality);
- `evaluate_case` evaluation dictionary (exact equality).

## 3. Extraction changes

Only packaging changes:

1. **Imports.** Hard-coded `sys.path.insert` and absolute workspace paths were
   replaced by relative package imports.
2. **Constants.** `REQUIRED_VARS`, `KEY_VARS`, and `VALID_VARIABLES` moved to
   `clear_ehr/constants.py`; values are unchanged.
3. **Conflict extraction.** `build_conflict` moved to
   `clear_ehr/conflicts.py`; the group id is now a parameter with default
   `conf-01` (the frozen builder used `ho-conf-01`). The selection rule,
   recency rule, and unresolved rule are unchanged.
4. **Version strings.** Wrapper dictionaries expose release version strings
   (`clear_ehr_compiler_0.1.0`, etc.) instead of frozen module names. These
   fields are outside the report object and do not affect gates or endpoints.
5. **Schema metadata.** Cases carry `schema_version: "clear-ehr-case/1"` and
   synthetic provenance metadata. These keys are ignored by the scoring logic.
6. **Gate exception handling.** The release does not copy the
   `gates_v4_20261109_01` wrapper. The CLI wraps gate execution and converts an
   exception on a malformed report to a failing gate result, matching the
   wrapper's intent.
7. **Evaluator release fix.** The frozen evaluator's gate-blocking check only
   recognised bare gate-name codes. A failure with a specific code such as
   `gate_c_number_not_in_ledger` therefore did not clear
   `gates_abc_clean`. This was inert in the frozen runs because only gate-clean
   final reports were scored, but a public scorer must not award CC to a report
   that failed the contract. The release now blocks CC on any failed A/B/C gate
   and accepts both `GateResult` objects and their dictionary form. Reports and
   evaluations for gate-clean inputs are identical to frozen; the parity check
   passes.

## 4. Deliberately not included

- The planner prompt, query prompt, model backend, and runner scripts. They are
  model- and infrastructure-dependent; the benchmark's task, contract, and
  scoring are separable from them.
- The real-cohort cases, case index, salt, raw reports, and review forms. See
  `docs/DATA_ACCESS.md`.
- Model weights and quantization configuration.
- Any frozen paper version.

## 5. Release checks

- `python -m clear_ehr smoke` → 5 fixtures pass.
- `python -m unittest discover -s tests -t tests` → 51 tests pass.
- `python scripts/check_parity_frozen.py` → 76 comparisons pass.
- `python scripts/check_no_phi.py` → no patient identifiers, data files, network
  imports, or weights in the package.
- Offline wheel build, fresh-venv install, and installed `clear-ehr smoke`
  pass from outside the source tree.
- `model_calls = 0`; `new_run_started = false`; `weights_downloaded = false`.

## 6. Reproducing the extraction

The parity check requires the original workspace directories adjacent to this
release:

```text
<workspace>/08_query_env_20261105_01
<workspace>/04_pilot/runner_v4_20261105
<workspace>/07_heldout_20261105
```

Public users do not need these paths or the frozen modules. The package is
self-contained; the synthetic smoke suite is the public acceptance test.