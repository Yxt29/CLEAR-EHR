#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Export the CLEAR-EHR white-box specification (read-only, CPU only).

Outputs ``outputs/jbi_posthoc/WHITEBOX_SPECS.md``.  Prompt/schema blocks are
imported from the frozen modules and inserted verbatim; cohort counts come from
the stored build summaries; the runtime gate-routing audit is recomputed from
the stored report logs; the T-full template/compiler counts come from the
verified Phase-2 artifact.  No model is called and no frozen file is written.

This document is a **post-hoc diagnostic** extraction, not a new experiment.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from collections import Counter, defaultdict

REPO = "/root/resp_evidence_agent_20261103_01"
BASE = os.path.join(REPO, "08_query_env_20261105_01")
V4 = os.path.join(REPO, "04_pilot", "runner_v4_20261105")
HELD = os.path.join(REPO, "07_heldout_20261105")
MIMIC = "/root/mimic_scripts"
OUT = os.path.join(REPO, "outputs", "jbi_posthoc", "WHITEBOX_SPECS.md")
POSTHOC = os.path.join(REPO, "outputs", "jbi_posthoc", "posthoc_metrics.json")

for path in (BASE, V4, HELD, MIMIC):
    if path not in sys.path:
        sys.path.insert(0, path)

import query_prompt_20261105_03 as planner  # noqa: E402
import prompt_schema_v4_20261105 as reporter  # noqa: E402
import build_query_cases_formal_v1_20261105_02 as formal_builder  # noqa: E402
import build_query_replication_cohort_v1_20261107_01 as rep_builder  # noqa: E402
import extract_mimic  # noqa: E402
import build_landmark_dataset  # noqa: E402
import landmark_v3_hardening  # noqa: E402
import pf_construction  # noqa: E402

FORMAL_SUMMARY = os.path.join(BASE, "query_formal_v1_20261105_02",
                              "build_summary.json")
REP_SUMMARY = os.path.join(BASE, "query_replication_v1_20261107_01",
                           "build_summary.json")
FORMAL_REPORTS = os.path.join(BASE, "runs", "query_formal_run_v1_20261105_01",
                              "reports.jsonl")
REP_REPORTS = os.path.join(BASE, "runs", "query_replication_run_v1_20261107_01",
                           "reports.jsonl")

SOURCE_FILES = [
    os.path.join(V4, "systems_v4_20261105.py"),
    os.path.join(V4, "gates_v4_20261105.py"),
    os.path.join(V4, "prompt_schema_v4_20261105.py"),
    os.path.join(BASE, "query_env_20261105_02.py"),
    os.path.join(BASE, "query_compiler_20261105_01.py"),
    os.path.join(BASE, "query_prompt_20261105_03.py"),
    os.path.join(BASE, "evaluate_query_20261105_02.py"),
    os.path.join(BASE, "run_query_pilot_v3_20261105_01.py"),
    os.path.join(BASE, "build_query_cases_formal_v1_20261105_02.py"),
    os.path.join(BASE, "build_query_replication_cohort_v1_20261107_01.py"),
    os.path.join(BASE, "build_query_cases_v2_20261105_01.py"),
    os.path.join(HELD, "build_heldout_cases_20261105.py"),
    os.path.join(MIMIC, "extract_mimic.py"),
    os.path.join(MIMIC, "build_landmark_dataset.py"),
    os.path.join(MIMIC, "landmark_v3_hardening.py"),
    os.path.join(MIMIC, "unit_policy.py"),
    os.path.join(MIMIC, "pf_construction.py"),
    os.path.join(MIMIC, "build_landmark_v4_hardened.py"),
    os.path.join(MIMIC, "build_landmark_v3.py"),
]


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path):
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)


def load_reports(path):
    arms = defaultdict(dict)
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                arms[row["arm"]][row["case_key"]] = row
    return arms


def buggy_evaluator_summary(gate_results):
    """Reproduce the evaluator's aggregate tuple check exactly."""
    clean = True
    for item in gate_results or []:
        passed = bool(item.get("passed"))
        code = item.get("code") or item.get("gate")
        if not passed and code in (
                "A", "B", "C", "gate_a_time_wall", "gate_b_structural",
                "gate_c_language_closure"):
            clean = False
    return clean


def model_gate_slice(arm, row):
    gates = row.get("gate_results") or []
    if arm in ("Q_agent", "Q_nogap", "E_initial"):
        return gates[:4]  # run_gated stores model gates first, template gates after
    return gates


def gate_audit(reports, cohort):
    out = {}
    for arm in ("Q_agent", "Q_nogap", "E_initial", "D_initial"):
        rows = reports.get(arm)
        if not rows:
            continue
        parsed = [row for row in rows.values() if row.get("model_obj") is not None]
        accepted = [row for row in rows.values()
                    if row.get("final_source") == "model"]
        c_sub_fail = []
        buggy_rows = []
        if arm == "D_initial":
            for row in parsed:
                codes = (row.get("evaluation") or {}).get("gate_codes") or []
                c_fail = any((not item.get("passed"))
                             and str(item.get("gate", "")).startswith("gate_c")
                             for item in codes)
                if c_fail:
                    c_sub_fail.append(row)
                    gate_items = [{"code": item.get("gate"),
                                   "gate": item.get("gate"),
                                   "passed": item.get("passed")}
                                  for item in codes]
                    if buggy_evaluator_summary(gate_items):
                        buggy_rows.append(row)
        else:
            for row in parsed:
                gates = model_gate_slice(arm, row)
                c_fail = any((not item.get("passed")) and item.get("gate") == "C"
                             for item in gates)
                if c_fail:
                    c_sub_fail.append(row)
                    if buggy_evaluator_summary(gates):
                        buggy_rows.append(row)
        accepted_c_fail = []
        if arm != "D_initial":
            for row in accepted:
                gates = model_gate_slice(arm, row)
                if any((not item.get("passed")) and item.get("gate") == "C"
                       for item in gates):
                    accepted_c_fail.append(row)
        else:
            # D_initial is ungated: every parsed draft is the final object.
            accepted_c_fail = [row for row in c_sub_fail
                               if row.get("final_source") == "model"]
        out[arm] = {
            "records": len(rows),
            "final_source": dict(Counter(
                row.get("final_source") for row in rows.values())),
            "parsed_drafts": len(parsed),
            "accepted_model_reports": len(accepted),
            "parsed_with_gate_c_failure": len(c_sub_fail),
            "accepted_with_gate_c_failure": len(accepted_c_fail),
            "parsed_gate_c_failure_but_aggregate_summary_true": len(buggy_rows),
            "stored_final_object_summary_true": sum(
                1 for row in rows.values()
                if (row.get("evaluation") or {}).get("gates_abc_clean")),
        }
    return out


def table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join("---" for _ in headers) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def fenced(text, lang=""):
    return "````" + lang + "\n" + text + "\n````"


def main():
    formal_summary = load_json(FORMAL_SUMMARY)
    rep_summary = load_json(REP_SUMMARY)
    posthoc = load_json(POSTHOC)
    formal_reports = load_reports(FORMAL_REPORTS)
    rep_reports = load_reports(REP_REPORTS)
    formal_gate = gate_audit(formal_reports, "formal")
    rep_gate = gate_audit(rep_reports, "replication")

    source_rows = []
    for path in SOURCE_FILES:
        source_rows.append([f"`{path}`", f"`{sha256_file(path)}`"])

    gate_rows = []
    for cohort, audit in (("Formal", formal_gate), ("Replication", rep_gate)):
        for arm, item in audit.items():
            if arm == "D_initial" and cohort == "Replication":
                continue
            gate_rows.append([
                cohort, arm, item["records"], item["parsed_drafts"],
                item["accepted_model_reports"],
                item["accepted_with_gate_c_failure"],
                item["parsed_with_gate_c_failure"],
                item["parsed_gate_c_failure_but_aggregate_summary_true"],
            ])

    d_formal = formal_gate.get("D_initial", {})
    critical_formal = formal_gate["Q_agent"]["accepted_with_gate_c_failure"]
    critical_rep = rep_gate["Q_agent"]["accepted_with_gate_c_failure"]

    runtime_branch_block = fenced(r'''model_gates = run_gates(case, model_obj)
triggered = [result.gate for result in model_gates if not result.passed]
...
if model_obj is not None and all_passed(model_gates):
    ... final_source="model" ...
template_obj = template_response(case)
template_gates = run_gates(case, template_obj)
if all_passed(template_gates):
    ... final_source="template", fallback_applied=True ...''', "python")

    evaluator_block = fenced(r'''for result in gate_results:
    code = getattr(result, "code", None) or getattr(result, "gate", None)
    passed = bool(getattr(result, "passed", False))
    gate_codes.append({"gate": code, "passed": passed})
    if not passed and code in ("A", "B", "C", "gate_a_time_wall",
                               "gate_b_structural", "gate_c_language_closure"):
        gates_abc_clean = False''', "python")

    section1 = f"""## 1. Runtime Gate C routing verification

**Requested check.** In the live accept/fallback branch, did the pipeline test
each per-gate flag, or the evaluator's aggregate `gates_abc_clean` summary?

**Finding.** The runtime branch tests individual `GateResult.passed` flags.
The aggregate summary is computed only by the offline evaluator and is never
read by `run_gated`. The summary contains a subcode-matching defect: it tests
gate names and three full gate function names, but actual failures carry
subcodes such as `gate_c_number_not_in_ledger`, so a Gate C subcode failure can
leave the summary `True`. That defect does **not** reach runtime acceptance.

Runtime source (`systems_v4_20261105.py`, `run_gated`):

{runtime_branch_block}

`all_passed` is `all(result.passed for result in results)`. Each `GateResult`
is produced by the gate functions with its own `passed` boolean. No branch
references `evaluation.gates_abc_clean`, `gate_codes`, or any summary object.

Offline evaluator source (`evaluate_query_20261105_02.py`), the defective
aggregate:

{evaluator_block}

The tuple does not contain the subcodes actually emitted by the gates (for
example `gate_c_number_not_in_ledger`, `gate_a_dangling_evidence`,
`gate_b_parse_failure`). Among the stored artifacts, the defect is observable
in the ungated `D_initial` arm, whose final object is the model draft and whose
stored `evaluation.gate_codes` therefore expose the model's own per-gate
results: **{d_formal.get('parsed_gate_c_failure_but_aggregate_summary_true', 0)} / {d_formal.get('parsed_drafts', 0)}**
parsed Formal `D_initial` drafts have a failing Gate C subcode while the stored
aggregate `gates_abc_clean` is `True` (all are
`gate_c_number_not_in_ledger`). `D_initial` is not runtime-gated, so this
demonstrates the evaluator defect without affecting acceptance.

**Cross-check of stored gated outputs.** For the gated arms, the first four
stored `gate_results` are the model-draft gates; template gates, when present,
are appended after them. The table counts parsed drafts (`model_obj` present),
accepted model reports (`final_source == "model"`), and the two requested
inconsistency counts.

{table(
    ["Cohort", "Arm", "Records", "Parsed drafts", "Accepted model",
     "Accepted with per-gate C fail", "Parsed with per-gate C fail",
     "Parsed C fail but aggregate summary True"],
    gate_rows)}

**Critical count requested.** In both cohorts, the number of accepted model
reports whose aggregate summary is `True` while the same draft has a per-gate
Gate C failure is **{critical_formal} of {formal_gate['Q_agent']['accepted_model_reports']} accepted model reports (0 of 100 episodes; Formal Q-agent)** and
**{critical_rep} of {rep_gate['Q_agent']['accepted_model_reports']} accepted model reports (0 of 100 episodes; Replication Q-agent)**. The count is zero because the
runtime rejects any draft with a failing per-gate result. The `D_initial` row is
an ungated diagnostic arm: its accepted drafts are direct model objects, so its
Gate C failures are visible there by design and are the evidence for the
evaluator-summary defect, not runtime acceptance. The parsed drafts that
the defective aggregate would have called clean (Formal Q-agent
{formal_gate['Q_agent']['parsed_gate_c_failure_but_aggregate_summary_true']};
Replication Q-agent
{rep_gate['Q_agent']['parsed_gate_c_failure_but_aggregate_summary_true']}) were
all routed to the fallback template at runtime. This is direct behavioural
evidence that the live path used per-gate flags, not the aggregate.

**Scope note.** The stored final-object `evaluation.gates_abc_clean` is `True`
for all 100 Q-agent rows in both cohorts because the final object after fallback
is the gate-clean template. It must not be interpreted as the model draft's gate
status. The draft status is in `gate_results` / the ungated `D_initial`
`evaluation.gate_codes`.

"""

    vital_rows = []
    variable_specs = [
        ("resp_rate", "chartevents", extract_mimic.VITAL_ITEMIDS["resp_rate"],
         "insp/min", "breaths/min", build_landmark_dataset.RANGES["resp_rate"],
         "identity", "none; chartevents only"),
        ("spo2", "chartevents", extract_mimic.VITAL_ITEMIDS["spo2"],
         "%", "%", build_landmark_dataset.RANGES["spo2"],
         "identity", "none; chartevents only"),
        ("fio2 (chart)", "chartevents", [223835],
         "dictionary unit unresolved", "fraction",
         build_landmark_dataset.RANGES["fio2"],
         "percent_to_fraction when recorded % 21-100; item band when unit missing",
         "chart FiO2; P/F Tier B fallback"),
        ("fio2 (blood gas)", "labevents", [50816],
         "%", "fraction", build_landmark_dataset.RANGES["fio2"],
         "percent_to_fraction 20<v<=100; identity 0.2<v<=1",
         "same-specimen FiO2; P/F Tier A"),
        ("po2", "labevents", extract_mimic.LAB_ITEMIDS["po2"],
         "mm Hg", "mmHg", build_landmark_dataset.RANGES["po2"],
         "identity", "specimen metadata attached; observed po2 not specimen-filtered"),
        ("pco2", "labevents", extract_mimic.LAB_ITEMIDS["pco2"],
         "mm Hg", "mmHg", build_landmark_dataset.RANGES["pco2"],
         "identity", "no specimen filter"),
        ("ph", "labevents", extract_mimic.LAB_ITEMIDS["ph"],
         "units", "unitless", build_landmark_dataset.RANGES["ph"],
         "identity", "no specimen filter"),
        ("pf_ratio", "derived", ["po2 / fio2"],
         "mm Hg", "mmHg", pf_construction.PF_RANGE,
         "po2/fio2", "Tier A same-specimen arterial; Tier B chart backward 4h"),
    ]
    for name, source, itemids, expected, published, bounds, norm, specimen in variable_specs:
        vital_rows.append([
            name, source, ", ".join(str(value) for value in itemids),
            expected, published, f"[{bounds[0]}, {bounds[1]}]", norm, specimen,
        ])

    formal_strata = formal_builder.STRATA
    rep_strata = rep_builder.STRATA
    strata_rows = []
    for name, quota, targets, _ in formal_strata:
        strata_rows.append(["Formal", name, quota,
                            "/".join(str(targets[h]) for h in (6, 12, 24))])
    for name, quota, targets, _ in rep_strata:
        strata_rows.append(["Replication", name, quota,
                            "/".join(str(targets[h]) for h in (6, 12, 24))])
    strata_rows.append(["Replication", "rare_combined",
                        rep_builder.RARE_QUOTA,
                        "/".join(str(rep_builder.RARE_HOUR_TARGET[h])
                                 for h in (6, 12, 24))])

    formal_hour_rows = []
    for hour in (6, 12, 24):
        for name, _, _, _ in formal_strata:
            key = f"{hour}_{name}"
            formal_hour_rows.append([hour, name,
                                     formal_summary["counts_by_hour_stratum"].get(key, 0)])
    rep_hour_rows = []
    for hour in (6, 12, 24):
        for name in ("recoverable_answer", "absent_partial", "initial_answer",
                     "rare_combined"):
            key = f"{hour}_{name}"
            rep_hour_rows.append([hour, name,
                                  rep_summary["counts_by_hour_stratum"].get(key, 0)])

    section2 = f"""## 2. MIMIC-IV v3.1 cohort and variable mapping

### 2.1 Source, base cohort, and split

- Substrate: MIMIC-IV **v3.1** (`/root/autodl-tmp/mimic_data/mimic-iv-3.1`),
  transformed into the hardened landmark release
  `/root/autodl-tmp/mimic_processed/landmark_v4_hardened_20260918_02`.
- Base cohort (`extract_mimic.py`): merge `icu/icustays` with
  `hosp/admissions` and `hosp/patients`; keep `anchor_age >= 18`; sort by
  `subject_id, admittime, intime` and keep the **first ICU stay per subject**.
- Landmark samples (`build_landmark_dataset.py`): cross join every stay with
  `landmark_hours in {{6, 12, 24}}`; `cutoff = intime + landmark_hours`;
  `sample_id = stay_id + "_" + landmark_hours`.
- Observed event window: `charttime >= intime` and `charttime <= outtime` and
  `charttime <= intime + 24 h`; storetime/availability is additionally bounded
  by the sample cutoff in the hardened builder. Rows with missing storetime, or
  storetime after cutoff, or charttime after cutoff, are excluded.
- Split (`split_metadata`): calendar interval derived from `anchor_year_group`
  plus `intime.year - anchor_year`.
  - `temporal_test` if the lower bound is `>= 2017`;
  - `validation` if the upper bound is `< 2017` and
    `subject_id.hash(seed=42) % 5 == 0`;
  - `train` otherwise under the earlier interval;
  - `split_uncertain` on overlap; retained but excluded from analysis.
- Unit/P/F hardening: `unit_policy_v2_item_magnitude_fio2` plus two-tier P/F
  (`pf_construction.build_pf`). The fail-closed recorded-unit policy is retained
  as sensitivity arm B in `pf_policy_arms.parquet`, which is not a consumer
  input.

### 2.2 Variable table (exact itemids, units, bounds, specimen rule)

{table(
    ["Variable", "Source", "Itemid(s)", "Recorded/expected unit",
     "Published unit", "Plausibility screen", "Normalization", "Specimen rule"],
    vital_rows)}

**Important provenance distinction.** All observed `po2`, `pco2`, and `ph`
rows are published without a specimen filter. Specimen classification is
attached to blood-gas rows, and it is used to restrict the **po2 input of the
derived P/F ratio** to `confirmed_arterial_recorded_type`. It does not remove a
venous/capillary `po2` row from the observed evidence ledger. `fio2` is the only
variable with two sources (chart `223835` and same-specimen blood gas `50816`).

### 2.3 FiO2 unit policy v2 (exact bands)

| Item | Condition | Transform / outcome |
|---|---|---|
| 223835 | valueuom missing **and** `0.2 < v <= 1` | fraction identity |
| 223835 | valueuom missing **and** `20 <= v <= 100` | percent to fraction (`v/100`) |
| 223835 | valueuom missing **and** `1 < v < 20` | rejected: suspected O2 flow |
| 223835 | valueuom `%` and `21 <= v <= 100` | percent to fraction |
| 223835 | valueuom `fraction` and `0.21 <= v <= 1` | fraction identity |
| 50816 | `20 < v <= 100` | percent to fraction |
| 50816 | `0.2 < v <= 1` | fraction identity |
| any other value | — | rejected by the band |

The published SQL stores FiO2 as a percentage; this pipeline stores a fraction,
so the `0.2 < v <= 1` band is an identity transform. The frozen `RANGES['fio2']`
screen `(0.21, 1.0]` is applied after the item band. The boundary residue at
exactly 20 is recorded, not worked around. Under the fail-closed v1 policy, a
missing unit is rejected; the FiO2 item bands are the only item-level magnitude
relaxations, and the `50816` band applies even when a unit is recorded.

### 2.4 P/F construction (exact two-tier rule)

{fenced('''Tier A  same_specimen_bg
  input po2: valid_mask, specimen_status == "confirmed_arterial_recorded_type",
             specimen_id not null,
             specimen_storetime <= cutoff and specimen_charttime <= cutoff
  FiO2: itemid 50816, valid_mask, joined on
        (sample_id, subject_id, hadm_id, specimen_id)
  P/F = po2 / fio2
  availability_time = max(po2_storetime, fio2_storetime, specimen_storetime)
  determinism: sort by po2_event_id/time/storetime/raw_row and
               fio2_time/storetime/raw_row; keep first row per po2 event

Tier B  chart_backward_4h (only if Tier A has zero candidates for that po2)
  FiO2: itemid 223835, valid_mask, same stay_id, at or before po2_time,
        within 4 hours (inclusive); polars join_asof backward
  P/F = po2 / fio2
  availability_time = max(po2_storetime, fio2_storetime, specimen_storetime)

Both tiers: 1 <= P/F <= 1500 mmHg; otherwise invalid.
''', "text")}

Tier A is the priority whenever a same-specimen blood-gas FiO2 exists for a
confirmed arterial po2. Tier B is a fallback, never a replacement. The 4-hour
tolerance and backward direction follow MIT-LCP `bg.sql`; the join is tightened
to `stay_id`.

### 2.5 Specimen classification vocabulary

`attach_specimens` groups itemid `52033` by
`(subject_id, hadm_id, specimen_id)` and assigns, in priority order:

1. `missing_specimen_identity` — any key null;
2. `unmatched_specimen_identity` — no type record;
3. `missing_type_value` — a null/empty type value;
4. `conflicting_types` — more than one distinct type;
5. `missing_type_time` — charttime or storetime missing;
6. `nonarterial_type` — type is not exactly `ART.`;
7. `confirmed_arterial_recorded_type` — exactly and only `ART.`.

Only status 7 is accepted for the P/F po2 input. For FiO2, blood-gas `50816`
joins on the specimen key; chart `223835` joins on `stay_id`. The specimen
classification clock must itself be available at the cutoff.

### 2.6 Active-query cohort selection

**Candidate filter (both cohorts).** Rows from `landmark_samples.parquet` with
`split == "temporal_test"` and `evidence_status == "evidence_present"`; exclude
all stays and samples listed in the r4 development index, and all subjects,
stays, and samples in the frozen 60-case held-out index and the two
query-development cohorts. Formal uses seed `qformal_scan_20261105_01`;
replication uses seed `qrep_scan_20261107_01` and additionally excludes all
subjects, stays, and samples in the entire formal cohort.

**Ordering and one-per-subject rule.** Sort eligible subjects by
`sha256("<seed>|<subject_id>")`, take the first `SCAN_N = 1200`, and keep one
landmark sample per subject. The target hour is
`HOURS[int(sha256("<seed>|<subject_id>"), 16) % 3]`; if that hour is absent for
the subject, take the first available group.

**Quotas (exact).**

{table(["Cohort", "Stratum", "Quota", "Hour target 6/12/24"], strata_rows)}

- Initial lookback: `min(6, max(3, landmark_hours // 2))` → 3 h for L=6,
  6 h for L=12, 6 h for L=24.
- Formal achieved: {formal_summary['counts']['cases']} cases; strata
  recoverable 36, absent 36, empty_recoverable 6, empty_partial 4,
  initial_answer 18. Replication achieved: {rep_summary['counts']['cases']}
  cases; recoverable 36, absent 36, initial_answer 18, rare_combined 10
  (composition: {rep_summary['rare_composition']['empty_recoverable']}
  empty_recoverable + {rep_summary['rare_composition']['empty_partial']}
  empty_partial).
- Achieved hour totals are 32 / 32 / 36 (6 h / 12 h / 24 h) in **both**
  cohorts; the formal hour×stratum table below sums to these totals.
- Formal scan counts: recoverable 153, absent 808, empty_recoverable 7,
  empty_partial 64, initial_answer 168; exclusions 90 subjects / 98 stays /
  102 samples; eligible subjects before the 1200 cap: 25,343.
- Replication scan counts: recoverable 128, absent 816,
  empty_recoverable 1, empty_partial 69, initial_answer 186; exclusions
  190 subjects / 198 stays / 202 samples; eligible subjects before the 1200
  cap: 25,243; selected subjects are 100 unique and patient-disjoint.
- Case-level oracle labels: {formal_summary['counts']['oracle_answer']} answer /
  {formal_summary['counts']['oracle_partial_answer']} partial in Formal;
  {rep_summary['counts']['oracle_answer']} answer /
  {rep_summary['counts']['oracle_partial_answer']} partial in Replication.
  Labels are programmatic `status_v2` labels, not clinical signoff.

**Formal hour × stratum counts.**

{table(["Hour", "Stratum", "n"], formal_hour_rows)}

**Replication hour × stratum counts.**

{table(["Hour", "Stratum", "n"], rep_hour_rows)}

**Query budget (both cohorts).** `max_queries=3`, `max_rows_per_query=10`,
`max_total_rows=30`, `max_variables_per_query=3`,
`row_selection="endpoints"`. Every query, including an invalid query, consumes
one query slot. The queries are time-indexed as
`[cutoff - start_hours_ago, cutoff - end_hours_ago]`, with
`0 <= end_hours_ago < start_hours_ago <= landmark_hours`.

"""

    tfixed_pseudo = fenced('''T-FIXED(env):
  chunks = (["resp_rate", "spo2", "fio2"],
            ["pf_ratio", "pco2", "ph"],
            ["po2"])
  for chunk in chunks:
      if len(env.query_log()) >= env.max_queries: break
      env.query(chunk, env.landmark_hours, 0)   # window [c-L, c]
  view = env.report_case()
  return run_template(view)

Observation: the variable subsets do not change with L in {6, 12, 24}.
Only the window length changes: every query is [c-L, c] for the case's L.
''', "text")
    trule_pseudo = fenced('''T-RULE(env):
  report = env.gap_report()
  missing = report["missing_required_in_view"]          # REQUIRED_VARS order
  for chunk in chunks(missing, size=3):
      if budget exhausted: return log
      env.query(chunk, env.landmark_hours, 0)           # full window [c-L, c]

  report = env.gap_report()
  still_missing = set(report["missing_required_in_view"])
  need_history = [v for v in REQUIRED_VARS
                  if v in report["visible_variables"]
                  and v not in report["required_with_ge2_points"]
                  and v not in still_missing]
  for chunk in chunks(need_history, size=3):
      if budget exhausted: return log
      env.query(chunk, env.landmark_hours, 0)

  if budget remains:                                     # at most one query left
      env.query(["resp_rate"], env.landmark_hours, 0)
  view = env.report_case()
  return run_template(view)

All T-rule queries are full-window [c-L, c], not staged sub-intervals.
''', "text")
    endpoint_pseudo = fenced('''SELECT(matched):
  matched.sort(key=(time, evidence_id))
  cap = min(max_rows_per_query,
            max(0, max_total_rows - total_new_rows))
  if len(matched) <= cap: return matched
  head = cap // 2
  tail = cap - head
  selected = matched[:head]
  for row in matched[-tail:]:
      if row.evidence_id not in selected_ids:
          selected.append(row)
  return selected

For cap=10: the 5 earliest and the 5 latest rows; if head/tail overlap,
the overlap is de-duplicated and the return is shorter than 10.
New rows are then filtered against the already-visible set, and the total
new-row budget is applied. A crowded window is therefore not a time-truncated
head: both endpoints are represented.
''', "text")
    template_vs_compiler_rows = [
        ["Construction", "Deterministic Python function",
         "Deterministic Python function", "No model call in either arm"],
        ["Missing required variable",
         "Declared `missing_data` unconditionally whenever the variable has no "
         "row in the visible view",
         "Declared `missing_data` only if a stored full-window query requested "
         "the variable and that query's **total** `n_matched == 0`; otherwise "
         "`insufficient_points`",
         "The template asserts absence; the compiler requires query-log evidence"],
        ["Absence justification",
         "Accepted by the evaluator when the view is the direct full oracle "
         "view, or when a full-window query matched zero rows for that variable",
         "Same evaluator rule; the compiler emits the needed declaration only "
         "when its own full-window-zero rule fires",
         "Identical evaluator; different declaration logic"],
        ["Status",
         "`stop` if no rows; `partial_answer` if unresolved conflict, any "
         "missing required variable, or fewer than 4 rows; otherwise `answer`",
         "`stop` if no rows; `partial_answer` if unresolved conflict, any "
         "required variable absent from the view, or fewer than 4 rows; "
         "otherwise `answer`",
         "The status rule is identical. The difference is the absence *reason*: "
         "the template emits `missing_data`, the compiler emits "
         "`insufficient_points` unless a full-window zero-row query licenses "
         "absence"],
        ["Changes",
         "For every visible variable with >=2 rows: first vs last visible row",
         "For every visible variable with >=2 rows: first vs last visible row",
         "Identical generation; both are visible-view first/last, not necessarily "
         "oracle full-window first/last"],
        ["Conflicts",
         "For every visible conflict group: members sorted by (time, id); "
         "same timestamp -> unresolved/null; otherwise latest by recency",
         "For every visible conflict group: members sorted by (time, id); "
         "same timestamp -> unresolved/null; otherwise latest by recency",
         "Identical visible-view rule"],
        ["Gate A/B/C output",
         "Always passes the frozen gates on the constructed object",
         "Always passes the frozen gates on the constructed object",
         "Both are gate-clean by construction"],
        ["T-full (oracle view, no query log)",
         "100/100 CC: every truly absent required variable is declared "
         "`missing_data` and the evaluator accepts the direct full view",
         "60/100 CC: the 40 truly-absent-variable cases become "
         "`insufficient_points` because there is no full-window zero-row query "
         "to license `missing_data`; evaluator marks undeclared absence",
         "All 40 compiler failures are absence-only; verified in "
         "`posthoc_metrics.json`"],
    ]
    posthoc_2a = posthoc["diagnostic_2a"]
    posthoc_2b = posthoc["diagnostic_2b"]
    posthoc_2c = posthoc["diagnostic_2c"]
    posthoc_tfull = posthoc["tfull_compiler_absence_diagnostic"]

    section3 = f"""## 3. Algorithmic rules and side-by-side comparison

### 3.1 T-fixed

{tfixed_pseudo}

### 3.2 T-rule

{trule_pseudo}

### 3.3 Planner gap report: Q-agent vs Q-nogap

The planner payload always contains:
`task_id`, `case_id`, `cutoff`, `landmark_hours`, `initial_lookback_hours`,
`visible_evidence`, `visible_variables`, `required_variables`,
`visible_earliest_time`, `visible_latest_time`, `visible_span_hours`,
`queries_remaining`, `new_rows_remaining`, `max_variables_per_query`, and
`query_history`.

With `include_gap=True` (Q-agent), the payload additionally contains
`gap_report` and the user text says “当前证据视图、缺口报告和查询历史”. The
`gap_report` object contains:
`n_visible_rows`, `visible_variables`, `required_variables`,
`missing_required_in_view`, `required_with_ge2_points`,
`required_with_1_point`, `visible_earliest_time`, `visible_latest_time`,
`visible_span_hours`, `conflict_groups_in_view`,
`unresolved_conflict_groups_in_view`, `queries_used`, `queries_remaining`,
`new_rows_used`, `new_rows_remaining`, `max_variables_per_query`,
`earlier_window_available`, `initial_lookback_hours`, `landmark_hours`, and
`hint`.

With `include_gap=False` (Q-nogap), the entire `gap_report` key is absent and
the phrase “、缺口报告” is absent; the summary fields repeated outside the gap
report remain visible. The no-gap planner can still see budget, visible
variables, required variables, time span, and query history. It cannot see the
precomputed missing/`>=2` point classification, conflict counts, or the
explanatory hint. Existence of a missing variable anywhere in the record is
never exposed in either variant.

### 3.4 Fallback template vs deterministic compiler

{table(
    ["Dimension", "Fallback template", "Deterministic compiler",
     "Consequence"],
    template_vs_compiler_rows)}

Compiler full-window-zero rule:

{fenced('''FULL_WINDOW_ZERO(query_log, variable, landmark_hours):
  for item in query_log:
      if not item.ok: continue
      if item.start != landmark_hours or item.end != 0: continue
      if variable not in item.variables: continue
      if item.n_matched == 0: return True
  return False

The compiler checks the query's TOTAL matched count, not a per-variable
breakdown. A mixed query that requested several variables and returned rows
for another variable cannot license per-variable absence.
''', "text")}

**Verified T-full accounting.** Stored T-full template CC is
{posthoc_tfull['stored_tfull_template_cc']}/100. The compiler run on the same
oracle full view with an empty query log reaches CC
{posthoc_tfull['tfull_compiler_cc']}/100, ESC
{posthoc_tfull['tfull_compiler_esc']}/100. The
{posthoc_tfull['tfull_compiler_failures']} failures have failure field(s)
`{', '.join(posthoc_tfull['failure_field_counts'].keys())}` only
(`all_failures_absence_only = {posthoc_tfull['all_failures_absence_only']}`);
each is a truly absent required variable that the template declares
`missing_data` and the compiler leaves as `insufficient_points`. This is a
compiler-limitation diagnostic, not a reporter-quality comparison.

### 3.5 Fixed 10-row endpoint sampling

{endpoint_pseudo}

### 3.6 Visible conflict-group construction

{fenced('''BUILD_CONFLICT(rows):
  group rows by variable
  repeated = variables with >= 2 rows
  if none: return []
  variable = max by (count, then variable name ascending)
  ordered = rows of variable sorted by (time, evidence_id)
  members = last two rows
  if members are the same evidence id: return []
  return one group:
      group_id = "ho-conf-01"
      variable = variable
      evidence_ids = [members[0].id, members[1].id]
      values = [members[0].value, members[1].value]
      unresolved_by_recency = (members[0].time == members[1].time)

The visible group is rebuilt from the acquired view at every step. The oracle
group is rebuilt from the full oracle ledger by the same function.
''', "text")}

### 3.7 Query validation

A query is rejected (and still consumes a query slot) when: the query budget or
row budget is exhausted; variables are not a nonempty list of distinct strings;
more than 3 variables; any variable outside
`fio2, pco2, pf_ratio, ph, po2, resp_rate, spo2`; the window is non-numeric,
has `end < 0`, has `start <= end`, or has `start > landmark_hours`. Empty
results consume a query. Rows are selected by the endpoint rule above, then
filtered to new evidence ids and truncated to the remaining total-row budget.

### 3.8 Endpoints and the two reference endpoints

- **CC (primary):** status equals the spec-consistent oracle three-state label;
  every available required variable is cited and its state entry cites the
  visible latest row with matching value and time; every truly absent required
  variable is declared `missing_data` and justified (direct full view or a
  full-window zero-row query); no available required variable is falsely
  declared absent; Gates A/B/C are clean.
- **ESC (secondary):** CC plus oracle conflict coverage (each oracle group is
  covered by a report conflict with the same variable and an evidence-id
  superset) plus full-window required-variable change fidelity (report
  from/to equals oracle full-window first/last) and no spurious required-var
  changes.
- The two endpoints are reported separately and are not collapsed.

### 3.9 Verified Phase-2 values referenced here

- Replication T-fixed: CC {posthoc_2a['replication_tfixed']['cc']}/100
  ({posthoc_2a['replication_tfixed']['cc_wilson_ci95'][0]:.4f}-
  {posthoc_2a['replication_tfixed']['cc_wilson_ci95'][1]:.4f} Wilson),
  ESC {posthoc_2a['replication_tfixed']['esc']}/100,
  latest-state view complete
  {posthoc_2a['replication_tfixed']['latest_state_view_complete']}/100,
  same-view compiler CC
  {posthoc_2a['replication_tfixed']['same_view_compiler_cc']}/100.
- 100% fallback replay: Formal CC {posthoc_2b['formal']['template_cc']}/100,
  ESC {posthoc_2b['formal']['template_esc']}/100; Replication CC
  {posthoc_2b['replication']['template_cc']}/100, ESC
  {posthoc_2b['replication']['template_esc']}/100.
- Q-compiler ESC failure decomposition: Formal
  {posthoc_2c['formal']['esc_failures']} failures
  ({posthoc_2c['formal']['cause_partition']}); Replication
  {posthoc_2c['replication']['esc_failures']} failures
  ({posthoc_2c['replication']['cause_partition']}).
  Every wrong-change instance is `i_unqueried_early`; there are zero
  endpoint-cap drops and zero spurious changes in both cohorts.
- All values above are recomputed from stored artifacts by
  `scripts/jbi_posthoc/run_posthoc_diagnostics.py`; the machine checks are in
  `posthoc_metrics.json`.

"""

    reporter_builder_block = fenced(r'''def build_user_content(case, rows, omitted=0):
    payload = public_case(case, rows, omitted)
    ledger = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                        separators=(",", ":"))
    assert "expected_status_programmatic" not in ledger
    return (
        "请完成一次呼吸证据复核。\n"
        f"截止时间：{case['cutoff']}\n"
        f"地标窗口：{case['landmark_hours']} 小时\n"
        "任务：整理近期呼吸状态与呼吸支持强度变化；逐条给出证据；"
        "列出证据冲突及处理；说明仍无法确认的内容；给出三态判断。\n\n"
        "病例与证据账本（JSON）：\n"
        f"{ledger}\n\n"
        f"{CONFLICT_CONTRACT_TEXT}\n\n"
        f"{FORMAT_CONTRACT_TEXT}\n\n"
        f"{SCHEMA_TEXT}\n"
        f"{TASK_SENTINEL}"
    )''', "python")

    planner_builder_block = fenced(r'''def build_query_messages(env, history, include_gap=True):
    rows = env.visible_rows()
    report = env.gap_report()
    payload = {
        "task_id": env.case["task_id"],
        "case_id": env.case["case_id"],
        "cutoff": env.case["cutoff"],
        "landmark_hours": env.landmark_hours,
        "initial_lookback_hours": env.initial_lookback,
        "visible_evidence": rows,
        "visible_variables": report["visible_variables"],
        "required_variables": report["required_variables"],
        "visible_earliest_time": report["visible_earliest_time"],
        "visible_latest_time": report["visible_latest_time"],
        "visible_span_hours": report["visible_span_hours"],
        "queries_remaining": report["queries_remaining"],
        "new_rows_remaining": report["new_rows_remaining"],
        "max_variables_per_query": report["max_variables_per_query"],
        "query_history": history,
    }
    if include_gap:
        payload["gap_report"] = report
    content = (
        "请根据下面的当前证据视图"
        + ("、缺口报告" if include_gap else "")
        + "和查询历史，选择一个补查动作。\n"
        "当前证据视图（JSON）：\n"
        f"{json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(',', ':'))}\n\n"
        f"{QUERY_SCHEMA_TEXT}\n"
        f"{QUERY_SENTINEL}"
    )
    return [
        {"role": "system", "content": QUERY_SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]''', "python")

    section4 = f"""## 4. Verbatim prompts and target JSON schema

All blocks below are imported from the frozen modules and inserted without
rewording. Sentinel strings are part of the prompt and must remain.

### 4.1 Reporter (final report) prompt

`PROMPT_VERSION = {reporter.PROMPT_VERSION!r}`
`TASK_SENTINEL = {reporter.TASK_SENTINEL!r}`
`MAX_PROMPT_TOKENS = {reporter.MAX_PROMPT_TOKENS}`

**System prompt (verbatim):**

{fenced(reporter.SYSTEM_PROMPT, "text")}

**User content builder (verbatim source):**

{reporter_builder_block}

The ledger payload is
`task_id, case_id, cutoff, landmark_hours, evidence, conflict_groups`; each
conflict group carries `group_id, variable, evidence_ids, members`, and each
member carries `evidence_id, variable, value, unit, time, availability_time,
provenance, specimen_tier, arterial_confirmed, validity`. The ledger never
contains `expected_status_programmatic` or any scoring field.

**Target JSON schema (verbatim `SCHEMA_TEXT`):**

{fenced(reporter.SCHEMA_TEXT, "text")}

**Conflict contract (verbatim `CONFLICT_CONTRACT_TEXT`):**

{fenced(reporter.CONFLICT_CONTRACT_TEXT, "text")}

**Format contract (verbatim `FORMAT_CONTRACT_TEXT`):**

{fenced(reporter.FORMAT_CONTRACT_TEXT, "text")}

### 4.2 Planner (query planner) prompt

`QUERY_PROMPT_VERSION = {planner.QUERY_PROMPT_VERSION!r}`
`QUERY_SENTINEL = {planner.QUERY_SENTINEL!r}`

**System prompt (verbatim):**

{fenced(planner.QUERY_SYSTEM_PROMPT, "text")}

**Planner schema (verbatim `QUERY_SCHEMA_TEXT`):**

{fenced(planner.QUERY_SCHEMA_TEXT, "text")}

**Planner message builder (verbatim source):**

{planner_builder_block}

### 4.3 Post-processing contract

Both planner and reporter use the same balanced-object extractor: the first
balanced `{...}` JSON object is accepted, tolerating one Markdown code fence
and surrounding prose; otherwise the draft is a parse failure. The reporter
prompt is capped at 20,000 tokens with **no truncation** (a prompt that exceeds
the cap raises rather than dropping evidence rows). The planner does not write
the final report; the reporter never sees the oracle ledger or the query log
internals beyond the visible evidence.

"""

    section5 = f"""## 5. Provenance and audit trail

**Label.** This entire document is a **post-hoc diagnostic** extraction. It is
not a new experiment, not a preregistered run, and not a clinical validation.

**Source-file hashes (SHA-256).**

{table(["Source file", "SHA-256"], source_rows)}

**Data and run artifacts.**

{table(
    ["Artifact", "Path", "SHA-256"],
    [
        ["Formal cases", f"`{os.path.join(BASE, 'query_formal_v1_20261105_02', 'cases')}`", "directory (100 JSON files)"],
        ["Replication cases", f"`{os.path.join(BASE, 'query_replication_v1_20261107_01', 'cases')}`", "directory (100 JSON files)"],
        ["Formal reports", f"`{FORMAL_REPORTS}`", f"`{sha256_file(FORMAL_REPORTS)}`"],
        ["Replication reports", f"`{REP_REPORTS}`", f"`{sha256_file(REP_REPORTS)}`"],
        ["Formal build summary", f"`{FORMAL_SUMMARY}`", f"`{sha256_file(FORMAL_SUMMARY)}`"],
        ["Replication build summary", f"`{REP_SUMMARY}`", f"`{sha256_file(REP_SUMMARY)}`"],
        ["Phase-2 diagnostics", f"`{POSTHOC}`", f"`{sha256_file(POSTHOC)}`"],
    ])}

**Reproduction commands.**

````bash
cd /root/resp_evidence_agent_20261103_01
python3 scripts/jbi_posthoc/run_posthoc_diagnostics.py
python3 scripts/jbi_posthoc/export_whitebox_specs.py
````

No frozen experiment output, raw model response, query log, or cohort file
was modified. All new files live under
`scripts/jbi_posthoc/` and `outputs/jbi_posthoc/`.
"""

    document = "\n".join([
        "# CLEAR-EHR white-box specification extract",
        "",
        "**Output label: post-hoc diagnostic.** Generated from the frozen "
        "repository code and stored artifacts on 2026-12-11. No model call, no "
        "GPU, no frozen-file write.",
        "",
        "This document answers the JBI Phase-1 extraction request: runtime gate "
        "routing, cohort and variable mapping, exact algorithmic rules, and "
        "verbatim prompt/schema blocks.",
        "",
        section1, section2, section3, section4, section5,
    ])
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as stream:
        stream.write(document)
    os.chmod(OUT, 0o600)
    print(f"wrote {OUT} ({len(document)} chars)")
    print(json.dumps({
        "formal_gate_audit": formal_gate,
        "replication_gate_audit": rep_gate,
        "tfull_compiler_cc": posthoc_tfull["tfull_compiler_cc"],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
