# Data access and release boundary

Version: release `0.1.0`

## 1. What ships in this repository

Only fully synthetic fixtures:

- fictional timestamps in the year 2030;
- `syn-` identifiers;
- no patient, admission, stay, or row identifiers;
- no MIMIC-IV rows, extracts, or perturbed real rows;
- no model weights;
- no prompts or reports from any real patient encounter.

The fixtures exist to exercise the code paths, not to represent clinical
distributions. Do not use their values for clinical interpretation.

## 2. MIMIC-IV is not redistributable here

MIMIC-IV is available only to credentialed users under the PhysioNet Data Use
Agreement. That agreement does not permit redistributing row-level records,
nor derived files that could permit re-identification.

Therefore this package does **not** include:

- MIMIC row-level data;
- case files built from MIMIC;
- subject/admission/stay/row identifiers;
- the case index, linkage table, or surrogate salt;
- raw model reports, generated prompts, or review forms that contain patient
  text;
- model weights or checkpoints.

Do not add any of these to the repository, a release archive, a container
image, or a public artifact store.

## 3. Bring-your-own-data

The benchmark is designed so users build cases locally under their own data
agreement:

1. Obtain credentialed access to the source database.
2. Extract the eligible respiratory variables for the landmark window.
3. Apply the bitemporal filter: `availability_time <= cutoff` and
   `time` inside `[cutoff - landmark_hours, cutoff]`.
4. Remove invalid/rejected measurements. The released ledger must contain only
   `validity == "valid"` rows.
5. Replace all identifiers with local pseudonyms. Never place
   `subject_id`, `hadm_id`, `stay_id`, `row_id`, or free-text notes in a case
   file.
6. Build `initial_evidence` as the recent first-pass subset and confirm it is a
   row-for-row subset of `full_evidence`.
7. Run `python -m clear_ehr validate --cases <dir>`.
8. Run the fixed-evidence positive control and the deterministic compiler
   before scoring any model.
9. Keep case files, prompts, reports, and logs on access-controlled storage
   with restrictive permissions (mode `0600` for sensitive artifacts).

Case files are still sensitive even without direct identifiers, because
longitudinal clinical measurements can be re-identifying in combination. Treat
them as controlled data, not as public benchmark data.

## 4. Local inference boundary

The reference work uses local inference only. Sending MIMIC-derived prompts or
reports to an external LLM API is not covered by the package and may violate
the source data agreement. Any external API use requires:

- explicit written permission from the data controller;
- a written review of the data use agreement;
- a new credential and an audited data-flow path;
- a new preregistration if it changes the model panel or protocol.

The package itself makes no network calls and contains no API client.

## 5. What may be shared publicly

Safe to share:

- this package and its synthetic fixtures;
- code, schemas, documentation, and aggregate results with no row-level data;
- aggregate counts, confidence intervals, and p-values that cannot be linked
  back to a patient;
- model identifiers and versions.

Not safe to share:

- case files, prompts, raw reports, query logs containing real timestamps or
  values, or review forms from real cases;
- the case index, salt, or any mapping between public labels and source rows;
- screenshots or notebooks containing row-level output.

## 6. PHI / secret scan

Run before packaging:

```bash
python scripts/check_no_phi.py
```

The scan checks that:

- shipped JSON fixtures contain only `syn-` evidence ids and no patient
  identifier fields;
- no data files other than the synthetic fixtures are present;
- package code has no network/model-library imports and no absolute workspace
  paths;
- no cache, archive, weight, or notebook files are present.

The scan is a guardrail, not a certification. A manual review is still
required before public release.

## 7. Incidents

If a sensitive artifact is found in a release candidate:

1. Do not publish or redistribute the artifact.
2. Remove it from the staging area and from any archive that contains it.
3. Record what was exposed, to whom, and for how long.
4. Follow the source database's incident-reporting procedure.
5. Rebuild the release from synthetic or aggregate inputs only.