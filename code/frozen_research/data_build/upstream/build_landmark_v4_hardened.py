"""v4 hardened build: v4 raw provenance, published item-level unit policy, two-tier PF.

Differences from ``build_landmark_v3_hardened`` (which stays frozen and untouched):

1. Raw inputs come from the v4 raw directory.  Vitals are the v3 file reused by
   absolute path and hash (recorded in the manifest); labs are a full rescan whose
   v3 item subset was proven identical by ``raw_overlap_reconciliation``.  The v4
   labs file additionally contains lab items that are not evidence variables, so it
   is narrowed here to the items this build publishes.  Narrowing at build time
   rather than at extraction time is deliberate: the raw file is then a complete
   record of what was read, and the audit's own item filter (``ITEMS``) is the
   independent transcription of the same subset.
2. The published unit policy is ``unit_policy_v2_item_magnitude_fio2`` (published
   item-level FiO2 bands) instead of the fail-closed recorded-unit policy.
3. P/F is built by ``pf_construction.build_pf`` (same-specimen first, chart
   fallback second) instead of the single-path ``pf_at_cutoff``.

Sensitivity arms are computed in the same pass and written to a **separate** file,
``pf_policy_arms.parquet``, which is not part of any consumer's read set:

    A  V2 units + both tiers      published main analysis (also in landmark_events)
    B  V1 units + same-specimen   strict arm
    C  V2 units + same-specimen   isolates the unit policy's effect
    D  V1 units + both tiers      consistency check; must equal B exactly, because
                                  under V1 no chart FiO2 row can ever be accepted
                                  and Tier B therefore contributes nothing.

Arm A minus arm C is the entire effect of the unit policy.  Arms B and D must be
equal on (sample, po2 event, tier); the build aborts otherwise, since a difference
would mean Tier B leaked a row the fail-closed policy rejected.
"""
import argparse, json
from pathlib import Path
import polars as pl
from extract_mimic import VITAL_ID2NAME, LAB_ID2NAME
from build_landmark_dataset import FEATURES, json_write
from build_landmark_v3 import prepare, available
from landmark_v3_hardening import attach_specimens
from landmark_v4_raw import sha256
from pf_construction import build_pf, TIERS, SAME_SPECIMEN_BG
from unit_policy import apply_unit_policy, POLICY_V1, POLICY_V2

B = Path('/root/autodl-tmp/mimic_processed')
DEFAULT_RAW = B / 'landmark_v4_raw_20260918_01'
DEFAULT_PARENT = B / 'landmark_v2_20260917_01'
BATCH = 500
LANDMARKS = [6, 12, 24]
ARTERIAL = 'confirmed_arterial_recorded_type'
RESP = ['spo2', 'resp_rate', 'po2', 'pco2', 'ph', 'fio2', 'pf_ratio']
# arm -> (unit policy, tiers); insertion order is the reporting order.
ARMS = {'A_v2_two_tier': (POLICY_V2, TIERS),
        'B_v1_same_specimen': (POLICY_V1, (SAME_SPECIMEN_BG,)),
        'C_v2_same_specimen': (POLICY_V2, (SAME_SPECIMEN_BG,)),
        'D_v1_two_tier': (POLICY_V1, TIERS)}
ARM_COLUMNS = ['arm', 'sample_id', 'stay_id', 'landmark_hours', 'po2_event_id', 'fio2_event_id',
               'component_tier', 'po2', 'fio2', 'normalized_value', 'valid_mask',
               'component_gap_h', 'cutoff']
# Exactly the item set this build may publish: the evidence variables (name is in
# FEATURES) plus the specimen-type row consumed by attach_specimens.  v3 applied
# this same narrowing at extraction time; it is applied here instead because the v4
# raw files are a complete record of what was read.  normalize_events would drop
# unrecognised names anyway, but the published set is stated rather than left to
# that filter: the audit transcribes the same set independently in ITEMS.
VITAL_EVIDENCE = {k: v for k, v in VITAL_ID2NAME.items() if v in FEATURES + ['temp_c', 'temp_f']}
LAB_EVIDENCE = {k: v for k, v in LAB_ID2NAME.items() if v in FEATURES}
PUBLISHED_ITEMIDS = set(VITAL_EVIDENCE) | set(LAB_EVIDENCE)
LAB_INPUT_IDS = sorted(set(LAB_EVIDENCE) | {52033})
KEEP = ['subject_id', 'hadm_id', 'stay_id', 'charttime', 'storetime', 'itemid', 'valuenum',
        'value', 'valueuom', 'name', 'event_id', 'raw_row',
        'labevent_id', 'specimen_id', 'specimen_type', 'specimen_status', 'type_records',
        'specimen_storetime', 'specimen_charttime', 'warning', 'flag']


def raw_paths(raw_dir):
    """Locate each raw source through the v4 raw manifest, not by naming convention.

    The vitals file is reused from the v3 lineage, so it does not live under
    ``raw_dir``; the manifest is the record of where the bytes actually came from,
    and every hash is re-verified here before the bytes are used.
    """
    m = json.loads((raw_dir / 'raw_source_manifest.json').read_text())
    out = {}
    for entry in m['sources']:
        p = Path(entry['path'])
        if sha256(p) != entry['sha256']:
            raise SystemExit(f'raw_source_hash_mismatch: {p}')
        out[p.name.split('_')[1]] = entry
    return {k: {'path': str(Path(v['path'])), 'rows': v['rows'], 'sha256': v['sha256'],
                'coverage': v['coverage']} for k, v in out.items()}


def batch_source(path, source, mapping, batch):
    d = pl.scan_parquet(path).filter(pl.col('stay_id').is_in(batch)).collect()
    if source == 'labs':
        d = attach_specimens(d.filter(pl.col('itemid').is_in(LAB_INPUT_IDS)))
    d = d.with_columns(pl.col('itemid').replace_strict(mapping).alias('name'),
                       (pl.lit(source + ':raw:') + pl.col('raw_row').cast(pl.String)).alias('event_id'))
    return prepare(d.select([k for k in KEEP if k in d.columns]), source)


def windowed(frame, sh):
    """Bind a landmark's sample and keep the 24 h charttime window before its cutoff.

    ``sample_id`` is bound here because derived components are keyed per sample;
    the derived frame already carries it, so callers must not join it again.
    """
    return (frame.join(sh.select('stay_id', 'sample_id', 'cutoff').unique(),
                       on='stay_id', how='inner')
            .filter((pl.col('charttime') <= pl.col('cutoff'))
                    & (pl.col('charttime') >= pl.col('cutoff') - pl.duration(hours=24))))


def arterial_only(frame):
    return frame.filter((pl.col('name') != 'po2') | (pl.col('specimen_status') == ARTERIAL))


def arms_frame(variants, sh):
    """Four sensitivity arms for one landmark, keyed by (arm, sample_id, po2 event)."""
    bind = sh.select('stay_id', 'cutoff', 'landmark_hours').unique()
    out = {}
    for arm, (policy, tiers) in ARMS.items():
        pf = build_pf(arterial_only(variants[policy]), tiers)
        out[arm] = (pf.join(bind, on='stay_id', how='left', validate='m:1')
                    .with_columns(pl.lit(arm).alias('arm')).select(ARM_COLUMNS))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output-dir', type=Path, required=True)
    ap.add_argument('--raw-dir', type=Path, default=DEFAULT_RAW)
    ap.add_argument('--parent', type=Path, default=DEFAULT_PARENT)
    a = ap.parse_args()
    o = a.output_dir
    o.mkdir(exist_ok=False)
    (o / 'event_parts').mkdir()
    raw, parent = a.raw_dir, a.parent
    s = pl.read_parquet(parent / 'landmark_samples.parquet')
    ids = s['stay_id'].unique().sort().to_list()
    sources = raw_paths(raw)
    manifests = [sources['vitals'], sources['labs']]
    counts, ex, qualities, spec, selected = [], [], [], [], []
    pf_rows, pf_tiers = 0, {}
    for bn, start in enumerate(range(0, len(ids), BATCH)):
        batch = ids[start:start + BATCH]
        ev = pl.concat([batch_source(sources['vitals']['path'], 'vitals', VITAL_EVIDENCE, batch),
                        batch_source(sources['labs']['path'], 'labs', LAB_EVIDENCE, batch)],
                       how='diagonal_relaxed')
        if bn == 0:
            published_ids = set(ev['itemid'].unique().to_list())
            if not published_ids <= PUBLISHED_ITEMIDS:
                raise SystemExit(f'unexpected_published_itemids: {sorted(published_ids - PUBLISHED_ITEMIDS)}')
            print('first batch itemids', len(published_ids), 'of', len(PUBLISHED_ITEMIDS),
                  'missing', sorted(PUBLISHED_ITEMIDS - published_ids), flush=True)
        # The unit policy is row-local, so applying it here and slicing per landmark is
        # equivalent to applying it after the window filter; it is done once per batch.
        variants = {p: apply_unit_policy(ev, p) for p in (POLICY_V2, POLICY_V1)}
        published = variants[POLICY_V2]
        qualities.append(published.group_by('name', 'unit_quality').len())
        spec.append(published.filter(pl.col('name') == 'po2').group_by('specimen_status').len())
        for h in LANDMARKS:
            sh = s.filter(pl.col('stay_id').is_in(batch) & (pl.col('landmark_hours') == h))
            sliced = {p: windowed(f, sh) for p, f in variants.items()}
            win = {p: available(f, pl.col('cutoff')) for p, f in sliced.items()}
            ex.append({'landmark_hours': h, 'charttime_rows': sliced[POLICY_V2].height,
                       'available_rows': win[POLICY_V2].height})
            pf = build_pf(arterial_only(win[POLICY_V2]), TIERS)
            arms = arms_frame(win, sh)
            for arm in arms.values():
                selected.append(arm)
            key = ['sample_id', 'po2_event_id', 'component_tier']
            if not (arms['B_v1_same_specimen'].select(key + ['fio2_event_id']).sort(key)
                    .equals(arms['D_v1_two_tier'].select(key + ['fio2_event_id']).sort(key))):
                raise SystemExit(f'arm_consistency_failed_batch_{bn}_landmark_{h}')
            pf_rows += pf.height
            for t in pf.group_by('component_tier').len().to_dicts():
                pf_tiers[t['component_tier']] = pf_tiers.get(t['component_tier'], 0) + t['len']
            frame = (pl.concat([win[POLICY_V2],
                                pf.join(sh.select('stay_id', 'cutoff').unique(), on='stay_id',
                                        how='left', validate='m:1')], how='diagonal_relaxed')
                     .with_columns(((pl.col('cutoff') - pl.col('charttime')).dt.total_seconds() / 3600)
                                   .alias('time_since_cutoff_h')))
            frame.write_parquet(o / 'event_parts' / f'part-{bn:04d}-{h:02d}.parquet', compression='zstd')
            counts.append(frame.group_by('sample_id').agg(
                pl.len().alias('observation_count'),
                pl.col('valid_mask').sum().alias('valid_observation_count'),
                (pl.col('valid_mask') & pl.col('name').is_in(RESP)).sum()
                .alias('valid_respiratory_count')))
        print('batch', bn + 1, 'of', len(range(0, len(ids), BATCH)), flush=True)
    s = (s.drop('observation_count', 'valid_observation_count', 'valid_respiratory_count',
                'evidence_eligible_mask', 'evidence_status', 'analysis_mask')
         .join(pl.concat(counts), on='sample_id', how='left')
         .with_columns(pl.col('observation_count', 'valid_observation_count',
                              'valid_respiratory_count').fill_null(0)))
    s = s.with_columns(
        (pl.col('valid_respiratory_count') > 0).alias('evidence_eligible_mask'),
        pl.when(pl.col('observation_count') == 0).then(pl.lit('empty_history'))
        .when(pl.col('valid_respiratory_count') == 0).then(pl.lit('no_valid_respiratory_evidence'))
        .otherwise(pl.lit('evidence_present')).alias('evidence_status'))
    s = s.with_columns((pl.col('target_mask') & pl.col('evidence_eligible_mask')
                        & (pl.col('split') != 'split_uncertain')).alias('analysis_mask'))
    s.write_parquet(o / 'landmark_samples.parquet')
    pl.scan_parquet(o / 'event_parts/*.parquet').sink_parquet(o / 'landmark_events.parquet',
                                                              compression='zstd')
    arms = pl.concat(selected, how='diagonal_relaxed')
    arms.write_parquet(o / 'pf_policy_arms.parquet', compression='zstd')
    summary = {arm: {'rows': g.height, 'valid_rows': int(g['valid_mask'].sum()),
                     'distinct_samples': g['sample_id'].n_unique(),
                     'by_tier': {r['component_tier']: r['len']
                                 for r in g.group_by('component_tier').len().to_dicts()}}
               for arm, g in ((k, arms.filter(pl.col('arm') == k)) for k in ARMS)}
    json_write(o / 'pf_sensitivity_summary.json',
               {'policy_v2': POLICY_V2, 'policy_v1': POLICY_V1, 'arms': summary,
                'published_arm': 'A_v2_two_tier', 'consistency_arm_b_equals_arm_d': True,
                'note': 'Arm A minus arm C isolates the published item-level unit rule; under V1 no '
                        'chart FiO2 row is ever accepted, so arm D must equal arm B, and Tier B '
                        'contributes nothing to the strict arm.'})
    pl.concat(qualities).group_by('name', 'unit_quality').agg(pl.col('len').sum()).write_csv(
        o / 'unit_quality_counts.csv')
    pl.concat(spec).group_by('specimen_status').agg(pl.col('len').sum()).write_csv(
        o / 'specimen_exclusion_counts.csv')
    json_write(o / 'availability_exclusions.json',
               pl.DataFrame(ex).group_by('landmark_hours').sum().to_dicts())
    json_write(o / 'build_manifest.json',
               {'status': 'built_pending_audit_not_frozen', 'version': 'v4', 'parent': str(parent),
                'samples': s.height, 'pf_rows': pf_rows, 'pf_rows_by_tier': pf_tiers,
                'landmark_hours': LANDMARKS, 'raw_dir': str(raw), 'source_coverage': manifests,
                'unit_policy': POLICY_V2 + '; published item-magnitude FiO2 bands transcribed from '
                              'MIT-LCP mimic-iv/concepts/measurement/bg.sql, applied to items '
                              '223835 and 50816 only. The fail-closed recorded-unit policy is '
                              'retained as sensitivity arm B.',
                'pf_policy': 'same-specimen 50816 first, chart 223835 backward <=4h on stay_id '
                             'second; sensitivity arms live in pf_policy_arms.parquet, which is '
                             'not a consumer input',
                'no_post_cutoff_rows': 'every published event, observed or derived, satisfies '
                                       'charttime <= cutoff and availability_time <= cutoff'})
    print(json.dumps({'samples': s.height, 'pf_rows': pf_rows, 'pf_rows_by_tier': pf_tiers}))
    print(json.dumps({'pf_sensitivity': {k: {kk: vv for kk, vv in v.items() if kk != 'by_tier'}
                                         for k, v in summary.items()}}))


if __name__ == '__main__':
    main()