"""Versioned pulmonary evidence/label builder; never overwrites an existing run.

Clinical charttime safety is NOT availability/storetime safety. Existing v1 assets
are read-only. Labels and observation evidence are serialized separately.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import polars as pl

OUT_DIR = Path('/root/autodl-tmp/mimic_processed')
RAW_DIR = Path('/root/autodl-tmp/mimic_data/mimic-iv-3.1')
LANDMARKS = [6, 12, 24]
OBS_H = 24
HORIZON_H = 12
# Broad plausibility screens, not clinical reference intervals or validated cutoffs.
RANGES = {
    'heart_rate': (1., 350.), 'sbp_ni': (10., 350.), 'dbp_ni': (5., 250.),
    'map_ni': (5., 300.), 'sbp_art': (10., 350.), 'dbp_art': (5., 250.),
    'map_art': (5., 300.), 'resp_rate': (1., 100.), 'spo2': (1., 100.),
    'temperature': (25., 45.), 'fio2': (.21, 1.), 'po2': (1., 1000.),
    'pco2': (1., 250.), 'ph': (6., 8.), 'lactate': (0., 40.),
    'creatinine': (0., 50.), 'wbc': (0., 500.), 'hemoglobin': (0., 30.),
    'platelet': (0., 3000.), 'pf_ratio': (1., 1500.),
}
FEATURES = list(RANGES)
UNITS = {'heart_rate':'bpm', 'resp_rate':'breaths/min', 'spo2':'%',
         'temperature':'degC', 'fio2':'fraction', 'po2':'mmHg', 'pco2':'mmHg',
         'ph':'unitless', 'lactate':'mmol/L', 'creatinine':'mg/dL',
         'wbc':'K/uL', 'hemoglobin':'g/dL', 'platelet':'K/uL', 'pf_ratio':'mmHg'}
UNITS.update({v:'mmHg' for v in RANGES if v.startswith(('sbp_', 'dbp_', 'map_'))})
BLOCKERS = [
    'Extracted observations lack storetime/result availability: charttime cutoff does not prove real-time availability.',
    'Extracted labs lack specimen metadata: po2 and derived pf_ratio are oxygenation proxies, not confirmed arterial PaO2/PF or ARDS diagnoses.',
    'Endpoint uses procedureevents itemid 225792 only; uncertain earlier legacy mode episodes are conservatively masked. Specificity improved, sensitivity and true initiation timing still require clinical phenotype validation.',
    'First-ever means first recorded episode within the selected stay; pre-stay/lifetime ventilation is not ascertained.',
    'Source extraction discarded itemid, measured units and missing numeric rows; units are mapping-inferred, raw means extracted numeric not original chart string.',
    'Anchor-derived calendar-year intervals are coarse bounds, not recovered dates; boundary-overlap subjects are split_uncertain.',
    'Completeness of upstream extraction is not certified against full raw event tables; no clinical readiness or formal freeze.',
]


def as_dt(df, cols):
    for c in cols:
        if df.schema[c] == pl.String:
            df = df.with_columns(pl.col(c).str.to_datetime(strict=False))
        df = df.with_columns(pl.col(c).cast(pl.Datetime('us')))
    return df


def normalize_events(df: pl.DataFrame) -> pl.DataFrame:
    """Keep rejected numeric observations and provenance, never clip values."""
    df = df.with_columns(pl.col('name').alias('raw_name'),
                         pl.col('valuenum').cast(pl.Float64).alias('raw_value'))
    df = df.with_columns(
        pl.when(pl.col('raw_name').is_in(['temp_c', 'temp_f']))
          .then(pl.lit('temperature')).otherwise(pl.col('raw_name')).alias('name'),
        pl.when(pl.col('raw_name') == 'temp_f').then((pl.col('raw_value')-32.)*5./9.)
          .when((pl.col('raw_name') == 'fio2') & (pl.col('raw_value') > 1.))
          .then(pl.col('raw_value')/100.).otherwise(pl.col('raw_value')).alias('normalized_value'),
        pl.when(pl.col('raw_name') == 'temp_f').then(pl.lit('fahrenheit_to_celsius'))
          .when(pl.col('raw_name') == 'temp_c').then(pl.lit('celsius_identity'))
          .when((pl.col('raw_name') == 'fio2') & (pl.col('raw_value') > 1.))
          .then(pl.lit('percent_to_fraction_by_value'))
          .when(pl.col('raw_name') == 'fio2').then(pl.lit('fraction_identity_by_value'))
          .otherwise(pl.lit('identity')).alias('normalization'),
    ).filter(pl.col('name').is_in(FEATURES))
    df = df.with_columns(
        pl.col('name').replace_strict({k:v[0] for k,v in RANGES.items()}, return_dtype=pl.Float64).alias('range_low'),
        pl.col('name').replace_strict({k:v[1] for k,v in RANGES.items()}, return_dtype=pl.Float64).alias('range_high'),
        pl.col('name').replace_strict(UNITS).alias('unit'),
    ).with_columns(
        (pl.col('normalized_value').is_finite() &
         pl.col('normalized_value').is_between(pl.col('range_low'), pl.col('range_high'))).fill_null(False).alias('valid_mask'),
        pl.when(pl.col('raw_value').is_null()).then(pl.lit('missing_numeric'))
          .when(~pl.col('raw_value').is_finite()).then(pl.lit('nonfinite'))
          .when(~pl.col('normalized_value').is_between(pl.col('range_low'),pl.col('range_high')))
          .then(pl.lit('outside_plausibility_screen')).otherwise(pl.lit('screen_pass_not_clinically_validated')).alias('quality_flag'),
    ).with_columns(
        pl.when(pl.col('valid_mask')).then(pl.col('normalized_value')).otherwise(None).alias('value'),
        pl.lit(True).alias('observed_mask'), pl.lit(False).alias('imputed_mask'),
        pl.lit(False).alias('derived_mask'), pl.lit('mapping_inferred_not_recorded').alias('unit_provenance'),
        pl.lit('unavailable_storetime').alias('availability_status'),
        pl.lit(None, dtype=pl.Datetime('us')).alias('availability_time'),
        pl.lit(None, dtype=pl.Datetime('us')).alias('po2_time'),
        pl.lit(None, dtype=pl.Datetime('us')).alias('fio2_time'),
    ).drop('valuenum')
    return df


def backward_pf(events: pl.DataFrame) -> pl.DataFrame:
    """Use only valid, prior/simultaneous FiO2 <=2h, with both component times."""
    po = events.filter((pl.col('name')=='po2') & pl.col('valid_mask')).select(
        'stay_id', pl.col('charttime').alias('po2_time'),
        pl.col('value').alias('po2'), pl.col('raw_value').alias('po2_raw'),
        pl.col('event_id').alias('po2_event_id'))
    fi = events.filter((pl.col('name')=='fio2') & pl.col('valid_mask')).select(
        'stay_id', pl.col('charttime').alias('fio2_time'), pl.col('value').alias('fio2'),
        pl.col('raw_value').alias('fio2_raw'), pl.col('normalization').alias('fio2_normalization'),
        pl.col('event_id').alias('fio2_event_id'))
    # Lexical event id breaks exact timestamp ties deterministically (not clinical priority).
    pf = po.sort(['po2_time','po2_event_id']).join_asof(
        fi.sort(['fio2_time','fio2_event_id']), left_on='po2_time', right_on='fio2_time',
        by='stay_id', strategy='backward', tolerance='2h', check_sortedness=False).drop_nulls('fio2')
    pf = pf.with_columns((pl.col('po2')/pl.col('fio2')).alias('normalized_value'))
    pf = pf.with_columns(
        pl.col('normalized_value').is_between(*RANGES['pf_ratio']).alias('valid_mask'),
        pl.col('po2_time').alias('charttime'),
        (pl.lit('pf:')+pl.col('po2_event_id')+pl.lit(':')+pl.col('fio2_event_id')).alias('event_id'),
        ((pl.col('po2_time')-pl.col('fio2_time')).dt.total_seconds()/3600.).alias('component_gap_h'),
        pl.lit('pf_ratio').alias('name'), pl.lit('derived_po2_fio2').alias('source'),
        pl.lit('po2/fio2_backward_2h').alias('normalization'),
        pl.lit(True).alias('derived_mask'), pl.lit(False).alias('observed_mask'),
        pl.lit(False).alias('imputed_mask'), pl.lit('mmHg').alias('unit'),
        pl.lit('mapping_inferred_not_recorded').alias('unit_provenance'),
        pl.lit('unavailable_storetime').alias('availability_status'),
        pl.lit(None,dtype=pl.Datetime('us')).alias('availability_time'),
        pl.lit('pf_ratio').alias('raw_name'), pl.lit(None,dtype=pl.Float64).alias('raw_value'),
        pl.lit(RANGES['pf_ratio'][0]).alias('range_low'),pl.lit(RANGES['pf_ratio'][1]).alias('range_high'),
    ).with_columns(
        pl.when(pl.col('valid_mask')).then(pl.col('normalized_value')).otherwise(None).alias('value'),
        pl.when(pl.col('valid_mask')).then(pl.lit('derived_specimen_unverified'))
          .otherwise(pl.lit('outside_plausibility_screen')).alias('quality_flag'))
    return pf


def split_metadata(meta: pl.DataFrame, patients: pl.DataFrame, boundary=2017) -> pl.DataFrame:
    """Disjoint interval split, random patient validation; retain ambiguous ranges."""
    x = meta.join(patients.select('subject_id','anchor_year','anchor_year_group'),on='subject_id',how='left')
    x = x.with_columns(
        pl.col('anchor_year_group').str.extract(r'^(\d{4})',1).cast(pl.Int32).alias('anchor_low'),
        pl.col('anchor_year_group').str.extract(r'(\d{4})$',1).cast(pl.Int32).alias('anchor_high'),
        (pl.col('intime').dt.year()-pl.col('anchor_year')).alias('year_offset'))
    x = x.with_columns((pl.col('anchor_low')+pl.col('year_offset')).alias('icu_year_lower'),
                        (pl.col('anchor_high')+pl.col('year_offset')).alias('icu_year_upper'))
    return x.with_columns(
        pl.when(pl.col('icu_year_upper')<boundary)
          .then(pl.when(pl.col('subject_id').hash(seed=42)%5==0).then(pl.lit('validation')).otherwise(pl.lit('train')))
          .when(pl.col('icu_year_lower')>=boundary).then(pl.lit('temporal_test'))
          .otherwise(pl.lit('split_uncertain')).alias('split'))


def candidates(meta: pl.DataFrame, vent: pl.DataFrame) -> pl.DataFrame:
    """Retain all prespecified landmarks and explicit at-risk/target masks.

    Binary negatives require complete ICU observation. Death/discharge before
    ventilation are masked competing/censored outcomes, never negative controls.
    Ties with ventilation are conservatively masked.
    """
    first = vent.with_columns(pl.col('stay_id').cast(meta.schema['stay_id'])).group_by('stay_id').agg(pl.col('vent_start').min().alias('first_vent_start'))
    x = meta.join(pl.DataFrame({'landmark_hours':LANDMARKS}),how='cross').with_columns(
        (pl.col('intime')+pl.duration(hours=pl.col('landmark_hours'))).alias('cutoff'))
    x = x.join(first,on='stay_id',how='left').with_columns(
        (pl.col('cutoff')+pl.duration(hours=HORIZON_H)).alias('prediction_end'),
        (pl.col('stay_id').cast(pl.String)+pl.lit('_')+pl.col('landmark_hours').cast(pl.String)).alias('sample_id'),
        pl.min_horizontal('outtime','dischtime','deathtime').alias('observation_end'),
        ((pl.col('hospital_mortality')==1)&pl.col('deathtime').is_null()).alias('death_time_missing'),
    )
    conflict = (pl.col('intime').is_null() | pl.col('outtime').is_null() |
                (pl.col('outtime')<=pl.col('intime')) |
                (pl.col('dischtime')<pl.col('intime')) |
                (pl.col('deathtime')<pl.col('intime')) |
                ((pl.col('hospital_mortality')==0)&pl.col('deathtime').is_not_null()) |
                (pl.col('deathtime')>pl.col('dischtime'))).fill_null(False)
    prior = (pl.col('first_vent_start')<=pl.col('cutoff')).fill_null(False)
    x = x.with_columns(
        prior.alias('prior_recorded_ventilation'), conflict.alias('metadata_time_conflict'),
        (pl.col('observation_end')<=pl.col('cutoff')).fill_null(True).alias('not_observed_at_cutoff'),
    ).with_columns(
        (~pl.col('prior_recorded_ventilation') & ~pl.col('metadata_time_conflict') &
         ~pl.col('not_observed_at_cutoff') & ~pl.col('death_time_missing')).alias('eligibility_mask'))
    positive = ((pl.col('first_vent_start')>pl.col('cutoff')) &
                (pl.col('first_vent_start')<=pl.col('prediction_end')) &
                (pl.col('first_vent_start')<pl.col('observation_end'))).fill_null(False)
    tie = ((pl.col('first_vent_start')==pl.col('observation_end')) &
           (pl.col('first_vent_start')<=pl.col('prediction_end'))).fill_null(False)
    death = ((pl.col('deathtime')==pl.col('observation_end')) &
             (pl.col('deathtime')<=pl.col('prediction_end'))).fill_null(False)
    short = (pl.col('observation_end')<pl.col('prediction_end')).fill_null(True)
    x = x.with_columns(
        pl.when(pl.col('metadata_time_conflict')).then(pl.lit('metadata_time_conflict'))
          .when(pl.col('prior_recorded_ventilation')).then(pl.lit('prior_recorded_ventilation'))
          .when(pl.col('death_time_missing')).then(pl.lit('death_time_missing'))
          .when(pl.col('not_observed_at_cutoff')).then(pl.lit('not_observed_at_cutoff'))
          .when(tie).then(pl.lit('vent_competing_time_tie'))
          .when(positive).then(pl.lit('incident_recorded_ventilation'))
          .when(death).then(pl.lit('competing_death'))
          .when(short).then(pl.lit('discharge_incomplete_window'))
          .otherwise(pl.lit('complete_no_event')).alias('label_status'))
    return x.with_columns(
        pl.col('label_status').is_in(['incident_recorded_ventilation','complete_no_event']).alias('target_mask'),
        pl.when(pl.col('label_status')=='incident_recorded_ventilation').then(1)
          .when(pl.col('label_status')=='complete_no_event').then(0).otherwise(None).cast(pl.Int8).alias('outcome'),
        pl.when(pl.col('label_status')=='incident_recorded_ventilation').then(pl.col('first_vent_start'))
          .otherwise(None).alias('event_time'),
        pl.lit('provisional_recorded_ventilation_not_validated_invasive').alias('endpoint_quality'))


def load_events(base: Path, meta: pl.DataFrame) -> pl.DataFrame:
    # Row ids refer to unchanged source parquet row order, not reconstructed raw itemids.
    vit = pl.scan_parquet(base/'vitals.parquet').with_row_index('source_row').filter(
        pl.col('stay_id').is_in(meta['stay_id'].implode()) &
        pl.col('name').is_in(FEATURES+['temp_c','temp_f']))
    lab = pl.scan_parquet(base/'labs.parquet').with_row_index('source_row').filter(
        pl.col('name').is_in(FEATURES)).join(meta.select('subject_id','hadm_id','stay_id').lazy(),
                                         on=['subject_id','hadm_id'],how='inner')
    frames = []
    for source, lazy in [('vitals',vit),('labs',lab)]:
        d = lazy.select(pl.col('stay_id').cast(pl.Int64),pl.col('charttime').cast(pl.Datetime('us')),
                        'name',pl.col('valuenum').cast(pl.Float64),'source_row').collect()
        d = d.join(meta.select('stay_id','intime','outtime'),on='stay_id').filter(
            (pl.col('charttime')>=pl.col('intime')) & (pl.col('charttime')<=pl.col('outtime')) &
            (pl.col('charttime')<=pl.col('intime')+pl.duration(hours=max(LANDMARKS))))
        d = d.drop('intime','outtime').with_columns(
            pl.lit(source).alias('source'),
            (pl.lit(source+':')+pl.col('source_row').cast(pl.String)).alias('event_id'))
        frames.append(normalize_events(d))
    return pl.concat(frames,how='diagonal_relaxed')


def json_write(path, obj):
    with Path(path).open('x') as f:
        json.dump(obj,f,indent=2,default=str,allow_nan=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source-dir',type=Path,default=OUT_DIR)
    ap.add_argument('--raw-dir',type=Path,default=RAW_DIR)
    ap.add_argument('--output-dir',type=Path)
    ap.add_argument('--test',action='store_true')
    ap.add_argument('--batch-stays',type=int,default=2000)
    args = ap.parse_args()
    if args.batch_stays < 1:
        ap.error('--batch-stays must be positive')
    out = args.output_dir or args.source_dir/('landmark_v2_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    out.mkdir(parents=True,exist_ok=False)
    (out/'event_parts').mkdir()
    print(f'Output: {out}',flush=True)
    static = as_dt(pl.read_csv(args.source_dir/'static.csv'),['intime','outtime','dischtime'])
    adm = as_dt(pl.read_csv(args.raw_dir/'hosp/admissions.csv',columns=['subject_id','hadm_id','deathtime']),['deathtime'])
    patients = pl.read_csv(args.raw_dir/'hosp/patients.csv',columns=['subject_id','anchor_year','anchor_year_group'])
    assert static['stay_id'].n_unique()==static.height and static['subject_id'].n_unique()==static.height
    meta = split_metadata(static.join(adm,on=['subject_id','hadm_id'],how='left',validate='m:1'),patients)
    if args.test:
        meta = meta.sort('stay_id').head(200)
    meta.select('subject_id','stay_id','anchor_year','anchor_year_group','icu_year_lower','icu_year_upper','split').write_parquet(out/'split_manifest.parquet')
    legacy_vent = as_dt(pl.read_parquet(args.source_dir/'vent_episodes.parquet'),['vent_start','vent_end'])
    proc = pl.scan_csv(args.raw_dir/'icu/procedureevents.csv').filter(pl.col('itemid')==225792).select(
        'subject_id','hadm_id','stay_id','itemid','starttime','endtime','storetime','statusdescription').collect()
    proc = as_dt(proc,['starttime','endtime','storetime']).join(
        meta.select('subject_id','hadm_id','stay_id','intime','outtime'),
        on=['subject_id','hadm_id','stay_id'],how='inner',validate='m:1')
    proc = proc.with_columns((pl.col('starttime').is_not_null() &
        (pl.col('starttime')<=pl.col('outtime')) &
        (pl.col('endtime').is_null() | (pl.col('endtime')>=pl.col('starttime'))) &
        ~pl.col('statusdescription').fill_null('').str.contains('(?i)cancel|rewrite')).alias('usable_start'))
    proc.write_parquet(out/'invasive_procedure_provenance.parquet')
    vent = proc.filter(pl.col('usable_start')).select('stay_id',pl.col('starttime').alias('vent_start'))
    samples = candidates(meta,vent)
    legacy_first = legacy_vent.group_by('stay_id').agg(pl.col('vent_start').min().alias('legacy_first_start'))
    samples = samples.join(legacy_first,on='stay_id',how='left').with_columns(
        ((pl.col('legacy_first_start')<=pl.col('cutoff')) &
         (pl.col('first_vent_start').is_null() | (pl.col('legacy_first_start')<pl.col('first_vent_start')))).fill_null(False).alias('uncertain_prior_ventilation'))
    samples = samples.with_columns(
        pl.when(pl.col('uncertain_prior_ventilation') & pl.col('eligibility_mask')).then(pl.lit('uncertain_prior_ventilation'))
          .otherwise(pl.col('label_status')).alias('label_status'),
        (pl.col('eligibility_mask') & ~pl.col('uncertain_prior_ventilation')).alias('eligibility_mask'),
        (pl.col('target_mask') & ~pl.col('uncertain_prior_ventilation')).alias('target_mask'),
        pl.when(~pl.col('uncertain_prior_ventilation')).then(pl.col('outcome')).otherwise(None).alias('outcome'),
        pl.when(~pl.col('uncertain_prior_ventilation')).then(pl.col('event_time')).otherwise(None).alias('event_time'),
        pl.lit('procedure_225792_specific_sensitivity_unvalidated').alias('endpoint_quality'))
    events = load_events(args.source_dir,meta)
    pf = backward_pf(events)
    pf.write_parquet(out/'pf_components.parquet',compression='zstd')
    events = pl.concat([events,pf],how='diagonal_relaxed')
    print(f'Stays={meta.height:,}; candidates={samples.height:,}; unique source/derived events={events.height:,}; PF={pf.height:,}',flush=True)
    quality = events.group_by('source','name','quality_flag','normalization').len().sort('source','name','quality_flag')
    quality.write_csv(out/'source_quality_counts.csv')
    counts=[]
    ids=meta['stay_id'].sort().to_list()
    for bn,start in enumerate(range(0,len(ids),args.batch_stays)):
        batch=ids[start:start+args.batch_stays]
        s=samples.filter(pl.col('stay_id').is_in(batch)).select('sample_id','stay_id','cutoff')
        e=events.filter(pl.col('stay_id').is_in(batch)).join(s,on='stay_id',how='inner').filter(
            (pl.col('charttime')>=pl.col('cutoff')-pl.duration(hours=OBS_H)) &
            (pl.col('charttime')<=pl.col('cutoff')) &
            (pl.col('po2_time').is_null() | (pl.col('po2_time')<=pl.col('cutoff'))) &
            (pl.col('fio2_time').is_null() | (pl.col('fio2_time')<=pl.col('cutoff')))).with_columns(
                ((pl.col('cutoff')-pl.col('charttime')).dt.total_seconds()/3600.).alias('time_since_cutoff_h'))
        e.write_parquet(out/'event_parts'/f'part-{bn:05d}.parquet',compression='zstd')
        counts.append(e.group_by('sample_id').agg(pl.len().alias('observation_count'),
            pl.col('valid_mask').sum().alias('valid_observation_count'),
            (pl.col('valid_mask') & pl.col('name').is_in(['spo2','fio2','po2','pco2','ph','resp_rate','pf_ratio'])).sum().alias('valid_respiratory_count')))
        print(f'Batch {bn+1}: events={e.height:,}',flush=True)
    # Explicit zero-event rows remain in sample table; no stale-part/resume reuse.
    if counts:
        c=pl.concat(counts)
    else:
        c=pl.DataFrame(schema={'sample_id':pl.String,'observation_count':pl.UInt32,'valid_observation_count':pl.UInt32,'valid_respiratory_count':pl.UInt32})
    samples=samples.join(c,on='sample_id',how='left').with_columns(
        pl.col('observation_count','valid_observation_count','valid_respiratory_count').fill_null(0))
    samples=samples.with_columns(
        (pl.col('valid_respiratory_count')>0).alias('evidence_eligible_mask'),
        pl.when(pl.col('observation_count')==0).then(pl.lit('empty_history'))
          .when(pl.col('valid_respiratory_count')==0).then(pl.lit('no_valid_respiratory_evidence'))
          .otherwise(pl.lit('evidence_present')).alias('evidence_status'))
    samples=samples.with_columns((pl.col('target_mask') & pl.col('evidence_eligible_mask') &
        (pl.col('split')!='split_uncertain')).alias('analysis_mask'))
    samples.write_parquet(out/'landmark_samples.parquet',compression='zstd')
    parts=sorted((out/'event_parts').glob('*.parquet'))
    if parts:
        pl.scan_parquet(parts).sink_parquet(out/'landmark_events.parquet',compression='zstd')
    else:
        events.head(0).with_columns(pl.lit(None,dtype=pl.String).alias('sample_id'),
            pl.lit(None,dtype=pl.Datetime('us')).alias('cutoff'),
            pl.lit(None,dtype=pl.Float64).alias('time_since_cutoff_h')).write_parquet(out/'landmark_events.parquet')
    source_paths=[args.source_dir/f for f in ['static.csv','vitals.parquet','labs.parquet','vent_episodes.parquet','pf_events.parquet']]+[
        args.raw_dir/'hosp/admissions.csv',args.raw_dir/'hosp/patients.csv',args.raw_dir/'icu/procedureevents.csv',args.raw_dir/'icu/d_items.csv']
    source_manifest=[]
    for path in source_paths:
        sha=hashlib.sha256()
        with path.open('rb') as f:
            for block in iter(lambda:f.read(8*1024*1024),b''): sha.update(block)
        source_manifest.append({'path':str(path),'bytes':path.stat().st_size,'sha256':sha.hexdigest()})
    report={
        'version':'landmark_v2','status':'built_pending_independent_audit_not_frozen',
        'output_dir':str(out),'test_mode':args.test,'stays':meta.height,'samples':samples.height,
        'label_counts':samples.group_by('label_status').len().sort('label_status').to_dicts(),
        'split_counts':samples.group_by('split').agg(pl.len(),pl.col('target_mask').sum(),pl.col('analysis_mask').sum(),pl.col('outcome').sum()).sort('split').to_dicts(),
        'empty_history':samples.filter(pl.col('observation_count')==0).height,
        'no_valid_respiratory_evidence':samples.filter(~pl.col('evidence_eligible_mask')).height,
        'unique_pf_events':pf.height,'parts':len(parts),'ranges':RANGES,
        'split_policy':{'boundary_year':2017,'development':'upper < 2017','temporal_test':'lower >= 2017','overlap':'split_uncertain; retained, excluded from analysis','validation':'subject_id hash seed 42 modulo 5 == 0','bounds':'anchor_year_group endpoints + ICU shifted year - anchor_year; not exact dates'},
        'pf_policy':'backward <=2h; valid components only; both component charttimes retained; storetime unverified; specimen unverified',
        'label_policy':'first recorded procedureevents 225792 start after cutoff and <=12h; before death/discharge; complete negatives only; event/competing ties masked; earlier uncertain legacy ventilation conservatively masked; sensitivity unvalidated',
        'death_policy':'admissions.deathtime retained as patient-shifted clinical time; no fabricated death times or true dates; mortality with missing death time masked',
        'blockers':BLOCKERS,'sources':source_manifest,
        'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    json_write(out/'build_manifest.json',report)
    print(json.dumps({k:report[k] for k in ['output_dir','stays','samples','label_counts','empty_history','unique_pf_events']},indent=2),flush=True)


if __name__=='__main__':
    main()
