"""Fresh raw-provenance, storetime-proxy-bounded evidence; v2 is read-only."""
import argparse,json
from pathlib import Path
import polars as pl
from extract_mimic import VITAL_ID2NAME,LAB_ID2NAME
from build_landmark_dataset import normalize_events,backward_pf,FEATURES,json_write
B=Path('/root/autodl-tmp/mimic_processed')
R=Path('/root/autodl-tmp/mimic_data/mimic-iv-3.1')

def available(e,cutoff):
    return e.filter(pl.col('storetime').is_not_null()&(pl.col('storetime')<=cutoff)&(pl.col('charttime')<=cutoff))

def prepare(d,source):
    d=d.with_columns(pl.col('value').alias('raw_text')).drop('value')
    d=normalize_events(d.with_columns(pl.lit(source).alias('source')))
    return d.with_columns(pl.col('storetime').alias('availability_time'),
        pl.lit('storetime_proxy_not_clinician_visibility').alias('availability_status'),
        pl.lit('raw_recorded_valueuom_plus_item_mapping').alias('unit_provenance'))

def pf_at_cutoff(e,cutoff):
    # Specimen classification must itself have been recorded by cutoff.
    arterial=(pl.col('name')!='po2')|((pl.col('specimen_type')=='ART.')&
        pl.col('specimen_storetime').is_not_null()&(pl.col('specimen_storetime')<=cutoff)&
        (pl.col('specimen_charttime')<=cutoff))
    p=backward_pf(available(e,cutoff).filter(arterial))
    refs=e.select('event_id','storetime','specimen_type','specimen_storetime','specimen_charttime','specimen_id')
    p=p.join(refs.rename({'event_id':'po2_event_id','storetime':'po2_storetime'}),on='po2_event_id',how='left')
    p=p.join(e.select(pl.col('event_id').alias('fio2_event_id'),pl.col('storetime').alias('fio2_storetime')),on='fio2_event_id',how='left')
    return p.with_columns(pl.max_horizontal('po2_storetime','fio2_storetime','specimen_storetime').alias('storetime'),
        pl.max_horizontal('po2_storetime','fio2_storetime','specimen_storetime').alias('availability_time'),
        pl.lit('component_and_specimen_storetime_proxy').alias('availability_status'),
        pl.lit('arterial_specimen_backward_pf_not_ards').alias('quality_flag'))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output-dir',type=Path,required=True);a=ap.parse_args();o=a.output_dir;o.mkdir(exist_ok=False);(o/'event_parts').mkdir()
    parent=B/'landmark_v2_20260917_01'
    s=pl.read_parquet(parent/'landmark_samples.parquet')
    meta=s.unique('stay_id').select('subject_id','hadm_id','stay_id','intime','outtime')
    for source,rel,mapping in [('vitals','icu/chartevents.csv',VITAL_ID2NAME),('labs','hosp/labevents.csv',LAB_ID2NAME)]:
        mapping={k:v for k,v in mapping.items() if v in FEATURES+['temp_c','temp_f']}
        ids=list(mapping)+( [52033] if source=='labs' else [])
        d=pl.scan_csv(R/rel,infer_schema=False).with_row_index('raw_row').filter(pl.col('itemid').cast(pl.Int64,strict=False).is_in(ids))
        keys=['subject_id','hadm_id']+(['stay_id'] if source=='vitals' else [])
        d=d.with_columns([pl.col(k).cast(pl.Int64,strict=False) for k in keys]+[pl.col('itemid').cast(pl.Int64),pl.col('valuenum').cast(pl.Float64,strict=False),pl.col('charttime').str.to_datetime(strict=False),pl.col('storetime').str.to_datetime(strict=False)])
        window=(pl.col('charttime')>=pl.col('intime'))&(pl.col('charttime')<=pl.col('outtime'))&(pl.col('charttime')<=pl.col('intime')+pl.duration(hours=24))
        d=d.join(meta.lazy(),on=keys,how='inner').filter(window | (pl.col('itemid')==52033))
        d.collect(engine='streaming').write_parquet(o/f'raw_{source}_provenance.parquet',compression='zstd')
        print('Extracted',source,flush=True)
    v=pl.read_parquet(o/'raw_vitals_provenance.parquet');l=pl.read_parquet(o/'raw_labs_provenance.parquet')
    types=l.filter(pl.col('itemid')==52033).group_by('subject_id','hadm_id','specimen_id').agg(
        pl.col('value').drop_nulls().unique().sort().str.join('|').alias('specimen_type'),
        pl.col('storetime').max().alias('specimen_storetime'),pl.col('charttime').max().alias('specimen_charttime'),
        pl.col('storetime').is_null().any().alias('specimen_missing_store'))
    types=types.with_columns(pl.when(~pl.col('specimen_missing_store')).then(pl.col('specimen_storetime')).otherwise(None).alias('specimen_storetime'))
    l=l.filter(pl.col('itemid')!=52033).join(types,on=['subject_id','hadm_id','specimen_id'],how='left')
    frames=[]
    for name,d,mapping in [('vitals',v,VITAL_ID2NAME),('labs',l,LAB_ID2NAME)]:
        d=d.with_columns(pl.col('itemid').replace_strict(mapping).alias('name'),(pl.lit(name+':raw:')+pl.col('raw_row').cast(pl.String)).alias('event_id'))
        # Evidence contains provenance only, never observation-end or patient outcomes.
        keep=['stay_id','charttime','storetime','itemid','valuenum','value','valueuom','name','event_id','raw_row']
        keep += [k for k in ['labevent_id','specimen_id','specimen_type','specimen_storetime','specimen_charttime','warning','flag','comments'] if k in d.columns]
        frames.append(prepare(d.select(keep),name))
    events=pl.concat(frames,how='diagonal_relaxed')
    events.group_by('source','name','quality_flag','valueuom').len().write_csv(o/'raw_quality_counts.csv')
    events.filter(pl.col('name')=='po2').group_by('specimen_type').len().write_csv(o/'po2_specimen_counts.csv')
    counts=[];pfcounts=0;excluded=[]
    for n,h in enumerate([6,12,24]):
        sh=s.filter(pl.col('landmark_hours')==h)
        base=events.join(sh.select('stay_id','sample_id','cutoff'),on='stay_id').filter((pl.col('charttime')<=pl.col('cutoff'))&(pl.col('charttime')>=pl.col('cutoff')-pl.duration(hours=24)))
        before=base.height
        missing=base.filter(pl.col('storetime').is_null()).height
        base=available(base,pl.col('cutoff'))
        excluded.append({'landmark_hours':h,'charttime_rows':before,'missing_storetime':missing,'unavailable_rows':before-base.height,'available_rows':base.height,'po2_by_specimen':base.filter(pl.col('name')=='po2').group_by('specimen_type').len().to_dicts()})
        # All stays share relative landmark, so specimen comparisons use row cutoff.
        pf=pf_at_cutoff(base,pl.col('cutoff'))
        pf=pf.join(sh.select('stay_id','sample_id','cutoff'),on='stay_id');pfcounts+=pf.height
        e=pl.concat([base,pf],how='diagonal_relaxed').with_columns(((pl.col('cutoff')-pl.col('charttime')).dt.total_seconds()/3600).alias('time_since_cutoff_h'))
        e.write_parquet(o/'event_parts'/f'part-{n:05d}.parquet',compression='zstd')
        counts.append(e.group_by('sample_id').agg(pl.len().alias('observation_count'),pl.col('valid_mask').sum().alias('valid_observation_count'),(pl.col('valid_mask')&pl.col('name').is_in(['spo2','fio2','po2','pco2','ph','resp_rate','pf_ratio'])).sum().alias('valid_respiratory_count')))
        print('Landmark',h,'events',e.height,'PF',pf.height,flush=True)
    s=s.drop('observation_count','valid_observation_count','valid_respiratory_count','evidence_eligible_mask','evidence_status','analysis_mask').join(pl.concat(counts),on='sample_id',how='left').with_columns(pl.col('observation_count','valid_observation_count','valid_respiratory_count').fill_null(0))
    s=s.with_columns((pl.col('valid_respiratory_count')>0).alias('evidence_eligible_mask'),pl.when(pl.col('observation_count')==0).then(pl.lit('empty_history')).when(pl.col('valid_respiratory_count')==0).then(pl.lit('no_valid_respiratory_evidence')).otherwise(pl.lit('evidence_present')).alias('evidence_status'))
    s=s.with_columns((pl.col('target_mask')&pl.col('evidence_eligible_mask')&(pl.col('split')!='split_uncertain')).alias('analysis_mask'))
    s.write_parquet(o/'landmark_samples.parquet');pl.scan_parquet(o/'event_parts/*.parquet').sink_parquet(o/'landmark_events.parquet',compression='zstd')
    json_write(o/'availability_exclusions.json',excluded)
    json_write(o/'build_manifest.json',{'version':'v3','status':'pending_audit_not_frozen','parent':str(parent),'samples':s.height,'landmark_pf_rows':pfcounts,'policy':'both charttime/storetime <= cutoff; arterial PF requires ART. and specimen chart/storetime <= cutoff; source conflict specimens excluded; labels inherited unchanged; no clinical visibility or validated sensitivity claim'})
if __name__=='__main__':main()
