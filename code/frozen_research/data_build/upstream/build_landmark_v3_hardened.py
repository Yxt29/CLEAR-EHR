"""Small-batch hardened rebuild from immutable raw extraction, no CSV rescan."""
import argparse,json,hashlib
from pathlib import Path
import polars as pl
from extract_mimic import VITAL_ID2NAME,LAB_ID2NAME
from build_landmark_dataset import json_write
from build_landmark_v3 import prepare,available,pf_at_cutoff
from landmark_v3_hardening import attach_specimens,validate_units
B=Path('/root/autodl-tmp/mimic_processed')
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output-dir',type=Path,required=True);a=ap.parse_args();o=a.output_dir;o.mkdir(exist_ok=False);(o/'event_parts').mkdir()
 raw=B/'landmark_v3_20260917_01';parent=B/'landmark_v2_20260917_01';s=pl.read_parquet(parent/'landmark_samples.parquet');ids=s['stay_id'].unique().sort().to_list()
 manifests=[]
 for n in ['vitals','labs']:
  p=raw/f'raw_{n}_provenance.parquet';d=pl.scan_parquet(p);schema=d.collect_schema();assert set(['subject_id','hadm_id','stay_id','itemid','charttime','storetime','valueuom','raw_row'])<=set(schema.names())
  manifests.append({'path':str(p),'rows':d.select(pl.len()).collect().item(),'schema':{k:str(v) for k,v in schema.items()},'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'coverage':'Complete readable parquet; extraction printed completion for both tables before build killed. Source selection code retained; no extraction completion manifest or independent raw row-identity certification.'})
 json_write(o/'raw_reuse_manifest.json',manifests)
 counts=[];ex=[];qualities=[];spec=[];pfcount=0
 for bn,start in enumerate(range(0,len(ids),500)):
  batch=ids[start:start+500];frames=[]
  for n,mapping in [('vitals',VITAL_ID2NAME),('labs',LAB_ID2NAME)]:
   d=pl.scan_parquet(raw/f'raw_{n}_provenance.parquet').filter(pl.col('stay_id').is_in(batch)).collect()
   if n=='labs':d=attach_specimens(d)
   d=d.with_columns(pl.col('itemid').replace_strict(mapping).alias('name'),(pl.lit(n+':raw:')+pl.col('raw_row').cast(pl.String)).alias('event_id'))
   keep=['subject_id','hadm_id','stay_id','charttime','storetime','itemid','valuenum','value','valueuom','name','event_id','raw_row']+[k for k in ['labevent_id','specimen_id','specimen_type','specimen_status','type_records','specimen_storetime','specimen_charttime','warning','flag'] if k in d.columns]
   f=validate_units(prepare(d.select(keep),n));frames.append(f)
  ev=pl.concat(frames,how='diagonal_relaxed');qualities.append(ev.group_by('name','unit_quality').len());spec.append(ev.filter(pl.col('name')=='po2').group_by('specimen_status').len())
  for h in [6,12,24]:
   sh=s.filter(pl.col('stay_id').is_in(batch)&(pl.col('landmark_hours')==h));e=ev.join(sh.select('stay_id','sample_id','cutoff'),on='stay_id').filter((pl.col('charttime')<=pl.col('cutoff'))&(pl.col('charttime')>=pl.col('cutoff')-pl.duration(hours=24)))
   before=e.height;e=available(e,pl.col('cutoff'));ex.append({'landmark_hours':h,'charttime_rows':before,'available_rows':e.height})
   # Never promote conflicting/missing/repeated-invalid type information.
   allowed=e.filter((pl.col('name')!='po2')|(pl.col('specimen_status')=='confirmed_arterial_recorded_type'))
   pf=pf_at_cutoff(allowed,pl.col('cutoff'));pfcount+=pf.height
   pf=pf.join(sh.select('stay_id','sample_id','cutoff'),on='stay_id')
   e=pl.concat([e,pf],how='diagonal_relaxed').with_columns(((pl.col('cutoff')-pl.col('charttime')).dt.total_seconds()/3600).alias('time_since_cutoff_h'))
   e.write_parquet(o/'event_parts'/f'part-{bn:04d}-{h:02d}.parquet',compression='zstd')
   counts.append(e.group_by('sample_id').agg(pl.len().alias('observation_count'),pl.col('valid_mask').sum().alias('valid_observation_count'),(pl.col('valid_mask')&pl.col('name').is_in(['spo2','resp_rate','po2','pco2','ph','fio2','pf_ratio'])).sum().alias('valid_respiratory_count')))
  print('batch',bn+1,'of',len(range(0,len(ids),500)),flush=True)
 s=s.drop('observation_count','valid_observation_count','valid_respiratory_count','evidence_eligible_mask','evidence_status','analysis_mask').join(pl.concat(counts),on='sample_id',how='left').with_columns(pl.col('observation_count','valid_observation_count','valid_respiratory_count').fill_null(0))
 s=s.with_columns((pl.col('valid_respiratory_count')>0).alias('evidence_eligible_mask'),pl.when(pl.col('observation_count')==0).then(pl.lit('empty_history')).when(pl.col('valid_respiratory_count')==0).then(pl.lit('no_valid_respiratory_evidence')).otherwise(pl.lit('evidence_present')).alias('evidence_status'))
 s=s.with_columns((pl.col('target_mask')&pl.col('evidence_eligible_mask')&(pl.col('split')!='split_uncertain')).alias('analysis_mask'));s.write_parquet(o/'landmark_samples.parquet')
 pl.scan_parquet(o/'event_parts/*.parquet').sink_parquet(o/'landmark_events.parquet',compression='zstd')
 pl.concat(qualities).group_by('name','unit_quality').agg(pl.col('len').sum()).write_csv(o/'unit_quality_counts.csv');pl.concat(spec).group_by('specimen_status').agg(pl.col('len').sum()).write_csv(o/'specimen_exclusion_counts.csv')
 json_write(o/'availability_exclusions.json',pl.DataFrame(ex).group_by('landmark_hours').sum().to_dicts())
 json_write(o/'build_manifest.json',{'status':'built_pending_audit_not_frozen','parent':str(parent),'samples':s.height,'pf_rows':pfcount,'unit_policy':'Recorded unit required; item 223835 dictionary unitname None does not resolve percent/fraction. Missing units are not conflicts. No magnitude inference accepted as valid.','source_coverage':manifests})
if __name__=='__main__':main()
