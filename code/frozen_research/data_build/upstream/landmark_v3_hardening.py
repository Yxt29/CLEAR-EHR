"""Fail-closed recorded-unit and specimen identity checks."""
import polars as pl
KEYS=['subject_id','hadm_id','specimen_id']
# 50816 carries a recorded '%' in valueuom for every source row. Without this key
# the strict arm rejects it for a missing unit, which would make the same-specimen
# sensitivity analysis report zero P/F for a reason that has nothing to do with
# the unit policy under test.
EXPECTED={220045:'bpm',220179:'mmHg',220180:'mmHg',220181:'mmHg',220050:'mmHg',220051:'mmHg',220052:'mmHg',220210:'insp/min',220277:'%',223761:'°F',223762:'°C',50821:'mm Hg',50818:'mm Hg',50820:'units',50813:'mmol/L',50912:'mg/dL',51301:'K/uL',50811:'g/dL',51222:'g/dL',51265:'K/uL',50816:'%'}

def validate_units(d):
    # Missing FiO2 units are pervasive but not evidence of percent/fraction.
    # Fail closed; do NOT silently infer scale from numeric magnitude.
    d=d.with_columns(pl.col('itemid').replace_strict(EXPECTED,default=None,return_dtype=pl.String).alias('expected_raw_unit'))
    fio=(pl.col('itemid')==223835)
    ok=(pl.col('valueuom')==pl.col('expected_raw_unit'))| (fio & ((pl.col('valueuom')=='%')&pl.col('raw_value').is_between(21,100) | (pl.col('valueuom')=='fraction')&pl.col('raw_value').is_between(.21,1)))
    d=d.with_columns(pl.when(pl.col('valueuom').is_null()|(pl.col('valueuom')=='')).then(pl.lit('missing_raw_unit'))
        .when(ok.fill_null(False)).then(pl.lit('recorded_unit_match'))
        .otherwise(pl.lit('raw_unit_or_scale_disagreement')).alias('unit_quality'))
    return d.with_columns((pl.col('valid_mask')&(pl.col('unit_quality')=='recorded_unit_match')).alias('valid_mask'),
        pl.when(pl.col('unit_quality')=='recorded_unit_match').then(pl.col('value')).otherwise(None).alias('value'),
        pl.when(pl.col('unit_quality')=='recorded_unit_match').then(pl.col('quality_flag')).otherwise(pl.col('unit_quality')).alias('quality_flag'))

def attach_specimens(labs):
    t=labs.filter(pl.col('itemid')==52033)
    t=t.filter(pl.all_horizontal([pl.col(k).is_not_null() for k in KEYS])).group_by(KEYS).agg(
        pl.col('value').drop_nulls().unique().sort().str.join('|').alias('specimen_type'),
        pl.col('value').drop_nulls().n_unique().alias('type_distinct'),pl.len().alias('type_records'),
        (pl.col('value').is_null()|(pl.col('value')=='')).any().alias('type_missing_value'),
        (pl.col('charttime').is_null()|pl.col('storetime').is_null()).any().alias('type_missing_time'),
        pl.col('charttime').max().alias('specimen_charttime'),pl.col('storetime').max().alias('specimen_storetime'))
    d=labs.filter(pl.col('itemid')!=52033).join(t,on=KEYS,how='left',validate='m:1')
    return d.with_columns(pl.when(pl.any_horizontal([pl.col(k).is_null() for k in KEYS])).then(pl.lit('missing_specimen_identity'))
        .when(pl.col('type_records').is_null()).then(pl.lit('unmatched_specimen_identity'))
        .when(pl.col('type_missing_value')).then(pl.lit('missing_type_value'))
        .when(pl.col('type_distinct')!=1).then(pl.lit('conflicting_types'))
        .when(pl.col('type_missing_time')).then(pl.lit('missing_type_time'))
        .when(pl.col('specimen_type')!='ART.').then(pl.lit('nonarterial_type'))
        .otherwise(pl.lit('confirmed_arterial_recorded_type')).alias('specimen_status'))
