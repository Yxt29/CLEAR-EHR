"""v4 raw provenance extraction: full labevents rescan adding same-specimen blood-gas FiO2.

The vitals extract is *reused from v3 by absolute path and hash*, not re-scanned:
rescanning 42 GB of chartevents would not change a single retained row, and the
reuse is recorded in the manifest so it stays visible instead of implicit.

The labs table must be rescanned in full because 50816 requires a complete scan of
the 17 GB labevents.csv; an "incremental" second file would break the audit's
source-name inference (``Path(...).name.split('_')[1]``), the per-source
reconciliation, and the whole-file equality assertion in the extraction audit.

``raw_overlap_reconciliation`` is mandatory and aborts the extraction if the v3
item subset is not reproduced row-for-row and column-for-column. It is the only
guarantee that the rescan did not disturb the existing trust chain.
"""
import argparse
import hashlib
import json
from pathlib import Path
import polars as pl

from extract_mimic import VITAL_ID2NAME, LAB_ID2NAME, LAB_CONTEXT_ITEMIDS
from build_landmark_dataset import json_write

B = Path('/root/autodl-tmp/mimic_processed')
R = Path('/root/autodl-tmp/mimic_data/mimic-iv-3.1')
V3_RAW_DIR = B / 'landmark_v3_20260917_01'
V2_PARENT = B / 'landmark_v2_20260917_01'


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def extract(source, rel, ids, meta, out_path):
    """Identical extraction semantics to build_landmark_v3.py:42-47.

    ``with_row_index`` runs before the itemid filter, so ``raw_row`` is a stable
    absolute CSV row index independent of the selected item list. Only 52033 is
    exempt from the ICU window (it is retained across the whole admission so that
    a specimen drawn before ICU admission can still be classified).
    """
    keys = ['subject_id', 'hadm_id'] + (['stay_id'] if source == 'vitals' else [])
    d = (pl.scan_csv(R / rel, infer_schema=False)
         .with_row_index('raw_row')
         .filter(pl.col('itemid').cast(pl.Int64, strict=False).is_in(ids)))
    d = d.with_columns([pl.col(k).cast(pl.Int64, strict=False) for k in keys]
                       + [pl.col('itemid').cast(pl.Int64),
                          pl.col('valuenum').cast(pl.Float64, strict=False),
                          pl.col('charttime').str.to_datetime(strict=False),
                          pl.col('storetime').str.to_datetime(strict=False)])
    window = ((pl.col('charttime') >= pl.col('intime'))
              & (pl.col('charttime') <= pl.col('outtime'))
              & (pl.col('charttime') <= pl.col('intime') + pl.duration(hours=24)))
    d = d.join(meta.lazy(), on=keys, how='inner').filter(window | (pl.col('itemid') == 52033))
    d.collect(engine='streaming').write_parquet(out_path, compression='zstd')


def reconcile_labs(v3_path, v4_path):
    """v3 labs rows must survive the rescan bit-for-bit on the v3 item set."""
    a = pl.read_parquet(v3_path).sort('raw_row')
    b = pl.read_parquet(v4_path)
    v3_ids = sorted(set(a['itemid'].to_list()))
    v4_ids = sorted(set(b['itemid'].to_list()))
    subset = b.filter(pl.col('itemid').is_in(v3_ids)).sort('raw_row')
    report = {'v3_itemids': v3_ids, 'v4_itemids': v4_ids,
              'added_itemids': sorted(set(v4_ids) - set(v3_ids)),
              'v3_rows': a.height, 'v4_rows': b.height, 'v3_subset_rows_in_v4': subset.height,
              'schema_equal': a.schema == subset.schema}
    if not report['schema_equal']:
        report['passed'] = False
        return report
    report['columns_equal'] = {c: bool(a[c].equals(subset[c])) for c in a.columns}
    report['raw_row_duplicates'] = int(subset['raw_row'].is_duplicated().sum() + a['raw_row'].is_duplicated().sum())
    report['passed'] = bool(a.height == subset.height and all(report['columns_equal'].values())
                            and report['raw_row_duplicates'] == 0)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output-dir', type=Path, required=True)
    ap.add_argument('--reuse-vitals-from', type=Path, default=V3_RAW_DIR)
    ap.add_argument('--parent', type=Path, default=V2_PARENT)
    a = ap.parse_args()
    o = a.output_dir
    o.mkdir(exist_ok=False)
    s = pl.read_parquet(a.parent / 'landmark_samples.parquet')
    meta = s.unique('stay_id').select('subject_id', 'hadm_id', 'stay_id', 'intime', 'outtime')
    labs_ids = list(LAB_ID2NAME) + list(LAB_CONTEXT_ITEMIDS)
    labs_path = o / 'raw_labs_provenance.parquet'
    print('Rescanning labevents.csv for', len(labs_ids), 'items', flush=True)
    extract('labs', 'hosp/labevents.csv', labs_ids, meta, labs_path)
    print('Labs extracted', flush=True)
    vitals_path = Path(a.reuse_vitals_from) / 'raw_vitals_provenance.parquet'
    reconciliation = reconcile_labs(a.reuse_vitals_from / 'raw_labs_provenance.parquet', labs_path)
    if not reconciliation['passed']:
        raise SystemExit('raw_overlap_reconciliation failed: ' + json.dumps(reconciliation))
    print('raw_overlap_reconciliation passed: v3 labs subset reproduced exactly', flush=True)
    reuse = pl.scan_parquet(vitals_path)
    sources = [
        {'path': str(vitals_path), 'reused_from': str(a.reuse_vitals_from),
         'rows': reuse.select(pl.len()).collect().item(),
         'schema': {k: str(v) for k, v in reuse.collect_schema().items()},
         'sha256': sha256(vitals_path),
         'coverage': 'Extracted by the v3 lineage from icu/chartevents.csv and reused '
                     'by absolute path and hash; not rescanned in v4.'},
    ]
    labs = pl.scan_parquet(labs_path)
    sources.append(
        {'path': str(labs_path), 'reused_from': None,
         'rows': labs.select(pl.len()).collect().item(),
         'schema': {k: str(v) for k, v in labs.collect_schema().items()},
         'sha256': sha256(labs_path),
         'coverage': 'Full rescans of hosp/labevents.csv under build_landmark_v3.py extraction '
                     'semantics; v3 item subset proven identical by raw_overlap_reconciliation.'})
    json_write(o / 'raw_source_manifest.json',
               {'status': 'built_pending_build', 'parent': str(a.parent),
                'lab_evidence_itemids': sorted(LAB_ID2NAME), 'lab_context_itemids': sorted(LAB_CONTEXT_ITEMIDS),
                'raw_overlap_reconciliation': reconciliation, 'sources': sources})
    print(json.dumps({'labs_rows': sources[1]['rows'], 'vitals_rows': sources[0]['rows'],
                      'added_itemids': reconciliation['added_itemids'],
                      'reconciliation_passed': reconciliation['passed']}), flush=True)


if __name__ == '__main__':
    main()