"""Derived P/F construction with component provenance and two sourcing tiers.

Tier A (``same_specimen_bg``) pairs a confirmed-arterial po2 with the FiO2 recorded
in the same blood-gas specimen (itemid 50816, joined on
``subject_id``/``hadm_id``/``specimen_id``).  This is the strongest available
evidence: one specimen id, one draw, no pairing ambiguity.

Tier B (``chart_backward_4h``) falls back to the chart FiO2 (itemid 223835) at or
before the po2, within 4 hours, joined on ``stay_id``.  Both the tier and the
4-hour tolerance follow MIT-LCP ``mimic-iv/concepts/measurement/bg.sql``; the
``stay_id`` join is deliberately tighter than the published ``subject_id`` join,
which can carry a value across ICU stays.

Only Tier B is affected by the FiO2 unit policy, because the 50816 values carry a
recorded unit and are additionally screened by magnitude.  That is expected and is
reported as such rather than hidden.

Determinism (recorded, not incidental)
    Tier A: sort by ``po2_time, po2_storetime, po2_raw_row, fio2_time,
    fio2_storetime, fio2_raw_row`` and keep the first row per po2 event.  The fio2
    key columns form a total order because ``raw_row`` is a unique absolute CSV row
    index, so the choice is reproducible.
    Tier B: polars ``join_asof`` backward on time over a candidate frame sorted by
    ``(sample_id, stay_id, fio2_time, fio2_event_id)``.  The ``fio2_event_id``
    tie-break is *not* row-number ordering (``labs:raw:10`` sorts before
    ``labs:raw:9``); it exists only to make exact timestamp ties reproducible, and
    it is never a clinical priority.  Changing that ordering would silently change
    P/F values, so it is pinned by a test.

``availability_time`` is the maximum storetime across po2, FiO2 and specimen
classification, so a derived row is published only when every input was recorded
by the cutoff.
"""
from __future__ import annotations

import polars as pl

FIO2_CHART = 223835
FIO2_BG = 50816
SAME_SPECIMEN_BG = 'same_specimen_bg'
CHART_BACKWARD_4H = 'chart_backward_4h'
TIERS = (SAME_SPECIMEN_BG, CHART_BACKWARD_4H)
CHART_TOLERANCE_HOURS = 4
CHART_TOLERANCE_SECONDS = float(CHART_TOLERANCE_HOURS) * 3600.
# Both components are drawn from the cutoff window, so |gap| <= 24h is implied by
# the window itself rather than chosen.
SAME_SPECIMEN_MAX_GAP_HOURS = 24.
PF_RANGE = (1., 1500.)
DERIVED_QUALITY = {SAME_SPECIMEN_BG: 'arterial_same_specimen_po2_fio2_not_ards',
                   CHART_BACKWARD_4H: 'arterial_backward_4h_chart_fio2_not_ards'}
DERIVED_NORMALIZATION = {SAME_SPECIMEN_BG: 'po2/fio2_same_specimen_bg',
                         CHART_BACKWARD_4H: 'po2/fio2_backward_4h'}
DERIVED_SOURCE = 'derived_po2_fio2'
SPECIMEN_KEY = ['sample_id', 'subject_id', 'hadm_id', 'specimen_id']
# Unit metadata belongs to observed rows; a derived row carries none of it.  The
# dtypes are explicit because these columns are concatenated with the observed rows:
# a blanket String null would widen the published ``itemid`` and ``raw_row`` to
# String for every row in the frame, which the audit's item checks correctly reject.
DERIVED_ABSENT = {'itemid': pl.Int64, 'raw_row': pl.UInt32, 'valueuom': pl.String,
                  'unit_quality': pl.String, 'unit_transform': pl.String,
                  'unit_rejection_reason': pl.String, 'expected_raw_unit': pl.String}
FIO2_PAYLOAD = ['fio2_event_id', 'fio2_time', 'fio2_storetime', 'fio2', 'fio2_raw',
                'fio2_raw_row', 'fio2_itemid', 'fio2_normalization']


def _po2_side(events: pl.DataFrame) -> pl.DataFrame:
    """Confirmed-arterial po2 components whose *specimen classification* is available.

    ``available()`` only bounds the row's own storetime.  A derived row's
    ``availability_time`` is the maximum across po2, FiO2 and specimen
    classification, so the specimen clock must be bounded by the same cutoff here
    or the derived row would publish a future availability time.  ``cutoff`` is the
    per-row column, as in ``build_landmark_v3.pf_at_cutoff``.
    """
    c = pl.col
    return events.filter(
        (c('name') == 'po2') & c('valid_mask')
        & (c('specimen_status') == 'confirmed_arterial_recorded_type')
        & c('specimen_id').is_not_null()
        & (c('specimen_storetime') <= c('cutoff')) & (c('specimen_charttime') <= c('cutoff'))
    ).select('sample_id', 'subject_id', 'hadm_id', 'stay_id', 'specimen_id', 'specimen_type',
             'specimen_status', 'specimen_storetime', 'specimen_charttime',
             c('event_id').alias('po2_event_id'), c('charttime').alias('po2_time'),
             c('storetime').alias('po2_storetime'), c('value').alias('po2'),
             c('raw_value').alias('po2_raw'), c('raw_row').alias('po2_raw_row'),
             c('itemid').alias('po2_itemid'))


def _bg_side(events: pl.DataFrame) -> pl.DataFrame:
    c = pl.col
    return events.filter((c('itemid') == FIO2_BG) & c('valid_mask')).select(
        'sample_id', 'subject_id', 'hadm_id', 'specimen_id',
        c('event_id').alias('fio2_event_id'), c('charttime').alias('fio2_time'),
        c('storetime').alias('fio2_storetime'), c('value').alias('fio2'),
        c('raw_value').alias('fio2_raw'), c('raw_row').alias('fio2_raw_row'),
        c('itemid').alias('fio2_itemid'), c('normalization').alias('fio2_normalization'))


def _chart_side(events: pl.DataFrame) -> pl.DataFrame:
    c = pl.col
    return events.filter((c('itemid') == FIO2_CHART) & c('valid_mask')).select(
        'sample_id', 'stay_id',
        c('event_id').alias('fio2_event_id'), c('charttime').alias('fio2_time'),
        c('storetime').alias('fio2_storetime'), c('value').alias('fio2'),
        c('raw_value').alias('fio2_raw'), c('raw_row').alias('fio2_raw_row'),
        c('itemid').alias('fio2_itemid'), c('normalization').alias('fio2_normalization'))


def _attach_chart_candidates(po2: pl.DataFrame, cand: pl.DataFrame) -> pl.DataFrame:
    """Attach the backward-4h chart FiO2 candidate and its window candidate count.

    Candidate ranks are assigned over the sorted candidate frame per (sample, stay),
    so a time window is a contiguous rank range and the count is a rank difference:
    candidates in ``(po2_time - tolerance, po2_time]`` are exactly the ranks in
    ``(lo_rank, hi_rank]``, with ``lo_rank`` taken at ``po2_time - tolerance - 1us``
    so that a candidate landing exactly on the boundary is counted (the window is
    inclusive on both ends, matching ``join_asof`` with a tolerance).  This
    reproduces the backward join, including exact timestamp ties, without a second
    asof join.
    """
    c = pl.col
    ranked = (cand.sort(['sample_id', 'stay_id', 'fio2_time', 'fio2_event_id'])
              .with_columns(pl.int_range(pl.len(), dtype=pl.Int64)
                            .over('sample_id', 'stay_id').alias('cand_rank')))
    key = ['sample_id', 'stay_id', 'po2_time', 'po2_event_id']
    hi = (po2.sort(['sample_id', 'stay_id', 'po2_time'])
          .join_asof(ranked, left_on='po2_time', right_on='fio2_time',
                     by=['sample_id', 'stay_id'], strategy='backward',
                     check_sortedness=False)
          .rename({'cand_rank': 'hi_rank'}))
    bound = (po2.select('sample_id', 'stay_id', 'po2_event_id', 'po2_time')
             .with_columns((c('po2_time') - (pl.duration(hours=CHART_TOLERANCE_HOURS)
                                             + pl.duration(microseconds=1))).alias('bound'))
             .sort(['sample_id', 'stay_id', 'bound']))
    lo = (bound.join_asof(ranked.select('sample_id', 'stay_id', 'fio2_time', 'cand_rank'),
                          left_on='bound', right_on='fio2_time',
                          by=['sample_id', 'stay_id'], strategy='backward',
                          check_sortedness=False)
          .select('sample_id', 'stay_id', 'po2_time', 'po2_event_id',
                  c('cand_rank').alias('lo_rank')))
    out = hi.join(lo, on=key, how='left', validate='1:1')
    return out.with_columns(
        pl.when(c('hi_rank').is_null()).then(pl.lit(0, dtype=pl.Int64))
        .otherwise(c('hi_rank') - c('lo_rank').fill_null(-1)).alias('chart_candidate_count')
    ).drop('hi_rank', 'lo_rank')


def build_pf(events: pl.DataFrame, tiers=TIERS) -> pl.DataFrame:
    """Derived P/F rows for a frame already restricted to the cutoff window.

    ``events`` must carry a per-row ``cutoff`` column and must already be filtered
    so that every storetime and charttime is at or before that cutoff (see
    ``build_landmark_v3.available``).  Selecting a subset of ``tiers`` produces the
    sensitivity arms.  The returned frame does not carry ``cutoff``; the caller
    joins it back as it does for observed rows.
    """
    c = pl.col
    po2 = _po2_side(events)
    bg = _bg_side(events)
    chart = _chart_side(events)
    if bg.height:
        counts = bg.group_by(SPECIMEN_KEY).agg(pl.len().cast(pl.UInt32).alias('bg_candidate_count'))
        po2 = po2.join(counts, on=SPECIMEN_KEY, how='left', validate='m:1')
    else:
        po2 = po2.with_columns(pl.lit(0, dtype=pl.UInt32).alias('bg_candidate_count'))
    po2 = po2.with_columns(c('bg_candidate_count').fill_null(0))
    if chart.height:
        po2 = _attach_chart_candidates(po2, chart)
    else:
        po2 = po2.with_columns([pl.lit(0, dtype=pl.Int64).alias('chart_candidate_count')]
                               + [pl.lit(None, dtype=d).alias(k) for k, d in
                                  [('fio2_event_id', pl.String), ('fio2_time', pl.Datetime('us')),
                                   ('fio2_storetime', pl.Datetime('us')), ('fio2', pl.Float64),
                                   ('fio2_raw', pl.Float64), ('fio2_raw_row', pl.UInt32),
                                   ('fio2_itemid', pl.Int64), ('fio2_normalization', pl.String)]])
    frames = []
    if SAME_SPECIMEN_BG in tiers and bg.height:
        ta = (po2.filter(c('bg_candidate_count') >= 1).drop(FIO2_PAYLOAD)
              .join(bg, on=SPECIMEN_KEY, how='inner', validate='m:m')
              .sort(['sample_id', 'po2_event_id', 'po2_time', 'po2_storetime', 'po2_raw_row',
                     'fio2_time', 'fio2_storetime', 'fio2_raw_row'])
              .unique(['sample_id', 'po2_event_id'], keep='first')
              .with_columns(pl.lit(SAME_SPECIMEN_BG).alias('component_tier')))
        frames.append(ta)
    if CHART_BACKWARD_4H in tiers and chart.height:
        tb = (po2.filter((c('bg_candidate_count') == 0) & (c('chart_candidate_count') >= 1))
              .with_columns((c('po2_time') - c('fio2_time')).dt.total_seconds().alias('_gap_s'))
              .filter((c('_gap_s') >= 0) & (c('_gap_s') <= CHART_TOLERANCE_SECONDS))
              .drop('_gap_s')
              .with_columns(pl.lit(CHART_BACKWARD_4H).alias('component_tier')))
        frames.append(tb)
    if frames:
        pf = pl.concat(frames, how='diagonal_relaxed')
    else:
        pf = po2.head(0).with_columns(
            pl.lit(None, dtype=pl.String).alias('component_tier'))
    pf = pf.with_columns(
        (c('po2') / c('fio2')).alias('normalized_value'),
        ((c('po2_time') - c('fio2_time')).dt.total_seconds() / 3600.).alias('component_gap_h'),
        c('po2_time').alias('charttime'),
        pl.max_horizontal('po2_storetime', 'fio2_storetime', 'specimen_storetime')
          .alias('availability_time'),
        (pl.lit('pf:') + c('po2_event_id') + pl.lit(':') + c('fio2_event_id')).alias('event_id'),
        c('specimen_status').alias('po2_specimen_status'),
    ).with_columns(
        c('availability_time').alias('storetime'),
        c('normalized_value').is_between(*PF_RANGE).alias('valid_mask'),
    ).with_columns(
        pl.when(c('valid_mask')).then(c('normalized_value')).otherwise(None).alias('value'),
        c('component_tier').replace_strict(DERIVED_QUALITY, return_dtype=pl.String).alias('quality_flag'),
        c('component_tier').replace_strict(DERIVED_NORMALIZATION, return_dtype=pl.String).alias('normalization'),
        pl.lit('pf_ratio').alias('name'), pl.lit('pf_ratio').alias('raw_name'),
        pl.lit(DERIVED_SOURCE).alias('source'), pl.lit('mmHg').alias('unit'),
        pl.lit(PF_RANGE[0]).alias('range_low'), pl.lit(PF_RANGE[1]).alias('range_high'),
        pl.lit(None, dtype=pl.Float64).alias('raw_value'),
        pl.lit(None, dtype=pl.String).alias('raw_text'),
        pl.lit(False).alias('observed_mask'), pl.lit(True).alias('derived_mask'),
        pl.lit(False).alias('imputed_mask'),
        pl.lit('component_and_specimen_storetime_proxy').alias('availability_status'),
        pl.lit('mapping_inferred_not_recorded').alias('unit_provenance'),
    )
    return pf.with_columns([pl.lit(None, dtype=d).alias(k) for k, d in DERIVED_ABSENT.items()])