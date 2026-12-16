"""Versioned unit policy for the pulmonary evidence pipeline.

Two policies are versioned and reported side by side.  Neither guesses a unit
from a numeric value for arbitrary items; the only relaxation is an *item-level*
rule with a published source, and it is reported against the fail-closed arm.

V1 (``unit_policy_v1_recorded_unit_fail_closed``) is the historical policy.  It
is implemented by delegating to :func:`landmark_v3_hardening.validate_units` so
the strict sensitivity arm is bit-for-bit the behaviour already audited.

V2 (``unit_policy_v2_item_magnitude_fio2``) applies published item-level bands to
the two FiO2 items only.  Source: MIT-LCP ``mimic-code`` release, file
``mimic-iv/concepts/measurement/bg.sql`` (blood-gas pivot, FiO2 handling), which
is the same rule set consumed by ``score/sofa.sql``.

    item 223835 (chartevents, Inspired O2 Fraction)
        0.2 < v <= 1    -> FiO2 fraction
        1   < v <  20   -> rejected: known misplaced O2-flow recording
        20 <= v <= 100  -> FiO2 percent
        otherwise       -> rejected

    item 50816 (labevents, blood-gas same-specimen FiO2)
        20 < v <= 100   -> FiO2 percent
        0.2 < v <= 1.0  -> FiO2 fraction
        otherwise       -> rejected

CRITICAL TRANSCRIPTION NOTE
    The published SQL multiplies the ``0.2 < v <= 1`` band by 100 because that
    pipeline stores FiO2 as a percentage.  *This* pipeline stores FiO2 as a
    fraction, so that band is an **identity** transform here.  Copying ``* 100``
    would emit 20-100, which ``RANGES['fio2'] = (.21, 1.)`` then rejects: the
    rule would be inert and P/F would stay at zero.

BOUNDARY NOTE
    The item band decides acceptance; ``RANGES['fio2']`` still decides
    physiological plausibility.  The only rows where the two disagree are
    ``223835`` values of exactly 20, which the published band accepts as 20% and
    the frozen range screen rejects (0.2 is below the 0.21 floor).  That residue
    is recorded, not worked around; ``normalize_events`` is frozen.
"""
import polars as pl

import landmark_v3_hardening
from landmark_v3_hardening import validate_units

POLICY_V1 = 'unit_policy_v1_recorded_unit_fail_closed'
POLICY_V2 = 'unit_policy_v2_item_magnitude_fio2'
POLICIES = (POLICY_V1, POLICY_V2)

FIO2_CHART = 223835
FIO2_BG = 50816
BAND_ITEMS = (FIO2_CHART, FIO2_BG)

# Recorded-unit map: single source, with the one 50816 addition documented above.
EXPECTED = dict(landmark_v3_hardening.EXPECTED)
EXPECTED[FIO2_BG] = '%'

QUALITY_RECORDED = 'recorded_unit_match'
QUALITY_BAND_CHART = 'item_magnitude_fio2_band'
QUALITY_BAND_BG = 'item_magnitude_bg_fio2_band'
VALID_UNIT_QUALITIES = (QUALITY_RECORDED, QUALITY_BAND_CHART, QUALITY_BAND_BG)

REJECT_MISSING = 'missing_raw_unit'
REJECT_DISAGREE = 'raw_unit_or_scale_disagreement'
REJECT_O2FLOW = 'fio2_o2_flow_suspected'
REJECT_BAND = 'fio2_out_of_published_band'
REJECTED_UNIT_QUALITIES = (REJECT_MISSING, REJECT_DISAGREE, REJECT_O2FLOW, REJECT_BAND)
# ``unit_rejection_reason`` mirrors the rejecting ``unit_quality`` value verbatim.
# The column exists so downstream consumers can filter rejections without having
# to know the accepted vocabulary; it is intentionally redundant.
UNIT_QUALITIES = VALID_UNIT_QUALITIES + REJECTED_UNIT_QUALITIES

T_IDENTITY = 'identity'
T_PERCENT = 'percent_to_fraction'
T_FRACTION_IDENTITY = 'fraction_identity'
T_FAHRENHEIT = 'fahrenheit_to_celsius'
T_CELSIUS_IDENTITY = 'celsius_identity'
T_BAND_FRAC_CHART = 'fraction_identity_item_band'
T_BAND_PCT_CHART = 'percent_to_fraction_item_band'
T_BAND_PCT_BG = 'percent_to_fraction_bg_item_band'
T_BAND_FRAC_BG = 'fraction_identity_bg_item_band'
T_REJECTED = 'rejected_no_transform'
UNIT_TRANSFORMS = (T_IDENTITY, T_PERCENT, T_FRACTION_IDENTITY, T_FAHRENHEIT,
                   T_CELSIUS_IDENTITY, T_BAND_FRAC_CHART, T_BAND_PCT_CHART,
                   T_BAND_PCT_BG, T_BAND_FRAC_BG, T_REJECTED)

PROV_RECORDED = 'raw_recorded_valueuom_plus_item_mapping'
PROV_BAND_CHART = 'item_level_published_rule_no_recorded_unit'
PROV_BAND_BG = 'item_level_published_rule_recorded_unit_scale_unresolved'
UNIT_PROVENANCE = (PROV_RECORDED, PROV_BAND_CHART, PROV_BAND_BG)


def _from_normalization():
    """Existing per-row transform, re-labelled into the ``unit_transform`` vocabulary."""
    n = pl.col('normalization')
    return (pl.when(n == 'percent_to_fraction_by_value').then(pl.lit(T_PERCENT))
            .when(n == 'fraction_identity_by_value').then(pl.lit(T_FRACTION_IDENTITY))
            .otherwise(n))


def _v2_terms():
    c = pl.col
    iid, raw = c('itemid'), c('raw_value')
    missing = c('valueuom').is_null() | (c('valueuom') == '')
    expected = iid.replace_strict(EXPECTED, default=None, return_dtype=pl.String)
    recorded_ok = (c('valueuom') == expected).fill_null(False)
    chart, bg = iid == FIO2_CHART, iid == FIO2_BG
    # Published bands, expressed for a fraction-storing pipeline (see module docstring).
    chart_band_frac = raw.is_between(.2, 1., closed='right')
    chart_band_pct = raw.is_between(20., 100., closed='both')
    bg_band_pct = raw.is_between(20., 100., closed='right')
    bg_band_frac = raw.is_between(.2, 1., closed='right')
    chart_o2flow = raw.is_between(1., 20., closed='none')
    chart_unit_ok = (((c('valueuom') == '%') & raw.is_between(21., 100.))
                     | ((c('valueuom') == 'fraction') & raw.is_between(.21, 1.))).fill_null(False)
    # Band items only: a recorded unit alone cannot resolve percent vs fraction.
    chart_band_accept = chart & missing & (chart_band_frac | chart_band_pct)
    bg_accept = bg & (bg_band_pct | bg_band_frac)
    other_accept = ~(chart | bg) & recorded_ok
    accept = (chart_band_accept | bg_accept | other_accept).fill_null(False)
    uq = (pl.when(chart_band_accept).then(pl.lit(QUALITY_BAND_CHART))
          .when(bg_accept).then(pl.lit(QUALITY_BAND_BG))
          .when(chart & chart_unit_ok).then(pl.lit(QUALITY_RECORDED))
          .when(other_accept).then(pl.lit(QUALITY_RECORDED))
          .when(chart & missing & chart_o2flow).then(pl.lit(REJECT_O2FLOW))
          .when(chart & ~missing).then(pl.lit(REJECT_DISAGREE))
          .when(chart | bg).then(pl.lit(REJECT_BAND))
          .when(missing).then(pl.lit(REJECT_MISSING))
          .otherwise(pl.lit(REJECT_DISAGREE)))
    transform = (pl.when(chart_band_accept)
                 .then(pl.when(chart_band_frac).then(pl.lit(T_BAND_FRAC_CHART)).otherwise(pl.lit(T_BAND_PCT_CHART)))
                 .when(bg_accept)
                 .then(pl.when(bg_band_pct).then(pl.lit(T_BAND_PCT_BG)).otherwise(pl.lit(T_BAND_FRAC_BG)))
                 .when(accept).then(_from_normalization())
                 .otherwise(pl.lit(T_REJECTED)))
    provenance = (pl.when(chart_band_accept).then(pl.lit(PROV_BAND_CHART))
                  .when(bg_accept).then(pl.lit(PROV_BAND_BG))
                  .otherwise(pl.lit(PROV_RECORDED)))
    return expected, accept, uq, transform, provenance


def apply_unit_policy_v1(d):
    """Historical fail-closed policy, delegated so it cannot drift.

    Adds the V2 provenance columns with V1 semantics: no band rule exists, so any
    accepted row is a recorded-unit match.
    """
    out = validate_units(d)
    accepted = pl.col('unit_quality') == QUALITY_RECORDED
    return out.with_columns(
        pl.when(accepted).then(_from_normalization()).otherwise(pl.lit(T_REJECTED)).alias('unit_transform'),
        pl.when(accepted).then(pl.lit(None, dtype=pl.String))
        .otherwise(pl.col('unit_quality')).alias('unit_rejection_reason'))


def apply_unit_policy_v2(d):
    """Published item-level FiO2 bands plus recorded units for every other item."""
    expected, accept, uq, transform, provenance = _v2_terms()
    out = d.with_columns(expected.alias('expected_raw_unit'), uq.alias('unit_quality'),
                         transform.alias('unit_transform'), provenance.alias('unit_provenance'))
    out = out.with_columns(
        pl.when(accept).then(pl.lit(None, dtype=pl.String)).otherwise(uq).alias('unit_rejection_reason'),
        (pl.col('valid_mask').fill_null(False) & accept).alias('valid_mask'))
    return out.with_columns(
        # Boolean masks are computed before values so a rejected row can never keep one.
        pl.when(pl.col('valid_mask')).then(pl.col('normalized_value')).otherwise(None).alias('value'),
        pl.when(accept).then(pl.col('quality_flag')).otherwise(uq).alias('quality_flag'))


def apply_unit_policy(d, policy):
    if policy == POLICY_V1:
        return apply_unit_policy_v1(d)
    if policy == POLICY_V2:
        return apply_unit_policy_v2(d)
    raise ValueError('unknown_unit_policy')