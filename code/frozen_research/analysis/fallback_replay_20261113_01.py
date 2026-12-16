#!/usr/bin/env python3
"""Deterministic fallback-template-on-view replay (2026-11-13).

Boundary:
- No model calls, no network, no modification of frozen runs or primary analyses.
- Replays the frozen fallback template on each case's stored acquired view.
- Diagnostic counterfactual only; not a new arm, not a deployable policy,
  and not clinical validation.
- Per-case outputs contain no report text, no evidence values, and no patient IDs.
"""
from __future__ import annotations

import glob
import json
import math
import sys
from collections import Counter
from pathlib import Path

BASE = Path("/root/resp_evidence_agent_20261103_01/08_query_env_20261105_01")
REPO = Path("/root/resp_evidence_agent_20261103_01")
V4 = REPO / "04_pilot/runner_v4_20261105"
OUT = BASE / "runs/fallback_replay_20261113_01"
CASE_DIR = BASE / "query_formal_v1_20261105_02/cases"

sys.path.insert(0, str(BASE))
sys.path.insert(0, str(V4))

from query_env_20261105_02 import QueryEnvironment  # noqa: E402
import systems_v4_20261105 as systems  # noqa: E402
from systems_v4_20261105 import run_template  # noqa: E402
from gates_v4_20261105 import run_gates as gates_14b  # noqa: E402
from gates_v4_20261109_01 import run_gates as gates_guarded  # noqa: E402
from evaluate_query_20261105_02 import evaluate_case as ev14b, query_summary  # noqa: E402
from evaluate_query_20261109_01 import evaluate_case as evguarded  # noqa: E402

REQUIRED = ("resp_rate", "spo2", "fio2", "pf_ratio")

ARMS = [
    (
        "8B",
        BASE / "runs/query_qwen3_8b_crossfamily_full_v1_20261111_01/outputs/*__Q_agent_Q8B.json",
        gates_guarded,
        evguarded,
    ),
    (
        "14B",
        BASE / "runs/query_formal_run_v1_20261105_01/outputs/*__Q_agent.json",
        gates_14b,
        ev14b,
    ),
    (
        "32B",
        BASE / "runs/query_32b_exploratory_run_v2_20261109_01/outputs/*__Q_agent_32B.json",
        gates_guarded,
        evguarded,
    ),
    (
        "DS",
        BASE / "runs/query_deepseek_crossfamily_full_v1_20261111_01/outputs/*__Q_agent_DS8B.json",
        gates_guarded,
        evguarded,
    ),
]


def case_for(key: str) -> dict:
    return json.loads((CASE_DIR / f"{key}.json").read_text())


def full_case_for(case: dict) -> dict:
    env = QueryEnvironment(case)
    env.visible_ids = {r["evidence_id"] for r in env.full_rows}
    fc = env.oracle_case()
    fc["oracle_status"] = env.oracle_status()[0]
    return fc


def replay_env(case: dict, d: dict) -> QueryEnvironment:
    env = QueryEnvironment(case)
    for q in d["query"]["query_log"]:
        env.query(q["variables"], q["start_hours_ago"], q["end_hours_ago"])
    return env


def binom_two_sided(b: int, c: int) -> float:
    """Exact two-sided McNemar p under b ~ Binomial(b+c, 0.5)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def arm_summary(rows: list[dict]) -> dict:
    n = len(rows)
    fb = [r for r in rows if r["actual_fallback"]]
    nfb = [r for r in rows if not r["actual_fallback"]]
    actual_cc = sum(r["actual_cc"] for r in rows)
    always = sum(r["template_cc"] for r in rows)
    tcc_fb = sum(r["template_cc"] for r in fb)
    tcc_nfb = sum(r["template_cc"] for r in nfb)
    failures = n - actual_cc
    reason_counts = Counter(
        r["pre_fallback_error"] if r["pre_fallback_error"] is not None else "none"
        for r in rows
    )
    gate_counts = Counter()
    for r in rows:
        if r["triggered_gates"]:
            for g in r["triggered_gates"]:
                gate_counts[g] += 1
        else:
            gate_counts["none"] += 1
    return {
        "n": n,
        "fallback_n": len(fb),
        "nonfallback_n": len(nfb),
        "source_counts": dict(Counter(r["actual_source"] for r in rows)),
        "actual_cc": actual_cc,
        "actual_failures": failures,
        "actual_cc_by_source": {
            s: sum(r["actual_cc"] for r in rows if r["actual_source"] == s)
            for s in sorted({r["actual_source"] for r in rows})
        },
        "model_source_n": sum(1 for r in rows if r["actual_source"] == "model"),
        "model_source_cc": sum(
            r["actual_cc"] for r in rows if r["actual_source"] == "model"
        ),
        "template_source_n": sum(1 for r in rows if r["actual_source"] == "template"),
        "template_source_cc": sum(
            r["actual_cc"] for r in rows if r["actual_source"] == "template"
        ),
        "template_cc_fallback": tcc_fb,
        "template_cc_nonfallback": tcc_nfb,
        "template_accuracy_fallback": tcc_fb / len(fb) if fb else None,
        "template_accuracy_nonfallback": tcc_nfb / len(nfb) if nfb else None,
        "always_template_cc": always,
        "recoverable_failures": always - actual_cc,
        "recoverable_fraction_of_failures": (
            (always - actual_cc) / failures if failures else None
        ),
        "mean_view_rows": sum(r["view_rows"] for r in rows) / n,
        "mean_view_n_vars": sum(r["view_n_vars"] for r in rows) / n,
        "mean_required_present": sum(r["view_required_present"] for r in rows) / n,
        "mean_required_ge2": sum(r["view_required_ge2"] for r in rows) / n,
        "mean_queries": sum(r["query_n"] for r in rows) / n,
        "mean_invalid_queries": sum(r["n_invalid_queries"] for r in rows) / n,
        "mean_empty_queries": sum(r["n_empty_queries"] for r in rows) / n,
        "mean_new_rows": sum(r["query_new_rows"] for r in rows) / n,
        "parse_fail_n": sum(1 for r in rows if r["parse_ok"] is False),
        "hit_cap_n": sum(1 for r in rows if r["hit_output_cap"]),
        "fallback_reason_counts": dict(reason_counts.most_common()),
        "triggered_gate_case_counts": dict(gate_counts.most_common()),
    }


def paired_template_cc(a: str, b: str, by_arm: dict[str, dict[str, dict]]) -> dict:
    ra, rb = by_arm[a], by_arm[b]
    keys = sorted(set(ra) & set(rb))
    both = sum(ra[k]["template_cc"] and rb[k]["template_cc"] for k in keys)
    aonly = sum(ra[k]["template_cc"] and not rb[k]["template_cc"] for k in keys)
    bonly = sum(rb[k]["template_cc"] and not ra[k]["template_cc"] for k in keys)
    neither = sum(
        not ra[k]["template_cc"] and not rb[k]["template_cc"] for k in keys
    )
    return {
        "a": a,
        "b": b,
        "n_pairs": len(keys),
        "both": both,
        "a_only": aonly,
        "b_only": bonly,
        "neither": neither,
        "mcnemar_exact_p": binom_two_sided(aonly, bonly),
    }


def decomposition(a: str, b: str, summary: dict[str, dict]) -> dict:
    """Exact base-weighted decomposition of the CC difference.

    CC is decomposed as F * A, where F is the fallback count and A is the
    template-on-view accuracy among actual fallback cases. The three components
    sum exactly to CC_b - CC_a; the interaction is reported separately.
    """
    s1, s2 = summary[a], summary[b]
    f1, f2 = s1["fallback_n"], s2["fallback_n"]
    a1, a2 = s1["template_accuracy_fallback"], s2["template_accuracy_fallback"]
    c1, c2 = s1["actual_cc"], s2["actual_cc"]
    rate = (f2 - f1) * a1
    acc = f1 * (a2 - a1)
    inter = (f2 - f1) * (a2 - a1)
    total = rate + acc + inter
    return {
        "a": a,
        "b": b,
        "base": a,
        "f1": f1,
        "f2": f2,
        "a1": a1,
        "a2": a2,
        "cc1": c1,
        "cc2": c2,
        "delta_cc": c2 - c1,
        "fallback_rate_effect": rate,
        "template_accuracy_effect": acc,
        "interaction": inter,
        "sum": total,
        "identity_ok": abs(total - (c2 - c1)) < 1e-9,
    }


def transition(a: str, b: str, by_arm: dict[str, dict[str, dict]]) -> list[dict]:
    ra, rb = by_arm[a], by_arm[b]
    keys = sorted(set(ra) & set(rb))
    out = []
    for fa, fb in ((True, True), (True, False), (False, True), (False, False)):
        ks = [
            k
            for k in keys
            if ra[k]["actual_fallback"] == fa and rb[k]["actual_fallback"] == fb
        ]
        if fa and fb:
            label = "both fallback"
        elif fa:
            label = f"{a} only"
        elif fb:
            label = f"{b} only"
        else:
            label = "neither"
        out.append(
            {
                "label": label,
                "a_fallback": fa,
                "b_fallback": fb,
                "n": len(ks),
                f"{a}_actual_cc": sum(ra[k]["actual_cc"] for k in ks),
                f"{b}_actual_cc": sum(rb[k]["actual_cc"] for k in ks),
                f"template_cc_{a}_view": sum(ra[k]["template_cc"] for k in ks),
                f"template_cc_{b}_view": sum(rb[k]["template_cc"] for k in ks),
            }
        )
    return out


def pct(x: float | None) -> str:
    return "—" if x is None else f"{100 * x:.1f}%"


def build_markdown(
    verification: dict,
    summary: dict,
    paired: dict,
    decomp: dict,
    transitions: dict,
) -> str:
    a8, a14, a32, ads = (summary[k] for k in ("8B", "14B", "32B", "DS"))
    p1432 = paired["14B->32B"]
    p814 = paired["8B->14B"]
    p32ds = paired["32B->DS"]
    d1432 = decomp["14B->32B"]
    d814 = decomp["8B->14B"]
    d32ds = decomp["32B->DS"]
    t1432 = transitions["14B->32B"]
    t814 = transitions["8B->14B"]
    t32ds = transitions["32B->DS"]

    def top_reason(s: dict) -> str:
        for k, v in s["fallback_reason_counts"].items():
            if k not in (None, "none", "unknown", "null"):
                return f"{k} ({v})"
        return "—"

    top8, top14, top32, topds = (top_reason(x) for x in (a8, a14, a32, ads))

    def trow(rows, a, b):
        out = []
        for r in rows:
            out.append(
                f"| {r['label']} | {r['n']} | {r[f'{a}_actual_cc']} | "
                f"{r[f'{b}_actual_cc']} | {r[f'template_cc_{a}_view']} | "
                f"{r[f'template_cc_{b}_view']} |"
            )
        return "\n".join(out)

    return f"""# Fallback-template replay and decomposition (2026-11-13)

## Scope and boundary

This is a deterministic diagnostic counterfactual. For each of the 400 stored
Q-agent cases (100 each for Qwen3-8B, Qwen3-14B, Qwen3-32B, and
DeepSeek-R1-Distill-Llama-8B), the stored query log was replayed on a fresh
`QueryEnvironment`, the resulting visible view was passed to the frozen
fallback template, and the template report was scored with the arm's frozen
gates and evaluator.

- **No model calls, no network, no modification of frozen runs or primary analyses.**
- The replay is **not a new arm**, not a deployable policy, and not clinical
  validation. Programmatic CC is not clinical correctness.
- Per-case outputs contain no report text, no evidence values, and no patient
  identifiers.
- The 32B v1 partial run is not used; only the completed 32B v2 run.
- No primary number, frozen gate, evaluator, compiler, or paper is changed by
  this analysis.

## Inputs

| Arm | Run | N |
|---|---|---:|
| Qwen3-8B | `query_qwen3_8b_crossfamily_full_v1_20261111_01` | 100 |
| Qwen3-14B | `query_formal_run_v1_20261105_01` | 100 |
| Qwen3-32B | `query_32b_exploratory_run_v2_20261109_01` | 100 |
| DeepSeek-R1-Distill-Llama-8B | `query_deepseek_crossfamily_full_v1_20261111_01` | 100 |

## Verification

| Check | Result |
|---|---|
| Cases per arm | 100 / 100 / 100 / 100 |
| Case-ID match to case files | {verification['case_id_match']} / 400 |
| Reconstructed visible rows match stored `query.final_visible_rows` | {verification['visible_rows_match']} / 400 |
| Fallback cases where template `final_obj` exactly matches stored `final_obj` | {verification['fallback_obj_match']} / {verification['fallback_cases']} |
| Fallback cases where template CC exactly matches stored CC | {verification['fallback_cc_match']} / {verification['fallback_cases']} |
| Fallback cases where template ESC exactly matches stored ESC | {verification['fallback_esc_match']} / {verification['fallback_cases']} |
| 14B evaluator vs guarded evaluator CC disagreements on template objects | {verification['evaluator_cc_disagreements']} / 400 |

The replay therefore reproduces the stored acquired views and the stored
fallback reports exactly. Cross-arm template-on-view comparisons are safe with
respect to the evaluator-version difference: the two evaluators agree on the CC
of every template object in all four arms.

## Per-arm summary

| Arm | N | Fallback | Accepted model-source | Actual CC | Template-on-view CC | Recoverable failures | Model-source CC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-8B | 100 | {a8['fallback_n']} | {a8['nonfallback_n']} | {a8['actual_cc']} | {a8['always_template_cc']} | {a8['recoverable_failures']} ({pct(a8['recoverable_fraction_of_failures'])} of actual failures) | {a8['model_source_cc']}/{a8['model_source_n']} |
| Qwen3-14B | 100 | {a14['fallback_n']} | {a14['nonfallback_n']} | {a14['actual_cc']} | {a14['always_template_cc']} | {a14['recoverable_failures']} ({pct(a14['recoverable_fraction_of_failures'])} of actual failures) | {a14['model_source_cc']}/{a14['model_source_n']} |
| Qwen3-32B | 100 | {a32['fallback_n']} | {a32['nonfallback_n']} | {a32['actual_cc']} | {a32['always_template_cc']} | {a32['recoverable_failures']} ({pct(a32['recoverable_fraction_of_failures'])} of actual failures) | {a32['model_source_cc']}/{a32['model_source_n']} |
| DeepSeek-8B | 100 | {ads['fallback_n']} | {ads['nonfallback_n']} | {ads['actual_cc']} | {ads['always_template_cc']} | {ads['recoverable_failures']} ({pct(ads['recoverable_fraction_of_failures'])} of actual failures) | {ads['model_source_cc']}/{ads['model_source_n']} |

“Template-on-view CC” is the counterfactual CC if the frozen fallback template
had reported on every case's actual acquired view. “Recoverable failures” is
`template-on-view CC − actual CC`; it is the number of actual failures that the
same view plus a frozen reporter swap can repair. It is a ceiling, not a
deployable intervention.

All actual correct finals in every arm are **template-sourced**; no accepted
model-source report is correct. The identity
`actual CC = template CC among fallbacks + model CC among non-fallbacks` holds
exactly (difference 0 in every arm).

### View and query characteristics

| Arm | Mean visible rows | Required variables present (of 4) | Required variables with ≥2 rows (of 4) | Mean invalid queries/case | Mean empty queries/case | Parse failures | Output-cap hits |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-8B | {a8['mean_view_rows']:.1f} | {a8['mean_required_present']:.2f} | {a8['mean_required_ge2']:.2f} | {a8['mean_invalid_queries']:.2f} | {a8['mean_empty_queries']:.2f} | {a8['parse_fail_n']} | {a8['hit_cap_n']} |
| Qwen3-14B | {a14['mean_view_rows']:.1f} | {a14['mean_required_present']:.2f} | {a14['mean_required_ge2']:.2f} | {a14['mean_invalid_queries']:.2f} | {a14['mean_empty_queries']:.2f} | {a14['parse_fail_n']} | {a14['hit_cap_n']} |
| Qwen3-32B | {a32['mean_view_rows']:.1f} | {a32['mean_required_present']:.2f} | {a32['mean_required_ge2']:.2f} | {a32['mean_invalid_queries']:.2f} | {a32['mean_empty_queries']:.2f} | {a32['parse_fail_n']} | {a32['hit_cap_n']} |
| DeepSeek-8B | {ads['mean_view_rows']:.1f} | {ads['mean_required_present']:.2f} | {ads['mean_required_ge2']:.2f} | {ads['mean_invalid_queries']:.2f} | {ads['mean_empty_queries']:.2f} | {ads['parse_fail_n']} | {ads['hit_cap_n']} |

The 8B views are observably weaker: more invalid queries and fewer required
variables present. The 14B and 32B views are nearly identical on these
statistics. The DeepSeek views have fewer required variables present than the
14B/32B views and a much higher fallback rate.

## Paired template-on-view comparisons

The same 100 cases are paired across arms. For each case, the template is run on
each arm's own acquired view; the discordant counts are exact McNemar inputs.

| Comparison | Both correct | A only | B only | Neither | Exact McNemar p |
|---|---:|---:|---:|---:|---:|
| 14B vs 32B | {p1432['both']} | {p1432['a_only']} | {p1432['b_only']} | {p1432['neither']} | {p1432['mcnemar_exact_p']:.4g} |
| 8B vs 14B | {p814['both']} | {p814['a_only']} | {p814['b_only']} | {p814['neither']} | {p814['mcnemar_exact_p']:.4g} |
| 32B vs DeepSeek | {p32ds['both']} | {p32ds['a_only']} | {p32ds['b_only']} | {p32ds['neither']} | {p32ds['mcnemar_exact_p']:.4g} |

The 14B and 32B views are statistically indistinguishable for the template
(3 vs 4 discordant cases, p = 1). The 14B views are much better than the 8B
views (49 vs 3, p ≈ 1e-11). The 32B views are much better than the DeepSeek
views (25 vs 1, p ≈ 8e-7).

## Decomposition of the scale differences

The exact base-weighted decomposition is
`ΔCC = ΔF·A_base + F_base·ΔA + ΔF·ΔA`, where `F` is the fallback count and
`A` is the template accuracy among actual fallback cases. The three components
sum exactly to the observed CC difference. The base is the earlier arm; the
interaction is reported separately, so the split between the first two terms
depends on the base, but the total does not.

| Transition | ΔCC | Fallback-rate effect | Template-accuracy effect | Interaction | Sum |
|---|---:|---:|---:|---:|---:|
| 8B → 14B | +{d814['delta_cc']} | {d814['fallback_rate_effect']:+.2f} | {d814['template_accuracy_effect']:+.2f} | {d814['interaction']:+.2f} | {d814['sum']:+.2f} |
| 14B → 32B | +{d1432['delta_cc']} | {d1432['fallback_rate_effect']:+.2f} | {d1432['template_accuracy_effect']:+.2f} | {d1432['interaction']:+.2f} | {d1432['sum']:+.2f} |
| 32B → DeepSeek | +{d32ds['delta_cc']} | {d32ds['fallback_rate_effect']:+.2f} | {d32ds['template_accuracy_effect']:+.2f} | {d32ds['interaction']:+.2f} | {d32ds['sum']:+.2f} |

The 14B → 32B gain is almost entirely fallback frequency (+{d1432['fallback_rate_effect']:.1f}
of +{d1432['delta_cc']} points), with template accuracy (+{d1432['template_accuracy_effect']:.1f})
and interaction (+{d1432['interaction']:.1f}) contributing little. The paired
view-quality test agrees: the 14B and 32B views are equivalent for the template.

The 8B → 14B gain is mostly view quality: +{d814['template_accuracy_effect']:.1f}
of +{d814['delta_cc']} points, with fallback frequency contributing
+{d814['fallback_rate_effect']:.1f} and interaction +{d814['interaction']:.1f}.
This is a real acquisition difference, not only a trigger difference.

The 32B → DeepSeek comparison is a fallback-policy effect: the fallback-rate
term is +{d32ds['fallback_rate_effect']:.1f}, the template-accuracy term is
{d32ds['template_accuracy_effect']:+.1f}, and the interaction is
{d32ds['interaction']:+.1f}; the net is +{d32ds['delta_cc']}. DeepSeek falls back
nearly always, so its system score approaches its view ceiling; the 32B score
does not.

## Fallback-state transitions

### 14B vs 32B

| Fallback state | n | 14B actual CC | 32B actual CC | Template CC on 14B view | Template CC on 32B view |
|---|---:|---:|---:|---:|---:|
{trow(t1432, '14B', '32B')}

The 32B trigger captures 37 cases the 14B trigger misses (+34 correct), but the
14B trigger captures 14 cases the 32B trigger misses (−14 correct); the net
trigger advantage is +20, plus +2 in the shared-fallback cell. In the 34 cases
where neither falls back, the template would be correct on 30 (14B view) or 31
(32B view); both models write 0 correct there. The triggers are not calibrated
to template solvability: they select different cases, and both leave large
template-solvable headroom unused.

### 8B vs 14B

| Fallback state | n | 8B actual CC | 14B actual CC | Template CC on 8B view | Template CC on 14B view |
|---|---:|---:|---:|---:|---:|
{trow(t814, '8B', '14B')}

The 14B trigger captures 23 cases the 8B trigger misses, and its views are
better even on the cases where the 8B falls back. In the 52 cases where neither
falls back, the 14B view supports 49 template-correct reports and the 8B view
supports 20. The 8B failure is not only a trigger failure; its acquired views
are weaker.

### 32B vs DeepSeek

| Fallback state | n | 32B actual CC | DeepSeek actual CC | Template CC on 32B view | Template CC on DeepSeek view |
|---|---:|---:|---:|---:|---:|
{trow(t32ds, '32B', 'DS')}

DeepSeek falls back on 46 cases where 32B does not. On those 46 cases, the 32B
model report is 0/46 correct and the 32B template would be correct on 43; DeepSeek
captures 31 via its near-universal fallback. On the 52 shared-fallback cases,
the 32B views are better (48 vs 36). The system ranking DeepSeek 67 > 32B 48 is
therefore a fallback-policy ranking, not a view-quality ranking: under
always-template the ranking reverses (32B {a32['always_template_cc']} >
DeepSeek {ads['always_template_cc']}).

## Why the triggers differ

| Arm | Fallback n | Gate B any | Gate C any | Gate D any | Output-cap hits | Top single pre-fallback reason |
|---|---:|---:|---:|---:|---:|---|
| Qwen3-8B | {a8['fallback_n']} | {a8['triggered_gate_case_counts'].get('B', 0)} | {a8['triggered_gate_case_counts'].get('C', 0)} | {a8['triggered_gate_case_counts'].get('D', 0)} | {a8['hit_cap_n']} | {top8} |
| Qwen3-14B | {a14['fallback_n']} | {a14['triggered_gate_case_counts'].get('B', 0)} | {a14['triggered_gate_case_counts'].get('C', 0)} | {a14['triggered_gate_case_counts'].get('D', 0)} | {a14['hit_cap_n']} | {top14} |
| Qwen3-32B | {a32['fallback_n']} | {a32['triggered_gate_case_counts'].get('B', 0)} | {a32['triggered_gate_case_counts'].get('C', 0)} | {a32['triggered_gate_case_counts'].get('D', 0)} | {a32['hit_cap_n']} | {top32} |
| DeepSeek-8B | {ads['fallback_n']} | {ads['triggered_gate_case_counts'].get('B', 0)} | {ads['triggered_gate_case_counts'].get('C', 0)} | {ads['triggered_gate_case_counts'].get('D', 0)} | {ads['hit_cap_n']} | {topds} |

Gate counts are per case and can overlap; they are not a partition of fallback
cases. The 32B's higher fallback rate is gate-induced: the top single reason is
`gate_c_number_not_in_ledger` (36 cases vs 17 at 14B), and output-cap hits are
14 vs 10. The extra 32B fallbacks are mostly numeric-ledger and length failures,
not a calibrated “I do not know” signal. The 14B trigger misses the 37 cases
where 32B falls back (template-correct on 36 of those 14B views), while the 32B
trigger misses the 14 cases where 14B falls back (template-correct on all 14).
The DeepSeek fallbacks are dominated by gate B and gate C format/schema failures.

## Findings

1. **The 14B → 32B system gain is fallback-trigger-driven, not view-quality-driven.**
   The paired template-on-view test is p = 1 (14B-only 3, 32B-only 4). The exact
   decomposition is +{d1432['fallback_rate_effect']:.1f} fallback-rate,
   +{d1432['template_accuracy_effect']:.1f} template-accuracy, and
   +{d1432['interaction']:.1f} interaction for +{d1432['delta_cc']} CC points.
   The 32B model's own reports are 0/{a32['model_source_n']}; the 14B model's are
   0/{a14['model_source_n']}. The system difference comes from which cases enter
   the frozen template, not from better acquired evidence or better model reports.

2. **The 8B → 14B system gain is view-quality-driven.**
   The 14B views are template-correct on 49 cases where the 8B views are not,
   and the 8B views are better on only 3 (p ≈ 1e-11). The template-on-view
   ceiling is {a14['always_template_cc']} at 14B vs {a8['always_template_cc']} at
   8B. The 8B planner uses more invalid queries (0.92 vs 0.14 per case) and
   acquires fewer required variables. The 8B failure is acquisition plus report,
   not only fallback.

3. **The DeepSeek > 32B system ranking is fallback-policy-driven and reverses
   under always-template.**
   DeepSeek falls back {ads['fallback_n']}/100 vs {a32['fallback_n']}/100 at 32B.
   Its actual CC {ads['actual_cc']} is near its template-on-view ceiling
   {ads['always_template_cc']}; the 32B actual {a32['actual_cc']} is far below
   its ceiling {a32['always_template_cc']}. On the 46 cases where only DeepSeek
   falls back, 32B has 0 model-correct and 43 template-correct; DeepSeek captures
   31. Under always-template, 32B {a32['always_template_cc']} > DeepSeek
   {ads['always_template_cc']}, reversing the system ordering. This is a genuine
   ranking sensitivity to the fallback/reporting policy, not a model-source
   ranking; no accepted model-source report is correct in either arm. DeepSeek is
   format-limited and its views are less template-compatible.

4. **Reporter-swap recovery localizes the bottleneck.**
   The template on the same views recovers {a14['recoverable_failures']}/{a14['actual_failures']}
   ({pct(a14['recoverable_fraction_of_failures'])}) of 14B failures and
   {a32['recoverable_failures']}/{a32['actual_failures']}
   ({pct(a32['recoverable_fraction_of_failures'])}) of 32B failures, but only
   {a8['recoverable_failures']}/{a8['actual_failures']}
   ({pct(a8['recoverable_fraction_of_failures'])}) at 8B and
   {ads['recoverable_failures']}/{ads['actual_failures']}
   ({pct(ads['recoverable_fraction_of_failures'])}) at DeepSeek. At 14B and 32B
   the evidence is sufficient for a deterministic reporter and the failure is
   report/trigger-side. At 8B and DeepSeek, acquisition also limits the ceiling.
   The “synthesis, not acquisition” claim must be scoped to 14B/32B.

5. **The trigger leaves large headroom.**
   In the 34 cases where neither 14B nor 32B falls back, the template would be
   correct on 30–31; both models write 0 correct. The 14B leaves 66 correct
   reports on the table and the 32B leaves 45. The fallback trigger is the
   bottleneck for the Qwen3 14B/32B systems, not the evidence or the reporter.

6. **Convergent evidence with the same-view compiler.**
   The template replay is {a14['always_template_cc']}/100 at 14B and
   {a32['always_template_cc']}/100 at 32B, close to the same-view compiler's
   91/100 at 14B formal. Both are deterministic reporter swaps on the same
   views; the convergence supports the reporter-swap interpretation. The
   model's own report remains the failure: 0/{a14['model_source_n']} at 14B,
   0/{a32['model_source_n']} at 32B, 0/{a8['model_source_n']} at 8B, and
   0/{ads['model_source_n']} at DeepSeek.

## Implications for the v10 claims

- **Abstract / D1.** Replace the broad statement that “the rankings are
  fallback-driven” with a three-part statement: the 14B → 32B ordering is
  fallback-trigger-driven (+{d1432['fallback_rate_effect']:.1f} of +{d1432['delta_cc']}
  points; paired template-on-view p = 1); the 8B → 14B ordering is
  view-quality-driven (+{d814['template_accuracy_effect']:.1f} of +{d814['delta_cc']};
  49 vs 3 cases, p ≈ 1e-11); the DeepSeek > 32B ordering is fallback-policy-driven
  and reverses under always-template (32B {a32['always_template_cc']} > DeepSeek
  {ads['always_template_cc']}). None is a model-source ordering.
- **D2.** Add the DeepSeek vs 32B trigger reversal: DeepSeek's system score is
  near its view ceiling, while the 32B's is far below its ceiling; the system
  ranking is not a view-quality ranking. DeepSeek is format-limited and
  view-limited for the template; its two accepted model-source reports are not
  enough for a rate.
- **D3.** Scope “failure is report synthesis, not acquisition” to the 14B/32B
  arms. Add the template-on-view ceilings ({a14['always_template_cc']}/{a32['always_template_cc']})
  and the recoveries ({a14['recoverable_failures']}/{a32['recoverable_failures']}).
  Note that the 8B ceiling is {a8['always_template_cc']} and the DeepSeek
  ceiling is {ads['always_template_cc']}; those arms are also acquisition-limited.
  This is an inference refinement, not a ranking reversal.
- **Results.** Add a compact fallback-replay subsection with the per-arm table
  and the 14B/32B transition; put the full tables in the supplement. State that
  the replay is a diagnostic counterfactual, not a new arm or deployable policy.
- **Table 16.** Update the D1/D2/D3 “What the audit shows” cells with these
  numbers. The D1/D2 change type remains “no model-source ranking identifiable”;
  D3 remains an inference change; D6 (CC vs ESC) remains the only genuine
  ranking reversal. The new 32B vs DeepSeek always-template reversal is a
  fallback-policy sensitivity, not a D6-style criterion reversal; keep it in D2
  prose rather than adding a new reversal row.
- **Discussion.** The 32B's higher system score is not evidence of better
  reporting. It is a gate-trigger pattern that happens to align more often with
  template-solvable cases; the 14B trigger catches 14 cases the 32B misses. The
  audit's practical recommendation is to evaluate the trigger policy separately
  from the reporter and not to rank models by system CC. Always-template is not
  a deployable recommendation; it is a diagnostic ceiling that shows how much
  failure is reporter/trigger-side.

## Reproducibility and outputs

- Script: `fallback_replay_20261113_01.py` (this directory).
- Machine-readable results: `FALLBACK_REPLAY_20261113_01.json`.
- Per-case table: `FALLBACK_REPLAY_PER_CASE_20261113_01.tsv` (no report text,
  no evidence values, no patient identifiers).
- Checksums: `FALLBACK_REPLAY_SHA256_20261113_01.txt`.
- Manifest: `FALLBACK_REPLAY_MANIFEST_20261113_01.json`.
- Build note: `FALLBACK_REPLAY_BUILD_NOTE_20261113_01.md`.

The script is deterministic and can be rerun offline. It reads frozen run
outputs and case files read-only.
"""


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    by_arm: dict[str, dict[str, dict]] = {}
    verification = {
        "cases_per_arm": {},
        "case_id_match": 0,
        "visible_rows_match": 0,
        "fallback_cases": 0,
        "fallback_obj_match": 0,
        "fallback_cc_match": 0,
        "fallback_esc_match": 0,
        "evaluator_cc_disagreements": 0,
    }

    for label, pattern, gates, ev in ARMS:
        paths = sorted(glob.glob(str(pattern)))
        assert len(paths) == 100, (label, "expected 100 outputs", len(paths))
        verification["cases_per_arm"][label] = len(paths)
        arm_rows: dict[str, dict] = {}
        for p in paths:
            d = json.loads(Path(p).read_text())
            key = d["case_key"]
            case = case_for(key)
            if case.get("case_id") != d.get("case_id"):
                raise AssertionError((label, key, "case_id mismatch"))
            verification["case_id_match"] += 1

            env = replay_env(case, d)
            view = env.report_case()
            if len(view["evidence"]) != d["query"]["final_visible_rows"]:
                raise AssertionError((label, key, "visible row mismatch"))
            verification["visible_rows_match"] += 1

            systems.run_gates = gates
            res = run_template(view)
            if d.get("fallback_applied"):
                verification["fallback_cases"] += 1
                if res["final_obj"] != d["final_obj"]:
                    raise AssertionError((label, key, "template object mismatch"))
                verification["fallback_obj_match"] += 1

            fc = full_case_for(case)
            gr = gates(view, res["final_obj"])
            qsum = query_summary(env)
            e = ev(
                fc,
                view,
                res["final_obj"],
                gate_results=gr,
                query_log=qsum["query_log"],
            )
            e_alt = ev14b(
                fc,
                view,
                res["final_obj"],
                gate_results=gates_14b(view, res["final_obj"]),
                query_log=qsum["query_log"],
            )
            if int(bool(e["correct_completion"])) != int(
                bool(e_alt["correct_completion"])
            ):
                verification["evaluator_cc_disagreements"] += 1

            if d.get("fallback_applied"):
                if int(bool(e["correct_completion"])) != int(
                    bool(d["evaluation"]["correct_completion"])
                ):
                    raise AssertionError((label, key, "fallback CC mismatch"))
                verification["fallback_cc_match"] += 1
                if int(bool(e["evidence_sufficient_completion"])) != int(
                    bool(d["evaluation"]["evidence_sufficient_completion"])
                ):
                    raise AssertionError((label, key, "fallback ESC mismatch"))
                verification["fallback_esc_match"] += 1

            vars_present = {r["variable"] for r in view["evidence"]}
            byvar = Counter(r["variable"] for r in view["evidence"])
            q = d.get("query", {})
            arm_rows[key] = {
                "case_key": key,
                "arm": label,
                "actual_fallback": bool(d.get("fallback_applied")),
                "actual_source": d.get("final_source"),
                "actual_cc": bool(d["evaluation"]["correct_completion"]),
                "actual_esc": bool(d["evaluation"]["evidence_sufficient_completion"]),
                "template_cc": bool(e["correct_completion"]),
                "template_esc": bool(e["evidence_sufficient_completion"]),
                "view_rows": len(view["evidence"]),
                "view_n_vars": len(vars_present),
                "view_required_present": sum(1 for v in REQUIRED if v in vars_present),
                "view_required_ge2": sum(1 for v in REQUIRED if byvar[v] >= 2),
                "query_n": len(q.get("query_log") or []),
                "query_new_rows": int(q.get("n_new_rows") or 0),
                "n_invalid_queries": int(q.get("n_invalid_queries") or 0),
                "n_empty_queries": int(q.get("n_empty_queries") or 0),
                "hit_output_cap": bool((d.get("timing") or {}).get("hit_output_cap")),
                "parse_ok": d.get("model_parse_ok"),
                "pre_fallback_error": (
                    None
                    if not d.get("fallback_applied")
                    else (d.get("pre_fallback_error") or "unknown")
                ),
                "triggered_gates": list(d.get("triggered_gates") or []),
            }
        by_arm[label] = arm_rows

    assert verification["case_id_match"] == 400
    assert verification["visible_rows_match"] == 400
    assert verification["fallback_cases"] == 204
    assert verification["fallback_obj_match"] == 204
    assert verification["fallback_cc_match"] == 204
    assert verification["fallback_esc_match"] == 204

    summary = {label: arm_summary(list(by_arm[label].values())) for label in by_arm}
    for label, s in summary.items():
        assert s["actual_cc"] == s["template_cc_fallback"] + sum(
            1
            for r in by_arm[label].values()
            if (not r["actual_fallback"]) and r["actual_cc"]
        )

    paired = {
        "14B->32B": paired_template_cc("14B", "32B", by_arm),
        "8B->14B": paired_template_cc("8B", "14B", by_arm),
        "8B->32B": paired_template_cc("8B", "32B", by_arm),
        "32B->DS": paired_template_cc("32B", "DS", by_arm),
        "14B->DS": paired_template_cc("14B", "DS", by_arm),
    }
    decomp = {
        "8B->14B": decomposition("8B", "14B", summary),
        "14B->32B": decomposition("14B", "32B", summary),
        "8B->32B": decomposition("8B", "32B", summary),
        "32B->DS": decomposition("32B", "DS", summary),
    }
    for d in decomp.values():
        assert d["identity_ok"], d

    transitions = {
        "14B->32B": transition("14B", "32B", by_arm),
        "8B->14B": transition("8B", "14B", by_arm),
        "32B->DS": transition("32B", "DS", by_arm),
    }

    per_case = []
    for label in ("8B", "14B", "32B", "DS"):
        per_case.extend(by_arm[label][k] for k in sorted(by_arm[label]))

    payload = {
        "analysis": "fallback_replay_20261113_01",
        "date": "2026-11-13",
        "boundary": {
            "new_model_calls": 0,
            "network_used": False,
            "frozen_runs_modified": False,
            "primary_analyses_modified": False,
            "paper_modified": False,
            "clinical_validation": False,
            "diagnostic_counterfactual_not_new_arm": True,
            "writeup_contains_row_level_data": False,
            "writeup_contains_phi": False,
        },
        "verification": verification,
        "arms": summary,
        "paired_template_cc": paired,
        "decomposition": decomp,
        "transitions": transitions,
        "per_case": per_case,
    }

    json_path = OUT / "FALLBACK_REPLAY_20261113_01.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")

    md_path = OUT / "FALLBACK_REPLAY_20261113_01.md"
    md_path.write_text(build_markdown(verification, summary, paired, decomp, transitions))

    tsv_path = OUT / "FALLBACK_REPLAY_PER_CASE_20261113_01.tsv"
    cols = [
        "case_key",
        "arm",
        "actual_fallback",
        "actual_source",
        "actual_cc",
        "actual_esc",
        "template_cc",
        "template_esc",
        "view_rows",
        "view_n_vars",
        "view_required_present",
        "view_required_ge2",
        "query_n",
        "query_new_rows",
        "n_invalid_queries",
        "n_empty_queries",
        "hit_output_cap",
        "parse_ok",
        "pre_fallback_error",
        "triggered_gates",
    ]
    lines = ["\t".join(cols)]
    for r in per_case:
        vals = []
        for c in cols:
            v = r.get(c)
            if isinstance(v, bool):
                v = "1" if v else "0"
            elif isinstance(v, list):
                v = ",".join(v)
            elif v is None:
                v = ""
            vals.append(str(v))
        lines.append("\t".join(vals))
    tsv_path.write_text("\n".join(lines) + "\n")

    for p in (json_path, md_path, tsv_path):
        p.chmod(0o600)

    print("verification:", json.dumps(verification, sort_keys=True))
    for label in ("8B", "14B", "32B", "DS"):
        s = summary[label]
        print(
            f"{label}: fallback={s['fallback_n']} actual={s['actual_cc']} "
            f"always_template={s['always_template_cc']} "
            f"recoverable={s['recoverable_failures']} "
            f"model_source_cc={s['model_source_cc']}/{s['model_source_n']}"
        )
    for k, d in decomp.items():
        print(
            f"{k}: delta={d['delta_cc']} rate={d['fallback_rate_effect']:.2f} "
            f"acc={d['template_accuracy_effect']:.2f} "
            f"inter={d['interaction']:.2f} sum={d['sum']:.2f}"
        )
    for k, p in paired.items():
        print(
            f"{k}: both={p['both']} a_only={p['a_only']} b_only={p['b_only']} "
            f"neither={p['neither']} p={p['mcnemar_exact_p']:.4g}"
        )
    print("wrote", json_path, md_path, tsv_path, sep="\n")


if __name__ == "__main__":
    main()
