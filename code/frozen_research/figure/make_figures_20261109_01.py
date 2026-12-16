#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build aggregate-only paper figures for CLEAR-EHR (v03).

All inputs are frozen analysis JSON or aggregate counts re-derived from frozen
reports.  No patient identifiers are read, written, or plotted.  The figure
directory is new and versioned; existing files are never overwritten.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patches
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import numpy as np

BASE = "/root/resp_evidence_agent_20261103_01"
PAPER = os.path.join(BASE, "10_paper_20261105_01")
OUT = os.path.join(PAPER, "figures_v03_20261109_01")
FORMAL_JSON = os.path.join(
    BASE, "08_query_env_20261105_01", "runs",
    "query_formal_run_v1_20261105_01",
    "analysis_query_formal_v1_20261105_01.json")
REPL_JSON = os.path.join(
    BASE, "08_query_env_20261105_01", "runs",
    "query_replication_run_v1_20261107_01",
    "analysis_query_replication_v1_20261107_03.json")
FORMAL_ACQ_JSON = os.path.join(
    BASE, "08_query_env_20261105_01", "runs",
    "query_formal_run_v1_20261105_01",
    "diagnostic_acquisition_vs_report_20261106_01.json")
FORMAL_REPORTS = os.path.join(
    BASE, "08_query_env_20261105_01", "runs",
    "query_formal_run_v1_20261105_01", "reports.jsonl")

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
VIOLET = "#4a3aa7"
TRACK = "#e1e0d9"

ARM_ORDER = ("T_rule", "Q_compiler", "Q_agent", "E_initial")
ARM_COLOR = {
    "T_rule": BLUE,
    "Q_compiler": AQUA,
    "Q_agent": ORANGE,
    "E_initial": VIOLET,
}
ARM_LABEL = {
    "T_rule": "T_rule",
    "Q_compiler": "Q_compiler",
    "Q_agent": "Q_agent",
    "E_initial": "E_initial",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "text.color": INK,
    "axes.facecolor": SURFACE,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8,
    "axes.labelcolor": INK2,
    "axes.labelsize": 8,
    "axes.titlesize": 9,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "figure.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def load(path):
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fail_counts(path, arm):
    counts = Counter()
    failures = 0
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("arm") != arm:
                continue
            ev = row.get("evaluation") or {}
            if ev.get("correct_completion"):
                continue
            failures += 1
            for key in ("status_ok", "coverage_ok", "latest_ok",
                        "state_citation_ok", "absence_ok"):
                if not ev.get(key):
                    counts[key] += 1
            if ev.get("under_answer"):
                counts["under_answer"] += 1
            if ev.get("over_answer"):
                counts["over_answer"] += 1
            if ev.get("undeclared_absent_vars"):
                counts["undeclared_absent"] += 1
            if row.get("model_parse_ok") is False:
                counts["parse_failure"] += 1
    return failures, counts


def save(fig, stem):
    pdf = os.path.join(OUT, stem + ".pdf")
    png = os.path.join(OUT, stem + ".png")
    if os.path.exists(pdf) or os.path.exists(png):
        raise SystemExit(f"refusing to overwrite: {pdf} / {png}")
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(png, dpi=300, bbox_inches="tight", pad_inches=0.04)
    os.chmod(pdf, 0o600)
    os.chmod(png, 0o600)
    plt.close(fig)
    return pdf, png


def f1_schematic():
    fig, ax = plt.subplots(figsize=(7.4, 3.7))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # Landmark window and initial view.
    ax.add_patch(patches.FancyBboxPatch(
        (14, 59), 74, 14, boxstyle="round,pad=0,rounding_size=1.2",
        linewidth=0, facecolor="#e8f1fc"))
    ax.add_patch(patches.FancyBboxPatch(
        (64, 59), 24, 14, boxstyle="round,pad=0,rounding_size=1.2",
        linewidth=0, facecolor="#cde2fb"))
    ax.annotate("", xy=(94, 66), xytext=(8, 66),
                arrowprops=dict(arrowstyle="-|>", color=AXIS, lw=1.0,
                                mutation_scale=10))
    ax.plot([14, 14], [56, 78], color=INK2, lw=1.0)
    ax.plot([88, 88], [56, 80], color=INK, lw=1.2)
    ax.text(14, 81, "c − L", ha="center", va="bottom", fontsize=8, color=INK2)
    ax.text(88, 81, "cutoff c", ha="center", va="bottom", fontsize=8,
            color=INK, fontweight="bold")
    ax.text(38, 76.5, "landmark window  W = [c − L, c]",
            ha="center", va="center", fontsize=8, color=INK2)
    ax.text(76, 76.5, "initial view  V0", ha="center", va="center",
            fontsize=8, color=INK)
    ax.text(76, 55.5, "last 3 h (L=6) or 6 h (L=12/24)",
            ha="center", va="top", fontsize=7, color=INK2)
    ax.annotate("earlier evidence is omitted from V0;\nonly a query can recover it",
                xy=(39, 63), xytext=(18, 53),
                ha="left", va="center", fontsize=7, color=INK2,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8,
                                connectionstyle="arc3,rad=-0.15"))

    # A budgeted query inside the omitted gap.
    ax.annotate("", xy=(30, 39), xytext=(54, 39),
                arrowprops=dict(arrowstyle="<|-|>", color=ORANGE, lw=1.6,
                                mutation_scale=9))
    ax.plot([30, 30], [37, 41], color=ORANGE, lw=1.6)
    ax.plot([54, 54], [37, 41], color=ORANGE, lw=1.6)
    ax.text(42, 42.5, "query  q = (X, a, b)", ha="center", va="bottom",
            fontsize=8, color=ORANGE, fontweight="bold")
    ax.text(42, 36.2, "variables X ⊆ R;  window [c − a, c − b]",
            ha="center", va="top", fontsize=7, color=INK2)

    # Oracle ledger bracket.
    ax.plot([14, 14], [29, 33], color=MUTED, lw=1.0)
    ax.plot([88, 88], [29, 33], color=MUTED, lw=1.0)
    ax.plot([14, 88], [31, 31], color=MUTED, lw=1.0)
    ax.text(51, 27.5, "evaluator-only oracle ledger  E(p, c, L)",
            ha="center", va="top", fontsize=7.5, color=INK2)

    # Contract strips.
    box1 = patches.FancyBboxPatch(
        (8, 7), 50, 13.5, boxstyle="round,pad=0.4,rounding_size=1.2",
        linewidth=0.8, edgecolor=GRID, facecolor=SURFACE)
    box2 = patches.FancyBboxPatch(
        (62, 7), 32, 13.5, boxstyle="round,pad=0.4,rounding_size=1.2",
        linewidth=0.8, edgecolor=GRID, facecolor=SURFACE)
    ax.add_patch(box1)
    ax.add_patch(box2)
    ax.text(10, 16.6, "Bitemporal eligibility", ha="left", va="center",
            fontsize=8, color=INK, fontweight="bold")
    ax.text(10, 12.2, "charttime ∈ W   AND   availability_time ≤ c",
            ha="left", va="center", fontsize=7.5, color=INK2)
    ax.text(64, 17.5, "Query budget", ha="left", va="center",
            fontsize=8, color=INK, fontweight="bold")
    ax.text(64, 10.8, "≤3 queries · ≤3 variables/query\n≤10 rows/query · ≤30 new rows",
            ha="left", va="center", fontsize=7.2, color=INK2, linespacing=1.25)
    ax.text(8, 92, "A. Bitemporal evidence boundary and budgeted query",
            ha="left", va="center", fontsize=9, color=INK, fontweight="bold")
    return save(fig, "fig1_task_schematic")


def f2_primary(formal, repl):
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0), sharex=True)
    for ax, data, title in (
            (axes[0], formal, "Formal cohort (N=100)"),
            (axes[1], repl, "Replication cohort (N=100)")):
        ax.set_xlim(0, 118)
        ax.set_ylim(-0.6, 3.6)
        ax.set_yticks(range(len(ARM_ORDER)))
        ax.set_yticklabels(list(reversed(ARM_ORDER)))
        for idx, arm in enumerate(reversed(ARM_ORDER)):
            item = data[arm]
            cc = item["correct_completion"]
            lo, hi = item["primary_ci95"]
            color = ARM_COLOR[arm]
            ax.plot([lo * 100, hi * 100], [idx, idx], color=color, lw=2.0,
                    solid_capstyle="round", zorder=2)
            ax.plot([cc * 100], [idx], marker="o", markersize=7, color=color,
                    markeredgecolor=SURFACE, markeredgewidth=1.4, zorder=3)
            ax.text(104, idx, f"{cc}", ha="left", va="center", fontsize=7.5,
                    color=INK2)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xlabel("Correct completion (%), Wilson 95% CI")
        ax.set_title(title, loc="left", fontsize=9, fontweight="bold",
                     color=INK, pad=8)
        ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.text(104, 3.55, "n / 100", ha="left", va="bottom",
                fontsize=6.8, color=MUTED)
    handles = [Line2D([0], [0], color=ARM_COLOR[a], marker="o", lw=2.0,
                      markersize=6, markeredgecolor=SURFACE,
                      markeredgewidth=1.0, label=a)
               for a in ARM_ORDER]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.02), handlelength=1.4,
               columnspacing=2.4, handletextpad=0.5)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return save(fig, "fig2_primary_by_arm")


def f3_acquisition(formal_acq, repl_acq):
    rows = [
        ("Q_agent — formal", formal_acq["Q_agent"]),
        ("Q_agent — replication", repl_acq["Q_agent"]),
        ("Q_compiler — formal", formal_acq["Q_compiler"]),
        ("Q_compiler — replication", repl_acq["Q_compiler"]),
    ]
    # Formal diagnostic uses acquisition_complete; replication uses view_complete.
    def unpack(item):
        if "acquisition_complete" in item:
            complete = item["acquisition_complete"]
            correct = item["acquisition_complete_and_primary"]
            fail = item["acquisition_complete_and_primary_fail"]
        else:
            complete = item["view_complete"]
            correct = item["view_complete_and_correct"]
            fail = item["view_complete_and_fail"]
        return complete, correct, fail, 100 - complete

    fig, ax = plt.subplots(figsize=(7.4, 2.9))
    y = np.arange(len(rows))[::-1]
    colors = {"correct": BLUE, "fail": ORANGE, "incomplete": "#c3c2b7"}
    for yi, (label, item) in zip(y, rows):
        complete, correct, fail, incomplete = unpack(item)
        left = 0
        for key, value in (("correct", correct), ("fail", fail),
                           ("incomplete", incomplete)):
            ax.barh(yi, value, left=left, height=0.55,
                    color=colors[key], edgecolor=SURFACE, linewidth=1.4,
                    zorder=2)
            if value > 0:
                ax.text(left + value / 2, yi, str(value), ha="center",
                        va="center", fontsize=7 if value >= 5 else 6.4,
                        color=INK if key == "incomplete" else "white")
            left += value
    ax.set_yticks(y)
    ax.set_yticklabels([row[0] for row in rows])
    ax.set_xlim(0, 104)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Cases (%), n=100 per row")
    ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    handles = [patches.Patch(color=colors["correct"], label="Complete & correct"),
               patches.Patch(color=colors["fail"], label="Complete, report fails"),
               patches.Patch(color=colors["incomplete"], label="Incomplete view")]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.01),
              ncol=3, frameon=False, handlelength=1.0, columnspacing=1.6,
              handletextpad=0.5)
    ax.set_title("Acquisition completeness versus report outcome",
                 loc="left", fontsize=9, fontweight="bold", color=INK, pad=24)
    fig.subplots_adjust(top=0.72, bottom=0.20, left=0.245, right=0.985)
    return save(fig, "fig4_acquisition_vs_report")


def f4_attribution():
    # Pooled counts are the sum of the two frozen cohorts.
    rows = [
        ("Q_agent — model", 0, 140, "Q_agent"),
        ("Q_agent — template", 54, 60, "Q_agent"),
        ("E_initial — model", 0, 134, "E_initial"),
        ("E_initial — template", 14, 66, "E_initial"),
        ("T_rule — template", 198, 200, "T_rule"),
        ("Q_compiler — compiler", 186, 200, "Q_compiler"),
    ]
    fig, ax = plt.subplots(figsize=(7.4, 3.2))
    y = np.arange(len(rows))[::-1]
    for yi, (label, correct, total, arm) in zip(y, rows):
        ax.barh(yi, total, height=0.52, color=TRACK, edgecolor="none", zorder=1)
        if correct:
            ax.barh(yi, correct, height=0.52, color=BLUE, edgecolor="none",
                    zorder=2)
        pct = 100.0 * correct / total
        ax.text(total + 4, yi, f"{correct}/{total} ({pct:.0f}%)",
                ha="left", va="center", fontsize=7.2, color=INK2)
    ax.set_yticks(y)
    ax.set_yticklabels([row[0] for row in rows])
    ax.set_xlim(0, 245)
    ax.set_xticks([0, 50, 100, 150, 200])
    ax.set_xlabel("Reports in the pooled 200-case cohort")
    ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    for boundary in (3.5, 1.5):
        ax.axhline(boundary, color=GRID, lw=0.8, zorder=0)
    handles = [patches.Patch(color=TRACK, label="Reports from source"),
               patches.Patch(color=BLUE, label="Correct completions")]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.01),
              ncol=2, frameon=False, handlelength=1.0, columnspacing=2.0,
              handletextpad=0.5)
    ax.set_title("Source attribution of final reports and correct completions",
                 loc="left", fontsize=9, fontweight="bold", color=INK, pad=24)
    fig.subplots_adjust(top=0.78, bottom=0.19, left=0.295, right=0.985)
    return save(fig, "fig3_source_attribution")


def f5_forest(formal, repl):
    # Formal effect sizes and CIs are in the formal analysis' paired objects.
    formal_lookup = {}
    for item in formal["confirmatory"] + formal["descriptive"]:
        formal_lookup[(item["arm_a"], item["arm_b"])] = item
    pooled_lookup = {k: v["pooled_200_secondary"] for k, v in repl["pooled"].items()}

    specs = [
        ("Q_agent vs T_rule", ("Q_agent", "T_rule"), "Q_agent_vs_T_rule"),
        ("Q_compiler vs T_rule", ("Q_compiler", "T_rule"), "Q_compiler_vs_T_rule"),
        ("Q_agent vs E_initial", ("Q_agent", "E_initial"), "Q_agent_vs_E_initial"),
        ("Q_compiler vs Q_agent", ("Q_compiler", "Q_agent"), "Q_compiler_vs_Q_agent"),
    ]

    def ensure_ci(item):
        out = dict(item)
        if out.get("difference_ci95") is None:
            n = out["n_pairs"]
            b = out["a_only"]
            c = out["b_only"]
            d = (b - c) / n
            var = (b + c - (b - c) ** 2 / n) / (n ** 2)
            se = math.sqrt(max(var, 0.0))
            out["difference_ci95"] = [round(d - 1.959963984540054 * se, 4),
                                      round(d + 1.959963984540054 * se, 4)]
        return out

    def reverse_item(item):
        out = dict(ensure_ci(item))
        out["arm_a"], out["arm_b"] = item["arm_b"], item["arm_a"]
        out["difference_a_minus_b"] = -item["difference_a_minus_b"]
        if out.get("difference_ci95") is not None:
            lo, hi = out["difference_ci95"]
            out["difference_ci95"] = [-hi, -lo]
        out["a_only"], out["b_only"] = item.get("b_only"), item.get("a_only")
        return out

    def pick_formal(pair):
        if pair in formal_lookup:
            return ensure_ci(formal_lookup[pair])
        # One descriptive object is stored in the reverse direction.
        for item in formal["descriptive"]:
            if (item["arm_a"], item["arm_b"]) == pair:
                return ensure_ci(item)
            if (item["arm_b"], item["arm_a"]) == pair:
                return reverse_item(item)
        raise KeyError(pair)

    def pick_repl(pair):
        if (repl["h1"]["arm_a"], repl["h1"]["arm_b"]) == pair:
            return repl["h1"]
        for item in repl["secondary"] + repl["descriptive"]:
            if (item["arm_a"], item["arm_b"]) == pair:
                return item
        raise KeyError(pair)

    rows = []
    for name, pair, pooled_key in specs:
        rows.append((name, "Formal", pick_formal(pair), BLUE, "o"))
        rows.append((name, "Replication", pick_repl(pair), ORANGE, "o"))
        rows.append((name, "Pooled (secondary)", pooled_lookup[pooled_key],
                     INK2, "D"))

    fig, ax = plt.subplots(figsize=(7.4, 4.5))
    y = 11.0
    positions = []
    labels = []
    separators = []
    for group_idx, (name, _, _, _, _) in enumerate(rows[::3]):
        if group_idx:
            y -= 0.35
            separators.append((positions[-1][0] + y) / 2.0)
        for cohort_idx in range(3):
            positions.append((y, group_idx, cohort_idx))
            labels.append(f"{name} — {rows[group_idx * 3 + cohort_idx][1]}"
                          if cohort_idx == 0
                          else rows[group_idx * 3 + cohort_idx][1])
            y -= 0.65

    for (yi, group_idx, cohort_idx), (name, cohort, item, color, marker) in zip(
            positions, rows):
        est = item["difference_a_minus_b"] * 100
        diff_ci = item.get("difference_ci95")
        if diff_ci is None:
            raise KeyError(f"missing CI for {name} {cohort}")
        lo, hi = diff_ci[0] * 100, diff_ci[1] * 100
        ax.plot([lo, hi], [yi, yi], color=color, lw=1.8,
                solid_capstyle="round", zorder=2)
        ax.plot([est], [yi], marker=marker, markersize=6.2, color=color,
                markeredgecolor=SURFACE, markeredgewidth=1.2, zorder=3)
        ax.text(94, yi, f"{est:+.0f} [{lo:+.0f}, {hi:+.0f}]",
                ha="left", va="center", fontsize=6.8, color=INK2)
    ax.set_yticks([p[0] for p in positions])
    ax.set_yticklabels(labels, fontsize=6.6)
    ax.set_xlim(-90, 155)
    ax.set_xticks([-80, -60, -40, -20, 0, 20, 40, 60, 80])
    ax.set_xlabel("Risk difference (A − B), percentage points")
    ax.axvline(0, color=INK2, lw=1.0, zorder=0)
    ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.set_ylim(2.45, 11.45)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    for separator in separators:
        ax.axhline(separator, color=GRID, lw=0.8, zorder=0)
    ax.text(94, 11.32, "RD [95% CI]", ha="left", va="bottom", fontsize=6.8,
            color=MUTED)
    handles = [
        Line2D([0], [0], color=BLUE, marker="o", lw=1.8, markersize=5.5,
               label="Formal"),
        Line2D([0], [0], color=ORANGE, marker="o", lw=1.8, markersize=5.5,
               label="Replication"),
        Line2D([0], [0], color=INK2, marker="D", lw=1.8, markersize=5.0,
               label="Pooled (secondary)"),
    ]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.30),
              ncol=3, frameon=False, handlelength=1.4, columnspacing=2.2)
    ax.set_title("Paired risk differences on correct completion",
                 loc="left", fontsize=9, fontweight="bold", color=INK, pad=8)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return save(fig, "fig6_paired_forest")


def f6_failures():
    failures, counts = fail_counts(FORMAL_REPORTS, "Q_agent")
    order = [
        ("status_ok", "Status mismatch"),
        ("latest_ok", "Latest value/time"),
        ("state_citation_ok", "State citation"),
        ("under_answer", "Under-answer"),
        ("absence_ok", "Absence justification"),
        ("undeclared_absent", "Undeclared absent"),
        ("coverage_ok", "Coverage"),
        ("over_answer", "Over-answer"),
        ("parse_failure", "Parse/cap"),
    ]
    items = [(label, counts.get(key, 0)) for key, label in order]
    items.sort(key=lambda x: x[1])
    fig, ax = plt.subplots(figsize=(7.4, 3.0))
    y = np.arange(len(items))
    ax.barh(y, [v for _, v in items], height=0.55, color=BLUE,
            edgecolor="none", zorder=2)
    for yi, (label, value) in zip(y, items):
        ax.text(value + 0.8, yi, str(value), ha="left", va="center",
                fontsize=7.2, color=INK2)
    ax.set_yticks(y)
    ax.set_yticklabels([label for label, _ in items])
    ax.set_xlim(0, 50)
    ax.set_xticks([0, 10, 20, 30, 40, 50])
    ax.set_xlabel("Primary failures with component (count)")
    ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title(f"Q_agent failure components (formal cohort; {failures} failures)",
                 loc="left", fontsize=9, fontweight="bold", color=INK, pad=8)
    ax.text(0.99, 0.02, "A case can contribute to more than one component.",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=6.8,
            color=MUTED)
    fig.tight_layout()
    return save(fig, "fig5_failure_components")


def f7_strata_hours(repl):
    strata = [
        ("Recoverable", ["recoverable_answer"]),
        ("Absent", ["absent_partial"]),
        ("Initial", ["initial_answer"]),
        ("Rare", ["empty_recoverable", "empty_partial"]),
    ]
    hours = [("6 h", "6"), ("12 h", "12"), ("24 h", "24")]
    arms = list(ARM_ORDER)

    def cell_counts(block, keys, arm):
        correct = 0
        n = 0
        for key in keys:
            item = block[key][arm]
            correct += item.get("correct_completion") or 0
            n += item.get("n") or 0
        return correct, n

    strata_n = []
    strata_correct = {arm: [] for arm in arms}
    for label, keys in strata:
        correct, n = cell_counts(repl["by_gap"], keys, "T_rule")
        strata_n.append(n)
        for arm in arms:
            c, _ = cell_counts(repl["by_gap"], keys, arm)
            strata_correct[arm].append(c)
    hour_n = []
    hour_correct = {arm: [] for arm in arms}
    for label, key in hours:
        n = repl["by_hour"][key]["T_rule"]["n"]
        hour_n.append(n)
        for arm in arms:
            hour_correct[arm].append(repl["by_hour"][key][arm].get("correct_completion") or 0)

    cmap = LinearSegmentedColormap.from_list(
        "clear_blue", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.4),
                             gridspec_kw={"width_ratios": [4, 3]})
    panels = [
        (axes[0], "By gap stratum", strata_n, strata_correct,
         [label for label, _ in strata]),
        (axes[1], "By landmark hour", hour_n, hour_correct,
         [label for label, _ in hours]),
    ]
    image = None
    for ax, title, ns, values, columns in panels:
        matrix = np.array([[100.0 * values[arm][j] / ns[j] for j in range(len(ns))]
                           for arm in arms])
        image = ax.imshow(matrix, vmin=0, vmax=100, cmap=cmap, aspect="auto")
        ax.set_xticks(range(len(columns)))
        ax.set_xticklabels(columns, fontsize=7.2)
        ax.set_yticks(range(len(arms)))
        ax.set_yticklabels(arms, fontsize=7.2)
        ax.set_title(title, loc="left", fontsize=9, fontweight="bold",
                     color=INK, pad=6)
        ax.tick_params(length=0)
        ax.set_frame_on(False)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for i, arm in enumerate(arms):
            for j, n in enumerate(ns):
                c = values[arm][j]
                pct = 100.0 * c / n
                color = "white" if pct >= 55 else INK
                ax.text(j, i, f"{c}/{n}", ha="center", va="center",
                        fontsize=7, color=color)
        # 2px surface gaps between cells.
        ax.set_xticks(np.arange(-0.5, len(columns), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(arms), 1), minor=True)
        ax.grid(which="minor", color=SURFACE, linewidth=2.0)
        ax.tick_params(which="minor", bottom=False, left=False)
    fig.subplots_adjust(top=0.80, bottom=0.26, left=0.125, right=0.985,
                        wspace=0.32)
    cax = fig.add_axes([0.28, 0.12, 0.44, 0.032])
    cbar = fig.colorbar(image, cax=cax, orientation="horizontal")
    cbar.set_label("Correct completion (%)", fontsize=7.5, labelpad=3)
    cbar.ax.tick_params(labelsize=7)
    cbar.outline.set_visible(False)
    fig.suptitle("Replication cohort: completion by stratum and landmark hour",
                 x=0.012, y=0.975, ha="left", fontsize=9, fontweight="bold",
                 color=INK)
    return save(fig, "fig7_strata_hours")


def main():
    formal = load(FORMAL_JSON)
    repl = load(REPL_JSON)
    formal_acq = load(FORMAL_ACQ_JSON)
    outputs = []
    outputs += f1_schematic()
    outputs += f2_primary(formal["summary"], repl["summary"])
    outputs += f3_acquisition(formal_acq["arms"], repl["acquisition"])
    outputs += f4_attribution()
    outputs += f5_forest(formal, repl)
    outputs += f6_failures()
    outputs += f7_strata_hours(repl)

    # Frozen aggregate data used by the figures.
    data = {
        "figure_version": "figures_v03_20261109_01",
        "formal_analysis": FORMAL_JSON,
        "replication_analysis": REPL_JSON,
        "formal_acquisition": FORMAL_ACQ_JSON,
        "formal_reports": FORMAL_REPORTS,
        "input_sha256": {
            "formal_analysis": sha256_file(FORMAL_JSON),
            "replication_analysis": sha256_file(REPL_JSON),
            "formal_acquisition": sha256_file(FORMAL_ACQ_JSON),
            "formal_reports": sha256_file(FORMAL_REPORTS),
        },
        "formal": {
            arm: {
                "n": formal["summary"][arm]["n"],
                "correct_completion": formal["summary"][arm]["correct_completion"],
                "primary_ci95": formal["summary"][arm]["primary_ci95"],
                "evidence_sufficient_completion": formal["summary"][arm]["evidence_sufficient_completion"],
                "esc_ci95": formal["summary"][arm]["esc_ci95"],
            } for arm in ARM_ORDER
        },
        "replication": {
            arm: {
                "n": repl["summary"][arm]["n"],
                "correct_completion": repl["summary"][arm]["correct_completion"],
                "primary_ci95": repl["summary"][arm]["primary_ci95"],
                "evidence_sufficient_completion": repl["summary"][arm]["evidence_sufficient_completion"],
                "esc_ci95": repl["summary"][arm]["esc_ci95"],
            } for arm in ARM_ORDER
        },
        "acquisition": {
            "formal": formal_acq["arms"],
            "replication": repl["acquisition"],
        },
        "attribution_pooled": {
            "Q_agent_model_correct": 0, "Q_agent_model_total": 140,
            "Q_agent_template_correct": 54, "Q_agent_template_total": 60,
            "E_initial_model_correct": 0, "E_initial_model_total": 134,
            "E_initial_template_correct": 14, "E_initial_template_total": 66,
            "T_rule_template_correct": 198, "T_rule_template_total": 200,
            "Q_compiler_compiler_correct": 186, "Q_compiler_compiler_total": 200,
        },
        "replication_by_stratum": {
            "recoverable_answer": {arm: repl["by_gap"]["recoverable_answer"][arm].get("correct_completion") for arm in ARM_ORDER},
            "absent_partial": {arm: repl["by_gap"]["absent_partial"][arm].get("correct_completion") for arm in ARM_ORDER},
            "initial_answer": {arm: repl["by_gap"]["initial_answer"][arm].get("correct_completion") for arm in ARM_ORDER},
            "rare": {
                arm: (repl["by_gap"]["empty_recoverable"][arm].get("correct_completion") or 0)
                     + (repl["by_gap"]["empty_partial"][arm].get("correct_completion") or 0)
                for arm in ARM_ORDER
            },
        },
        "replication_by_hour": {
            h: {arm: repl["by_hour"][h][arm].get("correct_completion") for arm in ARM_ORDER}
            for h in ("6", "12", "24")
        },
        "formal_failure_components_q_agent": {
            "primary_failures": fail_counts(FORMAL_REPORTS, "Q_agent")[0],
            "counts": dict(fail_counts(FORMAL_REPORTS, "Q_agent")[1]),
        },
    }
    data_path = os.path.join(OUT, "figure_data_v03_20261109_01.json")
    if os.path.exists(data_path):
        raise SystemExit(f"refusing to overwrite: {data_path}")
    with open(data_path, "w", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, sort_keys=True)
    os.chmod(data_path, 0o600)

    manifest = os.path.join(OUT, "FIGURES_SHA256_20261109_01.txt")
    if os.path.exists(manifest):
        raise SystemExit(f"refusing to overwrite: {manifest}")
    with open(manifest, "w", encoding="utf-8") as stream:
        for path in sorted(outputs + [data_path]):
            digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
            stream.write(f"{digest}  {os.path.basename(path)}\n")
    os.chmod(manifest, 0o600)
    print(f"wrote {len(outputs) + 2} files to {OUT}")
    for path in sorted(outputs):
        print(os.path.basename(path), os.path.getsize(path))


if __name__ == "__main__":
    main()