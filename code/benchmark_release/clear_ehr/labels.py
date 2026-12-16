#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Programmatic three-state labels for a visible evidence view.

``status_v2`` is the active-query task label, not the older held-out label.
Any missing required variable makes the case ``partial_answer``; one missing
required variable is never silently accepted.  The older held-out builder's
``expected_status`` allowed one missing required variable; the frozen held-out
labels are not changed by this package, and this package does not use them.
"""
from __future__ import annotations

from .conflicts import build_conflict
from .constants import REQUIRED_VARS


def status_v2(rows):
    """Return ``(status, reason)`` for a list of visible evidence rows."""
    if not rows:
        return "stop", "no_available_evidence"
    missing = [name for name in REQUIRED_VARS
               if name not in {row["variable"] for row in rows}]
    unresolved = any(group["unresolved_by_recency"]
                     for group in build_conflict(rows))
    if unresolved:
        return "partial_answer", "conflict_unresolved"
    if missing or len(rows) < 4:
        return "partial_answer", "sparse_or_incomplete"
    return "answer", "sufficient_available_evidence"