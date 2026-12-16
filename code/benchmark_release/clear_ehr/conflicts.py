#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Visible-conflict construction.

This is the frozen held-out rule, extracted so the release package does not
depend on the original data builder, ``polars``, or any MIMIC path.

A visible conflict is the variable with the most visible rows (ties by name);
its two most recent rows form one group.  The conflict is ``unresolved`` when
those two rows share a timestamp, because recency cannot choose between them.
The group id is a label, not clinical content.
"""
from __future__ import annotations

from collections import defaultdict

DEFAULT_GROUP_ID = "conf-01"


def build_conflict(rows, group_id=DEFAULT_GROUP_ID):
    """Return a one-group conflict list for ``rows`` (possibly empty)."""
    by_var = defaultdict(list)
    for row in rows:
        by_var[row["variable"]].append(row)
    repeated = {name: group for name, group in by_var.items() if len(group) >= 2}
    if not repeated:
        return []
    variable = sorted(repeated, key=lambda name: (-len(repeated[name]), name))[0]
    ordered = sorted(repeated[variable],
                     key=lambda row: (row["time"], row["evidence_id"]))
    members = ordered[-2:]
    if members[0]["evidence_id"] == members[1]["evidence_id"]:
        return []
    return [{
        "group_id": group_id,
        "variable": variable,
        "evidence_ids": [members[0]["evidence_id"], members[1]["evidence_id"]],
        "values": [members[0]["value"], members[1]["value"]],
        "unresolved_by_recency": members[0]["time"] == members[1]["time"],
    }]