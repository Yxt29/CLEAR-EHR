#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Prompt for the active query-planning step.

The planner sees the current visible ledger, a gap report and query history.  It
chooses one query action or declares that it is ready for the final report.  It
does not write the final report; the frozen v4 report prompt is used afterwards.
"""
from __future__ import annotations

import json

QUERY_PROMPT_VERSION = "query_planner_v1_20261105"
QUERY_SENTINEL = "TASK_SENTINEL_QUERY_PLANNER_V1_20261105"
VALID_VARIABLES = ("fio2", "pco2", "pf_ratio", "ph", "po2", "resp_rate", "spo2")

QUERY_SYSTEM_PROMPT = (
    "你是证据补查规划器。你的任务不是写最终报告，而是判断当前证据视图是否"
    "存在可补的缺口，并选择一个查询动作。只输出一个 JSON 对象，不要 Markdown，"
    "不要额外文字。不得使用截止时间之后的信息，不得编造字段或数值。"
)

QUERY_SCHEMA_TEXT = """只输出以下两种动作之一：
1) 查询：
{"action":"query","variables":["po2","fio2"],"start_hours_ago":12,"end_hours_ago":6}
2) 结束补查，准备最终报告：
{"action":"final","reason":"<一句理由>"}

约束：
- variables 只能取 fio2、pco2、pf_ratio、ph、po2、resp_rate、spo2，最多 7 个。
- 查询窗口按“距 cutoff 多少小时”表示：窗口 = [cutoff - start_hours_ago, cutoff - end_hours_ago]；
  必须满足 0 <= end_hours_ago < start_hours_ago <= landmark_hours。
- 每次查询都要消耗预算；预算用尽后必须 final。
- 不要重复查询已经覆盖过的同一窗口；先看 query_history。
- 缺口可能是：当前视图缺少必填变量、当前视图过短、冲突无法消解、或需要更早的
  趋势证据。只查询能针对这些缺口的窗口；不要为了“多看一点”而查询。
- 如果当前视图已足够，或查询预算不足，输出 final。
- 只输出动作 JSON，不要输出最终报告，不要输出解释性段落。
- 所有时间只用数字小时表示，不要写 ISO 时间。
"""


def build_query_messages(env, history):
    rows = env.visible_rows()
    payload = {
        "task_id": env.case["task_id"],
        "case_id": env.case["case_id"],
        "cutoff": env.case["cutoff"],
        "landmark_hours": env.landmark_hours,
        "initial_lookback_hours": env.initial_lookback,
        "evidence": rows,
        "gap_report": env.gap_report(),
        "query_history": history,
        "queries_remaining": max(0, env.max_queries - len(env.query_log())),
    }
    content = (
        "请根据下面的当前证据视图、缺口报告和查询历史，选择一个补查动作。\n"
        "当前证据视图（JSON）：\n"
        f"{json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(',', ':'))}\n\n"
        f"{QUERY_SCHEMA_TEXT}\n"
        f"{QUERY_SENTINEL}"
    )
    return [
        {"role": "system", "content": QUERY_SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]
