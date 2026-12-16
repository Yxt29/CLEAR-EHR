#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Query-planning prompts, v2 (budgeted endpoint retrieval).

Two variants share one schema:

* ``include_gap=True``  — the gap-aware planner sees ``gap_report``;
* ``include_gap=False`` — the ordinary planner sees only the visible ledger,
  the required-variable list, the budget and query history.

The planner only chooses a query or declares readiness; it never writes the
final report.  No oracle information is exposed in either variant.
"""
from __future__ import annotations

import json

QUERY_PROMPT_VERSION = "query_planner_v3_20261105"
QUERY_SENTINEL = "TASK_SENTINEL_QUERY_PLANNER_V3_20261105"

QUERY_SYSTEM_PROMPT = (
    "你是证据补查规划器。你的任务不是写最终报告，而是判断当前证据视图是否"
    "足以支撑任务要求的必填要素；若不足，选择一个最有价值的查询动作。"
    "缺失必须经完整窗口查询确认，不能只凭近期视图没有就断言缺失。"
    "只输出一个 JSON 对象，不要 Markdown，不要额外文字。"
    "不得使用截止时间之后的信息，不得编造字段或数值。"
)

QUERY_SCHEMA_TEXT = """只输出以下两种动作之一：
1) 查询：
{"action":"query","variables":["po2","fio2"],"start_hours_ago":12,"end_hours_ago":6}
2) 结束补查，准备最终报告：
{"action":"final","reason":"<一句理由>"}

约束：
- variables 只能取 fio2、pco2、pf_ratio、ph、po2、resp_rate、spo2，每次最多 3 个。
- 查询窗口按“距 cutoff 多少小时”表示：窗口 = [cutoff - start_hours_ago, cutoff - end_hours_ago]；
  必须满足 0 <= end_hours_ago < start_hours_ago <= landmark_hours。
- 每次查询最多返回 10 行；窗口内行多时返回最早与最晚的行（端点样本），
  中间行可能不返回。总新增行预算最多 30 行；查询次数最多 3 次。
- 每次查询都消耗一次查询预算；无新行也消耗预算；预算用尽后必须 final。
- 不要重复查询已经覆盖过的同一变量与窗口；先看 query_history。
- 只查询能补上具体缺口的变量/窗口：缺少必填变量、缺少足够时间点、
  冲突缺少另一条成员、或需要更早的基线。不要为了“多看一点”而查询。
- 若要声称某个必填变量缺失（最终报告写 missing_data），必须对该变量执行一次
  覆盖整个 landmark 窗口的查询（start_hours_ago = landmark_hours, end_hours_ago = 0），
  且该查询不返回该变量的任何行。仅因近期初始窗口没有该变量，不足以断言缺失。
- 优先级：先对当前视图中缺失的必填变量做全窗口查询；若预算仍够，
  再补只有一个时间点的必填变量的历史，最后处理冲突或更早基线。
- 如果当前视图已足够，或查询预算不足，输出 final。
- 只输出动作 JSON，不要输出最终报告，不要输出解释性段落。
- 所有时间只用数字小时表示，不要写 ISO 时间。
"""


def build_query_messages(env, history, include_gap=True):
    rows = env.visible_rows()
    report = env.gap_report()
    payload = {
        "task_id": env.case["task_id"],
        "case_id": env.case["case_id"],
        "cutoff": env.case["cutoff"],
        "landmark_hours": env.landmark_hours,
        "initial_lookback_hours": env.initial_lookback,
        "visible_evidence": rows,
        "visible_variables": report["visible_variables"],
        "required_variables": report["required_variables"],
        "visible_earliest_time": report["visible_earliest_time"],
        "visible_latest_time": report["visible_latest_time"],
        "visible_span_hours": report["visible_span_hours"],
        "queries_remaining": report["queries_remaining"],
        "new_rows_remaining": report["new_rows_remaining"],
        "max_variables_per_query": report["max_variables_per_query"],
        "query_history": history,
    }
    if include_gap:
        payload["gap_report"] = report
    content = (
        "请根据下面的当前证据视图"
        + ("、缺口报告" if include_gap else "")
        + "和查询历史，选择一个补查动作。\n"
        "当前证据视图（JSON）：\n"
        f"{json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(',', ':'))}\n\n"
        f"{QUERY_SCHEMA_TEXT}\n"
        f"{QUERY_SENTINEL}"
    )
    return [
        {"role": "system", "content": QUERY_SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]