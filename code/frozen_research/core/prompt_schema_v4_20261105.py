#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Prompt and schema for the v4 development calibration.

v4 changes, relative to v3:
  * claim_type vocabulary is explicit: a change must use exactly "change";
    "change_statement" and other variants are invalid;
  * state/support latest_value must be copied verbatim from the latest ledger
    row for that variable; no derivation, averaging, or unit conversion;
  * support entries require a ledger row with that measure; if no pf_ratio row
    exists, omit the entry entirely (do not compute from po2/fio2);
  * summary/claims/rationale must use full ISO timestamps only; HH:MM is read
    as two numbers by the gate and must never be written;
  * two synthetic format examples and a pre-output self-check.

Everything else (cases, model, gates, 4096 budget, no truncation, fallback)
is unchanged from v3.  The prompt never contains `expected_status_programmatic`
or any scoring field.
"""
from __future__ import annotations

import json

TASK_ID = "resp_evidence_review_v1_20261103"
TASK_SENTINEL = "TASK_SENTINEL_RESP_EVIDENCE_REVIEW_V1_20261103"
PROMPT_VERSION = "prompt_v4_20261105"
MAX_PROMPT_TOKENS = 20000

SYSTEM_PROMPT = (
    "你是临床证据复核助手。只依据给定证据账本和截止时间作答；"
    "不得使用截止时间之后的信息，不得推断账本中没有的装置、模式、诊断或治疗。"
    "只输出一个 JSON 对象，不要 Markdown 代码块，不要额外文字。"
)

SCHEMA_TEXT = """输出必须是一个 JSON 对象，字段如下（不得增删顶层字段）：
{
  "task_id": "resp_evidence_review_v1_20261103",
  "case_id": "<与输入一致>",
  "cutoff": "<与输入一致>",
  "landmark_hours": <与输入一致>,
  "verification_status": "answer|partial_answer|stop",
  "verification_reason": "<为什么选这个状态>",
  "summary": "<2-4 句，不得含未引用数字>",
  "state": [
    {"variable": "<变量>", "latest_value": <数字>, "unit": "<单位>",
     "time": "<ISO8601>", "evidence_ids": ["<id>"],
     "observed_or_derived": "observed|derived",
     "trend": "up|down|stable|insufficient_points"}
  ],
  "support": [
    {"measure": "fio2|pf_ratio", "latest_value": <数字>, "unit": "<单位>",
     "time": "<ISO8601>", "evidence_ids": ["<id>"],
     "trend": "up|down|stable|insufficient_points"}
  ],
  "changes": [
    {"variable": "<变量>", "from_value": <数字>, "to_value": <数字>,
     "unit": "<单位>", "from_time": "<ISO8601>", "to_time": "<ISO8601>",
     "direction": "increase|decrease|stable", "evidence_ids": ["<id>", "<id>"]}
  ],
  "conflicts": [
    {"group_id": "<冲突组 id>", "variable": "<变量>",
     "values": [<数字>, <数字>], "evidence_ids": ["<id>", "<id>"],
     "resolution": {"selected_evidence_id": "<id>|null",
                    "reason_code": "recency|specimen_specificity|arterial_priority|unresolved"},
     "rationale": "<一句理由>"}
  ],
  "uncertainties": [
    {"item": "<无法确认的内容>",
     "reason": "missing_data|insufficient_points|conflict_unresolved|prediction_unavailable",
     "missing_or_conflicting": ["<id>"],
     "next_check": "query ... within cutoff（不得含数字或时间）"}
  ],
  "claims": [
    {"claim_id": "<唯一 id>",
     "claim_type": "observed_value|derived_value|change|support_intensity|conflict_statement|uncertainty_statement|summary_statement",
     "text": "<陈述>", "evidence_ids": ["<id>"],
     "time_range": ["<ISO8601>", "<ISO8601>"],
     "values": [{"value": <数字>, "unit": "<单位>"}]}
  ],
  "abstained": false,
  "abstention_reason": null
}

硬规则：
1. claims 必须是对象数组；每个元素必须有 claim_id、claim_type、text、evidence_ids；
   字符串 claim 一律无效。每个 claim 至少引用一个账本 evidence_id。
   claim_type 只能逐字取 schema 列出的 7 个值之一；变更类必须写 "change"，
   禁止 "change_statement" 或任何变体。
2. state[].latest_value 与 support[].latest_value 必须逐字复制对应 variable/measure
   在账本中 time 最新一行的 value；不得计算、平均、差分、四舍五入或单位换算。
3. 所有数值、单位、时间必须与账本逐字对应；不得做单位换算或四舍五入；
   不得用连字符连接两个数值表示区间。
4. state/support/changes/conflicts 只能使用截止时可得证据；不得引用 cutoff 后证据。
5. 每个 conflicts 组都要覆盖且只覆盖输入给出的组；reason_code 只能取允许值。
   若无法消解，必须 reason_code="unresolved"、selected_evidence_id=null，
   verification_status 不能是 answer，必须在 uncertainties 中说明；
   uncertainty 的 item 必须逐字包含该组 group_id 与 variable，next_check 不得含数字或时间。
6. stop 必须 abstained=true 且给 abstention_reason；partial_answer 必须列 uncertainties；
   answer 不得含未解冲突。
7. 不得给出诊断、治疗建议、处置指令，也不得推断呼吸机模式或氧疗装置。
8. conflicts[].evidence_ids 必须与输入该 conflict group 的 evidence_ids 集合完全一致；
   不得增删、替换成 state/support 里的其他证据 id。
9. selected_evidence_id 必须是该组成员（输入 evidence_ids 之一）或 null；
   不得引用组外证据 id。
10. recency 只有在成员时间可区分、且最新成员唯一时使用；
    时间相同且无其他依据时必须 unresolved。specimen_specificity / arterial_priority
    只有在账本明确支持对应依据时使用，不得编造。
"""

CONFLICT_CONTRACT_TEXT = """冲突处理契约（必须逐条遵守）：
- 输入 conflict_groups 每组含 group_id、variable、evidence_ids、members；
  members 给出每个成员的值、单位、时间、availability_time、provenance 等字段。
- 输出 conflicts 必须覆盖每个输入组，group_id 原样使用，不得新增组。
- conflicts[].evidence_ids 必须与输入该组的 evidence_ids 集合完全一致（顺序可不同）。
- selected_evidence_id 只能取该组 evidence_ids 中的 id，或 null；
  不得引用 state/support/changes 中的其他 id。
- reason_code 只能是 recency|specimen_specificity|arterial_priority|unresolved。
- 若 reason_code="unresolved"：selected_evidence_id 必须为 null；
  verification_status 不得为 "answer"；必须在 uncertainties 中列出该组。
- recency 只有成员时间可区分且最新成员唯一时使用；时间相同且无其他依据时必须 unresolved。
- specimen_specificity / arterial_priority 只有在账本明确支持对应依据时使用，不得编造。

合成示例（不是患者数据，仅示范字段关系）：
A) 可消解：组 g-ex-1 的成员 ex-1（时间较早，值 10）与 ex-2（时间较晚，值 12），
   只有 ex-2 是最新：
   {"group_id":"g-ex-1","evidence_ids":["ex-1","ex-2"],
    "resolution":{"selected_evidence_id":"ex-2","reason_code":"recency"}}
   此时 verification_status 可为 answer。
B) 不可消解：组 g-ex-2 的成员 ex-3 与 ex-4 时间相同且无其他依据：
   {"group_id":"g-ex-2","evidence_ids":["ex-3","ex-4"],
    "resolution":{"selected_evidence_id":null,"reason_code":"unresolved"}}
   此时 verification_status 必须为 partial_answer 或 stop，并在 uncertainties 中说明。
"""


FORMAT_CONTRACT_TEXT = """格式契约（必须逐条遵守；违反任一条会被门禁拒绝）：
1. 时间：所有字符串字段里的日期/时间，只能逐字复制账本行的 time 或 availability_time，
   或等于 cutoff；必须写成完整 ISO8601，形如 2026-01-02T08:00:00。
   禁止 HH:MM、HH:MM:SS、中文日期（如 2026年1月2日）、空格分隔、缺秒、只有日期、
   未来时间或自编时间。summary、verification_reason、claims[].text、rationale、
   item、next_check 等所有字符串字段都不得写 HH:MM；门禁会把 08:00 读成数字 08 和 00。
2. 数字：所有正文数字必须逐字复制账本行的 value；禁止差值、均值、范围、比值、
   四舍五入、单位换算、百分比换算。不要写账本中没有的数字，包括数量、次数、时间差。
   禁止用连字符/短横线连接两个数字表示区间；如需区间，写“A 到 B”或分成两句话。
   每个正文数字都要能在账本中找到原文；不要把示例里的数字写进报告。
   顶层 task_id、case_id、cutoff、landmark_hours 按输入原样复制，不受本条限制。
3. support：只在账本存在该 measure 的 evidence 行时输出；
   账本没有 pf_ratio 行时，不得用 po2/fio2 计算，必须省略该 support 项；
   宁可 support 为空数组，也不得添加账本没有的 measure。
4. unresolved 的 uncertainty 固定写法（每个未解冲突一条）：
   {"item":"conflict <group_id> on <variable> is unresolved",
    "reason":"conflict_unresolved",
    "missing_or_conflicting":[<该组全部 evidence_id>],
    "next_check":"query another <variable> measurement within cutoff"}
   item 必须逐字包含输入 group_id 和 variable；
   missing_or_conflicting 必须等于该组 evidence_ids 集合；
   next_check 不得含数字或时间。
5. 其他 uncertainty 的 next_check 也不得含数字或时间；只写 query ... within cutoff。
6. 输出前自检：逐字段扫描字符串，任何数字/日期/时间 token 若不能在账本或 cutoff 中找到原文，
   就删除或改写；不要把示例里的数字写进报告。
7. claim_type 词表（只能逐字取以下 7 个值）：
   observed_value、derived_value、change、support_intensity、conflict_statement、
   uncertainty_statement、summary_statement。
   变更类一律写 "change"；禁止 "change_statement"、"change event"、"change_record"
   或任何其他变体。写错词表会被门禁 B 拒绝。
8. state[].latest_value 与 support[].latest_value 必须逐字等于该 variable/measure
   在账本中 time 最新一行的 value 原文；不得计算、平均、差分、四舍五入或单位换算。
   如果无法确定最新行，不要输出该 state/support 项。

合成示例（不是患者数据，仅示范格式）：
A) 未解冲突：group_id="g-ex-3"，variable="spo2"，evidence_ids=["ex-5","ex-6"]。
   uncertainty 应写成：
   {"item":"conflict g-ex-3 on spo2 is unresolved",
    "reason":"conflict_unresolved",
    "missing_or_conflicting":["ex-5","ex-6"],
    "next_check":"query another spo2 measurement within cutoff"}
B) 时间与区间：账本有 time="2026-01-02T08:00:00"、value=10，
   以及 time="2026-01-02T12:00:00"、value=12。
   claim 只能写 "2026-01-02T08:00:00 到 2026-01-02T12:00:00，值从 10 到 12"；
   不得写 "08:00"、"2026年1月2日" 或 "10-12"。
"""


def public_case(case, rows, omitted=0):
    """The case view shown to the model.  No expected status, no scoring key."""
    by_id = {row["evidence_id"]: row for row in rows}
    groups = []
    for group in case["conflict_groups"]:
        members = []
        for eid in group["evidence_ids"]:
            row = by_id.get(eid)
            if row is None:
                members.append({"evidence_id": eid, "missing_from_prompt": True})
                continue
            members.append({
                "evidence_id": eid,
                "variable": row["variable"],
                "value": row["value"],
                "unit": row["unit"],
                "time": row["time"],
                "availability_time": row["availability_time"],
                "provenance": row.get("provenance"),
                "specimen_tier": row.get("specimen_tier"),
                "arterial_confirmed": row.get("arterial_confirmed"),
                "validity": row.get("validity"),
            })
        groups.append({
            "group_id": group["group_id"],
            "variable": group["variable"],
            "evidence_ids": list(group["evidence_ids"]),
            "members": members,
        })
    payload = {
        "task_id": case["task_id"],
        "case_id": case["case_id"],
        "cutoff": case["cutoff"],
        "landmark_hours": case["landmark_hours"],
        "evidence": rows,
        "conflict_groups": groups,
    }
    if omitted:
        payload["ledger_note"] = (
            f"账本较长，只显示最近 {len(rows)} 条；另有 {omitted} 条较早证据未显示。"
            "不得引用未显示的证据。"
        )
    return payload


def build_user_content(case, rows, omitted=0):
    payload = public_case(case, rows, omitted)
    ledger = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                        separators=(",", ":"))
    assert "expected_status_programmatic" not in ledger
    return (
        "请完成一次呼吸证据复核。\n"
        f"截止时间：{case['cutoff']}\n"
        f"地标窗口：{case['landmark_hours']} 小时\n"
        "任务：整理近期呼吸状态与呼吸支持强度变化；逐条给出证据；"
        "列出证据冲突及处理；说明仍无法确认的内容；给出三态判断。\n\n"
        "病例与证据账本（JSON）：\n"
        f"{ledger}\n\n"
        f"{CONFLICT_CONTRACT_TEXT}\n\n"
        f"{FORMAT_CONTRACT_TEXT}\n\n"
        f"{SCHEMA_TEXT}\n"
        f"{TASK_SENTINEL}"
    )


def build_messages(case, rows, omitted=0):
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_content(case, rows, omitted)},
    ]


def count_tokens(tokenizer, messages):
    encoded = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        enable_thinking=False, return_dict=False,
    )
    return len(encoded)


def select_rows(case, tokenizer, max_prompt_tokens=MAX_PROMPT_TOKENS,
                allow_truncation=False):
    """Return (messages, rows, omitted, prompt_tokens).

    v4 defaults to no truncation: if the full prompt exceeds the budget, raise
    instead of dropping evidence rows.  `allow_truncation=True` is kept only for
    synthetic engineering checks.
    """
    all_rows = list(case["evidence"])
    conflict_ids = {eid for group in case["conflict_groups"]
                    for eid in group["evidence_ids"]}

    # Try the full ledger first.
    messages = build_messages(case, all_rows, 0)
    tokens = count_tokens(tokenizer, messages)
    if tokens <= max_prompt_tokens:
        assert TASK_SENTINEL in messages[-1]["content"]
        return messages, all_rows, 0, tokens

    if not allow_truncation:
        raise RuntimeError("prompt_budget_exceeded_no_truncation_allowed")

    # Synthetic-only path: drop oldest non-conflict rows.
    keep = list(all_rows)
    while len(keep) > len(conflict_ids):
        drop = next((row for row in keep if row["evidence_id"] not in conflict_ids), None)
        if drop is None:
            break
        keep = [row for row in keep if row["evidence_id"] != drop["evidence_id"]]
        omitted = len(all_rows) - len(keep)
        messages = build_messages(case, keep, omitted)
        tokens = count_tokens(tokenizer, messages)
        if tokens <= max_prompt_tokens:
            assert TASK_SENTINEL in messages[-1]["content"]
            return messages, keep, omitted, tokens

    # If conflict rows alone exceed the budget, keep the most recent conflict rows;
    # this is a hard failure rather than a silent instruction truncation.
    raise RuntimeError("prompt_budget_exceeded_even_with_conflict_rows")


def extract_json(text):
    """First balanced JSON object, tolerating one code fence and prose."""
    if not isinstance(text, str):
        return None
    candidates = []
    fence = text.find("```")
    if fence >= 0:
        body = text[fence + 3:]
        if body.startswith("json"):
            body = body[4:]
        end = body.find("```")
        if end >= 0:
            candidates.append(body[:end])
    candidates.append(text)
    for candidate in candidates:
        for start, stop in _object_spans(candidate):
            try:
                parsed = json.loads(candidate[start:stop])
            except ValueError:
                continue
            if isinstance(parsed, dict):
                return parsed
    return None


def _object_spans(text):
    spans, start, depth, in_string, escaped = [], None, 0, False, False
    for index, char in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            if depth == 0:
                start = index
            depth += 1
        elif char == "}":
            if depth:
                depth -= 1
                if depth == 0:
                    spans.append((start, index + 1))
    return spans