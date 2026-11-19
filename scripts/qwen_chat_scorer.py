"""用本地 OpenAI 兼容 chat 模型替代 JEV 判分（--scorer qwen-chat）。

每个打分轮次发一个请求，带全部候选，要求模型输出 JSON 对象（candidate_id -> 0~1）。
state 的构造与 JevClient.score 的 inline 路径保持一致；检索侧不变，trace 的 stage
名仍叫 ``jev``。解析宽松、失败计数、不重试：解析失败的候选记 0.0。
mode="rank" 时模型改为输出按优劣排序的候选 id JSON 数组：m 个已列出的 id 中第 i 位得分
(m-i)/m，未列出的候选记 0.0 并计入解析失败。
"""

from __future__ import annotations

import copy
import json
import math
import re
import time
from pathlib import Path
from typing import Any

import aiohttp

from sag2 import CRITERIA, CRITERION, EVIDENCE_SCORE_NOTE, compact_json

MAX_TOKENS = 8192

_PAIR_PATTERN = re.compile(r'"(candidate_[^"]+)"\s*:\s*(-?\d+(?:\.\d+)?)(?=\s*[,}])')
_FENCE_PATTERN = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.DOTALL)
_ID_PATTERN = re.compile(r"""["'](candidate_[^"']+)["']""")

SYSTEM_PROMPT = (
    f"{CRITERION}\n\n"
    f"true: {CRITERIA['true']}\n"
    f"false: {CRITERIA['false']}\n\n"
    "Output format: output exactly one JSON object. Each key is a candidate id and each "
    "value is a number from 0 to 1 giving how well that candidate satisfies the true "
    "description. No explanation and no markdown."
)
USER_INSTRUCTION = (
    "Score every candidate above. Output only one JSON object that covers all candidate ids, "
    'for example {"candidate_1": 0.0}.'
)
RANK_SYSTEM_PROMPT = (
    f"{CRITERION}\n\n"
    f"true: {CRITERIA['true']}\n"
    f"false: {CRITERIA['false']}\n\n"
    "Output format: output exactly one JSON array. The array lists every candidate id exactly "
    "once, ordered from the candidate that best satisfies the true description to the one "
    "that least satisfies it; candidates that do not satisfy it still appear, after the "
    "others. No explanation and no markdown."
)
RANK_INSTRUCTION = (
    "Rank all {count} candidates above. Output only one JSON array that contains all {count} "
    "candidate ids, each exactly once, best first. Candidates that do not satisfy the true "
    "description must still be in the array, after the ones that do. "
    'For example ["candidate_1", "candidate_2"].'
)
MODES = ("score", "rank")


def _valid_score(value: Any) -> bool:
    return (
        type(value) in (int, float)
        and math.isfinite(value)
        and 0 <= value <= 1
    )


def _load_object(text: str) -> dict | None:
    """依次尝试：整体解析、从第一个 { 起 raw_decode、最外层花括号截取。"""
    try:
        value = json.loads(text)
        if isinstance(value, dict):
            return value
    except ValueError:
        pass
    start = text.find("{")
    if start < 0:
        return None
    try:
        value, _ = json.JSONDecoder().raw_decode(text[start:])
        if isinstance(value, dict):
            return value
    except ValueError:
        pass
    end = text.rfind("}")
    if end > start:
        try:
            value = json.loads(text[start : end + 1])
            if isinstance(value, dict):
                return value
        except ValueError:
            pass
    return None


def parse_scores(text: str, expected_keys: list[str]) -> tuple[dict[str, float], list[str]]:
    """从模型输出里取出 expected_keys 的分数，返回 (成功的键值, 失败的键)。"""
    text = text or ""
    fenced = _FENCE_PATTERN.search(text)
    if fenced:
        text = fenced.group(1)
    elif text.lstrip().startswith("```"):
        # 围栏未闭合（输出被截断）：只去掉开头一行
        text = text.lstrip().split("\n", 1)[-1]
    raw = _load_object(text)
    if raw is None:
        raw = {}
        for key, number in _PAIR_PATTERN.findall(text):
            raw.setdefault(key, float(number) if "." in number else int(number))
    scores: dict[str, float] = {}
    failed: list[str] = []
    for key in expected_keys:
        value = raw.get(key)
        if _valid_score(value):
            scores[key] = float(value)
        else:
            failed.append(key)
    return scores, failed


def parse_ranking(text: str, expected_keys: list[str]) -> tuple[dict[str, float], list[str]]:
    """从模型输出里取出候选排序并换算成分数，返回 (成功的键值, 失败的键)。

    所有能解出的数组（整体解析、每个 [/{ 处 raw_decode、dict 的 list 值）按解析出的
    expected id 数量取胜，并列时后解出者优先（模型倾向把最终答案放在最后）；正则结果
    也参与竞争但优先级最低，且优先取最后一个 [ 之后的片段。解出不含 list 值、且其后
    再无内容的 dict 时视为格式错误（模型退回了打分格式），全部记失败。
    """
    text = text or ""
    fences = _FENCE_PATTERN.findall(text)
    if fences:
        text = "\n".join(fences)
    elif text.lstrip().startswith("```"):
        text = text.lstrip().split("\n", 1)[-1]
    expected = set(expected_keys)

    def resolve(item: Any) -> str | None:
        if isinstance(item, dict):
            inner = item.get("candidate_id")
            item = inner if inner is not None else item.get("id")
        if isinstance(item, str) and item in expected:
            return item
        if isinstance(item, (str, int)) and not isinstance(item, bool):
            return f"candidate_{item}" if f"candidate_{item}" in expected else None
        return None

    def listed(items: Any) -> list[str]:
        seen: set[str] = set()
        order: list[str] = []
        for key in map(resolve, items):
            if key and key not in seen:
                seen.add(key)
                order.append(key)
        return order

    decoded: list[list[str]] = []
    dict_without_list = False

    def collect(value: Any, end: int) -> None:
        nonlocal dict_without_list
        if isinstance(value, list):
            decoded.append(listed(value))
        elif isinstance(value, dict):
            lists = [v for v in value.values() if isinstance(v, list)]
            if lists:
                decoded.extend(listed(v) for v in lists)
            elif not text[end:].strip():
                dict_without_list = True

    try:
        collect(json.loads(text), len(text))
    except (ValueError, RecursionError):
        pass
    decoder = json.JSONDecoder()
    for match in re.finditer(r"[\[{]", text):
        try:
            value, end = decoder.raw_decode(text, match.start())
        except (ValueError, RecursionError):
            continue
        collect(value, end)

    orders: list[list[str]] = []
    if not dict_without_list:
        orders.append(listed(_ID_PATTERN.findall(text)))
        start = text.rfind("[")
        orders.append(listed(_ID_PATTERN.findall(text[start:] if start >= 0 else text)))
    orders.extend(decoded)

    best: list[str] = []
    for order in orders:
        if len(order) >= len(best):
            best = order
    m = len(best)
    scores = {key: (m - i) / m for i, key in enumerate(best)}
    failed = [key for key in expected_keys if key not in scores]
    return scores, failed


class QwenChatScorer:
    """与 JevClient 同形的打分器：score(query, candidates, evidence, **kwargs)。"""

    def __init__(
        self,
        session: aiohttp.ClientSession,
        base_url: str,
        model: str,
        api_key: str,
        *,
        directory: Path | None = None,
        max_tokens: int = MAX_TOKENS,
        mode: str = "score",
    ):
        if mode not in MODES:
            raise ValueError(f"mode 必须是 {MODES} 之一：{mode!r}")
        self.mode = mode
        self.session = session
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.max_tokens = max_tokens
        self.directory = Path(directory) if directory is not None else None
        self._round = 0

    def for_question(self, directory: Path) -> "QwenChatScorer":
        """共享 session 与配置、独立目录和轮次计数器的副本（每题一个实例）。"""
        clone = copy.copy(self)
        clone.directory = Path(directory)
        clone._round = 0
        return clone

    def _write(self, name: str, data: dict) -> None:
        if self.directory is None:
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        (self.directory / name).write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    @staticmethod
    def _state(query: str, evidence: list[dict], context: dict | None) -> str:
        state_data = {
            "original_question": context["original_question"] if context is not None else query,
            "previously_retrieved_evidence": [
                {
                    "title": c["title"],
                    "passage": c["content"],
                    **({"heading": c["heading"]} if c.get("heading") else {}),
                    **(
                        {"previous_jev_score": c["previous_jev_score"]}
                        if "previous_jev_score" in c
                        else {}
                    ),
                }
                for c in evidence
            ],
        }
        if context is not None and context["search_history"]:
            combined = {c["id"]: c for c in [*context["evidence"], *evidence]}
            state_data["current_search_query"] = query
            state_data["retrieval_history"] = context["search_history"]
            state_data["previous_decisions"] = context["previous_decisions"]
            state_data["history_note"] = "Earlier decisions are tentative search reasoning. Ground facts in the source passages; evaluate each candidate against the complete original question."
            state_data["previously_retrieved_evidence"] = [
                {"passage_id": c["id"], "title": c["title"], "passage": c["content"],
                 **({"heading": c["heading"]} if c.get("heading") else {})}
                for c in combined.values()
            ]
        if any("previous_jev_score" in c for c in evidence):
            state_data["evidence_score_note"] = EVIDENCE_SCORE_NOTE
        return compact_json(state_data)

    def _messages(self, state: str, candidates: list[dict]) -> list[dict]:
        lines = []
        for candidate in candidates:
            row = {
                "candidate_id": f"candidate_{candidate['id']}",
                "title": candidate["title"],
                **({"heading": candidate["heading"]} if candidate.get("heading") else {}),
                "passage": candidate["content"],
            }
            lines.append(compact_json(row))
        rank = self.mode == "rank"
        instruction = RANK_INSTRUCTION.format(count=len(candidates)) if rank else USER_INSTRUCTION
        user = f"STATE:\n{state}\n\nCANDIDATES:\n" + "\n".join(lines) + f"\n\n{instruction}"
        return [
            {"role": "system", "content": RANK_SYSTEM_PROMPT if rank else SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ]

    async def score(
        self,
        query: str,
        candidates: list[dict],
        evidence: list[dict] | None = None,
        *,
        context: dict | None = None,
        **kwargs: Any,
    ) -> tuple[list[dict], dict]:
        if not candidates:
            return [], {
                "requests": 0,
                "judgments": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "provider_cost_usd": None,
                "batches": [],
            }
        state = self._state(query, evidence or [], context)
        payload = {
            "model": self.model,
            "messages": self._messages(state, candidates),
            "temperature": 0,
            "max_tokens": self.max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        label = f"round_{self._round:02d}"
        self._round += 1
        self._write(f"{label}.request.json", payload)
        started = time.perf_counter()
        async with self.session.post(
            f"{self.base_url}/chat/completions",
            json=payload,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
        ) as response:
            status = response.status
            text = await response.text(errors="replace")
        seconds = time.perf_counter() - started
        try:
            body: Any = json.loads(text)
        except ValueError:
            body = text
        self._write(
            f"{label}.response.json", {"status": status, "seconds": seconds, "body": body}
        )
        if status != 200:
            raise RuntimeError(f"Qwen chat scorer HTTP {status}: {text[:200]}")

        data = body if isinstance(body, dict) else {}
        choice = (data.get("choices") or [{}])[0] if isinstance(data.get("choices"), list) else {}
        choice = choice if isinstance(choice, dict) else {}
        message = choice.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        keys = [f"candidate_{c['id']}" for c in candidates]
        if isinstance(content, str) and content.strip():
            parse = parse_ranking if self.mode == "rank" else parse_scores
            scores, failed = parse(content, keys)
        else:
            scores, failed = {}, list(keys)
        usage_raw = data.get("usage")
        usage_missing = not isinstance(usage_raw, dict)
        usage_raw = {} if usage_missing else usage_raw
        input_tokens = int(usage_raw.get("prompt_tokens") or 0)
        output_tokens = int(usage_raw.get("completion_tokens") or 0)
        detail = {
            "model": data.get("model") or self.model,
            "candidate_count": len(candidates),
            "parse_failures": len(failed),
            "failed_ids": failed,
            "finish_reason": choice.get("finish_reason"),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": int(usage_raw.get("total_tokens") or (input_tokens + output_tokens)),
            "seconds": seconds,
        }
        if usage_missing:
            detail["usage_missing"] = True
        return [
            {**candidate, "jev_score": scores.get(key, 0.0), "jev_model": self.model}
            for candidate, key in zip(candidates, keys)
        ], {
            "requests": 1,
            "judgments": len(candidates),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "provider_cost_usd": None,
            "batches": [detail],
        }
