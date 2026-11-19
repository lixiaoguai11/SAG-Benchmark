"""OpenAI 风格 chat 接口的最小客户端，供 CRUD 的答案生成和判分使用。

请求经 model_api.RequestJournal 发出：它按 sha256([endpoint, payload]) 把成功响应
落盘，重跑同一条请求直接复用，不重复付费。不依赖 openai SDK。

四个判分指标按 `llm.chat([LLMMessage(...)], temperature=0.0, seed=42)` 调用；这个签名和
LLMMessage / LLMRole / LLMResponse 这几个名字与原 SAG 项目（https://github.com/Zleap-AI/SAG）
的指标代码所用的一致。
temperature 用显式 `is None` 判断：0.0 是有效取值，用 `or` 会被默认值盖掉。
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from enum import Enum
from typing import Any


class LLMRole(str, Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


@dataclass(frozen=True)
class LLMMessage:
    role: LLMRole
    content: str


@dataclass(frozen=True)
class LLMResponse:
    content: str
    model: str


class LLMError(Exception):
    """调用失败：连接不上、HTTP 报错、响应结构不对。"""


class LLMResponseError(LLMError):
    """模型答了，但内容不满足指标要求的输出格式。"""


class ValidationError(LLMError):
    """入参或响应校验不通过。"""


class MetricResultError(Exception):
    """指标算不出来：缺必需输入，或结果不是有限数。"""


class ChatClient:
    """一个服务（answer / judge）的 chat 客户端，带并发上限。"""

    def __init__(
        self,
        journal: Any,
        service: str,
        base_url: str,
        model: str,
        api_key: str,
        *,
        max_concurrency: int,
        max_tokens: int | None = None,
        enable_thinking: bool | None = None,
    ):
        self.journal = journal
        self.service = service
        self.endpoint = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.api_key = api_key
        self.max_tokens = max_tokens
        self.enable_thinking = enable_thinking
        if max_concurrency < 1:
            raise ValueError(f"{service} max_concurrency must be at least 1")
        self.semaphore = asyncio.Semaphore(max_concurrency)

    async def chat(
        self,
        messages: list[LLMMessage],
        temperature: float | None = None,
        max_tokens: int | None = None,
        seed: int | None = None,
        **_: Any,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": m.role.value if isinstance(m.role, LLMRole) else str(m.role),
                 "content": m.content}
                for m in messages
            ],
        }
        if temperature is not None:
            payload["temperature"] = temperature
        effective_max_tokens = max_tokens if max_tokens is not None else self.max_tokens
        if effective_max_tokens is not None:
            payload["max_tokens"] = effective_max_tokens
        if seed is not None:
            payload["seed"] = seed
        if self.enable_thinking is not None:
            # Qwen 系列把开关放在 chat_template_kwargs 里；没显式配置就一个字段都不发，
            # 免得接口不认这个字段直接报 400。
            payload["chat_template_kwargs"] = {"enable_thinking": self.enable_thinking}
        async with self.semaphore:
            data = await self.journal.post(self.service, self.endpoint, self.api_key, payload)
        choices = data.get("choices") or []
        if not choices:
            raise LLMError(f"{self.service} response carries no choices: {str(data)[:200]}")
        content = (choices[0].get("message") or {}).get("content")
        if not isinstance(content, str):
            raise LLMError(
                f"{self.service} response has no message content: {str(choices[0])[:200]}"
            )
        return LLMResponse(content=content, model=data.get("model") or self.model)
