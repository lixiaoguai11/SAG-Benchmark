"""Context Relevance aligned with GraphRAG-Benchmark/Evaluation/metrics/context_relevance.py.

Each context is independently rated twice (0-2 scale), converted to 0-1, then averaged.
No context chunking — the full context is passed to the LLM in a single call, matching
the authoritative implementation.

Unlike the reference, a sample whose ratings all fail raises instead of yielding NaN,
so the sample is recorded as failed rather than aborting the run.
"""

import json
from typing import Any

from crud_judge.chat import LLMMessage, LLMRole
from crud_judge import prompts
from crud_judge.parser import parse_with_fallbacks
from crud_judge.chat import LLMError, LLMResponseError, ValidationError


async def compute_context_relevance(
    question: str,
    contexts: str | list[str],
    llm: Any,
    return_intermediate: bool = False,
) -> float | tuple[float, dict[str, Any]]:
    """Compute context relevance for one sample.

    With ``return_intermediate=True`` returns ``(score, intermediate)`` where
    ``intermediate`` is ``{"ratings": [...]}`` holding the two independent
    0-2 LLM ratings (or ``null`` when a rating was unusable).
    """
    if isinstance(contexts, list):
        context_str = "\n".join(contexts)
    elif isinstance(contexts, str):
        context_str = contexts
    else:
        raise ValueError("contexts must be a list of strings or a single string.")

    if not question.strip() or not context_str.strip():
        intermediate = {"ratings": []}
        return (0.0, intermediate) if return_intermediate else 0.0

    if context_str.strip() == question.strip() or context_str.strip() in question:
        intermediate = {"ratings": []}
        return (0.0, intermediate) if return_intermediate else 0.0

    prompt = prompts.CONTEXT_RELEVANCE_PROMPT.format(
        question=question,
        context=context_str,
    )

    rating1 = await _get_llm_rating(prompt, llm)
    rating2 = await _get_llm_rating(prompt, llm)

    valid_ratings = [r for r in [rating1, rating2] if r is not None]
    if len(valid_ratings) < 2:
        # 两份评分是同一提示词的两次独立抽样。只拿到一份时，下面的平均会把这个
        # 单次读数当最终分写进结果文件，与「两次平均」的口径对不上。
        raise LLMResponseError(
            f"Context relevance got {len(valid_ratings)}/2 usable ratings; "
            "the metric is defined as the mean of two independent ratings"
        )
    score = sum(r / 2 for r in valid_ratings) / len(valid_ratings)
    intermediate = {"ratings": [rating1, rating2]}
    return (score, intermediate) if return_intermediate else score


async def _get_llm_rating(prompt: str, llm: Any) -> float | None:
    """取一次评分。模型答得出但内容不可解析时返回 None，让上层重试另一次抽样。

    只有 LLM 侧的失败（调用报错、响应不合输出契约）才算「这次评分不可用」。
    其余异常——拼错参数、代码 bug——原样上抛，不伪装成一次失败的抽样。
    """
    try:
        response = await llm.chat(
            [LLMMessage(role=LLMRole.USER, content=prompt)],
            temperature=0.0,
            seed=42,
        )
        parsed = await parse_with_fallbacks(response.content)
        return _normalize_rating(parsed)
    except (LLMError, ValidationError):
        return None


def _normalize_rating(parsed: dict | list | str | None) -> float | None:
    if isinstance(parsed, dict):
        score = parsed.get("rating", parsed.get("score"))
        if _is_valid_rating(score):
            return float(score)

    if isinstance(parsed, list) and len(parsed) == 1:
        if _is_valid_rating(parsed[0]):
            return float(parsed[0])

    if isinstance(parsed, str):
        stripped = parsed.strip()
        try:
            data = json.loads(stripped)
            if isinstance(data, dict):
                score = data.get("rating", data.get("score"))
                if _is_valid_rating(score):
                    return float(score)
        except Exception:
            pass
        try:
            value = float(stripped)
            if _is_valid_rating(value):
                return value
        except ValueError:
            pass
        for token in stripped.split()[:8]:
            try:
                value = float(token)
                if _is_valid_rating(value):
                    return value
            except ValueError:
                continue
    return None


def _is_valid_rating(value: object) -> bool:
    try:
        ivalue = float(value)  # type: ignore[arg-type]
        return 0 <= ivalue <= 2
    except (TypeError, ValueError):
        return False
