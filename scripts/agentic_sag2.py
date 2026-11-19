"""Native API tool calling around SAG2; the model chooses searches and final ranking."""

from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import re
import time

from model_api import RequestJournal, write_json
from sag2 import compact_json, search_sag2

PROMPTS = Path(__file__).resolve().parents[1] / "prompts"


def bm25_search(index, query: str, candidate_k: int) -> dict:
    """纯 FTS5 BM25 检索：不扩展、不 JEV 评分、不重排，按 BM25 名次直接返回。"""
    started = time.perf_counter()
    expression = index.match_query(query)
    hits = index.retrieve(expression, set(), candidate_k) if expression else []
    candidates = [{**hit, "hop": 0, "fusion_score": 1 / (61 + i)} for i, hit in enumerate(hits)]
    return {
        "candidates": candidates,
        "baseline": candidates,
        "trace": [
            {
                "stage": "bm25",
                "hop": 0,
                "count": len(candidates),
                "candidate_ids": [c["id"] for c in candidates],
            }
        ],
        "jev_usage": {
            "requests": 0,
            "judgments": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "provider_cost_usd": 0.0,
            "batches": [],
        },
        "elapsed_ms": round((time.perf_counter() - started) * 1000),
        "algorithm": "BM25",
    }


def relation_state(value: dict, available: set[int]) -> dict:
    confirmed, unresolved = value["confirmed_relations"], value["unresolved_relations"]
    if not isinstance(confirmed, list) or not isinstance(unresolved, list):
        raise ValueError("Both relation fields must be lists")
    for link in confirmed:
        if not isinstance(link, dict) or set(link) != {
            "subject",
            "relation",
            "object",
            "evidence_ids",
        }:
            raise ValueError("Confirmed relations need subject, relation, object and evidence_ids")
        if any(
            not isinstance(link[k], str) or not link[k].strip()
            for k in ("subject", "relation", "object")
        ):
            raise ValueError(
                "Confirmed relations require nonempty subjects, relationships and objects"
            )
        ids = link["evidence_ids"]
        if not isinstance(ids, list) or not ids:
            raise ValueError("Confirmed relations must cite previously returned passage IDs")
        invalid = [i for i in ids if type(i) is not int or i not in available]
        if invalid:
            raise ValueError(
                "Confirmed relations must cite previously returned passage IDs; "
                f"these were never returned: {invalid}"
            )
    if any(not isinstance(v, str) or not v.strip() for v in unresolved):
        raise ValueError("Unresolved relations must be explicit nonempty questions")
    return {"confirmed_relations": confirmed, "unresolved_relations": unresolved}


def parse_tag_calls(content: str, schema: dict | None = None) -> list[dict]:
    """解析 Qwen 原生 <function>/<parameter> 标签形式的工具调用（无 tool_calls 字段时）。"""
    if schema is None:
        schema = json.loads((PROMPTS / "sag2_tool.json").read_text())
    text = content.strip()
    lines = text.splitlines()
    open_wrapper = "<" + "tool_call" + ">"
    close_wrapper = "</" + "tool_call" + ">"
    if len(lines) >= 2 and lines[0].strip() == open_wrapper and lines[-1].strip() == close_wrapper:
        text = "\n".join(lines[1:-1]).strip()
    array_params = {
        name for name, prop in schema.get("properties", {}).items() if prop.get("type") == "array"
    }
    calls = []
    for name, body in re.findall(r"<function=(\w+)>(.*?)</function>", text, re.S):
        arguments = {}
        for param, value in re.findall(r"<parameter=(\w+)>\n?(.*?)\n?</parameter>", body, re.S):
            arguments[param] = json.loads(value) if param in array_params else value
        calls.append({"name": name, "arguments": json.dumps(arguments), "call_id": None})
    return calls


class SAG2Tool:
    def __init__(self, index, jev, question: str, options: dict):
        self.index, self.jev, self.question, self.options = index, jev, question, options
        self.calls, self.decisions, self.evidence = [], [], {}

    async def call(self, arguments: str) -> dict:
        try:
            args = json.loads(arguments)
            if not isinstance(args, dict) or set(args) != {
                "query",
                "confirmed_relations",
                "unresolved_relations",
            }:
                raise ValueError("Expected query, confirmed_relations and unresolved_relations")
            if len(self.calls) >= self.options["max_tool_calls"]:
                raise ValueError("Search budget exhausted; rank the already retrieved passages")
            if not isinstance(args["query"], str) or not args["query"].strip():
                raise ValueError("query must be a nonempty string")
            if not self.calls and args["query"] != self.question:
                raise ValueError("The first query must match the original question exactly")
            state = relation_state(args, set(self.evidence))
        except (ValueError, TypeError, KeyError) as error:
            return {
                "error": str(error),
                "search_executed": False,
                "calls_remaining": self.options["max_tool_calls"] - len(self.calls),
            }
        # JEV 判分 state 随轮次增长会顶到本地 32k fit-check；证据窗口 40 篇 +
        # 超预算时按 40→20→0 降级重搜。
        self.decisions.append({"action": "search", "query": args["query"], **state})
        evidence_window = 40
        while True:
            context = {
                "original_question": self.question,
                "search_history": [
                    {"call": n, "query": c["query"], "top20_ids": [p["id"] for p in c["returned"]]}
                    for n, c in enumerate(self.calls, 1)
                ],
                "previous_decisions": deepcopy(self.decisions),
                # [-0:] 会取到全表，降级到底必须显式给空列表。
                "evidence": (
                    list(self.evidence.values())[-evidence_window:] if evidence_window else []
                ),
                **state,
            }
            try:
                if self.options.get("search_engine") == "bm25":
                    found = bm25_search(self.index, args["query"], self.options["candidate_k"])
                    break
                if self.options.get("search_engine") == "dense":
                    started = time.perf_counter()
                    hits = await self.options["dense_retriever"].retrieve(
                        args["query"], set(), self.options["candidate_k"]
                    )
                    candidates = [
                        {**hit, "hop": 0, "fusion_score": 1 / (61 + i)}
                        for i, hit in enumerate(hits)
                    ]
                    found = {
                        "candidates": candidates,
                        "baseline": candidates,
                        "trace": [{"stage": "dense", "hop": 0, "count": len(candidates),
                                   "candidate_ids": [c["id"] for c in candidates]}],
                        "jev_usage": {"requests": 0, "judgments": 0, "input_tokens": 0,
                                      "output_tokens": 0, "provider_cost_usd": 0.0,
                                      "batches": []},
                        "elapsed_ms": round((time.perf_counter() - started) * 1000),
                        "algorithm": "Dense RAG",
                    }
                    break
                found = await search_sag2(
                    self.index,
                    self.jev,
                    args["query"],
                    candidate_k=self.options["candidate_k"],
                    seed_k=self.options["seed_k"],
                    max_hops=self.options["max_hops"],
                    expansion_term_limit=self.options["expansion_term_limit"],
                    context=context,
                )
                break
            except ValueError as error:
                if "32000-token context budget" not in str(error) or evidence_window == 0:
                    raise
                evidence_window = 20 if evidence_window > 20 else 0
        returned = found["candidates"][: self.options["return_k"]]
        self.calls.append(
            {"query": args["query"], "context": context, "returned": returned, **found}
        )
        for passage in returned:
            self.evidence.setdefault(passage["id"], passage)
        return {
            "query": args["query"],
            "calls_used": len(self.calls),
            "calls_remaining": self.options["max_tool_calls"] - len(self.calls),
            **state,
            "relation_state_note": "Model-maintained source claims, not independently verified facts. Recheck them against returned text and update after reading these passages.",
            "passages": [
                {"id": p["id"], "title": p["title"], "text": p["content"], "rank": i,
                 **({"heading": p["heading"]} if p.get("heading") else {})}
                for i, p in enumerate(returned, 1)
            ],
        }


def agent_prompt(options: dict) -> str:
    prompt = (PROMPTS / "agentic_sag2.txt").read_text().strip()
    if options["max_tool_calls"] != 3:
        n = options["max_tool_calls"]
        prompt = prompt.replace("at most three times", f"at most {n} times").replace(
            "used three calls", f"used {n} calls"
        )
    if options["return_k"] != 20:
        prompt = prompt.replace("twenty passages", f"{options['return_k']} passages")
    if options["top_k"] != 10:
        prompt = prompt.replace(
            "exactly ten distinct IDs", f"exactly {options['top_k']} distinct IDs"
        )
    return prompt


def fallback_ranking(tool: "SAG2Tool", top_k: int) -> list[int]:
    """格式修正预算耗尽时的排序：按各次检索的融合名次取前 top_k 个不同片段。

    名次规则：片段在每个返回它的检索里记 1/(61+名次)，取各次检索中的最高
    分；同分按片段 id 升序。证据只来自模型已取回的片段，不含未取回内容。
    """
    best: dict[int, float] = {}
    for call in tool.calls:
        for rank, passage in enumerate(call["returned"], 1):
            score = 1 / (61 + rank)
            if score > best.get(passage["id"], 0):
                best[passage["id"]] = score
    return [pid for _, pid in sorted(((s, p) for p, s in best.items()), key=lambda x: (-x[0], x[1]))][:top_k]


async def run_agentic(
    index, jev, question: str, journal: RequestJournal, llm: dict, api_key: str, options: dict
) -> dict:
    started = time.perf_counter()
    tool = SAG2Tool(index, jev, question, options)
    schema = json.loads((PROMPTS / "sag2_tool.json").read_text())
    final_schema = json.loads((PROMPTS / "agentic_result.json").read_text())
    final_schema["properties"]["ranked_ids"].update(
        minItems=options["top_k"], maxItems=options["top_k"]
    )
    if options.get("search_engine") == "bm25":
        first_sentence = (
            f"Search the unmodified corpus with BM25 keyword ranking "
            f"(no expansion or reranking), returning up to {options['return_k']} raw passages. "
        )
    elif options.get("search_engine") == "dense":
        first_sentence = (
            f"Search the unmodified corpus with BGE cosine similarity ranking "
            f"(no expansion or reranking), returning up to {options['return_k']} raw passages. "
        )
    else:
        first_sentence = (
            f"Search the unmodified corpus with SAG2 ({options['max_hops']} expansion rounds), "
            f"returning up to {options['return_k']} raw passages. "
        )
    description = (
        first_sentence
        + "The first query must be the exact original question. After the first search, supply the complete updated relation state and target one specific unresolved relationship using grounded entity names. "
        f"Cite only previously returned passage IDs. At most {options['max_tool_calls']} searches may execute."
    )
    history = [
        {"role": "system", "content": agent_prompt(options)},
        {"role": "user", "content": question},
    ]
    trace = []
    endpoint = llm["base_url"].rstrip("/") + (
        "/responses" if llm["api"] == "responses" else "/chat/completions"
    )
    corrections = 0

    def finish_exhausted(reason: str, dropped: dict | None = None) -> dict:
        """校验/迭代预算耗尽时的收尾：不再整批中止。

        用该题已取回的证据按 SAG2 融合名次排出 ranked_ids，并在结果里记下
        被拒的最后答案；题目按正常行进 details.jsonl，跑完 1000 题后可逐题
        核查。一次检索都没成功时没有 baseline 可取，给空候选按 0 分行进。
        """
        ids = fallback_ranking(tool, options["top_k"])
        answer = dropped.get("answer") if isinstance(dropped, dict) else None
        final = {
            "answer": answer if isinstance(answer, str) else "",
            "ranked_ids": ids,
            "confirmed_relations": [],
            "unresolved_relations": [],
            "fallback_rationale": reason,
            **({"rejected_final": dropped} if dropped else {}),
        }
        write_json(
            journal.directory / "conversation.json",
            {"messages": history, "tool_trace": trace, "final": final},
        )
        return {
            "algorithm": "Agentic SAG2",
            "candidates": [tool.evidence[i] for i in ids] if tool.calls else [],
            "baseline": tool.calls[0]["baseline"] if tool.calls else [],
            "ranked_chunk_ids": ids,
            "final": final,
            "search_calls": len(tool.calls),
            "trace": tool.calls,
            "jev_usage": journal.summary("jev"),
            "llm_usage": journal.summary("llm"),
            "elapsed_ms": round((time.perf_counter() - started) * 1000),
        }

    for _ in range(options["max_tool_calls"] + 10):
        payload = {"model": llm["model"], "parallel_tool_calls": False}
        definition = {
            "name": "sag2_search",
            "description": description,
            "parameters": schema,
            "strict": True,
        }
        if llm["api"] == "responses":
            payload.update(
                input=history,
                store=False,
                include=["reasoning.encrypted_content"],
                tools=[{"type": "function", **definition}],
                text={
                    "format": {
                        "type": "json_schema",
                        "name": "retrieval_result",
                        "schema": final_schema,
                        "strict": True,
                    }
                },
            )
            if llm["reasoning_effort"] != "default":
                payload["reasoning"] = {"effort": llm["reasoning_effort"]}
        else:
            payload.update(
                messages=history,
                tools=[{"type": "function", "function": definition}],
                # Qwen 系列的 chat 接口默认开思考，会把输出预算耗在思考段上；
                # 由代码固定关闭，不提供命令行开关。
                chat_template_kwargs={"enable_thinking": False},
            )
            if llm["reasoning_effort"] != "default":
                payload["reasoning_effort"] = llm["reasoning_effort"]
        response = await journal.post("llm", endpoint, api_key, payload)
        if llm["api"] == "responses":
            if response.get("status") != "completed":
                raise ValueError(
                    f"LLM response incomplete: {response.get('status')}; inspect request journal"
                )
            output = response["output"]
            history.extend(output)
            calls = [item for item in output if item["type"] == "function_call"]
            final_text = "".join(
                part["text"]
                for item in output
                if item["type"] == "message"
                for part in item["content"]
                if part["type"] == "output_text"
            )
        else:
            choice = response["choices"][0]
            if choice["finish_reason"] not in ("stop", "tool_calls"):
                raise ValueError(
                    f"LLM response incomplete: {choice['finish_reason']}; inspect request journal"
                )
            message = choice["message"]
            final_text = message.get("content") or ""
            history.append(
                {
                    k: v
                    for k, v in message.items()
                    if k
                    in (
                        "role",
                        "content",
                        "tool_calls",
                        "reasoning_content",
                        "reasoning_details",
                        "refusal",
                    )
                }
            )
            calls = [
                {
                    "name": c["function"]["name"],
                    "arguments": c["function"]["arguments"],
                    "call_id": c["id"],
                }
                for c in message.get("tool_calls", [])
            ]
            if not calls and message.get("content"):
                calls = [
                    {**call, "call_id": f"tag-call-{len(trace) + i}"}
                    for i, call in enumerate(parse_tag_calls(final_text, schema))
                ]
        if not calls:
            final = problem = None
            try:
                final = json.loads(final_text)
            except ValueError:
                for brace in re.finditer(r"\{", final_text):
                    try:
                        parsed, _ = json.JSONDecoder().raw_decode(final_text, brace.start())
                    except ValueError:
                        continue
                    if isinstance(parsed, dict) and (
                        "ranked_ids" in parsed or "rank_ids" in parsed
                    ):
                        final = parsed
                        break
            # rank_ids 与 ranked_ids 视为同一键，统一成后者再校验。
            if isinstance(final, dict) and "rank_ids" in final and "ranked_ids" not in final:
                final["ranked_ids"] = final.pop("rank_ids")
            if not isinstance(final, dict) or "ranked_ids" not in final:
                problem = "the answer contained no JSON object with ranked_ids"
            else:
                ids = final["ranked_ids"]
                if not tool.calls or not isinstance(ids, list) or len(ids) != options["top_k"]:
                    problem = (
                        "Final output must rank the required number of retrieved passages "
                        "and call sag2_search at least once"
                    )
                elif any(type(i) is not int or i not in tool.evidence for i in ids) or len(
                    set(ids)
                ) != len(ids):
                    unretrieved = [i for i in ids if type(i) is not int or i not in tool.evidence]
                    repeated = [i for i, n in Counter(map(repr, ids)).items() if n > 1]
                    problem = (
                        "Final ranking contains duplicate or unretrieved passage IDs"
                        f" (unretrieved: {unretrieved}; duplicated: {repeated})"
                    )
                else:
                    if "answer" not in final or not isinstance(final["answer"], str):
                        problem = (
                            'the final JSON must include "answer": a string answering the '
                            'original question ("" only when no returned passage answers it)'
                        )
                    else:
                        try:
                            relation_state(final, set(tool.evidence))
                        except ValueError as error:
                            problem = str(error)
            if problem:
                if corrections >= 2:
                    return finish_exhausted(problem, final if isinstance(final, dict) else None)
                corrections += 1
                history.append(
                    {
                        "role": "user",
                        "content": f"Your final answer was rejected: {problem}. Resend the complete final JSON object with a string answer, exactly {options['top_k']} distinct ranked_ids chosen only from previously returned passage IDs, plus confirmed_relations and unresolved_relations.",
                    }
                )
                continue
            write_json(
                journal.directory / "conversation.json",
                {"messages": history, "tool_trace": trace, "final": final},
            )
            return {
                "algorithm": "Agentic SAG2",
                "candidates": [tool.evidence[i] for i in ids],
                "baseline": tool.calls[0]["baseline"],
                "ranked_chunk_ids": ids,
                "final": final,
                "search_calls": len(tool.calls),
                "trace": tool.calls,
                "jev_usage": journal.summary("jev"),
                "llm_usage": journal.summary("llm"),
                "elapsed_ms": round((time.perf_counter() - started) * 1000),
            }
        unknown = [c["name"] for c in calls if c["name"] != "sag2_search"]
        if unknown:
            if corrections >= 2:
                return finish_exhausted(f"unexpected tool kept being called: {unknown[0]}")
            corrections += 1
            if llm["api"] == "responses" or message.get("tool_calls"):
                for call in calls:
                    error_output = compact_json({"error": "unknown tool; only sag2_search exists"})
                    if llm["api"] == "responses":
                        history.append(
                            {
                                "type": "function_call_output",
                                "call_id": call["call_id"],
                                "output": error_output,
                            }
                        )
                    else:
                        history.append(
                            {
                                "role": "tool",
                                "tool_call_id": call["call_id"],
                                "content": error_output,
                            }
                        )
            history.append(
                {
                    "role": "user",
                    "content": f"Your previous message called an unknown tool {unknown[0]}; the only available tool is sag2_search. Either call sag2_search or output the final JSON object.",
                }
            )
            continue
        for call in calls:
            result = await tool.call(call["arguments"])
            trace.append({"call": call, "result": result})
            if llm["api"] == "responses":
                history.append(
                    {
                        "type": "function_call_output",
                        "call_id": call["call_id"],
                        "output": compact_json(result),
                    }
                )
            else:
                history.append(
                    {
                        "role": "tool",
                        "tool_call_id": call["call_id"],
                        "content": compact_json(result),
                    }
                )
        write_json(
            journal.directory / "conversation.json",
            {"messages": history, "tool_trace": trace},
        )
    # 迭代预算耗尽（模型反复调用被拒的检索仍没给出合格终答）：同校验
    # 预算耗尽一样按已取回证据行进，不中止整批。
    return finish_exhausted("agentic loop exhausted the tool-call and correction budget")
