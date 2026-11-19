"""Rerank engines (local weights or an HTTP /rerank service) and the scoring adapter used by Local SAG2."""

import asyncio
import hashlib
import importlib
import inspect
import json
import math
import os
from pathlib import Path
import sys
import time

import aiohttp

from model_api import write_json
from sag2 import CRITERION, EVIDENCE_SCORE_NOTE, compact_json

STANDARD_INSTRUCTION = "Given a web search query, retrieve relevant passages that answer the query."
QWEN_PREFIX = '<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
QWEN_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


class LocalReranker:
    def __init__(self, path: Path, model: str, backend: str, device: str, batch_size: int):
        self.path = path.resolve(strict=True)
        self.model, self.backend, self.batch_size = model, backend, batch_size
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        hashes = {}
        for file in sorted(self.path.rglob("*")):
            if (
                file.is_file()
                and file.suffix in (".safetensors", ".json", ".py", ".txt", ".jinja")
                and "__pycache__" not in file.parts
            ):
                with file.open("rb") as stream:
                    hashes[str(file.relative_to(self.path))] = hashlib.file_digest(
                        stream, "sha256"
                    ).hexdigest()
        if not any(name.endswith(".safetensors") for name in hashes):
            raise ValueError("Local model directory contains no safetensors weights")
        self.lock = asyncio.Lock()
        if backend == "mlx":
            if model != "jina":
                raise ValueError("The MLX backend supports the official Jina model only")
            import mlx.core as mx

            sys.path.insert(0, str(self.path))
            self.module = importlib.import_module("rerank")
            if Path(self.module.__file__).resolve() != self.path / "rerank.py":
                raise ValueError("Another rerank module is already loaded; use a fresh process")
            mx.set_default_device(mx.gpu)
            self.engine = self.module.MLXReranker(model_path=str(self.path))
            # Keep the full SAG2 evidence context; the official default truncates it.
            self.engine.max_query_length = self.engine.max_length
            self.device = str(mx.default_device())
        else:
            import torch
            from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

            self.torch = torch
            self.device = (
                device
                if device != "auto"
                else (
                    "cuda"
                    if torch.cuda.is_available()
                    else "mps"
                    if torch.backends.mps.is_available()
                    else "cpu"
                )
            )
            self.tokenizer = AutoTokenizer.from_pretrained(
                str(self.path), local_files_only=True, padding_side="left"
            )
            loader = AutoModel if model == "jina" else AutoModelForCausalLM
            self.engine = (
                loader.from_pretrained(
                    str(self.path),
                    local_files_only=True,
                    trust_remote_code=model == "jina",
                    dtype=torch.float32 if self.device == "cpu" else torch.bfloat16,
                    attn_implementation="sdpa",
                )
                .to(self.device)
                .eval()
            )
            if model == "jina":
                self.engine._tokenizer = self.tokenizer
                self.module = importlib.import_module(type(self.engine).__module__)
            else:
                self.prefix = self.tokenizer.encode(QWEN_PREFIX, add_special_tokens=False)
                self.suffix = self.tokenizer.encode(QWEN_SUFFIX, add_special_tokens=False)
                self.no_id = self.tokenizer.convert_tokens_to_ids("no")
                self.yes_id = self.tokenizer.convert_tokens_to_ids("yes")
        self.config = {
            "model": model,
            "backend": backend,
            "device": self.device,
            "batch_size": batch_size,
            "model_files_sha256": hashes,
            "source_truncation": False,
        }

    def rank(self, query: str, documents: list[str], instruction: str) -> dict:
        if self.model == "jina":
            full_query = instruction + "\n\n" + query
            if self.backend == "mlx":
                processed_query, processed_docs, blocks = self.engine._make_blocks(
                    full_query, documents
                )
                if processed_query != full_query or processed_docs != documents:
                    raise ValueError(
                        "Jina input would be truncated; reduce candidate count or context"
                    )
                sizes = [
                    len(self.engine._tokenize_prompt(self.module._format_prompt(full_query, block)))
                    for block in blocks
                ]
                if max(sizes) > self.engine.max_length:
                    raise ValueError(
                        "Jina prompt exceeds the model context; source was not truncated"
                    )
                rows = self.engine.rerank(full_query, documents)
            else:
                prompt = self.module.format_docs_prompts_func(
                    full_query,
                    documents,
                    special_tokens=self.engine.special_tokens,
                    no_thinking=True,
                )
                encoded = self.tokenizer([prompt], return_tensors="pt", truncation=False).to(
                    self.device
                )
                sizes = [encoded["input_ids"].shape[1]]
                if sizes[0] > self.engine.config.max_position_embeddings:
                    raise ValueError(
                        "Jina prompt exceeds the model context; source was not truncated"
                    )
                with self.torch.inference_mode():
                    scores = self.engine(**encoded).scores.reshape(-1).float().cpu().tolist()
                rows = [{"index": i, "relevance_score": score} for i, score in enumerate(scores)]
            tokens = sum(sizes)
        else:
            texts = [
                f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {doc}"
                for doc in documents
            ]
            ids = [
                self.prefix + self.tokenizer.encode(text, add_special_tokens=False) + self.suffix
                for text in texts
            ]
            if any(len(row) > self.engine.config.max_position_embeddings for row in ids):
                raise ValueError("Qwen prompt exceeds the model context; source was not truncated")
            tokens, rows = sum(map(len, ids)), []
            for start in range(0, len(ids), self.batch_size):
                inputs = self.tokenizer.pad(
                    {"input_ids": ids[start : start + self.batch_size]},
                    padding=True,
                    return_tensors="pt",
                ).to(self.device)
                with self.torch.inference_mode():
                    logits = self.engine(**inputs, use_cache=False, logits_to_keep=1).logits[
                        :, -1, :
                    ]
                    scores = (
                        self.torch.softmax(logits[:, [self.no_id, self.yes_id]].float(), dim=-1)[
                            :, 1
                        ]
                        .cpu()
                        .tolist()
                    )
                rows.extend(
                    {"index": start + i, "relevance_score": score} for i, score in enumerate(scores)
                )
        return {
            "model": f"local/{self.model}/{self.backend}",
            "results": rows,
            "usage": {"input_tokens": tokens, "output_tokens": 0},
        }


class ContextLengthExceeded(ValueError):
    """The /rerank service rejected the request for exceeding its context window."""


class HttpReranker:
    """Score documents through a vLLM-style /rerank endpoint.

    The service applies no chat template of its own and ignores the request's
    ``instruction`` field, so the Qwen3 yes/no template is assembled here and
    shipped as the literal query/document text (verified against
    ``root/tokenize`` in ``connect``).
    """

    model = "qwen"
    backend = "http"

    def __init__(self, session, endpoint: str, served_model: str, api_key: str, max_in_flight: int):
        self.session = session
        self.endpoint = endpoint
        self.served_model = served_model
        self.api_key = api_key
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.max_model_len = None
        self.config = {}
        self.lock = asyncio.Semaphore(max_in_flight)

    @classmethod
    async def connect(
        cls, session, endpoint: str, served_model: str, api_key: str, max_in_flight: int
    ) -> "HttpReranker":
        if not endpoint.endswith("/rerank"):
            raise ValueError(f"The rerank endpoint must end with /rerank: {endpoint}")
        instance = cls(session, endpoint, served_model, api_key, max_in_flight)
        root = endpoint[: -len("/rerank")]
        if root.endswith("/v1"):
            root = root[: -len("/v1")]
        async with session.get(f"{root}/v1/models", headers=instance.headers) as response:
            response.raise_for_status()
            models = (await response.json())["data"]
        served = next((m for m in models if m.get("id") == served_model), None)
        if served is None:
            raise ValueError(
                f"{root}/v1/models does not list the served model {served_model}; "
                f"available: {[m.get('id') for m in models]}"
            )
        async with session.get(f"{root}/version", headers=instance.headers) as response:
            response.raise_for_status()
            version = (await response.json())["version"]
        instance.max_model_len = served.get("max_model_len")
        instance.config = {
            "model": "qwen",
            "backend": "http",
            "endpoint": endpoint,
            "served_model": served_model,
            "served_root": served.get("root"),
            "max_model_len": instance.max_model_len,
            "server_version": f"vllm {version}",
            "prompt_format": (
                "qwen3-reranker yes/no; client-side prefix/suffix; "
                "server instruction field not used"
            ),
            "source_truncation": False,
            "context_overflow": "drop_trailing_evidence",
        }
        await instance.self_check(root)
        return instance

    async def _post(self, url: str, payload: dict) -> dict:
        for attempt in range(1, 7):
            status, raw, error = None, None, None
            try:
                async with self.session.post(url, json=payload, headers=self.headers) as response:
                    status = response.status
                    raw = await response.text()
            except (TimeoutError, aiohttp.ClientConnectionError) as exc:
                error = type(exc).__name__
            if status == 200:
                return json.loads(raw)
            if status == 400 and "maximum context length" in raw:
                raise ContextLengthExceeded(raw)
            retryable = error is not None or status in (408, 429, 500, 502, 503, 504)
            if not retryable or attempt == 6:
                raise RuntimeError(f"Rerank request failed: HTTP {status}, {error}; body: {raw}")
            await asyncio.sleep(min(30, 2**attempt))
        raise RuntimeError("unreachable")

    async def self_check(self, root: str) -> None:
        query = "What is the capital of France?"
        documents = [
            "Paris is the capital and largest city of France.",
            "Bananas are rich in potassium.",
        ]
        response = await self.rank(query, documents, STANDARD_INSTRUCTION)
        scores = {row["index"]: row["relevance_score"] for row in response["results"]}
        single = await self.rank(query, documents[:1], STANDARD_INSTRUCTION)
        async with self.session.post(
            f"{root}/tokenize",
            headers=self.headers,
            json={
                "model": self.served_model,
                "prompt": QWEN_PREFIX
                + f"<Instruct>: {STANDARD_INSTRUCTION}\n<Query>: {query}\n"
                + f"<Document>: {documents[0]}"
                + QWEN_SUFFIX,
                "add_special_tokens": False,
            },
        ) as response:
            response.raise_for_status()
            expected = len((await response.json())["tokens"])
        if not (scores[0] > 0.5 and scores[1] < 0.5 and single["usage"]["input_tokens"] == expected):
            raise ValueError(
                "服务端模板配置变了：self_check 分数或 token 数与客户端模板不一致"
                f"（Paris={scores[0]}, banana={scores[1]}, "
                f"prompt_tokens={single['usage']['input_tokens']}, tokenize={expected}）"
            )

    async def rank(self, query: str, documents: list[str], instruction: str) -> dict:
        payload = {
            "model": self.served_model,
            "query": QWEN_PREFIX + f"<Instruct>: {instruction}\n<Query>: {query}\n",
            "documents": [f"<Document>: {d}{QWEN_SUFFIX}" for d in documents],
            "top_n": len(documents),
            "return_documents": False,
        }
        data = await self._post(self.endpoint, payload)
        if data.get("model") != self.served_model:
            raise ValueError(
                f"Rerank service returned model {data.get('model')!r}, expected {self.served_model!r}"
            )
        rows = data["results"]
        if len(rows) != len(documents) or {r["index"] for r in rows} != set(range(len(documents))):
            raise ValueError("Rerank service returned incomplete results")
        return {
            "model": f"http/{self.served_model}",
            "results": rows,
            "usage": {"input_tokens": data["usage"]["prompt_tokens"], "output_tokens": 0},
        }


class LocalScorer:
    def __init__(self, engine: "LocalReranker | HttpReranker", directory: Path, protocol: str = "sag2"):
        self.engine, self.directory, self.protocol = engine, directory, protocol

    async def score(self, query: str, candidates: list[dict], evidence: list[dict]):
        instruction = CRITERION if self.protocol == "sag2" else STANDARD_INSTRUCTION
        kept = list(evidence) if self.protocol == "sag2" else []
        dropped = 0
        documents = [c["title"] + "\n" + c["content"] for c in candidates]
        while True:
            if self.protocol == "sag2":
                state = {
                    "original_question": query,
                    "previously_retrieved_evidence": [
                        {
                            "title": c["title"],
                            "passage": c["content"],
                            **(
                                {"previous_jev_score": c["previous_jev_score"]}
                                if "previous_jev_score" in c
                                else {}
                            ),
                        }
                        for c in kept
                    ],
                }
                if any("previous_jev_score" in c for c in kept):
                    state["evidence_score_note"] = EVIDENCE_SCORE_NOTE
                request_query = compact_json(state)
            else:
                request_query = query
            request = {
                "query": request_query,
                "instruction": instruction,
                "documents": documents,
                "model": self.engine.config,
            }
            digest = hashlib.sha256(compact_json(request).encode()).hexdigest()
            path = self.directory / f"{digest}.json"
            async with self.engine.lock:
                reused = path.exists()
                if reused:
                    response = json.loads(path.read_text())["response"]
                    overflow = False
                else:
                    overflow_marker = path.with_suffix(".overflow.json")
                    if overflow_marker.exists():
                        response, overflow = None, True
                    else:
                        write_json(path.with_suffix(".request.json"), request)
                        start = time.perf_counter()
                        try:
                            if inspect.iscoroutinefunction(self.engine.rank):
                                response = await self.engine.rank(
                                    request_query, documents, instruction
                                )
                            else:
                                response = await asyncio.to_thread(
                                    self.engine.rank, request_query, documents, instruction
                                )
                            write_json(
                                path, {"response": response, "seconds": time.perf_counter() - start}
                            )
                            overflow = False
                        except ContextLengthExceeded as error:
                            write_json(
                                overflow_marker,
                                {
                                    "error": "maximum context length",
                                    "detail": str(error),
                                    "evidence_kept": len(kept),
                                },
                            )
                            overflow = True
            if not overflow:
                break
            if not kept:
                raise ContextLengthExceeded(
                    "Query without evidence still exceeds the reranker context window"
                )
            kept.pop()
            dropped += 1
        rows = response["results"]
        if len(rows) != len(candidates) or {r["index"] for r in rows} != set(
            range(len(candidates))
        ):
            raise ValueError("Local reranker result indices do not match the candidate list")
        scores = {}
        for row in rows:
            score = row["relevance_score"]
            minimum = -1 if self.engine.model == "jina" else 0
            if (
                type(score) not in (int, float)
                or not math.isfinite(score)
                or not minimum <= score <= 1
            ):
                raise ValueError("Invalid local reranker score")
            scores[row["index"]] = (score + 1) / 2 if self.engine.model == "jina" else score
        detail = {
            "model": response["model"],
            "candidate_count": len(candidates),
            "reused": reused,
            **response["usage"],
        }
        if dropped:
            detail["evidence_dropped"] = dropped
        return [
            dict(c, jev_score=scores[i], jev_model=response["model"])
            for i, c in enumerate(candidates)
        ], {
            "requests": 1,
            "judgments": len(candidates),
            "batches": [detail],
            **response["usage"],
        }
