"""所有测试共用：不读仓库根目录的 .env，并清掉会改变脚本行为的环境变量。"""

import os

import pytest

CLEARED_NAMES = (
    "JEV_CONTEXT_BUDGET",
    "JEV_QUESTION_LIMIT",
    "JEV_COST_FIELD",
    "JEV_MAX_CONCURRENCY",
    "JEV_BASE_URL",
    "JEV_MODEL",
)
CLEARED_PREFIXES = ("ES_", "EMBEDDING_", "QWEN_", "LLM_", "RERANK_")


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch, tmp_path_factory):
    """SAG_ENV_FILE 指到一个不存在的文件：各脚本的 --env-file 默认值在构造 parser 时读它。"""
    missing = tmp_path_factory.mktemp("no-env") / "absent.env"
    monkeypatch.setenv("SAG_ENV_FILE", str(missing))
    for name in list(os.environ):
        if name in CLEARED_NAMES or name.startswith(CLEARED_PREFIXES):
            monkeypatch.delenv(name)
