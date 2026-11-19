"""离线给 agentic 终答 JSON 里的 final.answer 打 EM/F1，不调用任何模型。

答案归一化依次做四步：转小写；删掉 string.punctuation 里的标点；把整词 a/an/the
换成空格；按空白切开再用单个空格拼回。EM：归一化后的预测与任一 gold（答案加别名）
完全相等记 1，否则记 0。F1：归一化后按空白分词，对每个 gold 算 token 级 F1（重复
token 按出现次数计），取最大值；没有共同 token 时记 0。

用法：
    uv run python scripts/score_agentic_answers.py output/sag2/<run>/musique
    # 或任意多个目录一起比：
    uv run python scripts/score_agentic_answers.py dir1 dir2 --dataset musique
"""

import argparse
import json
from collections import Counter
from pathlib import Path
import re
import string
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from benchmark_data import DatasetLoader

ROOT = Path(__file__).resolve().parents[1]


def normalize_answer(text: str) -> str:
    lower = text.lower()
    no_punc = "".join(ch for ch in lower if ch not in set(string.punctuation))
    no_art = re.sub(r"\b(a|an|the)\b", " ", no_punc)
    return " ".join(no_art.split())


def em_one(golds: list[str], pred: str) -> float:
    p = normalize_answer(pred)
    return max(1.0 if normalize_answer(g) == p else 0.0 for g in golds) if golds else 0.0


def f1_one(gold: str, pred: str) -> float:
    g_tokens, p_tokens = normalize_answer(gold).split(), normalize_answer(pred).split()
    common = Counter(p_tokens) & Counter(g_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(p_tokens)
    recall = num_same / len(g_tokens)
    return 2 * precision * recall / (precision + recall)


def f1_many(golds: list[str], pred: str) -> float:
    return max((f1_one(g, pred) for g in golds), default=0.0)


def score_dir(run_dir: Path, dataset: str) -> dict:
    details = run_dir / "details.jsonl"
    if not details.is_file():
        raise FileNotFoundError(f"缺 details.jsonl: {details}")
    gold_by_id = {
        r["id"]: r.get("gold_answers", [])
        for r in DatasetLoader(dataset, ROOT / "dataset").get_question_records()
    }
    rows = [json.loads(line) for line in details.read_text().splitlines() if line.strip()]
    scored, no_field, empty = [], 0, 0
    for row in rows:
        final = row.get("final")
        if not isinstance(final, dict) or "answer" not in final:
            no_field += 1
            continue
        pred = final["answer"] if isinstance(final["answer"], str) else ""
        golds = gold_by_id.get(row["dataset_sample_id"], [])
        if not pred.strip():
            empty += 1
        scored.append(
            {
                "dataset_sample_id": row["dataset_sample_id"],
                "question": row["question"],
                "predicted_answer": pred,
                "gold_answers": golds,
                "exact_match": em_one(golds, pred),
                "f1": f1_many(golds, pred),
                "search_calls": row.get("search_calls"),
                "fallback": "fallback_rationale" in final,
            }
        )
    n = len(scored)
    metrics = {
        "exact_match": round(sum(s["exact_match"] for s in scored) / n, 4) if n else None,
        "f1": round(sum(s["f1"] for s in scored) / n, 4) if n else None,
    }
    return {
        "run_dir": str(run_dir),
        "dataset": dataset,
        "rows": len(rows),
        "scored": n,
        "missing_answer_field": no_field,
        "empty_answer": empty,
        "metrics": metrics,
        "by_search_calls": {
            k: {
                "count": len(g := [s for s in scored if s["search_calls"] == k]),
                "exact_match": round(sum(s["exact_match"] for s in g) / len(g), 4),
                "f1": round(sum(s["f1"] for s in g) / len(g), 4),
            }
            for k in sorted({s["search_calls"] for s in scored}, key=lambda x: (x is None, x))
        },
        "per_example": scored,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument("--dataset", default="musique")
    parser.add_argument(
        "--write", action="store_true", help="把汇总与逐题结果写进各目录的 qa_answer_metrics.json"
    )
    args = parser.parse_args()
    out = []
    for run_dir in args.run_dirs:
        result = score_dir(run_dir, args.dataset)
        if args.write:
            with open(run_dir / "qa_answer_metrics.json", "w", encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False, indent=1)
        result.pop("per_example")
        out.append(result)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
