"""Collect per-tier index/evaluation results of the EnterpriseRAG scaling study into one table."""

import argparse
import csv
import json
import math
from pathlib import Path

import sag2_common

ROOT = Path(__file__).resolve().parents[1]
TIERS_DIR = ROOT / "output/enterprise/tiers"
SIZES_FILE = ROOT / "datasets_enterprise_frozen/tier_sizes.json"
KS = sag2_common.K_LIST


def eval_wall_seconds(status_path):
    seconds = {}
    for line in status_path.read_text().splitlines():
        row = json.loads(line)
        if row.get("phase") == "evaluate" and row.get("status") == "ok":
            seconds[row["tier"]] = row["seconds"]
    return seconds


def tier_row(size, wall, tiers_dir=TIERS_DIR, anchor=None):
    tier_dir = tiers_dir / str(size)
    index_path = tier_dir / "index/summary.json"
    eval_dir = tier_dir / "evaluation"
    anchored = False
    if not index_path.is_file() and anchor is not None and anchor["tier"] == size:
        index_path = anchor["index_summary"]
        eval_dir = anchor["evaluation_dir"]
        anchored = True
    index = json.loads(index_path.read_text())
    evaluation = json.loads((eval_dir / "summary.json").read_text())
    if evaluation["phase"] != "complete":
        raise ValueError(f"tier {size}: evaluation {evaluation['phase']}")
    elapsed = [
        json.loads(path.read_text())["elapsed_ms"]
        for path in sorted(eval_dir.glob("qst_*.json"))
        if not path.name.endswith(".error.json")
    ]
    # wall-clock 取自本档自己那次运行，避免 status.jsonl 里更早的同档记录覆盖锚点。
    wall_seconds = (
        round(evaluation.get("seconds_this_invocation", 0) or 0, 1) if anchored else wall.get(size)
    )
    recall = evaluation["by_category"]["overall"]["recall"]
    jev = evaluation["jev"]
    cost = evaluation["reported_cost_usd"]
    row = {
        "tier": size,
        "indexed_documents": index["indexed_documents"],
        "index_chunks": index["index_chunks"],
        "index_mb": round(index["index_bytes"] / 2**20, 1),
        "build_seconds": index["build_seconds"],
        "eval_wall_seconds": wall_seconds,
        "questions": len(elapsed),
        "mean_question_seconds": round(sum(elapsed) / len(elapsed) / 1000, 2),
        "jev_requests": jev["requests"],
        "jev_judgments": jev["judgments"],
        "input_tokens": jev["input_tokens"],
        "output_tokens": jev["output_tokens"],
        "cost_usd": None if cost is None else round(cost, 4),
        "models": ",".join(evaluation["actual_models"]),
    }
    for method in ("sag2", "bm25"):
        for k in KS:
            row[f"{method}_R@{k}"] = round(100 * recall[method][f"Recall@{k}"], 2)
    return row


def slope_per_doubling(rows, key):
    xs = [math.log2(row["tier"]) for row in rows]
    ys = [row[key] for row in rows]
    mean_x, mean_y = sum(xs) / len(xs), sum(ys) / len(ys)
    return sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / sum(
        (x - mean_x) ** 2 for x in xs
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=TIERS_DIR / "scaling_summary.csv")
    parser.add_argument("--tiers-dir", type=Path, default=TIERS_DIR)
    parser.add_argument("--status-file", type=Path, default=TIERS_DIR / "status.jsonl")
    parser.add_argument(
        "--anchor-tier",
        type=int,
        default=None,
        help="Tier whose result comes from an already-finished full-corpus run",
    )
    parser.add_argument("--anchor-index-summary", type=Path, default=None)
    parser.add_argument("--anchor-evaluation-dir", type=Path, default=None)
    args = parser.parse_args()
    if args.anchor_tier is not None and (
        args.anchor_index_summary is None or args.anchor_evaluation_dir is None
    ):
        parser.error("--anchor-tier needs --anchor-index-summary and --anchor-evaluation-dir")
    anchor = (
        {
            "tier": args.anchor_tier,
            "index_summary": args.anchor_index_summary,
            "evaluation_dir": args.anchor_evaluation_dir,
        }
        if args.anchor_tier is not None
        else None
    )
    sizes = json.loads(SIZES_FILE.read_text())
    wall = eval_wall_seconds(args.status_file)
    rows, missing = [], []
    for size in sizes:
        try:
            rows.append(tier_row(size, wall, args.tiers_dir, anchor))
        except (FileNotFoundError, ValueError) as error:
            missing.append(f"{size}: {error}")
    with args.output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)}/{len(sizes)} tiers -> {args.output}")
    for line in missing:
        print("missing", line)
    keys = [
        "mean_question_seconds",
        "jev_requests",
        "input_tokens",
        "cost_usd",
        *(f"{m}_R@{k}" for m in ("sag2", "bm25") for k in KS),
    ]
    print("per doubling of tier size (least squares on log2 N):")
    for key in keys:
        if any(row[key] is None for row in rows):
            print(f"  {key}: not reported for every tier")
            continue
        print(f"  {key}: {slope_per_doubling(rows, key):+.4g}")


if __name__ == "__main__":
    main()
