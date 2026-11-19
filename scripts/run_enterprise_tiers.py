"""Drive the full 28-tier scaling study: build each tier index, then evaluate it.

Reads the frozen tier sizes from ``datasets_enterprise_frozen/tier_sizes.json`` and,
for every tier ``N``, runs:

1. ``build_enterprise_index.py --documents-jsonl output/enterprise/tiers/<N>/documents.jsonl``
   (reuses an existing sqlite index when the fingerprint matches);
2. ``run_enterprise.py --tier <N>`` (per-question resume: already-finished
   questions are not re-run);
3. with ``--with-unlabeled``, ``run_enterprise.py --tier <N> --unlabeled`` into
   ``<N>/evaluation_unlabeled``; skipped for a tier whose labeled evaluation failed.

Each tier is launched as a subprocess so one tier's failure cannot kill the
driver; the driver then continues with the next tier. Progress is appended to
``output/enterprise/tiers/driver.log`` and a per-tier machine-readable status
line goes to ``output/enterprise/tiers/status.jsonl``.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TIERS_DIR = ROOT / "output/enterprise/tiers"
PYTHON = sys.executable


def log(line):
    stamped = f"{datetime.now(UTC).isoformat()} {line}"
    print(stamped, flush=True)
    with (TIERS_DIR / "driver.log").open("a") as file:
        file.write(stamped + "\n")


def record(row):
    with (TIERS_DIR / "status.jsonl").open("a") as file:
        file.write(json.dumps(row) + "\n")


def run(cmd, log_path):
    with log_path.open("w") as file:
        return subprocess.run(cmd, stdout=file, stderr=subprocess.STDOUT).returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only",
        type=int,
        action="append",
        default=None,
        help="Only these tier sizes (default: all 28)",
    )
    parser.add_argument(
        "--skip-build",
        action="store_true",
        help="Assume tier indexes already exist; only run the evaluation",
    )
    parser.add_argument(
        "--skip-eval",
        action="store_true",
        help="Only build tier indexes; do not evaluate",
    )
    parser.add_argument(
        "--with-unlabeled",
        action="store_true",
        help=(
            "After each tier's labeled evaluation, also run run_enterprise.py --unlabeled "
            "into <N>/evaluation_unlabeled; skipped for a tier whose labeled evaluation "
            "failed"
        ),
    )
    parser.add_argument("--concurrency", type=int, default=10)
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=os.environ.get("SAG_ENTERPRISE_DIR") or None,
        help=(
            "Downloaded EnterpriseRAG-Bench directory, passed to both subprocesses "
            "(default: $SAG_ENTERPRISE_DIR)"
        ),
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=Path(os.getenv("SAG_ENV_FILE", ROOT / ".env")),
        help="Env file with JEV_API_KEY / JEV_BASE_URL / JEV_MODEL (passed to run_enterprise.py)",
    )
    parser.add_argument(
        "--chunk-policy",
        default=None,
        help="Chunk policy passed to build_enterprise_index.py (default: builder default)",
    )
    parser.add_argument(
        "--chunk-chars",
        type=int,
        default=None,
        help="Chunk size passed to build_enterprise_index.py (default: builder default)",
    )
    parser.add_argument(
        "--tokenizer",
        default=None,
        help="Tokenizer passed to build_enterprise_index.py (default: builder default)",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Where <N>/index and <N>/evaluation go (default: output/enterprise/tiers)",
    )
    parser.add_argument(
        "--index-cache-dir",
        type=Path,
        default=None,
        help="Directory for per-tier sqlite files (default: .cache/sag2)",
    )
    args = parser.parse_args()
    if args.dataset_dir is None:
        parser.error(
            "pass --dataset-dir or set SAG_ENTERPRISE_DIR to the downloaded "
            "EnterpriseRAG-Bench directory"
        )

    sizes = json.loads((ROOT / "datasets_enterprise_frozen/tier_sizes.json").read_text())
    if args.only is not None:
        unknown = set(args.only) - set(sizes)
        if unknown:
            parser.error(f"unknown tier sizes: {sorted(unknown)}")
        sizes = [size for size in sizes if size in set(args.only)]

    env = {**os.environ, "PYTHONPATH": str(ROOT / "scripts")}
    TIERS_DIR.mkdir(parents=True, exist_ok=True)
    output_root = args.output_root or TIERS_DIR
    index_cache_dir = args.index_cache_dir or ROOT / ".cache/sag2"
    output_root.mkdir(parents=True, exist_ok=True)
    index_cache_dir.mkdir(parents=True, exist_ok=True)
    variant = {
        "chunk_policy": args.chunk_policy,
        "chunk_chars": args.chunk_chars,
    }
    if args.tokenizer is not None:
        variant["tokenizer"] = args.tokenizer
    log(
        f"driver start: {len(sizes)} tiers, concurrency {args.concurrency}, "
        f"output {output_root}, index cache {index_cache_dir}, {variant}"
    )

    for size in sizes:
        tier_dir = output_root / str(size)
        manifest = TIERS_DIR / str(size) / "documents.jsonl"
        if not manifest.is_file():
            log(f"tier {size}: SKIP (no manifest {manifest})")
            record({"tier": size, "phase": "skip", "reason": "no manifest"})
            continue
        started = time.perf_counter()

        if not args.skip_build:
            cmd = [
                str(PYTHON),
                str(ROOT / "scripts/build_enterprise_index.py"),
                "--dataset-dir",
                str(args.dataset_dir),
                "--documents-jsonl",
                str(manifest),
                "--index-path",
                str(index_cache_dir / f"enterprise-tier-{size}.sqlite"),
                "--output-dir",
                str(tier_dir / "index"),
            ]
            if args.chunk_policy is not None:
                cmd += ["--chunk-policy", args.chunk_policy]
            if args.chunk_chars is not None:
                cmd += ["--chunk-chars", str(args.chunk_chars)]
            if args.tokenizer is not None:
                cmd += ["--tokenizer", args.tokenizer]
            code = subprocess.run(cmd, env=env).returncode
            if code != 0:
                log(f"tier {size}: BUILD FAILED (exit {code})")
                record({"tier": size, "phase": "build", "status": "failed", "exit": code, **variant})
                continue
            log(f"tier {size}: index ok ({time.perf_counter() - started:.0f}s)")
            record(
                {
                    "tier": size,
                    "phase": "build",
                    "status": "ok",
                    "seconds": round(time.perf_counter() - started, 1),
                    **variant,
                }
            )

        if args.skip_eval:
            continue

        runs = [("evaluate", "evaluation", [])]
        if args.with_unlabeled:
            runs.append(("evaluate_unlabeled", "evaluation_unlabeled", ["--unlabeled"]))
        labeled_failed = False
        for phase, directory, extra in runs:
            if phase == "evaluate_unlabeled" and labeled_failed:
                log(f"tier {size}: evaluation unlabeled skipped (labeled evaluation failed)")
                record(
                    {
                        "tier": size,
                        "phase": phase,
                        "status": "skipped",
                        "skipped": True,
                        "reason": "labeled evaluation failed",
                        **variant,
                    }
                )
                continue
            eval_started = time.perf_counter()
            cmd = [
                str(PYTHON),
                str(ROOT / "scripts/run_enterprise.py"),
                "--dataset-dir",
                str(args.dataset_dir),
                "--tier",
                str(size),
                "--index-summary",
                str(tier_dir / "index" / "summary.json"),
                "--output-dir",
                str(tier_dir / directory),
                "--concurrency",
                str(args.concurrency),
                "--env-file",
                str(args.env_file),
                *extra,
            ]
            code = run(cmd, tier_dir / f"{directory}.log")
            status = "ok" if code == 0 else "failed"
            labeled_failed = labeled_failed or (phase == "evaluate" and code != 0)
            log(
                f"tier {size}: {directory.replace('_', ' ')} {status} "
                f"({time.perf_counter() - eval_started:.0f}s)"
            )
            record(
                {
                    "tier": size,
                    "phase": phase,
                    "status": status,
                    "exit": code,
                    "seconds": round(time.perf_counter() - eval_started, 1),
                    **variant,
                }
            )

    log("driver done")


if __name__ == "__main__":
    sys.exit(main())
