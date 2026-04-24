from __future__ import annotations

import argparse
import csv
import json
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from pgda_script_common import resolve_from_project


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _parse_percent_levels(raw: str) -> list[int]:
    values = [item.strip() for item in raw.split(",") if item.strip()]
    if not values:
        raise ValueError("No percentage levels provided.")
    levels = [int(v) for v in values]
    for level in levels:
        if level < 1 or level > 100:
            raise ValueError(f"Level {level} is out of range; use 1..100.")
    return levels


def _load_json(path: Path) -> dict[str, object]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    return payload if isinstance(payload, dict) else {}


def _run_level(
    *,
    level: int,
    value: float,
    experiment_name: str,
    cmd: list[str],
    project_root: Path,
    sweep_root: Path,
    parameter: str,
) -> dict[str, object]:
    cmd_text = shlex.join(cmd)
    print(f"[PGDA Sweep] {experiment_name} | {parameter}={value:.2f}", flush=True)

    run_started_perf = time.perf_counter()
    run_started_utc = datetime.now(timezone.utc).isoformat()
    proc = subprocess.run(cmd, cwd=str(project_root), check=False)
    run_finished_utc = datetime.now(timezone.utc).isoformat()
    run_wall = time.perf_counter() - run_started_perf

    batch_dir = sweep_root / experiment_name
    batch_summary_path = batch_dir / "batch_summary.json"
    batch_summary = _load_json(batch_summary_path)

    return {
        "experiment_name": experiment_name,
        "parameter": parameter,
        "level_percent": level,
        "level_value": value,
        "status": "ok" if proc.returncode == 0 else "failed",
        "return_code": int(proc.returncode),
        "started_utc": run_started_utc,
        "finished_utc": run_finished_utc,
        "wall_time_seconds": round(run_wall, 6),
        "batch_dir": str(batch_dir),
        "batch_summary_json": str(batch_summary_path),
        "runs_requested": int(batch_summary.get("runs_requested", 0)) if batch_summary else 0,
        "runs_ok": int(batch_summary.get("runs_ok", 0)) if batch_summary else 0,
        "runs_failed": int(batch_summary.get("runs_failed", 0)) if batch_summary else 0,
        "command": cmd_text,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run a PGDA randomness sweep using repeated batch experiments over "
            "percentage levels (e.g., 10..100)."
        )
    )
    parser.add_argument("--study-name", default="randomness_sweep")
    parser.add_argument("--dates", required=True, help="Comma-separated dates, e.g. 2024-05-15,2024-06-26")
    parser.add_argument("--levels", default="10,20,30,40,50,60,70,80,90,100")
    parser.add_argument(
        "--parameter",
        choices=["random_count_fraction", "random_ratio"],
        default="random_count_fraction",
        help="PGDA randomness parameter to sweep.",
    )
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--seed-start", type=int, default=1)
    parser.add_argument("--seeds", default=None, help="Optional explicit CSV seed list.")
    parser.add_argument("--group-counts", default=None)
    parser.add_argument("--max-groups", type=int, default=None)
    parser.add_argument("--config", default=None)
    parser.add_argument("--output-root", default="outputs/pgda_randomness")
    parser.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="How many seed runs to execute in parallel within each randomness level.",
    )
    parser.add_argument("--python-exe", default=sys.executable)
    parser.add_argument("--batch-script", default="scripts/run_evaluate_pgda_batch.py")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "evaluate_args",
        nargs=argparse.REMAINDER,
        help="Extra args forwarded to evaluate_pgda.py. Use -- before them.",
    )
    args = parser.parse_args()

    if args.runs <= 0:
        raise ValueError("--runs must be >= 1.")
    if args.jobs <= 0:
        raise ValueError("--jobs must be >= 1.")

    levels = _parse_percent_levels(args.levels)
    python_exe = resolve_from_project(args.python_exe)
    batch_script = resolve_from_project(args.batch_script)
    if not batch_script.exists():
        raise FileNotFoundError(f"Batch script not found: {batch_script}")

    extra_eval_args = list(args.evaluate_args)
    if extra_eval_args and extra_eval_args[0] == "--":
        extra_eval_args = extra_eval_args[1:]

    sweep_root = resolve_from_project(args.output_root) / args.study_name
    sweep_root.mkdir(parents=True, exist_ok=True)

    print(
        f"[PGDA Sweep] Starting {args.parameter} sweep for levels={levels} "
        f"with runs={args.runs}, batch_jobs={args.jobs}, dates={args.dates}",
        flush=True,
    )
    print(f"[PGDA Sweep] Output root: {sweep_root}", flush=True)

    rows: list[dict[str, object]] = []
    started_perf = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()

    for level in levels:
        value = level / 100.0
        experiment_name = f"{args.parameter}_p{level:03d}"
        cmd = [
            str(python_exe),
            str(batch_script),
            "--experiment-name",
            experiment_name,
            "--dates",
            args.dates,
            "--runs",
            str(args.runs),
            "--output-root",
            str(sweep_root),
            "--jobs",
            str(args.jobs),
        ]
        if args.seeds:
            cmd += ["--seeds", args.seeds]
        else:
            cmd += ["--seed-start", str(args.seed_start)]
        if args.group_counts:
            cmd += ["--group-counts", args.group_counts]
        if args.max_groups is not None:
            cmd += ["--max-groups", str(args.max_groups)]
        if args.config:
            cmd += ["--config", args.config]
        if args.dry_run:
            cmd += ["--dry-run"]

        cmd += ["--"]
        cmd += extra_eval_args
        cmd += [f"--{args.parameter.replace('_', '-')}", f"{value:.2f}"]
        rows.append(
            _run_level(
                level=level,
                value=value,
                experiment_name=experiment_name,
                cmd=cmd,
                project_root=PROJECT_ROOT,
                sweep_root=sweep_root,
                parameter=args.parameter,
            )
        )

    rows.sort(key=lambda row: int(row["level_percent"]))

    csv_path = sweep_root / "sweep_runs.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "experiment_name",
                "parameter",
                "level_percent",
                "level_value",
                "status",
                "return_code",
                "started_utc",
                "finished_utc",
                "wall_time_seconds",
                "batch_dir",
                "batch_summary_json",
                "runs_requested",
                "runs_ok",
                "runs_failed",
                "command",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    summary = {
        "study_name": args.study_name,
        "parameter": args.parameter,
        "levels": levels,
        "batch_jobs": int(args.jobs),
        "runs_per_level": args.runs,
        "dates": args.dates,
        "started_utc": started_utc,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "wall_time_seconds": round(time.perf_counter() - started_perf, 6),
        "output_root": str(sweep_root),
        "sweep_runs_csv": str(csv_path),
        "ok_levels": sum(1 for row in rows if row["status"] == "ok"),
        "failed_levels": sum(1 for row in rows if row["status"] == "failed"),
        "dry_run": bool(args.dry_run),
    }
    summary_path = sweep_root / "sweep_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"[PGDA Sweep] Sweep summary: {summary_path}", flush=True)
    print(f"[PGDA Sweep] Sweep table: {csv_path}", flush=True)
    return 0 if summary["failed_levels"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
