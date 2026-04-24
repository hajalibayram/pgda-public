from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from pgda_script_common import parse_csv_ints, parse_csv_strings, resolve_from_project


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(slots=True)
class BatchRunRecord:
    run_index: int
    run_name: str
    seed: int
    status: str
    return_code: int
    started_utc: str
    finished_utc: str
    wall_time_seconds: float
    output_dir: str
    log_path: str
    command: str


@dataclass(slots=True)
class BatchRunTask:
    run_index: int
    run_name: str
    seed: int
    cmd: list[str]
    cmd_str: str
    output_dir: Path
    log_path: Path


def _build_seed_list(*, runs: int, seed_start: int, seeds_csv: str | None) -> list[int]:
    explicit_seeds = parse_csv_ints(seeds_csv)
    if explicit_seeds:
        if runs != len(explicit_seeds):
            raise ValueError(
                f"--runs={runs} does not match number of --seeds values ({len(explicit_seeds)})."
            )
        return explicit_seeds
    return [seed_start + i for i in range(runs)]


def _write_batch_csv(path: Path, rows: list[BatchRunRecord]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "run_index",
                "run_name",
                "seed",
                "status",
                "return_code",
                "started_utc",
                "finished_utc",
                "wall_time_seconds",
                "output_dir",
                "log_path",
                "command",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "run_index": row.run_index,
                    "run_name": row.run_name,
                    "seed": row.seed,
                    "status": row.status,
                    "return_code": row.return_code,
                    "started_utc": row.started_utc,
                    "finished_utc": row.finished_utc,
                    "wall_time_seconds": f"{row.wall_time_seconds:.6f}",
                    "output_dir": row.output_dir,
                    "log_path": row.log_path,
                    "command": row.command,
                }
            )


def _run_task(*, task: BatchRunTask, total_runs: int, dry_run: bool) -> BatchRunRecord:
    run_started = datetime.now(timezone.utc)
    run_started_perf = time.perf_counter()

    if dry_run:
        status = "dry_run"
        return_code = 0
        print(f"[PGDA Batch] DRY RUN {task.run_index}/{total_runs} | {task.run_name}", flush=True)
        print(f"[PGDA Batch]   {task.cmd_str}", flush=True)
        task.log_path.write_text(f"DRY RUN\n{task.cmd_str}\n", encoding="utf-8")
    else:
        print(f"[PGDA Batch] Running {task.run_index}/{total_runs} | {task.run_name}", flush=True)
        with task.log_path.open("w", encoding="utf-8") as log_file:
            log_file.write(f"COMMAND: {task.cmd_str}\n\n")
            log_file.flush()
            proc = subprocess.run(
                task.cmd,
                cwd=str(PROJECT_ROOT),
                stdout=log_file,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
            )
        return_code = int(proc.returncode)
        status = "ok" if return_code == 0 else "failed"
        if status == "failed":
            print(
                f"[PGDA Batch] Run failed ({task.run_name}) with code {return_code}. "
                f"See {task.log_path}",
                flush=True,
            )

    run_finished = datetime.now(timezone.utc)
    run_seconds = time.perf_counter() - run_started_perf
    return BatchRunRecord(
        run_index=task.run_index,
        run_name=task.run_name,
        seed=task.seed,
        status=status,
        return_code=int(return_code),
        started_utc=run_started.isoformat(),
        finished_utc=run_finished.isoformat(),
        wall_time_seconds=float(run_seconds),
        output_dir=str(task.output_dir),
        log_path=str(task.log_path),
        command=task.cmd_str,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run scripts/evaluate_pgda.py repeatedly with controlled seeds and dates, "
            "saving each run under a named experiment directory."
        )
    )
    parser.add_argument("--experiment-name", required=True, help="Name for this batch experiment.")
    parser.add_argument("--dates", required=True, help="Comma-separated dates, e.g. 2024-05-15,2024-06-26")
    parser.add_argument("--runs", type=int, default=100, help="Number of runs. Default: 100")
    parser.add_argument("--seed-start", type=int, default=1, help="Seed start if --seeds is not provided.")
    parser.add_argument("--seeds", default=None, help="Comma-separated explicit seed list.")
    parser.add_argument(
        "--output-root",
        default="outputs/pgda_batch",
        help="Root output directory for batch experiments.",
    )
    parser.add_argument("--group-counts", default=None, help="Optional CSV passed to --group-counts.")
    parser.add_argument("--max-groups", type=int, default=None, help="Optional value passed to --max-groups.")
    parser.add_argument("--jobs", type=int, default=1, help="How many seed runs to execute in parallel.")
    parser.add_argument("--config", default=None, help="Optional config path passed to evaluate_pgda.py.")
    parser.add_argument(
        "--python-exe",
        default=sys.executable,
        help="Python executable for subprocess calls. Defaults to the current interpreter.",
    )
    parser.add_argument(
        "--evaluate-script",
        default="scripts/evaluate_pgda.py",
        help="Path to evaluate_pgda.py (relative to project root or absolute).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print commands and write plan without executing.")
    parser.add_argument(
        "evaluate_args",
        nargs=argparse.REMAINDER,
        help="Extra args passed directly to evaluate_pgda.py. Use -- before them.",
    )
    args = parser.parse_args()

    if args.runs <= 0:
        raise ValueError("--runs must be >= 1.")
    if args.jobs <= 0:
        raise ValueError("--jobs must be >= 1.")

    dates = parse_csv_strings(args.dates)
    if not dates:
        raise ValueError("--dates must include at least one YYYY-MM-DD value.")
    date_list_value = ",".join(dates)

    seeds = _build_seed_list(runs=args.runs, seed_start=args.seed_start, seeds_csv=args.seeds)
    python_exe = resolve_from_project(args.python_exe)
    evaluate_script = resolve_from_project(args.evaluate_script)
    if not evaluate_script.exists():
        raise FileNotFoundError(f"evaluate script not found: {evaluate_script}")

    extra_args = list(args.evaluate_args)
    if extra_args and extra_args[0] == "--":
        extra_args = extra_args[1:]

    batch_dir = resolve_from_project(args.output_root) / args.experiment_name
    batch_dir.mkdir(parents=True, exist_ok=True)

    rows: list[BatchRunRecord] = []
    tasks: list[BatchRunTask] = []
    batch_started = datetime.now(timezone.utc)
    started_perf = time.perf_counter()

    print(
        f"[PGDA Batch] Starting experiment '{args.experiment_name}' with {len(seeds)} runs "
        f"and dates={date_list_value}",
        flush=True,
    )
    print(f"[PGDA Batch] Batch output: {batch_dir}", flush=True)

    for idx, seed in enumerate(seeds, start=1):
        run_name = f"run_{idx:03d}_seed_{seed}"
        run_output_dir = batch_dir / run_name
        run_output_dir.mkdir(parents=True, exist_ok=True)
        log_path = run_output_dir / "batch_run.log"

        cmd = [
            str(python_exe),
            str(evaluate_script),
            "--date-list",
            date_list_value,
            "--seed",
            str(seed),
            "--output-dir",
            str(run_output_dir),
        ]
        if args.group_counts:
            cmd += ["--group-counts", args.group_counts]
        if args.max_groups is not None:
            cmd += ["--max-groups", str(args.max_groups)]
        if args.config:
            cmd += ["--config", args.config]
        cmd += extra_args

        tasks.append(
            BatchRunTask(
                run_index=idx,
                run_name=run_name,
                seed=int(seed),
                cmd=cmd,
                cmd_str=shlex.join(cmd),
                output_dir=run_output_dir,
                log_path=log_path,
            )
        )

    if args.jobs == 1:
        for task in tasks:
            rows.append(_run_task(task=task, total_runs=len(tasks), dry_run=bool(args.dry_run)))
    else:
        with ThreadPoolExecutor(max_workers=args.jobs) as executor:
            future_to_idx = {
                executor.submit(_run_task, task=task, total_runs=len(tasks), dry_run=bool(args.dry_run)): task.run_index
                for task in tasks
            }
            for future in as_completed(future_to_idx):
                rows.append(future.result())
        rows.sort(key=lambda row: row.run_index)

    batch_csv = batch_dir / "batch_runs.csv"
    _write_batch_csv(batch_csv, rows)

    batch_summary = {
        "experiment_name": args.experiment_name,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "batch_started_utc": batch_started.isoformat(),
        "batch_wall_time_seconds": round(time.perf_counter() - started_perf, 6),
        "dates": dates,
        "jobs": int(args.jobs),
        "runs_requested": len(seeds),
        "runs_ok": sum(1 for row in rows if row.status == "ok"),
        "runs_failed": sum(1 for row in rows if row.status == "failed"),
        "runs_dry_run": sum(1 for row in rows if row.status == "dry_run"),
        "seeds": seeds,
        "group_counts": args.group_counts,
        "max_groups": args.max_groups,
        "config": args.config,
        "python_exe": str(python_exe),
        "evaluate_script": str(evaluate_script),
        "extra_evaluate_args": extra_args,
        "batch_csv": str(batch_csv),
    }
    summary_path = batch_dir / "batch_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(batch_summary, f, indent=2)

    print(f"[PGDA Batch] Finished. Summary: {summary_path}", flush=True)
    print(f"[PGDA Batch] Run table: {batch_csv}", flush=True)

    failed_count = sum(1 for row in rows if row.status == "failed")
    return 1 if failed_count > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
