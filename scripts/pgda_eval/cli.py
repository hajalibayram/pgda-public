from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pgda_script_common import PROJECT_ROOT, configure_mpl_cache, resolve_from_project

configure_mpl_cache(PROJECT_ROOT / ".mpl-cache")

from .plots import (
    plot_baseline_comparisons,
    plot_comparisons,
    plot_group_line_comparisons,
    plot_group_overview_summaries,
    plot_hit_rate_diagnostics,
    plot_iteration_me,
)
from .simulation import (
    append_benchmark_rows,
    build_pgda_config,
    load_problem_for_window,
    load_simulation_bundle,
    resolve_bundle_groups,
    run_benchmark,
    run_simulation,
    save_simulation_bundle,
)


def parse_baseline_methods(raw: Any) -> list[str]:
    allowed = {"random", "greedy"}
    methods: list[str] = []
    for value in str(raw).split(","):
        method = value.strip().lower()
        if not method:
            continue
        if method not in allowed:
            raise ValueError(
                f"Unsupported baseline method {value!r}. "
                "Use a comma-separated subset of: random,greedy."
            )
        if method not in methods:
            methods.append(method)
    return methods


def load_json_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise ValueError(f"Config file {path} must contain a JSON object.")
    return payload


def detect_source_dir() -> Path:
    for candidate_name in ("profiles", "toy_profiles", "true_profiles"):
        candidate = PROJECT_ROOT / "data" / candidate_name
        if candidate.exists():
            return candidate
    return PROJECT_ROOT / "data" / "profiles"


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate PGDA comparison graphs")
    parser.add_argument("--config", default="configs/evaluate_pgda.json")
    parser.add_argument("--mode", choices=["both", "simulate", "plot"], default="both")
    parser.add_argument("--aggregate-dir", default="data/toy_aggregates")
    parser.add_argument("--source-dir", default=str(detect_source_dir().relative_to(PROJECT_ROOT)))
    parser.add_argument("--output-dir", default="outputs/pgda_comparison")
    parser.add_argument("--signal-mode", choices=["ldn", "odn", "total"], default="ldn")
    parser.add_argument("--max-groups", type=int, default=10)
    parser.add_argument("--group-counts", default=None, help="Comma-separated group counts for benchmark runs.")
    parser.add_argument("--epoch", type=int, default=None)
    parser.add_argument("--date", default=None, help="YYYY-MM-DD")
    parser.add_argument("--date-list", default=None, help="Comma-separated dates for benchmark runs.")
    parser.add_argument("--catalog-filter-mode", choices=["source_files", "profile_ids", "none"], default="source_files")
    parser.add_argument("--sort-groups-by-size", action="store_true")
    parser.add_argument("--time-stride", type=int, default=1)
    parser.add_argument("--seed", type=int, default=77)
    parser.add_argument("--num-pivot-pairs", type=int, default=2)
    parser.add_argument("--random-ratio", type=float, default=0.40)
    parser.add_argument("--random-count-fraction", type=float, default=0.25)
    parser.add_argument("--beam-width", type=int, default=16)
    parser.add_argument("--shortlist-size", type=int, default=64)
    parser.add_argument("--tail-relaxation-slots", type=int, default=2)
    parser.add_argument("--refinement-passes", type=int, default=2)
    parser.add_argument("--refinement-shortlist-size", type=int, default=16)
    parser.add_argument("--feasibility-energy-tolerance-ratio", type=float, default=0.20)
    parser.add_argument("--feasibility-peak-tolerance-ratio", type=float, default=0.20)
    parser.add_argument("--exclude-ground-truth-from-search", action="store_true")
    parser.add_argument(
        "--baseline-methods",
        default="",
        help="Comma-separated optional baselines to run alongside PGDA: random,greedy",
    )
    parser.add_argument(
        "--random-baseline-trials",
        type=int,
        default=64,
        help="Number of random subsets to try per group when baseline-methods includes random.",
    )
    bootstrap_args, _ = parser.parse_known_args()
    config_path = resolve_from_project(bootstrap_args.config)
    config_values = load_json_config(config_path)
    known_dests = {action.dest for action in parser._actions}
    parser.set_defaults(**{key: value for key, value in config_values.items() if key in known_dests})
    args = parser.parse_args()

    aggregate_dir = resolve_from_project(args.aggregate_dir)
    source_dir = resolve_from_project(args.source_dir)
    output_dir = resolve_from_project(args.output_dir)
    config = build_pgda_config(args)
    baseline_methods = parse_baseline_methods(args.baseline_methods)

    benchmark_mode = bool(args.date_list or args.group_counts)
    if benchmark_mode:
        if args.mode == "plot":
            raise ValueError("Benchmark mode does not support --mode plot.")
        run_benchmark(
            args=args,
            aggregate_dir=aggregate_dir,
            source_dir=source_dir,
            output_dir=output_dir,
            config=config,
            baseline_methods=baseline_methods,
            random_baseline_trials=args.random_baseline_trials,
        )
        return

    problem, eval_epoch_values = load_problem_for_window(
        aggregate_dir=aggregate_dir,
        source_dir=source_dir,
        signal_mode=args.signal_mode,
        catalog_filter_mode=args.catalog_filter_mode,
        epoch_value=args.epoch,
        date_value=args.date,
        time_stride=args.time_stride,
    )
    groups = problem.groups[: max(1, args.max_groups)]
    if args.mode in ("both", "simulate"):
        run_started_utc = datetime.now(timezone.utc).isoformat()
        started = time.perf_counter()
        run = run_simulation(
            groups=groups,
            problem=problem,
            config=config,
            sort_groups_by_size=args.sort_groups_by_size,
            exclude_ground_truth_from_search=args.exclude_ground_truth_from_search,
            baseline_methods=baseline_methods,
            random_baseline_trials=args.random_baseline_trials,
        )
        wall_time_seconds = time.perf_counter() - started
        save_simulation_bundle(run=run, output_dir=output_dir, epoch_values=eval_epoch_values)
        append_benchmark_rows(
            output_dir=output_dir,
            rows=[
                {
                    "benchmark_started_utc": run_started_utc,
                    "date": args.date or "",
                    "epoch": args.epoch if args.epoch is not None else "",
                    "max_groups_requested": len(groups),
                    "groups_attempted": len(groups),
                    "groups_succeeded": len(run.result.group_results),
                    "groups_failed": len(run.result.failed_groups),
                    "status": "partial_failed_groups" if run.result.failed_groups else "ok",
                    "wall_time_seconds": round(wall_time_seconds, 6),
                    "signal_mode": args.signal_mode,
                    "time_stride": args.time_stride,
                    "seed": args.seed,
                    "num_pivot_pairs": config.num_pivot_pairs,
                    "random_ratio": config.random_ratio,
                    "random_count_fraction": config.random_count_fraction,
                    "beam_width": config.beam_width,
                    "shortlist_size": config.shortlist_size,
                    "tail_relaxation_slots": config.tail_relaxation_slots,
                    "refinement_passes": config.refinement_passes,
                    "refinement_shortlist_size": config.refinement_shortlist_size,
                    "feasibility_energy_tolerance_ratio": config.feasibility_energy_tolerance_ratio,
                    "feasibility_peak_tolerance_ratio": config.feasibility_peak_tolerance_ratio,
                    "exclude_ground_truth_from_search": int(args.exclude_ground_truth_from_search),
                    "baseline_methods": ",".join(baseline_methods),
                    "random_baseline_trials": int(args.random_baseline_trials),
                    "failed_group_names": ",".join(sorted(run.result.failed_groups)),
                    "error_message": "",
                    "output_dir": str(output_dir),
                }
            ],
        )
        print(f"[PGDA Plot] Saved simulation bundle to {output_dir / 'simulation'}", flush=True)
        if args.mode == "simulate":
            return

    bundle = load_simulation_bundle(output_dir=output_dir)
    bundle_groups = resolve_bundle_groups(problem_groups=groups, bundle=bundle)

    plot_comparisons(rows=bundle.rows, output_dir=output_dir)
    plot_baseline_comparisons(rows=bundle.rows, output_dir=output_dir)
    plot_group_line_comparisons(
        groups=bundle_groups,
        bundle=bundle,
        database=problem.database,
        profile_keys=problem.profile_keys,
        ground_truth=problem.ground_truth,
        epoch_values=eval_epoch_values,
        output_dir=output_dir,
    )
    plot_iteration_me(
        groups=bundle_groups,
        bundle=bundle,
        output_dir=output_dir,
    )
    plot_group_overview_summaries(
        groups=bundle_groups,
        bundle=bundle,
        output_dir=output_dir,
    )
    plot_hit_rate_diagnostics(
        groups=bundle_groups,
        bundle=bundle,
        database=problem.database,
        profile_keys=problem.profile_keys,
        ground_truth=problem.ground_truth,
        output_dir=output_dir,
    )
    if bundle.failed_groups:
        failed = ", ".join(
            f"{name}: {message}" for name, message in sorted(bundle.failed_groups.items())
        )
        print(f"[PGDA Plot] Skipped failed groups: {failed}", flush=True)
    print(f"[PGDA Plot] Saved graphs and CSV to {output_dir}", flush=True)
