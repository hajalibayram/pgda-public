from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pgda import (
    GroupTarget,
    LoadDatabase,
    PGDAConfig,
    PGDAMultiGroupResult,
    PGDAResult,
    disaggregate_groups,
    disaggregate_groups_baseline,
    load_aggregate_problem,
    map_result_indices_to_profile_keys,
)
from pgda_script_common import parse_csv_ints, parse_csv_strings

from .metrics import build_group_diagnostics


@dataclass(slots=True)
class ComparisonRun:
    groups: list[GroupTarget]
    result: Any
    rows: list[dict[str, float | int | str]]


@dataclass(slots=True)
class SimulationBundle:
    group_names: list[str]
    rows: list[dict[str, float | int | str]]
    selected_indices_by_group: dict[str, list[int]]
    pgda_aggregates_by_group: dict[str, np.ndarray]
    failed_groups: dict[str, str]
    iteration_me_by_group: dict[str, np.ndarray]
    iteration_elapsed_seconds_by_group: dict[str, np.ndarray]
    group_runtime_seconds_by_group: dict[str, float]


def sanitize_path_token(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in value)


def load_problem_for_window(
    *,
    aggregate_dir: Path,
    source_dir: Path,
    signal_mode: str,
    catalog_filter_mode: str,
    epoch_value: int | None,
    date_value: str | None,
    time_stride: int,
):
    print("[PGDA Plot] Loading selected time window...", flush=True)
    epoch_axis = load_epoch_axis(aggregate_dir)
    idx = indices_for_time_window(epoch_axis, epoch_value=epoch_value, date_value=date_value)
    epoch_values = epoch_axis.iloc[idx].astype(int).tolist()

    problem = load_aggregate_problem(
        aggregate_dir,
        source_profile_dir=source_dir,
        signal_mode=signal_mode,
        catalog_filter_mode=catalog_filter_mode,
        epoch_values=epoch_values if len(idx) != len(epoch_axis) else None,
    )
    problem = downsample_problem(problem, stride=max(1, time_stride))
    eval_epoch_values = epoch_values[:: max(1, time_stride)]
    return problem, eval_epoch_values


def downsample_problem(problem, stride: int):
    if stride <= 1:
        return problem
    groups = [
        GroupTarget(
            name=group.name,
            aggregate_profile=group.aggregate_profile[::stride],
            exact_count=group.exact_count,
        )
        for group in problem.groups
    ]
    database = LoadDatabase(
        profiles=problem.database.profiles[:, ::stride],
        load_types=problem.database.load_types,
        square_footage=problem.database.square_footage,
    )
    return type(problem)(
        database=database,
        groups=groups,
        profile_keys=problem.profile_keys,
        ground_truth=problem.ground_truth,
    )


def load_epoch_axis(aggregate_dir: Path) -> pd.Series:
    agg_path = aggregate_dir / "aggregate_timeseries.parquet"
    df = pd.read_parquet(agg_path, columns=["group_id", "epoch"])
    first_group = int(df["group_id"].min())
    return df.loc[df["group_id"] == first_group, "epoch"].astype("int64").reset_index(drop=True)


def indices_for_time_window(
    epoch_axis: pd.Series,
    *,
    epoch_value: int | None,
    date_value: str | None,
) -> list[int]:
    if epoch_value is not None and date_value is not None:
        raise ValueError("Use either --epoch or --date, not both.")
    if epoch_value is not None:
        idx = epoch_axis[epoch_axis == int(epoch_value)].index.tolist()
        if not idx:
            raise ValueError(f"Epoch {epoch_value} not found in aggregate timeline.")
        return idx
    if date_value is not None:
        day = datetime.strptime(date_value, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        start_epoch = int(day.timestamp())
        end_epoch = start_epoch + 24 * 3600
        idx = epoch_axis[(epoch_axis >= start_epoch) & (epoch_axis < end_epoch)].index.tolist()
        if not idx:
            raise ValueError(f"No timesteps found for date {date_value} in aggregate timeline.")
        return idx
    return list(range(len(epoch_axis)))


def append_benchmark_rows(
    *,
    output_dir: Path,
    rows: list[dict[str, Any]],
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "benchmark_runs.csv"
    fieldnames = [
        "benchmark_started_utc",
        "date",
        "epoch",
        "max_groups_requested",
        "groups_attempted",
        "groups_succeeded",
        "groups_failed",
        "status",
        "wall_time_seconds",
        "signal_mode",
        "time_stride",
        "seed",
        "num_pivot_pairs",
        "beam_width",
        "shortlist_size",
        "tail_relaxation_slots",
        "refinement_passes",
        "refinement_shortlist_size",
        "feasibility_energy_tolerance_ratio",
        "feasibility_peak_tolerance_ratio",
        "exclude_ground_truth_from_search",
        "baseline_methods",
        "random_baseline_trials",
        "failed_group_names",
        "error_message",
        "output_dir",
    ]
    write_header = not csv_path.exists()
    with csv_path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})
    return csv_path


def build_search_database(
    *,
    problem,
    groups: list[GroupTarget],
    exclude_ground_truth_from_search: bool,
) -> tuple[LoadDatabase, np.ndarray, int]:
    if not exclude_ground_truth_from_search:
        all_indices = np.arange(problem.database.n_profiles, dtype=int)
        return problem.database, all_indices, 0

    key_to_index = {key: idx for idx, key in enumerate(problem.profile_keys)}
    truth_keys_to_exclude: set[tuple[str, int]] = set()
    for group in groups:
        truth_keys_to_exclude.update(problem.ground_truth.get(group.name, []))

    excluded_indices = sorted(
        key_to_index[key]
        for key in truth_keys_to_exclude
        if key in key_to_index
    )
    excluded_set = set(excluded_indices)
    keep_indices = np.array(
        [idx for idx in range(problem.database.n_profiles) if idx not in excluded_set],
        dtype=int,
    )
    if keep_indices.size == 0:
        raise ValueError("All profiles were excluded from search; no candidates remain.")

    search_database = LoadDatabase(
        profiles=problem.database.profiles[keep_indices],
        load_types=problem.database.load_types[keep_indices] if problem.database.load_types is not None else None,
        square_footage=problem.database.square_footage[keep_indices] if problem.database.square_footage is not None else None,
    )
    return search_database, keep_indices, int(len(excluded_indices))


def remap_result_to_original_indices(
    *,
    result: PGDAMultiGroupResult,
    search_to_original_indices: np.ndarray,
    original_database: LoadDatabase,
) -> PGDAMultiGroupResult:
    def _map_list(indices: list[int]) -> list[int]:
        mapped: list[int] = []
        for idx in indices:
            if 0 <= int(idx) < len(search_to_original_indices):
                mapped.append(int(search_to_original_indices[int(idx)]))
        return mapped

    remapped_group_results: dict[str, PGDAResult] = {}
    for group_name, group_result in result.group_results.items():
        remapped_group_results[group_name] = PGDAResult(
            group_name=group_result.group_name,
            selected_indices=_map_list(group_result.selected_indices),
            random_selected_indices=_map_list(group_result.random_selected_indices),
            filtered_out_indices=_map_list(group_result.filtered_out_indices),
            rejected_indices=_map_list(group_result.rejected_indices),
            aggregated_profile=group_result.aggregated_profile,
            objective_trace=group_result.objective_trace,
            matching_error=group_result.matching_error,
            iteration_matching_error_trace=group_result.iteration_matching_error_trace,
            iteration_elapsed_seconds=group_result.iteration_elapsed_seconds,
            group_runtime_seconds=group_result.group_runtime_seconds,
        )

    return PGDAMultiGroupResult(
        database=original_database,
        group_results=remapped_group_results,
        unassigned_indices=_map_list(result.unassigned_indices),
        failed_groups=result.failed_groups,
    )


def run_simulation(
    *,
    groups: list[GroupTarget],
    problem,
    config: PGDAConfig,
    sort_groups_by_size: bool,
    exclude_ground_truth_from_search: bool,
    baseline_methods: list[str],
    random_baseline_trials: int,
) -> ComparisonRun:
    print(
        f"[PGDA Plot] Running PGDA for {len(groups)} groups, "
        f"{problem.database.n_profiles} candidates, {problem.database.n_steps} timesteps",
        flush=True,
    )
    search_database, search_to_original_indices, excluded_truth_count = build_search_database(
        problem=problem,
        groups=groups,
        exclude_ground_truth_from_search=exclude_ground_truth_from_search,
    )
    if exclude_ground_truth_from_search:
        print(
            f"[PGDA Plot] Excluding truth profiles from search: "
            f"removed={excluded_truth_count}, search_pool={search_database.n_profiles}",
            flush=True,
        )

    result = disaggregate_groups(
        groups=groups,
        database=search_database,
        config=config,
        verbose=True,
        sort_groups_by_size=sort_groups_by_size,
    )
    if exclude_ground_truth_from_search:
        result = remap_result_to_original_indices(
            result=result,
            search_to_original_indices=search_to_original_indices,
            original_database=problem.database,
        )

    baseline_results_by_method: dict[str, PGDAMultiGroupResult] = {}
    baseline_error_by_method: dict[str, str] = {}
    for method in baseline_methods:
        try:
            baseline_result = disaggregate_groups_baseline(
                groups=groups,
                database=search_database,
                config=config,
                method=method,
                random_trials=random_baseline_trials,
                rng_seed=config.rng_seed,
                verbose=True,
                sort_groups_by_size=sort_groups_by_size,
            )
            if exclude_ground_truth_from_search:
                baseline_result = remap_result_to_original_indices(
                    result=baseline_result,
                    search_to_original_indices=search_to_original_indices,
                    original_database=problem.database,
                )
            baseline_results_by_method[method] = baseline_result
        except Exception as exc:
            baseline_error_by_method[method] = str(exc)

    key_to_index = {key: idx for idx, key in enumerate(problem.profile_keys)}
    rows: list[dict[str, float | int | str]] = []
    for group in groups:
        if group.name not in result.group_results:
            row: dict[str, float | int | str] = {
                "group": group.name,
                "exact_count": group.exact_count,
                "status": "failed",
                "error_message": result.failed_groups.get(group.name, "unknown selector failure"),
                "exclude_truth_from_search": int(exclude_ground_truth_from_search),
                "excluded_truth_count": excluded_truth_count,
                "search_database_size": search_database.n_profiles,
            }
        else:
            group_result = result.group_results[group.name]
            group_target = group.aggregate_profile
            pgda_estimate = np.asarray(group_result.aggregated_profile, dtype=float)
            predicted_keys = set(map_result_indices_to_profile_keys(group_result, problem.profile_keys))
            truth_keys = set(problem.ground_truth.get(group.name, []))
            pgda_hits = len(predicted_keys & truth_keys)

            pgda_diag = build_group_diagnostics(
                group=group,
                target=group_target,
                estimate=pgda_estimate,
                selected_indices=[int(v) for v in group_result.selected_indices],
                key_to_index=key_to_index,
                truth_keys=truth_keys,
                database_profiles=problem.database.profiles,
            )
            row = {
                "group": group.name,
                "exact_count": group.exact_count,
                "status": "ok",
                "error_message": "",
                "exclude_truth_from_search": int(exclude_ground_truth_from_search),
                "excluded_truth_count": excluded_truth_count,
                "search_database_size": search_database.n_profiles,
                "pgda_me": group_result.matching_error,
                "pgda_hits": pgda_hits,
                "pgda_hit_rate": pgda_hits / max(1, group.exact_count),
                "pgda_pearson_corr": float(pgda_diag["pearson_corr"]),
                "pgda_acf_mae": float(pgda_diag["acf_mae"]),
                "pgda_pacf_mae": float(pgda_diag["pacf_mae"]),
                "pgda_peak_error_pct": float(pgda_diag["peak_error_pct"]),
                "pgda_energy_error_pct": float(pgda_diag["energy_error_pct"]),
                "pgda_top10_window_mape": float(pgda_diag["top10_window_mape"]),
                "pgda_top_truth_peak_hits": int(pgda_diag["top_truth_peak_hits"]),
                "top_truth_peak_count": int(pgda_diag["top_truth_peak_count"]),
                "pgda_top_truth_peak_hit_rate": float(pgda_diag["top_truth_peak_hit_rate"]),
                "pgda_group_runtime_seconds": float(group_result.group_runtime_seconds),
            }
        for method in baseline_methods:
            prefix = f"{method}_"
            if method in baseline_error_by_method:
                row[f"{prefix}status"] = "error"
                row[f"{prefix}error_message"] = baseline_error_by_method[method]
                continue

            baseline_result = baseline_results_by_method[method]
            if group.name not in baseline_result.group_results:
                row[f"{prefix}status"] = "failed"
                row[f"{prefix}error_message"] = baseline_result.failed_groups.get(
                    group.name,
                    "unknown baseline failure",
                )
                continue

            row[f"{prefix}status"] = "ok"
            row[f"{prefix}error_message"] = ""
            group_baseline_result = baseline_result.group_results[group.name]
            target = group.aggregate_profile
            estimate = np.asarray(group_baseline_result.aggregated_profile, dtype=float)
            baseline_predicted = set(
                map_result_indices_to_profile_keys(group_baseline_result, problem.profile_keys)
            )
            truth_keys = set(problem.ground_truth.get(group.name, []))
            hits = len(baseline_predicted & truth_keys)
            diag = build_group_diagnostics(
                group=group,
                target=target,
                estimate=estimate,
                selected_indices=[int(v) for v in group_baseline_result.selected_indices],
                key_to_index=key_to_index,
                truth_keys=truth_keys,
                database_profiles=problem.database.profiles,
            )
            row[f"{prefix}me"] = group_baseline_result.matching_error
            row[f"{prefix}hits"] = hits
            row[f"{prefix}hit_rate"] = hits / max(1, group.exact_count)
            row[f"{prefix}pearson_corr"] = float(diag["pearson_corr"])
            row[f"{prefix}acf_mae"] = float(diag["acf_mae"])
            row[f"{prefix}pacf_mae"] = float(diag["pacf_mae"])
            row[f"{prefix}peak_error_pct"] = float(diag["peak_error_pct"])
            row[f"{prefix}energy_error_pct"] = float(diag["energy_error_pct"])
            row[f"{prefix}top10_window_mape"] = float(diag["top10_window_mape"])
            row[f"{prefix}top_truth_peak_hits"] = int(diag["top_truth_peak_hits"])
            row[f"{prefix}top_truth_peak_hit_rate"] = float(diag["top_truth_peak_hit_rate"])
            row[f"{prefix}group_runtime_seconds"] = float(group_baseline_result.group_runtime_seconds)

        rows.append(row)

    return ComparisonRun(
        groups=groups,
        result=result,
        rows=rows,
    )


def align_trace(values: list[float], n: int, fallback: float) -> np.ndarray:
    if n <= 0:
        return np.zeros(0, dtype=float)
    if not values:
        out = np.full(n, fallback, dtype=float)
        out[0] = fallback
        return out
    arr = np.asarray(values, dtype=float)
    if arr.shape[0] == n:
        return arr
    if arr.shape[0] > n:
        return arr[:n]
    pad = np.full(n - arr.shape[0], float(arr[-1]), dtype=float)
    return np.concatenate([arr, pad])


def write_group_optimization_iteration_exports(
    *,
    simulation_dir: Path,
    group_name: str,
    result: PGDAResult,
) -> tuple[np.ndarray, np.ndarray]:
    objective = np.asarray(result.objective_trace, dtype=float)
    n = int(objective.shape[0])
    if n == 0:
        return np.zeros(0, dtype=float), np.zeros(0, dtype=float)

    me_trace = align_trace(
        result.iteration_matching_error_trace,
        n=n,
        fallback=float(result.matching_error),
    )
    elapsed = align_trace(
        result.iteration_elapsed_seconds,
        n=n,
        fallback=0.0,
    )
    elapsed = np.maximum.accumulate(elapsed)
    delta = np.empty_like(elapsed)
    delta[0] = elapsed[0]
    if n > 1:
        delta[1:] = np.maximum(0.0, elapsed[1:] - elapsed[:-1])

    group_slug = sanitize_path_token(group_name)
    iter_path = simulation_dir / f"optimization_iterations_{group_slug}.csv"

    with iter_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "group",
                "optimization_iteration",
                "elapsed_seconds",
                "delta_seconds",
                "objective_ape",
                "matching_error",
                "group_runtime_seconds",
            ],
        )
        writer.writeheader()
        for i in range(n):
            writer.writerow(
                {
                    "group": group_name,
                    "optimization_iteration": i,
                    "elapsed_seconds": float(elapsed[i]),
                    "delta_seconds": float(delta[i]),
                    "objective_ape": float(objective[i]),
                    "matching_error": float(me_trace[i]),
                    "group_runtime_seconds": float(result.group_runtime_seconds),
                }
            )

    return me_trace, elapsed


def save_simulation_bundle(
    *,
    run: ComparisonRun,
    output_dir: Path,
    epoch_values: list[int] | None = None,
) -> None:
    simulation_dir = output_dir / "simulation"
    simulation_dir.mkdir(parents=True, exist_ok=True)

    group_names = [group.name for group in run.groups if group.name in run.result.group_results]
    if not group_names:
        raise RuntimeError("No successful PGDA group results were produced; nothing to save.")

    real_curves = np.stack(
        [group.aggregate_profile for group in run.groups if group.name in run.result.group_results],
        axis=0,
    )
    pgda_curves = np.stack(
        [run.result.group_results[name].aggregated_profile for name in group_names],
        axis=0,
    )
    np.savez_compressed(
        simulation_dir / "curves.npz",
        group_names=np.array(group_names, dtype=object),
        real=real_curves,
        pgda=pgda_curves,
    )
    iteration_me_by_group: dict[str, list[float]] = {}
    iteration_elapsed_seconds_by_group: dict[str, list[float]] = {}
    group_runtime_seconds_by_group: dict[str, float] = {}
    for group_name in group_names:
        group_result = run.result.group_results[group_name]
        me_trace, elapsed = write_group_optimization_iteration_exports(
            simulation_dir=simulation_dir,
            group_name=group_name,
            result=group_result,
        )
        iteration_me_by_group[group_name] = [float(v) for v in me_trace.tolist()]
        iteration_elapsed_seconds_by_group[group_name] = [float(v) for v in elapsed.tolist()]
        group_runtime_seconds_by_group[group_name] = float(group_result.group_runtime_seconds)

    with (simulation_dir / "group_runtime.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["group", "group_runtime_seconds", "n_optimization_iterations", "final_matching_error"],
        )
        writer.writeheader()
        for group_name in group_names:
            me_trace = iteration_me_by_group.get(group_name, [])
            writer.writerow(
                {
                    "group": group_name,
                    "group_runtime_seconds": float(group_runtime_seconds_by_group.get(group_name, 0.0)),
                    "n_optimization_iterations": int(len(me_trace)),
                    "final_matching_error": float(me_trace[-1]) if me_trace else float("nan"),
                }
            )

    payload = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "group_names": group_names,
        "epoch_values": [int(v) for v in epoch_values] if epoch_values is not None else None,
        "iteration_matching_error_trace_by_group": iteration_me_by_group,
        "iteration_elapsed_seconds_by_group": iteration_elapsed_seconds_by_group,
        "group_runtime_seconds_by_group": group_runtime_seconds_by_group,
        "selected_indices_by_group": {
            name: [int(idx) for idx in run.result.group_results[name].selected_indices]
            for name in group_names
        },
        "failed_groups": run.result.failed_groups,
        "rows": run.rows,
    }
    with (simulation_dir / "simulation.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def load_simulation_bundle(output_dir: Path) -> SimulationBundle:
    simulation_dir = output_dir / "simulation"
    curves_path = simulation_dir / "curves.npz"
    json_path = simulation_dir / "simulation.json"
    if not curves_path.exists() or not json_path.exists():
        raise FileNotFoundError(
            f"Simulation artifacts not found in {simulation_dir}. "
            "Run with --mode simulate first."
        )

    with json_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    with np.load(curves_path, allow_pickle=True) as npz:
        group_names = [str(name) for name in npz["group_names"].tolist()]
        pgda = np.asarray(npz["pgda"], dtype=float)

    if pgda.shape[0] != len(group_names):
        raise ValueError("Invalid simulation bundle: group count mismatch in curves.npz.")

    return SimulationBundle(
        group_names=group_names,
        rows=payload["rows"],
        selected_indices_by_group={
            str(k): [int(v) for v in values]
            for k, values in payload["selected_indices_by_group"].items()
        },
        pgda_aggregates_by_group={name: pgda[i] for i, name in enumerate(group_names)},
        failed_groups={str(k): str(v) for k, v in payload.get("failed_groups", {}).items()},
        iteration_me_by_group={
            str(k): np.asarray(v, dtype=float)
            for k, v in payload.get("iteration_matching_error_trace_by_group", {}).items()
        },
        iteration_elapsed_seconds_by_group={
            str(k): np.asarray(v, dtype=float)
            for k, v in payload.get("iteration_elapsed_seconds_by_group", {}).items()
        },
        group_runtime_seconds_by_group={
            str(k): float(v)
            for k, v in payload.get("group_runtime_seconds_by_group", {}).items()
        },
    )


def resolve_bundle_groups(
    *,
    problem_groups: list[GroupTarget],
    bundle: SimulationBundle,
) -> list[GroupTarget]:
    by_name = {group.name: group for group in problem_groups}
    missing = [name for name in bundle.group_names if name not in by_name]
    if missing:
        missing_str = ", ".join(missing[:5])
        raise ValueError(
            f"Bundle groups are missing in current dataset/time filter: {missing_str}. "
            "Use the same inputs used during simulation."
        )
    resolved = [by_name[name] for name in bundle.group_names]
    bad_shapes = [
        group.name
        for group in resolved
        if bundle.pgda_aggregates_by_group[group.name].shape[0] != group.aggregate_profile.shape[0]
    ]
    if bad_shapes:
        bad = ", ".join(bad_shapes[:5])
        raise ValueError(
            f"Bundle timestep length mismatch for group(s): {bad}. "
            "Use the same --date/--epoch/--time-stride values used in simulation."
        )
    return resolved


def build_pgda_config(args: argparse.Namespace) -> PGDAConfig:
    return PGDAConfig(
        num_pivot_pairs=args.num_pivot_pairs,
        random_ratio=args.random_ratio,
        random_count_fraction=args.random_count_fraction,
        beam_width=args.beam_width,
        shortlist_size=args.shortlist_size,
        tail_relaxation_slots=args.tail_relaxation_slots,
        refinement_passes=args.refinement_passes,
        refinement_shortlist_size=args.refinement_shortlist_size,
        feasibility_energy_tolerance_ratio=args.feasibility_energy_tolerance_ratio,
        feasibility_peak_tolerance_ratio=args.feasibility_peak_tolerance_ratio,
        rng_seed=args.seed,
    )


def run_benchmark(
    *,
    args: argparse.Namespace,
    aggregate_dir: Path,
    source_dir: Path,
    output_dir: Path,
    config: PGDAConfig,
    baseline_methods: list[str],
    random_baseline_trials: int,
) -> None:
    date_values = parse_csv_strings(args.date_list) or ([args.date] if args.date else [])
    if not date_values:
        raise ValueError("Benchmark mode requires --date or --date-list.")

    group_counts = parse_csv_ints(args.group_counts) or [args.max_groups]
    benchmark_rows: list[dict[str, Any]] = []

    for date_value in date_values:
        try:
            problem, eval_epoch_values = load_problem_for_window(
                aggregate_dir=aggregate_dir,
                source_dir=source_dir,
                signal_mode=args.signal_mode,
                catalog_filter_mode=args.catalog_filter_mode,
                epoch_value=None,
                date_value=date_value,
                time_stride=args.time_stride,
            )
        except Exception as exc:
            for group_count in group_counts:
                benchmark_rows.append(
                    {
                        "benchmark_started_utc": datetime.now(timezone.utc).isoformat(),
                        "date": date_value,
                        "epoch": "",
                        "max_groups_requested": int(group_count),
                        "groups_attempted": 0,
                        "groups_succeeded": 0,
                        "groups_failed": 0,
                        "status": "error",
                        "wall_time_seconds": 0.0,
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
                        "random_baseline_trials": int(random_baseline_trials),
                        "failed_group_names": "",
                        "error_message": str(exc),
                        "output_dir": "",
                    }
                )
            continue

        for group_count in group_counts:
            groups = problem.groups[: max(1, group_count)]
            run_started_utc = datetime.now(timezone.utc).isoformat()
            started = time.perf_counter()
            status = "ok"
            error_message = ""
            failed_group_names = ""
            simulation_output_dir = (
                output_dir
                / "benchmarks"
                / f"date_{sanitize_path_token(date_value)}"
                / f"groups_{group_count}"
            )

            try:
                run = run_simulation(
                    groups=groups,
                    problem=problem,
                    config=config,
                    sort_groups_by_size=args.sort_groups_by_size,
                    exclude_ground_truth_from_search=args.exclude_ground_truth_from_search,
                    baseline_methods=baseline_methods,
                    random_baseline_trials=random_baseline_trials,
                )
                save_simulation_bundle(
                    run=run,
                    output_dir=simulation_output_dir,
                    epoch_values=eval_epoch_values,
                )
                if run.result.failed_groups:
                    status = "partial_failed_groups"
                    failed_group_names = ",".join(sorted(run.result.failed_groups))
            except Exception as exc:
                run = None
                status = "error"
                error_message = str(exc)

            wall_time_seconds = time.perf_counter() - started
            groups_succeeded = len(run.result.group_results) if run is not None else 0
            groups_failed = len(run.result.failed_groups) if run is not None else len(groups)
            if run is None and not failed_group_names:
                failed_group_names = ",".join(group.name for group in groups)

            benchmark_rows.append(
                {
                    "benchmark_started_utc": run_started_utc,
                    "date": date_value,
                    "epoch": "",
                    "max_groups_requested": int(group_count),
                    "groups_attempted": len(groups),
                    "groups_succeeded": groups_succeeded,
                    "groups_failed": groups_failed,
                    "status": status,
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
                    "random_baseline_trials": int(random_baseline_trials),
                    "failed_group_names": failed_group_names,
                    "error_message": error_message,
                    "output_dir": str(simulation_output_dir),
                }
            )

    csv_path = append_benchmark_rows(output_dir=output_dir, rows=benchmark_rows)
    print(f"[PGDA Plot] Saved benchmark runtime log to {csv_path}", flush=True)
