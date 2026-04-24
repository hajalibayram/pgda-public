from __future__ import annotations

import time

import numpy as np

from .models import GroupTarget, LoadDatabase, PGDAConfig, PGDAMultiGroupResult, PGDAResult
from .selector import aggregated_percentage_error, mean_matching_error


def _prefilter_mask(
    *,
    group: GroupTarget,
    profiles: np.ndarray,
    peak_filter_ratio: float,
    energy_filter_ratio: float,
) -> np.ndarray:
    peak_limit = float(peak_filter_ratio) * float(np.max(group.aggregate_profile))
    energy_limit = float(energy_filter_ratio) * float(np.sum(group.aggregate_profile))
    return (np.max(profiles, axis=1) <= peak_limit + 1e-9) & (
        np.sum(profiles, axis=1) <= energy_limit + 1e-9
    )


def select_group_random_baseline(
    *,
    group: GroupTarget,
    database: LoadDatabase,
    config: PGDAConfig,
    rng_seed: int | None,
    random_trials: int,
) -> PGDAResult:
    started_perf = time.perf_counter()
    target = group.aggregate_profile.astype(float, copy=False)
    profiles = database.profiles.astype(float, copy=False)
    original_indices = np.arange(database.n_profiles, dtype=int)

    keep = _prefilter_mask(
        group=group,
        profiles=profiles,
        peak_filter_ratio=config.peak_filter_ratio,
        energy_filter_ratio=config.energy_filter_ratio,
    )
    filtered_out_indices = original_indices[~keep].tolist()
    profiles = profiles[keep]
    original_indices = original_indices[keep]
    if profiles.shape[0] < group.exact_count:
        raise ValueError(
            f"After prefiltering, only {profiles.shape[0]} candidates remain for "
            f"group {group.name!r}, fewer than exact_count={group.exact_count}."
        )

    trials = max(1, int(random_trials))
    rng = np.random.default_rng(rng_seed)
    best_selected_local: list[int] | None = None
    best_aggregate: np.ndarray | None = None
    best_ape = float("inf")
    best_me = float("inf")

    local_indices = np.arange(profiles.shape[0], dtype=int)
    for _ in range(trials):
        chosen_local = rng.choice(local_indices, size=group.exact_count, replace=False)
        aggregate = np.sum(profiles[chosen_local], axis=0)
        ape = aggregated_percentage_error(target, aggregate)
        me = mean_matching_error(target, aggregate)
        if ape < best_ape:
            best_ape = ape
            best_me = me
            best_selected_local = [int(v) for v in chosen_local.tolist()]
            best_aggregate = aggregate

    assert best_selected_local is not None
    assert best_aggregate is not None
    return PGDAResult(
        group_name=group.name,
        selected_indices=[int(original_indices[idx]) for idx in best_selected_local],
        random_selected_indices=[int(original_indices[idx]) for idx in best_selected_local],
        filtered_out_indices=[int(idx) for idx in filtered_out_indices],
        rejected_indices=[],
        aggregated_profile=best_aggregate,
        objective_trace=[float(best_ape)],
        matching_error=float(best_me),
        iteration_matching_error_trace=[float(best_me)],
        iteration_elapsed_seconds=[float(time.perf_counter() - started_perf)],
        group_runtime_seconds=float(time.perf_counter() - started_perf),
    )


def select_group_greedy_baseline(
    *,
    group: GroupTarget,
    database: LoadDatabase,
    config: PGDAConfig,
) -> PGDAResult:
    started_perf = time.perf_counter()
    target = group.aggregate_profile.astype(float, copy=False)
    profiles = database.profiles.astype(float, copy=False)
    original_indices = np.arange(database.n_profiles, dtype=int)

    keep = _prefilter_mask(
        group=group,
        profiles=profiles,
        peak_filter_ratio=config.peak_filter_ratio,
        energy_filter_ratio=config.energy_filter_ratio,
    )
    filtered_out_indices = original_indices[~keep].tolist()
    profiles = profiles[keep]
    original_indices = original_indices[keep]
    if profiles.shape[0] < group.exact_count:
        raise ValueError(
            f"After prefiltering, only {profiles.shape[0]} candidates remain for "
            f"group {group.name!r}, fewer than exact_count={group.exact_count}."
        )

    selected_local: list[int] = []
    selected_set: set[int] = set()
    aggregate = np.zeros_like(target)
    objective_trace: list[float] = [aggregated_percentage_error(target, aggregate)]
    me_trace: list[float] = [mean_matching_error(target, aggregate)]
    elapsed_trace: list[float] = [0.0]

    for _ in range(group.exact_count):
        best_idx = -1
        best_aggregate: np.ndarray | None = None
        best_ape = float("inf")
        for candidate_idx in range(profiles.shape[0]):
            if candidate_idx in selected_set:
                continue
            trial = aggregate + profiles[candidate_idx]
            trial_ape = aggregated_percentage_error(target, trial)
            if trial_ape < best_ape - 1e-12:
                best_ape = trial_ape
                best_idx = candidate_idx
                best_aggregate = trial
            elif abs(trial_ape - best_ape) <= 1e-12 and best_idx >= 0 and candidate_idx < best_idx:
                best_idx = candidate_idx
                best_aggregate = trial

        if best_idx < 0 or best_aggregate is None:
            raise RuntimeError(f"Greedy baseline could not find a candidate for group {group.name!r}.")

        selected_set.add(int(best_idx))
        selected_local.append(int(best_idx))
        aggregate = best_aggregate
        objective_trace.append(float(best_ape))
        me_trace.append(mean_matching_error(target, aggregate))
        elapsed_trace.append(float(time.perf_counter() - started_perf))

    return PGDAResult(
        group_name=group.name,
        selected_indices=[int(original_indices[idx]) for idx in selected_local],
        random_selected_indices=[],
        filtered_out_indices=[int(idx) for idx in filtered_out_indices],
        rejected_indices=[],
        aggregated_profile=aggregate,
        objective_trace=objective_trace,
        matching_error=mean_matching_error(target, aggregate),
        iteration_matching_error_trace=me_trace,
        iteration_elapsed_seconds=elapsed_trace,
        group_runtime_seconds=float(time.perf_counter() - started_perf),
    )


def disaggregate_groups_baseline(
    *,
    groups: list[GroupTarget],
    database: LoadDatabase,
    config: PGDAConfig,
    method: str,
    random_trials: int = 64,
    rng_seed: int | None = None,
    verbose: bool = False,
    sort_groups_by_size: bool = False,
) -> PGDAMultiGroupResult:
    method_value = method.strip().lower()
    if method_value not in {"random", "greedy"}:
        raise ValueError(f"Unsupported baseline method: {method!r}. Use 'random' or 'greedy'.")

    order = groups
    if sort_groups_by_size:
        order = sorted(
            groups,
            key=lambda g: (float(np.sum(g.aggregate_profile)), g.exact_count),
            reverse=True,
        )

    group_results: dict[str, PGDAResult] = {}
    failed_groups: dict[str, str] = {}
    selected_global: set[int] = set()

    for offset, group in enumerate(order):
        if verbose:
            print(
                f"[{method_value.upper()}] Starting {group.name} "
                f"(group {offset + 1}/{len(order)}, exact_count={group.exact_count}, "
                f"available_candidates={database.n_profiles})",
                flush=True,
            )

        method_seed = None if rng_seed is None else int(rng_seed) + offset
        try:
            if method_value == "random":
                local_result = select_group_random_baseline(
                    group=group,
                    database=database,
                    config=config,
                    rng_seed=method_seed,
                    random_trials=random_trials,
                )
            else:
                local_result = select_group_greedy_baseline(
                    group=group,
                    database=database,
                    config=config,
                )
        except (RuntimeError, ValueError) as exc:
            failed_groups[group.name] = str(exc)
            if verbose:
                print(
                    f"[{method_value.upper()}] Failed {group.name}: {exc}",
                    flush=True,
                )
            continue

        group_results[group.name] = local_result
        selected_global.update(int(idx) for idx in local_result.selected_indices)

        if verbose:
            print(
                f"[{method_value.upper()}] Finished {group.name}: "
                f"selected={len(local_result.selected_indices)} "
                f"ME={local_result.matching_error:.4f} "
                f"runtime={local_result.group_runtime_seconds:.3f}s",
                flush=True,
            )

    unassigned_indices = [idx for idx in range(database.n_profiles) if idx not in selected_global]
    return PGDAMultiGroupResult(
        database=database,
        group_results=group_results,
        unassigned_indices=unassigned_indices,
        failed_groups=failed_groups,
    )
