from __future__ import annotations

import numpy as np

from .models import GroupTarget, LoadDatabase, PGDAConfig, PGDAMultiGroupResult, PGDAResult
from .selector import PGDASelector


def disaggregate_groups(
    groups: list[GroupTarget],
    database: LoadDatabase,
    config: PGDAConfig,
    verbose: bool = False,
    sort_groups_by_size: bool = False,
) -> PGDAMultiGroupResult:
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
                f"[PGDA] Starting {group.name} "
                f"(group {offset + 1}/{len(order)}, exact_count={group.exact_count}, "
                f"available_candidates={database.n_profiles})",
                flush=True,
            )

        local_config = PGDAConfig(
            num_pivot_pairs=config.num_pivot_pairs,
            random_ratio=config.random_ratio,
            random_count_fraction=config.random_count_fraction,
            peak_filter_ratio=config.peak_filter_ratio,
            energy_filter_ratio=config.energy_filter_ratio,
            epsilon=config.epsilon,
            beam_width=config.beam_width,
            shortlist_size=config.shortlist_size,
            tail_relaxation_slots=config.tail_relaxation_slots,
            feasibility_energy_tolerance_ratio=config.feasibility_energy_tolerance_ratio,
            feasibility_peak_tolerance_ratio=config.feasibility_peak_tolerance_ratio,
            refinement_passes=config.refinement_passes,
            refinement_shortlist_size=config.refinement_shortlist_size,
            rng_seed=None if config.rng_seed is None else config.rng_seed + offset,
        )
        local_selector = PGDASelector(config=local_config)
        try:
            local_result = local_selector.select_group(group=group, database=database)
        except (RuntimeError, ValueError) as exc:
            failed_groups[group.name] = str(exc)
            if verbose:
                print(
                    f"[PGDA] Failed {group.name}: {exc}",
                    flush=True,
                )
            continue
        group_results[group.name] = local_result
        selected_global.update(int(idx) for idx in local_result.selected_indices)

        if verbose:
            print(
                f"[PGDA] Finished {group.name}: "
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
