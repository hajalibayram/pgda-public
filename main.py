from __future__ import annotations

from pathlib import Path

import numpy as np

from pgda import PGDAConfig, disaggregate_groups, load_aggregate_problem


PROJECT_ROOT = Path(__file__).resolve().parent


def main() -> None:
    problem = load_aggregate_problem(
        PROJECT_ROOT / "data" / "toy_aggregates",
        source_profile_dir=PROJECT_ROOT / "data" / "toy_profiles",
        signal_mode="total",
        catalog_filter_mode="source_files",
    )

    config = PGDAConfig(
        num_pivot_pairs=2,
        random_ratio=0.35,
        random_count_fraction=0.30,
        peak_filter_ratio=1.10,
        energy_filter_ratio=1.10,
        epsilon=0.02,
        beam_width=12,
        shortlist_size=32,
        refinement_passes=2,
        refinement_shortlist_size=12,
        rng_seed=42,
    )
    result = disaggregate_groups(problem.groups, problem.database, config, verbose=False)

    print(f"Groups: {len(problem.groups)}")
    print(f"Solved groups: {len(result.group_results)}")
    print(f"Failed groups: {len(result.failed_groups)}")
    for group in problem.groups:
        group_result = result.group_results.get(group.name)
        if group_result is None:
            print(f"  - {group.name}: failed ({result.failed_groups[group.name]})")
            continue
        target = group.aggregate_profile
        estimate = group_result.aggregated_profile
        denom = np.where(np.abs(target) < 1e-9, 1e-9, target)
        me = float(np.mean(np.abs((target - estimate) / denom)))
        print(
            f"  - {group.name}: "
            f"count={group.exact_count}, "
            f"selected={len(group_result.selected_indices)}, "
            f"ME={me:.4f}, "
            f"runtime={group_result.group_runtime_seconds:.3f}s"
        )


if __name__ == "__main__":
    main()
