from __future__ import annotations

import unittest

import numpy as np

from pgda import (
    GroupTarget,
    LoadDatabase,
    PGDAConfig,
    disaggregate_groups_baseline,
    select_group_greedy_baseline,
    select_group_random_baseline,
)


def _build_synthetic_group() -> tuple[LoadDatabase, GroupTarget]:
    time_steps = 48
    x = np.linspace(0.0, 2.0 * np.pi, time_steps)
    profiles = np.array(
        [
            0.8 + 0.5 * np.sin(x + 0.1),
            0.9 + 0.4 * np.sin(x + 0.3),
            0.7 + 0.6 * np.sin(x + 0.8),
            0.6 + 0.3 * np.sin(x + 1.1),
            1.0 + 0.5 * np.sin(x + 1.4),
            0.5 + 0.2 * np.sin(x + 1.9),
        ],
        dtype=float,
    )
    truth = [0, 2, 4]
    aggregate = profiles[truth].sum(axis=0)
    return (
        LoadDatabase(profiles=profiles),
        GroupTarget(name="group_1", aggregate_profile=aggregate, exact_count=len(truth)),
    )


class TestPGDABaselines(unittest.TestCase):
    def test_random_baseline_returns_exact_count(self) -> None:
        database, group = _build_synthetic_group()
        config = PGDAConfig(rng_seed=123)
        result = select_group_random_baseline(
            group=group,
            database=database,
            config=config,
            rng_seed=123,
            random_trials=64,
        )

        self.assertEqual(len(result.selected_indices), group.exact_count)
        self.assertEqual(len(set(result.selected_indices)), group.exact_count)
        self.assertLess(result.matching_error, 0.30)

    def test_greedy_baseline_returns_exact_count(self) -> None:
        database, group = _build_synthetic_group()
        config = PGDAConfig(rng_seed=123)
        result = select_group_greedy_baseline(
            group=group,
            database=database,
            config=config,
        )

        self.assertEqual(len(result.selected_indices), group.exact_count)
        self.assertEqual(len(set(result.selected_indices)), group.exact_count)
        self.assertLess(result.matching_error, 0.20)

    def test_baseline_pipeline_runs(self) -> None:
        database, group = _build_synthetic_group()
        config = PGDAConfig(rng_seed=123)
        result = disaggregate_groups_baseline(
            groups=[group],
            database=database,
            config=config,
            method="greedy",
            verbose=False,
        )

        self.assertIn(group.name, result.group_results)
        self.assertEqual(len(result.group_results[group.name].selected_indices), group.exact_count)
        self.assertEqual(result.failed_groups, {})


if __name__ == "__main__":
    unittest.main()
