from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from pgda import (
    GroupTarget,
    LoadDatabase,
    PGDAConfig,
    PGDASelector,
    disaggregate_groups,
    load_aggregate_problem,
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


def _write_test_bundle(base_dir: Path, *, id_column: str = "profile_id") -> tuple[Path, Path]:
    aggregate_dir = base_dir / "aggregate_bundle"
    source_dir = base_dir / "source_profiles"
    aggregate_dir.mkdir(parents=True, exist_ok=True)
    source_dir.mkdir(parents=True, exist_ok=True)

    epochs = np.arange(1704067200, 1704067200 + 4 * 1800, 1800, dtype=np.int64)
    source_profiles: dict[str, dict[int, np.ndarray]] = {
        "c1.parquet": {
            0: np.array([10.0, 11.0, 10.0, 9.0], dtype=float),
            1: np.array([7.0, 8.0, 7.0, 8.0], dtype=float),
        },
        "c2.parquet": {
            0: np.array([3.0, 4.0, 3.0, 4.0], dtype=float),
            1: np.array([5.0, 4.0, 5.0, 4.0], dtype=float),
        },
    }
    selected = [("c1.parquet", 0), ("c2.parquet", 1)]

    aggregate_profile = (
        source_profiles[selected[0][0]][selected[0][1]]
        + source_profiles[selected[1][0]][selected[1][1]]
    )
    aggregate_df = pd.DataFrame(
        {
            "group_id": 1,
            "epoch": epochs,
            "ldn_watt": aggregate_profile,
            "odn_watt": np.zeros_like(aggregate_profile),
            "group_size": 2,
        }
    )
    aggregate_df.to_parquet(aggregate_dir / "aggregate_timeseries.parquet", index=False)

    membership_df = pd.DataFrame(
        [
            {"group_id": 1, "member_order": i + 1, "source_file": source_file, "profile_id": profile_id}
            for i, (source_file, profile_id) in enumerate(selected)
        ]
    )
    membership_df.to_parquet(aggregate_dir / "group_membership.parquet", index=False)

    catalog_df = pd.DataFrame(
        [
            {"source_file": source_file, "profile_id": profile_id}
            for source_file, entries in source_profiles.items()
            for profile_id in entries
        ]
    )
    catalog_df.to_parquet(aggregate_dir / "profile_catalog.parquet", index=False)

    for source_file, entries in source_profiles.items():
        rows: list[dict[str, int | float]] = []
        for profile_id, profile in entries.items():
            for epoch, value in zip(epochs, profile):
                rows.append(
                    {
                        id_column: int(profile_id),
                        "epoch": int(epoch),
                        "ldn_watt": float(value),
                        "odn_watt": 0.0,
                    }
                )
        pd.DataFrame(rows).to_parquet(source_dir / source_file, index=False)

    return aggregate_dir, source_dir


class TestPGDASmoke(unittest.TestCase):
    def test_single_group_selector_hits_exact_count(self) -> None:
        database, group = _build_synthetic_group()
        selector = PGDASelector(PGDAConfig(rng_seed=77))
        result = selector.select_group(group=group, database=database)

        self.assertEqual(len(result.selected_indices), group.exact_count)
        self.assertEqual(len(set(result.selected_indices)), len(result.selected_indices))
        self.assertLess(result.matching_error, 0.05)

    def test_pipeline_runs_for_single_group(self) -> None:
        database, group = _build_synthetic_group()
        result = disaggregate_groups(
            groups=[group],
            database=database,
            config=PGDAConfig(rng_seed=101),
        )

        group_result = result.group_results[group.name]
        self.assertEqual(len(group_result.selected_indices), group.exact_count)
        self.assertLess(group_result.matching_error, 0.06)

    def test_parquet_bundle_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            aggregate_dir, source_dir = _write_test_bundle(Path(tmp_dir))
            problem = load_aggregate_problem(
                aggregate_dir,
                source_profile_dir=source_dir,
            )

            self.assertEqual(len(problem.groups), 1)
            self.assertEqual(problem.groups[0].exact_count, 2)
            self.assertEqual(problem.database.profiles.shape[0], len(problem.profile_keys))
            self.assertIn(problem.groups[0].name, problem.ground_truth)

    def test_loader_accepts_id_column_in_source_profiles(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            aggregate_dir, source_dir = _write_test_bundle(Path(tmp_dir), id_column="id")
            problem = load_aggregate_problem(
                aggregate_dir,
                source_profile_dir=source_dir,
            )
            self.assertGreater(problem.database.profiles.shape[0], 0)


if __name__ == "__main__":
    unittest.main()
