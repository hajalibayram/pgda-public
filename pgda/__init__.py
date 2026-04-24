"""Pivot-based exact-count group disaggregation."""

from .models import GroupTarget, LoadDatabase, PGDAConfig, PGDAMultiGroupResult, PGDAResult
from .io import (
    AggregateProblem,
    load_aggregate_problem,
    load_group_targets_from_aggregates,
    load_ground_truth_membership,
    load_profile_database_from_source_parquets,
    map_result_indices_to_profile_keys,
)
from .pipeline import disaggregate_groups
from .selector import PGDASelector
from .baselines import (
    select_group_random_baseline,
    select_group_greedy_baseline,
    disaggregate_groups_baseline,
)

__all__ = [
    "GroupTarget",
    "LoadDatabase",
    "PGDAConfig",
    "PGDAMultiGroupResult",
    "PGDAResult",
    "PGDASelector",
    "AggregateProblem",
    "disaggregate_groups",
    "load_aggregate_problem",
    "load_group_targets_from_aggregates",
    "load_ground_truth_membership",
    "load_profile_database_from_source_parquets",
    "map_result_indices_to_profile_keys",
    "select_group_random_baseline",
    "select_group_greedy_baseline",
    "disaggregate_groups_baseline",
]
