from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
StrArray = NDArray[np.str_]


@dataclass(slots=True, frozen=True)
class LoadDatabase:
    """Smart-meter load profile pool and optional metadata."""

    profiles: FloatArray
    load_types: StrArray | None = None
    square_footage: FloatArray | None = None

    def __post_init__(self) -> None:
        if self.profiles.ndim != 2:
            raise ValueError("profiles must be a 2D array with shape (n_profiles, n_steps)")
        n_profiles = self.profiles.shape[0]
        if self.load_types is not None and self.load_types.shape[0] != n_profiles:
            raise ValueError("load_types length must match profiles.shape[0]")
        if self.square_footage is not None and self.square_footage.shape[0] != n_profiles:
            raise ValueError("square_footage length must match profiles.shape[0]")

    @property
    def n_profiles(self) -> int:
        return self.profiles.shape[0]

    @property
    def n_steps(self) -> int:
        return self.profiles.shape[1]


@dataclass(slots=True, frozen=True)
class GroupTarget:
    """Aggregate profile and exact group cardinality for one group."""

    name: str
    aggregate_profile: FloatArray
    exact_count: int

    def __post_init__(self) -> None:
        if self.aggregate_profile.ndim != 1:
            raise ValueError("aggregate_profile must be a 1D array")
        if self.exact_count <= 0:
            raise ValueError("exact_count must be >= 1")


@dataclass(slots=True, frozen=True)
class PGDAConfig:
    """Configuration for the exact-count pivot-based group disaggregation algorithm."""

    num_pivot_pairs: int = 2
    random_ratio: float = 0.40
    random_count_fraction: float = 0.25
    peak_filter_ratio: float = 1.0
    energy_filter_ratio: float = 1.0
    epsilon: float = 0.02
    beam_width: int = 16
    shortlist_size: int = 64
    tail_relaxation_slots: int = 2
    feasibility_energy_tolerance_ratio: float = 0.25
    feasibility_peak_tolerance_ratio: float = 0.25
    refinement_passes: int = 2
    refinement_shortlist_size: int = 16
    rng_seed: int | None = None


@dataclass(slots=True, frozen=True)
class PGDAResult:
    group_name: str
    selected_indices: list[int]
    random_selected_indices: list[int]
    filtered_out_indices: list[int]
    rejected_indices: list[int]
    aggregated_profile: FloatArray
    objective_trace: list[float]
    matching_error: float
    iteration_matching_error_trace: list[float] = field(default_factory=list)
    iteration_elapsed_seconds: list[float] = field(default_factory=list)
    group_runtime_seconds: float = 0.0


@dataclass(slots=True, frozen=True)
class PGDAMultiGroupResult:
    database: LoadDatabase
    group_results: dict[str, PGDAResult]
    unassigned_indices: list[int] = field(default_factory=list)
    failed_groups: dict[str, str] = field(default_factory=dict)
