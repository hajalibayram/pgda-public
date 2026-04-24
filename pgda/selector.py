from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np

from .models import GroupTarget, LoadDatabase, PGDAConfig, PGDAResult


def _safe_denominator(values: np.ndarray, floor: float = 1e-9) -> np.ndarray:
    return np.where(np.abs(values) < floor, floor, values)


def aggregated_percentage_error(actual: np.ndarray, estimated: np.ndarray) -> float:
    return float(np.abs((actual - estimated) / _safe_denominator(actual)).sum())


def mean_matching_error(actual: np.ndarray, estimated: np.ndarray) -> float:
    return float(np.abs((actual - estimated) / _safe_denominator(actual)).mean())


@dataclass(slots=True, frozen=True)
class _PivotPair:
    peak_idx: int
    valley_idx: int


def select_pivot_pairs(reference_profile: np.ndarray, num_pairs: int) -> list[_PivotPair]:
    t_steps = reference_profile.shape[0]
    if num_pairs <= 0:
        num_pairs = 1
    segment_size = max(1, t_steps // num_pairs)
    pairs: list[_PivotPair] = []

    for j in range(num_pairs):
        start = j * segment_size
        if start >= t_steps:
            break
        end = t_steps if j == num_pairs - 1 else min(t_steps, (j + 1) * segment_size)
        segment = reference_profile[start:end]
        peak_idx = int(start + np.argmax(segment))
        valley_idx = int(start + np.argmin(segment))
        pairs.append(_PivotPair(peak_idx=peak_idx, valley_idx=valley_idx))

    if not pairs:
        peak_idx = int(np.argmax(reference_profile))
        valley_idx = int(np.argmin(reference_profile))
        pairs.append(_PivotPair(peak_idx=peak_idx, valley_idx=valley_idx))

    return pairs


def _similarity_index(profile: np.ndarray, pivot_pairs: list[_PivotPair]) -> int:
    rank = np.argsort(np.argsort(profile, kind="stable"), kind="stable")
    phi = 0
    for pair in pivot_pairs:
        phi += int(rank[pair.peak_idx] - rank[pair.valley_idx])
    return phi


@dataclass(slots=True)
class _GroupState:
    selected_local: list[int]
    random_local: list[int]
    aggregate: np.ndarray
    current_objective: float
    objective_trace: list[float]
    matching_error_trace: list[float]
    iteration_elapsed_seconds: list[float]
    rejected_local: set[int]


@dataclass(slots=True)
class _BeamState:
    selected_local: list[int]
    aggregate: np.ndarray
    current_objective: float
    objective_trace: list[float]
    matching_error_trace: list[float]
    iteration_elapsed_seconds: list[float]
    rejected_local: set[int]


class PGDASelector:
    """Exact-count pivot-based group disaggregation algorithm."""

    def __init__(self, config: PGDAConfig) -> None:
        self.config = config
        self._num_pivot_pairs = int(config.num_pivot_pairs)
        self._beam_width = int(config.beam_width)
        self._shortlist_size = int(config.shortlist_size)
        self._tail_relaxation_slots = int(config.tail_relaxation_slots)
        self._refinement_passes = int(config.refinement_passes)
        self._refinement_shortlist_size = int(config.refinement_shortlist_size)
        self._rng = np.random.default_rng(config.rng_seed)

    def select_group(self, group: GroupTarget, database: LoadDatabase) -> PGDAResult:
        started_perf = time.perf_counter()
        target = group.aggregate_profile.astype(float, copy=False)
        profiles = database.profiles.astype(float, copy=False)
        original_indices = np.arange(database.n_profiles, dtype=int)

        keep = self._prefilter_mask(group=group, profiles=profiles)
        filtered_out_indices = original_indices[~keep].tolist()
        profiles = profiles[keep]
        original_indices = original_indices[keep]

        if profiles.shape[0] < group.exact_count:
            raise ValueError(
                f"After prefiltering, only {profiles.shape[0]} candidates remain for "
                f"group {group.name!r}, fewer than exact_count={group.exact_count}."
            )

        energies = profiles.sum(axis=1)
        peaks = np.max(profiles, axis=1)
        zero_aggregate = np.zeros_like(target)
        initial_objective = aggregated_percentage_error(target, zero_aggregate)
        initial_me = mean_matching_error(target, zero_aggregate)
        state = _GroupState(
            selected_local=[],
            random_local=[],
            aggregate=zero_aggregate,
            current_objective=initial_objective,
            objective_trace=[initial_objective],
            matching_error_trace=[initial_me],
            iteration_elapsed_seconds=[0.0],
            rejected_local=set(),
        )

        self._run_random_stage(
            group=group,
            target=target,
            profiles=profiles,
            energies=energies,
            peaks=peaks,
            state=state,
            started_perf=started_perf,
        )

        completed = self._complete_with_beam_search(
            group=group,
            target=target,
            profiles=profiles,
            energies=energies,
            peaks=peaks,
            state=state,
            started_perf=started_perf,
        )
        if completed is None:
            raise RuntimeError(
                f"Unable to complete exact-count selection for group {group.name!r}."
            )
        state.selected_local = completed.selected_local
        state.aggregate = completed.aggregate
        state.current_objective = completed.current_objective
        state.objective_trace = completed.objective_trace
        state.matching_error_trace = completed.matching_error_trace
        state.iteration_elapsed_seconds = completed.iteration_elapsed_seconds
        state.rejected_local = completed.rejected_local

        self._refine_selection(
            group=group,
            target=target,
            profiles=profiles,
            state=state,
            started_perf=started_perf,
        )

        return PGDAResult(
            group_name=group.name,
            selected_indices=[int(original_indices[idx]) for idx in state.selected_local],
            random_selected_indices=[int(original_indices[idx]) for idx in state.random_local],
            filtered_out_indices=[int(idx) for idx in filtered_out_indices],
            rejected_indices=sorted(int(original_indices[idx]) for idx in state.rejected_local if idx < len(original_indices)),
            aggregated_profile=state.aggregate,
            objective_trace=state.objective_trace,
            matching_error=mean_matching_error(target, state.aggregate),
            iteration_matching_error_trace=state.matching_error_trace,
            iteration_elapsed_seconds=state.iteration_elapsed_seconds,
            group_runtime_seconds=float(time.perf_counter() - started_perf),
        )

    def _prefilter_mask(self, group: GroupTarget, profiles: np.ndarray) -> np.ndarray:
        peak_limit = self.config.peak_filter_ratio * float(np.max(group.aggregate_profile))
        energy_limit = self.config.energy_filter_ratio * float(np.sum(group.aggregate_profile))
        return (np.max(profiles, axis=1) <= peak_limit + 1e-9) & (
            np.sum(profiles, axis=1) <= energy_limit + 1e-9
        )

    def _run_random_stage(
        self,
        group: GroupTarget,
        target: np.ndarray,
        profiles: np.ndarray,
        energies: np.ndarray,
        peaks: np.ndarray,
        state: _GroupState,
        started_perf: float,
    ) -> None:
        max_random = min(
            int(np.floor(self.config.random_count_fraction * group.exact_count)),
            max(group.exact_count - 1, 0),
        )
        if max_random <= 0:
            return

        target_peak = self.config.random_ratio * float(np.min(target))
        lower_bound = (1.0 - self.config.epsilon) * target_peak

        while len(state.random_local) < max_random and float(np.max(state.aggregate)) < lower_bound:
            selected_set = set(state.selected_local)
            candidates = [idx for idx in range(profiles.shape[0]) if idx not in selected_set]
            feasible_random: list[int] = []
            for idx in candidates:
                trial_aggregate = state.aggregate + profiles[idx]
                if float(np.max(trial_aggregate)) > target_peak + 1e-9:
                    continue
                if self._is_count_feasible(
                    trial_aggregate=trial_aggregate,
                    remaining_indices=[j for j in candidates if j != idx],
                    slots_left=group.exact_count - (len(state.selected_local) + 1),
                    target=target,
                    energies=energies,
                    peaks=peaks,
                ):
                    feasible_random.append(idx)
            if not feasible_random:
                break

            chosen = int(self._rng.choice(feasible_random))
            state.selected_local.append(chosen)
            state.random_local.append(chosen)
            state.aggregate = state.aggregate + profiles[chosen]
            state.current_objective = aggregated_percentage_error(target, state.aggregate)
            state.objective_trace.append(state.current_objective)
            state.matching_error_trace.append(mean_matching_error(target, state.aggregate))
            state.iteration_elapsed_seconds.append(float(time.perf_counter() - started_perf))

    def _complete_with_beam_search(
        self,
        group: GroupTarget,
        target: np.ndarray,
        profiles: np.ndarray,
        energies: np.ndarray,
        peaks: np.ndarray,
        state: _GroupState,
        started_perf: float,
    ) -> _BeamState | None:
        beam = [
            _BeamState(
                selected_local=list(state.selected_local),
                aggregate=state.aggregate.copy(),
                current_objective=state.current_objective,
                objective_trace=list(state.objective_trace),
                matching_error_trace=list(state.matching_error_trace),
                iteration_elapsed_seconds=list(state.iteration_elapsed_seconds),
                rejected_local=set(state.rejected_local),
            )
        ]

        while beam:
            if all(len(candidate.selected_local) == group.exact_count for candidate in beam):
                return min(beam, key=lambda candidate: candidate.current_objective)

            next_beam: list[_BeamState] = []
            for candidate in beam:
                if len(candidate.selected_local) == group.exact_count:
                    next_beam.append(candidate)
                    continue

                selected_set = set(candidate.selected_local)
                remaining = [idx for idx in range(profiles.shape[0]) if idx not in selected_set]
                slots_left_after_pick = group.exact_count - (len(candidate.selected_local) + 1)
                if slots_left_after_pick <= self._tail_relaxation_slots:
                    ranked = remaining
                else:
                    ranked = self._rank_candidates(
                        target=target,
                        aggregate=candidate.aggregate,
                        profiles=profiles,
                        candidate_indices=remaining,
                        shortlist_size=self._shortlist_size,
                    )
                expansions = self._expand_feasible_candidates(
                    target=target,
                    profiles=profiles,
                    energies=energies,
                    peaks=peaks,
                    aggregate=candidate.aggregate,
                    candidate_indices=ranked,
                    all_remaining=remaining,
                    exact_count=group.exact_count,
                    selected_count=len(candidate.selected_local),
                )
                if not expansions and ranked is not remaining:
                    expansions = self._expand_feasible_candidates(
                        target=target,
                        profiles=profiles,
                        energies=energies,
                        peaks=peaks,
                        aggregate=candidate.aggregate,
                        candidate_indices=remaining,
                        all_remaining=remaining,
                        exact_count=group.exact_count,
                        selected_count=len(candidate.selected_local),
                    )

                for idx, trial_aggregate, trial_obj in expansions[: self._beam_width]:
                    trial_me = mean_matching_error(target, trial_aggregate)
                    trial_elapsed = float(time.perf_counter() - started_perf)
                    next_beam.append(
                        _BeamState(
                            selected_local=candidate.selected_local + [idx],
                            aggregate=trial_aggregate,
                            current_objective=trial_obj,
                            objective_trace=candidate.objective_trace + [trial_obj],
                            matching_error_trace=candidate.matching_error_trace + [trial_me],
                            iteration_elapsed_seconds=(
                                candidate.iteration_elapsed_seconds + [trial_elapsed]
                            ),
                            rejected_local=set(candidate.rejected_local),
                        )
                    )

            if not next_beam:
                return None

            deduped: dict[tuple[int, ...], _BeamState] = {}
            for candidate in sorted(next_beam, key=lambda item: item.current_objective):
                key = tuple(sorted(candidate.selected_local))
                if key not in deduped:
                    deduped[key] = candidate

            beam = list(deduped.values())[: self._beam_width]

        return None

    def _expand_feasible_candidates(
        self,
        target: np.ndarray,
        profiles: np.ndarray,
        energies: np.ndarray,
        peaks: np.ndarray,
        aggregate: np.ndarray,
        candidate_indices: list[int],
        all_remaining: list[int],
        exact_count: int,
        selected_count: int,
    ) -> list[tuple[int, np.ndarray, float]]:
        expansions: list[tuple[int, np.ndarray, float]] = []
        all_remaining_set = set(all_remaining)
        for idx in candidate_indices:
            trial_aggregate = aggregate + profiles[idx]
            slots_left = exact_count - (selected_count + 1)
            after_pick = [j for j in all_remaining_set if j != idx]

            if not self._is_count_feasible(
                trial_aggregate=trial_aggregate,
                remaining_indices=after_pick,
                slots_left=slots_left,
                target=target,
                energies=energies,
                peaks=peaks,
            ):
                continue

            trial_obj = aggregated_percentage_error(target, trial_aggregate)
            expansions.append((idx, trial_aggregate, trial_obj))

        expansions.sort(key=lambda item: item[2])
        return expansions

    def _is_count_feasible(
        self,
        trial_aggregate: np.ndarray,
        remaining_indices: list[int],
        slots_left: int,
        target: np.ndarray,
        energies: np.ndarray,
        peaks: np.ndarray,
    ) -> bool:
        if slots_left < 0:
            return False

        residual = target - trial_aggregate
        total_energy = float(np.sum(target))
        total_peak = float(np.max(target))
        energy_tol = self.config.feasibility_energy_tolerance_ratio * total_energy
        peak_tol = self.config.feasibility_peak_tolerance_ratio * total_peak

        if float(np.sum(residual)) < -energy_tol:
            return False
        if float(np.min(residual)) < -peak_tol:
            return False

        if slots_left == 0:
            return True

        if len(remaining_indices) < slots_left:
            return False

        remaining_energies = np.sort(energies[remaining_indices])
        min_possible_energy = float(np.sum(remaining_energies[:slots_left]))
        max_possible_energy = float(np.sum(remaining_energies[-slots_left:]))
        residual_energy = float(np.sum(residual))
        if residual_energy < min_possible_energy - energy_tol:
            return False
        if residual_energy > max_possible_energy + energy_tol:
            return False

        remaining_peaks = np.sort(peaks[remaining_indices])
        residual_peak = float(np.max(residual))
        max_possible_peak = float(np.sum(remaining_peaks[-slots_left:]))
        if residual_peak > max_possible_peak + peak_tol:
            return False

        return True

    def _rank_candidates(
        self,
        target: np.ndarray,
        aggregate: np.ndarray,
        profiles: np.ndarray,
        candidate_indices: list[int],
        shortlist_size: int,
    ) -> list[int]:
        if not candidate_indices:
            return []

        residual = target - aggregate
        candidate_pool = profiles[candidate_indices].sum(axis=0)
        residual_scale = float(np.max(residual))
        pool_scale = float(np.max(candidate_pool))
        residual_norm = residual / (residual_scale if abs(residual_scale) > 1e-9 else 1.0)
        pool_norm = candidate_pool / (pool_scale if abs(pool_scale) > 1e-9 else 1.0)
        reference = residual_norm / np.clip(pool_norm, 1e-9, None)
        pivot_pairs = select_pivot_pairs(reference, self._num_pivot_pairs)

        shuffled = list(candidate_indices)
        self._rng.shuffle(shuffled)
        scores = np.array([_similarity_index(profiles[idx], pivot_pairs) for idx in shuffled], dtype=int)
        order = np.argsort(scores)[::-1]
        ranked = [shuffled[i] for i in order]
        limit = min(int(shortlist_size), len(ranked))
        return ranked[:limit]

    def _refine_selection(
        self,
        group: GroupTarget,
        target: np.ndarray,
        profiles: np.ndarray,
        state: _GroupState,
        started_perf: float,
    ) -> None:
        current_obj = state.current_objective

        for _ in range(self._refinement_passes):
            improved = False
            selected_set = set(state.selected_local)
            unselected = [idx for idx in range(profiles.shape[0]) if idx not in selected_set]

            for position, selected_idx in enumerate(list(state.selected_local)):
                base_aggregate = state.aggregate - profiles[selected_idx]
                ranked = self._rank_candidates(
                    target=target,
                    aggregate=base_aggregate,
                    profiles=profiles,
                    candidate_indices=unselected,
                    shortlist_size=self._refinement_shortlist_size,
                )

                best_replacement: int | None = None
                best_obj = current_obj
                best_me = state.matching_error_trace[-1]
                for candidate in ranked:
                    trial_aggregate = base_aggregate + profiles[candidate]
                    trial_obj = aggregated_percentage_error(target, trial_aggregate)
                    if trial_obj < best_obj - 1e-9:
                        best_obj = trial_obj
                        best_me = mean_matching_error(target, trial_aggregate)
                        best_replacement = candidate

                if best_replacement is None:
                    continue

                state.selected_local[position] = best_replacement
                state.aggregate = base_aggregate + profiles[best_replacement]
                current_obj = best_obj
                state.current_objective = best_obj
                state.objective_trace.append(best_obj)
                state.matching_error_trace.append(best_me)
                state.iteration_elapsed_seconds.append(float(time.perf_counter() - started_perf))
                selected_set.remove(selected_idx)
                selected_set.add(best_replacement)
                unselected.remove(best_replacement)
                unselected.append(selected_idx)
                state.rejected_local.add(selected_idx)
                improved = True

            if not improved:
                break
