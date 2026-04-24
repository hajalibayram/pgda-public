from __future__ import annotations

from typing import Any

import numpy as np

from pgda import GroupTarget
from pgda.time_series import acf, default_corr_lags, pacf_from_acf


def mean_absolute_percentage_error(target: np.ndarray, estimate: np.ndarray) -> float:
    denom = np.where(np.abs(target) < 1e-9, 1e-9, target)
    return float(np.mean(np.abs((target - estimate) / denom)))


def top_window_mape(
    target: np.ndarray,
    estimate: np.ndarray,
    *,
    quantile: float,
) -> float:
    if target.size == 0:
        return 0.0
    threshold = float(np.quantile(target, quantile))
    mask = target >= threshold
    if not np.any(mask):
        return mean_absolute_percentage_error(target, estimate)
    return mean_absolute_percentage_error(target[mask], estimate[mask])


def peak_error_pct(
    target: np.ndarray,
    estimate: np.ndarray,
) -> float:
    target_peak = float(np.max(target))
    est_peak = float(np.max(estimate))
    denom = target_peak if abs(target_peak) > 1e-9 else 1e-9
    return abs(est_peak - target_peak) / denom


def energy_error_pct(
    target: np.ndarray,
    estimate: np.ndarray,
) -> float:
    target_energy = float(np.sum(target))
    est_energy = float(np.sum(estimate))
    denom = target_energy if abs(target_energy) > 1e-9 else 1e-9
    return abs(est_energy - target_energy) / denom


def pearson_corr(
    target: np.ndarray,
    estimate: np.ndarray,
) -> float:
    if target.size == 0 or estimate.size == 0:
        return 0.0
    if target.shape[0] != estimate.shape[0]:
        raise ValueError("Pearson correlation requires vectors of equal length.")

    target_centered = target - float(np.mean(target))
    estimate_centered = estimate - float(np.mean(estimate))
    target_scale = float(np.linalg.norm(target_centered))
    estimate_scale = float(np.linalg.norm(estimate_centered))

    if target_scale < 1e-12 or estimate_scale < 1e-12:
        return 1.0 if np.allclose(target, estimate, atol=1e-9, rtol=0.0) else 0.0

    corr = float(np.dot(target_centered, estimate_centered) / (target_scale * estimate_scale))
    return float(np.clip(corr, -1.0, 1.0))


def acf_pacf_metrics(
    target: np.ndarray,
    estimate: np.ndarray,
) -> dict[str, float]:
    nlags = default_corr_lags(target.shape[0])
    target_acf = acf(target, nlags)
    estimate_acf = acf(estimate, nlags)
    target_pacf = pacf_from_acf(target_acf)
    estimate_pacf = pacf_from_acf(estimate_acf)
    return {
        "acf_mae": float(np.mean(np.abs(target_acf[1:] - estimate_acf[1:]))) if nlags >= 1 else 0.0,
        "pacf_mae": float(np.mean(np.abs(target_pacf[1:] - estimate_pacf[1:]))) if nlags >= 1 else 0.0,
    }


def high_peak_hit_count(
    *,
    selected_indices: list[int],
    key_to_index: dict[tuple[str, int], int],
    truth_keys: set[tuple[str, int]],
    database_profiles: np.ndarray,
) -> tuple[int, int]:
    if not truth_keys:
        return 0, 0
    truth_indices = [key_to_index[k] for k in truth_keys if k in key_to_index]
    if not truth_indices:
        return 0, 0

    truth_profiles = database_profiles[truth_indices]
    truth_peaks = np.max(truth_profiles, axis=1)
    threshold = float(np.quantile(truth_peaks, 0.90))
    top_mask = truth_peaks >= threshold
    top_indices = {truth_indices[i] for i, flag in enumerate(top_mask) if bool(flag)}
    if not top_indices:
        return 0, 0
    selected_set = set(int(i) for i in selected_indices)
    hit_count = len(top_indices & selected_set)
    return hit_count, len(top_indices)


def build_group_diagnostics(
    *,
    group: GroupTarget,
    target: np.ndarray,
    estimate: np.ndarray,
    selected_indices: list[int],
    key_to_index: dict[tuple[str, int], int],
    truth_keys: set[tuple[str, int]],
    database_profiles: np.ndarray,
) -> dict[str, Any]:
    top_hits, top_count = high_peak_hit_count(
        selected_indices=selected_indices,
        key_to_index=key_to_index,
        truth_keys=truth_keys,
        database_profiles=database_profiles,
    )
    corr_metrics = acf_pacf_metrics(target, estimate)
    return {
        "peak_error_pct": peak_error_pct(target, estimate),
        "energy_error_pct": energy_error_pct(target, estimate),
        "pearson_corr": pearson_corr(target, estimate),
        "acf_mae": float(corr_metrics["acf_mae"]),
        "pacf_mae": float(corr_metrics["pacf_mae"]),
        "top10_window_mape": top_window_mape(target, estimate, quantile=0.90),
        "top_truth_peak_hits": top_hits,
        "top_truth_peak_count": top_count,
        "top_truth_peak_hit_rate": (top_hits / top_count) if top_count > 0 else 0.0,
    }
