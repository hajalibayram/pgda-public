from __future__ import annotations

import csv
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import numpy as np
import pandas as pd

from pgda import GroupTarget, LoadDatabase
from pgda.time_series import acf, default_corr_lags, pacf_from_acf

if TYPE_CHECKING:
    from .simulation import SimulationBundle

def extract_group_index(name: str) -> str:
    suffix = name.split("_")[-1]
    if suffix.isdigit():
        return suffix
    digits = "".join(ch for ch in name if ch.isdigit())
    return digits or name

def sanitize_path_token(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in value)


def build_time_axis(
    n_steps: int,
    epoch_values: list[int] | None,
) -> tuple[np.ndarray | pd.DatetimeIndex, str, bool]:
    if epoch_values is not None and len(epoch_values) == n_steps:
        x = pd.to_datetime(np.array(epoch_values, dtype=np.int64), unit="s", utc=True)
        return x, "Date time (UTC)", True
    return np.arange(n_steps, dtype=int), "timestep", False


def apply_time_axis_format(ax: plt.Axes, use_datetime_axis: bool) -> None:
    if not use_datetime_axis:
        return
    locator = mdates.AutoDateLocator()
    formatter = mdates.ConciseDateFormatter(locator, show_offset=False)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(formatter)


def plot_aggregate_only(
    *,
    ax: plt.Axes,
    x: np.ndarray | pd.DatetimeIndex,
    x_label: str,
    real: np.ndarray,
    pgda_estimate: np.ndarray,
    use_datetime_axis: bool,
    title: str,
) -> None:
    ax.plot(x, real, label="Real aggregate", linewidth=2.2, color="#1f77b4", linestyle="--")
    ax.plot(x, pgda_estimate, label="PGDA disaggregated", linewidth=2.2, color="#d62728")
    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel("load")
    ax.legend()
    ax.grid(alpha=0.2, linewidth=0.6)
    apply_time_axis_format(ax, use_datetime_axis)

def plot_aggregate_with_profiles(
    *,
    ax: plt.Axes,
    x: np.ndarray | pd.DatetimeIndex,
    x_label: str,
    real_aggregate: np.ndarray,
    pgda_aggregate: np.ndarray,
    real_profiles: np.ndarray,
    synthetic_profiles: np.ndarray,
    use_datetime_axis: bool,
    title: str,
) -> None:
    font_size = float(plt.rcParams.get("font.size", 10.0)) * 2.0
    synthetic_count = synthetic_profiles.shape[0]
    real_count = real_profiles.shape[0]
    syn_alpha = float(np.clip(6.0 / max(8.0, float(max(1, synthetic_count))), 0.10, 0.45))
    real_alpha = float(np.clip(6.0 / max(8.0, float(max(1, real_count))), 0.10, 0.45))

    for i, profile in enumerate(real_profiles):
        label = "Individual real" if i == 0 else "_nolegend_"
        ax.plot(x, profile, color="#1f77b4", alpha=real_alpha, linewidth=1.0, label=label, linestyle="--")

    for i, profile in enumerate(synthetic_profiles):
        label = "Individual selected" if i == 0 else "_nolegend_"
        ax.plot(x, profile, color="#d62728", alpha=syn_alpha, linewidth=1.0, label=label)

    ax.plot(x, real_aggregate, color="#1f77b4", linewidth=2.4, label="Aggregate real", linestyle="--")
    ax.plot(x, pgda_aggregate, color="#d62728", linewidth=2.4, label="Aggregate PGDA")

    legend_handles = [
        Line2D([0], [0], color="#1f77b4", linestyle="--", linewidth=1.2, alpha=1.0, label="Individual real"),
        Line2D([0], [0], color="#d62728", linestyle="-", linewidth=1.2, alpha=1.0, label="Individual selected"),
        Line2D([0], [0], color="#1f77b4", linestyle="--", linewidth=2.4, label="Aggregate real"),
        Line2D([0], [0], color="#d62728", linestyle="-", linewidth=2.4, label="Aggregate PGDA"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="upper left",
        # bbox_to_anchor=(1.01, 1.0),
        fontsize=font_size,
        frameon=True,
        ncol=1,
    )

    ax.set_title(title, fontsize=font_size)
    ax.set_xlabel(x_label, fontsize=font_size)
    ax.set_ylabel("Load", fontsize=font_size)
    ax.tick_params(axis="both", which="major", labelsize=font_size)
    ax.grid(alpha=0.2, linewidth=0.6)
    apply_time_axis_format(ax, use_datetime_axis)

def plot_group_line_comparisons(
    groups: list[GroupTarget],
    bundle: SimulationBundle,
    *,
    database: LoadDatabase,
    profile_keys: list[tuple[str, int]],
    ground_truth: dict[str, list[tuple[str, int]]],
    epoch_values: list[int] | None,
    output_dir: Path,
) -> None:
    lines_dir = output_dir / "group_lines"
    lines_dir.mkdir(parents=True, exist_ok=True)

    key_to_idx = {str(k): i for i, k in enumerate(profile_keys)}

    for group in groups:
        pgda_estimate = np.asarray(bundle.pgda_aggregates_by_group[group.name], dtype=float)
        real = group.aggregate_profile
        selected_indices = bundle.selected_indices_by_group[group.name]
        if selected_indices and max(selected_indices) >= database.n_profiles:
            raise ValueError(
                f"Selected profile index out of range for {group.name}. "
                "Current candidate pool differs from the simulation run."
            )
        selected_profiles = database.profiles[selected_indices]
        truth_keys = [str(k) for k in ground_truth.get(group.name, [])]
        truth_indices = [key_to_idx[k] for k in truth_keys if k in key_to_idx]
        truth_profiles = database.profiles[truth_indices] if truth_indices else np.empty((0, real.shape[0]))
        x, x_label, use_datetime_axis = build_time_axis(real.shape[0], epoch_values)

        fig_agg, ax_agg = plt.subplots(figsize=(12.5, 4.8))
        plot_aggregate_only(
            ax=ax_agg,
            x=x,
            x_label=x_label,
            real=real,
            pgda_estimate=pgda_estimate,
            use_datetime_axis=use_datetime_axis,
            title=f"{group.name} | Aggregate comparison",
        )
        fig_agg.tight_layout()
        fig_agg.savefig(lines_dir / f"{group.name}_aggregate_comparison.png", dpi=200)
        plt.close(fig_agg)

        fig_profiles, ax_profiles = plt.subplots(figsize=(18, 5.2))
        plot_aggregate_with_profiles(
            ax=ax_profiles,
            x=x,
            x_label=x_label,
            real_aggregate=real,
            pgda_aggregate=pgda_estimate,
            real_profiles=truth_profiles,
            synthetic_profiles=selected_profiles,
            use_datetime_axis=use_datetime_axis,
            title=(
                rf"$g={extract_group_index(group.name)},\ N_g = {group.exact_count}$ "
                "| Individual and aggregate load profiles"
            ),
        )
        fig_profiles.tight_layout()
        dpi = 1000 if group.name == "group_5" else 200
        fig_profiles.savefig(
            lines_dir / f"{group.name}_profiles_with_aggregate.png",
            dpi=dpi,
            bbox_inches="tight",
        )
        plt.close(fig_profiles)

        # nlags = default_corr_lags(real.shape[0])
        # lags = np.arange(nlags + 1)
        # real_acf = acf(real, nlags)
        # pgda_acf = acf(pgda_estimate, nlags)
        # real_pacf = pacf_from_acf(real_acf)
        # pgda_pacf = pacf_from_acf(pgda_acf)
        #
        # fig_corr, (ax_acf, ax_pacf) = plt.subplots(2, 1, figsize=(10.5, 7.0), sharex=True)
        # ax_acf.plot(lags, real_acf, marker="o", linewidth=1.8, color="#1f77b4", linestyle="--", label="Real")
        # ax_acf.plot(lags, pgda_acf, marker="o", linewidth=1.8, color="#d62728", label="PGDA")
        # ax_acf.set_title(f"{group.name} | ACF comparison")
        # ax_acf.set_ylabel("ACF")
        # ax_acf.set_ylim(-1, 1)
        # ax_acf.grid(alpha=0.2, linewidth=0.6)
        # ax_acf.legend()
        #
        # ax_pacf.plot(lags, real_pacf, marker="o", linewidth=1.8, color="#1f77b4", linestyle="--", label="Real")
        # ax_pacf.plot(lags, pgda_pacf, marker="o", linewidth=1.8, color="#d62728", label="PGDA")
        # ax_pacf.set_title(f"{group.name} | PACF comparison")
        # ax_pacf.set_xlabel("Lag")
        # ax_pacf.set_ylabel("PACF")
        # ax_pacf.set_ylim(-1, 1)
        # ax_pacf.grid(alpha=0.2, linewidth=0.6)
        #
        # fig_corr.tight_layout()
        # fig_corr.savefig(lines_dir / f"{group.name}_acf_pacf_comparison.png", dpi=200)
        #
        # plt.close(fig_corr)


def plot_aggregate_with_profiles2(
    *,
    ax: plt.Axes,
    x: np.ndarray | pd.DatetimeIndex,
    x_label: str,
    real_aggregate: np.ndarray,
    pgda_aggregate: np.ndarray,
    real_profiles: np.ndarray,
    real_keys: list[str],
    synthetic_profiles: np.ndarray,
    synthetic_keys: list[str],
    use_datetime_axis: bool,
    title: str,
) -> None:
    synthetic_count = synthetic_profiles.shape[0]
    real_count = real_profiles.shape[0]
    syn_alpha = float(np.clip(6.0 / max(8.0, float(max(1, synthetic_count))), 0.10, 0.45))
    real_alpha = float(np.clip(6.0 / max(8.0, float(max(1, real_count))), 0.10, 0.45))

    for i, profile in enumerate(real_profiles):
        label = f"Real: {real_keys[i]}" if i < len(real_keys) else f"Real #{i + 1}"
        ax.plot(x, profile, color="#1f77b4", alpha=real_alpha, linewidth=1.0, label=label, linestyle="--")

    for i, profile in enumerate(synthetic_profiles):
        label = f"Synthetic: {synthetic_keys[i]}" if i < len(synthetic_keys) else f"Synthetic #{i + 1}"
        ax.plot(x, profile, color="#d62728", alpha=syn_alpha, linewidth=1.0, label=label)

    ax.plot(x, real_aggregate, color="#1f77b4", linewidth=2.4, label="Aggregate: real", linestyle="--")
    ax.plot(x, pgda_aggregate, color="#d62728", linewidth=2.4, label="Aggregate: PGDA")

    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel("load")
    ax.grid(alpha=0.2, linewidth=0.6)
    apply_time_axis_format(ax, use_datetime_axis)


def plot_group_line_comparisons2(
    groups: list[GroupTarget],
    bundle: SimulationBundle,
    *,
    database: LoadDatabase,
    profile_keys: list[tuple[str, int]],
    ground_truth: dict[str, list[tuple[str, int]]],
    epoch_values: list[int] | None,
    output_dir: Path,
) -> None:
    lines_dir = output_dir / "group_lines"
    lines_dir.mkdir(parents=True, exist_ok=True)

    key_to_idx = {str(k): i for i, k in enumerate(profile_keys)}

    for group in groups:
        pgda_estimate = np.asarray(bundle.pgda_aggregates_by_group[group.name], dtype=float)
        real = group.aggregate_profile
        selected_indices = bundle.selected_indices_by_group[group.name]
        if selected_indices and max(selected_indices) >= database.n_profiles:
            raise ValueError(
                f"Selected profile index out of range for {group.name}. "
                "Current candidate pool differs from the simulation run."
            )
        selected_profiles = database.profiles[selected_indices]
        selected_keys = [str(profile_keys[idx]) for idx in selected_indices]
        truth_keys = [str(k) for k in ground_truth.get(group.name, [])]
        truth_indices = [key_to_idx[k] for k in truth_keys if k in key_to_idx]
        truth_profiles = database.profiles[truth_indices] if truth_indices else np.empty((0, real.shape[0]))
        x, x_label, use_datetime_axis = build_time_axis(real.shape[0], epoch_values)

        fig_agg, ax_agg = plt.subplots(figsize=(12.5, 4.8))
        plot_aggregate_only(
            ax=ax_agg,
            x=x,
            x_label=x_label,
            real=real,
            pgda_estimate=pgda_estimate,
            use_datetime_axis=use_datetime_axis,
            title=f"{group.name} | Aggregate comparison",
        )
        fig_agg.tight_layout()
        fig_agg.savefig(lines_dir / f"{group.name}_aggregate_comparison.png", dpi=200)
        plt.close(fig_agg)

        fig_profiles, ax_profiles = plt.subplots(figsize=(18, 5.2))
        plot_aggregate_with_profiles(
            ax=ax_profiles,
            x=x,
            x_label=x_label,
            real_aggregate=real,
            pgda_aggregate=pgda_estimate,
            real_profiles=truth_profiles,
            real_keys=truth_keys,
            synthetic_profiles=selected_profiles,
            synthetic_keys=selected_keys,
            use_datetime_axis=use_datetime_axis,
            title=(
                f"{group.name} | Profiles + aggregates "
                f"(real={truth_profiles.shape[0]}, synthetic={selected_profiles.shape[0]})"
            ),
        )
        ax_profiles.legend(
            loc="upper left",
            bbox_to_anchor=(1.01, 1.0),
            fontsize=6,
            frameon=True,
            ncol=1,
        )
        fig_profiles.tight_layout()
        fig_profiles.savefig(
            lines_dir / f"{group.name}_profiles_with_aggregate.png",
            dpi=200,
            bbox_inches="tight",
        )
        plt.close(fig_profiles)

        nlags = default_corr_lags(real.shape[0])
        lags = np.arange(nlags + 1)
        real_acf = acf(real, nlags)
        pgda_acf = acf(pgda_estimate, nlags)
        real_pacf = pacf_from_acf(real_acf)
        pgda_pacf = pacf_from_acf(pgda_acf)

        fig_corr, (ax_acf, ax_pacf) = plt.subplots(2, 1, figsize=(10.5, 7.0), sharex=True)
        ax_acf.plot(lags, real_acf, marker="o", linewidth=1.8, color="#1f77b4", linestyle="--", label="Real")
        ax_acf.plot(lags, pgda_acf, marker="o", linewidth=1.8, color="#d62728", label="PGDA")
        ax_acf.set_title(f"{group.name} | ACF comparison")
        ax_acf.set_ylabel("ACF")
        ax_acf.set_ylim(-1, 1)
        ax_acf.grid(alpha=0.2, linewidth=0.6)
        ax_acf.legend()

        ax_pacf.plot(lags, real_pacf, marker="o", linewidth=1.8, color="#1f77b4", linestyle="--", label="Real")
        ax_pacf.plot(lags, pgda_pacf, marker="o", linewidth=1.8, color="#d62728", label="PGDA")
        ax_pacf.set_title(f"{group.name} | PACF comparison")
        ax_pacf.set_xlabel("Lag")
        ax_pacf.set_ylabel("PACF")
        ax_pacf.set_ylim(-1, 1)
        ax_pacf.grid(alpha=0.2, linewidth=0.6)

        fig_corr.tight_layout()
        fig_corr.savefig(lines_dir / f"{group.name}_acf_pacf_comparison.png", dpi=200)
        plt.close(fig_corr)


def plot_iteration_me(
    *,
    groups: list[GroupTarget],
    bundle: SimulationBundle,
    output_dir: Path,
) -> None:
    me_dir = output_dir / "iteration_me"
    me_dir.mkdir(parents=True, exist_ok=True)

    combined_fig, combined_ax = plt.subplots(figsize=(13, 5.2))
    combined_x_label = "optimization iteration elapsed seconds"
    plotted_any = False

    for group in groups:
        me_trace = np.asarray(bundle.iteration_me_by_group.get(group.name, np.array([])), dtype=float)
        elapsed = np.asarray(
            bundle.iteration_elapsed_seconds_by_group.get(group.name, np.array([])),
            dtype=float,
        )
        if me_trace.size == 0:
            continue
        if elapsed.size != me_trace.size:
            elapsed = np.arange(me_trace.size, dtype=float)
            x_label = "optimization iteration"
        else:
            x_label = "optimization iteration elapsed seconds"
        runtime = float(bundle.group_runtime_seconds_by_group.get(group.name, np.nan))

        fig, ax = plt.subplots(figsize=(12.5, 4.8))
        ax.plot(elapsed, me_trace, linewidth=1.8, color="#d62728", label="ME")
        ax.axhline(0.0, color="#444444", linewidth=1.0, linestyle="--", alpha=0.7)
        title = f"{group.name} | Optimization Iteration ME"
        if np.isfinite(runtime):
            title += f" (total={runtime:.3f}s)"
        ax.set_title(title)
        ax.set_xlabel(x_label)
        ax.set_ylabel("ME")
        ax.grid(alpha=0.2, linewidth=0.6)
        ax.legend(loc="best")
        fig.tight_layout()
        fig.savefig(me_dir / f"{sanitize_path_token(group.name)}_me.png", dpi=200)
        plt.close(fig)

        combined_ax.plot(elapsed, me_trace, linewidth=1.25, alpha=0.9, label=group.name)
        combined_x_label = x_label
        plotted_any = True

    combined_ax.axhline(0.0, color="#444444", linewidth=1.0, linestyle="--", alpha=0.7)
    combined_ax.set_title("Optimization Iteration ME Across Groups")
    combined_ax.set_xlabel(combined_x_label)
    combined_ax.set_ylabel("ME")
    combined_ax.grid(alpha=0.2, linewidth=0.6)
    if plotted_any:
        combined_ax.legend(
            loc="upper left",
            bbox_to_anchor=(1.01, 1.0),
            fontsize=7,
            frameon=True,
            ncol=1,
        )
    combined_fig.tight_layout()
    combined_fig.savefig(me_dir / "all_groups_me.png", dpi=200, bbox_inches="tight")
    plt.close(combined_fig)


def plot_group_overview_summaries(
    *,
    groups: list[GroupTarget],
    bundle: SimulationBundle,
    output_dir: Path,
) -> None:
    overview_dir = output_dir / "group_overview"
    overview_dir.mkdir(parents=True, exist_ok=True)

    row_by_group = {str(row.get("group", "")): row for row in bundle.rows}
    names: list[str] = []
    runtime_vals: list[float] = []
    final_me_vals: list[float] = []
    hit_rate_vals: list[float] = []
    size_vals: list[int] = []
    for group in groups:
        row = row_by_group.get(group.name, {})
        runtime = float(row.get("pgda_group_runtime_seconds", np.nan))
        if not np.isfinite(runtime):
            runtime = float(bundle.group_runtime_seconds_by_group.get(group.name, np.nan))

        final_me = float(row.get("pgda_me", np.nan))
        if not np.isfinite(final_me):
            trace = np.asarray(bundle.iteration_me_by_group.get(group.name, np.array([])), dtype=float)
            if trace.size > 0:
                final_me = float(trace[-1])

        hit_rate = float(row.get("pgda_hit_rate", np.nan))
        if not np.isfinite(hit_rate):
            hit_rate = 0.0

        if np.isfinite(runtime) and np.isfinite(final_me):
            names.append(group.name)
            runtime_vals.append(runtime)
            final_me_vals.append(final_me)
            hit_rate_vals.append(hit_rate)
            size_vals.append(int(group.exact_count))

    if names:
        runtime_arr = np.asarray(runtime_vals, dtype=float)
        final_me_arr = np.asarray(final_me_vals, dtype=float)
        hit_rate_arr = np.asarray(hit_rate_vals, dtype=float)
        size_arr = np.asarray(size_vals, dtype=float)
        marker_sizes = 40.0 + 16.0 * np.sqrt(np.maximum(size_arr, 1.0))

        fig, ax = plt.subplots(figsize=(9.5, 6.2))
        scatter = ax.scatter(
            runtime_arr,
            final_me_arr,
            c=np.clip(hit_rate_arr, 0.0, 1.0),
            s=marker_sizes,
            cmap="viridis",
            alpha=0.9,
            edgecolors="white",
            linewidths=0.7,
        )
        ax.set_title("Group Runtime vs Final Matching Error")
        ax.set_xlabel("Runtime per group (seconds)")
        ax.set_ylabel("Final matching error")
        ax.grid(alpha=0.2, linewidth=0.6)
        cbar = fig.colorbar(scatter, ax=ax, pad=0.02)
        cbar.set_label("Hit rate")

        annotate_idx = set(np.argsort(runtime_arr)[-3:].tolist())
        annotate_idx.update(np.argsort(final_me_arr)[-3:].tolist())
        for idx in sorted(annotate_idx):
            ax.annotate(
                names[idx],
                (runtime_arr[idx], final_me_arr[idx]),
                textcoords="offset points",
                xytext=(5, 4),
                fontsize=8,
            )

        fig.tight_layout()
        fig.savefig(overview_dir / "runtime_vs_final_me_scatter.png", dpi=200)
        plt.close(fig)

    heatmap_names: list[str] = []
    heatmap_traces: list[np.ndarray] = []
    for group in groups:
        trace = np.asarray(bundle.iteration_me_by_group.get(group.name, np.array([])), dtype=float)
        if trace.size > 0:
            heatmap_names.append(group.name)
            heatmap_traces.append(trace)

    if heatmap_traces:
        final_me = np.array([trace[-1] for trace in heatmap_traces], dtype=float)
        order = np.argsort(final_me)[::-1]
        sorted_names = [heatmap_names[i] for i in order]
        sorted_traces = [heatmap_traces[i] for i in order]

        max_steps = max(trace.size for trace in sorted_traces)
        heat = np.full((len(sorted_traces), max_steps), np.nan, dtype=float)
        for row_idx, trace in enumerate(sorted_traces):
            heat[row_idx, : trace.size] = trace

        finite_vals = heat[np.isfinite(heat)]
        max_abs = float(np.max(np.abs(finite_vals))) if finite_vals.size else 1.0
        if max_abs <= 1e-12:
            max_abs = 1.0

        fig_h = max(4.5, 0.30 * len(sorted_names))
        fig, ax = plt.subplots(figsize=(11.5, fig_h))
        im = ax.imshow(
            heat,
            aspect="auto",
            interpolation="nearest",
            cmap="RdBu_r",
            vmin=-max_abs,
            vmax=max_abs,
        )
        ax.set_title("All Groups: Optimization-Iteration Matching Error Heatmap")
        ax.set_xlabel("Optimization iteration")
        ax.set_ylabel("Group (sorted by final ME)")
        if len(sorted_names) <= 40:
            ax.set_yticks(np.arange(len(sorted_names)))
            ax.set_yticklabels(sorted_names)
        cbar = fig.colorbar(im, ax=ax, pad=0.02)
        cbar.set_label("Matching error")
        fig.tight_layout()
        fig.savefig(overview_dir / "all_groups_me_heatmap.png", dpi=220, bbox_inches="tight")
        plt.close(fig)


def plot_hit_rate_diagnostics(
    *,
    groups: list[GroupTarget],
    bundle: SimulationBundle,
    database: LoadDatabase,
    profile_keys: list[tuple[str, int]],
    ground_truth: dict[str, list[tuple[str, int]]],
    output_dir: Path,
) -> None:
    key_to_idx = {key: i for i, key in enumerate(profile_keys)}
    row_by_group = {str(row["group"]): row for row in bundle.rows}

    rank_hits: dict[int, list[int]] = {}
    for group in groups:
        truth_keys = ground_truth.get(group.name, [])
        truth_indices = [key_to_idx[key] for key in truth_keys if key in key_to_idx]
        if not truth_indices:
            continue
        selected_set = set(bundle.selected_indices_by_group.get(group.name, []))
        truth_peaks = np.max(database.profiles[truth_indices], axis=1)
        order = np.argsort(-truth_peaks)
        for rank_pos, local_pos in enumerate(order, start=1):
            profile_idx = truth_indices[int(local_pos)]
            hit = int(profile_idx in selected_set)
            rank_hits.setdefault(rank_pos, []).append(hit)

    rank_rows: list[dict[str, float | int]] = []
    if rank_hits:
        ranks = sorted(rank_hits.keys())
        rank_rates = [float(np.mean(rank_hits[rank])) for rank in ranks]
        rank_counts = [len(rank_hits[rank]) for rank in ranks]
        rank_rows = [
            {
                "peak_rank": int(rank),
                "n_members": int(count),
                "hit_rate": float(rate),
            }
            for rank, count, rate in zip(ranks, rank_counts, rank_rates)
        ]

        fig, ax1 = plt.subplots(figsize=(8.5, 5))
        ax1.plot(ranks, rank_rates, marker="o", color="#d62728", linewidth=2.0)
        ax1.set_title("Hit Rate vs Member Peak Rank")
        ax1.set_xlabel("Member peak rank within true group (1 = highest peak)")
        ax1.set_ylabel("Hit rate")
        ax1.set_ylim(0, 1)
        ax1.grid(alpha=0.2, linewidth=0.6)

        ax2 = ax1.twinx()
        ax2.bar(ranks, rank_counts, color="#1f77b4", alpha=0.20, width=0.8)
        ax2.set_ylabel("Support count")
        fig.tight_layout()
        fig.savefig(output_dir / "hit_rate_vs_peak_rank.png", dpi=200)
        plt.close(fig)

    with (output_dir / "hit_rate_by_peak_rank.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["peak_rank", "n_members", "hit_rate"])
        writer.writeheader()
        for row in rank_rows:
            writer.writerow(row)

    size_to_hit_rates: dict[int, list[float]] = {}
    scatter_sizes: list[int] = []
    scatter_hits: list[float] = []
    for group in groups:
        row = row_by_group.get(group.name)
        if row is None:
            continue
        hit_rate = float(row["pgda_hit_rate"])
        size = int(group.exact_count)
        size_to_hit_rates.setdefault(size, []).append(hit_rate)
        scatter_sizes.append(size)
        scatter_hits.append(hit_rate)

    size_rows: list[dict[str, float | int]] = []
    if size_to_hit_rates:
        unique_sizes = sorted(size_to_hit_rates.keys())
        mean_hit = [float(np.mean(size_to_hit_rates[size])) for size in unique_sizes]
        median_hit = [float(np.median(size_to_hit_rates[size])) for size in unique_sizes]
        counts = [len(size_to_hit_rates[size]) for size in unique_sizes]
        size_rows = [
            {
                "group_size": int(size),
                "n_groups": int(count),
                "mean_hit_rate": float(mean),
                "median_hit_rate": float(median),
            }
            for size, count, mean, median in zip(unique_sizes, counts, mean_hit, median_hit)
        ]

        fig, ax = plt.subplots(figsize=(8.5, 5))
        ax.scatter(scatter_sizes, scatter_hits, color="#7f7f7f", alpha=0.7, label="Per group")
        ax.plot(unique_sizes, mean_hit, color="#d62728", marker="o", linewidth=2.0, label="Mean by size")
        ax.set_title("Hit Rate vs Group Size")
        ax.set_xlabel("Group size (exact_count)")
        ax.set_ylabel("Hit rate")
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.2, linewidth=0.6)
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / "hit_rate_vs_group_size.png", dpi=200)
        plt.close(fig)

    with (output_dir / "hit_rate_by_group_size.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["group_size", "n_groups", "mean_hit_rate", "median_hit_rate"])
        writer.writeheader()
        for row in size_rows:
            writer.writerow(row)


def plot_comparisons(
    rows: list[dict[str, float | int | str]],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    ok_rows = [row for row in rows if str(row.get("status", "ok")) == "ok"]
    if not ok_rows:
        raise ValueError("No successful group results available for plotting.")

    labels = [str(row["group"]) for row in ok_rows]
    x = np.arange(len(labels))

    pgda_me = np.array([float(row["pgda_me"]) for row in ok_rows])
    pgda_hit = np.array([float(row["pgda_hit_rate"]) for row in ok_rows])
    pgda_pearson = np.array([float(row["pgda_pearson_corr"]) for row in ok_rows])

    fig, ax = plt.subplots(figsize=(max(12, 0.9 * len(labels)), 5))
    ax.bar(x, pgda_me, width=0.65, label="PGDA")
    ax.set_title("Per-Group Matching Error (ME)")
    ax.set_ylabel("ME")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(output_dir / "comparison_me_bar.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(max(12, 0.9 * len(labels)), 5))
    ax.bar(x, pgda_hit, width=0.65, label="PGDA")
    ax.set_title("Per-Group Membership Hit Rate")
    ax.set_ylabel("Hit rate")
    ax.set_ylim(0, 1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(output_dir / "comparison_hit_rate_bar.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(pgda_me, pgda_hit, alpha=0.9)
    ax.set_title("ME vs Hit Rate")
    ax.set_xlabel("ME")
    ax.set_ylabel("Hit rate")
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(output_dir / "comparison_me_vs_hit_scatter.png", dpi=200)
    plt.close(fig)

    pearson_order = np.argsort(pgda_pearson)
    pearson_labels = [labels[i] for i in pearson_order]
    pearson_values = pgda_pearson[pearson_order]
    pearson_hit = pgda_hit[pearson_order]
    y = np.arange(len(pearson_labels))

    fig_height = max(4.5, 0.36 * len(pearson_labels))
    fig, ax = plt.subplots(figsize=(10.5, fig_height))
    colors = plt.cm.viridis(np.clip(pearson_hit, 0.0, 1.0))
    ax.hlines(y=y, xmin=0.0, xmax=pearson_values, color="#cfc7dd", linewidth=2.0, zorder=1)
    ax.scatter(pearson_values, y, s=70, c=colors, edgecolors="white", linewidths=0.8, zorder=2)
    ax.axvline(float(np.mean(pearson_values)), color="#9467bd", linestyle="--", linewidth=1.3, alpha=0.9)
    ax.text(
        float(np.mean(pearson_values)),
        len(y) - 0.35,
        f"mean={np.mean(pearson_values):.3f}",
        color="#6f4c9b",
        fontsize=9,
        ha="left",
        va="bottom",
    )
    ax.set_title("Per-Group Pearson Correlation (sorted)")
    ax.set_xlabel("Pearson r")
    ax.set_ylabel("Group")
    ax.set_yticks(y)
    ax.set_yticklabels(pearson_labels)
    lower = min(-0.05, float(np.min(pearson_values)) - 0.03)
    ax.set_xlim(lower, 1.01)
    ax.grid(axis="x", alpha=0.2, linewidth=0.6)
    sm = plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(vmin=0.0, vmax=1.0))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, pad=0.02)
    cbar.set_label("Hit rate")
    fig.tight_layout()
    fig.savefig(output_dir / "comparison_pearson_bar.png", dpi=200)
    plt.close(fig)

    with (output_dir / "comparison_metrics.csv").open("w", newline="") as f:
        base_columns = [
            "group",
            "exact_count",
            "status",
            "error_message",
            "pgda_me",
            "pgda_hits",
            "pgda_hit_rate",
            "pgda_pearson_corr",
        ]
        extra_columns: list[str] = []
        for row in rows:
            for column in row.keys():
                if column not in base_columns and column not in extra_columns:
                    extra_columns.append(str(column))
        writer = csv.DictWriter(
            f,
            fieldnames=base_columns + extra_columns,
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def detect_baseline_methods(rows: list[dict[str, float | int | str]]) -> list[str]:
    methods: set[str] = set()
    for row in rows:
        for key in row.keys():
            key_str = str(key)
            if key_str.endswith("_status") and key_str != "status":
                methods.add(key_str[: -len("_status")])
    return sorted(methods)


def plot_baseline_comparisons(
    rows: list[dict[str, float | int | str]],
    output_dir: Path,
) -> None:
    methods = detect_baseline_methods(rows)
    if not methods:
        return

    baseline_dir = output_dir / "baseline_comparisons"
    baseline_dir.mkdir(parents=True, exist_ok=True)
    pgda_ok_rows = [row for row in rows if str(row.get("status", "ok")) == "ok"]
    if not pgda_ok_rows:
        return

    for method in methods:
        status_col = f"{method}_status"
        me_col = f"{method}_me"
        hit_col = f"{method}_hit_rate"
        pearson_col = f"{method}_pearson_corr"
        runtime_col = f"{method}_group_runtime_seconds"

        pair_rows = [
            row
            for row in pgda_ok_rows
            if str(row.get(status_col, "")).lower() == "ok"
            and row.get(me_col, "") != ""
            and row.get(hit_col, "") != ""
            and row.get(pearson_col, "") != ""
            and row.get(runtime_col, "") != ""
        ]
        if not pair_rows:
            continue

        labels = [str(row["group"]) for row in pair_rows]
        x = np.arange(len(labels))
        width = 0.38

        pgda_me = np.array([float(row["pgda_me"]) for row in pair_rows], dtype=float)
        baseline_me = np.array([float(row[me_col]) for row in pair_rows], dtype=float)
        pgda_hit = np.array([float(row["pgda_hit_rate"]) for row in pair_rows], dtype=float)
        baseline_hit = np.array([float(row[hit_col]) for row in pair_rows], dtype=float)
        pgda_pearson = np.array([float(row["pgda_pearson_corr"]) for row in pair_rows], dtype=float)
        baseline_pearson = np.array([float(row[pearson_col]) for row in pair_rows], dtype=float)
        pgda_runtime = np.array([float(row["pgda_group_runtime_seconds"]) for row in pair_rows], dtype=float)
        baseline_runtime = np.array([float(row[runtime_col]) for row in pair_rows], dtype=float)

        fig, ax = plt.subplots(figsize=(max(12, 0.9 * len(labels)), 5))
        ax.bar(x - width / 2.0, pgda_me, width=width, label="PGDA", color="#4c78a8")
        ax.bar(x + width / 2.0, baseline_me, width=width, label=method.upper(), color="#f58518")
        ax.set_title(f"Matching Error (ME): PGDA vs {method.upper()}")
        ax.set_ylabel("ME")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.legend()
        fig.tight_layout()
        fig.savefig(baseline_dir / f"{method}_vs_pgda_me_bar.png", dpi=200)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(max(12, 0.9 * len(labels)), 5))
        ax.bar(x - width / 2.0, pgda_hit, width=width, label="PGDA", color="#4c78a8")
        ax.bar(x + width / 2.0, baseline_hit, width=width, label=method.upper(), color="#f58518")
        ax.set_title(f"Hit Rate: PGDA vs {method.upper()}")
        ax.set_ylabel("Hit rate")
        ax.set_ylim(0, 1)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.legend()
        fig.tight_layout()
        fig.savefig(baseline_dir / f"{method}_vs_pgda_hit_rate_bar.png", dpi=200)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(max(12, 0.9 * len(labels)), 5))
        ax.bar(x - width / 2.0, pgda_pearson, width=width, label="PGDA", color="#4c78a8")
        ax.bar(x + width / 2.0, baseline_pearson, width=width, label=method.upper(), color="#f58518")
        ax.set_title(f"Pearson Correlation: PGDA vs {method.upper()}")
        ax.set_ylabel("Pearson r")
        ax.set_ylim(-0.1, 1.0)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.legend()
        fig.tight_layout()
        fig.savefig(baseline_dir / f"{method}_vs_pgda_pearson_bar.png", dpi=200)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(max(12, 0.9 * len(labels)), 5))
        ax.bar(x - width / 2.0, pgda_runtime, width=width, label="PGDA", color="#4c78a8")
        ax.bar(x + width / 2.0, baseline_runtime, width=width, label=method.upper(), color="#f58518")
        ax.set_title(f"Group Runtime: PGDA vs {method.upper()}")
        ax.set_ylabel("seconds")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.legend()
        fig.tight_layout()
        fig.savefig(baseline_dir / f"{method}_vs_pgda_runtime_bar.png", dpi=200)
        plt.close(fig)

        with (baseline_dir / f"{method}_vs_pgda_metrics.csv").open("w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "group",
                    "pgda_me",
                    f"{method}_me",
                    "pgda_hit_rate",
                    f"{method}_hit_rate",
                    "pgda_pearson_corr",
                    f"{method}_pearson_corr",
                    "pgda_group_runtime_seconds",
                    f"{method}_group_runtime_seconds",
                ],
            )
            writer.writeheader()
            for row in pair_rows:
                writer.writerow(
                    {
                        "group": row["group"],
                        "pgda_me": row["pgda_me"],
                        f"{method}_me": row[me_col],
                        "pgda_hit_rate": row["pgda_hit_rate"],
                        f"{method}_hit_rate": row[hit_col],
                        "pgda_pearson_corr": row["pgda_pearson_corr"],
                        f"{method}_pearson_corr": row[pearson_col],
                        "pgda_group_runtime_seconds": row["pgda_group_runtime_seconds"],
                        f"{method}_group_runtime_seconds": row[runtime_col],
                    }
                )
