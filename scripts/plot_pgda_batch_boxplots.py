from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from pgda_script_common import PROJECT_ROOT, configure_mpl_cache

configure_mpl_cache(PROJECT_ROOT / ".mpl-cache")

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from pgda_plot_common import (
    DEFAULT_METRICS,
    METHOD_STYLE,
    collect_batch_rows as _collect_batch_rows,
    compute_metric_ylim as _compute_metric_ylim,
    group_axis_label as _group_axis_label,
    group_sort_key as _group_sort_key,
    is_plain_hit_rate_metric as _is_plain_hit_rate_metric,
    metric_display_name as _metric_display_name,
    metric_file_token as _metric_file_token,
    parse_csv_strings as _parse_csv_strings,
    resolve_from_project as _resolve_from_project,
    scenario_date_label as _scenario_date_label,
)


def _group_plot_sort_key(group_name: str, exact_count: int | None) -> tuple[int, tuple[int, str]]:
    size_key = exact_count if exact_count is not None else 10**9
    return size_key, _group_sort_key(group_name)


def _scenario_group_entries(scenario_df: pd.DataFrame) -> list[tuple[str, int | None]]:
    group_entries: list[tuple[str, int | None]] = []
    for group in scenario_df["group"].astype(str).unique().tolist():
        exact_count_values = pd.to_numeric(
            scenario_df.loc[scenario_df["group"] == group, "exact_count"],
            errors="coerce",
        ).dropna()
        exact_count_value = int(exact_count_values.iloc[0]) if not exact_count_values.empty else None
        group_entries.append((group, exact_count_value))
    group_entries.sort(key=lambda item: _group_plot_sort_key(item[0], item[1]))
    return group_entries


def _plot_metric_boxplots(
    *,
    df: pd.DataFrame,
    metric: str,
    output_dir: Path,
) -> list[dict[str, object]]:
    summaries: list[dict[str, object]] = []
    scenarios = sorted(df["scenario_slug"].dropna().astype(str).unique().tolist())
    metric_label = _metric_display_name(metric)
    metric_token = _metric_file_token(metric)

    for scenario in scenarios:
        scenario_df = df[df["scenario_slug"] == scenario]
        if scenario_df.empty:
            continue
        is_plain_hit_rate = _is_plain_hit_rate_metric(metric)

        group_entries = _scenario_group_entries(scenario_df)

        values_by_group: list[np.ndarray] = []
        keep_groups: list[str] = []
        tick_labels: list[str] = []
        exact_counts_by_group: list[int | None] = []

        for group, fallback_exact_count in group_entries:
            group_df = scenario_df.loc[scenario_df["group"] == group]
            numeric_values = pd.to_numeric(group_df[metric], errors="coerce").dropna()
            if numeric_values.empty:
                continue
            arr = numeric_values.to_numpy(dtype=float)
            values_by_group.append(arr)
            keep_groups.append(group)
            exact_count_values = pd.to_numeric(group_df["exact_count"], errors="coerce").dropna()
            if exact_count_values.empty:
                exact_count_value = fallback_exact_count
                if is_plain_hit_rate:
                    tick_labels.append(_group_axis_label(group))
                else:
                    tick_labels.append(group)
            else:
                exact_count_value = int(exact_count_values.iloc[0])
                if is_plain_hit_rate:
                    tick_labels.append(_group_axis_label(group))
                else:
                    tick_labels.append(f"{group}\n(k={exact_count_value})")
            exact_counts_by_group.append(exact_count_value)
            summaries.append(
                {
                    "scenario": scenario,
                    "metric": metric,
                    "group": group,
                    "exact_count": exact_count_value if exact_count_value is not None else "",
                    "n_runs": int(arr.shape[0]),
                    "mean": float(np.mean(arr)),
                    "median": float(np.median(arr)),
                    "std": float(np.std(arr)),
                    "min": float(np.min(arr)),
                    "q1": float(np.quantile(arr, 0.25)),
                    "q3": float(np.quantile(arr, 0.75)),
                    "max": float(np.max(arr)),
                }
            )

        if not values_by_group:
            continue

        fig_width = max(9.0, 0.85 * len(keep_groups))
        fig, ax = plt.subplots(figsize=(fig_width, 5.3))
        bp = ax.boxplot(values_by_group, tick_labels=tick_labels, patch_artist=True, showmeans=True)
        for box in bp["boxes"]:
            box.set(facecolor="#b9d7ea", edgecolor="#2c5d75", linewidth=1.2)
        for median in bp["medians"]:
            median.set(color="#a11d33", linewidth=1.6)
        for whisker in bp["whiskers"]:
            whisker.set(color="#2c5d75", linewidth=1.0)
        for cap in bp["caps"]:
            cap.set(color="#2c5d75", linewidth=1.0)
        for mean in bp["means"]:
            mean.set(marker="o", markerfacecolor="#f4a259", markeredgecolor="#8a4b08", markersize=5)
        for flier in bp["fliers"]:
            flier.set(marker=".", markerfacecolor="#555555", markeredgecolor="#555555", alpha=0.4)

        # Overlay raw points so spread across runs is visible.
        rng = np.random.default_rng(20260414)
        for i, arr in enumerate(values_by_group, start=1):
            jitter = rng.uniform(-0.12, 0.12, size=arr.shape[0])
            ax.scatter(
                np.full(arr.shape[0], float(i)) + jitter,
                arr,
                s=14,
                color="#1f2933",
                alpha=0.35,
                linewidths=0.0,
                zorder=3,
            )

        y_limits = _compute_metric_ylim(metric, values_by_group)
        if y_limits is not None:
            ax.set_ylim(*y_limits)

        # Reserve top headroom so the k=... cluster labels stay clear of the boxplots.
        y_min, y_max = ax.get_ylim()
        y_span = y_max - y_min if y_max > y_min else 1.0
        y_max_with_headroom = y_max + 0.14 * y_span
        ax.set_ylim(y_min, y_max_with_headroom)

        y_min, y_max = ax.get_ylim()
        y_span = y_max - y_min if y_max > y_min else 1.0
        annotation_y = y_max - 0.03 * y_span

        cluster_start = 1
        for i in range(1, len(exact_counts_by_group)):
            if exact_counts_by_group[i] != exact_counts_by_group[i - 1]:
                ax.axvline(i + 0.5, color="#8c8c8c", linestyle="--", linewidth=0.9, alpha=0.8, zorder=1)
                cluster_end = i
                cluster_mid = (cluster_start + cluster_end) / 2.0
                size_label = exact_counts_by_group[i - 1]
                if size_label is not None:
                    ax.text(
                        cluster_mid,
                        annotation_y,
                        rf"$N_g={size_label}$" if is_plain_hit_rate else f"k={size_label}",
                        ha="center",
                        va="top",
                        fontsize=16 if is_plain_hit_rate else 14,
                        color="#444444",
                        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.7, "pad": 1.5},
                    )
                cluster_start = i + 1
        if exact_counts_by_group:
            cluster_mid = (cluster_start + len(exact_counts_by_group)) / 2.0
            size_label = exact_counts_by_group[-1]
            if size_label is not None:
                ax.text(
                    cluster_mid,
                    annotation_y,
                    rf"$N_g={size_label}$" if is_plain_hit_rate else f"k={size_label}",
                    ha="center",
                    va="top",
                    fontsize=12 if is_plain_hit_rate else 10,
                    color="#444444",
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.7, "pad": 1.5},
                )

        if is_plain_hit_rate:
            scenario_date_label = _scenario_date_label(scenario_df, scenario)
            ax.set_title(f"Hit Rate by Group - ({scenario_date_label})", fontsize=24)
            ax.set_xlabel(r"Group ($g$)", fontsize=20)
            ax.set_ylabel(metric_label, fontsize=20)
            ax.tick_params(axis="x", rotation=45, labelsize=16)
            ax.tick_params(axis="y", labelsize=16)
        else:
            ax.set_title(f"{metric_label} by Group, Sorted by Exact Count ({scenario})", fontsize=24)
            ax.set_xlabel("Group", fontsize=20)
            ax.set_ylabel(metric_label, fontsize=20)
            ax.tick_params(axis="x", rotation=45, labelsize=16)
            ax.tick_params(axis="y", labelsize=16)
        ax.grid(axis="y", alpha=0.25, linewidth=0.6)
        fig.tight_layout()

        scenario_dir = output_dir / scenario
        scenario_dir.mkdir(parents=True, exist_ok=True)
        figure_path = scenario_dir / f"{metric_token}_boxplot.png"
        fig.savefig(figure_path, dpi=220)
        plt.close(fig)

    return summaries


def _plot_comparative_boxplots(
    *,
    df: pd.DataFrame,
    pgda_metric: str,
    output_dir: Path,
) -> None:
    metric_suffix = pgda_metric[len("pgda_") :]
    method_metrics: list[tuple[str, str]] = []
    for method in ("pgda", "random", "greedy"):
        metric_col = f"{method}_{metric_suffix}"
        if metric_col in df.columns:
            method_metrics.append((method, metric_col))
    if len(method_metrics) <= 1:
        return

    scenario_list = sorted(df["scenario_slug"].dropna().astype(str).unique().tolist())
    metric_label = _metric_display_name(pgda_metric)
    metric_token = _metric_file_token(pgda_metric)

    for scenario in scenario_list:
        scenario_df = df[df["scenario_slug"] == scenario]
        if scenario_df.empty:
            continue
        is_plain_hit_rate = _is_plain_hit_rate_metric(pgda_metric)
        group_entries = _scenario_group_entries(scenario_df)

        groups: list[str] = []
        exact_counts: list[int | None] = []
        tick_labels: list[str] = []
        method_values: dict[str, list[np.ndarray | None]] = {method: [] for method, _ in method_metrics}
        all_values: list[np.ndarray] = []

        for group, fallback_exact_count in group_entries:
            group_df = scenario_df.loc[scenario_df["group"] == group]
            exact_count_values = pd.to_numeric(group_df["exact_count"], errors="coerce").dropna()
            exact_count = int(exact_count_values.iloc[0]) if not exact_count_values.empty else fallback_exact_count

            has_any = False
            per_method_arrays: dict[str, np.ndarray | None] = {}
            for method, metric_col in method_metrics:
                use_rows = group_df
                status_col = f"{method}_status"
                if method != "pgda" and status_col in group_df.columns:
                    use_rows = use_rows[use_rows[status_col].astype(str).str.lower() == "ok"]
                values = pd.to_numeric(use_rows[metric_col], errors="coerce").dropna().to_numpy(dtype=float)
                if values.size > 0:
                    per_method_arrays[method] = values
                    all_values.append(values)
                    has_any = True
                else:
                    per_method_arrays[method] = None
            if not has_any:
                continue

            groups.append(group)
            exact_counts.append(exact_count)
            if exact_count is None:
                if is_plain_hit_rate:
                    tick_labels.append(_group_axis_label(group))
                else:
                    tick_labels.append(group)
            else:
                if is_plain_hit_rate:
                    tick_labels.append(_group_axis_label(group))
                else:
                    tick_labels.append(f"{group}\n(k={exact_count})")
            for method, _metric_col in method_metrics:
                method_values[method].append(per_method_arrays[method])

        if not groups:
            continue

        active_methods = [method for method, _metric_col in method_metrics if any(v is not None for v in method_values[method])]
        if len(active_methods) <= 1:
            continue

        group_positions = np.arange(1, len(groups) + 1, dtype=float)
        method_count = len(active_methods)
        width = min(0.72 / method_count, 0.24)
        offsets = np.linspace(-width * (method_count - 1) / 2.0, width * (method_count - 1) / 2.0, method_count)

        fig_width = max(9.0, 0.85 * len(groups))
        fig, ax = plt.subplots(figsize=(fig_width, 5.6))

        for method_idx, method in enumerate(active_methods):
            label, fill_color, edge_color = METHOD_STYLE.get(method, (method.upper(), "#b9d7ea", "#2c5d75"))
            for group_idx, values in enumerate(method_values[method]):
                if values is None or values.size == 0:
                    continue
                pos = group_positions[group_idx] + offsets[method_idx]
                bp = ax.boxplot(
                    [values],
                    positions=[pos],
                    widths=width * 0.9,
                    patch_artist=True,
                    showmeans=True,
                    manage_ticks=False,
                )
                bp["boxes"][0].set(facecolor=fill_color, edgecolor=edge_color, linewidth=1.2)
                bp["medians"][0].set(color="#a11d33", linewidth=1.4)
                bp["whiskers"][0].set(color=edge_color, linewidth=1.0)
                bp["whiskers"][1].set(color=edge_color, linewidth=1.0)
                bp["caps"][0].set(color=edge_color, linewidth=1.0)
                bp["caps"][1].set(color=edge_color, linewidth=1.0)
                bp["means"][0].set(marker="o", markerfacecolor="#f4a259", markeredgecolor="#8a4b08", markersize=4.5)
                bp["fliers"][0].set(marker=".", markerfacecolor="#555555", markeredgecolor="#555555", alpha=0.35)

                rng = np.random.default_rng(20260415 + method_idx)
                jitter = rng.uniform(-0.06, 0.06, size=values.shape[0])
                ax.scatter(
                    np.full(values.shape[0], pos) + jitter,
                    values,
                    s=12,
                    color="#1f2933",
                    alpha=0.28,
                    linewidths=0.0,
                    zorder=3,
                )

        if all_values:
            y_limits = _compute_metric_ylim(pgda_metric, all_values)
            if y_limits is not None:
                ax.set_ylim(*y_limits)

        y_min, y_max = ax.get_ylim()
        y_span = y_max - y_min if y_max > y_min else 1.0
        y_max_with_headroom = y_max + 0.14 * y_span
        ax.set_ylim(y_min, y_max_with_headroom)

        y_min, y_max = ax.get_ylim()
        y_span = y_max - y_min if y_max > y_min else 1.0
        annotation_y = y_max - 0.03 * y_span

        cluster_start = 1
        for i in range(1, len(exact_counts)):
            if exact_counts[i] != exact_counts[i - 1]:
                ax.axvline(i + 0.5, color="#8c8c8c", linestyle="--", linewidth=0.9, alpha=0.8, zorder=1)
                cluster_end = i
                cluster_mid = (cluster_start + cluster_end) / 2.0
                size_label = exact_counts[i - 1]
                if size_label is not None:
                    ax.text(
                        cluster_mid,
                        annotation_y,
                        rf"$N_g={size_label}$" if is_plain_hit_rate else f"k={size_label}",
                        ha="center",
                        va="top",
                        fontsize=11 if is_plain_hit_rate else 9,
                        color="#444444",
                        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.7, "pad": 1.5},
                    )
                cluster_start = i + 1
        if exact_counts:
            cluster_mid = (cluster_start + len(exact_counts)) / 2.0
            size_label = exact_counts[-1]
            if size_label is not None:
                ax.text(
                    cluster_mid,
                    annotation_y,
                    rf"$N_g={size_label}$" if is_plain_hit_rate else f"k={size_label}",
                    ha="center",
                    va="top",
                    fontsize=11 if is_plain_hit_rate else 9,
                    color="#444444",
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.7, "pad": 1.5},
                )

        legend_handles = []
        for method in active_methods:
            label, fill_color, edge_color = METHOD_STYLE.get(method, (method.upper(), "#b9d7ea", "#2c5d75"))
            legend_handles.append(Patch(facecolor=fill_color, edgecolor=edge_color, label=label))
        ax.legend(handles=legend_handles, loc="best", framealpha=0.9)

        ax.set_xticks(group_positions)
        if is_plain_hit_rate:
            scenario_date_label = _scenario_date_label(scenario_df, scenario)
            ax.set_xticklabels(tick_labels, rotation=45, fontsize=12)
            ax.tick_params(axis="y", labelsize=12)
            ax.set_title(f"Hit Rate by Group - ({scenario_date_label})", fontsize=17)
            ax.set_xlabel("Group (g=)", fontsize=14)
            ax.set_ylabel(metric_label, fontsize=14)
        else:
            ax.set_xticklabels(tick_labels, rotation=45)
            ax.set_title(f"{metric_label} Comparison (PGDA vs Baselines), Sorted by Exact Count ({scenario})")
            ax.set_xlabel("Group")
            ax.set_ylabel(metric_label)
        ax.grid(axis="y", alpha=0.25, linewidth=0.6)
        fig.tight_layout()

        scenario_dir = output_dir / scenario
        scenario_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(scenario_dir / f"comparative_{metric_token}_boxplot.png", dpi=220)
        plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Aggregate repeated PGDA batch runs and plot per-group boxplots for "
            "ME, hit rate, and related metrics."
        )
    )
    parser.add_argument("--batch-dir", required=True, help="Batch experiment directory.")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory for plots. Default: <batch-dir>/batch_boxplots",
    )
    parser.add_argument(
        "--metrics",
        default=",".join(DEFAULT_METRICS),
        help="Comma-separated metric columns to plot.",
    )
    parser.add_argument(
        "--include-baselines",
        action="store_true",
        help="Include detected baseline metrics (e.g., random_hit_rate, greedy_me).",
    )
    args = parser.parse_args()

    batch_dir = _resolve_from_project(args.batch_dir)
    if not batch_dir.exists():
        raise FileNotFoundError(f"Batch directory not found: {batch_dir}")

    output_dir = (
        _resolve_from_project(args.output_dir)
        if args.output_dir
        else (batch_dir / "batch_boxplots").resolve()
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    # Remove old boxplot images so stale plots from previous styling/version
    # changes are not mixed with freshly generated outputs.
    for old_plot in output_dir.rglob("*_boxplot.png"):
        old_plot.unlink()

    df, warnings = _collect_batch_rows(batch_dir)
    if df.empty:
        print("[PGDA Batch Plot] No successful run rows found in batch output.", flush=True)
        if warnings:
            warn_path = output_dir / "warnings.txt"
            warn_path.write_text("\n".join(warnings) + "\n", encoding="utf-8")
            print(f"[PGDA Batch Plot] Warnings written to {warn_path}", flush=True)
        return 1

    for col in ("group", "scenario_slug", "date", "group_count", "run_name"):
        if col not in df.columns:
            df[col] = ""
    df["group"] = df["group"].astype(str)
    df["scenario_slug"] = df["scenario_slug"].astype(str)

    selected_metrics = _parse_csv_strings(args.metrics)
    # Preserve order while dropping duplicates.
    deduped_metrics: list[str] = []
    seen: set[str] = set()
    for metric in selected_metrics:
        if metric not in seen:
            seen.add(metric)
            deduped_metrics.append(metric)

    available_metrics = [metric for metric in deduped_metrics if metric in df.columns]
    if not available_metrics:
        raise ValueError(
            "None of the requested metrics are present in batch rows. "
            f"Requested={deduped_metrics}"
        )

    raw_metrics_csv = output_dir / "batch_group_metrics_raw.csv"
    df.to_csv(raw_metrics_csv, index=False)

    all_summaries: list[dict[str, object]] = []
    for metric in available_metrics:
        summaries = _plot_metric_boxplots(df=df, metric=metric, output_dir=output_dir)
        all_summaries.extend(summaries)
        if args.include_baselines and metric.startswith("pgda_"):
            _plot_comparative_boxplots(df=df, pgda_metric=metric, output_dir=output_dir)

    summary_csv = output_dir / "batch_group_metric_summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "scenario",
                "metric",
                "group",
                "exact_count",
                "n_runs",
                "mean",
                "median",
                "std",
                "min",
                "q1",
                "q3",
                "max",
            ],
        )
        writer.writeheader()
        for row in all_summaries:
            writer.writerow(row)

    if warnings:
        warn_path = output_dir / "warnings.txt"
        warn_path.write_text("\n".join(warnings) + "\n", encoding="utf-8")
        print(f"[PGDA Batch Plot] Warnings written to {warn_path}", flush=True)

    print(f"[PGDA Batch Plot] Raw table: {raw_metrics_csv}", flush=True)
    print(f"[PGDA Batch Plot] Summary table: {summary_csv}", flush=True)
    print(f"[PGDA Batch Plot] Plots directory: {output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
