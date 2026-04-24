from __future__ import annotations

import argparse
import re
from pathlib import Path

from pgda_script_common import PROJECT_ROOT, configure_mpl_cache

configure_mpl_cache(PROJECT_ROOT / ".mpl-cache")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pgda_plot_common import (
    DEFAULT_METRICS,
    collect_batch_rows,
    compute_metric_ylim,
    metric_display_name,
    metric_file_token,
    parse_csv_strings,
    resolve_from_project,
)


def _discover_levels_from_sweep_dir(sweep_dir: Path) -> list[tuple[int, Path]]:
    sweep_runs_csv = sweep_dir / "sweep_runs.csv"
    levels: list[tuple[int, Path]] = []

    if sweep_runs_csv.exists():
        runs = pd.read_csv(sweep_runs_csv)
        for _, row in runs.iterrows():
            status = str(row.get("status", "")).strip().lower()
            if status and status != "ok":
                continue
            level = row.get("level_percent", None)
            batch_dir_value = row.get("batch_dir", None)
            if level is None or batch_dir_value is None:
                continue
            batch_dir = Path(str(batch_dir_value))
            if not batch_dir.is_absolute():
                batch_dir = (sweep_dir / batch_dir).resolve()
            if batch_dir.exists():
                levels.append((int(level), batch_dir))

    if levels:
        return sorted(levels, key=lambda item: item[0])

    # Fallback: scan direct children named like *_p010, *_p100, etc.
    for child in sorted(sweep_dir.iterdir()):
        if not child.is_dir():
            continue
        match = re.search(r"_p(\d{3})$", child.name)
        if not match:
            continue
        levels.append((int(match.group(1)), child))

    return sorted(levels, key=lambda item: item[0])


def _select_metrics(df: pd.DataFrame, raw_metrics: str, include_baselines: bool) -> list[str]:
    requested = parse_csv_strings(raw_metrics)
    if not requested:
        requested = list(DEFAULT_METRICS)

    deduped: list[str] = []
    seen: set[str] = set()
    for metric in requested:
        if metric not in seen:
            seen.add(metric)
            deduped.append(metric)

    chosen = [metric for metric in deduped if metric in df.columns]

    if include_baselines:
        for metric in list(chosen):
            if not metric.startswith("pgda_"):
                continue
            suffix = metric[len("pgda_") :]
            for method in ("random", "greedy"):
                baseline_metric = f"{method}_{suffix}"
                if baseline_metric in df.columns and baseline_metric not in chosen:
                    chosen.append(baseline_metric)

    return chosen


def _plot_metric_by_fraction(
    *,
    df: pd.DataFrame,
    metric: str,
    output_dir: Path,
) -> list[dict[str, object]]:
    scenario_rows: list[dict[str, object]] = []
    scenario_list = sorted(df["scenario_slug"].dropna().astype(str).unique().tolist())
    metric_label = metric_display_name(metric)
    metric_token = metric_file_token(metric)

    for scenario in scenario_list:
        scenario_df = df[df["scenario_slug"] == scenario]
        if scenario_df.empty:
            continue

        level_values: list[np.ndarray] = []
        level_labels: list[str] = []

        for level in sorted(scenario_df["level_percent"].dropna().astype(int).unique().tolist()):
            level_df = scenario_df.loc[scenario_df["level_percent"] == level]
            values = pd.to_numeric(level_df[metric], errors="coerce").dropna().to_numpy(dtype=float)
            if values.size == 0:
                continue
            level_values.append(values)
            level_labels.append(f"{level}%")
            scenario_rows.append(
                {
                    "scenario": scenario,
                    "metric": metric,
                    "level_percent": int(level),
                    "n": int(values.size),
                    "mean": float(np.mean(values)),
                    "std": float(np.std(values, ddof=0)),
                    "median": float(np.median(values)),
                    "q25": float(np.quantile(values, 0.25)),
                    "q75": float(np.quantile(values, 0.75)),
                    "min": float(np.min(values)),
                    "max": float(np.max(values)),
                }
            )

        if not level_values:
            continue

        fig_width = max(8.0, 0.65 * len(level_values) + 2.8)
        fig, ax = plt.subplots(figsize=(fig_width, 5.0))
        bp = ax.boxplot(level_values, tick_labels=level_labels, patch_artist=True, showfliers=False)
        for patch in bp["boxes"]:
            patch.set_facecolor("#9dc3d9")
            patch.set_edgecolor("#355b73")
            patch.set_alpha(0.9)
        for median in bp["medians"]:
            median.set_color("#1f2f3a")
            median.set_linewidth(1.2)

        y_limits = compute_metric_ylim(metric, level_values)
        if y_limits is not None:
            ax.set_ylim(*y_limits)

        ax.set_title(f"{metric_label} by Randomness Fraction ({scenario})")
        ax.set_xlabel("Randomness Fraction")
        ax.set_ylabel(metric_label)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

        scenario_dir = output_dir / scenario
        scenario_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(scenario_dir / f"{metric_token}_by_fraction_boxplot.png", dpi=220, bbox_inches="tight")
        plt.close(fig)

    return scenario_rows


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Plot cross-fraction PGDA sweep boxplots (all levels in one figure per metric/scenario)."
    )
    parser.add_argument("--sweep-dir", required=True, help="Sweep study directory under outputs/pgda_randomness/")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Optional output directory. Default: <sweep-dir>/sweep_boxplots",
    )
    parser.add_argument(
        "--metrics",
        default=",".join(DEFAULT_METRICS),
        help="Comma-separated metric columns to plot.",
    )
    parser.add_argument(
        "--include-baselines",
        action="store_true",
        help="Also include matching baseline metrics when present.",
    )
    args = parser.parse_args()

    sweep_dir = resolve_from_project(args.sweep_dir)
    if not sweep_dir.exists():
        raise FileNotFoundError(f"Sweep directory not found: {sweep_dir}")

    output_dir = resolve_from_project(args.output_dir) if args.output_dir else (sweep_dir / "sweep_boxplots")
    output_dir.mkdir(parents=True, exist_ok=True)

    discovered_levels = _discover_levels_from_sweep_dir(sweep_dir)
    if not discovered_levels:
        raise RuntimeError(f"No sweep level directories found in {sweep_dir}")

    all_rows: list[pd.DataFrame] = []
    warnings: list[str] = []
    for level, batch_dir in discovered_levels:
        try:
            batch_df, batch_warnings = collect_batch_rows(batch_dir)
        except FileNotFoundError:
            warnings.append(f"Skipping level {level}: missing batch outputs in {batch_dir}")
            continue
        warnings.extend(batch_warnings)
        if batch_df.empty:
            warnings.append(f"Skipping level {level}: no successful rows in {batch_dir}")
            continue
        batch_df["level_percent"] = int(level)
        batch_df["fraction"] = float(level) / 100.0
        all_rows.append(batch_df)

    if not all_rows:
        raise RuntimeError("No successful run rows were found across sweep levels.")

    df = pd.concat(all_rows, ignore_index=True)
    for col in ("group", "scenario_slug", "date", "group_count", "run_name"):
        if col in df.columns:
            df[col] = df[col].astype(str)

    selected_metrics = _select_metrics(df, args.metrics, args.include_baselines)
    if not selected_metrics:
        raise RuntimeError("None of the requested metrics are available in the sweep rows.")

    summary_rows: list[dict[str, object]] = []
    for metric in selected_metrics:
        summary_rows.extend(_plot_metric_by_fraction(df=df, metric=metric, output_dir=output_dir))

    raw_csv = output_dir / "sweep_group_metrics_raw.csv"
    df.to_csv(raw_csv, index=False)

    summary_csv = output_dir / "sweep_group_metric_summary.csv"
    if summary_rows:
        pd.DataFrame(summary_rows).sort_values(
            by=["scenario", "metric", "level_percent"]
        ).to_csv(summary_csv, index=False)

    print(f"[PGDA Sweep Plot] Sweep dir: {sweep_dir}", flush=True)
    print(f"[PGDA Sweep Plot] Output dir: {output_dir}", flush=True)
    print(f"[PGDA Sweep Plot] Raw table: {raw_csv}", flush=True)
    print(f"[PGDA Sweep Plot] Summary table: {summary_csv}", flush=True)
    if warnings:
        print(f"[PGDA Sweep Plot] Warnings: {len(warnings)}", flush=True)
        for line in warnings[:10]:
            print(f"[PGDA Sweep Plot]   {line}", flush=True)
        if len(warnings) > 10:
            print(f"[PGDA Sweep Plot]   ... and {len(warnings) - 10} more", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
