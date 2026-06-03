from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Use a writable cache location in restricted environments.
if "MPLCONFIGDIR" not in os.environ:
    os.environ["MPLCONFIGDIR"] = str(Path("/tmp/matplotlib-cache"))

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pgda import load_aggregate_problem
from pgda.time_series import acf, pacf_from_acf
from pgda_script_common import resolve_from_project

DEFAULT_BATCH_CSVS = [
    PROJECT_ROOT / "outputs" / "pgda_batch" / "paper_v1_with_baselines" / "batch_boxplots" / "batch_group_metrics_raw.csv",
    PROJECT_ROOT / "outputs" / "pgda_batch" / "paper_v2_with_baselines" / "batch_boxplots" / "batch_group_metrics_raw.csv",
    PROJECT_ROOT / "outputs" / "pgda_batch" / "paper_v3_with_baselines" / "batch_boxplots" / "batch_group_metrics_raw.csv",
]

TITLE_FONTSIZE = 24
AXIS_LABEL_FONTSIZE = 20
TICK_FONTSIZE = 16
LEGEND_FONTSIZE = 14
MODERN_CASE_COLORS = ["#2563EB", "#14B8A6", "#F97316", "#A855F7"]


@dataclass(slots=True, frozen=True)
class SelectedCase:
    label: str
    experiment_name: str
    batch_dir: str
    run_name: str
    date: str
    group_count: int
    seed: int
    group: str
    exact_count: int
    pgda_me: float
    pgda_hit_rate: float
    pgda_pearson_corr: float

    @property
    def simulation_dir(self) -> Path:
        return (
            Path(self.batch_dir)
            / self.run_name
            / "benchmarks"
            / f"date_{self.date}"
            / f"groups_{self.group_count}"
            / "simulation"
        )


@dataclass(slots=True)
class CaseCurves:
    case: SelectedCase
    target: np.ndarray
    pgda: np.ndarray
    epoch_values: list[int] | None
    selected_indices: list[int]


@dataclass(slots=True)
class CaseContributionData:
    case: SelectedCase
    true_profiles: np.ndarray
    true_indices_sorted: list[int]
    true_contrib_pct: np.ndarray
    selected_profiles: np.ndarray
    selected_indices_sorted: list[int]
    selected_contrib_pct: np.ndarray
    selected_true_mask: np.ndarray
    dominant_top_k: int
    dominant_recovered: int
    exact_hits: int


def _resolve_path(path: str | Path) -> Path:
    return resolve_from_project(path)


def _load_batch_rows(csv_paths: list[Path]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for path in csv_paths:
        if not path.exists():
            raise FileNotFoundError(f"Batch CSV not found: {path}")
        df = pd.read_csv(path)
        batch_dir = path.parent.parent.resolve()
        df["experiment_name"] = batch_dir.name
        df["batch_dir"] = str(batch_dir)
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    return out


def _build_case(row: pd.Series, *, label: str) -> SelectedCase:
    default_batch_dir = str((PROJECT_ROOT / "outputs" / "pgda_batch" / str(row["experiment_name"])).resolve())
    return SelectedCase(
        label=label,
        experiment_name=str(row["experiment_name"]),
        batch_dir=str(row.get("batch_dir", default_batch_dir)),
        run_name=str(row["run_name"]),
        date=str(row["date"]),
        group_count=int(row["group_count"]),
        seed=int(row["seed"]),
        group=str(row["group"]),
        exact_count=int(row["exact_count"]),
        pgda_me=float(row["pgda_me"]),
        pgda_hit_rate=float(row["pgda_hit_rate"]),
        pgda_pearson_corr=float(row["pgda_pearson_corr"]),
    )


def _select_cases(rows: pd.DataFrame, *, metric: str) -> list[SelectedCase]:
    if metric not in rows.columns:
        raise ValueError(f"Metric {metric!r} not found in batch rows.")

    valid = rows.loc[rows["status"] == "ok"].copy()
    valid["_metric_numeric"] = pd.to_numeric(valid[metric], errors="coerce")
    valid = valid.loc[valid["_metric_numeric"].notna()].copy()
    if valid.empty:
        raise RuntimeError("No successful rows available for case selection.")

    best_row = valid.loc[valid["_metric_numeric"].idxmin()]
    worst_row = valid.loc[valid["_metric_numeric"].idxmax()]
    if int(best_row.name) == int(worst_row.name):
        ordered = valid.sort_values("_metric_numeric", ascending=False)
        worst_row = ordered.iloc[1] if len(ordered) > 1 else ordered.iloc[0]

    return [
        _build_case(best_row, label="Best"),
        _build_case(worst_row, label="Worst"),
    ]


def _select_acf_pacf_cases(rows: pd.DataFrame, *, metric: str) -> list[SelectedCase]:
    if metric not in rows.columns:
        raise ValueError(f"Metric {metric!r} not found in batch rows.")

    valid = rows.loc[rows["status"] == "ok"].copy()
    valid["_metric_numeric"] = pd.to_numeric(valid[metric], errors="coerce")
    valid = valid.loc[valid["_metric_numeric"].notna()].copy()
    if valid.empty:
        raise RuntimeError("No successful rows available for case selection.")

    best_idx = int(valid["_metric_numeric"].idxmin())
    worst_idx = int(valid["_metric_numeric"].idxmax())
    if best_idx == worst_idx and len(valid) > 1:
        ordered = valid.sort_values("_metric_numeric", ascending=False)
        worst_idx = int(ordered.index[1])

    mean_metric = float(valid["_metric_numeric"].mean())
    candidates = valid.loc[~valid.index.isin([best_idx, worst_idx])]
    if candidates.empty:
        candidates = valid
    mean_idx = int((candidates["_metric_numeric"] - mean_metric).abs().idxmin())

    return [
        _build_case(valid.loc[best_idx], label="Best"),
        _build_case(valid.loc[mean_idx], label="Mean"),
        _build_case(valid.loc[worst_idx], label="Worst"),
    ]


def _load_case_curves(case: SelectedCase) -> CaseCurves:
    curves_path = case.simulation_dir / "curves.npz"
    json_path = case.simulation_dir / "simulation.json"
    if not curves_path.exists() or not json_path.exists():
        raise FileNotFoundError(
            f"Simulation bundle not found for case {case.label} at {case.simulation_dir}"
        )

    with np.load(curves_path, allow_pickle=True) as npz:
        group_names = [str(v) for v in npz["group_names"].tolist()]
        real = np.asarray(npz["real"], dtype=float)
        pgda = np.asarray(npz["pgda"], dtype=float)

    try:
        idx = group_names.index(case.group)
    except ValueError as exc:
        raise RuntimeError(
            f"Group {case.group!r} not found in {curves_path}. "
            f"Available groups: {group_names[:5]}..."
        ) from exc

    with json_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    epoch_values_raw = payload.get("epoch_values")
    epoch_values: list[int] | None = None
    if isinstance(epoch_values_raw, list) and epoch_values_raw:
        epoch_values = [int(v) for v in epoch_values_raw]
    selected_raw = payload.get("selected_indices_by_group", {}).get(case.group, [])
    selected_indices = [int(v) for v in selected_raw]

    return CaseCurves(
        case=case,
        target=np.asarray(real[idx], dtype=float),
        pgda=np.asarray(pgda[idx], dtype=float),
        epoch_values=epoch_values,
        selected_indices=selected_indices,
    )

def _case_title(case: SelectedCase) -> str:
    return (
        f"{case.label}: {case.group} | date={case.date} | seed={case.seed} | "
        f"k={case.exact_count} | ME={case.pgda_me:.3f} | hit={100.0 * case.pgda_hit_rate:.1f}%"
    )


def _apply_axis_fontsizes(ax: plt.Axes) -> None:
    ax.tick_params(axis="both", labelsize=TICK_FONTSIZE)


def _plot_target_vs_pgda(case_curves: list[CaseCurves], *, output_path: Path, dpi: int) -> None:
    fig, axes = plt.subplots(len(case_curves), 1, figsize=(12, 7), sharex=True)
    if len(case_curves) == 1:
        axes = [axes]

    for ax, item in zip(axes, case_curves):
        x = np.arange(item.target.shape[0], dtype=int)
        ax.plot(x, item.target, label="Target aggregate", linewidth=2.0)
        ax.plot(x, item.pgda, label="PGDA reconstruction", linewidth=1.8)
        ax.set_title(_case_title(item.case), fontsize=TITLE_FONTSIZE)
        ax.set_ylabel("Load", fontsize=AXIS_LABEL_FONTSIZE)
        ax.grid(alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)
        _apply_axis_fontsizes(ax)

    axes[-1].set_xlabel("Time step", fontsize=AXIS_LABEL_FONTSIZE)
    fig.suptitle("Qualitative Case View: Target vs PGDA Reconstruction", fontsize=TITLE_FONTSIZE)
    fig.tight_layout(rect=[0, 0.02, 1, 0.97])
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)


def _plot_residuals(case_curves: list[CaseCurves], *, output_path: Path, dpi: int) -> None:
    fig, axes = plt.subplots(len(case_curves), 1, figsize=(12, 6), sharex=True)
    if len(case_curves) == 1:
        axes = [axes]

    for ax, item in zip(axes, case_curves):
        x = np.arange(item.target.shape[0], dtype=int)
        residual = item.target - item.pgda
        ax.plot(x, residual, color="tab:red", linewidth=1.6)
        ax.axhline(0.0, color="black", linewidth=1.0, alpha=0.6)
        ax.set_title(_case_title(item.case), fontsize=TITLE_FONTSIZE)
        ax.set_ylabel("Target - PGDA", fontsize=AXIS_LABEL_FONTSIZE)
        ax.grid(alpha=0.3)
        _apply_axis_fontsizes(ax)

    axes[-1].set_xlabel("Time step", fontsize=AXIS_LABEL_FONTSIZE)
    fig.suptitle("Qualitative Case View: Residual Profiles", fontsize=TITLE_FONTSIZE)
    fig.tight_layout(rect=[0, 0.02, 1, 0.97])
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)


def _plot_acf_pacf(
    case_curves: list[CaseCurves],
    *,
    output_path: Path,
    max_lags: int,
    figure_size: tuple[float, float],
    lag_step_minutes: float | None,
    dpi: int,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=figure_size, sharex=False, sharey=False)
    ax_acf, ax_pacf = axes

    for i, item in enumerate(case_curves):
        color = MODERN_CASE_COLORS[i % len(MODERN_CASE_COLORS)]
        nlags = int(max(1, min(max_lags, item.target.shape[0] - 1)))
        lags = np.arange(nlags + 1, dtype=int)
        if lag_step_minutes is not None:
            x_lags = lags.astype(float) * (float(lag_step_minutes) / 60.0)
        else:
            x_lags = lags
        target_acf = acf(item.target, nlags)
        pgda_acf = acf(item.pgda, nlags)
        target_pacf = pacf_from_acf(target_acf)
        pgda_pacf = pacf_from_acf(pgda_acf)

        ax_acf.plot(
            x_lags,
            target_acf,
            color=color,
            linestyle="-",
            linewidth=2.8,
            marker="o",
            markersize=4.2,
            alpha=0.95,
        )
        ax_acf.plot(
            x_lags,
            pgda_acf,
            color=color,
            linestyle="--",
            linewidth=2.6,
            marker="s",
            markersize=4.0,
            alpha=0.9,
        )

        ax_pacf.plot(
            x_lags,
            target_pacf,
            color=color,
            linestyle="-",
            linewidth=2.8,
            marker="o",
            markersize=4.2,
            alpha=0.95,
        )
        ax_pacf.plot(
            x_lags,
            pgda_pacf,
            color=color,
            linestyle="--",
            linewidth=2.6,
            marker="s",
            markersize=4.0,
            alpha=0.9,
        )

    ax_acf.set_title("ACF", fontsize=TITLE_FONTSIZE)
    ax_pacf.set_title("PACF", fontsize=TITLE_FONTSIZE)
    ax_acf.set_ylabel("AC Coefficient", fontsize=AXIS_LABEL_FONTSIZE)
    ax_pacf.set_ylabel("PAC coefficient", fontsize=AXIS_LABEL_FONTSIZE)
    lag_xlabel = "Lag (hours)" if lag_step_minutes is not None else "Lag (time-step index)"
    ax_acf.set_xlabel(lag_xlabel, fontsize=AXIS_LABEL_FONTSIZE)
    ax_pacf.set_xlabel(lag_xlabel, fontsize=AXIS_LABEL_FONTSIZE)
    ax_acf.grid(alpha=0.28)
    ax_pacf.grid(alpha=0.28)
    _apply_axis_fontsizes(ax_acf)
    _apply_axis_fontsizes(ax_pacf)

    case_handles = [
        Line2D(
            [0],
            [0],
            color=MODERN_CASE_COLORS[i % len(MODERN_CASE_COLORS)],
            lw=3.0,
            label=f"Case: {item.case.label}",
        )
        for i, item in enumerate(case_curves)
    ]
    style_handles = [
        Line2D([0], [0], color="#334155", lw=3.0, linestyle="-", marker="o", markersize=6, label="Solid \u25cb: Target aggregate"),
        Line2D([0], [0], color="#334155", lw=3.0, linestyle="--", marker="s", markersize=6, label="Dashed \u25a1: PGDA reconstruction"),
    ]
    # Split legend into two rows for readability:
    # row 1 = case colors, row 2 = line-style semantics.
    case_legend = fig.legend(
        handles=case_handles,
        loc="upper center",
        ncol=max(1, len(case_handles)),
        fontsize=LEGEND_FONTSIZE,
        frameon=False,
        bbox_to_anchor=(0.5, 1.03),
    )
    style_legend = fig.legend(
        handles=style_handles,
        loc="upper center",
        ncol=2,
        fontsize=LEGEND_FONTSIZE,
        frameon=False,
        bbox_to_anchor=(0.5, 0.98),
    )
    fig.add_artist(case_legend)
    fig.add_artist(style_legend)

    fig.suptitle("ACF/PACF Comparison Across Qualitative Cases", fontsize=TITLE_FONTSIZE, y=1.08)
    fig.tight_layout(rect=[0, 0.0, 1, 0.86])
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)


def _sort_profiles_by_contribution(
    profiles: np.ndarray,
    indices: list[int],
) -> tuple[np.ndarray, list[int], np.ndarray]:
    if profiles.size == 0 or len(indices) == 0:
        return np.zeros((0, 0), dtype=float), [], np.zeros(0, dtype=float)

    energies = np.sum(profiles, axis=1)
    order = np.argsort(-energies)
    ordered_profiles = profiles[order]
    ordered_indices = [int(indices[i]) for i in order.tolist()]
    total = float(np.sum(energies))
    if total < 1e-12:
        contrib = np.zeros_like(energies, dtype=float)
    else:
        contrib = (energies / total) * 100.0
    ordered_contrib = contrib[order]
    return ordered_profiles, ordered_indices, ordered_contrib


def _load_case_contribution_data(
    case_curves: CaseCurves,
    *,
    aggregate_dir: Path,
    source_dir: Path,
    signal_mode: str,
    catalog_filter_mode: str,
) -> CaseContributionData:
    problem = load_aggregate_problem(
        aggregate_dir,
        source_profile_dir=source_dir,
        signal_mode=signal_mode,
        catalog_filter_mode=catalog_filter_mode,
        epoch_values=case_curves.epoch_values,
    )
    key_to_index = {key: idx for idx, key in enumerate(problem.profile_keys)}
    truth_keys = problem.ground_truth.get(case_curves.case.group, [])
    true_indices = [int(key_to_index[key]) for key in truth_keys if key in key_to_index]

    n_profiles = problem.database.profiles.shape[0]
    selected_indices = [
        int(idx) for idx in case_curves.selected_indices if 0 <= int(idx) < n_profiles
    ]
    selected_unique = list(dict.fromkeys(selected_indices))

    profiles = problem.database.profiles
    true_profiles_raw = profiles[true_indices] if true_indices else np.zeros((0, profiles.shape[1]), dtype=float)
    selected_profiles_raw = (
        profiles[selected_unique] if selected_unique else np.zeros((0, profiles.shape[1]), dtype=float)
    )

    true_profiles, true_indices_sorted, true_contrib_pct = _sort_profiles_by_contribution(
        true_profiles_raw,
        true_indices,
    )
    selected_profiles, selected_indices_sorted, selected_contrib_pct = _sort_profiles_by_contribution(
        selected_profiles_raw,
        selected_unique,
    )

    true_set = set(true_indices)
    selected_set = set(selected_unique)
    exact_hits = len(true_set & selected_set)
    selected_true_mask = np.asarray(
        [1 if idx in true_set else 0 for idx in selected_indices_sorted],
        dtype=int,
    )

    dominant_top_k = max(1, int(np.ceil(max(1, len(true_indices_sorted)) * 0.30)))
    dominant_true_set = set(true_indices_sorted[:dominant_top_k])
    dominant_recovered = len(dominant_true_set & selected_set)

    return CaseContributionData(
        case=case_curves.case,
        true_profiles=true_profiles,
        true_indices_sorted=true_indices_sorted,
        true_contrib_pct=true_contrib_pct,
        selected_profiles=selected_profiles,
        selected_indices_sorted=selected_indices_sorted,
        selected_contrib_pct=selected_contrib_pct,
        selected_true_mask=selected_true_mask,
        dominant_top_k=dominant_top_k,
        dominant_recovered=dominant_recovered,
        exact_hits=exact_hits,
    )


def _plot_member_profile_set(
    *,
    ax: plt.Axes,
    profiles: np.ndarray,
    contrib_pct: np.ndarray,
    indices: list[int],
    title: str,
    selected_true_mask: np.ndarray | None = None,
) -> None:
    n_members = profiles.shape[0]
    if n_members == 0:
        ax.text(0.5, 0.5, "No profiles available", ha="center", va="center")
        ax.set_title(title, fontsize=TITLE_FONTSIZE)
        ax.set_xlabel("Time step", fontsize=AXIS_LABEL_FONTSIZE)
        ax.set_ylabel("Load", fontsize=AXIS_LABEL_FONTSIZE)
        ax.grid(alpha=0.3)
        _apply_axis_fontsizes(ax)
        return

    x = np.arange(profiles.shape[1], dtype=int)
    cmap = plt.cm.viridis
    for i in range(n_members):
        color = cmap(i / max(1, n_members - 1))
        style = "-"
        alpha = 0.9
        if selected_true_mask is not None and selected_true_mask[i] == 0:
            style = "--"
            alpha = 0.75
        label = f"#{i + 1}: idx={indices[i]}, c={contrib_pct[i]:.1f}%"
        ax.plot(x, profiles[i], linestyle=style, color=color, linewidth=1.1, alpha=alpha, label=label)

    ax.set_title(title, fontsize=TITLE_FONTSIZE)
    ax.set_xlabel("Time step", fontsize=AXIS_LABEL_FONTSIZE)
    ax.set_ylabel("Load", fontsize=AXIS_LABEL_FONTSIZE)
    ax.grid(alpha=0.3)
    _apply_axis_fontsizes(ax)

    top_legend = min(6, n_members)
    handles, labels = ax.get_legend_handles_labels()
    legend_handles = list(handles[:top_legend])
    legend_labels = list(labels[:top_legend])
    if selected_true_mask is not None:
        # Put style semantics on separate legend lines after the top member entries.
        legend_handles.extend(
            [
                Line2D([0], [0], color="#334155", lw=1.4, linestyle="-"),
                Line2D([0], [0], color="#334155", lw=1.4, linestyle="--"),
            ]
        )
        legend_labels.extend(
            [
                "Solid: also in true-members set",
                "Dashed: selected-only (not true member)",
            ]
        )
    ax.legend(legend_handles, legend_labels, loc="upper right", fontsize=7, framealpha=0.9)


def _plot_top_member_contribution(
    case_curves: list[CaseCurves],
    *,
    output_path: Path,
    aggregate_dir: Path,
    source_dir: Path,
    signal_mode: str,
    catalog_filter_mode: str,
    dpi: int,
) -> list[CaseContributionData]:
    contributions = [
        _load_case_contribution_data(
            case,
            aggregate_dir=aggregate_dir,
            source_dir=source_dir,
            signal_mode=signal_mode,
            catalog_filter_mode=catalog_filter_mode,
        )
        for case in case_curves
    ]

    fig, axes = plt.subplots(len(contributions), 2, figsize=(14, 4.5 * len(contributions)), sharex=False)
    if len(contributions) == 1:
        axes = np.asarray([axes], dtype=object)

    for i, item in enumerate(contributions):
        true_title = (
            f"{item.case.label} Case True Members | {item.case.group} | "
            f"k={item.case.exact_count}"
        )
        selected_title = (
            f"{item.case.label} Case Selected Members (PGDA) | "
            f"hits={item.exact_hits}/{item.case.exact_count}, "
            f"dominant={item.dominant_recovered}/{item.dominant_top_k}"
        )
        _plot_member_profile_set(
            ax=axes[i, 0],
            profiles=item.true_profiles,
            contrib_pct=item.true_contrib_pct,
            indices=item.true_indices_sorted,
            title=true_title,
        )
        _plot_member_profile_set(
            ax=axes[i, 1],
            profiles=item.selected_profiles,
            contrib_pct=item.selected_contrib_pct,
            indices=item.selected_indices_sorted,
            title=selected_title,
            selected_true_mask=item.selected_true_mask,
        )

    fig.suptitle(
        "Qualitative Case View: True vs Selected Member Profiles Ordered by Contribution",
        fontsize=TITLE_FONTSIZE,
    )
    fig.tight_layout(rect=[0, 0.02, 1, 0.97])
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
    return contributions


def _serialize_case(case: SelectedCase) -> dict[str, Any]:
    return {
        "label": case.label,
        "experiment_name": case.experiment_name,
        "run_name": case.run_name,
        "date": case.date,
        "group_count": case.group_count,
        "seed": case.seed,
        "group": case.group,
        "exact_count": case.exact_count,
        "pgda_me": case.pgda_me,
        "pgda_hit_rate": case.pgda_hit_rate,
        "pgda_pearson_corr": case.pgda_pearson_corr,
        "simulation_dir": str(case.simulation_dir),
    }


def _serialize_contribution(item: CaseContributionData) -> dict[str, Any]:
    return {
        "label": item.case.label,
        "group": item.case.group,
        "exact_count": item.case.exact_count,
        "exact_hits": item.exact_hits,
        "dominant_top_k": item.dominant_top_k,
        "dominant_recovered": item.dominant_recovered,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Create qualitative PGDA figures for the automatically selected best/worst cases: "
            "(1) target vs reconstruction, (2) residuals, and (4) ACF/PACF."
        )
    )
    parser.add_argument(
        "--batch-csvs",
        type=str,
        nargs="*",
        default=[str(p) for p in DEFAULT_BATCH_CSVS],
        help="Paths to batch_group_metrics_raw.csv files.",
    )
    parser.add_argument(
        "--selection-metric",
        type=str,
        default="pgda_me",
        help="Metric column used to select best (min) and worst (max) cases.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="docs/figures/qualitative_cases",
        help="Directory where the qualitative figures are saved.",
    )
    parser.add_argument(
        "--max-lags",
        type=int,
        default=24,
        help="Maximum lag for ACF/PACF plots.",
    )
    parser.add_argument(
        "--lag-step-minutes",
        type=float,
        default=None,
        help=(
            "Minutes per time step for ACF/PACF lag axis. "
            "If provided, the x-axis is converted to hours."
        ),
    )
    parser.add_argument(
        "--acf-pacf-width",
        type=float,
        default=12.2,
        help="Width of the primary ACF/PACF figure in inches.",
    )
    parser.add_argument(
        "--acf-pacf-height",
        type=float,
        default=5.1,
        help="Height of the primary ACF/PACF figure in inches.",
    )
    parser.add_argument(
        "--acf-pacf-alt-width",
        type=float,
        default=None,
        help="Optional width for an additional ACF/PACF figure variant.",
    )
    parser.add_argument(
        "--acf-pacf-alt-height",
        type=float,
        default=None,
        help="Optional height for an additional ACF/PACF figure variant.",
    )
    parser.add_argument("--dpi", type=int, default=200, help="Output figure DPI.")
    parser.add_argument(
        "--aggregate-dir",
        type=str,
        default="data/toy_aggregates",
        help="Aggregate bundle directory for loading ground-truth members.",
    )
    parser.add_argument(
        "--source-dir",
        type=str,
        default="data/toy_profiles",
        help="Source profile directory for loading member profiles.",
    )
    parser.add_argument(
        "--signal-mode",
        type=str,
        default="ldn",
        choices=["ldn", "odn", "total"],
        help="Signal mode used for loading profiles.",
    )
    parser.add_argument(
        "--catalog-filter-mode",
        type=str,
        default="source_files",
        choices=["source_files", "profile_ids", "none"],
        help="Catalog filter mode for loading profile database.",
    )
    args = parser.parse_args()

    csv_paths = [_resolve_path(p) for p in args.batch_csvs]
    rows = _load_batch_rows(csv_paths)
    cases = _select_cases(rows, metric=args.selection_metric)
    case_curves = [_load_case_curves(case) for case in cases]
    acf_pacf_cases = _select_acf_pacf_cases(rows, metric=args.selection_metric)
    acf_pacf_curves = [_load_case_curves(case) for case in acf_pacf_cases]

    output_dir = _resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    _plot_target_vs_pgda(
        case_curves,
        output_path=output_dir / "qualitative_target_vs_pgda_best_worst.png",
        dpi=args.dpi,
    )
    _plot_residuals(
        case_curves,
        output_path=output_dir / "qualitative_residual_best_worst.png",
        dpi=args.dpi,
    )
    _plot_acf_pacf(
        acf_pacf_curves,
        output_path=output_dir / "qualitative_acf_pacf_best_worst.png",
        max_lags=args.max_lags,
        figure_size=(float(args.acf_pacf_width), float(args.acf_pacf_height)),
        lag_step_minutes=args.lag_step_minutes,
        dpi=args.dpi,
    )
    acf_pacf_alt_path: str | None = None
    if args.acf_pacf_alt_width is not None and args.acf_pacf_alt_height is not None:
        alt_path = output_dir / "qualitative_acf_pacf_best_worst_alt.png"
        _plot_acf_pacf(
            acf_pacf_curves,
            output_path=alt_path,
            max_lags=args.max_lags,
            figure_size=(float(args.acf_pacf_alt_width), float(args.acf_pacf_alt_height)),
            lag_step_minutes=args.lag_step_minutes,
            dpi=args.dpi,
        )
        acf_pacf_alt_path = str(alt_path)
    contributions = _plot_top_member_contribution(
        case_curves,
        output_path=output_dir / "qualitative_top_member_contribution_best_worst.png",
        aggregate_dir=_resolve_path(args.aggregate_dir),
        source_dir=_resolve_path(args.source_dir),
        signal_mode=args.signal_mode,
        catalog_filter_mode=args.catalog_filter_mode,
        dpi=args.dpi,
    )

    summary = {
        "selection_metric": args.selection_metric,
        "cases": [_serialize_case(case) for case in cases],
        "acf_pacf_cases": [_serialize_case(case) for case in acf_pacf_cases],
        "contribution_summary": [_serialize_contribution(item) for item in contributions],
        "figures": {
            "target_vs_pgda": str(output_dir / "qualitative_target_vs_pgda_best_worst.png"),
            "residual": str(output_dir / "qualitative_residual_best_worst.png"),
            "acf_pacf": str(output_dir / "qualitative_acf_pacf_best_worst.png"),
            "acf_pacf_alt": acf_pacf_alt_path,
            "top_member_contribution": str(
                output_dir / "qualitative_top_member_contribution_best_worst.png"
            ),
        },
    }
    with (output_dir / "selected_cases.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("[Qualitative] Selected cases:")
    for case in cases:
        print(
            f"  - {case.label}: experiment={case.experiment_name}, run={case.run_name}, "
            f"date={case.date}, group={case.group}, seed={case.seed}, "
            f"ME={case.pgda_me:.6f}, hit_rate={case.pgda_hit_rate:.4f}"
        )
    print(f"[Qualitative] Figures written to {output_dir}")


if __name__ == "__main__":
    main()
