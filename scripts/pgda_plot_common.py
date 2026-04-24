from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from pgda_script_common import parse_csv_strings, resolve_from_project

DEFAULT_METRICS = [
    "pgda_me",
    "pgda_hit_rate",
    "pgda_top_truth_peak_hit_rate",
    "pgda_peak_error_pct",
    "pgda_energy_error_pct",
    "pgda_pearson_corr",
    "pgda_group_runtime_seconds",
]

METHOD_STYLE = {
    "pgda": ("PGDA", "#6aaed6", "#2c5d75"),
    "random": ("Random baseline", "#f4c27a", "#9a6b1f"),
    "greedy": ("Greedy baseline", "#9ec27f", "#476a2f"),
}


def metric_display_name(metric: str) -> str:
    explicit = {
        "pgda_me": "Matching Error",
        "pgda_hit_rate": "Hit Rate",
        "pgda_top_truth_peak_hit_rate": "Top Truth Peak Hit Rate",
        "pgda_peak_error_pct": "Peak Error %",
        "pgda_energy_error_pct": "Energy Error %",
        "pgda_pearson_corr": "Pearson Correlation",
        "pgda_group_runtime_seconds": "Group Runtime (s)",
        "random_me": "Random Baseline Matching Error",
        "random_hit_rate": "Random Baseline Hit Rate",
        "random_top_truth_peak_hit_rate": "Random Baseline Top Truth Peak Hit Rate",
        "random_group_runtime_seconds": "Random Baseline Group Runtime (s)",
        "greedy_me": "Greedy Baseline Matching Error",
        "greedy_hit_rate": "Greedy Baseline Hit Rate",
        "greedy_top_truth_peak_hit_rate": "Greedy Baseline Top Truth Peak Hit Rate",
        "greedy_group_runtime_seconds": "Greedy Baseline Group Runtime (s)",
    }
    if metric in explicit:
        return explicit[metric]

    cleaned = metric
    for prefix, label in (("pgda_", "PGDA "), ("random_", "Random Baseline "), ("greedy_", "Greedy Baseline ")):
        if cleaned.startswith(prefix):
            cleaned = label + cleaned[len(prefix) :]
            break

    cleaned = cleaned.replace("_pct", " %")
    cleaned = cleaned.replace("_seconds", " (s)")
    cleaned = cleaned.replace("_", " ")
    cleaned = cleaned.replace(" me", " Matching Error")
    cleaned = cleaned.replace(" hit rate", " Hit Rate")
    cleaned = cleaned.replace(" pearson corr", " Pearson Correlation")
    cleaned = cleaned.replace(" runtime", " Runtime")
    return " ".join(part.capitalize() for part in cleaned.split())


def metric_file_token(metric: str) -> str:
    display = metric_display_name(metric).lower()
    token = re.sub(r"[^a-z0-9]+", "_", display).strip("_")
    return token or metric


def group_sort_key(name: str) -> tuple[int, str]:
    match = re.search(r"(\d+)$", name)
    if match:
        return int(match.group(1)), name
    return 10**9, name


def metric_suffix(metric: str) -> str:
    for prefix in ("pgda_", "random_", "greedy_"):
        if metric.startswith(prefix):
            return metric[len(prefix) :]
    return metric


def is_plain_hit_rate_metric(metric: str) -> bool:
    return metric_suffix(metric) == "hit_rate"


def group_axis_label(group_name: str) -> str:
    match = re.search(r"(\d+)$", str(group_name))
    if match:
        return match.group(1)
    return str(group_name)


def scenario_date_label(scenario_df: pd.DataFrame, scenario_slug: str) -> str:
    if "date" in scenario_df.columns:
        date_values = [
            str(v).strip()
            for v in scenario_df["date"].dropna().tolist()
            if str(v).strip()
        ]
        if date_values:
            return date_values[0]
    return scenario_slug


def scenario_slug(date_value: str, group_count: str) -> str:
    date_token = date_value if date_value else "no_date"
    groups_token = f"groups_{group_count}" if group_count else "groups_unknown"
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", f"date_{date_token}__{groups_token}")
    return safe


def read_simulation_rows(
    *,
    simulation_json: Path,
    run_index: int,
    run_name: str,
    seed: int,
    date_value: str,
    group_count: str,
) -> list[dict[str, object]]:
    with simulation_json.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    row_values = payload.get("rows", [])
    if not isinstance(row_values, list):
        return []

    rows: list[dict[str, object]] = []
    for row in row_values:
        if not isinstance(row, dict):
            continue
        if str(row.get("status", "ok")) != "ok":
            continue
        out = dict(row)
        out["run_index"] = int(run_index)
        out["run_name"] = run_name
        out["seed"] = int(seed)
        out["date"] = date_value
        out["group_count"] = group_count
        out["scenario_slug"] = scenario_slug(date_value, group_count)
        rows.append(out)
    return rows


def collect_batch_rows(batch_dir: Path) -> tuple[pd.DataFrame, list[str]]:
    batch_runs_csv = batch_dir / "batch_runs.csv"
    if not batch_runs_csv.exists():
        raise FileNotFoundError(f"Missing {batch_runs_csv}")

    batch_runs = pd.read_csv(batch_runs_csv)
    all_rows: list[dict[str, object]] = []
    warnings: list[str] = []

    for _, run in batch_runs.iterrows():
        run_status = str(run.get("status", "")).strip().lower()
        if run_status != "ok":
            continue

        run_index = int(run["run_index"])
        run_name = str(run["run_name"])
        seed = int(run["seed"])

        run_output_dir = Path(str(run["output_dir"]))
        if not run_output_dir.exists():
            local_run_dir = batch_dir / run_name
            if local_run_dir.exists():
                run_output_dir = local_run_dir
        run_benchmark_csv = run_output_dir / "benchmark_runs.csv"

        if run_benchmark_csv.exists():
            benchmark_rows = pd.read_csv(run_benchmark_csv)
            for _, bench in benchmark_rows.iterrows():
                scenario_output_dir = Path(str(bench.get("output_dir", run_output_dir)))
                if not scenario_output_dir.exists():
                    raw_output_dir = str(bench.get("output_dir", "") or "")
                    remapped: Path | None = None
                    run_marker = f"/{run_name}/"
                    if raw_output_dir and run_marker in raw_output_dir:
                        tail = raw_output_dir.split(run_marker, 1)[1].lstrip("/")
                        candidate = run_output_dir / tail
                        if candidate.exists():
                            remapped = candidate
                    if remapped is None and raw_output_dir:
                        match = re.search(r"benchmarks/.+$", raw_output_dir)
                        if match:
                            candidate = run_output_dir / match.group(0)
                            if candidate.exists():
                                remapped = candidate
                    if remapped is not None:
                        scenario_output_dir = remapped
                simulation_json = scenario_output_dir / "simulation" / "simulation.json"
                if not simulation_json.exists():
                    warnings.append(f"Missing simulation JSON: {simulation_json}")
                    continue
                date_value = str(bench.get("date", "") or "")
                group_count = str(bench.get("max_groups_requested", "") or "")
                all_rows.extend(
                    read_simulation_rows(
                        simulation_json=simulation_json,
                        run_index=run_index,
                        run_name=run_name,
                        seed=seed,
                        date_value=date_value,
                        group_count=group_count,
                    )
                )
            continue

        simulation_json = run_output_dir / "simulation" / "simulation.json"
        if not simulation_json.exists():
            warnings.append(
                f"Run {run_name} has no benchmark_runs.csv and no simulation/simulation.json."
            )
            continue
        all_rows.extend(
            read_simulation_rows(
                simulation_json=simulation_json,
                run_index=run_index,
                run_name=run_name,
                seed=seed,
                date_value="",
                group_count="",
            )
        )

    if not all_rows:
        return pd.DataFrame(), warnings
    return pd.DataFrame(all_rows), warnings


def compute_metric_ylim(metric: str, values_by_group: list[np.ndarray]) -> tuple[float, float] | None:
    if not values_by_group:
        return None
    all_values = np.concatenate(values_by_group)
    if all_values.size == 0:
        return None

    metric_name = metric.lower()
    data_min = float(np.min(all_values))
    data_max = float(np.max(all_values))
    data_span = data_max - data_min
    pad = 0.05 * (data_span if data_span > 1e-9 else max(abs(data_max), 1.0))

    if "hit_rate" in metric_name:
        lower = min(-0.05, data_min - 0.05)
        upper = min(1.02, data_max + max(0.03, pad))
        return lower, max(upper, lower + 0.08)

    if "pearson_corr" in metric_name or metric_name.endswith("_corr"):
        lower = max(-1.0, data_min - max(0.03, pad))
        upper = min(1.0, data_max + max(0.03, pad))
        return lower, max(upper, lower + 0.08)

    return None


__all__ = [
    "DEFAULT_METRICS",
    "METHOD_STYLE",
    "collect_batch_rows",
    "compute_metric_ylim",
    "group_axis_label",
    "group_sort_key",
    "is_plain_hit_rate_metric",
    "metric_display_name",
    "metric_file_token",
    "metric_suffix",
    "parse_csv_strings",
    "resolve_from_project",
    "scenario_date_label",
    "scenario_slug",
]
