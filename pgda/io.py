from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pyarrow.dataset as ds

from .models import GroupTarget, LoadDatabase, PGDAResult


@dataclass(slots=True, frozen=True)
class AggregateProblem:
    database: LoadDatabase
    groups: list[GroupTarget]
    profile_keys: list[tuple[str, int]]
    ground_truth: dict[str, list[tuple[str, int]]]


def map_result_indices_to_profile_keys(
    result: PGDAResult,
    profile_keys: list[tuple[str, int]],
) -> list[tuple[str, int]]:
    return [profile_keys[idx] for idx in result.selected_indices]


def _resolve_signal(df: pd.DataFrame, signal_mode: str) -> pd.Series:
    if signal_mode == "ldn":
        return df["ldn_watt"]
    if signal_mode == "odn":
        return df["odn_watt"]
    if signal_mode == "total":
        return df["ldn_watt"] + df["odn_watt"]
    raise ValueError("signal_mode must be one of: 'ldn', 'odn', 'total'")


def load_group_targets_from_aggregates(
    aggregate_timeseries_path: str | Path,
    *,
    signal_mode: str = "total",
    epoch_values: list[int] | None = None,
) -> list[GroupTarget]:
    df = pd.read_parquet(aggregate_timeseries_path)
    required = {"group_id", "epoch", "ldn_watt", "odn_watt", "group_size"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"aggregate_timeseries parquet is missing columns: {sorted(missing)}")
    if epoch_values is not None:
        df = df[df["epoch"].isin(epoch_values)]

    signal = _resolve_signal(df, signal_mode=signal_mode)
    work = df.assign(signal_watt=signal)

    groups: list[GroupTarget] = []
    for group_id, group_df in work.groupby("group_id", sort=True):
        ordered = group_df.sort_values("epoch")
        group_size_values = ordered["group_size"].unique()
        if len(group_size_values) != 1:
            raise ValueError(f"group_id={group_id} has inconsistent group_size values")
        groups.append(
            GroupTarget(
                name=f"group_{int(group_id)}",
                aggregate_profile=ordered["signal_watt"].to_numpy(dtype=float),
                exact_count=int(group_size_values[0]),
            )
        )
    return groups


def load_profile_database_from_source_parquets(
    source_profile_dir: str | Path,
    *,
    profile_catalog_path: str | Path | None = None,
    signal_mode: str = "total",
    catalog_filter_mode: str = "source_files",
    epoch_values: list[int] | None = None,
) -> tuple[LoadDatabase, list[tuple[str, int]]]:
    source_dir = Path(source_profile_dir)
    catalog_filter: set[tuple[str, int]] | None = None
    catalog_df: pd.DataFrame | None = None
    allowed_source_files: set[str] | None = None
    if profile_catalog_path is not None:
        catalog_df = pd.read_parquet(profile_catalog_path)
        required = {"source_file", "profile_id"}
        missing = required - set(catalog_df.columns)
        if missing:
            raise ValueError(f"profile_catalog parquet is missing columns: {sorted(missing)}")
        if catalog_filter_mode == "profile_ids":
            catalog_filter = {
                (str(row.source_file), int(row.profile_id))
                for row in catalog_df.itertuples(index=False)
            }
        elif catalog_filter_mode == "source_files":
            allowed_source_files = {str(v) for v in catalog_df["source_file"].unique()}
        elif catalog_filter_mode != "none":
            raise ValueError("catalog_filter_mode must be one of: 'source_files', 'profile_ids', 'none'")

    if allowed_source_files is not None:
        paths = [source_dir / source_file for source_file in sorted(allowed_source_files)]
        missing_paths = [path.name for path in paths if not path.exists()]
        if missing_paths:
            raise ValueError(
                f"Source profile directory {source_dir} is missing parquet files: {missing_paths}"
            )
    else:
        paths = sorted(source_dir.glob("*.parquet"))
        if not paths:
            raise ValueError(f"No parquet files found in {source_dir}")

    # Read selected parquet files once as a dataset and keep file provenance.
    dataset = ds.dataset([str(path) for path in paths], format="parquet")
    schema_names = set(dataset.schema.names)
    has_profile_id = "profile_id" in schema_names
    has_id = "id" in schema_names
    profile_id_col = "profile_id" if has_profile_id else "id" if has_id else None
    missing = {"epoch", "ldn_watt", "odn_watt"} - schema_names
    if missing:
        raise ValueError(f"Source parquet dataset is missing columns: {sorted(missing)}")
    if profile_id_col is None:
        raise ValueError("Source parquet dataset must contain either 'profile_id' or 'id'")

    id_columns = ["profile_id", "id"] if (has_profile_id and has_id) else [profile_id_col]
    filter_expr = ds.field("epoch").isin(epoch_values) if epoch_values is not None else None
    table = dataset.to_table(
        columns=id_columns + ["epoch", "ldn_watt", "odn_watt", "__filename"],
        filter=filter_expr,
    )
    df = table.to_pandas()
    if has_profile_id and has_id:
        df["profile_id"] = df["profile_id"].fillna(df["id"])
        df = df.drop(columns=["id"])
    elif profile_id_col == "id":
        df = df.rename(columns={"id": "profile_id"})
    if df["profile_id"].isna().any():
        raise ValueError(
            "Null profile IDs found after normalization. "
            "Ensure selected source files use a consistent profile id column."
        )
    filename_series = df["__filename"].astype(str)
    source_file_series = filename_series.str.rsplit("/", n=1).str[-1]
    source_file_series = source_file_series.str.rsplit("\\", n=1).str[-1]
    df = df.assign(source_file=source_file_series).drop(columns=["__filename"])
    df["profile_id"] = df["profile_id"].astype(int)

    if catalog_filter is not None:
        mask = pd.MultiIndex.from_arrays(
            [df["source_file"], df["profile_id"]]
        ).isin(catalog_filter)
        df = df.loc[mask]

    if df.empty:
        raise ValueError("No profiles loaded from source parquet files")

    signal = _resolve_signal(df, signal_mode=signal_mode)
    df = df.assign(signal_watt=signal).sort_values(["source_file", "profile_id", "epoch"])

    group_sizes = df.groupby(["source_file", "profile_id"], sort=True).size()
    unique_steps = group_sizes.unique()
    if unique_steps.shape[0] != 1:
        raise ValueError("Inconsistent profile lengths detected across source profiles")
    expected_steps = int(unique_steps[0])

    profile_keys = [(str(source_file), int(profile_id)) for source_file, profile_id in group_sizes.index.tolist()]
    matrix = df["signal_watt"].to_numpy(dtype=float).reshape(len(profile_keys), expected_steps)
    return LoadDatabase(profiles=matrix), profile_keys


def load_ground_truth_membership(
    group_membership_path: str | Path,
) -> dict[str, list[tuple[str, int]]]:
    df = pd.read_parquet(group_membership_path)
    required = {"group_id", "member_order", "source_file", "profile_id"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"group_membership parquet is missing columns: {sorted(missing)}")

    truth: dict[str, list[tuple[str, int]]] = {}
    for group_id, group_df in df.groupby("group_id", sort=True):
        ordered = group_df.sort_values("member_order")
        truth[f"group_{int(group_id)}"] = [
            (str(row.source_file), int(row.profile_id))
            for row in ordered.itertuples(index=False)
        ]
    return truth


def load_aggregate_problem(
    aggregate_bundle_dir: str | Path,
    *,
    source_profile_dir: str | Path = "data/toy_profiles",
    signal_mode: str = "total",
    catalog_filter_mode: str = "source_files",
    epoch_values: list[int] | None = None,
) -> AggregateProblem:
    bundle_dir = Path(aggregate_bundle_dir)
    groups = load_group_targets_from_aggregates(
        bundle_dir / "aggregate_timeseries.parquet",
        signal_mode=signal_mode,
        epoch_values=epoch_values,
    )
    database, profile_keys = load_profile_database_from_source_parquets(
        source_profile_dir,
        profile_catalog_path=bundle_dir / "profile_catalog.parquet",
        signal_mode=signal_mode,
        catalog_filter_mode=catalog_filter_mode,
        epoch_values=epoch_values,
    )
    ground_truth = load_ground_truth_membership(bundle_dir / "group_membership.parquet")
    return AggregateProblem(
        database=database,
        groups=groups,
        profile_keys=profile_keys,
        ground_truth=ground_truth,
    )
