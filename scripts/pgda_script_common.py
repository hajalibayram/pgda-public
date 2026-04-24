from __future__ import annotations

import os
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def resolve_from_project(path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


def parse_csv_strings(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, (list, tuple)):
        return [str(item).strip() for item in raw if str(item).strip()]
    return [item.strip() for item in str(raw).split(",") if item.strip()]


def parse_csv_ints(raw: Any) -> list[int]:
    return [int(item) for item in parse_csv_strings(raw)]


def configure_mpl_cache(cache_dir: Path | None = None) -> None:
    base = cache_dir if cache_dir is not None else (PROJECT_ROOT / ".mpl-cache")
    base.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(base))
