"""Tiny on-disk cache: DataFrames as parquet, anything else as JSON."""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any, Callable

import pandas as pd

SECONDS_PER_DAY = 86400


def _safe(key: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", key)


def disk_cache(dir: Path | str, key: str, max_age_days: float, loader: Callable[[], Any]) -> Any:
    """Return the cached value for `key` if it is younger than `max_age_days`, else call
    `loader()`, store its result (parquet for a DataFrame, JSON otherwise) and return it."""
    base = Path(dir)
    stem = _safe(key)
    parquet, js = base / f"{stem}.parquet", base / f"{stem}.json"
    if max_age_days > 0:
        for path in (parquet, js):
            if path.exists() and time.time() - path.stat().st_mtime <= max_age_days * SECONDS_PER_DAY:
                return pd.read_parquet(path) if path.suffix == ".parquet" else json.loads(path.read_text())
    value = loader()
    base.mkdir(parents=True, exist_ok=True)
    if isinstance(value, pd.DataFrame):
        tmp = parquet.with_suffix(".parquet.tmp")
        value.to_parquet(tmp)
        os.replace(tmp, parquet)
        js.unlink(missing_ok=True)
    else:
        tmp = js.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(value))
        os.replace(tmp, js)
        parquet.unlink(missing_ok=True)
    return value
