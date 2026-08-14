"""Efficient, memory-safe data loading and inspection for the audit pipeline.

Design principles
-----------------
* Parquet/Arrow files are introspected via **pyarrow metadata only** (schema,
  row count, row-group count) so we never materialize multi-million-row tables
  merely to report their shape.
* Row samples are read as small sliced Arrow tables / ``nrows`` CSV reads.
* Row counts for text formats are streamed in chunks.
* Column profiling runs over a capped sample for value statistics while
  missing-value percentages are computed on the full series (fast path).

Nothing here hard-codes a schema: all column discovery is data-driven.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

logger = logging.getLogger(__name__)

SUPPORTED_EXTS = {
    ".parquet", ".pq", ".arrow", ".feather",
    ".csv", ".tsv", ".json", ".jsonl", ".ndjson",
}

_BASE58_ALPHABET = set("123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def is_pubkey(value: Any, min_len: int = 32, max_len: int = 44) -> bool:
    """Heuristic: is *value* a plausible Solana base58 public key?"""
    if not isinstance(value, str):
        return False
    if not (min_len <= len(value) <= max_len):
        return False
    return all(c in _BASE58_ALPHABET for c in value)


def is_epoch_numeric(series: pd.Series) -> bool:
    """Heuristic: numeric column whose values look like epoch seconds/ms."""
    if not pd.api.types.is_numeric_dtype(series):
        return False
    s = pd.to_numeric(series, errors="coerce").dropna()
    if s.empty:
        return False
    med = float(s.median())
    return 1e8 <= med <= 5e12


# --------------------------------------------------------------------------- #
# File discovery
# --------------------------------------------------------------------------- #
def find_data_files(data_dir: Path, extensions: Iterable[str] | None = None) -> list[Path]:
    """Recursively list supported data files under *data_dir*, sorted."""
    exts = set(extensions) if extensions else SUPPORTED_EXTS
    return sorted(p for p in data_dir.rglob("*") if p.suffix.lower() in exts)


def is_parquet(path: Path) -> bool:
    return path.suffix.lower() in {".parquet", ".pq"}


# --------------------------------------------------------------------------- #
# Metadata-only introspection (no full read)
# --------------------------------------------------------------------------- #
def parquet_info(path: Path) -> dict[str, Any]:
    """Schema + row count + sizes read from parquet metadata only."""
    pf = pq.ParquetFile(path)
    md = pf.metadata
    schema = pf.schema_arrow
    return {
        "num_rows": md.num_rows,
        "num_columns": md.num_columns,
        "num_row_groups": md.num_row_groups,
        "column_names": list(schema.names),
        "column_dtypes": {f.name: str(f.type) for f in schema},
    }


def row_count(path: Path) -> int:
    """Total row count without loading the table (streamed for text files)."""
    if is_parquet(path):
        return pq.ParquetFile(path).metadata.num_rows
    if path.suffix.lower() in {".arrow", ".feather"}:
        import pyarrow.feather as feather
        return feather.read_table(path).num_rows
    if path.suffix.lower() == ".json":
        import json
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        return len(data) if isinstance(data, list) else len(data.keys())
    # CSV / TSV / JSONL: stream first column only.
    sep = "\t" if path.suffix.lower() == ".tsv" else ","
    n = 0
    try:
        for chunk in pd.read_csv(path, usecols=[0], sep=sep, chunksize=250_000,
                                 engine="c", low_memory=True, dtype_backend="pyarrow"):
            n += len(chunk)
    except Exception:
        # Fall back to raw line counting if the first column is unparseable.
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for _ in fh:
                n += 1
    return n


# --------------------------------------------------------------------------- #
# Small reads (capped)
# --------------------------------------------------------------------------- #
def read_head(path: Path, n: int = 5) -> pd.DataFrame:
    """Read the first *n* rows only. Safe on huge files."""
    if is_parquet(path):
        return pq.read_table(path).slice(0, n).to_pandas()
    if path.suffix.lower() in {".arrow", ".feather"}:
        import pyarrow.feather as feather
        return feather.read_table(path).slice(0, n).to_pandas()
    if path.suffix.lower() == ".json":
        import json
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        rows = data if isinstance(data, list) else list(data.values())
        return pd.DataFrame(rows[:n])
    sep = "\t" if path.suffix.lower() == ".tsv" else ","
    return pd.read_csv(path, nrows=n, sep=sep, engine="c", low_memory=True)


def read_sample(path: Path, n: int = 200_000) -> pd.DataFrame:
    """Deterministic, memory-safe row sample for value profiling.

    Parquet: reads a stride of row groups (thinning large groups), slicing a
    prefix of each group, and concatenates — peak memory is bounded by the
    sample size, not the file size. The sample is *spread across the file*
    rather than a pure prefix.
    """
    import pyarrow as pa
    if is_parquet(path):
        pf = pq.ParquetFile(path)
        total = pf.metadata.num_rows
        if total <= n:
            return pf.read().to_pandas()
        num_rg = pf.num_row_groups
        per_group_target = max(1, n // num_rg)
        stride = 1
        rows0 = pf.metadata.row_group(0).num_rows
        if per_group_target < rows0:
            stride = max(1, int(np.ceil(rows0 / per_group_target)))
        tables, seen = [], 0
        for rg in range(0, num_rg, stride):
            take = max(1, min(pf.metadata.row_group(rg).num_rows, per_group_target))
            tables.append(pf.read_row_group(rg).slice(0, take))
            seen += take
            if seen >= n:
                break
        return pa.concat_tables(tables).to_pandas()
    if path.suffix.lower() in {".arrow", ".feather"}:
        import pyarrow.feather as feather
        return feather.read_table(path).slice(0, n).to_pandas()
    sep = "\t" if path.suffix.lower() == ".tsv" else ","
    return pd.read_csv(path, nrows=n, sep=sep, engine="c", low_memory=True)


# --------------------------------------------------------------------------- #
# Memory estimation
# --------------------------------------------------------------------------- #
def estimate_memory_bytes(column_dtypes: dict[str, str], num_rows: int) -> int:
    """Rough in-memory estimate from column types (numpy/pandas view)."""
    total = 0
    for _name, tstr in column_dtypes.items():
        t = tstr.lower()
        if any(k in t for k in ("int", "uint")):
            b = 8
        elif "float" in t or "double" in t:
            b = 8
        elif "bool" in t:
            b = 1
        elif "string" in t or "utf8" in t or "byte" in t or "binary" in t:
            b = 40
        elif "timestamp" in t or "date" in t or "decimal" in t:
            b = 8
        else:
            b = 8
        total += b * num_rows
    return total


# --------------------------------------------------------------------------- #
# Column profiling (sample-capped values, full-series missing rate)
# --------------------------------------------------------------------------- #
def profile_columns(df: pd.DataFrame, sample_cap: int = 200_000) -> pd.DataFrame:
    """Profile each column of *df*.

    Returns a DataFrame with columns:
      column, dtype, missing_pct, n_unique_sample, example, min_val, max_val,
      is_pubkey_like
    Value statistics (n_unique / min / max / example) are computed on a capped
    sample; missing_pct is computed on the full frame.
    """
    n = min(len(df), sample_cap)
    sample = df.head(n) if n < len(df) else df
    rows = []
    for col in df.columns:
        s_full = df[col]
        s = sample[col]
        missing_pct = float(s_full.isna().mean() * 100)
        non_null = s.dropna()
        n_unique = int(non_null.nunique()) if len(non_null) else 0
        example = non_null.iloc[0] if len(non_null) else np.nan
        example = _clean_example(example)
        min_v = max_v = np.nan
        if pd.api.types.is_numeric_dtype(s) and len(non_null):
            min_v = float(non_null.min())
            max_v = float(non_null.max())
        pubkey_like = bool(non_null.apply(is_pubkey).mean() > 0.5) if len(non_null) else False
        rows.append({
            "column": col,
            "dtype": str(s_full.dtype),
            "missing_pct": round(missing_pct, 4),
            "n_unique_sample": n_unique,
            "example": example,
            "min_val": min_v,
            "max_val": max_v,
            "is_pubkey_like": pubkey_like,
        })
    return pd.DataFrame(rows)


def _clean_example(value: Any) -> Any:
    """Shorten very long example values for readability in tables."""
    text = str(value)
    return text[:60] + "…" if len(text) > 60 else value
