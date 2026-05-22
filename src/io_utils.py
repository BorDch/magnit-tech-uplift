from __future__ import annotations

from pathlib import Path
import pandas as pd


def read_table(path: str | Path) -> pd.DataFrame:
    """Read parquet/csv by extension.

    Parquet is read through pyarrow first. This is a bit more robust across
    environments than pandas.read_parquet, and avoids some pyarrow/pandas
    extension-type compatibility issues.
    """
    path = Path(path)
    suffix = path.suffix.lower()

    if suffix == ".parquet":
        try:
            import pyarrow.parquet as pq
            return pq.read_table(path).to_pandas()
        except Exception:
            # Fallback for normal local environments.
            return pd.read_parquet(path)

    if suffix == ".csv":
        return pd.read_csv(path)

    raise ValueError(f"Unsupported file extension: {suffix}. Use .parquet or .csv")


def write_predictions(df: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8")
