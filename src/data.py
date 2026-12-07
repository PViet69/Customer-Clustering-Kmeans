"""Dataset loading and raw schema validation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    CHANNEL_MAP,
    CONTEXT,
    EXPECTED_COLUMNS,
    RAW_DATA_RELPATH,
    REGION_MAP,
    SPENDING,
    resolve_project_root,
)


def load_wholesale_data(data_path: Path | None = None) -> pd.DataFrame:
    """Read the raw UCI Wholesale Customers CSV and return a DataFrame."""
    resolved_path = (
        resolve_project_root() / RAW_DATA_RELPATH
        if data_path is None
        else Path(data_path)
    )
    return pd.read_csv(resolved_path)


def validate_raw_dataset(df: pd.DataFrame) -> None:
    """Validate shape, column names, numeric types, and value ranges of raw data."""
    assert df.shape == (440, 8), f"Unexpected shape: {df.shape}"
    assert list(df.columns) == EXPECTED_COLUMNS, (
        f"Unexpected columns: {list(df.columns)}"
    )
    assert all(pd.api.types.is_numeric_dtype(df[col]) for col in df.columns), (
        "All columns must be numeric"
    )
    assert not df.isna().any().any(), "Dataset contains missing values"
    assert np.isfinite(df.to_numpy(dtype=float)).all(), (
        "Dataset contains non-finite values"
    )
    assert (df[SPENDING] >= 0).all().all(), "Spending features contain negative values"
    assert df["Channel"].isin(CHANNEL_MAP).all(), "Invalid Channel codes"
    assert df["Region"].isin(REGION_MAP).all(), "Invalid Region codes"


def split_features_context(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separate the six spending features from Channel/Region context columns."""
    X_raw = df.loc[:, SPENDING].copy()
    metadata = df.loc[:, CONTEXT].copy()
    assert list(X_raw.columns) == SPENDING
    assert not set(CONTEXT).intersection(X_raw.columns)
    return X_raw, metadata
