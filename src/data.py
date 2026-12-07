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
