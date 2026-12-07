"""Preprocessing pipeline (log1p -> StandardScaler), plots, validation, and export."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.preprocessing import StandardScaler

from src.config import (
    CONTEXT,
    PROCESSED_DIR_RELPATH,
    RAW_DATA_RELPATH,
    SOURCE_URL,
    SPENDING,
    get_library_versions,
    resolve_project_root,
)
from src.data import (
    load_wholesale_data,
    split_features_context,
    validate_raw_dataset,
)


def apply_log1p_standard_scaler(
    X_raw: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, StandardScaler]:
    """Apply numpy.log1p followed by StandardScaler to the six spending features."""
    X_log = np.log1p(X_raw)
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(
        scaler.fit_transform(X_log),
        columns=SPENDING,
        index=X_raw.index,
    )
    return X_log, X_scaled, scaler


def summarize_distributions(
    X_raw: pd.DataFrame,
    X_log: pd.DataFrame,
    X_scaled: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build skewness comparison and scaling summary tables."""
    distribution_comparison = pd.DataFrame(
        {
            "skew_raw": X_raw.skew(),
            "skew_log1p": X_log.skew(),
            "skew_scaled": X_scaled.skew(),
        }
    )
    scaling_summary = pd.DataFrame(
        {
            "mean_log1p": X_log.mean(),
            "std_log1p_ddof0": X_log.std(ddof=0),
            "mean_scaled": X_scaled.mean(),
            "std_scaled_ddof0": X_scaled.std(ddof=0),
            "min_scaled": X_scaled.min(),
            "max_scaled": X_scaled.max(),
        }
    )
    return distribution_comparison, scaling_summary


def validate_scaled_features(
    df: pd.DataFrame,
    X_raw: pd.DataFrame,
    metadata: pd.DataFrame,
    X_log: pd.DataFrame,
    X_scaled: pd.DataFrame,
    scaler: StandardScaler,
) -> None:
    """Verify shape, finiteness, zero-mean/unit-std scaling, and exact invertibility."""
    assert X_scaled.shape == (440, 6)
    assert list(X_scaled.columns) == SPENDING
    assert not set(CONTEXT).intersection(X_scaled.columns)
    assert X_scaled.index.equals(metadata.index)
    assert np.isfinite(X_scaled.to_numpy()).all()
    np.testing.assert_allclose(X_scaled.mean(), 0, atol=1e-10)
    np.testing.assert_allclose(X_scaled.std(ddof=0), 1, atol=1e-10)
    np.testing.assert_allclose(X_log.skew(), X_scaled.skew(), atol=1e-10)
    np.testing.assert_allclose(
        np.expm1(scaler.inverse_transform(X_scaled)),
        X_raw.to_numpy(),
        rtol=1e-10,
        atol=1e-8,
    )
    assert X_raw.equals(df.loc[:, SPENDING])
    assert metadata.equals(df.loc[:, CONTEXT])
