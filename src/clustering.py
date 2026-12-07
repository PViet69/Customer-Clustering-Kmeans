"""K-Means clustering experiments (k=2..6), stability analysis, PCA 2D, and export."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from src.config import (
    CONTEXT,
    INIT_METHOD,
    K_VALUES,
    N_INIT,
    PROCESSED_DIR_RELPATH,
    RANDOM_STATE,
    RAW_DATA_RELPATH,
    SELECTED_K,
    SELECTED_PIPELINE,
    SPENDING,
    STABILITY_SEEDS,
    get_library_versions,
    resolve_project_root,
)
from src.data import (
    load_wholesale_data,
    split_features_context,
    validate_raw_dataset,
)
from src.preprocessing import apply_log1p_standard_scaler

PIPELINE_PALETTE: dict[str, str] = {
    "StandardScaler": "#C86D51",
    "log1p -> StandardScaler": "#35758A",
}


def build_preprocessing_spaces(
    X_raw: pd.DataFrame,
    processed_dir: Path | None = None,
) -> dict[str, pd.DataFrame]:
    """Create StandardScaler and log1p -> StandardScaler feature matrices."""
    scaler_std = StandardScaler()
    X_std = pd.DataFrame(
        scaler_std.fit_transform(X_raw),
        columns=SPENDING,
        index=X_raw.index,
    )
    _, X_log_std, _ = apply_log1p_standard_scaler(X_raw)

    if processed_dir is not None:
        prev_scaled_path = Path(processed_dir) / "spending_log1p_scaled.csv"
        if prev_scaled_path.is_file():
            prev_scaled = pd.read_csv(prev_scaled_path, index_col="row_id")[SPENDING]
            np.testing.assert_allclose(
                X_log_std.to_numpy(),
                prev_scaled.to_numpy(),
                rtol=1e-12,
                atol=1e-12,
            )

    pipelines = {
        "StandardScaler": X_std,
        "log1p -> StandardScaler": X_log_std,
    }
    for X in pipelines.values():
        assert X.shape == (440, 6)
        assert np.isfinite(X.to_numpy()).all()
    return pipelines
