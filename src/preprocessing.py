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


def plot_histograms_before_after(
    X_raw: pd.DataFrame,
    X_log: pd.DataFrame,
    save_path: Path | None = None,
) -> plt.Figure:
    """Plot side-by-side raw vs. log1p histograms for all six spending features."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({"figure.dpi": 110, "axes.unicode_minus": False})
    fig, axes = plt.subplots(6, 2, figsize=(13, 19), constrained_layout=True)
    for row, col in enumerate(SPENDING):
        sns.histplot(X_raw[col], bins=30, color="#35758A", ax=axes[row, 0])
        sns.histplot(X_log[col], bins=30, color="#578C65", ax=axes[row, 1])
        axes[row, 0].set(
            title=f"{col} — gốc",
            xlabel="Chi tiêu năm (m.u.)",
            ylabel="Số khách hàng",
        )
        axes[row, 1].set(
            title=f"{col} — log1p",
            xlabel="ln(1 + chi tiêu)",
            ylabel="Số khách hàng",
        )
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_skewness_comparison(
    distribution_comparison: pd.DataFrame,
    save_path: Path | None = None,
) -> plt.Figure:
    """Plot bar chart comparing feature skewness before and after log1p."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({"figure.dpi": 110, "axes.unicode_minus": False})
    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    distribution_comparison[["skew_raw", "skew_log1p"]].plot.bar(
        ax=ax,
        color=["#35758A", "#578C65"],
        rot=30,
    )
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set(
        title="Độ lệch trước và sau log1p",
        xlabel="Biến chi tiêu",
        ylabel="Skewness",
    )
    handles, _ = ax.get_legend_handles_labels()
    ax.legend(handles, ["Gốc", "Log1p"])
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_scaled_boxplots(
    X_scaled: pd.DataFrame,
    save_path: Path | None = None,
) -> plt.Figure:
    """Plot boxplots of the six features after log1p and StandardScaler."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({"figure.dpi": 110, "axes.unicode_minus": False})
    fig, ax = plt.subplots(figsize=(11, 5), constrained_layout=True)
    sns.boxplot(data=X_scaled, color="#A5C8D1", ax=ax)
    ax.set(
        title="Sáu biến sau log1p và StandardScaler",
        xlabel="Biến chi tiêu",
        ylabel="Giá trị chuẩn hóa",
    )
    ax.tick_params(axis="x", rotation=25)
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def export_preprocessed_data(
    X_scaled: pd.DataFrame,
    metadata: pd.DataFrame,
    scaler: StandardScaler,
    out_dir: Path,
) -> dict[str, object]:
    """Save scaled features, context CSV, and preprocessing metadata JSON, then verify."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    scaled_path = out_dir / "spending_log1p_scaled.csv"
    context_path = out_dir / "customer_context.csv"
    meta_path = out_dir / "preprocessing_metadata.json"

    X_scaled.to_csv(scaled_path, index_label="row_id", float_format="%.15g")
    metadata.to_csv(context_path, index_label="row_id")

    preprocessing_metadata: dict[str, object] = {
        "source_file": str(RAW_DATA_RELPATH),
        "source_url": SOURCE_URL,
        "rows": len(X_scaled),
        "features": SPENDING,
        "context_columns": CONTEXT,
        "row_id": "Original zero-based CSV row position; exclude from model input",
        "transform_order": ["numpy.log1p", "sklearn.preprocessing.StandardScaler"],
        "fit_scope": "All 440 observations for descriptive clustering",
        "rows_removed": 0,
        "scaler": {
            "mean": scaler.mean_.tolist(),
            "scale": scaler.scale_.tolist(),
            "var": scaler.var_.tolist(),
            "n_samples_seen": int(scaler.n_samples_seen_),
        },
        "versions": get_library_versions(),
    }
    meta_path.write_text(
        json.dumps(preprocessing_metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    saved = pd.read_csv(scaled_path, index_col="row_id")
    saved_context = pd.read_csv(context_path, index_col="row_id")
    assert list(saved.columns) == SPENDING
    np.testing.assert_allclose(
        saved.to_numpy(), X_scaled.to_numpy(), atol=1e-12, rtol=1e-12
    )
    assert saved.index.equals(saved_context.index)
    np.testing.assert_array_equal(saved_context.to_numpy(), metadata.to_numpy())
    return preprocessing_metadata


def run_preprocessing(root: Path | None = None, save_figures: bool = True) -> dict[str, object]:
    """Execute the full preprocessing pipeline from raw CSV to processed outputs."""
    project_root = resolve_project_root() if root is None else Path(root)
    data_path = project_root / RAW_DATA_RELPATH
    out_dir = project_root / PROCESSED_DIR_RELPATH
    fig_dir = project_root / "docs/images/preprocessing"

    df = load_wholesale_data(data_path)
    validate_raw_dataset(df)
    X_raw, metadata = split_features_context(df)
    X_log, X_scaled, scaler = apply_log1p_standard_scaler(X_raw)
    distribution_comparison, scaling_summary = summarize_distributions(
        X_raw, X_log, X_scaled
    )
    validate_scaled_features(df, X_raw, metadata, X_log, X_scaled, scaler)

    if save_figures:
        for fig in (
            plot_histograms_before_after(
                X_raw, X_log, fig_dir / "histograms_before_after.png"
            ),
            plot_skewness_comparison(
                distribution_comparison, fig_dir / "skewness_before_after.png"
            ),
            plot_scaled_boxplots(X_scaled, fig_dir / "boxplot_scaled.png"),
        ):
            plt.close(fig)

    preprocessing_metadata = export_preprocessed_data(
        X_scaled, metadata, scaler, out_dir
    )
    return {
        "X_raw": X_raw,
        "metadata": metadata,
        "X_log": X_log,
        "X_scaled": X_scaled,
        "scaler": scaler,
        "distribution_comparison": distribution_comparison,
        "scaling_summary": scaling_summary,
        "preprocessing_metadata": preprocessing_metadata,
    }


if __name__ == "__main__":
    run_preprocessing()
    print("Preprocessing completed: data/processed/ and docs/images/preprocessing/ updated.")
