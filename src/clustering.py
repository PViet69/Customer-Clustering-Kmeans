"""K-Means clustering experiments (k=2..6), stability analysis, PCA 2D, and export."""

from __future__ import annotations

import argparse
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


def run_kmeans_grid(
    pipelines: dict[str, pd.DataFrame],
    k_values: list[int] = K_VALUES,
    init: str = INIT_METHOD,
    n_init: int = N_INIT,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, dict[tuple[str, int], KMeans], dict[tuple[str, int], np.ndarray]]:
    """Fit K-Means across k=2..6 for each preprocessing space and record metrics."""
    records: list[dict[str, object]] = []
    models: dict[tuple[str, int], KMeans] = {}
    labels_store: dict[tuple[str, int], np.ndarray] = {}

    for pipe_name, X in pipelines.items():
        sse_k1 = float(np.sum((X.to_numpy() - X.to_numpy().mean(axis=0)) ** 2))
        prev_sse = sse_k1
        for k in k_values:
            km = KMeans(
                n_clusters=k,
                init=init,
                n_init=n_init,
                random_state=random_state,
            )
            labels = km.fit_predict(X)
            sse = float(km.inertia_)
            sil = float(silhouette_score(X, labels))
            db = float(davies_bouldin_score(X, labels))
            counts = pd.Series(labels).value_counts().sort_index()
            sorted_sizes = sorted(counts.tolist(), reverse=True)
            sse_drop_pct = (prev_sse - sse) / prev_sse * 100.0
            prev_sse = sse

            models[(pipe_name, k)] = km
            labels_store[(pipe_name, k)] = labels
            records.append(
                {
                    "pipeline": pipe_name,
                    "k": k,
                    "sse": round(sse, 2),
                    "sse_drop_pct_vs_prev_k": round(sse_drop_pct, 2),
                    "silhouette": round(sil, 4),
                    "davies_bouldin": round(db, 4),
                    "min_cluster_size": int(counts.min()),
                    "max_cluster_size": int(counts.max()),
                    "cluster_sizes_desc": ", ".join(str(s) for s in sorted_sizes),
                    "n_iter": int(km.n_iter_),
                }
            )

    return pd.DataFrame(records), models, labels_store


def evaluate_seed_stability(
    X_log_std: pd.DataFrame,
    k_candidates: tuple[int, ...] = (2, 3, 4),
    seeds: list[int] = STABILITY_SEEDS,
    init: str = INIT_METHOD,
    n_init: int = N_INIT,
) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    """Evaluate pairwise ARI and Silhouette consistency across multiple random seeds."""
    stability_rows: list[dict[str, object]] = []
    for k in k_candidates:
        run_labels: list[np.ndarray] = []
        run_sils: list[float] = []
        for seed in seeds:
            km = KMeans(n_clusters=k, init=init, n_init=n_init, random_state=seed)
            lbl = km.fit_predict(X_log_std)
            run_labels.append(lbl)
            run_sils.append(float(silhouette_score(X_log_std, lbl)))
        aris = [
            adjusted_rand_score(run_labels[i], run_labels[j])
            for i in range(len(seeds))
            for j in range(i + 1, len(seeds))
        ]
        stability_rows.append(
            {
                "k": k,
                "silhouette_min": round(float(np.min(run_sils)), 4),
                "silhouette_max": round(float(np.max(run_sils)), 4),
                "ari_min": round(float(np.min(aris)), 4),
                "ari_median": round(float(np.median(aris)), 4),
                "ari_mean": round(float(np.mean(aris)), 4),
            }
        )
    return pd.DataFrame(stability_rows), stability_rows


def plot_elbow_comparison(
    metrics_df: pd.DataFrame,
    save_path: Path | None = None,
) -> plt.Figure:
    """Plot SSE Elbow curves on separate y-axes for both preprocessing spaces."""
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), constrained_layout=True)

    for ax, pipe_name in zip(axes, ["StandardScaler", "log1p -> StandardScaler"]):
        sub = metrics_df[metrics_df["pipeline"] == pipe_name]
        ax.plot(
            sub["k"],
            sub["sse"],
            marker="o",
            linewidth=2.2,
            markersize=8,
            color=PIPELINE_PALETTE[pipe_name],
        )
        for _, row in sub.iterrows():
            ax.annotate(
                f"{row['sse']:.1f}",
                (row["k"], row["sse"]),
                textcoords="offset points",
                xytext=(0, 8),
                ha="center",
                fontsize=9,
            )
        ax.set_title(f"Elbow (SSE) — {pipe_name}", fontsize=11.5, fontweight="bold")
        ax.set_xlabel("Số cụm (k)")
        ax.set_ylabel("SSE (Inertia trong không gian riêng)")
        ax.set_xticks(K_VALUES)
        ax.set_ylim(bottom=min(sub["sse"]) * 0.88, top=max(sub["sse"]) * 1.09)

    fig.suptitle(
        "So sánh đường cong Elbow (k = 2–6) — Lưu ý: không so trực tiếp trị số SSE giữa hai không gian",
        fontsize=11,
        y=1.03,
    )
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_silhouette_comparison(
    metrics_df: pd.DataFrame,
    save_path: Path | None = None,
) -> plt.Figure:
    """Plot Silhouette Score across k=2..6 for both pipelines and highlight k=2."""
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(9.5, 5.0), constrained_layout=True)

    for pipe_name in ["StandardScaler", "log1p -> StandardScaler"]:
        sub = metrics_df[metrics_df["pipeline"] == pipe_name]
        ax.plot(
            sub["k"],
            sub["silhouette"],
            marker="o",
            linewidth=2.2,
            markersize=8,
            color=PIPELINE_PALETTE[pipe_name],
            label=pipe_name,
        )
        for _, row in sub.iterrows():
            dy = 9 if pipe_name == "StandardScaler" else -15
            ax.annotate(
                f"{row['silhouette']:.4f}",
                (row["k"], row["silhouette"]),
                textcoords="offset points",
                xytext=(0, dy),
                ha="center",
                fontsize=9,
                color=PIPELINE_PALETTE[pipe_name],
                fontweight="bold",
            )

    sel_row = metrics_df[
        (metrics_df["pipeline"] == SELECTED_PIPELINE)
        & (metrics_df["k"] == SELECTED_K)
    ].iloc[0]
    ax.scatter(
        [SELECTED_K],
        [sel_row["silhouette"]],
        s=180,
        facecolors="none",
        edgecolors="#1D4E5F",
        linewidths=2.2,
        zorder=6,
        label=f"Phương án chọn: log1p → StandardScaler (k = {SELECTED_K})",
    )

    ax.set_title(
        "Silhouette Score theo k (tính trong không gian feature của từng phương án)",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.set_xlabel("Số cụm (k)")
    ax.set_ylabel("Silhouette Score trung bình")
    ax.set_xticks(K_VALUES)
    ax.set_ylim(0.10, 0.66)
    ax.legend(loc="upper right", framealpha=0.95)
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_cluster_sizes_comparison(
    metrics_df: pd.DataFrame,
    labels_store: dict[tuple[str, int], np.ndarray],
    save_path: Path | None = None,
) -> plt.Figure:
    """Plot stacked cluster size distributions across k=2..6 for both pipelines."""
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(
        1, 2, figsize=(12.5, 4.8), constrained_layout=True, sharey=True
    )
    bar_colors = ["#35758A", "#578C65", "#D9A441", "#C86D51", "#7D6B91", "#9E9E9E"]

    for ax, pipe_name in zip(axes, ["StandardScaler", "log1p -> StandardScaler"]):
        sub = metrics_df[metrics_df["pipeline"] == pipe_name]
        bottoms = np.zeros(len(K_VALUES))
        for rank in range(max(K_VALUES)):
            vals = []
            for k in K_VALUES:
                sizes = sorted(
                    pd.Series(labels_store[(pipe_name, k)]).value_counts().tolist(),
                    reverse=True,
                )
                vals.append(sizes[rank] if rank < len(sizes) else 0)
            vals_arr = np.array(vals)
            ax.bar(
                K_VALUES,
                vals_arr,
                bottom=bottoms,
                width=0.58,
                color=bar_colors[rank],
                edgecolor="white",
                linewidth=0.8,
                label=f"Cụm lớn thứ {rank + 1}",
            )
            for x_pos, v, b in zip(K_VALUES, vals_arr, bottoms):
                if v >= 22:
                    ax.text(
                        x_pos,
                        b + v / 2,
                        str(v),
                        ha="center",
                        va="center",
                        color="white",
                        fontsize=8.5,
                        fontweight="bold",
                    )
            bottoms += vals_arr
        for _, row in sub.iterrows():
            ax.text(
                row["k"],
                448,
                f"min={row['min_cluster_size']}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                color="#333333",
                fontweight="bold",
            )
        ax.set_title(f"Kích thước các cụm — {pipe_name}", fontsize=11.5, fontweight="bold")
        ax.set_xlabel("Số cụm (k)")
        ax.set_xticks(K_VALUES)
        ax.set_ylim(0, 485)

    axes[0].set_ylabel("Số khách hàng (tổng = 440)")
    axes[1].legend(loc="upper right", bbox_to_anchor=(1.32, 1.0), fontsize=8.5)
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def fit_pca_2d(
    X_log_std: pd.DataFrame,
    selected_model: KMeans,
    random_state: int = RANDOM_STATE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project 6D log1p-scaled features and centroids to 2D PCA for display only."""
    pca = PCA(n_components=2, random_state=random_state)
    coords = pca.fit_transform(X_log_std)
    centroids_df = pd.DataFrame(
        selected_model.cluster_centers_, columns=X_log_std.columns
    )
    centroids_2d = pca.transform(centroids_df)
    evr = pca.explained_variance_ratio_
    return coords, centroids_2d, evr


def plot_pca_2d(
    coords: np.ndarray,
    centroids_2d: np.ndarray,
    selected_labels: np.ndarray,
    evr: np.ndarray,
    save_path: Path | None = None,
) -> plt.Figure:
    """Plot 2D PCA projection of the selected k=2 K-Means clusters and centroids."""
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(8.8, 5.4), constrained_layout=True)
    cluster_colors = {0: "#35758A", 1: "#C86D51"}
    for cl in sorted(np.unique(selected_labels)):
        mask = selected_labels == cl
        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=42,
            alpha=0.78,
            color=cluster_colors[int(cl)],
            edgecolor="white",
            linewidth=0.5,
            label=f"Cụm {cl} (n = {mask.sum()})",
        )
    ax.scatter(
        centroids_2d[:, 0],
        centroids_2d[:, 1],
        marker="X",
        s=240,
        color="#1F2933",
        edgecolor="white",
        linewidth=1.4,
        zorder=6,
        label="Centroid (chiếu PCA 2D)",
    )

    ax.set_title(
        f"Trực quan hóa PCA 2D — {SELECTED_PIPELINE} (k = {SELECTED_K})\n"
        f"Tổng phương sai giải thích: {evr.sum() * 100:.1f}% (PCA chỉ phục vụ hiển thị)",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.set_xlabel(f"PC1 ({evr[0] * 100:.1f}% phương sai)")
    ax.set_ylabel(f"PC2 ({evr[1] * 100:.1f}% phương sai)")
    ax.legend(loc="best", framealpha=0.95)
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def export_clustering_outputs(
    df_index: pd.Index,
    X_log_std: pd.DataFrame,
    selected_model: KMeans,
    selected_labels: np.ndarray,
    metrics_df: pd.DataFrame,
    evr: np.ndarray,
    stability_rows: list[dict[str, object]],
    out_dir: Path,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Validate and export cluster labels, metrics table, and clustering metadata."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cluster_labels_df = pd.DataFrame(
        {
            "row_id": df_index,
            "cluster": selected_labels.astype(int),
        }
    )
    assert len(cluster_labels_df) == 440
    assert cluster_labels_df["row_id"].equals(pd.Series(range(440)))
    assert set(cluster_labels_df["cluster"].unique()) == set(range(SELECTED_K))
    assert not cluster_labels_df.isna().any().any()

    labels_path = out_dir / "cluster_labels.csv"
    metrics_path = out_dir / "clustering_metrics_k2_to_k6.csv"
    meta_path = out_dir / "clustering_metadata.json"

    cluster_labels_df.to_csv(labels_path, index=False)
    metrics_df.to_csv(metrics_path, index=False)

    clustering_metadata: dict[str, object] = {
        "source_file": str(RAW_DATA_RELPATH),
        "rows": int(len(df_index)),
        "features_used": SPENDING,
        "excluded_context_columns": CONTEXT,
        "k_tested": K_VALUES,
        "kmeans_params": {
            "init": INIT_METHOD,
            "n_init": N_INIT,
            "random_state": RANDOM_STATE,
        },
        "selected_pipeline": SELECTED_PIPELINE,
        "selected_k": SELECTED_K,
        "selected_sse": float(selected_model.inertia_),
        "selected_silhouette": float(silhouette_score(X_log_std, selected_labels)),
        "selected_davies_bouldin": float(davies_bouldin_score(X_log_std, selected_labels)),
        "selected_cluster_counts": {
            str(int(k)): int(v)
            for k, v in pd.Series(selected_labels).value_counts().sort_index().items()
        },
        "pca_2d_explained_variance_ratio": [float(v) for v in evr],
        "stability_seeds": STABILITY_SEEDS,
        "stability_summary": stability_rows,
        "versions": get_library_versions(),
    }
    meta_path.write_text(
        json.dumps(clustering_metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    reloaded_labels = pd.read_csv(labels_path)
    assert reloaded_labels.equals(cluster_labels_df)
    return cluster_labels_df, clustering_metadata


def _load_raw_features(root: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame, Path]:
    """Load and validate raw wholesale data, returning (df, X_raw, project_root)."""
    project_root = resolve_project_root() if root is None else Path(root)
    df = load_wholesale_data(project_root / RAW_DATA_RELPATH)
    validate_raw_dataset(df)
    X_raw, _ = split_features_context(df)
    return df, X_raw, project_root


def _build_cli_parser() -> argparse.ArgumentParser:
    """Build single-feature CLI parser (full pipeline orchestration lives in main.py)."""
    parser = argparse.ArgumentParser(
        prog="python -m src.clustering",
        description="Run a specific clustering feature (load-data, preprocess, kmeans, stability, pca, plot, export).",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Optional project root path.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("load-data", help="Load and validate raw wholesale dataset.")
    subparsers.add_parser("preprocess", help="Build StandardScaler and log1p -> StandardScaler spaces.")
    subparsers.add_parser("kmeans", help="Run K-Means grid (k=2..6) and print metrics table.")
    subparsers.add_parser("stability", help="Run 10-seed ARI stability evaluation (k=2, 3, 4).")
    subparsers.add_parser("pca", help="Fit selected K-Means and compute 2D PCA projection.")
    subparsers.add_parser("plot", help="Generate and save clustering figures to docs/images/clustering/.")
    subparsers.add_parser("export", help="Export cluster labels, metrics CSV, and metadata JSON.")
    return parser


def _cli(argv: list[str] | None = None) -> None:
    args = _build_cli_parser().parse_args(argv)
    df, X_raw, project_root = _load_raw_features(args.root)
    out_dir = project_root / PROCESSED_DIR_RELPATH
    fig_dir = project_root / "docs/images/clustering"

    if args.command == "load-data":
        print(f"Loaded {len(df)} rows from {RAW_DATA_RELPATH}; spending features: {list(X_raw.columns)}")
        return

    pipelines = build_preprocessing_spaces(X_raw, processed_dir=out_dir)
    if args.command == "preprocess":
        for name, X in pipelines.items():
            print(f"{name}: shape={X.shape}")
        return

    if args.command == "stability":
        stability_df, _ = evaluate_seed_stability(pipelines[SELECTED_PIPELINE])
        print(stability_df.to_string(index=False))
        return

    metrics_df, models, labels_store = run_kmeans_grid(pipelines)
    if args.command == "kmeans":
        print(metrics_df.to_string(index=False))
        return

    X_log_std = pipelines[SELECTED_PIPELINE]
    selected_model = models[(SELECTED_PIPELINE, SELECTED_K)]
    selected_labels = labels_store[(SELECTED_PIPELINE, SELECTED_K)]
    coords, centroids_2d, evr = fit_pca_2d(X_log_std, selected_model)

    if args.command == "pca":
        print(f"PCA 2D explained variance ratio: PC1={evr[0]:.4f}, PC2={evr[1]:.4f}, total={evr.sum():.4f}")
        return

    if args.command == "plot":
        for fig in (
            plot_elbow_comparison(metrics_df, fig_dir / "elbow_sse_comparison.png"),
            plot_silhouette_comparison(metrics_df, fig_dir / "silhouette_comparison.png"),
            plot_cluster_sizes_comparison(
                metrics_df, labels_store, fig_dir / "cluster_sizes_comparison.png"
            ),
            plot_pca_2d(
                coords, centroids_2d, selected_labels, evr, fig_dir / "pca_2d_selected_k.png"
            ),
        ):
            plt.close(fig)
        print(f"Saved clustering figures to {fig_dir}")
        return

    if args.command == "export":
        _, stability_rows = evaluate_seed_stability(X_log_std)
        export_clustering_outputs(
            df.index,
            X_log_std,
            selected_model,
            selected_labels,
            metrics_df,
            evr,
            stability_rows,
            out_dir,
        )
        print(f"Exported clustering outputs to {out_dir}")


if __name__ == "__main__":
    _cli()
