# Wholesale Customers — K-Means Segmentation

Customer segmentation project applying **K-Means clustering** to the [UCI Wholesale Customers dataset](https://archive.ics.uci.edu/dataset/292/wholesale+customers) (`440` wholesale clients across `6` annual spending categories).

## Overview

Wholesale distributors serve a wide spectrum of business clients—from restaurants and cafés buying mostly fresh produce to retail stores stocking packaged groceries and household goods. Understanding how customers naturally group together by purchasing behavior enables more targeted inventory planning, pricing, and account management.

This project applies **unsupervised K-Means clustering** to the [UCI Wholesale Customers dataset](https://archive.ics.uci.edu/dataset/292/wholesale+customers) (`440` clients, `6` annual spending categories) to discover distinct customer segments purely from spending patterns. Because annual spending distributions are heavily right-skewed with high-value outliers, Euclidean distance in raw monetary units is easily dominated by extreme values. To address this, the pipeline systematically compares a baseline `StandardScaler` space against a `log1p -> StandardScaler` transformation before fitting K-Means.

Rather than relying on a single heuristic to pick the number of clusters, the evaluation combines multiple criteria across `k = 2..6`—inertia (Elbow/SSE), Silhouette score, Davies–Bouldin index, cluster-size balance, and **10-seed Adjusted Rand Index (ARI)** stability—to ensure the chosen segmentation is both well-separated and reproducible across random initializations. Categorical attributes (`Channel` and `Region`) are strictly held out during training and used only for post-hoc validation and interpretation, while 2D PCA is applied exclusively for visual inspection.

### Key Details

- **Clustering features (6):** `Fresh`, `Milk`, `Grocery`, `Frozen`, `Detergents_Paper`, `Delicassen`
- **Held-out context columns (2):** `Channel` (`Horeca` / `Retail`) and `Region` (`Lisbon` / `Oporto` / `Other`)
- **Preprocessing spaces compared:** `StandardScaler` vs. `log1p -> StandardScaler`
- **K-Means configuration:** `k = 2..6`, `init = "k-means++"`, `n_init = 50`, `random_state = 42`
- **Validation & visualization:** Elbow (SSE), Silhouette, Davies–Bouldin, 10-seed ARI (`k = 2, 3, 4`), and 2D PCA projection

## Project Structure

```text
.
├── data/
│   ├── raw/wholesale_customers.csv     # Raw UCI dataset (440 rows)
│   └── processed/                      # Scaled features, cluster labels, metrics, metadata
├── docs/
│   └── images/                         # Generated plots (preprocessing, clustering)
├── notebooks/
│   ├── eda.ipynb                       # Exploratory data analysis notebook
│   ├── preprocessing.ipynb             # Thin preprocessing notebook
│   └── clustering.ipynb                # Thin K-Means experiments notebook
├── src/
│   ├── config.py                       # Shared constants, K-Means hyperparams, path helpers
│   ├── data.py                         # Dataset loader, schema validation, feature/context split
│   ├── preprocessing.py                # log1p -> StandardScaler pipeline & plots
│   └── clustering.py                   # K-Means grid, 10-seed ARI stability, PCA 2D, export
└── requirements.txt                    # Project Dependencies
```

## Setup

Requires **Python 3.12**.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## How to Run

### 1. Preprocessing

```bash
python -m src.preprocessing
```

Generates scaled features and metadata in `data/processed/` and preprocessing plots in `docs/images/preprocessing/`.

### 2. Clustering (per-feature CLI)

Run individual clustering features via `python -m src.clustering <command>`:

```bash
python -m src.clustering load-data    # Load and validate raw dataset
python -m src.clustering preprocess   # Build StandardScaler and log1p -> StandardScaler spaces
python -m src.clustering kmeans       # Run K-Means grid (k=2..6) and print metrics table
python -m src.clustering stability    # Run 10-seed ARI stability check (k=2, 3, 4)
python -m src.clustering pca          # Compute 2D PCA projection for the selected model
python -m src.clustering plot         # Save clustering figures to docs/images/clustering/
python -m src.clustering export       # Export labels, metrics CSV, and metadata JSON
```

Pass `--root <path>` if running from outside the repository root.

### 3. Notebooks

Launch Jupyter from the project root and run notebooks in order:

```bash
jupyter notebook
```

1. `notebooks/eda.ipynb`
2. `notebooks/preprocessing.ipynb`
3. `notebooks/clustering.ipynb`

## Key Outputs

- `data/processed/spending_log1p_scaled.csv` — `log1p -> StandardScaler` spending matrix
- `data/processed/customer_context.csv` — held-out `Channel` and `Region` columns
- `data/processed/cluster_labels.csv` — final `row_id -> cluster` assignments
- `data/processed/clustering_metrics_k2_to_k6.csv` — SSE, Silhouette, Davies–Bouldin, and cluster sizes for `k = 2..6`
- `data/processed/clustering_metadata.json` — hyperparameters, selected model metrics, PCA variance, stability summary, and library versions
