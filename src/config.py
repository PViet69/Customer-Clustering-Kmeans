"""Shared project constants, K-Means settings, and path helpers."""

from __future__ import annotations

from importlib.metadata import version
from pathlib import Path
import platform

SPENDING: list[str] = [
    "Fresh",
    "Milk",
    "Grocery",
    "Frozen",
    "Detergents_Paper",
    "Delicassen",
]
CONTEXT: list[str] = ["Channel", "Region"]
EXPECTED_COLUMNS: list[str] = CONTEXT + SPENDING

CHANNEL_MAP: dict[int, str] = {1: "Horeca", 2: "Retail"}
REGION_MAP: dict[int, str] = {1: "Lisbon", 2: "Oporto", 3: "Other"}

SOURCE_URL = "https://archive.ics.uci.edu/dataset/292/wholesale+customers"
RAW_DATA_RELPATH = Path("data/raw/wholesale_customers.csv")
PROCESSED_DIR_RELPATH = Path("data/processed")

K_VALUES: list[int] = list(range(2, 7))
INIT_METHOD = "k-means++"
N_INIT = 50
RANDOM_STATE = 42
STABILITY_SEEDS: list[int] = [0, 7, 13, 21, 42, 77, 99, 123, 2024, 2026]
SELECTED_PIPELINE = "log1p -> StandardScaler"
SELECTED_K = 2

TRACKED_PACKAGES: tuple[str, ...] = (
    "numpy",
    "pandas",
    "scikit-learn",
    "matplotlib",
    "seaborn",
)


def resolve_project_root(start: Path | None = None) -> Path:
    """Locate the repository root containing data/raw/wholesale_customers.csv."""
    origin = Path.cwd() if start is None else Path(start).resolve()
    candidates = [origin, *origin.parents, Path(__file__).resolve().parent.parent]
    for path in candidates:
        if (path / RAW_DATA_RELPATH).is_file():
            return path
    raise FileNotFoundError(f"Không tìm thấy {RAW_DATA_RELPATH}")


def get_library_versions() -> dict[str, str]:
    """Return runtime versions of Python and core scientific packages."""
    return {
        "python": platform.python_version(),
        **{pkg: version(pkg) for pkg in TRACKED_PACKAGES},
    }
