"""
=============================================================================
NUVI - Dimensionality Reduction: PCA & TruncatedSVD Module
=============================================================================
Academic Context (University ML Syllabus):
1. Why Dimensionality Reduction?
   High-dimensional datasets suffer from the "curse of dimensionality", noise,
   correlated features, and high memory/compute costs. Dimensionality reduction
   projects data onto fewer orthogonal dimensions while preserving key structure.

2. Principal Component Analysis (PCA):
   - Standardizes numerical features (zero mean, unit variance) so scale-heavy
     attributes do not dominate variance.
   - Finds orthogonal principal components (eigenvectors of covariance matrix)
     ordered by descending explained variance ratio.
   - Cumulative explained variance indicates how many components are required
     to retain e.g. 90-95% of total information.

3. Sparse Matrix Handling (TruncatedSVD):
   For sparse matrices such as NUVI's TF-IDF command matrix, converting to dense
   arrays wastes memory and destroys sparsity. Scikit-learn's TruncatedSVD
   computes Latent Semantic Analysis (LSA) directly on sparse CSR matrices.
=============================================================================
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.preprocessing import StandardScaler


def get_pca_overview() -> str:
    """Returns a concise educational explanation of PCA and dimensionality reduction."""
    return (
        "DIMENSIONALITY REDUCTION (PCA & TRUNCATED SVD)\n"
        "----------------------------------------------\n"
        "- Goal: Compress high-dimensional features into fewer orthogonal axes while keeping maximum variance.\n"
        "- Standardization: StandardScaler centers features (mean=0, std=1) before PCA.\n"
        "- Principal Components: Orthogonal directions capturing descending variance ratios.\n"
        "- Cumulative Explained Variance: Sum of variance ratios showing total information retained.\n"
        "- Sparse TF-IDF Data: Uses TruncatedSVD directly on sparse matrices (avoids dense conversion)."
    )


def _load_numerical_dataframe(dataset_path: Optional[str] = None) -> tuple[pd.DataFrame, List[str], Optional[pd.Series], str]:
    base_dir = Path(__file__).parent.parent
    path = Path(dataset_path) if dataset_path else (base_dir / "data" / "desktop_app_usage.csv")
    if not path.exists():
        raise FileNotFoundError(f"PCA dataset not found: {path}")

    df = pd.read_csv(path).drop_duplicates().copy()
    numeric_cols = [
        col for col in df.select_dtypes(include=["number"]).columns
        if not col.lower().endswith("id") and col.lower() != "index"
    ]
    if len(numeric_cols) < 2:
        raise ValueError(f"Dataset '{path.name}' requires at least 2 numerical columns for PCA.")

    for col in numeric_cols:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())

    # Optional categorical label column for color-coding the 2D scatter plot
    cat_cols = [
        col for col in df.select_dtypes(include=["object", "string", "category"]).columns
        if not col.lower().endswith("id") and col.lower() != "date"
    ]
    labels = df[cat_cols[0]] if cat_cols else None
    return df.reset_index(drop=True), numeric_cols, labels, path.name


def run_pca_analysis(
    dataset_path: Optional[str] = None,
    n_components: Optional[int] = None,
    output_image: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Loads numerical data, standardizes features, applies PCA, computes explained
    and cumulative variance ratios, and generates a 2D scatter + scree plot.
    """
    base_dir = Path(__file__).parent.parent
    df, feature_cols, labels, filename = _load_numerical_dataframe(dataset_path)

    X_scaled = StandardScaler().fit_transform(df[feature_cols].values)
    max_comps = min(len(df), len(feature_cols))
    comps = max_comps if n_components is None else max(2, min(n_components, max_comps))

    pca = PCA(n_components=comps, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    explained = pca.explained_variance_ratio_
    cumulative = np.cumsum(explained)

    plot_path = Path(output_image) if output_image else (base_dir / "output" / "pca_2d_scatter.png")
    plot_path.parent.mkdir(parents=True, exist_ok=True)

    fig = Figure(figsize=(11, 4.8), dpi=120)
    FigureCanvasAgg(fig)

    # Left subplot: 2D PCA scatter (PC1 vs PC2)
    ax1 = fig.add_subplot(1, 2, 1)
    if labels is not None and labels.nunique() <= 10:
        palette = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728", "#9467bd", "#17becf", "#8c564b"]
        for idx, group in enumerate(labels.unique()):
            mask = (labels == group).values
            ax1.scatter(
                X_pca[mask, 0], X_pca[mask, 1],
                c=palette[idx % len(palette)], label=str(group),
                s=55, alpha=0.88, edgecolors="#222222", linewidths=0.5,
            )
        ax1.legend(fontsize=7.5, loc="best")
    else:
        ax1.scatter(X_pca[:, 0], X_pca[:, 1], c="#3498db", s=55, alpha=0.85, edgecolors="#222222")

    ax1.set_title(f"PCA 2D Projection ({filename})", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel(f"PC1 ({explained[0] * 100:.1f}% variance)", fontsize=9)
    ax1.set_ylabel(f"PC2 ({explained[1] * 100:.1f}% variance)", fontsize=9)
    ax1.grid(True, linestyle="--", alpha=0.4)

    # Right subplot: Individual & Cumulative Explained Variance
    ax2 = fig.add_subplot(1, 2, 2)
    pc_names = [f"PC{i + 1}" for i in range(len(explained))]
    ax2.bar(pc_names, explained * 100, color="#3498db", alpha=0.75, label="Individual Variance (%)")
    ax2.plot(pc_names, cumulative * 100, color="#e74c3c", marker="o", linewidth=2, label="Cumulative Variance (%)")
    ax2.axhline(90, color="#2ecc71", linestyle="--", linewidth=1, label="90% Threshold")
    ax2.set_ylim(0, 108)
    ax2.set_title("Explained & Cumulative Variance Ratio", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("Variance Explained (%)", fontsize=9)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.legend(fontsize=8, loc="center right")

    fig.tight_layout()
    fig.savefig(plot_path, dpi=120)

    lines = [
        "=== NUVI Dimensionality Reduction: PCA Analysis ===",
        f"Dataset: {filename} | Samples: {len(df)} | Features ({len(feature_cols)}): {', '.join(feature_cols)}",
        "",
        "Explained Variance per Principal Component:",
    ]
    for i, (exp, cum) in enumerate(zip(explained, cumulative), start=1):
        lines.append(f"  PC{i}: {exp * 100:6.2f}%  |  Cumulative: {cum * 100:6.2f}%")
    lines.extend([
        "",
        f"2D Variance Retained (PC1 + PC2): {cumulative[1] * 100:.2f}%",
        f"PCA plot saved to: {plot_path.resolve()}",
    ])

    return {
        "dataset": filename,
        "features": feature_cols,
        "explained_variance_ratio": explained.tolist(),
        "cumulative_variance": cumulative.tolist(),
        "projected_2d": X_pca[:, :2].tolist(),
        "plot_path": str(plot_path.resolve()),
        "report": "\n".join(lines),
    }


def run_tfidf_truncated_svd(
    n_components: int = 2,
    output_image: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Applies TruncatedSVD directly to NUVI's sparse TF-IDF command matrix without
    converting the sparse matrix to a dense array.
    """
    base_dir = Path(__file__).parent.parent
    commands_path = base_dir / "data" / "commands.csv"
    vectorizer_path = base_dir / "models" / "tfidf_vectorizer.pkl"

    if not commands_path.exists() or not vectorizer_path.exists():
        raise FileNotFoundError("Existing NUVI commands.csv or tfidf_vectorizer.pkl not found.")

    df = pd.read_csv(commands_path).dropna(subset=["command", "intent"]).drop_duplicates(subset=["command"])
    vectorizer = joblib.load(vectorizer_path)
    X_sparse = vectorizer.transform(df["command"].astype(str))

    svd = TruncatedSVD(n_components=max(2, n_components), random_state=42)
    X_reduced = svd.fit_transform(X_sparse)
    explained = svd.explained_variance_ratio_
    cumulative = np.cumsum(explained)

    plot_path = Path(output_image) if output_image else (base_dir / "output" / "tfidf_svd_2d.png")
    plot_path.parent.mkdir(parents=True, exist_ok=True)

    fig = Figure(figsize=(8.2, 5.5), dpi=120)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(1, 1, 1)
    palette = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728", "#9467bd", "#17becf", "#8c564b"]

    intents = sorted(df["intent"].unique())
    for idx, intent in enumerate(intents):
        mask = (df["intent"] == intent).values
        ax.scatter(
            X_reduced[mask, 0], X_reduced[mask, 1],
            c=palette[idx % len(palette)], label=intent, s=36, alpha=0.8,
        )

    ax.set_title("NUVI Sparse TF-IDF Commands Projected via TruncatedSVD (2D)", fontsize=11, fontweight="bold")
    ax.set_xlabel(f"SVD Component 1 ({explained[0] * 100:.2f}% var)", fontsize=9)
    ax.set_ylabel(f"SVD Component 2 ({explained[1] * 100:.2f}% var)", fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=7.5, loc="best")
    fig.tight_layout()
    fig.savefig(plot_path, dpi=120)

    lines = [
        "=== NUVI Sparse TF-IDF Dimensionality Reduction (TruncatedSVD) ===",
        f"Sparse Matrix Shape: {X_sparse.shape} (nnz={X_sparse.nnz}, dense avoided)",
        f"Component 1 Variance: {explained[0] * 100:.2f}% | Component 2 Variance: {explained[1] * 100:.2f}%",
        f"Cumulative Variance ({len(explained)} components): {cumulative[-1] * 100:.2f}%",
        f"TruncatedSVD plot saved to: {plot_path.resolve()}",
    ]

    return {
        "sparse_shape": X_sparse.shape,
        "explained_variance_ratio": explained.tolist(),
        "cumulative_variance": cumulative.tolist(),
        "plot_path": str(plot_path.resolve()),
        "report": "\n".join(lines),
    }


if __name__ == "__main__":
    print(get_pca_overview())
    print()
    pca_res = run_pca_analysis()
    print(pca_res["report"])
    print()
    svd_res = run_tfidf_truncated_svd()
    print(svd_res["report"])
