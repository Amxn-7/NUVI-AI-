"""
=============================================================================
NUVI - Unsupervised Learning: Clustering Module
=============================================================================
Academic Context (University ML Syllabus):
1. Introduction to Unsupervised Learning:
   Unlike Supervised Learning (which learns from labeled pairs (X, y)),
   Unsupervised Learning discovers hidden structures, groupings, and patterns
   from unlabeled data X without predefined target labels.

2. Clustering Concepts:
   Grouping data points so that objects within the same cluster are more
   similar to each other than to those in other clusters.

3. Implemented Algorithms (Scikit-Learn):
   - K-Means: Partitional centroid-based clustering minimizing within-cluster
     sum of squares (inertia). Requires specifying K in advance.
   - Hierarchical Clustering (AgglomerativeClustering): Bottom-up linkage
     merging closest pairs of clusters into a hierarchy (Ward linkage).
   - DBSCAN: Density-Based Spatial Clustering of Applications with Noise.
     Finds arbitrary-shaped clusters using eps & min_samples and labels
     low-density outliers as noise (-1).

4. Cluster Evaluation (Silhouette Score):
   Measures how well-separated and cohesive clusters are in [-1, +1]:
   s(i) = (b(i) - a(i)) / max(a(i), b(i)), where a(i) is mean intra-cluster
   distance and b(i) is mean nearest-cluster distance.
=============================================================================
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


def get_clustering_overview() -> str:
    """Returns a concise educational summary of Unsupervised Learning and Clustering."""
    return (
        "UNSUPERVISED LEARNING & CLUSTERING\n"
        "----------------------------------\n"
        "- Unsupervised Learning: Discovers hidden patterns in unlabeled data (no target y).\n"
        "- K-Means: Partitions data into K spherical clusters around centroids by minimizing inertia.\n"
        "- Hierarchical (Agglomerative): Merges closest clusters bottom-up (e.g., Ward linkage).\n"
        "- DBSCAN: Groups dense regions (eps, min_samples) and isolates outliers as noise (-1).\n"
        "- Silhouette Score: Evaluates cluster cohesion vs separation in [-1, +1] (higher is better).\n"
        "- Applications: Desktop session profiling, customer segmentation, anomaly detection, document grouping."
    )


def load_and_preprocess_clustering_data(
    dataset_path: Optional[str] = None,
) -> Tuple[pd.DataFrame, np.ndarray, List[str]]:
    """
    Loads a dataset, cleans missing/duplicate records, extracts numerical features,
    and standardizes them using StandardScaler.
    """
    base_dir = Path(__file__).parent.parent
    path = Path(dataset_path) if dataset_path else (base_dir / "data" / "desktop_app_usage.csv")
    if not path.exists():
        raise FileNotFoundError(f"Clustering dataset not found: {path}")

    df = pd.read_csv(path).drop_duplicates().copy()

    # Select numeric feature columns, excluding pure identifier columns
    numeric_cols = [
        col for col in df.select_dtypes(include=["number"]).columns
        if not col.lower().endswith("id") and col.lower() != "index"
    ]
    if len(numeric_cols) < 2:
        raise ValueError(f"Dataset '{path.name}' must have at least 2 numerical columns for clustering.")

    # Median imputation for any missing numerical values
    for col in numeric_cols:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[numeric_cols].values)
    return df.reset_index(drop=True), X_scaled, numeric_cols


def compute_safe_silhouette(
    X_scaled: np.ndarray,
    labels: np.ndarray,
    ignore_noise: bool = True,
) -> Tuple[Optional[float], str]:
    """
    Safely computes Silhouette Score, handling DBSCAN noise (-1) and invalid
    cluster counts (< 2 clusters or >= n_samples clusters).
    """
    labels_arr = np.asarray(labels)
    if ignore_noise and -1 in labels_arr:
        mask = labels_arr != -1
        X_eval = X_scaled[mask]
        labels_eval = labels_arr[mask]
        noise_count = int((~mask).sum())
        note_prefix = f"excl. {noise_count} noise point(s)"
    else:
        X_eval = X_scaled
        labels_eval = labels_arr
        note_prefix = "all points"

    unique_labels = np.unique(labels_eval)
    n_clusters = len(unique_labels)
    n_samples = len(X_eval)

    if n_samples < 3:
        return None, f"Unavailable ({note_prefix}: need >= 3 valid samples, got {n_samples})"
    if n_clusters < 2:
        return None, f"Unavailable ({note_prefix}: need >= 2 clusters, found {n_clusters})"
    if n_clusters >= n_samples:
        return None, f"Unavailable ({note_prefix}: clusters {n_clusters} >= samples {n_samples})"

    score = float(silhouette_score(X_eval, labels_eval))
    return score, f"Computed ({note_prefix})"


def _save_clustering_plot(
    X_scaled: np.ndarray,
    results: List[Dict[str, Any]],
    output_path: Path,
) -> str:
    """Generates a 2x2 comparison figure (3 algorithm scatter plots + Silhouette bar chart)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Project scaled features to 2D via PCA for clear visualization
    pca = PCA(n_components=2, random_state=42)
    X_2d = pca.fit_transform(X_scaled)
    var_pct = pca.explained_variance_ratio_ * 100

    fig = Figure(figsize=(11, 8.5), dpi=120)
    FigureCanvasAgg(fig)
    palette = ["#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd", "#17becf", "#8c564b"]

    for idx, res in enumerate(results):
        ax = fig.add_subplot(2, 2, idx + 1)
        labels = np.asarray(res["labels"])
        for lbl in sorted(np.unique(labels)):
            mask = labels == lbl
            if lbl == -1:
                ax.scatter(
                    X_2d[mask, 0], X_2d[mask, 1],
                    c="#7f7f7f", marker="x", s=70, linewidths=1.8, label="Noise (-1)",
                )
            else:
                color = palette[int(lbl) % len(palette)]
                ax.scatter(
                    X_2d[mask, 0], X_2d[mask, 1],
                    c=color, s=55, alpha=0.88, edgecolors="#222222", linewidths=0.5,
                    label=f"Cluster {lbl}",
                )
        sil_str = f"{res['silhouette']:.3f}" if res["silhouette"] is not None else "N/A"
        ax.set_title(f"{res['algorithm']} (Clusters={res['n_clusters']}, Sil={sil_str})", fontsize=10, fontweight="bold")
        ax.set_xlabel(f"PC1 ({var_pct[0]:.1f}% var)", fontsize=9)
        ax.set_ylabel(f"PC2 ({var_pct[1]:.1f}% var)", fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=7.5, loc="best")

    # 4th panel: Silhouette Score comparison bar chart
    ax_bar = fig.add_subplot(2, 2, 4)
    names = [r["algorithm"] for r in results]
    scores = [r["silhouette"] if r["silhouette"] is not None else 0.0 for r in results]
    bar_colors = ["#3498db", "#2ecc71", "#e67e22"]
    bars = ax_bar.bar(names, scores, color=bar_colors, edgecolor="#2c3e50", alpha=0.88)
    ax_bar.set_ylim(0, max(1.0, max(scores) + 0.15))
    ax_bar.set_title("Silhouette Score Comparison", fontsize=10, fontweight="bold")
    ax_bar.set_ylabel("Silhouette Score", fontsize=9)
    ax_bar.grid(axis="y", linestyle="--", alpha=0.4)
    for bar, r in zip(bars, results):
        label_txt = f"{r['silhouette']:.3f}" if r["silhouette"] is not None else "N/A"
        ax_bar.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            label_txt,
            ha="center", va="bottom", fontsize=9, fontweight="bold",
        )

    fig.suptitle("NUVI Unsupervised Learning: Clustering Comparison", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(output_path, dpi=120)
    return str(output_path.resolve())


def run_clustering_comparison(
    dataset_path: Optional[str] = None,
    n_clusters: int = 3,
    dbscan_eps: float = 1.2,
    dbscan_min_samples: int = 3,
    output_image: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Runs K-Means, Hierarchical (AgglomerativeClustering), and DBSCAN on scaled
    numerical features, evaluates Silhouette Scores, and exports a comparison plot.
    """
    base_dir = Path(__file__).parent.parent
    df, X_scaled, feature_cols = load_and_preprocess_clustering_data(dataset_path)

    effective_k = max(2, min(n_clusters, len(df) - 1))

    models = [
        ("K-Means", KMeans(n_clusters=effective_k, random_state=42, n_init=10)),
        ("Hierarchical", AgglomerativeClustering(n_clusters=effective_k, linkage="ward")),
        ("DBSCAN", DBSCAN(eps=dbscan_eps, min_samples=dbscan_min_samples)),
    ]

    results: List[Dict[str, Any]] = []
    for algo_name, model in models:
        labels = model.fit_predict(X_scaled)
        unique_non_noise = [lbl for lbl in np.unique(labels) if lbl != -1]
        noise_count = int(np.sum(labels == -1))
        sil_score, sil_note = compute_safe_silhouette(X_scaled, labels, ignore_noise=True)

        results.append({
            "algorithm": algo_name,
            "labels": labels.tolist(),
            "n_clusters": len(unique_non_noise),
            "noise_points": noise_count,
            "silhouette": sil_score,
            "silhouette_note": sil_note,
        })

    # Add K-Means cluster assignment column to a copy for inspection
    assigned_df = df.copy()
    assigned_df["kmeans_cluster"] = results[0]["labels"]
    assigned_df["hierarchical_cluster"] = results[1]["labels"]
    assigned_df["dbscan_cluster"] = results[2]["labels"]

    plot_path = Path(output_image) if output_image else (base_dir / "output" / "clustering_comparison.png")
    saved_plot = _save_clustering_plot(X_scaled, results, plot_path)

    best_valid = [r for r in results if r["silhouette"] is not None]
    best_algo = max(best_valid, key=lambda r: r["silhouette"])["algorithm"] if best_valid else "N/A"

    lines = [
        "=== NUVI Unsupervised Learning: Clustering Comparison ===",
        f"Samples: {len(df)} | Scaled Features ({len(feature_cols)}): {', '.join(feature_cols)}",
        "",
        f"{'Algorithm':<15} {'Clusters':>8} {'Noise':>7} {'Silhouette':>12}   Notes",
        "-" * 72,
    ]
    for r in results:
        sil_txt = f"{r['silhouette']:.4f}" if r["silhouette"] is not None else "N/A"
        lines.append(
            f"{r['algorithm']:<15} {r['n_clusters']:>8} {r['noise_points']:>7} {sil_txt:>12}   {r['silhouette_note']}"
        )
    lines.extend([
        "-" * 72,
        f"Best Silhouette Score: {best_algo}",
        f"Visualization saved to: {saved_plot}",
    ])

    return {
        "samples": len(df),
        "features": feature_cols,
        "results": results,
        "best_algorithm": best_algo,
        "assigned_df": assigned_df,
        "plot_path": saved_plot,
        "report": "\n".join(lines),
    }


if __name__ == "__main__":
    print(get_clustering_overview())
    print()
    summary = run_clustering_comparison()
    print(summary["report"])
