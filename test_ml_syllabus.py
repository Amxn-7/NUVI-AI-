"""
=============================================================================
NUVI - Verification Suite for Added ML Syllabus Modules
=============================================================================
Tests:
1. Unsupervised Clustering: K-Means, Hierarchical (Agglomerative), DBSCAN,
   Silhouette Score, noise point handling, and edge-case safety.
2. Association Rule Learning: Apriori, FP-Growth, Support/Confidence/Lift,
   and Apriori vs FP-Growth consistency.
3. Recommendation System: Association-rule recommendations + explanations
   and graceful fallback for unknown apps.
4. Dimensionality Reduction: PCA (StandardScaler, explained variance,
   cumulative variance, 2D plot) & Sparse TF-IDF TruncatedSVD.
5. Reinforcement Learning: 5x5 Grid World Q-Learning (Q-table, rewards,
   learned path avoiding obstacles, improvement over episodes, plot) + RL apps.
6. Comparative Study & Ethical AI modules.
7. Integration with commands.parser.parse_and_execute.
=============================================================================
"""

import os
import numpy as np

from ml.clustering import compute_safe_silhouette, run_clustering_comparison
from ml.association_rules import run_association_rule_analysis
from ml.recommendation import recommend_applications
from ml.dimensionality_reduction import run_pca_analysis, run_tfidf_truncated_svd
from ml.reinforcement_learning import (
    GridWorldEnv,
    get_rl_applications,
    run_q_learning_demo,
)
from ml.ml_comparison import get_ml_comparison_report
from ml.ethical_ai import get_ethical_ai_report
from commands.parser import parse_and_execute


def run_syllabus_tests():
    print("=" * 65)
    print("   NUVI ML SYLLABUS ENHANCEMENT VERIFICATION SUITE")
    print("=" * 65)

    # 1. Clustering: K-Means, Hierarchical, DBSCAN, Silhouette Score
    print("\n[TEST 1] Clustering (K-Means, Hierarchical, DBSCAN, Silhouette)...")
    cluster_res = run_clustering_comparison()
    algos = {r["algorithm"]: r for r in cluster_res["results"]}
    assert set(algos.keys()) == {"K-Means", "Hierarchical", "DBSCAN"}
    assert algos["K-Means"]["n_clusters"] == 3
    assert algos["Hierarchical"]["n_clusters"] == 3
    assert algos["K-Means"]["silhouette"] is not None and algos["K-Means"]["silhouette"] > 0.4
    assert algos["Hierarchical"]["silhouette"] is not None and algos["Hierarchical"]["silhouette"] > 0.4
    assert algos["DBSCAN"]["noise_points"] >= 1, "DBSCAN should detect outlier sessions as noise (-1)"
    assert os.path.exists(cluster_res["plot_path"]), "Clustering comparison plot must exist"

    # Edge cases for Silhouette Score (all noise or single cluster)
    dummy_X = np.array([[0.0, 0.0], [0.1, 0.1], [5.0, 5.0], [5.1, 5.1]])
    all_noise_score, _ = compute_safe_silhouette(dummy_X, np.array([-1, -1, -1, -1]))
    single_cluster_score, _ = compute_safe_silhouette(dummy_X, np.array([0, 0, 0, -1]))
    assert all_noise_score is None, "All-noise labels must return None safely"
    assert single_cluster_score is None, "Single-cluster labels must return None safely"
    print(cluster_res["report"])
    print("  PASS: Clustering & Silhouette edge cases verified.")

    # 2. Association Rules: Apriori, FP-Growth, Support/Confidence/Lift
    print("\n[TEST 2] Association Rules (Apriori & FP-Growth)...")
    assoc_res = run_association_rule_analysis(min_support=0.15, min_confidence=0.5)
    assert assoc_res["identical_itemsets"] is True, "Apriori and FP-Growth must find identical frequent itemsets"
    assert len(assoc_res["rules"]) > 0, "Should discover association rules"
    rules_df = assoc_res["rules"]
    assert {"antecedents", "consequents", "support", "confidence", "lift"}.issubset(rules_df.columns)
    # Verify Chrome + VS Code association exists
    has_vscode_chrome = any(
        ({"VS Code"} <= set(r["antecedents"]) and "Chrome" in set(r["consequents"]))
        or ({"Chrome"} <= set(r["antecedents"]) and "VS Code" in set(r["consequents"]))
        for _, r in rules_df.iterrows()
    )
    assert has_vscode_chrome, "Should discover VS Code <-> Chrome association"
    assert os.path.exists(assoc_res["plot_path"]), "Association rules plot must exist"
    print(assoc_res["report"])
    print("  PASS: Apriori, FP-Growth, and metrics verified.")

    # 3. Recommendation System
    print("\n[TEST 3] Recommendation System...")
    rec_vscode = recommend_applications("VS Code", top_n=3)
    assert len(rec_vscode["recommendations"]) >= 1
    rec_apps = [r["app"] for r in rec_vscode["recommendations"]]
    assert "Chrome" in rec_apps or "Terminal" in rec_apps
    for rec in rec_vscode["recommendations"]:
        assert "Confidence=" in rec["reason"] and "Lift=" in rec["reason"]
    rec_unknown = recommend_applications("NonExistentAppXYZ", top_n=2)
    assert rec_unknown["used_fallback"] is True and len(rec_unknown["recommendations"]) == 2
    print(rec_vscode["report"])
    print("  PASS: Explainable recommendations & fallback verified.")

    # 4. Dimensionality Reduction: PCA & TruncatedSVD
    print("\n[TEST 4] PCA & Sparse TF-IDF TruncatedSVD...")
    pca_res = run_pca_analysis()
    cum_var = pca_res["cumulative_variance"]
    assert len(pca_res["explained_variance_ratio"]) >= 2
    assert abs(cum_var[-1] - 1.0) < 1e-6, "Full components cumulative variance must sum to ~1.0"
    assert os.path.exists(pca_res["plot_path"]), "PCA plot must exist"

    svd_res = run_tfidf_truncated_svd()
    assert svd_res["sparse_shape"][0] > 100 and svd_res["sparse_shape"][1] > 100
    assert os.path.exists(svd_res["plot_path"]), "TruncatedSVD plot must exist"
    print(pca_res["report"])
    print(svd_res["report"])
    print("  PASS: PCA & TruncatedSVD verified.")

    # 5. Reinforcement Learning: 5x5 Grid World Q-Learning & RL Applications
    print("\n[TEST 5] Q-Learning 5x5 Grid World & RL Applications...")
    rl_res = run_q_learning_demo(episodes=300)
    assert rl_res["q_table"].shape == (25, 4)
    assert rl_res["reached_goal"] is True, "Agent must reach goal (4, 4) after training"
    env = GridWorldEnv()
    for pos in rl_res["learned_path"]:
        assert pos not in env.obstacles, f"Learned path stepped on obstacle {pos}"
    assert rl_res["late_avg_reward"] > rl_res["early_avg_reward"], "Agent reward must improve across episodes"
    assert os.path.exists(rl_res["plot_path"]), "Q-Learning Grid World plot must exist"
    rl_apps = get_rl_applications()
    assert all(k in rl_apps for k in ["Robotics", "Gaming", "Autonomous Vehicles"])
    print(rl_res["report"])
    print("  PASS: Q-Learning & RL Applications verified.")

    # 6. Comparative Study & Ethical AI
    print("\n[TEST 6] Comparative Study & Ethical AI...")
    comp_txt = get_ml_comparison_report()
    for kw in ["Supervised Learning", "Unsupervised Learning", "Reinforcement Learning", "Logistic Regression"]:
        assert kw.lower() in comp_txt.lower(), f"Missing '{kw}' in comparative report"
    ethics_txt = get_ethical_ai_report()
    for kw in ["AI Bias", "Data Privacy", "Transparency", "Responsible AI", "Explainable AI", "Human Supervision", "Generative AI", "Autonomous AI Agents", "Future Trends"]:
        assert kw.lower() in ethics_txt.lower(), f"Missing '{kw}' in ethical AI report"
    print("  PASS: Comparative Study & Ethical AI content verified.")

    # 7. Command Parser Integration (Lazy Routing + Offline Q&A)
    print("\n[TEST 7] Command Parser Integration...")
    for cmd, expected_substr in [
        ("ml demos", "NUVI ML Syllabus Demonstrations"),
        ("run clustering demo", "Clustering Comparison"),
        ("run association rules demo", "Apriori vs FP-Growth"),
        ("recommend apps for VS Code", "Recommended Applications"),
        ("run pca demo", "PCA Analysis"),
        ("run q-learning demo", "5x5 Grid World Q-Learning"),
        ("rl applications", "Autonomous Vehicles"),
        ("ml comparison", "COMPARATIVE STUDY"),
        ("ethical ai", "ETHICAL CONSIDERATIONS"),
    ]:
        out = parse_and_execute(cmd)
        assert expected_substr in out, f"Command '{cmd}' missing '{expected_substr}' in output"
    print("  PASS: All 9 integrated syllabus commands routed cleanly.")

    print("\n" + "=" * 65)
    print("   ALL NEW ML SYLLABUS TESTS PASSED SUCCESSFULLY!")
    print("=" * 65)


if __name__ == "__main__":
    run_syllabus_tests()
