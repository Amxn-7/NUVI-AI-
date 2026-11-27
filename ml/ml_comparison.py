"""
=============================================================================
NUVI - Comparative Study of Machine Learning Paradigms
=============================================================================
Academic Context (University ML Syllabus):
Compares the three foundational Machine Learning paradigms:
1. Supervised Learning
2. Unsupervised Learning
3. Reinforcement Learning

Connects NUVI-AI's existing TF-IDF + Logistic Regression pipeline directly with
the new Unsupervised (Clustering, Association Rules, PCA) and Reinforcement
Learning (Q-Learning Grid World) modules.
=============================================================================
"""

from typing import Dict, List


ML_COMPARISON_DATA: List[Dict[str, str]] = [
    {
        "paradigm": "Supervised Learning",
        "definition": "Learns a mapping function f(X) -> y from labeled input-output pairs.",
        "data_type": "Labeled data (features X paired with ground-truth target labels y).",
        "learning_mechanism": "Minimizes prediction loss between predicted y_hat and true label y via optimization.",
        "objective": "Predict accurate class labels or continuous numeric values on unseen test data.",
        "algorithms": "Logistic Regression, Linear Regression, Decision Trees, Random Forest, SVM, Neural Networks.",
        "applications": "Spam filtering, medical diagnosis, intent recognition, credit scoring, price forecasting.",
        "nuvi_example": (
            "NUVI Intent Classifier (ml/train_model.py, ml/predict_intent.py): "
            "TF-IDF features + Multinomial Logistic Regression trained on labeled commands.csv "
            "to classify user commands into 7 intents."
        ),
    },
    {
        "paradigm": "Unsupervised Learning",
        "definition": "Discovers hidden structures, groupings, or associations in unlabeled data.",
        "data_type": "Unlabeled data (features X or transaction baskets without target labels y).",
        "learning_mechanism": "Optimizes similarity, density, co-occurrence support, or variance preservation.",
        "objective": "Cluster similar samples, compress dimensions, or mine frequent itemset patterns.",
        "algorithms": "K-Means, Hierarchical (Agglomerative), DBSCAN, PCA, TruncatedSVD, Apriori, FP-Growth.",
        "applications": "Customer segmentation, market basket analysis, anomaly detection, topic/feature compression.",
        "nuvi_example": (
            "NUVI Unsupervised Modules: (1) ml/clustering.py segments desktop usage sessions "
            "(K-Means, Hierarchical, DBSCAN + Silhouette Score); (2) ml/association_rules.py & "
            "ml/recommendation.py mine co-occurring apps (Apriori/FP-Growth); "
            "(3) ml/dimensionality_reduction.py applies PCA & TruncatedSVD on TF-IDF commands."
        ),
    },
    {
        "paradigm": "Reinforcement Learning",
        "definition": "An agent learns optimal sequential decisions by interacting with an environment.",
        "data_type": "Sequential experience tuples (State, Action, Reward, Next State) generated online.",
        "learning_mechanism": "Trial-and-error exploration (epsilon-greedy) with Bellman value/Q-table updates.",
        "objective": "Learn a policy pi(s) that maximizes expected cumulative discounted reward over time.",
        "algorithms": "Q-Learning, SARSA, Deep Q-Networks (DQN), Policy Gradient, PPO.",
        "applications": "Robotics control, strategic gaming (Chess/Go), autonomous vehicles, resource scheduling.",
        "nuvi_example": (
            "NUVI Q-Learning Grid World (ml/reinforcement_learning.py): "
            "An AI agent navigates a 5x5 grid with obstacles (+10 goal, -5 obstacle, -1 step) "
            "across episodes to learn the optimal path and value function."
        ),
    },
]


def get_ml_comparison_report() -> str:
    """Formats the comparative study of Supervised, Unsupervised, and RL paradigms."""
    lines = [
        "==========================================================================",
        "   NUVI-AI COMPARATIVE STUDY OF MACHINE LEARNING PARADIGMS",
        "==========================================================================",
        "",
        f"{'Dimension':<20} | {'Supervised':<18} | {'Unsupervised':<18} | {'Reinforcement':<18}",
        "-" * 82,
        f"{'Data Required':<20} | {'Labeled (X, y)':<18} | {'Unlabeled (X)':<18} | {'Env Feedback (S,A,R)':<18}",
        f"{'Goal':<20} | {'Predict labels':<18} | {'Find patterns':<18} | {'Maximize reward':<18}",
        f"{'Feedback':<20} | {'Direct ground truth':<18} | {'None (intrinsic)':<18} | {'Delayed scalar reward':<18}",
        f"{'NUVI-AI Module':<20} | {'Logistic Regression':<18} | {'Cluster/PCA/Rules':<18} | {'5x5 Q-Learning':<18}",
        "-" * 82,
        "",
    ]

    for entry in ML_COMPARISON_DATA:
        lines.extend([
            f"[{entry['paradigm'].upper()}]",
            f"  - Definition         : {entry['definition']}",
            f"  - Type of Data       : {entry['data_type']}",
            f"  - Learning Mechanism : {entry['learning_mechanism']}",
            f"  - Objective          : {entry['objective']}",
            f"  - Key Algorithms     : {entry['algorithms']}",
            f"  - Real-World Uses    : {entry['applications']}",
            f"  - NUVI-AI Connection : {entry['nuvi_example']}",
            "",
        ])

    return "\n".join(lines)


if __name__ == "__main__":
    print(get_ml_comparison_report())
