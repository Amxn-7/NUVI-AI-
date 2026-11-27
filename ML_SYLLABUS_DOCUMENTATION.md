# NUVI-AI: Extended Machine Learning Syllabus Documentation

This document details all newly added Machine Learning syllabus modules in **NUVI (AI)**, extending the existing Supervised Learning pipeline (`TF-IDF + Logistic Regression`) without modifying existing UI, assistant features, or model behavior.

---

## 1. Overview of New Modules

| Syllabus Topic | Module Path | Dataset Used | Generated Visuals |
| :--- | :--- | :--- | :--- |
| Unsupervised Learning – Clustering | `ml/clustering.py` | `data/desktop_app_usage.csv` | `output/clustering_comparison.png` |
| Association Rule Learning | `ml/association_rules.py` | `data/app_usage_transactions.csv` | `output/association_rules.png` |
| Recommendation System | `ml/recommendation.py` | `data/app_usage_transactions.csv` | Uses mined rules |
| Dimensionality Reduction (PCA & SVD) | `ml/dimensionality_reduction.py` | `data/desktop_app_usage.csv`, `data/commands.csv` | `output/pca_2d_scatter.png`, `output/tfidf_svd_2d.png` |
| Reinforcement Learning & Applications | `ml/reinforcement_learning.py` | Built-in 5×5 Grid World | `output/q_learning_gridworld.png` |
| Comparative Study of ML Paradigms | `ml/ml_comparison.py` | Connects all NUVI ML modules | Textual comparison table |
| Ethical AI & Future Trends | `ml/ethical_ai.py` | Educational knowledge module | Structured study guide |

---

## 2. Unsupervised Learning – Clustering (`ml/clustering.py`)

### Working Principle
Unsupervised learning discovers hidden structure in unlabeled feature vectors $X$ (no target label $y$). Before clustering, missing numerical values are imputed with column medians, duplicates are removed, and features are standardized using `StandardScaler`:

$$z = \frac{x - \mu}{\sigma}$$

Three Scikit-learn clustering algorithms are executed and compared:
1. **K-Means (`KMeans`)**: Partitions $n$ samples into $K$ clusters by iteratively assigning points to the nearest centroid $\mu_k$ and updating centroids to minimize within-cluster sum of squares (inertia):
   $$J = \sum_{k=1}^{K} \sum_{x_i \in C_k} \|x_i - \mu_k\|^2$$
2. **Hierarchical Clustering (`AgglomerativeClustering`)**: Bottom-up clustering that starts with each sample as its own cluster and iteratively merges the closest pair of clusters using **Ward linkage** (minimizing total within-cluster variance).
3. **DBSCAN (`DBSCAN`)**: Density-based clustering controlled by neighborhood radius $\varepsilon$ (`eps`) and minimum points (`min_samples`). Dense core regions form clusters of arbitrary shape, while sparse outliers are labeled as noise (`-1`).

### Cluster Evaluation (Silhouette Score)
For a sample $i$, let $a(i)$ be the mean intra-cluster distance and $b(i)$ be the mean nearest-cluster distance:

$$s(i) = \frac{b(i) - a(i)}{\max(a(i), b(i))} \in [-1, +1]$$

`compute_safe_silhouette()` filters out DBSCAN noise points (`label == -1`) and safely returns `None` with a diagnostic note if fewer than 2 clusters or fewer than 3 valid samples exist.

### Dataset & Execution
- **Dataset**: `data/desktop_app_usage.csv` (27 desktop usage sessions across 5 numeric features: `daily_coding_mins`, `browser_mins`, `media_mins`, `file_ops_count`, `ai_queries_count`, including 3 outlier sessions).
- **Run Standalone**:
  ```powershell
  python -m ml.clustering
  ```
- **Run via NUVI**: `run clustering demo`

### Sample Output
```text
Algorithm       Clusters   Noise   Silhouette   Notes
------------------------------------------------------------------------
K-Means                3       0       0.6195   Computed (all points)
Hierarchical           3       0       0.6195   Computed (all points)
DBSCAN                 3       3       0.8211   Computed (excl. 3 noise point(s))
```

### Advantages, Limitations & Applications
- **K-Means**: Fast ($O(nKt)$), simple; requires choosing $K$ upfront and assumes spherical clusters.
- **Hierarchical**: No $K$ required upfront, produces dendrogram hierarchy; higher $O(n^2)$ memory/compute on large datasets.
- **DBSCAN**: Finds arbitrary shapes and isolates outliers automatically; sensitive to `eps` and `min_samples` on varying densities.
- **Applications**: Desktop user profiling, anomaly/fraud detection, customer segmentation, document grouping.

---

## 3. Association Rule Learning (`ml/association_rules.py`)

### Working Principle
Market Basket Analysis mines frequent co-occurring items from transactional sessions and extracts rules $A \Rightarrow B$:
- **Support**: Fraction of transactions containing $A \cup B$:
  $$\text{Support}(A \cup B) = \frac{\text{count}(A \cup B)}{N}$$
- **Confidence**: Conditional probability of $B$ given $A$:
  $$\text{Confidence}(A \Rightarrow B) = \frac{\text{Support}(A \cup B)}{\text{Support}(A)}$$
- **Lift**: Ratio of observed confidence to expected random co-occurrence ($>1$ indicates positive association):
  $$\text{Lift}(A \Rightarrow B) = \frac{\text{Confidence}(A \Rightarrow B)}{\text{Support}(B)}$$

### Algorithms & Implementation Details
- **Apriori**: Generates level-$k$ candidate itemsets $C_k$ from $L_{k-1}$ and prunes candidates whose subsets are infrequent (downward-closure property).
- **FP-Growth**: Compresses transactions into a prefix **FP-Tree** in 2 scans and recursively mines conditional pattern bases without generating explicit candidates.
- **Backend Compatibility**: Uses `mlxtend` (`TransactionEncoder`, `apriori`, `fpgrowth`, `association_rules`) automatically if installed and compatible; otherwise runs NUVI's built-in Python Apriori and FP-Tree implementations with identical Support/Confidence/Lift outputs.

### Dataset & Execution
- **Dataset**: `data/app_usage_transactions.csv` (30 desktop workflow sessions containing apps such as `VS Code`, `Chrome`, `Terminal`, `GitHub`, `LeetCode`, `Word`, `PDF Reader`, `Excel`, `Spotify`).
- **Run Standalone**:
  ```powershell
  python -m ml.association_rules
  ```
- **Run via NUVI**: `run association rules demo`

### Sample Output
```text
Apriori vs FP-Growth Comparison:
  Apriori   -> Frequent Itemsets:  20 | Time: 7.39 ms
  FP-Growth -> Frequent Itemsets:  20 | Time: 2.83 ms
  Identical Itemsets Discovered : Yes

Top Frequent Itemsets:
  {Chrome, VS Code}                      Support: 0.533
  {Terminal, VS Code}                    Support: 0.467
```

### Advantages, Limitations & Applications
- **Apriori**: Easy to understand; multiple dataset scans and candidate explosion on dense data.
- **FP-Growth**: Much faster on dense transactions by avoiding candidate generation; FP-Tree may grow large if transactions share few items.
- **Applications**: Retail market basket optimization, app workflow bundling, cross-selling, medical co-morbidity mining.

---

## 4. Recommendation System (`ml/recommendation.py`)

### Working Principle
Reuses the rules mined by `ml/association_rules.py`. Given one or more active applications $U$ (e.g., `VS Code`), it matches rules where $A \subseteq U$ and $B \cap U = \emptyset$, ranks candidate apps by `(Confidence, Lift, Support)`, and produces human-readable explanations for each suggestion. If no direct rule matches an unfamiliar app, it falls back to top globally frequent apps.

### Execution & Sample Output
- **Run Standalone**:
  ```powershell
  python -m ml.recommendation
  ```
- **Run via NUVI**: `recommend apps for VS Code`
```text
Active / Frequent App(s): VS Code
Recommended Applications:
  1. Chrome
     Why: Users who open [VS Code] also open 'Chrome' in 84.2% of sessions (Confidence=0.84, Lift=0.97, Support=0.53).
  2. Terminal
     Why: Users who open [VS Code] also open 'Terminal' in 73.7% of sessions (Confidence=0.74, Lift=1.58, Support=0.47).
```

---

## 5. Dimensionality Reduction – PCA & TruncatedSVD (`ml/dimensionality_reduction.py`)

### Working Principle
**Principal Component Analysis (PCA)** projects standardized features $Z$ onto orthogonal principal components ordered by descending variance (via SVD / eigendecomposition of the covariance matrix $\Sigma = \frac{1}{n-1} Z^T Z$).

- **Explained Variance Ratio** of component $k$:
  $$\text{EVR}_k = \frac{\lambda_k}{\sum_{j=1}^{d} \lambda_j}$$
- **Cumulative Explained Variance**:
  $$\text{CEV}_m = \sum_{k=1}^{m} \text{EVR}_k$$

**Sparse Matrix Handling (`TruncatedSVD`)**: For NUVI's sparse TF-IDF matrix (`models/tfidf_vectorizer.pkl` applied to `data/commands.csv`), `run_tfidf_truncated_svd()` applies `sklearn.decomposition.TruncatedSVD` directly to the CSR sparse matrix without calling `.toarray()`, avoiding unnecessary dense memory expansion.

### Execution & Sample Output
- **Run Standalone**:
  ```powershell
  python -m ml.dimensionality_reduction
  ```
- **Run via NUVI**: `run pca demo`
```text
PC1:  49.68%  |  Cumulative:  49.68%
PC2:  31.59%  |  Cumulative:  81.27%
2D Variance Retained (PC1 + PC2): 81.27%
Sparse Matrix Shape: (350, 1103) (nnz=2490, dense avoided)
```

### Advantages, Limitations & Applications
- **Advantages**: Removes collinearity, speeds up downstream models, enables 2D/3D visualization.
- **Limitations**: Principal components are linear combinations (less interpretable than raw features); assumes linear correlations.
- **Applications**: Exploratory visualization, image compression, noise filtering, Latent Semantic Analysis (LSA) on text.

---

## 6. Reinforcement Learning – 5×5 Grid World Q-Learning (`ml/reinforcement_learning.py`)

### Working Principle
An agent learns an optimal navigation policy $\pi^*(s)$ in a 5×5 `GridWorldEnv` (`Start=(0,0)`, `Goal=(4,4)`, obstacles `[(1,1), (1,3), (2,1), (3,0), (3,3)]`, actions `Up/Down/Left/Right`):
- **Reward Function**: `+10` at destination, `-5` on obstacle collision, `-1` per step.
- **Q-Learning Bellman Update**:
  $$Q(s, a) \leftarrow Q(s, a) + \alpha \left[ r + \gamma \max_{a'} Q(s', a') - Q(s, a) \right]$$
- **Epsilon-Greedy Policy**: Explores randomly with probability $\varepsilon$ (decaying from `1.0` to `0.05`) and exploits $\arg\max_a Q(s,a)$ with probability $1 - \varepsilon$.
- **Value Function**: $V(s) = \max_a Q(s, a)$.

### Execution & Sample Output
- **Run Standalone**:
  ```powershell
  python -m ml.reinforcement_learning
  ```
- **Run via NUVI**: `run q-learning demo` and `rl applications`
```text
Episodes: 300 | alpha=0.15 | gamma=0.95 | Final epsilon=0.050
Goals Reached: 285/300
Path (8 steps, Goal Reached=True): (0, 0) -> (0, 1) -> (0, 2) -> (1, 2) -> (2, 2) -> (2, 3) -> (2, 4) -> (3, 4) -> (4, 4)
Training Progress: Early Avg Reward = -58.37  -->  Late Avg Reward = 2.00
```

### Reinforcement Learning Applications (`get_rl_applications()`)
1. **Robotics**: Learning motor control, grasping, and obstacle navigation from sensor states and collision/progress rewards.
2. **Gaming**: Mastering strategy games (Chess, Go, Atari) via self-play and long-term score maximization.
3. **Autonomous Vehicles**: Learning lane merging, speed control, and collision-free path planning in dynamic traffic.

---

## 7. Comparative Study (`ml/ml_comparison.py`) & Ethical AI (`ml/ethical_ai.py`)

- **Comparative Study (`python -m ml.ml_comparison` / command `ml comparison`)**: Contrasts **Supervised Learning** (NUVI's Logistic Regression intent classifier), **Unsupervised Learning** (Clustering, Association Rules, PCA), and **Reinforcement Learning** (5×5 Q-Learning Grid World) across definition, data type, learning mechanism, objective, algorithms, and real-world applications.
- **Ethical AI & Future Trends (`python -m ml.ethical_ai` / command `ethical ai`)**: Explains **AI Bias**, **Data Privacy**, **Transparency**, **Responsible AI**, **Explainable AI (XAI)**, **Human Supervision**, **Generative AI**, **Autonomous AI Agents**, and **Future Trends in Machine Learning** (Multimodal AI, Edge/TinyML, Federated Learning, Agentic Safety).
