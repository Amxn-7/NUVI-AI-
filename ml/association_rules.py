"""
=============================================================================
NUVI - Association Rule Learning: Apriori, FP-Growth & Market Basket Analysis
=============================================================================
Academic Context (University ML Syllabus):
1. Association Rule Learning & Market Basket Analysis:
   Discovers interesting co-occurrence relationships ("if X then Y") across
   transactional datasets (e.g., desktop application launch sessions).

2. Key Metrics:
   - Support(A -> B) = P(A U B) = count(A U B) / N
   - Confidence(A -> B) = P(B | A) = Support(A U B) / Support(A)
   - Lift(A -> B) = Confidence(A -> B) / Support(B)
     (Lift > 1: positive association; Lift = 1: independent; Lift < 1: negative)

3. Frequent Itemset Mining Algorithms:
   - Apriori: Breadth-first candidate generation (C_k -> L_k) using the
     downward-closure property (all subsets of a frequent itemset are frequent).
   - FP-Growth: Compresses transactions into an FP-Tree prefix structure and
     mines frequent itemsets via conditional pattern bases without candidate generation.
=============================================================================
"""

from collections import defaultdict
from itertools import combinations
from pathlib import Path
import time
from typing import Any, Dict, FrozenSet, List, Optional, Tuple

import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def get_association_overview() -> str:
    """Returns a concise educational summary of Association Rule Learning."""
    return (
        "ASSOCIATION RULE LEARNING & MARKET BASKET ANALYSIS\n"
        "--------------------------------------------------\n"
        "- Goal: Discover frequent co-occurring items and 'If A -> Then B' rules.\n"
        "- Support(A U B): Fraction of transactions containing both A and B.\n"
        "- Confidence(A -> B): Probability of B given A (Support(A U B) / Support(A)).\n"
        "- Lift(A -> B): Strength over random chance (Confidence(A -> B) / Support(B); > 1 is positive).\n"
        "- Apriori: Level-wise candidate generation + pruning (multiple dataset scans).\n"
        "- FP-Growth: Builds a compact FP-Tree in 2 scans and mines without candidate generation."
    )


def load_app_transactions(dataset_path: Optional[str] = None) -> List[List[str]]:
    """
    Loads desktop application usage transactions from CSV.
    Each row contains a comma-separated list of applications used in a session.
    """
    base_dir = Path(__file__).parent.parent
    path = Path(dataset_path) if dataset_path else (base_dir / "data" / "app_usage_transactions.csv")
    if not path.exists():
        raise FileNotFoundError(f"Transactions dataset not found: {path}")

    df = pd.read_csv(path).dropna(subset=["applications"])
    transactions: List[List[str]] = []
    for raw_items in df["applications"]:
        items = sorted({item.strip() for item in str(raw_items).split(",") if item.strip()})
        if items:
            transactions.append(items)
    return transactions


def _try_mlxtend_mining(
    transactions: List[List[str]],
    min_support: float,
    min_confidence: float,
) -> Optional[Dict[str, Any]]:
    """Uses mlxtend if installed and compatible with the current Python/Pandas stack."""
    try:
        from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth
        from mlxtend.preprocessing import TransactionEncoder
    except Exception:
        return None

    try:
        te = TransactionEncoder()
        encoded = te.fit(transactions).transform(transactions)
        basket_df = pd.DataFrame(encoded, columns=te.columns_)

        t0 = time.perf_counter()
        apriori_df = apriori(basket_df, min_support=min_support, use_colnames=True)
        apriori_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        fpgrowth_df = fpgrowth(basket_df, min_support=min_support, use_colnames=True)
        fpgrowth_ms = (time.perf_counter() - t1) * 1000.0

        rules_df = (
            association_rules(fpgrowth_df, metric="confidence", min_threshold=min_confidence)
            if not fpgrowth_df.empty
            else pd.DataFrame(columns=["antecedents", "consequents", "support", "confidence", "lift"])
        )
        return {
            "backend": "mlxtend",
            "apriori_df": apriori_df,
            "fpgrowth_df": fpgrowth_df,
            "rules_df": rules_df,
            "apriori_ms": apriori_ms,
            "fpgrowth_ms": fpgrowth_ms,
        }
    except Exception:
        return None


def _apriori_pure(transactions: List[List[str]], min_support: float) -> pd.DataFrame:
    """Pure-Python Apriori algorithm using level-wise candidate generation and pruning."""
    n_tx = len(transactions)
    if n_tx == 0:
        return pd.DataFrame(columns=["support", "itemsets"])

    tx_sets = [frozenset(tx) for tx in transactions]
    item_counts: Dict[str, int] = defaultdict(int)
    for tx in tx_sets:
        for item in tx:
            item_counts[item] += 1

    frequent_supports: Dict[FrozenSet[str], float] = {}
    current_lk = [
        frozenset([item])
        for item, cnt in sorted(item_counts.items())
        if (cnt / n_tx) >= min_support
    ]
    for iset in current_lk:
        frequent_supports[iset] = sum(1 for tx in tx_sets if iset.issubset(tx)) / n_tx

    k = 2
    while current_lk:
        lk_set = set(current_lk)
        candidates = set()
        for i in range(len(current_lk)):
            for j in range(i + 1, len(current_lk)):
                union = current_lk[i] | current_lk[j]
                if len(union) == k:
                    # Downward-closure pruning: every (k-1)-subset must be frequent
                    if all(frozenset(sub) in lk_set for sub in combinations(union, k - 1)):
                        candidates.add(union)

        next_lk = []
        for cand in sorted(candidates, key=lambda s: tuple(sorted(s))):
            support = sum(1 for tx in tx_sets if cand.issubset(tx)) / n_tx
            if support >= min_support:
                frequent_supports[cand] = support
                next_lk.append(cand)
        current_lk = next_lk
        k += 1

    rows = [
        {"support": sup, "itemsets": iset}
        for iset, sup in frequent_supports.items()
    ]
    df = pd.DataFrame(rows, columns=["support", "itemsets"])
    if not df.empty:
        df = df.sort_values(by=["support"], ascending=False).reset_index(drop=True)
    return df


class _FPTreeNode:
    """Node in a Frequent Pattern Tree (FP-Tree)."""

    def __init__(self, item: Optional[str], count: int, parent: Optional["_FPTreeNode"]):
        self.item = item
        self.count = count
        self.parent = parent
        self.children: Dict[str, "_FPTreeNode"] = {}
        self.node_link: Optional["_FPTreeNode"] = None


def _build_fp_tree(
    weighted_txs: List[Tuple[List[str], int]],
    min_count: float,
) -> Tuple[_FPTreeNode, Dict[str, Tuple[int, Optional[_FPTreeNode]]]]:
    """Constructs an FP-Tree and header table from weighted transactions."""
    counts: Dict[str, int] = defaultdict(int)
    for items, weight in weighted_txs:
        for item in items:
            counts[item] += weight

    freq_items = {item: cnt for item, cnt in counts.items() if cnt >= min_count}
    root = _FPTreeNode(None, 0, None)
    if not freq_items:
        return root, {}

    header: Dict[str, List[Any]] = {item: [cnt, None] for item, cnt in freq_items.items()}

    for items, weight in weighted_txs:
        ordered = [item for item in items if item in freq_items]
        ordered.sort(key=lambda x: (-freq_items[x], x))
        curr = root
        for item in ordered:
            if item in curr.children:
                curr.children[item].count += weight
            else:
                new_node = _FPTreeNode(item, weight, curr)
                curr.children[item] = new_node
                if header[item][1] is None:
                    header[item][1] = new_node
                else:
                    link = header[item][1]
                    while link.node_link is not None:
                        link = link.node_link
                    link.node_link = new_node
            curr = curr.children[item]

    return root, {k: (v[0], v[1]) for k, v in header.items()}


def _mine_fp_tree(
    header: Dict[str, Tuple[int, Optional[_FPTreeNode]]],
    min_count: float,
    prefix: FrozenSet[str],
    results: Dict[FrozenSet[str], int],
):
    """Recursively mines frequent itemsets from conditional FP-Trees."""
    sorted_items = sorted(header.items(), key=lambda kv: (kv[1][0], kv[0]))
    for item, (support_cnt, head_node) in sorted_items:
        new_pattern = prefix | frozenset([item])
        results[new_pattern] = support_cnt

        # Extract conditional pattern base by walking prefix paths upward
        cond_txs: List[Tuple[List[str], int]] = []
        node = head_node
        while node is not None:
            path = []
            parent = node.parent
            while parent is not None and parent.item is not None:
                path.append(parent.item)
                parent = parent.parent
            if path:
                cond_txs.append((path[::-1], node.count))
            node = node.node_link

        _, cond_header = _build_fp_tree(cond_txs, min_count)
        if cond_header:
            _mine_fp_tree(cond_header, min_count, new_pattern, results)


def _fpgrowth_pure(transactions: List[List[str]], min_support: float) -> pd.DataFrame:
    """Pure-Python FP-Growth algorithm using FP-Tree compression."""
    n_tx = len(transactions)
    if n_tx == 0:
        return pd.DataFrame(columns=["support", "itemsets"])

    min_count = min_support * n_tx - 1e-12
    weighted = [(tx, 1) for tx in transactions]
    _, header = _build_fp_tree(weighted, min_count)

    counts_map: Dict[FrozenSet[str], int] = {}
    if header:
        _mine_fp_tree(header, min_count, frozenset(), counts_map)

    rows = [
        {"support": cnt / n_tx, "itemsets": iset}
        for iset, cnt in counts_map.items()
    ]
    df = pd.DataFrame(rows, columns=["support", "itemsets"])
    if not df.empty:
        df = df.sort_values(by=["support"], ascending=False).reset_index(drop=True)
    return df


def _generate_rules_from_itemsets(
    freq_df: pd.DataFrame,
    min_confidence: float,
) -> pd.DataFrame:
    """Generates association rules (Support, Confidence, Lift) from frequent itemsets."""
    columns = ["antecedents", "consequents", "support", "confidence", "lift"]
    if freq_df.empty:
        return pd.DataFrame(columns=columns)

    support_lookup: Dict[FrozenSet[str], float] = {
        frozenset(row["itemsets"]): float(row["support"])
        for _, row in freq_df.iterrows()
    }

    rules = []
    for itemset, sup_ab in support_lookup.items():
        if len(itemset) < 2:
            continue
        items_list = sorted(itemset)
        for r in range(1, len(items_list)):
            for ant_tuple in combinations(items_list, r):
                ant = frozenset(ant_tuple)
                cons = itemset - ant
                sup_a = support_lookup.get(ant)
                sup_b = support_lookup.get(cons)
                if not sup_a or not sup_b:
                    continue
                conf = sup_ab / sup_a
                if conf + 1e-12 >= min_confidence:
                    lift = conf / sup_b
                    rules.append({
                        "antecedents": ant,
                        "consequents": cons,
                        "support": sup_ab,
                        "confidence": conf,
                        "lift": lift,
                    })

    rules_df = pd.DataFrame(rules, columns=columns)
    if not rules_df.empty:
        rules_df = rules_df.sort_values(by=["confidence", "lift", "support"], ascending=False).reset_index(drop=True)
    return rules_df


def _format_itemset(iset: FrozenSet[str]) -> str:
    return "{" + ", ".join(sorted(iset)) + "}"


def _save_association_plot(
    freq_df: pd.DataFrame,
    rules_df: pd.DataFrame,
    output_path: Path,
) -> str:
    """Saves a 2-panel visualization of frequent itemsets and rule confidence vs lift."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig = Figure(figsize=(11, 4.8), dpi=120)
    FigureCanvasAgg(fig)

    # Panel 1: Top Multi-Item Frequent Itemsets (or top overall)
    ax1 = fig.add_subplot(1, 2, 1)
    multi = freq_df[freq_df["itemsets"].apply(len) >= 2]
    top_freq = (multi if not multi.empty else freq_df).head(8).iloc[::-1]
    if not top_freq.empty:
        labels = [_format_itemset(s) for s in top_freq["itemsets"]]
        ax1.barh(labels, top_freq["support"] * 100, color="#3498db", edgecolor="#2c3e50", alpha=0.88)
        ax1.set_xlabel("Support (%)", fontsize=9)
        ax1.set_title("Top Frequent App Combinations", fontsize=10.5, fontweight="bold")
        ax1.grid(axis="x", linestyle="--", alpha=0.4)
    else:
        ax1.text(0.5, 0.5, "No frequent itemsets", ha="center", va="center")

    # Panel 2: Rules Support vs Confidence colored by Lift
    ax2 = fig.add_subplot(1, 2, 2)
    if not rules_df.empty:
        sc = ax2.scatter(
            rules_df["support"] * 100,
            rules_df["confidence"] * 100,
            c=rules_df["lift"],
            cmap="viridis",
            s=75,
            alpha=0.88,
            edgecolors="#222222",
        )
        fig.colorbar(sc, ax=ax2, label="Lift")
        ax2.set_xlabel("Support (%)", fontsize=9)
        ax2.set_ylabel("Confidence (%)", fontsize=9)
        ax2.set_title("Association Rules (Support vs Confidence)", fontsize=10.5, fontweight="bold")
        ax2.grid(True, linestyle="--", alpha=0.4)
    else:
        ax2.text(0.5, 0.5, "No rules met min_confidence", ha="center", va="center")

    fig.tight_layout()
    fig.savefig(output_path, dpi=120)
    return str(output_path.resolve())


def run_association_rule_analysis(
    dataset_path: Optional[str] = None,
    min_support: float = 0.15,
    min_confidence: float = 0.5,
    output_image: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Executes Frequent Itemset Mining (Apriori & FP-Growth), generates Association Rules
    with Support, Confidence, and Lift, and compares Apriori vs FP-Growth results.
    """
    base_dir = Path(__file__).parent.parent
    transactions = load_app_transactions(dataset_path)

    mlxtend_res = _try_mlxtend_mining(transactions, min_support=min_support, min_confidence=min_confidence)
    if mlxtend_res is not None:
        backend = "mlxtend"
        apriori_df = mlxtend_res["apriori_df"]
        fpgrowth_df = mlxtend_res["fpgrowth_df"]
        rules_df = mlxtend_res["rules_df"]
        apriori_ms = mlxtend_res["apriori_ms"]
        fpgrowth_ms = mlxtend_res["fpgrowth_ms"]
    else:
        backend = "built-in Python (mlxtend not installed)"
        t0 = time.perf_counter()
        apriori_df = _apriori_pure(transactions, min_support=min_support)
        apriori_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        fpgrowth_df = _fpgrowth_pure(transactions, min_support=min_support)
        fpgrowth_ms = (time.perf_counter() - t1) * 1000.0

        rules_df = _generate_rules_from_itemsets(fpgrowth_df, min_confidence=min_confidence)

    apriori_sets = {frozenset(s) for s in apriori_df["itemsets"]} if not apriori_df.empty else set()
    fpgrowth_sets = {frozenset(s) for s in fpgrowth_df["itemsets"]} if not fpgrowth_df.empty else set()
    identical_itemsets = apriori_sets == fpgrowth_sets

    plot_path = Path(output_image) if output_image else (base_dir / "output" / "association_rules.png")
    saved_plot = _save_association_plot(fpgrowth_df, rules_df, plot_path)

    lines = [
        "=== NUVI Association Rule Learning (Market Basket Analysis) ===",
        f"Transactions: {len(transactions)} | min_support={min_support:.2f} | min_confidence={min_confidence:.2f}",
        f"Mining Backend: {backend}",
        "",
        "Apriori vs FP-Growth Comparison:",
        f"  Apriori   -> Frequent Itemsets: {len(apriori_df):>3} | Time: {apriori_ms:.2f} ms",
        f"  FP-Growth -> Frequent Itemsets: {len(fpgrowth_df):>3} | Time: {fpgrowth_ms:.2f} ms",
        f"  Identical Itemsets Discovered : {'Yes' if identical_itemsets else 'No'}",
        "",
        "Top Frequent Itemsets (Multi-App Co-occurrence):",
    ]

    multi_df = fpgrowth_df[fpgrowth_df["itemsets"].apply(len) >= 2]
    display_freq = (multi_df if not multi_df.empty else fpgrowth_df).head(8)
    for _, row in display_freq.iterrows():
        lines.append(f"  {_format_itemset(row['itemsets']):<38} Support: {row['support']:.3f}")

    lines.append("")
    lines.append(f"Top Association Rules (Total: {len(rules_df)}):")
    for _, row in rules_df.head(10).iterrows():
        ant_s = _format_itemset(row["antecedents"])
        cons_s = _format_itemset(row["consequents"])
        lines.append(
            f"  {ant_s} -> {cons_s} | Sup={row['support']:.3f}, Conf={row['confidence']:.3f}, Lift={row['lift']:.3f}"
        )

    lines.append(f"\nVisualization saved to: {saved_plot}")

    return {
        "backend": backend,
        "num_transactions": len(transactions),
        "apriori_itemsets": apriori_df,
        "fpgrowth_itemsets": fpgrowth_df,
        "identical_itemsets": identical_itemsets,
        "apriori_ms": apriori_ms,
        "fpgrowth_ms": fpgrowth_ms,
        "rules": rules_df,
        "plot_path": saved_plot,
        "report": "\n".join(lines),
    }


if __name__ == "__main__":
    print(get_association_overview())
    print()
    res = run_association_rule_analysis()
    print(res["report"])
