"""
=============================================================================
NUVI - Rule-Based Application Recommendation System
=============================================================================
Academic Context (University ML Syllabus):
Demonstrates how Association Rules discovered via Market Basket Analysis
(Apriori / FP-Growth) power a transparent, explainable Recommendation System.

Example:
If a user frequently opens "VS Code", NUVI looks up association rules where
"VS Code" appears in the antecedent and recommends co-occurring applications
such as "Chrome" or "Terminal", along with Support, Confidence, and Lift
explanations.
=============================================================================
"""

from typing import Any, Dict, Iterable, List, Optional, Union

from .association_rules import run_association_rule_analysis


def _normalize_apps(active_apps: Union[str, Iterable[str]]) -> List[str]:
    if isinstance(active_apps, str):
        raw_list = [part.strip() for part in active_apps.split(",") if part.strip()]
    else:
        raw_list = [str(part).strip() for part in active_apps if str(part).strip()]
    return raw_list


def recommend_applications(
    active_apps: Union[str, Iterable[str]],
    top_n: int = 3,
    min_support: float = 0.15,
    min_confidence: float = 0.45,
    dataset_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Generates explainable application recommendations from association rules
    based on one or more applications currently used by the user.
    """
    query_apps = _normalize_apps(active_apps)
    if not query_apps:
        return {
            "query_apps": [],
            "recommendations": [],
            "report": "Please provide at least one application name (e.g., 'VS Code' or 'Chrome').",
        }

    mining_result = run_association_rule_analysis(
        dataset_path=dataset_path,
        min_support=min_support,
        min_confidence=min_confidence,
    )
    rules_df = mining_result["rules"]
    freq_df = mining_result["fpgrowth_itemsets"]

    # Build case-insensitive mapping to canonical item names in transaction data
    canonical_map: Dict[str, str] = {}
    if not freq_df.empty:
        for itemset in freq_df["itemsets"]:
            for item in itemset:
                canonical_map[item.lower()] = item

    matched_apps = [canonical_map.get(app.lower(), app) for app in query_apps]
    active_set = set(matched_apps)
    active_lower = {a.lower() for a in active_set}

    # Score candidate apps from matching association rules
    best_by_app: Dict[str, Dict[str, Any]] = {}
    if not rules_df.empty:
        for _, row in rules_df.iterrows():
            antecedents = set(row["antecedents"])
            consequents = set(row["consequents"])
            # Rule applies when all antecedent items are active
            if antecedents.issubset(active_set):
                for target_app in consequents:
                    if target_app.lower() in active_lower:
                        continue
                    score = (float(row["confidence"]), float(row["lift"]), float(row["support"]))
                    existing = best_by_app.get(target_app)
                    if existing is None or score > existing["_score"]:
                        ant_label = ", ".join(sorted(antecedents))
                        best_by_app[target_app] = {
                            "app": target_app,
                            "based_on": sorted(antecedents),
                            "support": float(row["support"]),
                            "confidence": float(row["confidence"]),
                            "lift": float(row["lift"]),
                            "reason": (
                                f"Users who open [{ant_label}] also open '{target_app}' in "
                                f"{row['confidence'] * 100:.1f}% of sessions "
                                f"(Confidence={row['confidence']:.2f}, Lift={row['lift']:.2f}, Support={row['support']:.2f})."
                            ),
                            "_score": score,
                        }

    ranked = sorted(best_by_app.values(), key=lambda x: x["_score"], reverse=True)[:top_n]
    for item in ranked:
        item.pop("_score", None)

    used_fallback = False
    if not ranked and not freq_df.empty:
        # Graceful fallback to most frequently used individual apps
        used_fallback = True
        single_items = freq_df[freq_df["itemsets"].apply(len) == 1]
        for _, row in single_items.iterrows():
            candidate = next(iter(row["itemsets"]))
            if candidate.lower() in active_lower:
                continue
            ranked.append({
                "app": candidate,
                "based_on": [],
                "support": float(row["support"]),
                "confidence": None,
                "lift": None,
                "reason": (
                    f"No direct rule matched {', '.join(matched_apps)}; '{candidate}' is recommended "
                    f"as a globally popular application (Support={row['support']:.2f})."
                ),
            })
            if len(ranked) >= top_n:
                break

    lines = [
        "=== NUVI Application Recommendation System ===",
        f"Active / Frequent App(s): {', '.join(matched_apps)}",
        "",
    ]
    if ranked:
        lines.append("Recommended Applications:")
        for idx, rec in enumerate(ranked, start=1):
            lines.append(f"  {idx}. {rec['app']}")
            lines.append(f"     Why: {rec['reason']}")
    else:
        lines.append("No matching recommendations found in the current transaction dataset.")

    return {
        "query_apps": matched_apps,
        "recommendations": ranked,
        "used_fallback": used_fallback,
        "report": "\n".join(lines),
    }


if __name__ == "__main__":
    print(recommend_applications("VS Code")["report"])
    print()
    print(recommend_applications(["Chrome", "Word"])["report"])
