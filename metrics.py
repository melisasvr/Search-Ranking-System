"""
metrics.py — Ranking Evaluation Metrics
========================================
Implements standard IR metrics from scratch (no external ranking lib needed):

  • NDCG@K  — Normalized Discounted Cumulative Gain
  • MAP      — Mean Average Precision
  • Precision@K
  • MRR      — Mean Reciprocal Rank (bonus)

Each function takes per-query arrays and returns the mean over all queries.
"""

import numpy as np
import pandas as pd
from typing import List, Dict


# ══════════════════════════════════════════════════════════════════════════════
# Core metric functions (single query)
# ══════════════════════════════════════════════════════════════════════════════

def dcg_at_k(relevances: np.ndarray, k: int) -> float:
    """
    Discounted Cumulative Gain at K.
    relevances: array of relevance grades in predicted ranked order (best first).
    Uses log2(rank+1) discounting as per standard definition.
    """
    relevances = np.asarray(relevances, dtype=float)[:k]
    if len(relevances) == 0:
        return 0.0
    ranks = np.arange(1, len(relevances) + 1)
    return float(np.sum(relevances / np.log2(ranks + 1)))


def ndcg_at_k(relevances_pred: np.ndarray, k: int) -> float:
    """
    NDCG@K for a single query.
    relevances_pred: relevances in the MODEL's ranked order.
    Ideal DCG = DCG of perfectly sorted (descending) relevances.
    """
    ideal = np.sort(relevances_pred)[::-1]
    idcg = dcg_at_k(ideal, k)
    if idcg == 0:
        return 0.0  # avoid div/0 when all labels are 0
    return dcg_at_k(relevances_pred, k) / idcg


def average_precision(relevances_pred: np.ndarray, threshold: float = 1.0) -> float:
    """
    Average Precision for a single query (binary relevance at threshold).
    Grades >= threshold are treated as relevant.
    """
    hits = 0
    sum_prec = 0.0
    for i, r in enumerate(relevances_pred):
        if r >= threshold:
            hits += 1
            sum_prec += hits / (i + 1)
    if hits == 0:
        return 0.0
    return sum_prec / hits


def precision_at_k(relevances_pred: np.ndarray, k: int, threshold: float = 1.0) -> float:
    """Fraction of top-K results that are relevant (grade >= threshold)."""
    top_k = np.asarray(relevances_pred, dtype=float)[:k]
    return float(np.mean(top_k >= threshold))


def reciprocal_rank(relevances_pred: np.ndarray, threshold: float = 1.0) -> float:
    """1 / rank of the first relevant result (0 if none found)."""
    for i, r in enumerate(relevances_pred):
        if r >= threshold:
            return 1.0 / (i + 1)
    return 0.0


# ══════════════════════════════════════════════════════════════════════════════
# Batch evaluation over a full DataFrame
# ══════════════════════════════════════════════════════════════════════════════

def evaluate(
    df: pd.DataFrame,
    score_col: str = "score",
    label_col: str = "relevance",
    query_col: str = "query_id",
    k_values: List[int] = [5, 10],
) -> Dict[str, float]:
    """
    Compute all metrics over a ranked DataFrame.

    df must have:
        - score_col  : predicted ranking score (higher = better)
        - label_col  : ground-truth relevance (0, 1, 2, 3 …)
        - query_col  : query group identifier

    Returns a dict with per-metric mean values.
    """
    results: Dict[str, List[float]] = {
        **{f"NDCG@{k}": [] for k in k_values},
        **{f"P@{k}": [] for k in k_values},
        "MAP": [],
        "MRR": [],
    }

    for qid, group in df.groupby(query_col):
        # Sort by predicted score (descending = rank 1 first)
        ranked = group.sort_values(score_col, ascending=False)
        rel = ranked[label_col].values

        for k in k_values:
            results[f"NDCG@{k}"].append(ndcg_at_k(rel, k))
            results[f"P@{k}"].append(precision_at_k(rel, k))

        results["MAP"].append(average_precision(rel))
        results["MRR"].append(reciprocal_rank(rel))

    return {metric: float(np.mean(vals)) for metric, vals in results.items()}


def compare_rankers(
    df: pd.DataFrame,
    ranker_cols: Dict[str, str],   # {"BM25": "f_bm25", "LTR": "ltr_score", ...}
    label_col: str = "relevance",
    query_col: str = "query_id",
    k_values: List[int] = [5, 10],
) -> pd.DataFrame:
    """
    Compare multiple rankers side by side.
    Returns a DataFrame with metrics as rows and rankers as columns.
    """
    all_metrics = {}
    for name, score_col in ranker_cols.items():
        all_metrics[name] = evaluate(df, score_col, label_col, query_col, k_values)

    return pd.DataFrame(all_metrics).T


def print_metrics(metrics: Dict[str, float], title: str = "Evaluation"):
    """Pretty-print a metrics dict."""
    width = 50
    print(f"\n{'─' * width}")
    print(f"  {title}")
    print(f"{'─' * width}")
    for k, v in sorted(metrics.items()):
        bar_len = int(v * 20)
        bar = "█" * bar_len + "░" * (20 - bar_len)
        print(f"  {k:<12} {v:.4f}  [{bar}]")
    print(f"{'─' * width}")


# ══════════════════════════════════════════════════════════════════════════════
# Quick sanity tests
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    # Perfect ranking → NDCG = 1.0
    perfect = np.array([3, 2, 1, 0])
    print(f"Perfect NDCG@4 : {ndcg_at_k(perfect, 4):.4f}  (expected 1.0)")

    # Worst ranking → NDCG < 1.0
    worst = np.array([0, 1, 2, 3])
    print(f"Worst   NDCG@4 : {ndcg_at_k(worst, 4):.4f}  (expected < 1.0)")

    # Binary AP
    binary_good = np.array([1, 1, 0, 1, 0])
    print(f"AP (good)      : {average_precision(binary_good):.4f}")
    binary_bad  = np.array([0, 0, 0, 1, 1])
    print(f"AP (bad)       : {average_precision(binary_bad):.4f}")

    # Build a toy DataFrame and evaluate
    toy_df = pd.DataFrame(
        {
            "query_id": [0, 0, 0, 0, 1, 1, 1, 1],
            "relevance": [3, 2, 1, 0, 2, 0, 1, 3],
            "bm25_score": [10, 5, 8, 3, 2, 9, 6, 1],  # intentionally bad
            "ltr_score":  [10, 8, 5, 1, 9, 1, 6, 7],  # better
        }
    )
    comparison = compare_rankers(
        toy_df,
        ranker_cols={"BM25": "bm25_score", "LTR": "ltr_score"},
    )
    print("\nRanker Comparison:")
    print(comparison.to_string())