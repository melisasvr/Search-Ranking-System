"""
train.py — LightGBM LambdaMART Training
========================================
Trains a Learning-to-Rank model using LightGBM's LambdaMART objective.

LambdaMART is a pairwise-listwise method that:
  • Considers all pairwise document swaps for each query
  • Weights gradients by the NDCG gain of swapping two documents
  • Iteratively fits regression trees to these weighted pseudo-residuals

This gives it a direct link to NDCG optimization — unlike pointwise methods
(MSE on labels) or simple pairwise (RankSVM), it's aware of the full rank list.
"""

import pickle
import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from pathlib import Path
from typing import Tuple, Dict, Any

from data_prep import load_or_generate, train_val_split
from features import add_features, get_feature_matrix, FEATURE_COLS
from metrics import evaluate, compare_rankers, print_metrics

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────────
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)
MODEL_PATH = MODEL_DIR / "ltr_lightgbm.pkl"
DATA_WITH_FEATURES_PATH = Path("data") / "ltr_features.parquet"

# ── Hyperparameters ────────────────────────────────────────────────────────────
# These defaults are well-tuned for small datasets on CPU.
# Increase n_estimators / num_leaves if you have more data.
LGB_PARAMS: Dict[str, Any] = {
    "objective": "lambdarank",     # ← KEY: LambdaMART objective
    "metric": "ndcg",              # evaluation metric during training
    "ndcg_eval_at": [5, 10],       # report NDCG at these cutoffs
    "lambdarank_truncation_level": 10,  # consider top-10 for lambda weights
    "n_estimators": 200,           # number of boosting rounds
    "num_leaves": 31,              # controls model complexity (keep ≤64 for small data)
    "learning_rate": 0.05,
    "min_child_samples": 2,        # allow small leaf nodes for tiny dataset
    "subsample": 0.8,              # row subsampling per tree
    "colsample_bytree": 0.8,       # feature subsampling per tree
    "reg_alpha": 0.1,              # L1 regularization
    "reg_lambda": 0.1,             # L2 regularization
    "n_jobs": -1,                  # use all CPU cores
    "verbose": -1,                 # suppress LightGBM output (we log manually)
    "random_state": 42,
}


# ══════════════════════════════════════════════════════════════════════════════
# Build LightGBM Dataset
# ══════════════════════════════════════════════════════════════════════════════

def build_lgb_dataset(
    df: pd.DataFrame,
    feature_cols=FEATURE_COLS,
) -> lgb.Dataset:
    """
    Wrap a DataFrame into a LightGBM Dataset with group information.
    The 'group' parameter tells LightGBM which rows belong to the same query.
    """
    X, y, groups = get_feature_matrix(df)
    dataset = lgb.Dataset(
        data=X,
        label=y,
        group=groups,           # CRITICAL — must be provided for ranking
        feature_name=feature_cols,
        free_raw_data=False,
    )
    return dataset


# ══════════════════════════════════════════════════════════════════════════════
# Training
# ══════════════════════════════════════════════════════════════════════════════

def train(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    params: Dict[str, Any] = LGB_PARAMS,
) -> lgb.LGBMRanker:
    """
    Train a LambdaMART model and return the fitted LGBMRanker.
    Early stopping is used to prevent overfitting.
    """
    print("\n[train] Building LightGBM datasets …")
    X_train, y_train, g_train = get_feature_matrix(train_df)
    X_val, y_val, g_val = get_feature_matrix(val_df)

    # LGBMRanker is the sklearn-compatible wrapper around LightGBM's LambdaMART
    model = lgb.LGBMRanker(
        **{k: v for k, v in params.items() if k != "metric"},
    )

    print(f"[train] Training with {len(train_df)} samples, "
          f"{X_train.shape[1]} features, {len(g_train)} queries …")

    model.fit(
        X_train, y_train,
        group=g_train,
        eval_set=[(X_val, y_val)],
        eval_group=[g_val],
        eval_metric="ndcg",
        eval_at=[5, 10],
        callbacks=[
            lgb.early_stopping(stopping_rounds=20, verbose=False),
            lgb.log_evaluation(period=50),
        ],
    )

    print(f"[train] Best iteration: {model.best_iteration_}")
    return model


# ══════════════════════════════════════════════════════════════════════════════
# Persistence
# ══════════════════════════════════════════════════════════════════════════════

def save_model(model: lgb.LGBMRanker, path: Path = MODEL_PATH):
    with open(path, "wb") as f:
        pickle.dump(model, f)
    print(f"[train] Model saved to {path}")


def load_model(path: Path = MODEL_PATH) -> lgb.LGBMRanker:
    with open(path, "rb") as f:
        model = pickle.load(f)
    print(f"[train] Model loaded from {path}")
    return model


# ══════════════════════════════════════════════════════════════════════════════
# Full evaluation comparison: BM25 vs TF-IDF vs Embedding vs LTR
# ══════════════════════════════════════════════════════════════════════════════

def run_evaluation(
    model: lgb.LGBMRanker,
    val_df: pd.DataFrame,
) -> pd.DataFrame:
    """Score the val set and compare all rankers."""
    X_val, _, _ = get_feature_matrix(val_df)
    val_df = val_df.copy()
    val_df["ltr_score"] = model.predict(X_val)

    ranker_cols = {
        "BM25":      "f_bm25",
        "TF-IDF":    "f_tfidf_cosine",
        "Embedding": "f_cosine_embed",
        "LTR (LambdaMART)": "ltr_score",
    }

    comparison = compare_rankers(val_df, ranker_cols)
    print("\n[eval] ── Ranker Comparison on Validation Set ──")
    print(comparison.round(4).to_string())

    ltr_metrics = evaluate(val_df, score_col="ltr_score")
    print_metrics(ltr_metrics, title="LTR (LambdaMART) — Full Metrics")
    return comparison


def feature_importance(model: lgb.LGBMRanker) -> pd.DataFrame:
    """Return a sorted feature importance DataFrame."""
    fi = pd.DataFrame({
        "feature": FEATURE_COLS,
        "importance_gain": model.feature_importances_,
    }).sort_values("importance_gain", ascending=False)
    print("\n[train] Feature Importances (gain):")
    print(fi.to_string(index=False))
    return fi


# ══════════════════════════════════════════════════════════════════════════════
# Inference helper (used by Streamlit demo)
# ══════════════════════════════════════════════════════════════════════════════

def rank_candidates(
    model: lgb.LGBMRanker,
    query: str,
    documents: list,
) -> pd.DataFrame:
    """
    Given a query + list of candidate strings, return them ranked by LTR score.
    Returns a DataFrame with columns: document, bm25, tfidf, embed_cos, ltr_score, rank.
    """
    import re, math
    from features import add_features, FEATURE_COLS

    # Build a mini DataFrame for this query
    mini_df = pd.DataFrame({
        "query_id": [0] * len(documents),
        "query": [query] * len(documents),
        "doc_id": list(range(len(documents))),
        "document": documents,
        "relevance": [0] * len(documents),  # unknown — just for feature API
        "topic": ["unknown"] * len(documents),
    })

    mini_df = add_features(mini_df)
    X = mini_df[FEATURE_COLS].values.astype(np.float32)
    scores = model.predict(X)
    mini_df["ltr_score"] = scores
    mini_df = mini_df.sort_values("ltr_score", ascending=False).reset_index(drop=True)
    mini_df["rank"] = range(1, len(mini_df) + 1)

    return mini_df[["rank", "document", "f_bm25", "f_tfidf_cosine",
                     "f_cosine_embed", "ltr_score"]]


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    # 1. Load data
    print("═" * 55)
    print("  Learning-to-Rank — Training Pipeline")
    print("═" * 55)

    df = load_or_generate()
    train_df, val_df = train_val_split(df)

    # 2. Feature engineering
    print("\n[pipeline] Computing features for train split …")
    train_df = add_features(train_df)
    print("[pipeline] Computing features for val split …")
    val_df = add_features(val_df)

    # Cache features to disk so Streamlit doesn't recompute
    full_featured = pd.concat([train_df, val_df], ignore_index=True)
    full_featured.to_parquet(DATA_WITH_FEATURES_PATH, index=False)
    print(f"[pipeline] Features cached to {DATA_WITH_FEATURES_PATH}")

    # 3. Train
    model = train(train_df, val_df)

    # 4. Save
    save_model(model)

    # 5. Evaluate
    comparison = run_evaluation(model, val_df)

    # 6. Feature importance
    fi = feature_importance(model)

    print("\n✓ Training complete. Run `streamlit run app.py` to launch the demo.")