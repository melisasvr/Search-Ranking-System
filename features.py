"""
features.py — Feature Engineering for Learning-to-Rank
=======================================================
Computes a rich feature vector for each (query, document) pair:

  Group A — Lexical / BM25
    1.  BM25 score (raw)
    2.  BM25 score (log-normalized)

  Group B — Semantic similarity
    3.  Cosine similarity of sentence-transformer embeddings
    4.  Embedding dot product (unnormalized)

  Group C — Query–document overlap
    5.  Exact word overlap count
    6.  Jaccard similarity of word sets
    7.  Query terms covered (fraction of query words in doc)
    8.  Doc terms covered (fraction of doc words in query)

  Group D — Length / structural
    9.  Query length (tokens)
    10. Document length (tokens)
    11. Log document length
    12. Length ratio (query / doc)

  Group E — TF-IDF cosine
    13. TF-IDF cosine similarity (sklearn)

All features are stored as float32 columns in the DataFrame.
"""

import re
import math
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Tuple, Dict
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity as sk_cosine

warnings.filterwarnings("ignore")

# ── Sentence Transformers (lazy import — skip gracefully if not installed) ─────
try:
    from sentence_transformers import SentenceTransformer
    _ST_AVAILABLE = True
except ImportError:
    _ST_AVAILABLE = False
    print("[features] sentence-transformers not found — embedding features will be 0.")

EMBED_MODEL_NAME = "all-MiniLM-L6-v2"   # ~80 MB, fast on CPU
FEATURE_COLS = [
    "f_bm25",
    "f_bm25_log",
    "f_cosine_embed",
    "f_dot_embed",
    "f_word_overlap",
    "f_jaccard",
    "f_query_cover",
    "f_doc_cover",
    "f_query_len",
    "f_doc_len",
    "f_log_doc_len",
    "f_len_ratio",
    "f_tfidf_cosine",
]


# ══════════════════════════════════════════════════════════════════════════════
# BM25 — from scratch (no heavy dependency)
# ══════════════════════════════════════════════════════════════════════════════

def tokenize(text: str) -> List[str]:
    """Lowercase, strip punctuation, split on whitespace."""
    return re.sub(r"[^a-z0-9\s]", " ", text.lower()).split()


class BM25:
    """
    Lightweight BM25 implementation.
    k1=1.5, b=0.75 are standard defaults that work well in practice.
    """
    def __init__(self, corpus: List[str], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.corpus_tokens = [tokenize(doc) for doc in corpus]
        self.N = len(corpus)
        self.avgdl = np.mean([len(d) for d in self.corpus_tokens]) or 1.0

        # Document frequency for IDF
        self.df: Dict[str, int] = {}
        for tokens in self.corpus_tokens:
            for term in set(tokens):
                self.df[term] = self.df.get(term, 0) + 1

    def idf(self, term: str) -> float:
        """Robertson-Sparck Jones IDF (smoothed)."""
        df = self.df.get(term, 0)
        return math.log((self.N - df + 0.5) / (df + 0.5) + 1)

    def score(self, query: str, doc_idx: int) -> float:
        """BM25 score for query against corpus[doc_idx]."""
        q_tokens = tokenize(query)
        doc_tokens = self.corpus_tokens[doc_idx]
        dl = len(doc_tokens)
        tf_map: Dict[str, int] = {}
        for t in doc_tokens:
            tf_map[t] = tf_map.get(t, 0) + 1

        score = 0.0
        for term in q_tokens:
            if term not in tf_map:
                continue
            tf = tf_map[term]
            idf = self.idf(term)
            numerator = tf * (self.k1 + 1)
            denominator = tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
            score += idf * numerator / denominator
        return score

    def score_query_against_all(self, query: str) -> np.ndarray:
        return np.array([self.score(query, i) for i in range(self.N)])


# ══════════════════════════════════════════════════════════════════════════════
# Embedding helper (sentence-transformers)
# ══════════════════════════════════════════════════════════════════════════════

_embed_model = None  # singleton — load once

def get_embed_model():
    global _embed_model
    if _embed_model is None and _ST_AVAILABLE:
        print(f"[features] Loading embedding model '{EMBED_MODEL_NAME}' …")
        _embed_model = SentenceTransformer(EMBED_MODEL_NAME)
    return _embed_model


def embed_texts(texts: List[str]) -> np.ndarray:
    """Return (N, D) float32 embeddings; zeros if model unavailable."""
    model = get_embed_model()
    if model is None:
        return np.zeros((len(texts), 1), dtype=np.float32)
    return model.encode(texts, convert_to_numpy=True, show_progress_bar=False)


# ══════════════════════════════════════════════════════════════════════════════
# Per-query feature computation
# ══════════════════════════════════════════════════════════════════════════════

def compute_lexical_features(query: str, doc: str) -> Dict[str, float]:
    """Fast lexical signals — no external model required."""
    q_tokens = tokenize(query)
    d_tokens = tokenize(doc)
    q_set = set(q_tokens)
    d_set = set(d_tokens)

    overlap = len(q_set & d_set)
    union = len(q_set | d_set)
    jaccard = overlap / union if union else 0.0
    q_cover = overlap / len(q_set) if q_set else 0.0
    d_cover = overlap / len(d_set) if d_set else 0.0
    q_len = len(q_tokens)
    d_len = len(d_tokens)

    return {
        "f_word_overlap": float(overlap),
        "f_jaccard": jaccard,
        "f_query_cover": q_cover,
        "f_doc_cover": d_cover,
        "f_query_len": float(q_len),
        "f_doc_len": float(d_len),
        "f_log_doc_len": math.log1p(d_len),
        "f_len_ratio": q_len / max(d_len, 1),
    }


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Main entry point. Takes a DataFrame with [query, document] columns
    and adds all FEATURE_COLS as new float32 columns in-place copy.
    """
    df = df.copy()
    print(f"[features] Computing features for {len(df)} rows …")

    # ── 1. Precompute all unique documents and queries ─────────────────────────
    unique_queries = df["query"].unique().tolist()
    docs_list = df["document"].tolist()

    # ── 2. BM25: fit one BM25 index per unique query-group (all docs as corpus) ─
    #    For efficiency, build ONE global BM25 over all documents and look up
    #    per-query. This mirrors how a real retrieval system works.
    bm25 = BM25(docs_list)
    bm25_rows: Dict[int, float] = {}
    for q in unique_queries:
        q_rows = df[df["query"] == q].index.tolist()
        doc_indices = list(range(len(q_rows)))  # relative indices within query group
        # Re-build BM25 for documents in this query group only (correct approach)
        group_docs = df.loc[q_rows, "document"].tolist()
        q_bm25 = BM25(group_docs)
        for local_i, global_i in enumerate(q_rows):
            score = q_bm25.score(q, local_i)
            bm25_rows[global_i] = score

    df["f_bm25"] = pd.Series(bm25_rows, dtype=np.float32)
    df["f_bm25_log"] = np.log1p(df["f_bm25"]).astype(np.float32)

    # ── 3. Embeddings ──────────────────────────────────────────────────────────
    all_texts = unique_queries + docs_list
    if _ST_AVAILABLE:
        print("[features] Encoding all texts with sentence-transformers …")
        all_embeds = embed_texts(all_texts)
        q_embeds = {q: all_embeds[i] for i, q in enumerate(unique_queries)}
        doc_embeds = all_embeds[len(unique_queries):]  # remaining rows = docs

        cosine_sims = []
        dot_prods = []
        for row_idx, (_, row) in enumerate(df.iterrows()):
            qe = q_embeds[row["query"]]          # (D,)
            de = doc_embeds[row_idx]              # (D,)
            qn = np.linalg.norm(qe)
            dn = np.linalg.norm(de)
            cos = float(np.dot(qe, de) / (qn * dn + 1e-9))
            dot = float(np.dot(qe, de))
            cosine_sims.append(cos)
            dot_prods.append(dot)
        df["f_cosine_embed"] = np.array(cosine_sims, dtype=np.float32)
        df["f_dot_embed"] = np.array(dot_prods, dtype=np.float32)
    else:
        df["f_cosine_embed"] = 0.0
        df["f_dot_embed"] = 0.0

    # ── 4. TF-IDF cosine similarity ────────────────────────────────────────────
    print("[features] Computing TF-IDF cosine similarity …")
    tfidf_cosines = []
    for q in unique_queries:
        q_rows = df[df["query"] == q].index.tolist()
        group_docs = df.loc[q_rows, "document"].tolist()
        corpus = [q] + group_docs
        try:
            vec = TfidfVectorizer(min_df=1)
            mat = vec.fit_transform(corpus)
            q_vec = mat[0]
            d_vecs = mat[1:]
            sims = sk_cosine(q_vec, d_vecs).flatten()
        except Exception:
            sims = np.zeros(len(q_rows))
        for i, global_i in enumerate(q_rows):
            tfidf_cosines.append((global_i, float(sims[i])))

    tfidf_series = pd.Series(
        {idx: val for idx, val in tfidf_cosines}, dtype=np.float32
    )
    df["f_tfidf_cosine"] = tfidf_series

    # ── 5. Lexical features ────────────────────────────────────────────────────
    lex_records = []
    for _, row in df.iterrows():
        lex_records.append(compute_lexical_features(row["query"], row["document"]))
    lex_df = pd.DataFrame(lex_records, index=df.index)
    for col in lex_df.columns:
        df[col] = lex_df[col].astype(np.float32)

    # ── 6. Verify all feature columns exist ───────────────────────────────────
    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing feature columns: {missing}")

    print(f"[features] Done. Feature matrix shape: {df[FEATURE_COLS].shape}")
    return df


def get_feature_matrix(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Convenience extractor.
    Returns: X (features), y (relevance), groups (query_id counts for LightGBM).
    """
    X = df[FEATURE_COLS].values.astype(np.float32)
    y = df["relevance"].values.astype(np.int32)
    # LightGBM needs group sizes (how many docs per query), in order
    groups = df.groupby("query_id", sort=False).size().values
    return X, y, groups


if __name__ == "__main__":
    from data_prep import load_or_generate, train_val_split

    df = load_or_generate()
    df = add_features(df)
    print(df[FEATURE_COLS].describe().T[["mean", "std", "min", "max"]])