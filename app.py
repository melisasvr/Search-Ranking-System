"""
app.py — Streamlit Demo: Learning-to-Rank Search
=================================================
Updates in this version:
  • Query history — every search is saved in the sidebar with timestamp
  • Click any past query to re-run it instantly
  • History is cleared when you close/restart the app (session-based)
  • Sample queries now cover all 7 topics
"""

import time
import numpy as np
import pandas as pd
import streamlit as st
from pathlib import Path
from datetime import datetime

st.set_page_config(page_title="LTR Search Demo", page_icon="🔍",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600&display=swap');
    html, body, [class*="css"] { font-family: 'IBM Plex Sans', sans-serif; }
    h1, h2, h3 { font-family: 'IBM Plex Mono', monospace; }
    .rank-card {
        background: #0f1117; border: 1px solid #1e2130;
        border-left: 3px solid #00d4aa; border-radius: 6px;
        padding: 14px 18px; margin-bottom: 10px;
    }
    .rank-card:hover { border-left-color: #ff6b6b; }
    .rank-badge {
        display: inline-block; background: #00d4aa22; color: #00d4aa;
        font-family: 'IBM Plex Mono', monospace; font-size: 0.75rem;
        padding: 2px 8px; border-radius: 3px; margin-right: 8px;
    }
    .score-pill {
        display: inline-block; background: #ffffff11; border: 1px solid #ffffff22;
        color: #aaa; font-family: 'IBM Plex Mono', monospace; font-size: 0.7rem;
        padding: 1px 7px; border-radius: 10px; margin: 2px;
    }
    .score-pill.highlight { background: #00d4aa22; border-color: #00d4aa55; color: #00d4aa; }
    .ready-badge {
        display: inline-block; background: #00d4aa22; border: 1px solid #00d4aa55;
        color: #00d4aa; font-size: 0.78rem; padding: 3px 10px; border-radius: 20px;
        font-family: 'IBM Plex Mono', monospace;
    }
    .history-item {
        background: #0f1117; border: 1px solid #1e2130; border-radius: 5px;
        padding: 6px 10px; margin-bottom: 5px; cursor: pointer;
        font-size: 0.78rem;
    }
    .history-time {
        color: #555; font-family: 'IBM Plex Mono', monospace;
        font-size: 0.65rem; display: block; margin-bottom: 2px;
    }
    .history-query { color: #ccc; }
    .topic-badge {
        display: inline-block; background: #1e2130; color: #888;
        font-size: 0.65rem; padding: 1px 6px; border-radius: 3px;
        font-family: 'IBM Plex Mono', monospace; margin-left: 6px;
    }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# SESSION STATE — initialize query history once
# ══════════════════════════════════════════════════════════════════════════════
if "query_history" not in st.session_state:
    # Each entry: {"query": str, "time": str, "result_count": int}
    st.session_state.query_history = []

if "query_input" not in st.session_state:
    st.session_state.query_input = ""


def add_to_history(query: str, result_count: int):
    """Add a query to history, avoiding consecutive duplicates."""
    if (st.session_state.query_history and
            st.session_state.query_history[0]["query"] == query):
        return  # Don't re-add the same query twice in a row
    st.session_state.query_history.insert(0, {
        "query":        query,
        "time":         datetime.now().strftime("%H:%M:%S"),
        "result_count": result_count,
    })
    # Keep only the last 20 queries
    st.session_state.query_history = st.session_state.query_history[:20]


# ══════════════════════════════════════════════════════════════════════════════
# CACHED RESOURCES
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner="Loading model…")
def load_model_and_corpus():
    import pickle
    from data_prep import load_or_generate
    model_path = Path("models/ltr_lightgbm.pkl")
    if not model_path.exists():
        return None, None
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    df = load_or_generate()
    corpus_docs = df.drop_duplicates("document")["document"].tolist()
    return model, corpus_docs


@st.cache_resource(show_spinner="⏳ Pre-computing embeddings (one-time ~30s, then instant)…")
def precompute_corpus_embeddings(corpus_docs_tuple: tuple):
    try:
        from sentence_transformers import SentenceTransformer
        embed_model = SentenceTransformer("all-MiniLM-L6-v2")
        embeddings  = embed_model.encode(
            list(corpus_docs_tuple), convert_to_numpy=True,
            show_progress_bar=False, batch_size=64,
        )
        return embed_model, embeddings
    except ImportError:
        return None, np.zeros((len(corpus_docs_tuple), 1), dtype=np.float32)


# ══════════════════════════════════════════════════════════════════════════════
# FAST FEATURE COMPUTATION
# ══════════════════════════════════════════════════════════════════════════════

def fast_features(query, candidates, candidate_indices, corpus_embeddings, embed_model):
    import re, math
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity as sk_cosine

    def tokenize(text):
        return re.sub(r"[^a-z0-9\s]", " ", text.lower()).split()

    if embed_model is not None:
        q_emb = embed_model.encode([query], convert_to_numpy=True)[0]
    else:
        q_emb = np.zeros(corpus_embeddings.shape[1], dtype=np.float32)
    q_norm    = np.linalg.norm(q_emb) + 1e-9
    q_tokens  = tokenize(query)
    q_set     = set(q_tokens)
    rows      = []

    for doc, corp_idx in zip(candidates, candidate_indices):
        d_tokens = tokenize(doc)
        d_set    = set(d_tokens)
        dl       = len(d_tokens)
        overlap  = len(q_set & d_set)
        union    = len(q_set | d_set)
        tf_map   = {}
        for t in d_tokens:
            tf_map[t] = tf_map.get(t, 0) + 1
        d_emb    = corpus_embeddings[corp_idx]
        d_norm   = np.linalg.norm(d_emb) + 1e-9
        rows.append({
            "document":       doc,
            "tf_map":         tf_map,
            "dl":             dl,
            "f_word_overlap": float(overlap),
            "f_jaccard":      overlap / union if union else 0.0,
            "f_query_cover":  overlap / len(q_set) if q_set else 0.0,
            "f_doc_cover":    overlap / len(d_set) if d_set else 0.0,
            "f_query_len":    float(len(q_tokens)),
            "f_doc_len":      float(dl),
            "f_log_doc_len":  math.log1p(dl),
            "f_len_ratio":    len(q_tokens) / max(dl, 1),
            "f_cosine_embed": float(np.dot(q_emb, d_emb) / (q_norm * d_norm)),
            "f_dot_embed":    float(np.dot(q_emb, d_emb)),
        })

    df = pd.DataFrame(rows)
    N, avgdl, k1, b = len(df), df["f_doc_len"].mean() or 1.0, 1.5, 0.75
    doc_freq = {}
    for tf_map in df["tf_map"]:
        for term in tf_map:
            doc_freq[term] = doc_freq.get(term, 0) + 1

    def idf(term):
        dft = doc_freq.get(term, 0)
        return math.log((N - dft + 0.5) / (dft + 0.5) + 1)

    bm25_scores = []
    for _, row in df.iterrows():
        score = 0.0
        for term in q_tokens:
            if term not in row["tf_map"]: continue
            tf = row["tf_map"][term]
            score += idf(term) * tf*(k1+1) / (tf + k1*(1-b+b*row["dl"]/avgdl))
        bm25_scores.append(score)

    df["f_bm25"]     = np.array(bm25_scores, dtype=np.float32)
    df["f_bm25_log"] = np.log1p(df["f_bm25"]).astype(np.float32)

    try:
        vec  = TfidfVectorizer(min_df=1)
        mat  = vec.fit_transform([query] + candidates)
        sims = sk_cosine(mat[0], mat[1:]).flatten()
    except Exception:
        sims = np.zeros(len(candidates))
    df["f_tfidf_cosine"] = sims.astype(np.float32)

    return df.drop(columns=["tf_map", "dl"])


def retrieve_and_rank(query, corpus_docs, corpus_embeddings, embed_model, model, top_k=12):
    from features import BM25
    bm25     = BM25(corpus_docs)
    scores   = np.array([bm25.score(query, i) for i in range(len(corpus_docs))])
    top_idx  = np.argsort(scores)[::-1][:top_k].tolist()
    candidates = [corpus_docs[i] for i in top_idx]
    if not candidates:
        return None

    feat_df = fast_features(query, candidates, top_idx, corpus_embeddings, embed_model)

    FCOLS = ["f_bm25","f_bm25_log","f_cosine_embed","f_dot_embed",
             "f_word_overlap","f_jaccard","f_query_cover","f_doc_cover",
             "f_query_len","f_doc_len","f_log_doc_len","f_len_ratio","f_tfidf_cosine"]
    feat_df["ltr_score"] = model.predict(feat_df[FCOLS].values.astype(np.float32))

    def norm(col):
        mn, mx = feat_df[col].min(), feat_df[col].max()
        if mx == mn: return pd.Series([0.5]*len(feat_df), index=feat_df.index)
        return (feat_df[col] - mn) / (mx - mn)

    feat_df["bm25_norm"]  = norm("f_bm25")
    feat_df["embed_norm"] = norm("f_cosine_embed")
    feat_df["ltr_norm"]   = norm("ltr_score")
    feat_df["rank_bm25"]  = feat_df["f_bm25"].rank(ascending=False).astype(int)
    feat_df["rank_embed"] = feat_df["f_cosine_embed"].rank(ascending=False).astype(int)
    feat_df["rank_ltr"]   = feat_df["ltr_score"].rank(ascending=False).astype(int)
    return feat_df


# ══════════════════════════════════════════════════════════════════════════════
# UI HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def score_bar(value, color="#00d4aa"):
    pct = int(max(0, min(1, value)) * 100)
    return (f'<div style="height:4px;background:#1e2130;border-radius:2px;margin-top:4px">'
            f'<div style="width:{pct}%;height:100%;background:{color};border-radius:2px"></div>'
            f'</div>')

def render_result_card(row, highlight_col):
    doc_short = (row["document"][:160]+"…") if len(row["document"])>160 else row["document"]
    rank = int(row[f"rank_{highlight_col}"])
    st.markdown(f"""<div class="rank-card">
      <div style="margin-bottom:6px">
        <span class="rank-badge">#{rank}</span>
        <span style="color:#ccc;font-size:0.88rem">{doc_short}</span>
      </div>
      <div>
        <span class="score-pill {'highlight' if highlight_col=='ltr' else ''}">LTR {row['ltr_norm']*100:.0f}%</span>
        <span class="score-pill {'highlight' if highlight_col=='bm25' else ''}">BM25 {row['bm25_norm']*100:.0f}%</span>
        <span class="score-pill {'highlight' if highlight_col=='embed' else ''}">Embed {row['embed_norm']*100:.0f}%</span>
      </div>
      {score_bar(row[f"{highlight_col}_norm"])}
    </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# STARTUP
# ══════════════════════════════════════════════════════════════════════════════

model, corpus_docs = load_model_and_corpus()
if model is not None and corpus_docs:
    embed_model, corpus_embeddings = precompute_corpus_embeddings(tuple(corpus_docs))
else:
    embed_model, corpus_embeddings = None, None


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("## ⚙️ Config")
    top_k           = st.slider("Candidates to retrieve (BM25)", 6, 20, 12)
    show_features   = st.checkbox("Show feature table", value=False)
    show_importance = st.checkbox("Show feature importance", value=True)

    # ── Status badge ──────────────────────────────────────────────────────────
    st.markdown("---")
    if corpus_embeddings is not None and corpus_embeddings.shape[1] > 1:
        st.markdown(f'<span class="ready-badge">⚡ {len(corpus_docs)} docs pre-encoded</span>',
                    unsafe_allow_html=True)
        st.caption("Searches are ~50ms")
    else:
        st.warning("sentence-transformers not found")

    # ── Sample queries — one per topic ────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 💡 Sample queries")
    sample_queries = {
        "🤖 ML":      "what is machine learning",
        "🐍 Python":  "python list comprehension tutorial",
        "🌍 Climate": "causes of climate change",
        "🥗 Health":  "benefits of a mediterranean diet",
        "🚀 Space":   "what is a black hole",
        "💰 Finance": "how to start investing with little money",
        "📜 History": "causes of world war one",
    }
    for label, sq in sample_queries.items():
        if st.button(f"{label}  {sq}", use_container_width=True, key=f"sample_{sq}"):
            st.session_state["query_input"] = sq

    # ── Query history ─────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 🕐 Query History")

    if not st.session_state.query_history:
        st.caption("Your searches will appear here.")
    else:
        # Clear history button
        if st.button("🗑️ Clear history", use_container_width=True):
            st.session_state.query_history = []
            st.rerun()

        # Render each history item as a clickable button
        for i, item in enumerate(st.session_state.query_history):
            col_q, col_meta = st.columns([4, 1])
            with col_q:
                if st.button(
                    f"🔍 {item['query']}",
                    key=f"hist_{i}_{item['time']}",
                    use_container_width=True,
                    help=f"Searched at {item['time']} — {item['result_count']} results",
                ):
                    st.session_state["query_input"] = item["query"]
                    st.rerun()
            with col_meta:
                st.markdown(
                    f'<div style="color:#555;font-size:0.65rem;'
                    f'font-family:monospace;padding-top:8px">'
                    f'{item["time"]}</div>',
                    unsafe_allow_html=True,
                )

    st.markdown("---")
    st.markdown("**Model:** LightGBM LambdaMART  \n"
                "**Topics:** 7 (ML, Python, Climate, Health, Space, Finance, History)  \n"
                "**Features:** 13 (BM25, TF-IDF, Embeddings, Lexical)")
    if model is None:
        st.error("⚠️ No trained model.\nRun `python train.py` first.")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN UI
# ══════════════════════════════════════════════════════════════════════════════

st.markdown("# 🔍 LTR Search Demo")
st.markdown("*LightGBM LambdaMART · 7 Topics · BM25 + Embeddings + Lexical Features*")
st.markdown("---")

if model is None:
    st.warning("Train the model first: `python train.py`")
    st.stop()

query = st.text_input(
    "query",
    value=st.session_state.get("query_input", ""),
    placeholder="e.g. how does a black hole form, or how to invest money",
    key="query_input",
    label_visibility="collapsed",
)
col_btn, _ = st.columns([1, 5])
with col_btn:
    st.button("🔍 Search", type="primary", use_container_width=True)

if not query.strip():
    st.info("👆 Enter a query above or pick a topic from the sidebar.")
    st.stop()

# ── Search ─────────────────────────────────────────────────────────────────────
with st.spinner("Ranking…"):
    t0 = time.time()
    result_df = retrieve_and_rank(
        query.strip(), corpus_docs, corpus_embeddings,
        embed_model, model, top_k)
    elapsed_ms = (time.time() - t0) * 1000

if result_df is None or result_df.empty:
    st.error("No results found.")
    st.stop()

# Save to history
add_to_history(query.strip(), len(result_df))

st.caption(f"⚡ Retrieved and ranked {len(result_df)} candidates in {elapsed_ms:.0f}ms")

# ── Three-column ranking ────────────────────────────────────────────────────────
st.markdown("### 📊 Ranking Comparison")
col_bm25, col_embed, col_ltr = st.columns(3)
with col_bm25:
    st.markdown("**📝 BM25**")
    for _, row in result_df.sort_values("rank_bm25").iterrows():
        render_result_card(row, "bm25")
with col_embed:
    st.markdown("**🧠 Embedding Cosine**")
    for _, row in result_df.sort_values("rank_embed").iterrows():
        render_result_card(row, "embed")
with col_ltr:
    st.markdown("**🚀 LTR (LambdaMART)**")
    for _, row in result_df.sort_values("rank_ltr").iterrows():
        render_result_card(row, "ltr")

# ── Feature table ───────────────────────────────────────────────────────────────
if show_features:
    st.markdown("---")
    st.markdown("### 🔬 Feature Scores")
    dcols = ["rank_ltr","document","f_bm25","f_tfidf_cosine","f_cosine_embed",
             "f_word_overlap","f_jaccard","f_query_cover","ltr_score"]
    ddf   = result_df[dcols].sort_values("rank_ltr").copy()
    ddf.columns = ["LTR Rank","Document","BM25","TF-IDF","Embed Cos",
                   "Word Overlap","Jaccard","Query Cover","LTR Score"]
    ddf["Document"] = ddf["Document"].str[:80] + "…"
    st.dataframe(ddf.style.background_gradient(
        subset=["LTR Score","BM25","Embed Cos"], cmap="YlGn"),
        use_container_width=True, height=350)

# ── Feature importance ──────────────────────────────────────────────────────────
if show_importance:
    st.markdown("---")
    st.markdown("### 📈 Feature Importance")
    from features import FEATURE_COLS
    fi = pd.DataFrame({"Feature": FEATURE_COLS,
                       "Importance": model.feature_importances_}
                      ).sort_values("Importance", ascending=True)
    st.bar_chart(fi.set_index("Feature")["Importance"], horizontal=True)

# ── Rank movement ───────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("### 🔄 Rank Movement: BM25 → LTR")
mv = result_df[["document","rank_bm25","rank_ltr"]].copy()
mv["delta"] = mv["rank_bm25"] - mv["rank_ltr"]
for _, row in mv.sort_values("rank_ltr").iterrows():
    delta = int(row["delta"])
    arrow = "▲" if delta > 0 else ("▼" if delta < 0 else "─")
    color = "#00d4aa" if delta > 0 else ("#ff6b6b" if delta < 0 else "#888")
    st.markdown(
        f'<div style="font-size:0.85rem;padding:4px 0">'
        f'<span style="color:#888;font-family:monospace">#{int(row["rank_ltr"]):02d}</span> '
        f'<span style="color:{color};font-weight:600">{arrow} {abs(delta)}</span> '
        f'<span style="color:#aaa">(was #{int(row["rank_bm25"])}) </span>'
        f'<span style="color:#ddd">{row["document"][:70]}…</span></div>',
        unsafe_allow_html=True)

st.markdown("---")
st.caption("Built with LightGBM LambdaMART · sentence-transformers · Streamlit · 7 topic corpus")