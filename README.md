# 🔍 Learning-to-Rank System (LightGBM LambdaMART)

A high-performance, resource-efficient search re-ranking engine designed for local environments. 
This system leverages LambdaMART to optimize information retrieval by orchestrating traditional BM25 scoring and modern embedding similarities into a sophisticated ranking model.

## 🚀 Key Enhancements
- Persistent Query Analytics: Integrated a sidebar-based search history with millisecond-accurate timestamps, allowing for instantaneous session-based re-execution of complex queries.
- Diversified Synthetic Corpus: The dataset generation engine has been expanded to cover 7 distinct thematic domains ranging from Machine Learning and Python Programming to Climate Science and World History, ensuring robust model generalization.


## Project Structure

```
ltr_system/
├── data_prep.py      # Multi-topic synthetic data synthesis and stratified splitting
├── features.py       # Feature engineering: BM25, Semantic Embeddings, and Lexical metrics
├── metrics.py        # Evaluation suite: NDCG@K, MAP, Precision@K, and MRR
├── train.py          # LightGBM LambdaMART training and performance benchmarking
├── app.py            # Streamlit-based search interface with integrated query tracking
├── requirements.txt
└── data/             # Managed directory for Parquet datasets and feature caches
└── models/           # Serialization directory for the trained LambdaMART model
```

## Quick Start

### 1. Install dependencies (one-time)

```bash
pip install -r requirements.txt
```

### 2. Train the model

```bash
python train.py
```

This will:
- Synthesizes a multi-dimensional dataset across 7 specialized topics.
- Extracts 13 heterogeneous ranking features to capture lexical and semantic nuances.
- Executes a LightGBM LambdaMART training cycle (optimized for CPU efficiency).
- Exports the production-ready model to models/ltr_lightgbm.pkl.

### 3. Launch the demo

```bash
streamlit run app.py
```

- Navigate to the local host to access the Search Analytics Dashboard.
- Utilize the Sidebar to track historical search performance or explore curated sample queries.

## Feature Engineering Matrix

| Feature | Description |
|---------|-------------|
| `f_bm25` | Raw BM25 score (custom implementation) |
| `f_bm25_log` | Log-normalized BM25 |
| `f_cosine_embed` | Cosine similarity of sentence-transformer embeddings |
| `f_dot_embed` | Dot product of embeddings |
| `f_word_overlap` | Count of shared words between query and doc |
| `f_jaccard` | Jaccard similarity of word sets |
| `f_query_cover` | Fraction of query words found in doc |
| `f_doc_cover` | Fraction of doc words found in query |
| `f_query_len` | Query length in tokens |
| `f_doc_len` | Document length in tokens |
| `f_log_doc_len` | Log of document length |
| `f_len_ratio` | Query length / document length |
| `f_tfidf_cosine` | TF-IDF cosine similarity (sklearn) |

## Roadmap & Future Development
- **Vectorized Retrieval**: Transitioning from BM25-based candidate selection to FAISS-powered Approximate Nearest Neighbor (ANN) search.
- **MS MARCO Integration**: Support for large-scale, real-world benchmark datasets via HuggingFace.
- **Multi-Stage Inference**: Implementation of a Cross-Encoder as a tertiary re-ranking layer for maximum precision.
- **User Signal Simulation**: Modeling Click-Through Rate (CTR) and dwell-time signals to refine ranking objectivity.

## Contribution
- The LTR System is open for collaborative development. To contribute:
1. Fork the repository.
2. Develop features within a dedicated branch (git checkout -b feature/Optimization).
3. Ensure all ranking metrics remain consistent with baseline benchmarks.
4. Submit a Pull Request for peer review


## 📄 License
- Distributed under the MIT License. See LICENSE for further details.
```
Copyright (c) 2026  
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including, without limitation, the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES, OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT, OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
