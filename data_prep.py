"""
data_prep.py — Data Preparation for Learning-to-Rank
=====================================================
Generates a synthetic query-document dataset with relevance labels.
Expanded from 3 topics to 7 topics for a richer, more realistic corpus.

Topics:
  1. machine learning
  2. python programming
  3. climate change
  4. human health & nutrition     ← NEW
  5. space & astronomy            ← NEW
  6. personal finance             ← NEW
  7. world history                ← NEW

Dataset format:
    query_id | query | doc_id | document | relevance (0/1/2/3)
"""

import random
import pandas as pd
import numpy as np
from pathlib import Path

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

DATA_DIR   = Path("data")
DATA_DIR.mkdir(exist_ok=True)
OUTPUT_PATH = DATA_DIR / "ltr_dataset.parquet"

# ══════════════════════════════════════════════════════════════════════════════
# CORPUS — 7 topics, each with 5 queries + 8 relevant docs + 4 irrelevant docs
# ══════════════════════════════════════════════════════════════════════════════
TOPICS = {
    # ── 1. Machine Learning ───────────────────────────────────────────────────
    "machine learning": {
        "queries": [
            "what is machine learning",
            "supervised learning algorithms",
            "how does gradient descent work",
            "overfitting in machine learning",
            "best ml frameworks python",
        ],
        "relevant_docs": [
            "Machine learning is a branch of AI that enables systems to learn from data without explicit programming.",
            "Supervised learning uses labeled training data. Common algorithms include decision trees, SVMs, and neural nets.",
            "Gradient descent minimizes a loss function by iteratively moving in the direction of steepest descent.",
            "Overfitting occurs when a model learns noise in training data, harming generalization to unseen data.",
            "Popular ML frameworks include scikit-learn for classical ML and PyTorch or TensorFlow for deep learning.",
            "Cross-validation is a technique to assess how well a model generalizes to an independent dataset.",
            "Regularization techniques like L1 and L2 penalize model complexity to reduce overfitting.",
            "Feature engineering transforms raw data into informative representations for machine learning models.",
        ],
        "irrelevant_docs": [
            "The stock market saw significant gains this quarter driven by tech and energy sectors.",
            "A new recipe for sourdough bread requires flour, water, salt, and a starter culture.",
            "The city council approved new zoning regulations for residential developments near the waterfront.",
            "Scientists discovered a new species of deep-sea fish in the Pacific Ocean trench.",
        ],
    },

    # ── 2. Python Programming ─────────────────────────────────────────────────
    "python programming": {
        "queries": [
            "python list comprehension tutorial",
            "how to use decorators in python",
            "python async await explained",
            "best python libraries for data science",
            "python type hints guide",
        ],
        "relevant_docs": [
            "List comprehensions provide a concise way to create lists: [x*2 for x in range(10) if x > 3].",
            "Decorators are functions that modify other functions, commonly used for logging, auth, and caching.",
            "Async/await in Python enables non-blocking I/O. Use asyncio.run() to launch coroutines.",
            "Key data science libraries: NumPy for arrays, Pandas for DataFrames, Matplotlib for plotting.",
            "Type hints improve code readability: def greet(name: str) -> str: return f'Hello, {name}'.",
            "Python generators use yield to produce values lazily, saving memory for large sequences.",
            "Context managers (with statements) ensure resources like files are properly opened and closed.",
            "f-strings (formatted string literals) offer the most readable string interpolation in Python 3.6+.",
        ],
        "irrelevant_docs": [
            "The annual marathon saw record participation with over 40,000 runners crossing the finish line.",
            "Classic Italian pasta dishes include carbonara, cacio e pepe, and amatriciana.",
            "The new museum exhibit showcases artifacts from ancient Egyptian civilization.",
            "Gardening tips for spring: prune roses, plant tomatoes after the last frost, fertilize lawns.",
        ],
    },

    # ── 3. Climate Change ─────────────────────────────────────────────────────
    "climate change": {
        "queries": [
            "causes of climate change",
            "global warming effects on oceans",
            "renewable energy solutions",
            "carbon footprint reduction tips",
            "climate change policy agreements",
        ],
        "relevant_docs": [
            "Climate change is primarily driven by greenhouse gas emissions from burning fossil fuels and deforestation.",
            "Ocean warming causes coral bleaching, sea level rise, and disrupts marine ecosystems globally.",
            "Renewable energy sources like solar, wind, and hydroelectric power reduce dependence on fossil fuels.",
            "Reducing carbon footprint: fly less, eat less meat, use public transit, improve home insulation.",
            "The Paris Agreement commits nations to limit warming to 1.5°C above pre-industrial levels.",
            "Methane from livestock and landfills is a potent greenhouse gas, contributing to warming.",
            "Carbon capture technologies aim to remove CO2 directly from the atmosphere or at emission sources.",
            "Arctic sea ice loss accelerates warming through the albedo feedback loop as dark ocean absorbs more heat.",
        ],
        "irrelevant_docs": [
            "The championship game ended in overtime with a dramatic last-second field goal.",
            "How to bake the perfect chocolate chip cookies: use brown butter and chill the dough overnight.",
            "The latest smartphone model features an improved camera system and longer battery life.",
            "Interior design trends this year include earthy tones, natural materials, and curved furniture.",
        ],
    },

    # ── 4. Human Health & Nutrition ───────────────────────────────────────────
    "health and nutrition": {
        "queries": [
            "benefits of a mediterranean diet",
            "how much sleep do adults need",
            "best foods for heart health",
            "how to boost immune system naturally",
            "effects of sugar on the body",
        ],
        "relevant_docs": [
            "The Mediterranean diet, rich in olive oil, fish, and vegetables, is linked to lower heart disease risk.",
            "Adults need 7 to 9 hours of sleep per night for optimal cognitive function and physical health.",
            "Heart-healthy foods include salmon, oats, berries, leafy greens, and nuts rich in omega-3 fatty acids.",
            "Immune system boosters include vitamin C, zinc, regular exercise, adequate sleep, and stress reduction.",
            "Excess sugar consumption leads to weight gain, insulin resistance, inflammation, and increased diabetes risk.",
            "Fiber-rich diets from whole grains, legumes, and fruits support gut health and reduce cholesterol levels.",
            "Staying hydrated with 8 glasses of water daily supports metabolism, skin health, and kidney function.",
            "Antioxidants found in colorful fruits and vegetables protect cells from damage caused by free radicals.",
        ],
        "irrelevant_docs": [
            "The latest electric car models feature longer range batteries and faster charging capabilities.",
            "Quantum computing uses qubits to perform calculations exponentially faster than classical computers.",
            "The new art exhibition features sculptures and paintings from contemporary artists worldwide.",
            "Stock market index funds offer diversified investment with low fees compared to actively managed funds.",
        ],
    },

    # ── 5. Space & Astronomy ──────────────────────────────────────────────────
    "space and astronomy": {
        "queries": [
            "how far is the moon from earth",
            "what is a black hole",
            "how are stars formed",
            "is there life on mars",
            "what causes solar eclipses",
        ],
        "relevant_docs": [
            "The Moon is approximately 384,400 kilometers from Earth on average, varying due to its elliptical orbit.",
            "A black hole is a region of spacetime where gravity is so strong that nothing, not even light, can escape.",
            "Stars form inside giant molecular clouds when gravity pulls gas and dust together until nuclear fusion ignites.",
            "Mars has shown signs of ancient water and organic molecules, but no confirmed evidence of current life exists.",
            "A solar eclipse occurs when the Moon passes between Earth and the Sun, blocking sunlight from reaching Earth.",
            "The James Webb Space Telescope can observe galaxies formed just 300 million years after the Big Bang.",
            "Neutron stars are incredibly dense remnants of supernova explosions, packing a sun's mass into a small sphere.",
            "The Milky Way galaxy contains over 200 billion stars and is approximately 100,000 light-years in diameter.",
        ],
        "irrelevant_docs": [
            "The best hiking trails offer stunning views, challenging terrain, and opportunities for wildlife spotting.",
            "Learning a second language improves cognitive flexibility, memory, and job prospects in global markets.",
            "The housing market in major cities has seen rising prices due to limited inventory and high demand.",
            "Popular streaming services compete for subscribers by investing heavily in original content production.",
        ],
    },

    # ── 6. Personal Finance ───────────────────────────────────────────────────
    "personal finance": {
        "queries": [
            "how to start investing with little money",
            "what is compound interest",
            "how to build an emergency fund",
            "difference between stocks and bonds",
            "how to pay off debt faster",
        ],
        "relevant_docs": [
            "Start investing with small amounts using index funds or ETFs, which offer diversification at low cost.",
            "Compound interest is earning interest on both your principal and previously earned interest over time.",
            "An emergency fund should cover 3 to 6 months of expenses, kept in a high-yield savings account.",
            "Stocks represent ownership in a company with higher risk and reward; bonds are loans to companies or governments.",
            "Pay off debt faster using the avalanche method: prioritize highest interest debt to minimize total interest paid.",
            "A budget following the 50/30/20 rule allocates income to needs, wants, and savings or debt repayment.",
            "Tax-advantaged accounts like 401k and IRA reduce taxable income while growing retirement savings.",
            "Dollar-cost averaging means investing fixed amounts regularly, reducing the impact of market volatility.",
        ],
        "irrelevant_docs": [
            "Ancient Roman architecture featured arches, domes, and concrete construction that influenced modern design.",
            "The migration patterns of monarch butterflies span thousands of miles across North America each year.",
            "New advances in CRISPR gene editing allow precise modifications to DNA sequences in living organisms.",
            "The film festival attracted thousands of visitors and showcased independent cinema from 40 countries.",
        ],
    },

    # ── 7. World History ──────────────────────────────────────────────────────
    "world history": {
        "queries": [
            "causes of world war one",
            "what was the silk road",
            "fall of the roman empire reasons",
            "industrial revolution impact on society",
            "what was the cold war about",
        ],
        "relevant_docs": [
            "World War One was triggered by the assassination of Archduke Franz Ferdinand and fueled by alliance systems and nationalism.",
            "The Silk Road was an ancient trade network connecting China to Europe, facilitating exchange of goods and ideas.",
            "The Roman Empire fell due to military overextension, economic troubles, political instability, and barbarian invasions.",
            "The Industrial Revolution transformed society through urbanization, factory labor, new technologies, and rising inequality.",
            "The Cold War was a geopolitical tension between the USA and USSR involving nuclear arms races and proxy conflicts.",
            "The Black Death pandemic of the 14th century killed one-third of Europe's population, reshaping medieval society.",
            "The French Revolution overthrew the monarchy, established democratic principles, and sparked nationalism across Europe.",
            "Colonialism by European powers from the 15th to 20th centuries reshaped economies, cultures, and borders worldwide.",
        ],
        "irrelevant_docs": [
            "The best smartphone apps for productivity include note-taking, calendar, and task management tools.",
            "Professional athletes follow strict training regimens combining strength, cardio, and sport-specific drills.",
            "The new restaurant downtown offers a fusion menu blending Asian and Latin American culinary traditions.",
            "Advances in battery technology are making electric vehicles more affordable and practical for everyday use.",
        ],
    },
}


# ══════════════════════════════════════════════════════════════════════════════
# Dataset generation
# ══════════════════════════════════════════════════════════════════════════════

def assign_relevance(query: str, doc: str, topic_data: dict) -> int:
    """Assign relevance grade 0–3 based on topic membership and word overlap."""
    query_words = set(query.lower().split())
    doc_words   = set(doc.lower().split())
    overlap     = len(query_words & doc_words)
    is_relevant = doc in topic_data["relevant_docs"]

    if is_relevant and overlap >= 3: return 3
    if is_relevant and overlap >= 1: return 2
    if is_relevant:                  return 1
    return 0


def generate_synthetic_dataset(
    n_irrelevant_per_query: int = 6,
    n_relevant_per_query:   int = 8,
) -> pd.DataFrame:
    rows = []
    query_id = 0
    doc_id   = 0

    for topic_name, topic_data in TOPICS.items():
        for query in topic_data["queries"]:
            # All relevant docs from this topic
            rel_docs = topic_data["relevant_docs"][:]
            random.shuffle(rel_docs)
            chosen_rel = rel_docs[:n_relevant_per_query]

            # Irrelevant docs sampled from OTHER topics
            irrel_docs = []
            for other_topic, other_data in TOPICS.items():
                if other_topic != topic_name:
                    irrel_docs.extend(other_data["irrelevant_docs"])
            random.shuffle(irrel_docs)
            chosen_irrel = irrel_docs[:n_irrelevant_per_query]

            for doc in chosen_rel + chosen_irrel:
                rows.append({
                    "query_id":  query_id,
                    "query":     query,
                    "doc_id":    doc_id,
                    "document":  doc,
                    "relevance": assign_relevance(query, doc, topic_data),
                    "topic":     topic_name,
                })
                doc_id += 1

            query_id += 1

    df = pd.DataFrame(rows)
    print(f"[data_prep] Generated {len(df)} query-doc pairs")
    print(f"[data_prep] Queries : {df['query_id'].nunique()} across {len(TOPICS)} topics")
    print(f"[data_prep] Topics  : {', '.join(TOPICS.keys())}")
    print(f"[data_prep] Relevance distribution:\n{df['relevance'].value_counts().sort_index()}")
    return df


def load_or_generate(force_regenerate: bool = False) -> pd.DataFrame:
    if OUTPUT_PATH.exists() and not force_regenerate:
        print(f"[data_prep] Loading cached dataset from {OUTPUT_PATH}")
        df = pd.read_parquet(OUTPUT_PATH)
        # Regenerate if topics have been expanded since last save
        if df["query_id"].nunique() < len(TOPICS) * 5:
            print("[data_prep] Dataset is outdated (new topics added) — regenerating…")
            return load_or_generate(force_regenerate=True)
        return df

    df = generate_synthetic_dataset()
    df.to_parquet(OUTPUT_PATH, index=False)
    print(f"[data_prep] Saved to {OUTPUT_PATH}")
    return df


def train_val_split(df: pd.DataFrame, val_frac: float = 0.2):
    """Split by query_id so no query leaks across train/val."""
    query_ids = df["query_id"].unique()
    np.random.shuffle(query_ids)
    n_val      = max(1, int(len(query_ids) * val_frac))
    val_qids   = query_ids[:n_val]
    train_qids = query_ids[n_val:]
    train_df   = df[df["query_id"].isin(train_qids)].reset_index(drop=True)
    val_df     = df[df["query_id"].isin(val_qids)].reset_index(drop=True)
    print(f"[data_prep] Train queries: {len(train_qids)}, Val queries: {len(val_qids)}")
    return train_df, val_df


# ── All unique queries (used by app sidebar) ───────────────────────────────────
def get_all_sample_queries() -> list:
    """Return one representative query per topic for the sidebar."""
    return [queries["queries"][0] for queries in TOPICS.values()]


if __name__ == "__main__":
    df = load_or_generate(force_regenerate=True)
    print("\nSample rows:")
    print(df[["query", "document", "relevance", "topic"]].head(5).to_string(index=False))