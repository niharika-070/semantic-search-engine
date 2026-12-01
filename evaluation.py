"""Compare TF-IDF keyword search with transformer semantic search.

Run:  python evaluation.py
All numbers are computed live from the data below; nothing is hard-coded.
"""
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

CORPUS = [
    "A router uses routing tables and algorithms such as Dijkstra's shortest path or Bellman-Ford to decide the best path for forwarding packets across networks.",
    "TCP provides reliable, ordered delivery of data using acknowledgements, retransmission of lost segments, and congestion control.",
    "The Domain Name System translates human-readable website names into numerical IP addresses so that computers can locate each other.",
    "Gradient descent is an optimization algorithm that iteratively adjusts model parameters in the direction that reduces the loss function.",
    "Overfitting occurs when a model memorizes noise in the training data and therefore performs poorly on unseen examples. Regularization and dropout help reduce it.",
    "Convolutional neural networks apply learnable filters over images to detect edges, textures and shapes, and are widely used for image classification.",
    "Database normalization organizes tables to remove redundancy and avoid update anomalies by splitting data into related relations.",
    "An index on a column lets the database engine locate rows quickly without scanning the entire table, similar to the index of a book.",
    "A deadlock happens when processes wait forever for resources held by each other; the four necessary conditions are mutual exclusion, hold and wait, no preemption, and circular wait.",
    "Virtual memory lets a computer run programs larger than physical RAM by moving pages between main memory and disk.",
    "Transformers use self-attention to weigh the importance of every word in a sentence relative to the others, enabling contextual language representations.",
    "Public-key cryptography uses a pair of keys, one public and one private, so that messages encrypted with the public key can only be decrypted with the private key.",
]

# (query, index of the single relevant passage in CORPUS)
QUERIES = [
    ("How does a network device pick the best route for data packets?", 0),
    ("How can data be delivered without loss over the internet?", 1),
    ("What converts a website name into a machine address?", 2),
    ("How do we minimize the error of a neural network step by step?", 3),
    ("Why does a model do well on training data but fail on new data?", 4),
    ("Which neural networks are used to recognize pictures?", 5),
    ("How to avoid duplicated data in relational tables?", 6),
    ("How can a database find records fast without reading everything?", 7),
    ("Why do programs get stuck waiting for each other?", 8),
    ("How can a program use more memory than installed RAM?", 9),
    ("How do models understand the context of words using attention?", 10),
    ("How can two people exchange secret messages with a public and private key?", 11),
]


def rank_of_relevant(scores, relevant_idx):
    order = np.argsort(scores)[::-1]
    return int(np.where(order == relevant_idx)[0][0]) + 1  # 1-based rank


def metrics(ranks):
    ranks = np.array(ranks)
    return {
        "Top-1 Accuracy": float(np.mean(ranks == 1)),
        "Recall@3": float(np.mean(ranks <= 3)),
        "Recall@5": float(np.mean(ranks <= 5)),
        "MRR": float(np.mean(1.0 / ranks)),
    }


def main():
    queries = [q for q, _ in QUERIES]
    truth = [t for _, t in QUERIES]

    # TF-IDF baseline
    tfidf = TfidfVectorizer(stop_words="english")
    doc_matrix = tfidf.fit_transform(CORPUS)
    tfidf_scores = linear_kernel(tfidf.transform(queries), doc_matrix)

    # Transformer semantic search (normalized embeddings -> dot product = cosine)
    model = SentenceTransformer("all-MiniLM-L6-v2")
    doc_emb = model.encode(CORPUS, normalize_embeddings=True)
    q_emb = model.encode(queries, normalize_embeddings=True)
    sem_scores = q_emb @ doc_emb.T

    tfidf_ranks = [rank_of_relevant(tfidf_scores[i], truth[i]) for i in range(len(queries))]
    sem_ranks = [rank_of_relevant(sem_scores[i], truth[i]) for i in range(len(queries))]

    print("\nPer-query rank of the correct passage (1 = best)")
    print("-" * 78)
    print(f"{'#':<3}{'TF-IDF':<9}{'Semantic':<10}Query")
    for i, q in enumerate(queries):
        print(f"{i + 1:<3}{tfidf_ranks[i]:<9}{sem_ranks[i]:<10}{q}")

    m_t, m_s = metrics(tfidf_ranks), metrics(sem_ranks)
    print("\nOverall results")
    print("-" * 50)
    print(f"{'Metric':<18}{'TF-IDF':<14}{'Semantic':<14}")
    for key in m_t:
        print(f"{key:<18}{m_t[key]:<14.3f}{m_s[key]:<14.3f}")
    print(f"\nCorpus passages: {len(CORPUS)} | Queries: {len(QUERIES)}\n")


if __name__ == "__main__":
    main()
