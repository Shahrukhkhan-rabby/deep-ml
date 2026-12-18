import numpy as np
from collections import Counter


def calculate_bm25_scores(corpus, query, k1=1.5, b=0.75):
    if not corpus or not query:
        raise ValueError("corpus and query must be non-empty.")

    num_docs = len(corpus)
    doc_freqs = [Counter(doc) for doc in corpus]
    doc_lengths = np.array([len(doc) for doc in corpus], dtype=float)
    avgdl = np.mean(doc_lengths)

    # Number of documents containing each term (n_t)
    df = Counter()
    for freqs in doc_freqs:
        for term in freqs:
            df[term] += 1

    scores = np.zeros(num_docs, dtype=float)

    # Sum over query tokens as given (one term per occurrence)
    for term in query:
        n_t = df.get(term, 0)
        if n_t == 0:
            continue

        idf = np.log((num_docs + 1.0) / (n_t + 1.0))

        for i, freqs in enumerate(doc_freqs):
            tf = freqs.get(term, 0)
            if tf == 0:
                continue

            denom = tf + k1 * (1.0 - b + b * (doc_lengths[i] / avgdl)) if avgdl > 0 else tf + k1
            tf_component = (tf * (k1 + 1.0)) / denom
            scores[i] += idf * tf_component

    return np.round(scores, 3)
