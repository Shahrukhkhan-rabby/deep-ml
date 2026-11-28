import math
from collections import Counter


def compute_tf_idf(corpus, query):
    """
    Compute TF-IDF scores for a query against a corpus of documents.

    :param corpus: List of documents, where each document is a list of words
    :param query: List of words in the query
    :return: List of lists containing TF-IDF scores for the query words in each document
    """
    num_docs = len(corpus)
    if num_docs == 0:
        return []

    doc_counts = [Counter(doc) for doc in corpus]
    doc_lengths = [len(doc) for doc in corpus]

    # Precompute document frequency and smoothed IDF for each unique query word
    idf_by_word = {}
    for word in set(query):
        df = sum(1 for counts in doc_counts if word in counts)
        if df == 0:
            idf_by_word[word] = 0.0
        else:
            idf_by_word[word] = math.log((num_docs + 1) / (df + 1)) + 1.0

    results = []
    for counts, doc_len in zip(doc_counts, doc_lengths):
        row = []
        for word in query:
            idf = idf_by_word[word]
            if idf == 0.0 or doc_len == 0:
                score = 0.0
            else:
                tf = counts[word] / doc_len
                score = tf * idf
            row.append(round(score, 5))
        results.append(row)

    return results