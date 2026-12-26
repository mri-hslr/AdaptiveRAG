
import re
from rank_bm25 import BM25Okapi


def tokenize(text):
    """
    Convert text into lowercase words.
    """
    return re.findall(r"\b\w+\b", text.lower())


def keyword_search(query, chunks, top_k=3):
    """
    Search chunks using the BM25 algorithm.
    """

    # Step 1: Extract text from every chunk
    documents = [chunk["text"] for chunk in chunks]

    # Step 2: Convert every chunk into a list of words
    tokenized_documents = [
        tokenize(document) for document in documents
    ]

    # Step 3: Build the BM25 search index
    bm25 = BM25Okapi(tokenized_documents)

    # Step 4: Convert the question into words
    tokenized_query = tokenize(query)

    # Step 5: Calculate the relevance score of every chunk
    scores = bm25.get_scores(tokenized_query)

    # Step 6: Sort chunks by their scores
    ranked_indices = sorted(
        range(len(scores)),
        key=lambda index: scores[index],
        reverse=True
    )

    # Step 7: Return the top matching chunks
    results = []

    for index in ranked_indices[:top_k]:

        # Ignore chunks with no keyword relevance
        if scores[index] <= 0:
            continue

        results.append({
            "text": chunks[index]["text"],
            "metadata": chunks[index]["metadata"],
            "score": float(scores[index])
        })

    return results
