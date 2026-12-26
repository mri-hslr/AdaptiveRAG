'''this is the second pass of the retrieval process, where we rerank the chunks 
based on their relevance to the query using a Cross-Encoder model.'''

from sentence_transformers import CrossEncoder
# Load the pretrained Cross-Encoder model
reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)
def rerank_chunks(query, candidates, top_k=3):

    # Step 1: Prepare query-chunk pairs
    pairs = [
        (query, chunk["text"])
        for chunk in candidates
    ]

    # Step 2: Get relevance scores
    scores = reranker.predict(
        pairs,
        show_progress_bar=True
    )

    # Step 3: Attach scores to their respective chunks
    reranked_results = []

    for chunk, score in zip(candidates, scores):

        result = chunk.copy()
        result["rerank_score"] = float(score)

        reranked_results.append(result)

    # Step 4: Sort by relevance score (highest first)
    reranked_results.sort(
        key=lambda item: item["rerank_score"],
        reverse=True
    )

    # Step 5: Return the best results
    return reranked_results[:top_k]
