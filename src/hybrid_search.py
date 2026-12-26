
from src.retrieval import retrieve_chunks
from src.keyword_search import keyword_search


def get_chunk_key(chunk):
    """
    Identify a chunk using its document metadata.
    This prevents duplicate chunks from being added twice.
    """

    metadata = chunk["metadata"]

    return (
        metadata["source"],
        metadata["title"],
        metadata["chunk_index"],
        metadata["strategy"]
    )


def hybrid_search(
    query,
    chunks,
    strategy="recursive",
    top_k=3,
    fetch_k=10,
    rrf_k=60
):
    """
    Combines semantic search and keyword search
    using Reciprocal Rank Fusion (RRF).
    """

    # Step 1: Perform semantic search
    semantic_results = retrieve_chunks(
        query=query,
        strategy=strategy,
        top_k=fetch_k
    )

    # Step 2: Perform keyword search
    keyword_results = keyword_search(
        query=query,
        chunks=chunks,
        top_k=fetch_k
    )

    # Step 3: Store combined results
    combined = {}

    # Step 4: Add semantic search rankings
    for rank, result in enumerate(semantic_results, start=1):

        key = get_chunk_key(result)

        if key not in combined:
            combined[key] = {
                "text": result["text"],
                "metadata": result["metadata"],
                "rrf_score": 0,
                "semantic_rank": None,
                "keyword_rank": None
            }

        combined[key]["semantic_rank"] = rank

        combined[key]["rrf_score"] += (
            1 / (rrf_k + rank)
        )

    # Step 5: Add keyword search rankings
    for rank, result in enumerate(keyword_results, start=1):

        key = get_chunk_key(result)

        if key not in combined:
            combined[key] = {
                "text": result["text"],
                "metadata": result["metadata"],
                "rrf_score": 0,
                "semantic_rank": None,
                "keyword_rank": None
            }

        combined[key]["keyword_rank"] = rank

        combined[key]["rrf_score"] += (
            1 / (rrf_k + rank)
        )

    # Step 6: Sort by RRF score
    ranked_results = sorted(
        combined.values(),
        key=lambda item: item["rrf_score"],
        reverse=True
    )

    # Step 7: Return top results
    return ranked_results[:top_k]
