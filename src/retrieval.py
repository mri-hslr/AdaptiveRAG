'''this is the first pass of the retrieval process, where we retrieve relevant chunks from the vector store based on 
their similarity to the query.'''
from src.embeddings import generate_query_embedding
from src.vector_store import get_collection


def retrieve_chunks(query, strategy="recursive", top_k=3):

    # Step 1: Generate embedding for the user question
    query_embedding = generate_query_embedding(query)

    # Step 2: Select the appropriate ChromaDB collection
    collection_name = f"{strategy}_chunks"

    collection = get_collection(collection_name)

    # Step 3: Search for the most similar chunks
    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=top_k
    )

    # Step 4: Organize the retrieved results
    retrieved_chunks = []

    for i in range(len(results["ids"][0])):

        retrieved_chunks.append({
            "id": results["ids"][0][i],
            "text": results["documents"][0][i],
            "metadata": results["metadatas"][0][i],
            "distance": results["distances"][0][i]
        })

    return retrieved_chunks
