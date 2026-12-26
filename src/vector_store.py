
import chromadb


# Create a persistent ChromaDB client
client = chromadb.PersistentClient(
    path="chroma_db"
)


def get_collection(collection_name):
    """
    Creates a collection if it doesn't exist,
    otherwise returns the existing collection.
    """

    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"}
    )

    return collection


def store_chunks(chunks, embeddings, collection_name):
    """
    Stores chunk text, metadata and embeddings
    inside a ChromaDB collection.
    """

    collection = get_collection(collection_name)

    # Remove previous records for this strategy
    # so repeated experiments don't retain stale chunks.
    collection.delete(
        where={"strategy": collection_name.replace("_chunks", "")}
    )

    ids = []
    documents = []
    metadatas = []

    for index, chunk in enumerate(chunks):

        ids.append(f"{collection_name}_{index}")

        documents.append(chunk["text"])

        metadatas.append(chunk["metadata"])

    collection.upsert(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
        embeddings=embeddings.tolist()
    )

    print(f"\nStored {len(chunks)} chunks in {collection_name}")

    return collection
