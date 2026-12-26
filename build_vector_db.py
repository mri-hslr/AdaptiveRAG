
from data.documents import get_documents
from src.chunking import create_chunks
from src.embeddings import generate_embeddings
from src.vector_store import store_chunks


def build_database():

    documents = get_documents()

    strategies = [
        "fixed",
        "recursive",
        "sentence"
    ]

    for strategy in strategies:

        print("\n" + "=" * 50)
        print(f"PROCESSING: {strategy.upper()}")
        print("=" * 50)

        # Step 1: Generate chunks
        chunks = create_chunks(documents, strategy)

        print("Total chunks:", len(chunks))

        # Step 2: Generate embeddings
        embeddings = generate_embeddings(chunks)

        print("Embedding shape:", embeddings.shape)

        # Step 3: Store everything in ChromaDB
        collection_name = f"{strategy}_chunks"

        store_chunks(
            chunks=chunks,
            embeddings=embeddings,
            collection_name=collection_name
        )


if __name__ == "__main__":
    build_database()
