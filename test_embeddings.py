
from data.documents import get_documents
from src.chunking import create_chunks
from src.embeddings import generate_embeddings

documents = get_documents()

strategies = ["fixed", "recursive", "sentence"]

for strategy in strategies:

    print("\n" + "=" * 50)
    print(f"STRATEGY: {strategy.upper()}")
    print("=" * 50)

    chunks = create_chunks(documents, strategy)

    embeddings = generate_embeddings(chunks)

    print("Total chunks:", len(chunks))
    print("Embedding shape:", embeddings.shape)

    print("\nFirst chunk:")
    print(chunks[0]["text"][:200])

    print("\nFirst embedding:")
    print(embeddings[0][:10])
