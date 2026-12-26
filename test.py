
from data.documents import get_documents
from src.chunking import create_chunks

documents = get_documents()

strategies = ["fixed", "recursive", "sentence"]

for strategy in strategies:
    chunks = create_chunks(documents, strategy)

    print("\n" + "=" * 50)
    print(f"STRATEGY: {strategy.upper()}")
    print("=" * 50)

    print(f"Total chunks: {len(chunks)}")

    for chunk in chunks[:2]:
        print("\nTitle:", chunk["metadata"]["title"])
        print("Chunk:", chunk["text"])
