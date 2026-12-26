
from data.documents import get_documents
from src.chunking import create_chunks
from src.contextual_retrieval import contextualize_chunks


# Step 1: Load original documents
documents = get_documents()

# Step 2: Perform recursive chunking
chunks = create_chunks(
    documents,
    strategy="recursive"
)

# Step 3: Generate context for every chunk
contextualized_chunks = contextualize_chunks(
    chunks=chunks,
    documents=documents
)

# Step 4: Display a few examples
print("\nCONTEXTUAL RETRIEVAL RESULTS\n")

for index, chunk in enumerate(contextualized_chunks[:3], start=1):

    print(f"\nCHUNK {index}")

    print("\nGenerated Context:")
    print(chunk["context"])

    print("\nOriginal Text:")
    print(chunk["text"])

    print("\nCombined Retrieval Text:")
    print(chunk["retrieval_text"])

    print("-" * 70)
