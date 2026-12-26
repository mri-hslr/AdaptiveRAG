
from data.documents import get_documents
from src.chunking import create_chunks
from src.keyword_search import keyword_search


# Step 1: Load documents
documents = get_documents()

# Step 2: Create chunks using recursive chunking
chunks = create_chunks(documents, strategy="recursive")

# Step 3: Ask a question
query = "What was ACME Corporation's revenue in Q3 2024?"

# Step 4: Perform keyword search
results = keyword_search(
    query=query,
    chunks=chunks,
    top_k=3
)

# Step 5: Display results
print("\nKEYWORD SEARCH RESULTS\n")

for index, result in enumerate(results, start=1):

    print(f"\nResult {index}")
    print(f"Title: {result['metadata']['title']}")
    print(f"Source: {result['metadata']['source']}")
    print(f"BM25 Score: {result['score']:.4f}")
    print(f"Content: {result['text']}")
    print("-" * 80)
