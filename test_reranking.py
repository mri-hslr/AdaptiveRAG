
from data.documents import get_documents
from src.chunking import create_chunks
from src.hybrid_search import hybrid_search
from src.reranking import rerank_chunks


# Step 1: Load documents
documents = get_documents()

# Step 2: Create recursive chunks
chunks = create_chunks(documents, strategy="recursive")

# Step 3: User query
query = "What was ACME Corporation's revenue in Q3 2024?"

# Step 4: Retrieve 10 candidates using Hybrid Search
candidates = hybrid_search(
    query=query,
    chunks=chunks,
    strategy="recursive",
    top_k=10,
    fetch_k=10
)

# Step 5: Rerank candidates using Cross-Encoder
results = rerank_chunks(
    query=query,
    candidates=candidates,
    top_k=3
)

# Step 6: Display results
print("\nCROSS-ENCODER RERANKING RESULTS\n")

for index, result in enumerate(results, start=1):

    print(f"\nResult {index}")
    print("Title:", result["metadata"]["title"])
    print("Source:", result["metadata"]["source"])
    print("Rerank Score:", result["rerank_score"])
    print("Content:", result["text"])
    print("-" * 60)
