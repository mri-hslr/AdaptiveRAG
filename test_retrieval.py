
from src.retrieval import retrieve_chunks


query = "What was ACME Corporation's revenue in Q3 2024?"

strategies = [
    "fixed",
    "recursive",
    "sentence"
]

for strategy in strategies:

    print("\n" + "=" * 60)
    print(f"RETRIEVAL STRATEGY: {strategy.upper()}")
    print("=" * 60)

    results = retrieve_chunks(
        query=query,
        strategy=strategy,
        top_k=3
    )

    for index, result in enumerate(results, start=1):

        print(f"\nResult {index}")

        print("Title:", result["metadata"]["title"])

        print("Source:", result["metadata"]["source"])

        print("Distance:", round(result["distance"], 4))

        print("Text:", result["text"])
