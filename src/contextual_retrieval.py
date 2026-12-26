
import os
import json
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq


# Load environment variables
load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY not found in .env")

client = Groq(api_key=api_key)

MODEL_NAME = "openai/gpt-oss-20b"

# Cache generated context so we don't call Groq repeatedly
CACHE_PATH = Path("data/contextualized_chunks.json")


def generate_context(document, chunk):
    """
    Generate a short context explaining where
    a chunk belongs within its original document.
    """

    prompt = f"""
You are helping build a Retrieval-Augmented Generation system.

Your task is to generate a short, useful context
for a text chunk from a larger document.

The context should explain:
- Which document this chunk belongs to.
- What subject or topic the chunk discusses.
- Relevant entities, dates, or sections when available.

Do not repeat the entire chunk.
Do not invent information.
Only use information supported by the original document.
Return only the context, without explanations.

ORIGINAL DOCUMENT:
{document}

CHUNK:
{chunk}

CONTEXT:
"""

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.0
    )

    return response.choices[0].message.content.strip()


def contextualize_chunks(chunks, documents, force_refresh=False):
    """
    Add generated context to every chunk.

    Preserves:
    - Original chunk text
    - Generated context
    - Combined retrieval text
    """

    # Load cached results if available
    if CACHE_PATH.exists() and not force_refresh:

        with open(CACHE_PATH, "r", encoding="utf-8") as file:
            cached_chunks = json.load(file)

        print("Loaded contextualized chunks from cache.")
        return cached_chunks

    contextualized_chunks = []

    # Match each chunk to its original document
    document_lookup = {
        (doc["title"], doc["source"]): doc["content"]
        for doc in documents
    }

    for index, chunk in enumerate(chunks, start=1):

        metadata = chunk["metadata"]

        document_key = (
            metadata["title"],
            metadata["source"]
        )

        original_document = document_lookup[document_key]

        print(
            f"Generating context for chunk "
            f"{index}/{len(chunks)}: {metadata['title']}"
        )

        context = generate_context(
            document=original_document,
            chunk=chunk["text"]
        )

        # Combine generated context with original chunk
        retrieval_text = (
            context + "\n\n" + chunk["text"]
        )

        contextualized_chunks.append({
            "text": chunk["text"],
            "context": context,
            "retrieval_text": retrieval_text,
            "metadata": chunk["metadata"]
        })

    # Save results to cache
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(CACHE_PATH, "w", encoding="utf-8") as file:
        json.dump(
            contextualized_chunks,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nContextualization completed.")
    print(f"Saved {len(contextualized_chunks)} chunks to cache.")

    return contextualized_chunks
