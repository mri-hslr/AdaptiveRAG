
import re
from langchain_text_splitters import RecursiveCharacterTextSplitter


# Common settings for our experiments
# @note-start id=vuokdn
# chunking is used to break down large documents into smaller pieces for processing. The chunk size and overlap can be adjusted based on the specific requirements of the application.
# @note-body-end
CHUNK_SIZE = 500
CHUNK_OVERLAP = 80
# @note-end


# A. Fixed-size chunking
def fixed_chunking(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    if overlap >= chunk_size:
        raise ValueError("Overlap must be smaller than chunk size.")

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])

        if end >= len(text):
            break

        start = end - overlap

    return chunks


# B. Recursive character chunking
def recursive_chunking(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", " ", ""]
    )

    return splitter.split_text(text)


# C. Sentence-based chunking
def sentence_chunking(text, chunk_size=CHUNK_SIZE):
    # Split text at sentence-ending punctuation
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())

    chunks = []
    current_chunk = ""

    for sentence in sentences:
        if not sentence:
            continue

        # Handle a sentence that is itself too large
        if len(sentence) > chunk_size:
            if current_chunk:
                chunks.append(current_chunk)
                current_chunk = ""

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=chunk_size,
                chunk_overlap=0
            )
            chunks.extend(splitter.split_text(sentence))
            continue

        # Check whether adding this sentence exceeds the limit
        candidate = (
            current_chunk + " " + sentence
            if current_chunk else sentence
        )

        if len(candidate) <= chunk_size:
            current_chunk = candidate
        else:
            if current_chunk:
                chunks.append(current_chunk)

            current_chunk = sentence

    if current_chunk:
        chunks.append(current_chunk)

    return chunks


# Convert the original documents into chunks with metadata
def create_chunks(documents, strategy):
    all_chunks = []

    for doc in documents:
        text = doc["content"]

        if strategy == "fixed":
            chunks = fixed_chunking(text)

        elif strategy == "recursive":
            chunks = recursive_chunking(text)

        elif strategy == "sentence":
            chunks = sentence_chunking(text)

        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        for index, chunk in enumerate(chunks):
            all_chunks.append({
                "text": chunk,
                "metadata": {
                    "title": doc["title"],
                    "source": doc["source"],
                    "chunk_index": index,
                    "strategy": strategy
                }
            })

    return all_chunks
