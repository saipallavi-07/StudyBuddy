
import os
import json
import hashlib
import math
from pathlib import Path

from dotenv import load_dotenv
from google import genai


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
NOTES_DIR = BASE_DIR / "notes"
CACHE_PATH = BASE_DIR / "embeddings_cache.json"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
TOP_K = 3

EMBEDDING_MODEL = "gemini-embedding-001"
ANSWER_MODEL = "gemini-3.5-flash-lite"
EMBEDDING_DIMENSIONS = 3072

# Initial threshold based on our covered/uncovered tests.
MIN_SIMILARITY = 0.55

load_dotenv(BASE_DIR / ".env")

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env file.")

client = genai.Client(api_key=api_key)

_INDEX = None


# ==========================================
# TEXT CHUNKING
# ==========================================

def chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Split text into overlapping word-based chunks."""

    if size <= 0:
        raise ValueError("Chunk size must be greater than zero.")

    if overlap < 0 or overlap >= size:
        raise ValueError("Invalid overlap value.")

    words = text.split()
    chunks = []
    start = 0

    while start < len(words):
        end = start + size
        chunk = " ".join(words[start:end])

        if chunk.strip():
            chunks.append(chunk)

        start += size - overlap

    return chunks


# ==========================================
# LOAD NOTES
# ==========================================

def load_notes():
    """Load and chunk all TXT files."""

    if not NOTES_DIR.exists():
        raise FileNotFoundError("Notes folder not found.")

    note_files = sorted(NOTES_DIR.glob("*.txt"))

    if not note_files:
        raise FileNotFoundError("No TXT notes found.")

    all_chunks = []

    for file_path in note_files:
        text = file_path.read_text(encoding="utf-8")
        chunks = chunk_text(text)

        print(f"{file_path.name}: {len(chunks)} chunks")

        for index, chunk in enumerate(chunks):
            all_chunks.append({
                "source": file_path.name,
                "chunk_index": index,
                "text": chunk
            })

    print(f"\nTotal notes files: {len(note_files)}")
    print(f"Total chunks: {len(all_chunks)}")

    return all_chunks


# ==========================================
# GENERATE EMBEDDINGS
# ==========================================

def embed(text):
    """Generate an embedding vector using Gemini."""

    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=text
    )

    vector = response.embeddings[0].values

    if len(vector) != EMBEDDING_DIMENSIONS:
        raise ValueError("Unexpected embedding dimensions.")

    return vector


# ==========================================
# CACHE MANAGEMENT
# ==========================================

def get_chunk_hash(text):
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def load_embedding_cache():
    if not CACHE_PATH.exists():
        return {}

    try:
        with open(CACHE_PATH, "r", encoding="utf-8") as file:
            cache = json.load(file)

        if isinstance(cache, dict):
            return cache

    except (json.JSONDecodeError, OSError):
        print("Warning: Cache file could not be read.")

    return {}


def save_embedding_cache(cache):
    with open(CACHE_PATH, "w", encoding="utf-8") as file:
        json.dump(cache, file, indent=2)


# ==========================================
# EMBED ALL CHUNKS
# ==========================================

def embed_all_chunks(chunks):
    """Reuse cached embeddings and generate missing ones."""

    cache = load_embedding_cache()

    embedded_chunks = []
    generated_count = 0
    cached_count = 0

    for chunk in chunks:
        chunk_hash = get_chunk_hash(chunk["text"])
        vector = cache.get(chunk_hash)

        valid_vector = (
            isinstance(vector, list)
            and len(vector) == EMBEDDING_DIMENSIONS
            and all(
                isinstance(value, (int, float))
                and math.isfinite(value)
                for value in vector
            )
        )

        if valid_vector:
            cached_count += 1
        else:
            print(
                f"Generating embedding: "
                f"{chunk['source']} - chunk {chunk['chunk_index']}"
            )

            vector = embed(chunk["text"])
            cache[chunk_hash] = vector
            generated_count += 1

        embedded_chunks.append({
            **chunk,
            "embedding": vector
        })

    save_embedding_cache(cache)

    print("\n========== EMBEDDING SUMMARY ==========")
    print(f"New embeddings generated: {generated_count}")
    print(f"Cached embeddings reused: {cached_count}")
    print(f"Cache entries saved: {len(cache)}")

    return embedded_chunks


# ==========================================
# COSINE SIMILARITY
# ==========================================

def cosine_similarity(a, b):
    if len(a) != len(b):
        raise ValueError("Vectors must have equal dimensions.")

    dot_product = sum(x * y for x, y in zip(a, b))

    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return dot_product / (norm_a * norm_b)


# ==========================================
# RETRIEVAL
# ==========================================

def retrieve(question, top_k=TOP_K):
    """Retrieve the most relevant note chunks."""

    global _INDEX

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    if _INDEX is None:
        chunks = load_notes()
        _INDEX = embed_all_chunks(chunks)

    print("\nGenerating question embedding...")

    question_vector = embed(question)

    results = []

    for chunk in _INDEX:
        score = cosine_similarity(
            question_vector,
            chunk["embedding"]
        )

        results.append({
            "source": chunk["source"],
            "chunk_index": chunk["chunk_index"],
            "text": chunk["text"],
            "score": score
        })

    results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return results[:top_k]


# ==========================================
# GENERATE GROUNDED ANSWER
# ==========================================


def answer_question(question):
    """Answer questions using relevant retrieved notes only."""

    results = retrieve(question, top_k=TOP_K)

    if not results:
        return (
            "This topic is not covered in my notes.",
            []
        )

    best_score = results[0]["score"]

    print("\nHighest similarity:", round(best_score, 4))

    # Reject questions that do not match the notes.
    if best_score < MIN_SIMILARITY:
        return (
            "This topic is not covered in my notes.",
            []
        )

    # Keep only chunks with sufficiently high similarity.
    relevant_results = [
        item for item in results
        if item["score"] >= max(
            MIN_SIMILARITY,
            best_score - 0.10
        )
    ]

    context_parts = []

    for item in relevant_results:
        context_parts.append(
            f"Source: {item['source']}\n"
            f"Content: {item['text']}"
        )

    context = "\n\n".join(context_parts)

    prompt = f"""
You are StudyBuddy, an AI study assistant.

Answer the student's question using ONLY the supplied notes.

Rules:
1. Do not use outside knowledge.
2. Do not invent facts or examples.
3. If the notes do not contain enough information,
   reply exactly: This topic is not covered in my notes.
4. Explain the answer clearly and simply.

STUDENT QUESTION:
{question}

RETRIEVED NOTES:
{context}

ANSWER:
"""

    response = client.models.generate_content(
        model=ANSWER_MODEL,
        contents=prompt
    )

    answer = response.text

    if not answer:
        raise RuntimeError("Gemini returned an empty answer.")

    sources = list(dict.fromkeys(
        item["source"] for item in relevant_results
    ))

    return answer.strip(), sources


# ==========================================
# TEST
# ==========================================

if __name__ == "__main__":

    print("\n========== STUDYBUDDY NOTES ASSISTANT ==========")

    while True:
        question = input(
            "\nAsk a question from your notes (or type exit): "
        ).strip()

        if question.lower() in ("exit", "quit"):
            print("Goodbye!")
            break

        if not question:
            print("Please enter a question.")
            continue

        try:
            answer, sources = answer_question(question)

            print("\n========== ANSWER ==========")
            print(answer)

            if sources:
                print("\n========== SOURCES ==========")
                for source in sources:
                    print("-", source)

        except Exception as error:
            print("\nCould not process your question.")
            print("Reason:", error)
