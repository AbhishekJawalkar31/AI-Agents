import json
import sys
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from google import genai
from pypdf import PdfReader

load_dotenv()
client = genai.Client()

CHAT_MODEL = "gemini-3.5-flash-lite"
EMBED_MODEL = "gemini-embedding-2"

BASE = Path(__file__).parent
DOCS_DIR = BASE / "docs"
CHUNKS_FILE = BASE / "index_chunks.json"
VECTORS_FILE = BASE / "index_vectors.npy"

CHUNK_SIZE = 800     # characters per chunk
CHUNK_OVERLAP = 150  # characters shared between neighbouring chunks
TOP_K = 4            # how many chunks to retrieve per question
BATCH_SIZE = 50      # chunks embedded per request


# ---------- Step 1: read and split documents ----------
def read_file(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        reader = PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    # for non-pdf files
    return path.read_text(encoding="utf-8", errors="ignore")


def split_into_chunks(text: str) -> list[str]:
    text = " ".join(text.split())  # tidy up whitespace
    chunks = []
    start = 0
    while start < len(text):
        piece = text[start : start + CHUNK_SIZE]
        if piece.strip():
            chunks.append(piece)
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks


# ---------- Step 2: turn text into embeddings ----------
def normalize(matrix: np.ndarray) -> np.ndarray:
    return matrix / np.linalg.norm(matrix, axis=-1, keepdims=True)


def embed_documents(chunks: list[dict]) -> np.ndarray:
    vectors = []
    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i : i + BATCH_SIZE]
        # Document format recommended for gemini-embedding-2 retrieval
        texts = [f"title: {c['source']} | text: {c['text']}" for c in batch]

        result = client.models.embed_content(model=EMBED_MODEL, contents=texts)
        batch_vectors = [e.values for e in result.embeddings]

        # Safety check: we expect one embedding per chunk
        if len(batch_vectors) != len(texts):
            print("  (batching not supported here, embedding one by one...)")
            batch_vectors = []
            for t in texts:
                r = client.models.embed_content(model=EMBED_MODEL, contents=t)
                batch_vectors.append(r.embeddings[0].values)

        vectors.extend(batch_vectors)
        print(f"  embedded {min(i + BATCH_SIZE, len(chunks))}/{len(chunks)} chunks")
    return np.array(vectors, dtype=np.float32)

# Finished till here

def embed_query(question: str) -> np.ndarray:
    # Query format must match the document format above
    result = client.models.embed_content(
        model=EMBED_MODEL,
        contents=f"task: question answering | query: {question}",
    )
    return np.array(result.embeddings[0].values, dtype=np.float32)


# ---------- Build and load the index ----------
def build_index() -> bool:
    files = [
        p for p in DOCS_DIR.glob("**/*")
        if p.suffix.lower() in {".txt", ".md", ".pdf"}
    ]
    if not files:
        print(f"No .txt, .md or .pdf files found in {DOCS_DIR}")
        return False

    chunks = []
    for path in files:
        pieces = split_into_chunks(read_file(path))
        print(f"{path.name}: {len(pieces)} chunks")
        chunks += [{"source": path.name, "text": p} for p in pieces]

    if not chunks:
        print("No readable text found in your files.")
        return False

    print(f"Embedding {len(chunks)} chunks...")
    vectors = normalize(embed_documents(chunks))

    CHUNKS_FILE.write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
    np.save(VECTORS_FILE, vectors)
    print("Index saved.\n")
    return True


def load_index():
    if not CHUNKS_FILE.exists() or not VECTORS_FILE.exists():
        return None
    chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
    return chunks, np.load(VECTORS_FILE)


# ---------- Step 3: retrieve the closest chunks ----------
def search(question: str, chunks: list, vectors: np.ndarray):
    query = embed_query(question)
    query = query / np.linalg.norm(query)
    scores = vectors @ query                      # cosine similarity for every chunk
    best = np.argsort(scores)[::-1][:TOP_K]       # indexes of the highest scores
    return [(chunks[i], float(scores[i])) for i in best]


# ---------- Step 4: generate an answer from those chunks ----------
def answer(question: str, chunks: list, vectors: np.ndarray) -> str:
    hits = search(question, chunks, vectors)

    print("\nRetrieved chunks:")
    for chunk, score in hits:
        print(f"  {score:.3f}  {chunk['source']}: {chunk['text'][:70]}...")

    context = "\n\n".join(f"[Source: {c['source']}]\n{c['text']}" for c, _ in hits)
    prompt = (
        "Answer the question using ONLY the context below. "
        "If the answer is not in the context, say you couldn't find it in the "
        "documents. Mention which source file you used.\n\n"
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION: {question}"
    )
    response = client.models.generate_content(model=CHAT_MODEL, contents=prompt)
    return response.text or "(The model returned an empty reply.)"


# ---------- Chat with it ----------
if __name__ == "__main__":
    DOCS_DIR.mkdir(exist_ok=True)

    index = load_index()
    if index is None:
        print("No index yet. Building one from the docs folder...")
        if not build_index():
            sys.exit("Add some files to the docs folder and run again.")
        index = load_index()
    chunks, vectors = index

    print(f"Ready! {len(chunks)} chunks indexed. Commands: /reindex, quit\n")
    while True:
        question = input("You: ").strip()
        if question.lower() == "quit":
            break
        if question.lower() == "/reindex":
            if build_index():
                chunks, vectors = load_index()
            continue
        if not question:
            continue
        try:
            print(f"\nAI: {answer(question, chunks, vectors)}\n")
        except Exception as e:
            print(f"Error: {e}\n")