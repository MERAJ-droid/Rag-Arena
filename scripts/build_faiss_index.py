"""Build FAISS vector index from corpus for Pipeline 2 (run once)."""
import json
import os
import faiss
import tiktoken
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

DATA_DIR = "data"
enc = tiktoken.get_encoding("cl100k_base")

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
INDEX_PATH = os.path.join(DATA_DIR, "faiss_index.faiss")
META_PATH = os.path.join(DATA_DIR, "faiss_index.faiss.meta")

print("Loading embedding model...")
embedder = SentenceTransformer(EMBEDDING_MODEL)

print("Loading corpus...")
docs = [json.loads(l) for l in open(os.path.join(DATA_DIR, "corpus.jsonl"), encoding="utf-8")]
print(f"  {len(docs):,} documents loaded")

print("Chunking documents...")
chunks = []
for doc in tqdm(docs):
    tokens = enc.encode(doc["abstract"])
    for i in range(0, len(tokens), CHUNK_SIZE - CHUNK_OVERLAP):
        chunk_tokens = tokens[i:i + CHUNK_SIZE]
        chunks.append({
            "doc_id": doc["doc_id"],
            "text": enc.decode(chunk_tokens),
            "token_count": len(chunk_tokens),
        })

print(f"  {len(chunks):,} chunks created")
print(f"  Avg chunk size: {sum(c['token_count'] for c in chunks) / len(chunks):.0f} tokens")

print("Embedding chunks (this may take a few minutes)...")
texts = [c["text"] for c in chunks]
embeddings = embedder.encode(
    texts,
    show_progress_bar=True,
    normalize_embeddings=True,
    batch_size=256,
)

print("Building FAISS index...")
dimension = embeddings.shape[1]
index = faiss.IndexFlatIP(dimension)  # Inner product == cosine sim on normalized vecs
index.add(embeddings.astype("float32"))

faiss.write_index(index, INDEX_PATH)
with open(META_PATH, "w", encoding="utf-8") as f:
    json.dump(chunks, f)

print(f"\nIndex saved: {INDEX_PATH} ({index.ntotal:,} vectors, dim={dimension})")
print(f"Metadata saved: {META_PATH}")
