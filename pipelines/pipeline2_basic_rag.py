"""Pipeline 2: Basic RAG with FAISS vector search."""
import json
import os
import time
import faiss
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
from .common import QueryResult, llm_generate, INTER_CALL_SLEEP

load_dotenv()

DATA_DIR = "data"
INDEX_PATH = os.path.join(DATA_DIR, "faiss_index.faiss")
META_PATH = os.path.join(DATA_DIR, "faiss_index.faiss.meta")

# Loaded once at import time
_embedder = SentenceTransformer("BAAI/bge-small-en-v1.5")
_index = faiss.read_index(INDEX_PATH)
_chunks: list[dict] = json.load(open(META_PATH, encoding="utf-8"))

RAG_SYSTEM_PROMPT = (
    "You are a biomedical research expert. Answer based only on the provided context. "
    "For yes/no questions, begin your answer with Yes, No, or Maybe."
)

RAG_PROMPT_TEMPLATE = """Use the following context from scientific papers to answer the question.
Be concise and accurate. For yes/no questions, start with Yes, No, or Maybe.

Context:
{context}

Question: {question}

Answer:"""


def run_basic_rag(question: str, question_id: str = "", top_k: int = 5) -> QueryResult:
    """Run a question through vector RAG: embed -> FAISS search -> stuff -> generate."""
    q_emb = _embedder.encode([question], normalize_embeddings=True).astype("float32")
    _, ids = _index.search(q_emb, top_k)

    retrieved = [_chunks[i]["text"] for i in ids[0]]
    context = "\n\n---\n\n".join(retrieved)
    prompt = RAG_PROMPT_TEMPLATE.format(context=context, question=question)

    t0 = time.time()
    answer, prompt_tokens, completion_tokens = llm_generate(prompt, RAG_SYSTEM_PROMPT)
    latency = time.time() - t0

    time.sleep(INTER_CALL_SLEEP)

    return QueryResult(
        pipeline="basic_rag",
        question_id=question_id,
        question=question,
        answer=answer,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        latency_s=latency,
        retrieved_context=context,
    )
