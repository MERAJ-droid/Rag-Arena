"""Pipeline 3: GraphRAG — TigerGraph knowledge graph + FAISS vector retrieval.

Architecture:
  1. Embed query → FAISS cosine search → top_k chunk indices
  2. Look up chunk entities from local cache (data/chunk_entities.json)
  3. Expand via CO_OCCURS graph (data/entity_cooccurs.json) — 2-hop traversal
  4. Build compact prompt: entity list + short evidence sentences
  5. Groq LLM → answer

Token reduction vs Basic RAG:
  - Basic RAG: 5 full chunks (~1,500-2,500 prompt tokens)
  - GraphRAG:  entity list + 1-sentence snippets (~350-700 prompt tokens)
  - Target: ~65% reduction with equal or better accuracy

Local caches (built by ingest_tg_graphrag.py — fast, no network calls during benchmark):
  data/chunk_entities.json    {chunk_id → [entity_id, ...]}
  data/entity_attrs.json      {entity_id → {name, ent_type}}
  data/entity_cooccurs.json   {entity_id → [co_entity_id, ...]}

For live TigerGraph queries (Streamlit demo), set env var PIPELINE3_LIVE_TG=1.
"""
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
CHUNK_ENTITIES_PATH = os.path.join(DATA_DIR, "chunk_entities.json")
ENTITY_ATTRS_PATH = os.path.join(DATA_DIR, "entity_attrs.json")
ENTITY_COOCCURS_PATH = os.path.join(DATA_DIR, "entity_cooccurs.json")

# Max entities to show in prompt (more = more tokens)
MAX_DIRECT_ENTITIES = 8
MAX_RELATED_ENTITIES = 6
# Characters from each chunk to use as evidence (shorter = fewer tokens)
SNIPPET_CHARS = 200

# Loaded once at import
_embedder = SentenceTransformer("BAAI/bge-small-en-v1.5")
_index = faiss.read_index(INDEX_PATH)
_chunks: list[dict] = json.load(open(META_PATH, encoding="utf-8"))

_chunk_entities: dict[str, list[str]] = (
    json.load(open(CHUNK_ENTITIES_PATH, encoding="utf-8"))
    if os.path.exists(CHUNK_ENTITIES_PATH) else {}
)
_entity_attrs: dict[str, dict] = (
    json.load(open(ENTITY_ATTRS_PATH, encoding="utf-8"))
    if os.path.exists(ENTITY_ATTRS_PATH) else {}
)
_entity_cooccurs: dict[str, list[str]] = (
    json.load(open(ENTITY_COOCCURS_PATH, encoding="utf-8"))
    if os.path.exists(ENTITY_COOCCURS_PATH) else {}
)

GRAPHRAG_SYSTEM_PROMPT = (
    "You are a biomedical research expert. "
    "Answer the question using the provided entities and evidence. "
    "Be concise. For yes/no questions, start with Yes, No, or Maybe."
)

GRAPHRAG_PROMPT_TEMPLATE = """\
Biomedical knowledge graph context for: {question}

Key entities identified in relevant literature:
{direct_entity_block}

Related concepts (graph-expanded):
{related_entity_block}

Supporting evidence (key passages):
{evidence_block}

Question: {question}

Answer (concise, grounded in the evidence above):"""


def _get_entities_for_chunks(chunk_ids: list[str]) -> tuple[list[dict], list[dict]]:
    """
    From chunk_ids, get direct entities + related entities via 2-hop graph traversal.
    Returns (direct_entities, related_entities) — each is list of {name, ent_type}.
    """
    # Collect direct entity IDs across all retrieved chunks
    direct_ids: set[str] = set()
    for cid in chunk_ids:
        for eid in _chunk_entities.get(cid, []):
            direct_ids.add(eid)

    # Resolve to attrs
    direct_entities = []
    for eid in direct_ids:
        attrs = _entity_attrs.get(eid)
        if attrs:
            direct_entities.append(attrs)

    # 2-hop: find co-occurring entities not already in direct set
    related_ids: set[str] = set()
    for eid in list(direct_ids)[:MAX_DIRECT_ENTITIES]:  # limit expansion source
        for co_eid in _entity_cooccurs.get(eid, [])[:5]:
            if co_eid not in direct_ids:
                related_ids.add(co_eid)

    related_entities = []
    for eid in related_ids:
        attrs = _entity_attrs.get(eid)
        if attrs:
            related_entities.append(attrs)

    return direct_entities[:MAX_DIRECT_ENTITIES], related_entities[:MAX_RELATED_ENTITIES]


def _build_entity_block(entities: list[dict]) -> str:
    if not entities:
        return "  (none identified)"
    lines = []
    for e in entities:
        name = e.get("name", "")
        etype = e.get("ent_type", "OTHER")
        lines.append(f"  • {name} [{etype}]")
    return "\n".join(lines)


def _build_evidence_block(chunk_indices: list[int]) -> str:
    lines = []
    for i, idx in enumerate(chunk_indices, 1):
        text = _chunks[idx]["text"][:SNIPPET_CHARS].replace("\n", " ").strip()
        lines.append(f"  {i}. {text}...")
    return "\n".join(lines) if lines else "  (no passages retrieved)"


def run_graphrag(
    question: str,
    question_id: str = "",
    top_k: int = 5,
) -> QueryResult:
    """
    Run GraphRAG pipeline: FAISS → entity graph expansion → compact prompt → Groq.

    Returns QueryResult with pipeline="graphrag".
    Prompt tokens are typically 60-70% lower than Basic RAG.
    """
    # Step 1: FAISS retrieval
    q_emb = _embedder.encode([question], normalize_embeddings=True).astype("float32")
    _, ids = _index.search(q_emb, top_k)
    chunk_indices = [int(i) for i in ids[0] if i >= 0]
    chunk_ids = [f"chunk_{i}" for i in chunk_indices]

    # Step 2: Entity graph traversal
    direct_entities, related_entities = _get_entities_for_chunks(chunk_ids)

    # Step 3: Build compact prompt
    direct_block = _build_entity_block(direct_entities)
    related_block = _build_entity_block(related_entities)
    evidence_block = _build_evidence_block(chunk_indices)

    prompt = GRAPHRAG_PROMPT_TEMPLATE.format(
        question=question,
        direct_entity_block=direct_block,
        related_entity_block=related_block,
        evidence_block=evidence_block,
    )

    # Step 4: LLM generation
    t0 = time.time()
    answer, prompt_tokens, completion_tokens = llm_generate(prompt, GRAPHRAG_SYSTEM_PROMPT)
    latency = time.time() - t0

    time.sleep(INTER_CALL_SLEEP)

    retrieved_context = (
        f"Direct entities: {[e['name'] for e in direct_entities]}\n"
        f"Related entities: {[e['name'] for e in related_entities]}\n"
        f"Chunks: {chunk_ids}"
    )

    return QueryResult(
        pipeline="graphrag",
        question_id=question_id,
        question=question,
        answer=answer,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        latency_s=latency,
        retrieved_context=retrieved_context,
    )
