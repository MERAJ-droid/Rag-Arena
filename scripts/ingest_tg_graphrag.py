"""Ingest corpus into TigerGraph and export local entity caches.

What this script does:
  1. Loads FAISS chunk metadata (doc_id, text per chunk — indexed 0..N)
  2. Loads entity_cache.jsonl (entities extracted for labeled docs)
  3. Upserts to TigerGraph:
       - Document vertices (7,000 docs)
       - Chunk vertices (7,474 chunks)
       - Entity vertices (from labeled docs)
       - CONTAINS edges (Document ->Chunk)
       - MENTIONS edges (Chunk ->Entity)
       - CO_OCCURS edges (Entity <->Entity, weight = co-mention count)
  4. Writes local cache files for fast benchmarking (no TG calls at query time):
       - data/chunk_entities.json    {chunk_id ->[entity_id, ...]}
       - data/entity_attrs.json      {entity_id ->{name, type}}
       - data/entity_cooccurs.json   {entity_id ->[co_entity_id, ...]}

Usage:
    cd <project_root>
    python scripts/ingest_tg_graphrag.py

Prerequisites:
    - scripts/setup_tg_schema.py must have been run
    - data/entity_cache.jsonl must exist (run extract_entities_cache.py first)
    - data/faiss_index.faiss.meta must exist (built by build_faiss_index.py)
"""
import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from itertools import combinations

sys.path.insert(0, ".")
from scripts.tg_connect import get_conn

DATA_DIR = "data"
FAISS_META = os.path.join(DATA_DIR, "faiss_index.faiss.meta")
CORPUS_PATH = os.path.join(DATA_DIR, "corpus.jsonl")
ENTITY_CACHE = os.path.join(DATA_DIR, "entity_cache.jsonl")
CORPUS_GRAPHRAG = os.path.join(DATA_DIR, "corpus_graphrag.jsonl")

# Local cache outputs
CHUNK_ENTITIES_PATH = os.path.join(DATA_DIR, "chunk_entities.json")
ENTITY_ATTRS_PATH = os.path.join(DATA_DIR, "entity_attrs.json")
ENTITY_COOCCURS_PATH = os.path.join(DATA_DIR, "entity_cooccurs.json")

BATCH_SIZE = 500  # vertices/edges per TigerGraph upsert call


def eid(name: str) -> str:
    """Stable entity ID from normalized name."""
    return "ent_" + hashlib.md5(name.lower().strip().encode()).hexdigest()[:12]


def chunks_list(n: int, size: int):
    """Yield successive size-chunks from range(0, n)."""
    for i in range(0, n, size):
        yield list(range(i, min(i + size, n)))


def upsert_in_batches(conn, vertex_type: str, vertices: list[tuple]):
    """Upsert list of (id, attr_dict) tuples in batches."""
    total = len(vertices)
    done = 0
    for i in range(0, total, BATCH_SIZE):
        batch = vertices[i: i + BATCH_SIZE]
        conn.upsertVertices(vertex_type, [(v[0], v[1]) for v in batch])
        done += len(batch)
        print(f"    {done}/{total}", end="\r")
    print(f"    {total}/{total} ✓")


def upsert_edges_batches(conn, src_type: str, edge_type: str, tgt_type: str, edges: list[tuple]):
    """Upsert list of (src_id, tgt_id, attr_dict) tuples in batches."""
    total = len(edges)
    done = 0
    for i in range(0, total, BATCH_SIZE):
        batch = edges[i: i + BATCH_SIZE]
        conn.upsertEdges(src_type, edge_type, tgt_type, [(e[0], e[1], e[2]) for e in batch])
        done += len(batch)
        print(f"    {done}/{total}", end="\r")
    print(f"    {total}/{total} ✓")


def main():
    print("=== Phase 4: TigerGraph GraphRAG Ingestion ===\n")

    # ── Load data ──────────────────────────────────────────────────────────────
    print("Loading FAISS chunk metadata...")
    chunks = json.load(open(FAISS_META, encoding="utf-8"))
    print(f"  {len(chunks):,} chunks (FAISS indices 0..{len(chunks)-1})")

    print("Loading corpus docs...")
    corpus_docs = {d["doc_id"]: d for d in
                   (json.loads(l) for l in open(CORPUS_PATH, encoding="utf-8"))}
    print(f"  {len(corpus_docs):,} docs")

    print("Loading corpus_graphrag for titles/sources...")
    graphrag_docs = {d["metadata"]["doc_id"]: d for d in
                     (json.loads(l) for l in open(CORPUS_GRAPHRAG, encoding="utf-8"))}

    print("Loading entity cache...")
    entity_cache: dict[str, list] = {}
    if os.path.exists(ENTITY_CACHE):
        for line in open(ENTITY_CACHE, encoding="utf-8"):
            e = json.loads(line)
            entity_cache[e["doc_id"]] = e["entities"]
    print(f"  {len(entity_cache):,} docs with entity data")

    # ── Build in-memory structures ────────────────────────────────────────────
    print("\nBuilding graph structures...")

    # chunk_id ->entities for that doc
    # chunk_id = f"chunk_{faiss_index}"
    # entities come from doc-level extraction (all chunks of a doc share same entities)
    chunk_entity_map: dict[str, list[str]] = defaultdict(list)  # chunk_id ->[entity_id]
    entity_attrs: dict[str, dict] = {}  # entity_id ->{name, type}
    cooccur_counts: dict[tuple, float] = defaultdict(float)  # (eid1, eid2) ->weight

    # Build doc ->chunk_ids index
    doc_chunks: dict[str, list[int]] = defaultdict(list)
    for idx, chunk in enumerate(chunks):
        doc_chunks[chunk["doc_id"]].append(idx)

    # Process entities
    for doc_id, entities in entity_cache.items():
        if not entities:
            continue
        chunk_idxs = doc_chunks.get(doc_id, [])
        if not chunk_idxs:
            continue

        ent_ids = []
        for ent in entities:
            name = ent.get("name", "").strip().lower()
            etype = ent.get("type", "OTHER")
            if not name:
                continue
            e_id = eid(name)
            entity_attrs[e_id] = {"name": name, "ent_type": etype}
            ent_ids.append(e_id)

        # All chunks in the doc mention all entities (doc-level extraction)
        for idx in chunk_idxs:
            cid = f"chunk_{idx}"
            chunk_entity_map[cid].extend(ent_ids)

        # CO_OCCURS: every pair of entities in same doc
        for e1, e2 in combinations(set(ent_ids), 2):
            key = tuple(sorted([e1, e2]))
            cooccur_counts[key] += 1.0

    print(f"  Entities: {len(entity_attrs):,}")
    print(f"  Chunks with entity data: {len(chunk_entity_map):,}")
    print(f"  CO_OCCURS pairs: {len(cooccur_counts):,}")

    # ── Connect to TigerGraph ─────────────────────────────────────────────────
    print("\nConnecting to TigerGraph Savanna...")
    conn = get_conn()
    print(f"  Connected to graph: {conn.graphname}")

    # ── Upsert Documents ──────────────────────────────────────────────────────
    print("\n[1/6] Upserting Document vertices...")
    doc_verts = []
    for doc_id, gr_doc in graphrag_docs.items():
        doc_verts.append((doc_id, {
            "title": gr_doc["metadata"].get("title", "")[:500],
            "source": gr_doc["metadata"].get("source", ""),
        }))
    upsert_in_batches(conn, "Document", doc_verts)

    # ── Upsert Chunks ─────────────────────────────────────────────────────────
    print("\n[2/6] Upserting Chunk vertices...")
    chunk_verts = []
    for idx, chunk in enumerate(chunks):
        cid = f"chunk_{idx}"
        snippet = chunk["text"][:250].replace("\n", " ")
        chunk_verts.append((cid, {
            "doc_id": chunk["doc_id"],
            "chunk_snippet": snippet,
        }))
    upsert_in_batches(conn, "Chunk", chunk_verts)

    # ── Upsert Entities ───────────────────────────────────────────────────────
    print("\n[3/6] Upserting Entity vertices...")
    ent_verts = [(e_id, {"name": attrs["name"], "ent_type": attrs["ent_type"]})
                 for e_id, attrs in entity_attrs.items()]
    upsert_in_batches(conn, "Entity", ent_verts)

    # ── Upsert CONTAINS edges (Document ->Chunk) ──────────────────────────────
    print("\n[4/6] Upserting CONTAINS edges (Document ->Chunk)...")
    contains_edges = []
    for idx, chunk in enumerate(chunks):
        cid = f"chunk_{idx}"
        contains_edges.append((chunk["doc_id"], cid, {}))
    upsert_edges_batches(conn, "Document", "CONTAINS", "Chunk", contains_edges)

    # ── Upsert MENTIONS edges (Chunk ->Entity) ────────────────────────────────
    print("\n[5/6] Upserting MENTIONS edges (Chunk ->Entity)...")
    mentions_edges = []
    for cid, ent_ids in chunk_entity_map.items():
        for e_id in set(ent_ids):
            mentions_edges.append((cid, e_id, {}))
    upsert_edges_batches(conn, "Chunk", "MENTIONS", "Entity", mentions_edges)

    # ── Upsert CO_OCCURS edges (Entity <->Entity) ──────────────────────────────
    print("\n[6/6] Upserting CO_OCCURS edges (Entity <->Entity)...")
    co_edges = [(e1, e2, {"weight": w}) for (e1, e2), w in cooccur_counts.items()]
    upsert_edges_batches(conn, "Entity", "CO_OCCURS", "Entity", co_edges)

    # ── Verify ────────────────────────────────────────────────────────────────
    print("\n=== TigerGraph Vertex Counts ===")
    try:
        counts = conn.getVertexCount("*")
        for vtype, count in counts.items():
            print(f"  {vtype}: {count:,}")
    except Exception as e:
        print(f"  (Could not retrieve counts: {e})")

    # ── Export local caches ───────────────────────────────────────────────────
    print("\n=== Exporting local caches for fast benchmarking ===")

    # chunk_entities: {chunk_id ->[entity_id, ...]} (deduplicated)
    chunk_entities_export = {cid: list(set(eids)) for cid, eids in chunk_entity_map.items()}
    with open(CHUNK_ENTITIES_PATH, "w", encoding="utf-8") as f:
        json.dump(chunk_entities_export, f)
    print(f"  [OK] {CHUNK_ENTITIES_PATH} ({len(chunk_entities_export):,} chunks)")

    # entity_attrs: {entity_id ->{name, type}}
    with open(ENTITY_ATTRS_PATH, "w", encoding="utf-8") as f:
        json.dump(entity_attrs, f)
    print(f"  [OK] {ENTITY_ATTRS_PATH} ({len(entity_attrs):,} entities)")

    # entity_cooccurs: {entity_id ->[co_entity_id, ...]} sorted by weight desc
    cooccur_adj: dict[str, list] = defaultdict(list)
    for (e1, e2), w in sorted(cooccur_counts.items(), key=lambda x: -x[1]):
        cooccur_adj[e1].append(e2)
        cooccur_adj[e2].append(e1)
    with open(ENTITY_COOCCURS_PATH, "w", encoding="utf-8") as f:
        json.dump(dict(cooccur_adj), f)
    print(f"  [OK] {ENTITY_COOCCURS_PATH} ({len(cooccur_adj):,} entities with co-occurrences)")

    print("\n[OK] Ingestion complete!")
    print("Next step: python scripts/test_pipeline3.py")


if __name__ == "__main__":
    main()
