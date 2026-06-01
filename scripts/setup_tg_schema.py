"""Create TigerGraph schema and graph for GraphRAG. Run once before ingestion.

Schema:
  Vertices:  Document, Chunk, Entity
  Edges:     CONTAINS (Document→Chunk), MENTIONS (Chunk→Entity), CO_OCCURS (Entity↔Entity)
  Graph:     GraphRAG_Pubmed

Safe to re-run — skips elements that already exist.
"""
import sys
sys.path.insert(0, ".")
from scripts.tg_connect import get_conn, TG_GRAPHNAME

print("Connecting to TigerGraph Savanna...")
# Connect without a graph — schema ops run in USE GLOBAL context
conn = get_conn(graphname="")
print(f"  Connected. Target graph: {TG_GRAPHNAME}\n")


def run_gsql(label: str, stmt: str) -> bool:
    """Execute a single GSQL statement. Returns True if successful (or already exists)."""
    try:
        result = conn.gsql(stmt)
        if isinstance(result, str):
            out = result.lower()
        else:
            out = str(result).lower()
        if "fail" in out and "already exist" not in out:
            print(f"  [WARN] {label}: {result}")
            return False
        print(f"  [OK] {label}")
        return True
    except Exception as e:
        msg = str(e).lower()
        if "already exist" in msg or "already defined" in msg:
            print(f"  [SKIP] {label} — already exists")
            return True
        print(f"  [FAIL] {label}: {e}")
        return False


print("=== Step 1: Create vertex types ===")
run_gsql("Vertex: Document", (
    'CREATE VERTEX Document '
    '(PRIMARY_ID doc_id STRING, title STRING DEFAULT "", source STRING DEFAULT "") '
    'WITH primary_id_as_attribute="TRUE"'
))
run_gsql("Vertex: Chunk", (
    'CREATE VERTEX Chunk '
    '(PRIMARY_ID chunk_id STRING, doc_id STRING DEFAULT "", '
    'chunk_snippet STRING DEFAULT "") '
    'WITH primary_id_as_attribute="TRUE"'
))
run_gsql("Vertex: Entity", (
    'CREATE VERTEX Entity '
    '(PRIMARY_ID entity_id STRING, name STRING DEFAULT "", '
    'ent_type STRING DEFAULT "") '
    'WITH primary_id_as_attribute="TRUE"'
))

print("\n=== Step 2: Create edge types ===")
run_gsql("Edge: CONTAINS", (
    "CREATE DIRECTED EDGE CONTAINS (FROM Document, TO Chunk)"
))
run_gsql("Edge: MENTIONS", (
    "CREATE DIRECTED EDGE MENTIONS (FROM Chunk, TO Entity)"
))
run_gsql("Edge: CO_OCCURS", (
    "CREATE UNDIRECTED EDGE CO_OCCURS "
    "(FROM Entity, TO Entity, weight FLOAT DEFAULT 1.0)"
))

print(f"\n=== Step 3: Create graph {TG_GRAPHNAME} ===")
run_gsql(f"Graph: {TG_GRAPHNAME}", (
    f"CREATE GRAPH {TG_GRAPHNAME} "
    "(Document, Chunk, Entity, CONTAINS, MENTIONS, CO_OCCURS)"
))

print("\n=== Verification ===")
try:
    conn2 = get_conn()  # reconnect with the new graph
    stats = conn2.getVertexCount("*")
    print(f"  Graph accessible. Vertex counts: {stats}")
    print("\nSchema setup complete. Proceed to extract_entities_cache.py then ingest_tg_graphrag.py")
except Exception as e:
    print(f"  [WARN] Could not verify graph access: {e}")
    print("  This may be OK if the graph was just created — try running verify_env.py")
