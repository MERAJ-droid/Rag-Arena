"""Convert corpus.jsonl to GraphRAG ingestion format."""
import json
import os

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")

input_path = os.path.join(DATA_DIR, "corpus.jsonl")
output_path = os.path.join(DATA_DIR, "corpus_graphrag.jsonl")

docs = [json.loads(line) for line in open(input_path, encoding="utf-8")]

with open(output_path, "w", encoding="utf-8") as f:
    for doc in docs:
        text = f"Title/Question: {doc['question']}\n\nAbstract: {doc['abstract']}"
        graphrag_doc = {
            "text": text,
            "metadata": {
                "source": f"PubMed:{doc['pubid']}",
                "doc_id": doc["doc_id"],
                "title": doc["question"],
            }
        }
        f.write(json.dumps(graphrag_doc) + "\n")

print(f"✅ Converted {len(docs)} docs to GraphRAG format: {output_path}")
print(f"   ⚠️  VERIFY format matches graphrag/docs/data/tg_tutorials.jsonl schema before ingestion!")
