"""Extract biomedical entities from labeled corpus docs using Groq.

Only processes docs with doc_id containing '_labeled_' (the 1,000 PQA-Labeled source
abstracts). The 6,000 PQA-Artificial distractor docs are skipped — they don't need
entity extraction because the eval questions are answered by the labeled docs.

Output:
    data/entity_cache.jsonl  — one line per doc: {doc_id, entities: [{name, type}]}

Resumable: skips doc_ids already present in entity_cache.jsonl.
Rate: ~2s per call → ~33 minutes for 1,000 docs.

Usage:
    cd <project_root>
    python scripts/extract_entities_cache.py
"""
import json
import os
import re
import sys
import time

sys.path.insert(0, ".")
from dotenv import load_dotenv
from groq import Groq, RateLimitError

load_dotenv()

DATA_DIR = "data"
CORPUS_PATH = os.path.join(DATA_DIR, "corpus.jsonl")
CACHE_PATH = os.path.join(DATA_DIR, "entity_cache.jsonl")

GROQ_MODEL = "llama-3.1-8b-instant"   # 500k TPD vs 100k for 70B — separate daily quota
INTER_CALL_SLEEP = 2  # seconds — keeps under 30 RPM

_groq = Groq(api_key=os.environ["GROQ_API_KEY"])

EXTRACT_PROMPT = """Extract 4-6 key biomedical entities from this abstract.
Return ONLY JSON: {{"entities":[{{"name":"lowercase name","type":"TYPE"}}]}}
TYPE: DISEASE, GENE, PROTEIN, DRUG, TREATMENT, PHENOTYPE, PATHWAY, ORGANISM, MOLECULE, OTHER

Abstract: {abstract}"""


def extract_entities(abstract: str) -> list[dict]:
    """Call Groq to extract entities. Returns list of {name, type} dicts."""
    prompt = EXTRACT_PROMPT.format(abstract=abstract[:600])  # cap to ~150 tokens
    delay = 30
    for attempt in range(5):
        try:
            resp = _groq.chat.completions.create(
                model=GROQ_MODEL,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=400,
                temperature=0,
            )
            raw = resp.choices[0].message.content.strip()
            # Strip markdown code fences if present
            raw = re.sub(r"^```(?:json)?\s*", "", raw)
            raw = re.sub(r"\s*```$", "", raw)
            data = json.loads(raw)
            return data.get("entities", [])
        except (json.JSONDecodeError, KeyError):
            return []
        except RateLimitError:
            if attempt < 4:
                print(f"    [rate-limit] sleeping {delay}s")
                time.sleep(delay)
                delay = min(delay * 2, 300)
            else:
                raise
        except Exception as e:
            if ("429" in str(e) or "503" in str(e)) and attempt < 4:
                print(f"    [error] sleeping {delay}s: {str(e)[:60]}")
                time.sleep(delay)
                delay = min(delay * 2, 300)
            else:
                print(f"    [skip] extraction failed: {str(e)[:80]}")
                return []
    return []


def main():
    # Load corpus — only labeled docs
    all_docs = [json.loads(l) for l in open(CORPUS_PATH, encoding="utf-8")]
    labeled_docs = [d for d in all_docs if "_labeled_" in d.get("doc_id", "")]
    print(f"Total corpus docs: {len(all_docs)}")
    print(f"Labeled docs (entity extraction targets): {len(labeled_docs)}")

    # Load existing cache
    processed = {}
    if os.path.exists(CACHE_PATH):
        with open(CACHE_PATH, encoding="utf-8") as f:
            for line in f:
                entry = json.loads(line)
                processed[entry["doc_id"]] = entry["entities"]
    print(f"Already cached: {len(processed)} docs")
    print(f"Remaining: {len(labeled_docs) - len(processed)} docs\n")

    remaining = [d for d in labeled_docs if d["doc_id"] not in processed]
    if not remaining:
        print("✅ All labeled docs already extracted. Nothing to do.")
        return

    # Extract and append to cache
    errors = 0
    with open(CACHE_PATH, "a", encoding="utf-8") as out:
        for i, doc in enumerate(remaining):
            doc_id = doc["doc_id"]
            abstract = doc.get("abstract", "")

            if not abstract.strip():
                entities = []
            else:
                entities = extract_entities(abstract)

            entry = {"doc_id": doc_id, "entities": entities}
            out.write(json.dumps(entry) + "\n")
            out.flush()

            n_done = len(processed) + i + 1
            total = len(labeled_docs)
            pct = n_done / total * 100
            print(f"  [{n_done}/{total} {pct:.0f}%] {doc_id} -> {len(entities)} entities")

            if i < len(remaining) - 1:
                time.sleep(INTER_CALL_SLEEP)

    # Summary
    all_entries = [json.loads(l) for l in open(CACHE_PATH, encoding="utf-8")]
    total_entities = sum(len(e["entities"]) for e in all_entries)
    print(f"\n{'=' * 60}")
    print(f"[DONE] Entity cache complete: {len(all_entries)} docs, {total_entities} entities")
    print(f"   Saved to: {CACHE_PATH}")
    print(f"   Errors/empty: {sum(1 for e in all_entries if not e['entities'])}")
    print("\nNext step: python scripts/ingest_tg_graphrag.py")


if __name__ == "__main__":
    main()
