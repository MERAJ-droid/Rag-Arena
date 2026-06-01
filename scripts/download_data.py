"""Download and prepare PubMedQA datasets for the hackathon."""
import json
import os
from datasets import load_dataset
from tqdm import tqdm

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
os.makedirs(DATA_DIR, exist_ok=True)

print("=" * 60)
print("Step 1: Downloading PQA-Artificial (corpus)...")
print("=" * 60)
corpus = load_dataset("qiaojin/PubMedQA", "pqa_artificial", split="train")
print(f"  Total abstracts available: {len(corpus):,}")

print("\nStep 2: Downloading PQA-Labeled (eval set)...")
eval_set = load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train")
print(f"  Total eval questions: {len(eval_set):,}")

print("\nStep 3: Saving corpus...")
# PQA-Labeled source abstracts are included so retrieval pipelines can find them.
# Ground-truth labels/answers are stripped here — they only exist in eval_questions.jsonl.
CORPUS_SIZE = 6000  # PQA-Artificial background abstracts

corpus_path = os.path.join(DATA_DIR, "corpus.jsonl")
written_pubids = set()

with open(corpus_path, "w", encoding="utf-8") as f:
    # Part A: eval source abstracts (the documents that CAN answer the eval questions)
    print("  Part A: adding PQA-Labeled source abstracts to corpus (no labels/answers)...")
    for row in tqdm(eval_set):
        abstract_text = " ".join(row["context"]["contexts"])
        doc = {
            "doc_id": f"pubmed_labeled_{row['pubid']}",
            "pubid": str(row["pubid"]),
            "question": row["question"],   # research question as title
            "abstract": abstract_text,
            "labels": [],
            "meshes": row["context"].get("meshes", []),
            "long_answer": "",             # stripped — model must not see ground truth
            "final_decision": "",          # stripped
        }
        f.write(json.dumps(doc) + "\n")
        written_pubids.add(str(row["pubid"]))

    # Part B: PQA-Artificial abstracts for background noise / broader context
    print(f"  Part B: adding {CORPUS_SIZE} PQA-Artificial abstracts for background...")
    added = 0
    for row in tqdm(corpus):
        if added >= CORPUS_SIZE:
            break
        if str(row["pubid"]) in written_pubids:
            continue
        doc = {
            "doc_id": f"pubmed_{row['pubid']}",
            "pubid": str(row["pubid"]),
            "question": row["question"],
            "abstract": " ".join(row["context"]["contexts"]),
            "labels": row["context"]["labels"],
            "meshes": row["context"].get("meshes", []),
            "long_answer": row["long_answer"],
            "final_decision": row["final_decision"],
        }
        f.write(json.dumps(doc) + "\n")
        added += 1

total_docs = len(written_pubids) + added
print(f"  Corpus saved: {total_docs} docs ({len(written_pubids)} labeled + {added} artificial) -> {corpus_path}")

print("\nStep 4: Saving eval questions...")
eval_path = os.path.join(DATA_DIR, "eval_questions.jsonl")
with open(eval_path, "w", encoding="utf-8") as f:
    for row in tqdm(eval_set):
        q = {
            "question_id": str(row["pubid"]),
            "question": row["question"],
            "context": " ".join(row["context"]["contexts"]),
            "long_answer": row["long_answer"],
            "final_decision": row["final_decision"],  # yes/no/maybe
        }
        f.write(json.dumps(q) + "\n")
print(f"  Saved {len(eval_set)} questions to {eval_path}")

print("\nDataset download complete!")
