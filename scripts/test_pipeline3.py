"""Smoke test for Pipeline 3 (GraphRAG) — 5 questions.

Usage:
    cd <project_root>
    python scripts/test_pipeline3.py

Prerequisites:
    - data/entity_cache.jsonl  (from extract_entities_cache.py)
    - data/chunk_entities.json  )
    - data/entity_attrs.json    } (from ingest_tg_graphrag.py)
    - data/entity_cooccurs.json )

Expected output:
    - Prompt tokens: ~350-700 (vs Basic RAG ~1,500-2,500)
    - Answers grounded in biomedical entities
    - Each question completes in 1-3 seconds
"""
import json
import sys
sys.path.insert(0, ".")

from pipelines.pipeline3_graphrag import run_graphrag

# Quick readiness check
import os
DATA_DIR = "data"
required = [
    "chunk_entities.json",
    "entity_attrs.json",
    "entity_cooccurs.json",
]
missing = [f for f in required if not os.path.exists(os.path.join(DATA_DIR, f))]
if missing:
    print("❌ Missing cache files (run ingest_tg_graphrag.py first):")
    for f in missing:
        print(f"   data/{f}")
    sys.exit(1)

# Load eval questions
eval_qs = [json.loads(l) for l in open("data/eval_questions.jsonl")][:5]

print("=" * 65)
print("PIPELINE 3: GRAPHRAG — Smoke Test (5 questions)")
print("=" * 65)

total_prompt = 0
total_completion = 0
correct = 0

for i, q in enumerate(eval_qs, 1):
    qid = str(q["question_id"])
    question = q["question"]
    gt = q["final_decision"]

    result = run_graphrag(question, qid)

    total_prompt += result.prompt_tokens
    total_completion += result.completion_tokens
    answer_lower = result.answer.lower()
    pred = "yes" if answer_lower.startswith("yes") else ("no" if answer_lower.startswith("no") else "maybe")
    is_correct = pred == gt.lower()
    if is_correct:
        correct += 1

    print(f"\nQ{i}: {question[:75]}...")
    print(f"  Answer:  {result.answer[:120]}")
    print(f"  GT: {gt:5s}  |  Pred: {pred:5s}  |  {'✅' if is_correct else '❌'}")
    print(f"  Tokens:  {result.prompt_tokens} prompt + {result.completion_tokens} completion = {result.total_tokens} total")
    print(f"  Latency: {result.latency_s:.2f}s")
    print(f"  Context: {result.retrieved_context[:120]}")

print("\n" + "=" * 65)
print("SUMMARY")
print("=" * 65)
print(f"  Accuracy:            {correct}/5")
print(f"  Avg prompt tokens:   {total_prompt // 5:,}")
print(f"  Avg completion:      {total_completion // 5:,}")
print(f"  Avg total tokens:    {(total_prompt + total_completion) // 5:,}")
print()
print("Pipeline 3 smoke test complete.")
print("If prompt tokens < 800, GraphRAG is achieving token reduction.")
print("Run scripts/compare_all_three.py for the full three-way comparison.")
