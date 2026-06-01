"""Smoke test for Pipeline 2: Basic RAG (5 questions)."""
import json
import sys
sys.path.insert(0, ".")
from pipelines.pipeline2_basic_rag import run_basic_rag

eval_qs = [json.loads(l) for l in open("data/eval_questions.jsonl")][:5]

print("=" * 60)
print("PIPELINE 2: BASIC RAG  --  Smoke Test (5 questions)")
print("=" * 60)

for q in eval_qs:
    result = run_basic_rag(q["question"], q["question_id"])
    print(f"\nQ:  {q['question'][:80]}...")
    print(f"A:  {result.answer[:150]}...")
    print(f"GT: {q['final_decision']}")
    print(f"Tokens: {result.total_tokens} (prompt={result.prompt_tokens}, completion={result.completion_tokens})")
    print(f"Latency: {result.latency_s:.2f}s  |  Cost: ${result.cost_usd:.6f}")
    print(f"Context preview: {result.retrieved_context[:120]}...")
    print("-" * 40)
