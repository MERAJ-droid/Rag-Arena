"""Smoke test for Pipeline 1: LLM-Only (5 questions)."""
import json
import sys
sys.path.insert(0, ".")
from pipelines.pipeline1_llm_only import run_llm_only

eval_qs = [json.loads(l) for l in open("data/eval_questions.jsonl")][:5]

print("=" * 60)
print("PIPELINE 1: LLM-ONLY  --  Smoke Test (5 questions)")
print("=" * 60)

for q in eval_qs:
    result = run_llm_only(q["question"], q["question_id"])
    print(f"\nQ:  {q['question'][:80]}...")
    print(f"A:  {result.answer[:150]}...")
    print(f"GT: {q['final_decision']}")
    print(f"Tokens: {result.total_tokens} (prompt={result.prompt_tokens}, completion={result.completion_tokens})")
    print(f"Latency: {result.latency_s:.2f}s  |  Cost: ${result.cost_usd:.6f}")
    print("-" * 40)
