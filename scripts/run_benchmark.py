"""Run the full benchmark across all three pipelines.

Usage:
  python scripts/run_benchmark.py --n 20          # quick smoke run
  python scripts/run_benchmark.py --n 100         # medium run
  python scripts/run_benchmark.py --n 500 --final # full benchmark

Output:
  results/benchmark_<timestamp>.csv
  results/benchmark_<timestamp>_summary.txt
"""
import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime

sys.path.insert(0, ".")

from pipelines.pipeline1_llm_only import run_llm_only
from pipelines.pipeline2_basic_rag import run_basic_rag
from pipelines.pipeline3_graphrag import run_graphrag
from evaluation.llm_judge import judge_answer
from evaluation.bertscore_eval import compute_bertscore
from evaluation.token_counter import summarize_metrics, compute_token_savings

PIPELINE_NAMES = ["llm_only", "basic_rag", "graphrag"]
CSV_FIELDS = [
    "pipeline", "question_id", "question", "answer",
    "prompt_tokens", "completion_tokens", "total_tokens",
    "latency_s", "cost_usd", "judge_verdict", "bertscore_f1",
]


def run_question(q: dict) -> list[dict]:
    """Run all three pipelines on a single question. Returns list of 3 result dicts."""
    qid = str(q["question_id"])
    question = q["question"]
    results = []

    for runner, name in [
        (run_llm_only, "llm_only"),
        (run_basic_rag, "basic_rag"),
        (run_graphrag, "graphrag"),
    ]:
        try:
            r = runner(question, qid).to_dict()
        except Exception as e:
            print(f"  [ERROR] {name} failed on {qid}: {e}")
            r = {
                "pipeline": name, "question_id": qid, "question": question,
                "answer": f"ERROR: {e}", "prompt_tokens": 0, "completion_tokens": 0,
                "total_tokens": 0, "latency_s": 0.0, "cost_usd": 0.0,
                "retrieved_context": "",
            }
        results.append(r)
        time.sleep(1)  # brief pause between pipelines

    return results


def add_judge_verdicts(results: list[dict], eval_lookup: dict) -> None:
    """Attach judge_verdict in-place to each result dict."""
    for r in results:
        gt = eval_lookup.get(str(r["question_id"]), {})
        reference = gt.get("long_answer", "")
        r["judge_verdict"] = judge_answer(r["question"], reference, r["answer"])
        time.sleep(1)  # rate-limit protection for judge API


def add_bertscore(all_results: list[dict], eval_lookup: dict) -> None:
    """Attach bertscore_f1 in-place, computed per pipeline to avoid mixing."""
    for pipeline_name in PIPELINE_NAMES:
        p_results = [r for r in all_results if r["pipeline"] == pipeline_name]
        if not p_results:
            continue

        candidates = [r["answer"] for r in p_results]
        references = [
            eval_lookup.get(str(r["question_id"]), {}).get("long_answer", "")
            for r in p_results
        ]

        # Skip if any reference is missing
        if not any(references):
            for r in p_results:
                r["bertscore_f1"] = 0.0
            continue

        try:
            bs = compute_bertscore(candidates, references)
            for r, f1 in zip(p_results, bs["f1_scores"]):
                r["bertscore_f1"] = round(f1, 4)
        except Exception as e:
            print(f"  [bertscore] failed for {pipeline_name}: {e}")
            for r in p_results:
                r["bertscore_f1"] = 0.0


def print_summary(all_results: list[dict], output_path: str) -> str:
    lines = []
    lines.append("=" * 65)
    lines.append(f"BENCHMARK COMPLETE -- {output_path}")
    lines.append("=" * 65)

    pipeline_metrics = {}
    for pipeline_name in PIPELINE_NAMES:
        p_results = [r for r in all_results if r["pipeline"] == pipeline_name]
        if not p_results:
            continue

        metrics = summarize_metrics(p_results)
        pass_rate = (
            sum(1 for r in p_results if r.get("judge_verdict") == "PASS")
            / len(p_results) * 100
        )
        avg_bert = sum(r.get("bertscore_f1", 0.0) for r in p_results) / len(p_results)
        pipeline_metrics[pipeline_name] = metrics
        pipeline_metrics[pipeline_name]["pass_rate"] = pass_rate
        pipeline_metrics[pipeline_name]["avg_bertscore_f1"] = avg_bert

        lines.append(f"\n{pipeline_name}:")
        lines.append(f"  Avg prompt tokens  : {metrics['avg_prompt_tokens']:.0f}")
        lines.append(f"  Avg total tokens   : {metrics['avg_total_tokens']:.0f}")
        lines.append(f"  Avg latency        : {metrics['avg_latency_s']:.2f}s")
        lines.append(f"  P95 latency        : {metrics['p95_latency_s']:.2f}s")
        lines.append(f"  Total cost         : ${metrics['total_cost_usd']:.4f}")
        lines.append(f"  Judge PASS rate    : {pass_rate:.1f}%")
        lines.append(f"  BERTScore F1 (avg) : {avg_bert:.4f}")

    # Token savings headline — measured on PROMPT tokens (the context GraphRAG sends to LLM)
    if "basic_rag" in pipeline_metrics and "graphrag" in pipeline_metrics:
        prompt_savings = compute_token_savings(
            pipeline_metrics["basic_rag"]["avg_prompt_tokens"],
            pipeline_metrics["graphrag"]["avg_prompt_tokens"],
        )
        total_savings = compute_token_savings(
            pipeline_metrics["basic_rag"]["avg_total_tokens"],
            pipeline_metrics["graphrag"]["avg_total_tokens"],
        )
        lines.append(f"\n>>> GraphRAG prompt token reduction vs Basic RAG: {prompt_savings:.1f}%")
        lines.append(f">>> GraphRAG total token reduction vs Basic RAG:  {total_savings:.1f}%")

    summary = "\n".join(lines)
    print(summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Run GraphRAG benchmark across all pipelines")
    parser.add_argument("--n", type=int, default=20, help="Number of questions (default: 20)")
    parser.add_argument("--final", action="store_true", help="Final benchmark: force n=500")
    parser.add_argument("--skip-bertscore", action="store_true", help="Skip BERTScore (faster)")
    args = parser.parse_args()

    n = 500 if args.final else args.n

    # Load eval questions
    with open("data/eval_questions.jsonl", encoding="utf-8") as f:
        eval_qs = [json.loads(line) for line in f][:n]
    eval_lookup = {str(q["question_id"]): q for q in eval_qs}

    print(f"Running benchmark on {len(eval_qs)} questions ({len(PIPELINE_NAMES)} pipelines each)...")
    print(f"Estimated time: ~{len(eval_qs) * 0.5:.0f}–{len(eval_qs) * 1.5:.0f} minutes\n")

    os.makedirs("results", exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = f"results/benchmark_{timestamp}.csv"
    summary_path = f"results/benchmark_{timestamp}_summary.txt"

    all_results = []
    start = time.time()

    for i, q in enumerate(eval_qs):
        q_preview = q['question'][:70].encode('ascii', 'replace').decode()
        print(f"[{i+1:3d}/{len(eval_qs)}] {q_preview}...")
        question_results = run_question(q)

        # Judge: rule-based first, LLM fallback only for UNCLEAR answers
        for r in question_results:
            gt = eval_lookup.get(str(r["question_id"]), {})
            r["judge_verdict"] = judge_answer(
                r["question"],
                gt.get("long_answer", ""),
                r["answer"],
                final_decision=gt.get("final_decision", ""),
                use_llm_fallback=True,
            )
            r["bertscore_f1"] = 0.0  # filled in batch below

        all_results.extend(question_results)

        if (i + 1) % 10 == 0:
            elapsed = (time.time() - start) / 60
            print(f"  -- {i+1}/{len(eval_qs)} done in {elapsed:.1f}m --")

    # BERTScore batch computation (much faster than per-question)
    if not args.skip_bertscore:
        print("\nComputing BERTScore (batch)...")
        add_bertscore(all_results, eval_lookup)

    # Write CSV
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_results)

    # Print + save summary
    summary = print_summary(all_results, output_path)
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(summary)

    print(f"\nResults : {output_path}")
    print(f"Summary : {summary_path}")


if __name__ == "__main__":
    main()
