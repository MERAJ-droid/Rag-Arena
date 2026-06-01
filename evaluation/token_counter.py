"""Token counting and cost calculation utilities."""
import tiktoken

enc = tiktoken.get_encoding("cl100k_base")

# Groq free tier — cost is $0. Update these if you switch to a paid provider.
PRICE_INPUT_PER_1M = 0.0
PRICE_OUTPUT_PER_1M = 0.0


def count_tokens(text: str) -> int:
    return len(enc.encode(text))


def calculate_cost(prompt_tokens: int, completion_tokens: int) -> float:
    return (
        prompt_tokens * PRICE_INPUT_PER_1M
        + completion_tokens * PRICE_OUTPUT_PER_1M
    ) / 1_000_000


def compute_token_savings(basic_rag_tokens: float, graphrag_tokens: float) -> float:
    """Percentage token reduction: GraphRAG vs Basic RAG."""
    if basic_rag_tokens == 0:
        return 0.0
    return (basic_rag_tokens - graphrag_tokens) / basic_rag_tokens * 100


def summarize_metrics(results: list[dict]) -> dict:
    """Compute aggregate metrics for a list of per-query result dicts."""
    if not results:
        return {}

    n = len(results)
    total_prompt = sum(r["prompt_tokens"] for r in results)
    total_completion = sum(r["completion_tokens"] for r in results)
    total_tokens = sum(r["total_tokens"] for r in results)
    total_cost = sum(r.get("cost_usd", 0.0) for r in results)
    latencies = sorted(r["latency_s"] for r in results)

    return {
        "n_queries": n,
        "avg_prompt_tokens": total_prompt / n,
        "avg_completion_tokens": total_completion / n,
        "avg_total_tokens": total_tokens / n,
        "total_cost_usd": total_cost,
        "avg_cost_per_query": total_cost / n,
        "avg_latency_s": sum(latencies) / n,
        "p50_latency_s": latencies[n // 2],
        "p95_latency_s": latencies[int(n * 0.95)],
    }
