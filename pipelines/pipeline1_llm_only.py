"""Pipeline 1: LLM-Only baseline. No retrieval, pure parametric knowledge."""
import time
from .common import QueryResult, llm_generate, INTER_CALL_SLEEP

SYSTEM_PROMPT = (
    "You are a biomedical research expert. Answer questions concisely and accurately. "
    "For yes/no questions, begin your answer with Yes, No, or Maybe."
)


def run_llm_only(question: str, question_id: str = "") -> QueryResult:
    """Run a question through the LLM with no retrieval context."""
    prompt = f"Answer this biomedical research question concisely:\n\n{question}"

    t0 = time.time()
    answer, prompt_tokens, completion_tokens = llm_generate(prompt, SYSTEM_PROMPT)
    latency = time.time() - t0

    time.sleep(INTER_CALL_SLEEP)

    return QueryResult(
        pipeline="llm_only",
        question_id=question_id,
        question=question,
        answer=answer,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        latency_s=latency,
    )
