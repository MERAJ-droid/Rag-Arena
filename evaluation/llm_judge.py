"""LLM-as-a-Judge evaluator.

Primary judge: rule-based exact match on PubMedQA final_decision (yes/no/maybe).
This IS the standard PubMedQA evaluation protocol — fast, free, no API calls needed.

Optional LLM judge: provider-rotation (Cerebras -> OpenRouter -> Groq) for
semantic evaluation. Enabled via use_llm_fallback=True.
"""
import os
import re
import time
from dotenv import load_dotenv

load_dotenv()

JUDGE_SYSTEM = (
    "You are a strict biomedical evaluator. "
    "Judge whether a candidate answer is factually consistent with the reference answer. "
    "Reply with exactly one word: PASS or FAIL."
)

JUDGE_PROMPT = """\
Question: {question}
Reference answer: {reference}
Candidate answer: {candidate}

Is the candidate answer factually consistent with the reference? Reply PASS or FAIL only.
Verdict:"""


# ---------------------------------------------------------------------------
# Primary: rule-based PubMedQA judge
# ---------------------------------------------------------------------------

def judge_pubmedqa(answer: str, final_decision: str) -> str:
    """
    Standard PubMedQA evaluation: extract yes/no/maybe from the answer head
    and compare to the gold final_decision label.

    Returns 'PASS', 'FAIL', or 'UNCLEAR' (if no signal found in first 60 chars).
    """
    if not final_decision:
        return "NO_REF"

    decision = final_decision.lower().strip()
    head = answer.lower().strip()[:80]

    if re.search(r"\byes\b", head):
        predicted = "yes"
    elif re.search(r"\bno\b", head):
        predicted = "no"
    elif re.search(r"\bmaybe\b", head) or re.search(r"\bunclear\b", head):
        predicted = "maybe"
    else:
        predicted = None

    if predicted is None:
        return "UNCLEAR"
    return "PASS" if predicted == decision else "FAIL"


# ---------------------------------------------------------------------------
# Optional: LLM judge with provider rotation
# ---------------------------------------------------------------------------

def _build_llm_providers() -> list[dict]:
    """Build available LLM providers from env vars. Skips missing keys."""
    from openai import OpenAI
    providers = []

    # Groq 70B — same model used for generation, different role (judging)
    # Self-grading bias is acceptable here since we only use this for UNCLEAR cases
    if os.environ.get("GROQ_API_KEY"):
        providers.append({
            "name": "groq-70b",
            "client": OpenAI(
                api_key=os.environ["GROQ_API_KEY"],
                base_url="https://api.groq.com/openai/v1",
            ),
            "model": "llama-3.3-70b-versatile",
        })

    if os.environ.get("OPENROUTER_API_KEY"):
        providers.append({
            "name": "openrouter-nemotron",
            "client": OpenAI(
                api_key=os.environ["OPENROUTER_API_KEY"],
                base_url="https://openrouter.ai/api/v1",
            ),
            "model": "nvidia/nemotron-3-super-120b-a12b:free",
        })

    if os.environ.get("GROQ_API_KEY"):
        providers.append({
            "name": "groq-scout",
            "client": OpenAI(
                api_key=os.environ["GROQ_API_KEY"],
                base_url="https://api.groq.com/openai/v1",
            ),
            "model": "meta-llama/llama-4-scout-17b-16e-instruct",
        })

    return providers


_llm_providers: list[dict] | None = None
_current_provider_idx = 0


def _get_providers() -> list[dict]:
    global _llm_providers
    if _llm_providers is None:
        _llm_providers = _build_llm_providers()
    return _llm_providers


def _judge_via_llm(question: str, reference: str, candidate: str) -> str:
    """Try each available provider in order. Returns 'PASS', 'FAIL', or raises."""
    global _current_provider_idx
    providers = _get_providers()

    if not providers:
        raise RuntimeError("No LLM providers configured. Add CEREBRAS_API_KEY or OPENROUTER_API_KEY to .env")

    prompt = JUDGE_PROMPT.format(question=question, reference=reference, candidate=candidate)
    n = len(providers)

    for attempt in range(n):
        p = providers[(_current_provider_idx + attempt) % n]
        try:
            response = p["client"].chat.completions.create(
                model=p["model"],
                messages=[
                    {"role": "system", "content": JUDGE_SYSTEM},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=10,
                temperature=0,
            )
            text = response.choices[0].message.content.strip().upper()
            return "PASS" if "PASS" in text else "FAIL"
        except Exception as e:
            err = str(e).lower()
            if any(x in err for x in ["rate", "limit", "429", "402", "quota"]):
                print(f"  [judge] {p['name']} limited, rotating...")
                _current_provider_idx = (_current_provider_idx + 1) % n
                time.sleep(2)
            else:
                raise

    raise RuntimeError("All judge providers rate-limited")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def judge_answer(
    question: str,
    reference: str,
    candidate: str,
    final_decision: str = "",
    use_llm_fallback: bool = False,
) -> str:
    """
    Judge whether a candidate answer is correct.

    Primary: rule-based PubMedQA judge using final_decision label (fast, free).
    Fallback: LLM judge with provider rotation (only if use_llm_fallback=True
              and rule-based returns UNCLEAR).

    Returns: 'PASS', 'FAIL', 'UNCLEAR', 'NO_REF', or 'ERROR'
    """
    if final_decision:
        verdict = judge_pubmedqa(candidate, final_decision)
        if verdict != "UNCLEAR":
            return verdict

    if not reference or not reference.strip():
        return "NO_REF"

    if not use_llm_fallback:
        return "UNCLEAR"

    try:
        return _judge_via_llm(question, reference, candidate)
    except Exception as e:
        print(f"  [judge] LLM judge failed: {str(e)[:80]}")
        return "ERROR"


def batch_judge(results: list[dict], eval_data: list[dict]) -> list[dict]:
    """
    Judge a batch of results. eval_data must include 'final_decision' and 'long_answer'.
    Returns results with 'judge_verdict' key added.
    """
    eval_lookup = {str(q["question_id"]): q for q in eval_data}
    judged = []
    for r in results:
        gt = eval_lookup.get(str(r["question_id"]), {})
        verdict = judge_answer(
            r["question"],
            gt.get("long_answer", ""),
            r["answer"],
            final_decision=gt.get("final_decision", ""),
        )
        judged.append({**r, "judge_verdict": verdict})
    return judged
