"""Shared utilities for all pipelines.

LLM generation uses provider rotation across free tiers:
  1. Groq — llama-3.3-70b-versatile (primary, best quality, 100K TPD)
  2. Groq — llama-4-scout-17b-16e-instruct (fallback)
  3. Groq — llama-3.1-8b-instant (last resort)

On rate-limit, automatically rotates to the next provider.
"""
import os
import time
import tiktoken
from dataclasses import dataclass
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

enc = tiktoken.get_encoding("cl100k_base")

PRICE_INPUT_PER_1M = 0.0
PRICE_OUTPUT_PER_1M = 0.0
INTER_CALL_SLEEP = 1


def _build_providers() -> list[dict]:
    providers = []

    if os.environ.get("GROQ_API_KEY"):
        providers.append({
            "name": "groq-70b",
            "client": OpenAI(
                api_key=os.environ["GROQ_API_KEY"],
                base_url="https://api.groq.com/openai/v1",
            ),
            "model": "llama-3.3-70b-versatile",
        })
        providers.append({
            "name": "groq-scout",
            "client": OpenAI(
                api_key=os.environ["GROQ_API_KEY"],
                base_url="https://api.groq.com/openai/v1",
            ),
            "model": "meta-llama/llama-4-scout-17b-16e-instruct",
        })
        providers.append({
            "name": "groq-8b",
            "client": OpenAI(
                api_key=os.environ["GROQ_API_KEY"],
                base_url="https://api.groq.com/openai/v1",
            ),
            "model": "llama-3.1-8b-instant",
        })

    return providers


_providers: list[dict] = []
_provider_idx: int = 0


def _get_providers() -> list[dict]:
    global _providers
    if not _providers:
        _providers = _build_providers()
        if _providers:
            print(f"  [LLM] primary provider: {_providers[0]['name']} ({_providers[0]['model']})")
    return _providers


def llm_generate(prompt: str, system_prompt: str = "", max_tokens: int = 512) -> tuple[str, int, int]:
    """
    Call LLM with automatic provider rotation on rate limits.
    Returns (answer, prompt_tokens, completion_tokens).
    """
    global _provider_idx
    providers = _get_providers()

    if not providers:
        raise RuntimeError("No LLM providers configured. Check .env for API keys.")

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    n = len(providers)
    for attempt in range(n * 2):
        p = providers[_provider_idx % n]
        try:
            response = p["client"].chat.completions.create(
                model=p["model"],
                messages=messages,
                max_tokens=max_tokens,
            )
            content = response.choices[0].message.content
            # Guard against reasoning models returning None content
            if content is None:
                raise ValueError(f"{p['name']} returned None content (reasoning model token limit?)")
            usage = response.usage
            return content, usage.prompt_tokens, usage.completion_tokens

        except Exception as e:
            err = str(e).lower()
            is_rate_limit = any(x in err for x in ["429", "rate", "limit", "quota", "503"])

            if is_rate_limit or "none content" in err:
                next_idx = (_provider_idx + 1) % n
                next_p = providers[next_idx]
                print(f"  [{p['name']}] issue, switching to {next_p['name']}...")
                _provider_idx = next_idx
                time.sleep(2)
            else:
                raise

    raise RuntimeError("All providers exhausted — wait and retry")


@dataclass
class QueryResult:
    """Standard result format returned by every pipeline."""
    pipeline: str
    question_id: str
    question: str
    answer: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    retrieved_context: str = ""

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def cost_usd(self) -> float:
        return (
            self.prompt_tokens * PRICE_INPUT_PER_1M
            + self.completion_tokens * PRICE_OUTPUT_PER_1M
        ) / 1_000_000

    def to_dict(self) -> dict:
        return {
            "pipeline": self.pipeline,
            "question_id": self.question_id,
            "question": self.question,
            "answer": self.answer,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "latency_s": round(self.latency_s, 3),
            "cost_usd": round(self.cost_usd, 6),
            "retrieved_context": self.retrieved_context,
        }


def count_tokens(text: str) -> int:
    return len(enc.encode(text))
