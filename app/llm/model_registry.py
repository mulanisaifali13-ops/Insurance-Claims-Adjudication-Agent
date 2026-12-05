"""Model roles, fallbacks and an (estimated) pricing table.

Model IDs were confirmed against Groq's GET /openai/v1/models on 2026-12-04.
Groq deprecates models often: keep IDs here and in .env, never in node code.
"""

from dataclasses import asdict, dataclass

from app.config import get_settings


@dataclass(frozen=True)
class ModelRole:
    role: str
    model_id: str
    temperature: float
    fallback_model_id: str | None
    purpose: str


def _registry() -> dict[str, ModelRole]:
    s = get_settings()
    return {
        "decision": ModelRole(
            "decision", s.model_decision, 0.0, "qwen/qwen3.8-27b",
            "Coverage analysis and draft decision (strongest reasoning model).",
        ),
        "grader": ModelRole(
            "grader", s.model_grader, 0.0, "openai/gpt-oss-120b",
            "Relevance grader and query rewriter (runs often: small and fast).",
        ),
        "hallucination": ModelRole(
            "hallucination", s.model_hallucination, 0.0, "openai/gpt-oss-120b",
            "Grounding check; a different model family from the generator.",
        ),
        "judge": ModelRole(
            "judge", s.model_judge or "qwen/qwen3.8-27b", 0.0, "openai/gpt-oss-20b",
            "Ragas / evaluation judge only; never the generator.",
        ),
    }


# Kept as a module attribute for backwards compatibility with older imports.
MODEL_REGISTRY = _registry()

# USD per 1M tokens (input, output). ESTIMATES for cost accounting only; check
# https://groq.com/pricing before quoting real numbers.
PRICING_VERSION = "groq-estimate-2026-12"
PRICING_PER_MTOK: dict[str, tuple[float, float]] = {
    "openai/gpt-oss-120b": (0.15, 0.60),
    "openai/gpt-oss-20b": (0.075, 0.30),
    "qwen/qwen3.8-27b": (0.29, 0.59),
    "meta-llama/llama-prompt-guard-2-86m": (0.04, 0.04),
}


def estimate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    price_in, price_out = PRICING_PER_MTOK.get(model, (0.0, 0.0))
    return round(prompt_tokens / 1e6 * price_in + completion_tokens / 1e6 * price_out, 6)


def get_model(role: str) -> ModelRole:
    registry = _registry()
    if role not in registry:
        raise KeyError(f"Unknown model role: {role}")
    return registry[role]


def registry_as_dict() -> dict:
    return {role: asdict(spec) for role, spec in _registry().items()}
