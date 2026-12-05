"""Thin Groq client: strict JSON-schema output, Pydantic validation, one repair
retry, automatic fallback model, token usage and estimated cost per call.

Every node that calls an LLM goes through `LLMClient.structured`, so retries,
fallbacks and accounting behave the same everywhere. Tests replace the client
with a fake that implements the same two methods.
"""

from __future__ import annotations

import copy
import json
import logging
import re
import time
from dataclasses import dataclass
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from app.llm.model_registry import estimate_cost, get_model

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)

try:  # LangSmith decorator is a no-op unless LANGSMITH_TRACING=true
    from langsmith import traceable
except Exception:  # pragma: no cover - optional dependency
    def traceable(*_args, **_kwargs):
        def wrap(fn):
            return fn
        return wrap


class LLMError(RuntimeError):
    """Raised when every model for a role failed; callers must escalate."""


@dataclass
class LLMUsage:
    role: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: int = 0
    estimated_cost: float = 0.0
    fallback_used: bool = False
    attempts: int = 1

    def as_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


class StructuredLLM(Protocol):
    def structured(self, role: str, schema: type[T], system: str, user: str) -> tuple[T, LLMUsage]: ...

    def prompt_guard_score(self, text: str) -> float | None: ...


def strict_json_schema(model: type[BaseModel]) -> dict:
    """Pydantic schema -> strict JSON schema (inlined refs, all fields required,
    no additional properties), as required by Groq's `strict: true` mode."""
    schema = model.model_json_schema()
    defs = schema.pop("$defs", {})

    def resolve(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                return resolve(copy.deepcopy(defs[node["$ref"].split("/")[-1]]))
            node = {k: resolve(v) for k, v in node.items() if k not in {"default", "title"}}
            if node.get("type") == "object" and "properties" in node:
                node["required"] = list(node["properties"].keys())
                node["additionalProperties"] = False
            return node
        if isinstance(node, list):
            return [resolve(item) for item in node]
        return node

    return resolve(schema)


def _describe_error(model: str, exc: Exception) -> str:
    """Short, actionable error text (it ends up in escalation reasons)."""
    text = str(exc)
    if "tokens per day" in text or "(TPD)" in text:
        wait = re.search(r"try again in ([\dhms.]+)", text)
        return (f"{model}: daily token quota (TPD) exhausted on the Groq free tier"
                + (f"; retry in {wait.group(1)}" if wait else ""))
    if "tokens per minute" in text or "(TPM)" in text:
        return f"{model}: per-minute token limit (TPM) reached"
    return f"{model}: {type(exc).__name__}: {text[:200]}"


class LLMClient:
    def __init__(self, api_key: str, max_retries: int = 4, timeout: float = 90.0):
        from groq import Groq

        if not api_key:
            raise LLMError("GROQ_API_KEY is not configured.")
        self.client = Groq(api_key=api_key, max_retries=max_retries, timeout=timeout)

    @staticmethod
    def _extra_params(model: str, role: str) -> dict:
        if model.startswith("openai/gpt-oss"):
            return {"reasoning_effort": "medium" if role == "decision" else "low"}
        return {}

    @traceable(run_type="llm", name="groq.structured")
    def structured(self, role: str, schema: type[T], system: str, user: str) -> tuple[T, LLMUsage]:
        spec = get_model(role)
        models = [spec.model_id] + ([spec.fallback_model_id] if spec.fallback_model_id else [])
        errors: list[str] = []
        attempts = 0
        for index, model in enumerate(models):
            # Constrained decoding (strict) is reliable on gpt-oss; other models get
            # best-effort JSON-schema mode. Pydantic validates every output either way.
            response_format = {
                "type": "json_schema",
                "json_schema": {"name": schema.__name__, "strict": model.startswith("openai/gpt-oss"),
                                "schema": strict_json_schema(schema)},
            }
            messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
            for repair in range(2):  # first try + one repair retry on invalid output
                attempts += 1
                started = time.perf_counter()
                try:
                    response = self.client.chat.completions.create(
                        model=model,
                        messages=messages,
                        temperature=spec.temperature,
                        response_format=response_format,
                        **self._extra_params(model, role),
                    )
                except Exception as exc:  # API / rate-limit / schema errors -> next model
                    errors.append(_describe_error(model, exc))
                    logger.warning("LLM call failed on %s: %s", model, type(exc).__name__)
                    break
                content = response.choices[0].message.content or ""
                usage = response.usage
                record = LLMUsage(
                    role=role,
                    model=model,
                    prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                    completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
                    latency_ms=int((time.perf_counter() - started) * 1000),
                    fallback_used=index > 0,
                    attempts=attempts,
                )
                record.estimated_cost = estimate_cost(model, record.prompt_tokens, record.completion_tokens)
                try:
                    return schema.model_validate_json(content), record
                except ValidationError as exc:
                    errors.append(f"{model}: invalid output: {str(exc)[:200]}")
                    if repair == 0:
                        messages += [
                            {"role": "assistant", "content": content},
                            {"role": "user", "content": "Your output did not validate: "
                             f"{str(exc)[:500]}. Return corrected JSON only."},
                        ]
        raise LLMError("; ".join(errors) or "LLM call failed")

    def prompt_guard_score(self, text: str) -> float | None:
        """Probability (0..1) that text is a prompt-injection / jailbreak attempt,
        from Llama Prompt Guard 2 on Groq. None when the model is unavailable."""
        from app.config import get_settings

        try:
            response = self.client.chat.completions.create(
                model=get_settings().model_prompt_guard,
                messages=[{"role": "user", "content": text[:2000]}],
            )
            return float((response.choices[0].message.content or "").strip())
        except Exception as exc:
            logger.warning("Prompt guard unavailable: %s", type(exc).__name__)
            return None


def make_llm_client() -> LLMClient | None:
    from app.config import get_settings

    key = get_settings().groq_api_key
    if not key:
        return None
    try:
        return LLMClient(key)
    except Exception:
        return None


def dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str)
