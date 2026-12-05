"""One tracing facade for the whole app (plan section 9).

* Local JSONL (data/observability/traces.jsonl): always on, vendor independent.
* Langfuse: production-style trace per claim (span per node, scores, tags) when
  keys are configured. The Langfuse trace ID is derived from our trace_id, so
  the API log, usage ledger, audit record and Langfuse all share one ID.
* LangSmith: enabled through LANGSMITH_TRACING=true; LLM calls are decorated
  with langsmith.traceable in app/llm/client.py.

Only masked / PII-free metadata is passed here (nodes summarise themselves).
"""

from __future__ import annotations

import json
import logging
import os
from collections import OrderedDict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)
_LANGFUSE = {"client": None, "tried": False}


@dataclass(frozen=True)
class TraceEvent:
    trace_id: str
    span_name: str
    status: str
    metadata: dict[str, Any]
    timestamp: str


def _langfuse_client(public_key: str, secret_key: str, host: str):
    if _LANGFUSE["tried"]:
        return _LANGFUSE["client"]
    _LANGFUSE["tried"] = True
    if not (public_key and secret_key):
        return None
    try:
        from langfuse import Langfuse

        client = Langfuse(public_key=public_key, secret_key=secret_key, host=host)
        # Fail closed to the local JSONL trace log when keys are rejected, instead
        # of logging an export error on every span.
        if not client.auth_check():
            logger.warning("Langfuse credentials rejected; using local trace log only.")
            client.shutdown()
            return None
        _LANGFUSE["client"] = client
    except Exception as exc:
        logger.warning("Langfuse unavailable: %s", type(exc).__name__)
    return _LANGFUSE["client"]


def _default_log_path() -> Path:
    from app.config import get_settings

    return get_settings().data_dir / "observability" / "traces.jsonl"


def _jsonable(value: Any) -> Any:
    return json.loads(json.dumps(value, default=str))


class Tracing:
    def __init__(
        self,
        trace_id: str,
        log_path: str | Path | None = None,
        langfuse_public_key: str = "",
        langfuse_secret_key: str = "",
        langfuse_host: str = "https://cloud.langfuse.com",
        langsmith_api_key: str = "",
        langsmith_tracing: bool = False,
        langsmith_project: str = "insurance-claims-agent",
    ):
        self.trace_id = trace_id
        self.log_path = Path(log_path) if log_path else _default_log_path()
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.langsmith_enabled = langsmith_tracing and bool(langsmith_api_key)
        if self.langsmith_enabled:
            os.environ.setdefault("LANGSMITH_API_KEY", langsmith_api_key)
            os.environ.setdefault("LANGSMITH_TRACING", "true")
            os.environ.setdefault("LANGSMITH_PROJECT", langsmith_project)
        self.langfuse = _langfuse_client(langfuse_public_key, langfuse_secret_key, langfuse_host) \
            if langfuse_public_key else None
        self.langfuse_trace_id = None
        if self.langfuse is not None:
            try:
                self.langfuse_trace_id = self.langfuse.create_trace_id(seed=trace_id)
            except Exception:
                self.langfuse_trace_id = trace_id.replace("-", "")[:32].ljust(32, "0")

    @property
    def langfuse_url(self) -> str | None:
        if self.langfuse is None or not self.langfuse_trace_id:
            return None
        try:
            return self.langfuse.get_trace_url(trace_id=self.langfuse_trace_id)
        except Exception:
            return None

    def _write(self, event: TraceEvent) -> None:
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(asdict(event), ensure_ascii=False, default=str) + "\n")

    def span(self, span_name: str, metadata: dict[str, Any] | None = None, status: str = "ok") -> TraceEvent:
        event = TraceEvent(trace_id=self.trace_id, span_name=span_name, status=status,
                           metadata=_jsonable(metadata or {}),
                           timestamp=datetime.now(timezone.utc).isoformat())
        self._write(event)
        if self.langfuse is not None:
            try:
                span = self.langfuse.start_observation(
                    name=span_name, trace_context={"trace_id": self.langfuse_trace_id},
                    as_type="guardrail" if span_name == "input_guard" else
                    ("retriever" if span_name in {"retrieve_local", "state_regulation_lookup"} else
                     ("evaluator" if span_name.endswith("grader") or span_name == "decision_validator" else "span")),
                    metadata=event.metadata, level="ERROR" if status == "error" else "DEFAULT",
                )
                span.end()
            except Exception as exc:
                logger.warning("Langfuse span unavailable: %s", type(exc).__name__)
        return event

    def generation(self, usage: dict) -> None:
        """One Langfuse generation per LLM call (model, tokens, estimated cost)."""
        self._write(TraceEvent(self.trace_id, f"generation:{usage.get('role')}", "ok", _jsonable(usage),
                               datetime.now(timezone.utc).isoformat()))
        if self.langfuse is None or "prompt_tokens" not in usage:
            return
        try:
            gen = self.langfuse.start_observation(
                name=f"llm:{usage.get('role')}", as_type="generation",
                trace_context={"trace_id": self.langfuse_trace_id}, model=usage.get("model"),
                usage_details={"input": int(usage.get("prompt_tokens", 0)),
                               "output": int(usage.get("completion_tokens", 0))},
                cost_details={"total": float(usage.get("estimated_cost", 0.0))},
                metadata={"latency_ms": usage.get("latency_ms"), "fallback_used": usage.get("fallback_used")},
            )
            gen.end()
        except Exception as exc:
            logger.warning("Langfuse generation unavailable: %s", type(exc).__name__)

    def score(self, name: str, value: float, comment: str | None = None) -> None:
        self._write(TraceEvent(self.trace_id, f"score:{name}", "ok", {"value": value, "comment": comment},
                               datetime.now(timezone.utc).isoformat()))
        if self.langfuse is not None:
            try:
                self.langfuse.create_score(name=name, value=value, trace_id=self.langfuse_trace_id, comment=comment)
            except Exception as exc:
                logger.warning("Langfuse score unavailable: %s", type(exc).__name__)

    def finish(self, state) -> None:
        """Attach run-level tags/metadata to the trace and flush."""
        from app.config import get_settings

        settings = get_settings()
        decision = state.decision
        meta = {
            "workflow_version": state.workflow_version, "prompt_version": state.prompt_version,
            "model": state.model, "chunking_version": state.chunking_version,
            "retriever_config": state.retriever_config, "environment": settings.environment,
            "claim_type": state.claim.claim_type, "state": state.claim.state,
            "route": decision.recommendation if decision else None,
            "retries": state.retry_count, "regenerations": state.regeneration_count,
            "llm_calls": state.budget.llm_calls, "tokens": state.budget.prompt_tokens + state.budget.completion_tokens,
            "estimated_cost": state.budget.estimated_cost, "tavily_calls": state.budget.tavily_calls,
            "guardrail_triggers": [e.get("type") for e in state.guardrail_events if e.get("passed") is False],
        }
        self.span("run", meta)
        if decision:
            self.score("escalated", 1.0 if decision.recommendation == "escalate" else 0.0)
        if self.langfuse is not None:
            try:
                from langfuse import propagate_attributes

                tags = [settings.environment, state.claim.state, state.claim.claim_type,
                        f"route:{meta['route']}", f"workflow:{state.workflow_version}"]
                with propagate_attributes(trace_name="claim_adjudication", session_id=state.claim.claim_id,
                                          tags=tags, version=state.workflow_version,
                                          metadata={k: str(v)[:180] for k, v in meta.items()}):
                    root = self.langfuse.start_observation(
                        name="claim_adjudication", as_type="chain",
                        trace_context={"trace_id": self.langfuse_trace_id}, metadata=_jsonable(meta))
                    root.end()
                self.langfuse.flush()
            except Exception as exc:
                logger.warning("Langfuse trace update unavailable: %s", type(exc).__name__)


_TRACERS: "OrderedDict[str, Tracing]" = OrderedDict()


def get_tracer(trace_id: str) -> Tracing:
    if trace_id in _TRACERS:
        _TRACERS.move_to_end(trace_id)
        return _TRACERS[trace_id]
    from app.config import get_settings

    s = get_settings()
    tracer = Tracing(trace_id, langfuse_public_key=s.langfuse_public_key, langfuse_secret_key=s.langfuse_secret_key,
                     langfuse_host=s.langfuse_host, langsmith_api_key=s.langsmith_api_key,
                     langsmith_tracing=s.langsmith_tracing, langsmith_project=s.langsmith_project)
    _TRACERS[trace_id] = tracer
    while len(_TRACERS) > 200:
        _TRACERS.popitem(last=False)
    return tracer


def read_trace(trace_id: str, log_path: Path | None = None) -> list[dict]:
    path = log_path or _default_log_path()
    if not path.exists():
        return []
    events = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if trace_id in line:
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if event.get("trace_id") == trace_id:
                    events.append(event)
    return events
