"""Claim lifecycle shared by the FastAPI service and the Streamlit UI:
submit -> adjudicate (graph runs until finalize or the human_review interrupt)
-> review (resumes the SAME checkpointed graph thread with the adjuster's
disposition) -> finalized. Everything is persisted in SQLite with an audit trail."""

from __future__ import annotations

import uuid
from typing import Any, Callable

from app.config import get_settings
from app.graph.nodes import needs_human_review
from app.schemas.claim import ClaimSubmission, SupportingDocument
from app.schemas.state import ClaimState
from app.storage.db import ClaimsDB

EventCallback = Callable[[str, dict], None]


def _as_state(values: Any) -> ClaimState:
    return values if isinstance(values, ClaimState) else ClaimState.model_validate(values)


# Escalation reasons that need a person even when documents are also missing.
HARD_REASONS = ("inject", "quarantin", "fraud", "budget", "quota", "model call failed", "could not run",
                "jurisdiction", "not in force", "not in the indexed corpus", "grounding", "conflict", "no edition")


def missing_documents(state: ClaimState) -> list[dict]:
    """Required documents the intake checklist could not find among the claim's attachments."""
    from app.ingestion.claim_checklist import analyse

    docs = [{"name": d.name, "text": d.text} for d in state.claim.supporting_documents]
    return analyse(docs, state.claim.claim_type).missing_required


def awaiting_documents(state: ClaimState) -> bool:
    """An escalation caused only by missing documents goes back to the claimant, not to an adjuster:
    no hard reason (fraud, injection, model failure, policy/jurisdiction problem) and at least one
    required document is missing."""
    if state.decision is None or state.decision.recommendation != "escalate":
        return False
    reasons = " ".join(state.escalation_reasons).lower()
    if any(marker in reasons for marker in HARD_REASONS):
        return False
    return bool(missing_documents(state))


def _status_for(state: ClaimState, interrupted: bool) -> str:
    if state.review and state.review.get("status") == "reviewed":
        return f"reviewed_{state.review.get('disposition')}"
    if awaiting_documents(state):
        return "awaiting_documents"
    if interrupted or needs_human_review(state):
        return "needs_review"
    return "adjudicated"


class ClaimService:
    def __init__(self, db: ClaimsDB | None = None, graph_factory: Callable[[], Any] | None = None):
        self.db = db or ClaimsDB(get_settings().db_path)
        self._graph_factory = graph_factory
        self._graph = None

    @property
    def graph(self):
        if self._graph is None:
            if self._graph_factory is not None:
                self._graph = self._graph_factory()
            else:
                from app.graph.graph import build_adjudication_graph

                self._graph = build_adjudication_graph()
        return self._graph

    # ------------------------------------------------------------------ API
    def submit(self, claim: ClaimSubmission) -> dict:
        trace_id = str(uuid.uuid4())
        self.db.upsert_claim(claim.claim_id, trace_id=trace_id, thread_id=trace_id, status="submitted",
                             claim=claim.model_dump(mode="json"))
        self.db.audit(claim.claim_id, trace_id, "submitted", {"claim_type": claim.claim_type, "state": claim.state})
        return {"claim_id": claim.claim_id, "trace_id": trace_id, "status": "submitted"}

    def adjudicate(self, claim_id: str, on_event: EventCallback | None = None) -> dict:
        from app.graph.graph import run_config

        record = self.db.get_claim(claim_id)
        if record is None:
            raise KeyError(claim_id)
        trace_id = record["trace_id"]
        thread_id = record["thread_id"]
        if record["status"] != "submitted":  # re-run: new thread, new trace
            trace_id = str(uuid.uuid4())
            thread_id = trace_id
        claim = ClaimSubmission.model_validate(record["claim"])
        config = run_config(thread_id)
        self.db.update_claim(claim_id, status="running", trace_id=trace_id, thread_id=thread_id)
        self.db.audit(claim_id, trace_id, "adjudication_started", {"thread_id": thread_id})
        initial = ClaimState(claim=claim, trace_id=trace_id, workflow_version=get_settings().workflow_version)
        try:
            last: dict[str, Any] = {}
            for chunk in self.graph.stream(initial, config, stream_mode="updates"):
                for node, update in chunk.items():
                    if node == "__interrupt__":
                        continue
                    if update is not None:
                        last = update if isinstance(update, dict) else update.model_dump()
                    if on_event:
                        timeline = (last.get("node_timeline") or [{}])[-1]
                        on_event(node, timeline.get("info", {}))
            final, interrupted = self._final_state(config, last)
        except Exception as exc:
            self.db.update_claim(claim_id, status="error")
            self.db.audit(claim_id, trace_id, "adjudication_error", {"error": f"{type(exc).__name__}: {exc}"[:500]})
            raise
        status = _status_for(final, interrupted)
        result = final.model_dump(mode="json")
        self.db.update_claim(claim_id, status=status, result=result)
        self.db.audit(claim_id, trace_id, "adjudicated", {
            "route": final.decision.recommendation if final.decision else None,
            "confidence": final.decision.confidence_label if final.decision else None,
            "escalation_reasons": final.escalation_reasons, "versions": final.decision.versions if final.decision else {},
            "llm_calls": final.budget.llm_calls, "status": status,
        })
        return self._response(claim_id, trace_id, status, final)

    def _final_state(self, config: dict, last: dict) -> tuple[ClaimState, bool]:
        try:
            snapshot = self.graph.get_state(config)
            values, interrupted = snapshot.values, bool(snapshot.next)
            if values:
                return _as_state(values), interrupted
        except Exception:  # graphs compiled without a checkpointer
            pass
        return _as_state(last), False

    def review(self, claim_id: str, disposition: str, reviewer: str = "adjuster", notes: str = "") -> dict:
        from langgraph.types import Command

        from app.graph.graph import run_config

        record = self.db.get_claim(claim_id)
        if record is None:
            raise KeyError(claim_id)
        if record["status"] != "needs_review":
            raise ValueError(f"Claim {claim_id} is not awaiting review (status: {record['status']}).")
        resume = {"disposition": disposition, "reviewer": reviewer, "notes": notes}
        config = run_config(record["thread_id"])
        resumed = False
        try:
            snapshot = self.graph.get_state(config)
            if snapshot.next:
                self.graph.invoke(Command(resume=resume), config)
                final = _as_state(self.graph.get_state(config).values)
                resumed = True
        except Exception:
            resumed = False
        if not resumed:  # result came from a run without an open interrupt
            final = ClaimState.model_validate(record["result"])
            final = final.model_copy(update={"review": {**(final.review or {}), "status": "reviewed", **resume}})
        status = f"reviewed_{disposition}"
        self.db.update_claim(claim_id, status=status, result=final.model_dump(mode="json"), review=resume)
        self.db.audit(claim_id, record["trace_id"], "reviewed", {**resume, "graph_resumed": resumed,
                      "agent_recommendation": final.decision.recommendation if final.decision else None})
        try:
            from app.observability.tracing import get_tracer

            agent = final.decision.recommendation if final.decision else None
            get_tracer(record["trace_id"]).score("reviewer_override", 0.0 if agent == disposition else 1.0,
                                                 comment=f"agent={agent} reviewer={disposition}")
        except Exception:
            pass
        return {"claim_id": claim_id, "status": status, "review": resume, "graph_resumed": resumed}

    def _response(self, claim_id: str, trace_id: str, status: str, state: ClaimState) -> dict:
        return {
            "claim_id": claim_id,
            "trace_id": trace_id,
            "status": status,
            "decision": state.decision.model_dump(mode="json") if state.decision else None,
            "escalation_reasons": state.escalation_reasons,
            "confidence_signals": state.confidence_signals,
            "grounding_score": state.grounding_score,
            "retry_count": state.retry_count,
        }

    def add_documents(self, claim_id: str, documents: list[dict], on_event: EventCallback | None = None) -> dict:
        """Attach the documents the claimant was asked for and adjudicate the claim again."""
        record = self.db.get_claim(claim_id)
        if record is None:
            raise KeyError(claim_id)
        claim = ClaimSubmission.model_validate(record["claim"])
        names = {d["name"] for d in documents}
        kept = [d for d in claim.supporting_documents if d.name not in names]
        merged = [*kept, *[SupportingDocument(name=d["name"], text=d["text"]) for d in documents]]
        if len(merged) > 5:
            raise ValueError("A claim can hold at most 5 documents; remove one before adding more.")
        updated = claim.model_copy(update={"supporting_documents": merged})
        self.submit(updated)
        self.db.audit(claim_id, record["trace_id"], "documents_added", {"documents": sorted(names)})
        return self.adjudicate(claim_id, on_event=on_event)

    def get(self, claim_id: str) -> dict | None:
        return self.db.get_claim(claim_id)

    def state(self, claim_id: str) -> ClaimState | None:
        record = self.db.get_claim(claim_id)
        if record is None or not record.get("result"):
            return None
        return ClaimState.model_validate(record["result"])

    def list_reviews(self) -> list[dict]:
        out = []
        for record in self.db.list_claims(status="needs_review"):
            result = record.get("result") or {}
            decision = result.get("decision") or {}
            out.append({
                "claim_id": record["claim_id"],
                "trace_id": record["trace_id"],
                "status": record["status"],
                "recommendation": decision.get("recommendation"),
                "claimed_amount": record["claim"]["claimed_amount"],
                "escalation_reasons": result.get("escalation_reasons", []),
                "open_questions": decision.get("required_human_actions", []),
            })
        return out
