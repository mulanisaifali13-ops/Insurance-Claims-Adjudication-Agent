"""FastAPI service for the Insurance Claims Adjudication Agent (plan section 12)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app.config import get_settings
from app.graph.nodes import needs_human_review  # noqa: F401  (re-exported for older imports)
from app.ingestion.ocr import ocr_status
from app.schemas.claim import ClaimSubmission
from app.schemas.state import ClaimState
from app.services.claims import ClaimService
from app.usage.ledger import UsageLedger

ROOT = Path(__file__).resolve().parents[2]
NOTICE = "Decision-support recommendation only; every outcome requires review by a licensed adjuster."


class ReviewAction(BaseModel):
    disposition: Literal["approve", "deny", "escalate"]
    reviewer: str = Field(default="adjuster", max_length=100)
    reviewer_notes: str = Field(default="", max_length=4000)


def _read_json_if_exists(path: Path) -> dict | list | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def create_app(*, service: ClaimService | None = None, graph_builder=None) -> FastAPI:
    api = FastAPI(title="Insurance Claims Adjudication Agent", version=get_settings().workflow_version,
                  description=NOTICE)
    if service is None:
        factory = (lambda: graph_builder()) if graph_builder else None
        service = ClaimService(graph_factory=factory)
    api.state.service = service

    def _get(claim_id: str) -> dict:
        record = service.get(claim_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Claim not found")
        return record

    @api.get("/health")
    def health() -> dict:
        settings = get_settings()
        return {
            "status": "ok",
            "environment": settings.environment,
            "workflow_version": settings.workflow_version,
            "chroma_ready": (settings.chroma_path / "chroma.sqlite3").exists(),
            "bm25_ready": settings.bm25_path.exists(),
            "groq_configured": bool(settings.groq_api_key),
            "tavily_configured": bool(settings.tavily_api_key),
            "langfuse_configured": bool(settings.langfuse_public_key and settings.langfuse_secret_key),
            "ocr": ocr_status(),
            "notice": NOTICE,
        }

    @api.post("/claims", status_code=201)
    def create_claim(claim: ClaimSubmission, replace: bool = False) -> dict:
        existing = service.get(claim.claim_id)
        if existing and not replace:
            raise HTTPException(status_code=409, detail="Claim ID already exists; use ?replace=true to resubmit.")
        return {**service.submit(claim), "notice": NOTICE}

    @api.post("/documents/extract")
    async def extract_documents(files: list[UploadFile] = File(...), claim_type: str | None = Form(None)) -> dict:
        """Turn attached PDF (digital or scanned), image or text files into supporting_documents
        for POST /claims. Scanned pages and images are read with OCR. `intake` lists the document types,
        facts found in the documents and the missing-documents checklist (optional form field claim_type)."""
        from app.ingestion.claim_documents import extract_claim_document

        docs = []
        for f in files[:5]:
            try:
                docs.append(extract_claim_document(await f.read(), f.filename or "document"))
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc))
        from app.ingestion.claim_checklist import analyse

        intake = analyse(docs, claim_type)
        level, message = intake.readiness()
        return {"supporting_documents": [{"name": d["name"], "text": d["text"]} for d in docs],
                "details": [{k: d[k] for k in ("name", "pages", "truncated", "method", "ocr_pages")} for d in docs],
                "intake": {"documents": intake.documents,
                           "facts": {k: {"value": str(f.value), "source": f.source} for k, f in intake.facts.items()},
                           "checklist": intake.checklist, "stated_gaps": intake.stated_gaps,
                           "readiness": {"level": level, "message": message}}}

    @api.post("/claims/{claim_id}/documents")
    async def add_claim_documents(claim_id: str, files: list[UploadFile] = File(...)) -> dict:
        """Attach requested documents (PDF, scanned PDF, image or text) and adjudicate the claim again."""
        from app.ingestion.claim_documents import extract_claim_document

        _get(claim_id)
        try:
            docs = [extract_claim_document(await f.read(), f.filename or "document") for f in files[:5]]
            return {**service.add_documents(claim_id, docs), "notice": NOTICE}
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))

    @api.post("/claims/{claim_id}/adjudicate")
    def adjudicate_claim(claim_id: str, background_tasks: BackgroundTasks, background: bool = False) -> dict:
        record = _get(claim_id)
        if record["status"] == "running":
            raise HTTPException(status_code=409, detail="Adjudication already running.")
        if background:
            background_tasks.add_task(service.adjudicate, claim_id)
            return {"claim_id": claim_id, "trace_id": record["trace_id"], "status": "running"}
        try:
            return {**service.adjudicate(claim_id), "notice": NOTICE}
        except KeyError:
            raise HTTPException(status_code=404, detail="Claim not found")

    @api.get("/claims")
    def list_claims(status: str | None = None) -> dict:
        rows = service.db.list_claims(status=status)
        return {"claims": [{"claim_id": r["claim_id"], "status": r["status"], "trace_id": r["trace_id"],
                            "updated_at": r["updated_at"],
                            "recommendation": ((r.get("result") or {}).get("decision") or {}).get("recommendation")}
                           for r in rows]}

    @api.get("/claims/{claim_id}")
    def get_claim(claim_id: str) -> dict:
        record = _get(claim_id)
        result = record.get("result") or {}
        return {
            "claim_id": claim_id,
            "trace_id": record["trace_id"],
            "status": record["status"],
            "claim": record["claim"],
            "decision": result.get("decision"),
            "escalation_reasons": result.get("escalation_reasons", []),
            "confidence_signals": result.get("confidence_signals", {}),
            "review": record.get("review"),
            "notice": NOTICE,
        }

    @api.get("/claims/{claim_id}/evidence")
    def get_claim_evidence(claim_id: str) -> dict:
        record = _get(claim_id)
        result = record.get("result")
        if not result:
            return {"claim_id": claim_id, "retrieved_chunks": [], "escalation_reasons": []}
        state = ClaimState.model_validate(result)
        return {
            "claim_id": claim_id,
            "policy_context": state.policy_context,
            "queries": state.queries,
            "retrieved_chunks": [c.model_dump() for c in state.retrieved_chunks],
            "relevance_scores": state.relevance_scores,
            "relevance_report": state.relevance_report,
            "regulation_evidence": [c.model_dump() for c in state.regulation_evidence],
            "jurisdiction_report": state.jurisdiction_report,
            "grounding_score": state.grounding_score,
            "grounding_report": state.grounding_report,
            "citations": [c.model_dump() for c in state.decision.citations] if state.decision else [],
            "escalation_reasons": state.escalation_reasons,
        }

    @api.get("/claims/{claim_id}/trace")
    def get_claim_trace(claim_id: str) -> dict:
        from app.observability.tracing import get_tracer, read_trace

        record = _get(claim_id)
        result = record.get("result") or {}
        return {
            "claim_id": claim_id,
            "trace_id": record["trace_id"],
            "langfuse_url": get_tracer(record["trace_id"]).langfuse_url,
            "node_timeline": result.get("node_timeline", []),
            "guardrail_events": result.get("guardrail_events", []),
            "budget": result.get("budget", {}),
            "llm_usage": result.get("llm_usage", []),
            "trace_events": read_trace(record["trace_id"]),
            "audit": service.db.audit_trail(claim_id),
        }

    @api.get("/reviews")
    def list_reviews() -> dict:
        return {"reviews": service.list_reviews()}

    @api.post("/claims/{claim_id}/review")
    def submit_review(claim_id: str, action: ReviewAction) -> dict:
        _get(claim_id)
        try:
            return service.review(claim_id, action.disposition, action.reviewer, action.reviewer_notes)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc))

    @api.get("/usage")
    def get_usage(limit: int = 50) -> dict:
        ledger = UsageLedger(get_settings().data_dir / "usage.sqlite")
        records, summary = ledger.recent(limit), ledger.summary()
        ledger.close()
        return {"count": len(records), "summary": summary, "records": records}

    @api.get("/evaluation")
    def get_evaluation() -> dict:
        eval_dir = get_settings().data_dir / "evaluation"
        names = ["retrieval_report", "live_agent_report", "safety_report", "ragas_report", "model_comparison",
                 "chunking_experiments", "embedding_comparison", "reranker_benchmark"]
        return {name: _read_json_if_exists(eval_dir / f"{name}.json") for name in names} | {
            "runs": service.db.list_eval_runs()}

    @api.get("/policies")
    def list_policies() -> dict:
        from app.policies import load_policy_registry

        return {pid: [p.as_context() for p in versions] for pid, versions in load_policy_registry().items()}

    @api.post("/policies/upload", status_code=201)
    async def upload_policy(file: UploadFile = File(...), policy_id: str = Form(...), state: str = Form(...),
                            title: str = Form(""), effective_from: str = Form(""), effective_to: str = Form("")) -> dict:
        from app.ingestion.uploads import add_user_policy

        data = await file.read()
        try:
            return add_user_policy(data, filename=file.filename or "upload.pdf", policy_id=policy_id, state=state,
                                   title=title or None, effective_from=effective_from, effective_to=effective_to)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))

    return api


app = create_app()
