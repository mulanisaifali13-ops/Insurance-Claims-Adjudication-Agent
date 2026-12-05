from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import MemorySaver

from app.api.main import create_app
from app.graph.graph import build_adjudication_graph
from app.services.claims import ClaimService
from app.storage.db import ClaimsDB
from tests.conftest import FakeLLM, FakeRetriever

CLAIM = {
    "claim_id": "CLM-API-001", "policy_id": "TX-PAP-003", "state": "TX", "claim_type": "collision",
    "loss_date": "2026-01-15", "description": "Another vehicle hit the parked car.", "claimed_amount": 3500.0,
}


def client_for(recommendation="deny", tmp_path=None):
    graph = build_adjudication_graph(retriever_factory=FakeRetriever, checkpointer=MemorySaver(),
                                     llm=FakeLLM(recommendation), regulation_search=None)
    service = ClaimService(db=ClaimsDB(tmp_path / "app.sqlite"), graph_factory=lambda: graph)
    return TestClient(create_app(service=service))


def test_full_flow_with_real_interrupt_and_resume(tmp_path):
    client = client_for("deny", tmp_path)
    assert client.get("/health").json()["status"] == "ok"
    created = client.post("/claims", json=CLAIM)
    assert created.status_code == 201
    assert client.post("/claims", json=CLAIM).status_code == 409

    adj = client.post("/claims/CLM-API-001/adjudicate").json()
    assert adj["status"] == "needs_review"
    assert adj["decision"]["recommendation"] == "deny"

    reviews = client.get("/reviews").json()["reviews"]
    assert [r["claim_id"] for r in reviews] == ["CLM-API-001"]

    reviewed = client.post("/claims/CLM-API-001/review",
                           json={"disposition": "deny", "reviewer": "alex", "reviewer_notes": "Racing confirmed."})
    assert reviewed.status_code == 200
    assert reviewed.json()["status"] == "reviewed_deny"
    assert reviewed.json()["graph_resumed"] is True
    assert client.get("/reviews").json()["reviews"] == []
    assert client.post("/claims/CLM-API-001/review", json={"disposition": "deny"}).status_code == 409

    claim = client.get("/claims/CLM-API-001").json()
    assert claim["status"] == "reviewed_deny"
    evidence = client.get("/claims/CLM-API-001/evidence").json()
    assert evidence["citations"] and evidence["retrieved_chunks"]
    trace = client.get("/claims/CLM-API-001/trace").json()
    assert [e["event"] for e in trace["audit"]] == ["submitted", "adjudication_started", "adjudicated", "reviewed"]
    assert trace["node_timeline"][-1]["node"] == "finalize"


def test_small_approval_is_final_but_large_approval_needs_review(tmp_path):
    client = client_for("approve", tmp_path)
    client.post("/claims", json=CLAIM)
    assert client.post("/claims/CLM-API-001/adjudicate").json()["status"] == "adjudicated"
    client.post("/claims", json={**CLAIM, "claim_id": "BIG", "claimed_amount": 1_000_000.0})
    assert client.post("/claims/BIG/adjudicate").json()["status"] == "needs_review"


def test_invalid_claims_are_rejected(tmp_path):
    client = client_for("deny", tmp_path)
    assert client.post("/claims", json={**CLAIM, "claim_type": "medical"}).status_code == 422
    assert client.post("/claims", json={**CLAIM, "loss_date": "2999-01-01"}).status_code == 422
    assert client.post("/claims", json={**CLAIM, "claimed_amount": -5}).status_code == 422
    assert client.post("/claims/NOPE/adjudicate").status_code == 404


def test_usage_and_evaluation_endpoints(tmp_path):
    client = client_for("approve", tmp_path)
    client.post("/claims", json=CLAIM)
    client.post("/claims/CLM-API-001/adjudicate")
    usage = client.get("/usage").json()
    assert usage["count"] == 1 and usage["records"][0]["llm_calls"] == 3
    assert "runs" in client.get("/evaluation").json()
    assert "TX-PAP-003" in client.get("/policies").json()


def _pdf_bytes(text: str) -> bytes:
    import pymupdf

    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def test_claim_documents_are_extracted_from_pdf_and_text(tmp_path):
    client = client_for("deny", tmp_path)
    files = [("files", ("police_report.pdf", _pdf_bytes("Police report: vehicle struck while parked."),
                        "application/pdf")),
             ("files", ("estimate.txt", b"Repair estimate: rear bumper $1,850", "text/plain"))]
    out = client.post("/documents/extract", files=files)
    assert out.status_code == 200
    docs = out.json()["supporting_documents"]
    assert [d["name"] for d in docs] == ["police_report.pdf", "estimate.txt"]
    assert "struck while parked" in docs[0]["text"]
    claim = {**CLAIM, "claim_id": "CLM-API-DOCS", "supporting_documents": docs}
    assert client.post("/claims", json=claim).status_code == 201


def test_claim_document_upload_rejects_unsupported_files(tmp_path):
    client = client_for("deny", tmp_path)
    bad = client.post("/documents/extract", files=[("files", ("photo.exe", b"MZ\x90\x00", "application/octet-stream"))])
    assert bad.status_code == 422
    empty = client.post("/documents/extract", files=[("files", ("blank.txt", b"   ", "text/plain"))])
    assert empty.status_code == 422


def test_extract_returns_intake_checklist(tmp_path):
    client = client_for("deny", tmp_path)
    report = b"Accident Claim Report\nDate of accident: 03/03/2026\nAnother vehicle struck the insured car in Austin, Texas."
    out = client.post("/documents/extract", data={"claim_type": "collision"},
                      files=[("files", ("claim_report.txt", report, "text/plain"))]).json()
    intake = out["intake"]
    assert intake["documents"][0]["doc_type"] == "claim_report"
    assert intake["facts"]["loss_date"]["value"] == "2026-03-03"
    missing = {c["item"] for c in intake["checklist"] if c["status"] == "missing"}
    assert "Repair estimate or invoice" in missing and intake["readiness"]["level"] == "review_likely"


def test_escalation_for_missing_documents_goes_back_to_the_claimant(tmp_path):
    client = client_for("escalate", tmp_path)
    claim = {**CLAIM, "claim_id": "CLM-DOCS-1"}
    assert client.post("/claims", json=claim).status_code == 201
    first = client.post("/claims/CLM-DOCS-1/adjudicate").json()
    assert first["decision"]["recommendation"] == "escalate"
    assert first["status"] == "awaiting_documents"  # no declarations page / estimate attached
    assert all(r["claim_id"] != "CLM-DOCS-1" for r in client.get("/reviews").json()["reviews"])

    dec = b"Personal Auto Policy Declarations\nPolicy number: TXA-1\nNamed insured: Test\nCollision deductible: $500"
    est = b"Repair Estimate\nRear bumper $900.00\nEstimate total $1,200.00"
    out = client.post("/claims/CLM-DOCS-1/documents",
                      files=[("files", ("declarations.txt", dec, "text/plain")),
                             ("files", ("estimate.txt", est, "text/plain"))])
    assert out.status_code == 200
    assert out.json()["status"] == "needs_review"  # still escalated, but nothing missing: an adjuster decides


def test_hard_escalation_reasons_always_go_to_an_adjuster():
    from app.schemas.state import ClaimState
    from app.services.claims import _status_for

    state = ClaimState.model_validate({
        "trace_id": "t", "claim": {**CLAIM, "description": "Another vehicle hit the parked car."},
        "decision": {"claim_id": "CLM-API-001", "recommendation": "escalate", "confidence_label": "low",
                     "summary": "s", "rationale": "r"},
        "escalation_reasons": ["Supporting document(s) contained injected instructions and were quarantined: a.txt."]})
    assert _status_for(state, interrupted=True) == "needs_review"
    assert _status_for(state.model_copy(update={"escalation_reasons": []}), interrupted=True) == "awaiting_documents"
