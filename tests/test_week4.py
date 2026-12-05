"""Dataset, model registry and retrieval-metric tests."""

import json
from pathlib import Path

import pytest

from app.evaluation.benchmark import evaluate_retrieval
from app.llm.model_registry import estimate_cost, get_model
from app.retrieval.hybrid import RetrievedDocument
from app.schemas.claim import ClaimSubmission

ROOT = Path(__file__).resolve().parents[1]
LABELED = ROOT / "data" / "evaluation" / "labeled_claims.json"
CLAIM_FIELDS = set(ClaimSubmission.model_fields)


def test_labeled_claims_are_valid_and_cover_scenarios():
    claims = json.loads(LABELED.read_text(encoding="utf-8"))
    assert len(claims) >= 75
    assert len({c["claim_id"] for c in claims}) == len(claims)
    assert all(c["expected_route"] in {"approve", "deny", "escalate"} for c in claims)
    for claim in claims:
        ClaimSubmission(**{k: v for k, v in claim.items() if k in CLAIM_FIELDS})
    scenarios = {c["scenario"] for c in claims}
    assert {"clear_approval", "exclusion", "endorsement", "date_version", "state_regulation", "injection",
            "fraud", "missing_evidence"} <= scenarios
    assert {c["state"] for c in claims} == {"TX", "CA", "FL"}
    assert len({c["policy_id"] for c in claims}) >= 4


def test_demo_claims_never_contain_answers():
    for name in ("sample_claims.json", "claims.json"):
        path = ROOT / "data" / "demo" / "claims" / name
        if not path.exists():
            pytest.skip("demo pack not built")
        for claim in json.loads(path.read_text(encoding="utf-8")):
            assert "expected_route" not in claim and "reference" not in claim


def test_retrieval_labels_exist_in_processed_corpus():
    chunks = ROOT / "data" / "processed" / "chunks.jsonl"
    if not chunks.exists():
        pytest.skip("corpus not ingested (data/processed is git-ignored)")
    processed = " ".join(chunks.read_text(encoding="utf-8").lower().split())
    claims = json.loads(LABELED.read_text(encoding="utf-8"))
    missing = [c["claim_id"] for c in claims
               if c["state"] == "TX" and c["excerpt"] not in {"prompt injection", "fraud"}
               and c["excerpt"].lower() not in processed]
    assert missing == []


def test_model_registry_uses_separate_roles():
    decision, grader, judge, halluc = (get_model(r) for r in ("decision", "grader", "judge", "hallucination"))
    assert decision.model_id == "openai/gpt-oss-120b"
    assert grader.model_id == "openai/gpt-oss-20b"
    assert judge.model_id != decision.model_id
    assert halluc.model_id.split("/")[0] != decision.model_id.split("/")[0]  # different family
    assert estimate_cost("openai/gpt-oss-120b", 1_000_000, 0) > 0


def test_retrieval_metrics_are_exact():
    def retrieve(query, top_k):
        return [RetrievedDocument(chunk_id="chunk-1", source_id="source-1", document="Policy", section="Collision",
                                  text="Collision means direct contact.", score=1.0, page=1, url=None, metadata={})]

    metrics = evaluate_retrieval([{"query": "collision", "source_id": "source-1", "excerpt": "direct contact"}], retrieve)
    assert (metrics.recall_at_k, metrics.precision_at_k, metrics.mrr) == (1.0, 1.0, 1.0)
