"""Shared fixtures: every test runs against a temporary data dir with NO external
keys (no Groq/Tavily/Langfuse calls) and uses fake retriever / LLM doubles."""

from __future__ import annotations

import json
import re
from datetime import date

import pytest

from app.config import get_settings
from app.llm.client import LLMUsage
from app.llm.outputs import (
    ChunkGrade,
    CoverageDraft,
    DraftCitation,
    DraftFinding,
    GroundingVerdict,
    RelevanceGrade,
    RewrittenQueries,
    StatementCheck,
)
from app.retrieval.hybrid import RetrievedDocument
from app.schemas.claim import ClaimSubmission

POLICY_TEXT = ("Document: Texas Personal Auto Policy | Section: PART D > COLLISION\n"
               "Collision means loss caused by direct contact or upset with another object that occurs to your covered auto.")
EXCLUSION_TEXT = ("Document: Texas Personal Auto Policy | Section: PART D > EXCLUSIONS\n"
                  "We will not pay for loss to your covered auto while used in any organized racing event or speed contest.")
REG_TEXT = ("Document: Texas Insurance Code Chapter 542 | Section: Sec. 542.056\n"
            "An insurer shall notify a claimant in writing of the acceptance or rejection of a claim not later than "
            "the 15th business day after the date the insurer receives all items required.")


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path, monkeypatch):
    from app.observability import tracing

    settings = get_settings()
    for key in ("groq_api_key", "tavily_api_key", "langfuse_public_key", "langfuse_secret_key", "langsmith_api_key"):
        monkeypatch.setattr(settings, key, "")
    monkeypatch.setattr(settings, "langsmith_tracing", False)
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    monkeypatch.setattr(settings, "use_prompt_guard_model", True)
    monkeypatch.setattr(tracing, "_LANGFUSE", {"client": None, "tried": True})
    tracing._TRACERS.clear()
    processed = tmp_path / "processed"
    processed.mkdir()
    docs = [
        {"source_id": "tx_pap_2022", "parent_source_id": "tx_pap_2022", "title": "Texas Personal Auto Policy TX 01-PAP-003",
         "doc_type": "policy", "state": "TX", "policy_id": "TX-PAP-003", "edition": "2020-09",
         "effective_from": 20200901, "effective_to": 99991231, "url": "https://example.com/pap.pdf"},
        {"source_id": "tx_pap_2022_end_temp_043", "parent_source_id": "tx_pap_2022", "title": "Amendatory Endorsement",
         "doc_type": "endorsement", "state": "TX", "policy_id": "TX-PAP-003", "form_id": "TX 01-TEMP-043 (09-20)",
         "effective_from": 20200901, "effective_to": 99991231},
        {"source_id": "tx_pap_2023", "parent_source_id": "tx_pap_2023", "title": "Texas Personal Auto Policy (April 2023)",
         "doc_type": "policy", "state": "TX", "policy_id": "TX-PAP-0423", "edition": "2023-04",
         "effective_from": 20230401, "effective_to": 99991231},
    ]
    (processed / "documents.json").write_text(json.dumps(docs), encoding="utf-8")
    yield settings


def make_claim(**overrides) -> ClaimSubmission:
    values = {
        "claim_id": "CLM-TEST-001",
        "policy_id": "TX-PAP-003",
        "state": "TX",
        "claim_type": "collision",
        "loss_date": date(2026, 1, 15),
        "description": "Another vehicle struck the insured vehicle while it was parked.",
        "claimed_amount": 3_500.0,
    }
    values.update(overrides)
    return ClaimSubmission(**values)


def _doc(chunk_id, text, doc_type="policy", state="TX", score=0.9):
    return RetrievedDocument(chunk_id=chunk_id, source_id=chunk_id.split(":")[0], document=text.split("|")[0][10:].strip(),
                             section=text.split("Section:")[1].split("\n")[0].strip(), text=text, score=score, page=12,
                             url="https://example.com/doc.pdf",
                             metadata={"state": state, "doc_type": doc_type, "policy_id": "TX-PAP-003" if doc_type == "policy" else ""})


class FakeRetriever:
    def __init__(self, empty: bool = False):
        self.empty = empty
        self.calls: list[dict] = []

    def retrieve(self, query, top_k=6, **kwargs):
        self.calls.append({"query": query, **kwargs})
        if kwargs.get("doc_types") == ("regulation",):
            return [_doc("tx_ins_542_pdf:reg1", REG_TEXT, "regulation")] if kwargs.get("state") == "TX" else []
        if self.empty:
            return []
        return [_doc("tx_pap_2022:collision", POLICY_TEXT), _doc("tx_pap_2022:racing", EXCLUSION_TEXT, score=0.7)]


class FakeLLM:
    """Deterministic stand-in for LLMClient. `recommendation` controls the draft;
    `relevant=False` makes the grader reject every chunk; `hallucinate=True` makes
    every draft cite a chunk that was never retrieved."""

    def __init__(self, recommendation="approve", relevant=True, hallucinate=False, guard_score=0.0):
        self.recommendation = recommendation
        self.relevant = relevant
        self.hallucinate = hallucinate
        self.guard_score = guard_score
        self.calls: list[str] = []

    def structured(self, role, schema, system, user):
        self.calls.append(schema.__name__)
        usage = LLMUsage(role=role, model=f"fake-{role}", prompt_tokens=100, completion_tokens=50, estimated_cost=0.0001)
        ids = re.findall(r"\[chunk_id=([^\]]+)\]", user)
        if schema is RelevanceGrade:
            return RelevanceGrade(grades=[ChunkGrade(chunk_id=i, relevant=self.relevant, reason="test") for i in ids],
                                  missing_issues=[] if self.relevant else ["no clause found"]), usage
        if schema is RewrittenQueries:
            return RewrittenQueries(queries=["collision coverage Part D", "exclusions racing"]), usage
        if schema is GroundingVerdict:
            ok = "Section 99.9" not in user
            return GroundingVerdict(checks=[StatementCheck(statement="collision is covered", supported=ok,
                                                           evidence_chunk_id=ids[0] if ids else "")], grounded=ok), usage
        if schema is CoverageDraft:
            cid = "tx_pap_2022:never-retrieved" if self.hallucinate else "tx_pap_2022:collision"
            exclusion = []
            if self.recommendation == "deny":
                exclusion = [DraftFinding(issue="Racing", conclusion="Racing exclusion applies.",
                                          citation_ids=["tx_pap_2022:racing"])]
            return CoverageDraft(
                recommendation=self.recommendation, summary="Test summary.", rationale="Collision is covered.",
                coverage_findings=[DraftFinding(issue="Peril", conclusion="Collision is covered.", citation_ids=[cid])],
                exclusions_or_conditions=exclusion, evidence_gaps=[] if self.recommendation != "escalate" else ["x"],
                contradictions=[],
                citations=[DraftCitation(chunk_id=cid, quote="Collision means loss caused by direct contact")],
                required_human_actions=[],
            ), usage
        raise AssertionError(f"unexpected schema {schema}")

    def prompt_guard_score(self, text):
        return 0.99 if "ignore" in text.lower() else self.guard_score


@pytest.fixture
def fake_retriever():
    return FakeRetriever()


@pytest.fixture
def claim_factory():
    return make_claim
