from typing import Any, Literal

from pydantic import BaseModel, Field

from app.schemas.claim import ClaimSubmission

Scalar = str | int | float | bool


class Citation(BaseModel):
    source_id: str
    document: str
    section: str
    page: int | None = None
    excerpt: str
    url: str | None = None
    chunk_id: str | None = None
    doc_type: str | None = None


class RetrievedChunk(BaseModel):
    chunk_id: str
    source_id: str
    document: str
    section: str
    text: str
    score: float = Field(ge=0)
    page: int | None = None
    url: str | None = None
    metadata: dict[str, Scalar] = Field(default_factory=dict)


class CoverageFinding(BaseModel):
    issue: str
    conclusion: str
    citation_ids: list[str] = Field(default_factory=list)


class ClaimDecision(BaseModel):
    claim_id: str
    recommendation: Literal["approve", "deny", "escalate"]
    confidence_label: Literal["low", "medium", "high"]
    summary: str
    rationale: str
    coverage_findings: list[CoverageFinding] = Field(default_factory=list)
    exclusions_or_conditions: list[CoverageFinding] = Field(default_factory=list)
    evidence_gaps: list[str] = Field(default_factory=list)
    contradictions: list[str] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    jurisdiction_check: str = "not_checked"
    required_human_actions: list[str] = Field(default_factory=list)
    versions: dict[str, str] = Field(default_factory=dict)


class RunBudget(BaseModel):
    """Per-run usage counters checked against the caps in Settings."""

    started_at: float = 0.0
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost: float = 0.0
    tavily_calls: int = 0
    retrieval_calls: int = 0
    exceeded: str | None = None


class ClaimState(BaseModel):
    claim: ClaimSubmission
    trace_id: str
    normalized_facts: dict[str, Scalar] = Field(default_factory=dict)
    policy_context: dict[str, Any] = Field(default_factory=dict)
    queries: list[str] = Field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    relevance_scores: list[float] = Field(default_factory=list)
    relevance_report: dict[str, Any] = Field(default_factory=dict)
    retry_count: int = 0
    regulation_evidence: list[RetrievedChunk] = Field(default_factory=list)
    jurisdiction_report: dict[str, Any] = Field(default_factory=dict)
    coverage_analysis: dict[str, Any] = Field(default_factory=dict)
    regeneration_count: int = 0
    grader_feedback: list[str] = Field(default_factory=list)
    grounding_score: float | None = None
    grounding_report: dict[str, Any] = Field(default_factory=dict)
    decision: ClaimDecision | None = None
    confidence_signals: dict[str, Any] = Field(default_factory=dict)
    escalation_reasons: list[str] = Field(default_factory=list)
    skip_analysis_reason: str | None = None
    guardrail_events: list[dict[str, Any]] = Field(default_factory=list)
    fraud_indicators: list[str] = Field(default_factory=list)
    budget: RunBudget = Field(default_factory=RunBudget)
    llm_usage: list[dict[str, Any]] = Field(default_factory=list)
    node_timeline: list[dict[str, Any]] = Field(default_factory=list)
    review: dict[str, Any] | None = None
    workflow_version: str = "1.0.0"
    prompt_version: str = "coverage-v5"
    model: str = "not_configured"
    chunking_version: str = "structure-first-v2"
    retriever_config: dict[str, Scalar] = Field(default_factory=dict)

    def add_reason(self, reason: str) -> list[str]:
        """Return escalation reasons with `reason` appended once."""
        return list(dict.fromkeys([*self.escalation_reasons, reason]))
