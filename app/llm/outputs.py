"""Schemas the LLM must return (strict JSON). Every field is required and there
are no nulls, so the same schema works in Groq strict mode for every model.
The model only ever references chunk IDs; document names, pages and URLs are
filled in by code from the retrieved chunks, never by the model."""

from typing import Literal

from pydantic import BaseModel, Field


class ChunkGrade(BaseModel):
    chunk_id: str
    relevant: bool
    reason: str = Field(description="One short sentence.")


class RelevanceGrade(BaseModel):
    grades: list[ChunkGrade]
    missing_issues: list[str] = Field(
        description="Claim issues no chunk addresses, e.g. 'no exclusion text for racing'."
    )


class RewrittenQueries(BaseModel):
    queries: list[str] = Field(description="2 to 4 search queries using policy/statute vocabulary.")


class DraftFinding(BaseModel):
    issue: str
    conclusion: str
    citation_ids: list[str] = Field(description="Exact chunk_id values from the evidence.")


class DraftCitation(BaseModel):
    chunk_id: str = Field(description="Exact chunk_id from the evidence.")
    quote: str = Field(description="A short verbatim quote (5-30 words) copied from that chunk.")


class CoverageDraft(BaseModel):
    recommendation: Literal["approve", "deny", "escalate"]
    summary: str
    rationale: str
    coverage_findings: list[DraftFinding]
    exclusions_or_conditions: list[DraftFinding]
    evidence_gaps: list[str]
    contradictions: list[str]
    citations: list[DraftCitation]
    required_human_actions: list[str]


class StatementCheck(BaseModel):
    statement: str
    supported: bool
    evidence_chunk_id: str = Field(description="chunk_id that supports it, or '' if none.")


class GroundingVerdict(BaseModel):
    checks: list[StatementCheck]
    grounded: bool
