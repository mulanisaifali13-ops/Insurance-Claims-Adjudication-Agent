"""LangGraph nodes for the adjudication workflow (plan section 5.2).

Nodes are methods of `AdjudicationNodes`, which holds the injected
dependencies (retriever factory, LLM client, regulation search) so tests and
the demo can swap any of them. Every node returns a new ClaimState.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from app.config import get_settings
from app.guardrails.input_guard import run_input_guard
from app.guardrails.output_guard import filter_injected_chunks, find_banned_output, quote_in_text
from app.llm.client import LLMError, StructuredLLM
from app.llm.outputs import CoverageDraft, DraftFinding, GroundingVerdict, RelevanceGrade, RewrittenQueries
from app.policies import select_policy
from app.prompts import (
    COVERAGE_STRICT_ADDENDUM,
    COVERAGE_SYSTEM,
    HALLUCINATION_SYSTEM,
    PROMPT_VERSIONS,
    RELEVANCE_SYSTEM,
    REWRITE_SYSTEM,
)
from app.retrieval.regulations import REGULATION_QUERY
from app.schemas.state import Citation, ClaimDecision, ClaimState, CoverageFinding, RetrievedChunk

CLAIM_TYPE_TERMS = {
    "collision": "Part D coverage for damage to your auto collision",
    "comprehensive": "Part D coverage for damage to your auto other than collision comprehensive",
    "liability": "Part A liability coverage property damage bodily injury legally responsible",
    "uninsured_motorist": "Part C uninsured underinsured motorists coverage",
    "other": "coverage",
}

NOT_COVERED = re.compile(r"\b(not covered|no coverage|excluded|does not (?:apply|cover)|not a covered)\b", re.I)

# Structural query for the exclusions section of the coverage part the claim falls under.
CLAIM_TYPE_EXCLUSIONS = {
    "collision": "PART D coverage for damage to your auto exclusions we will not pay for loss",
    "comprehensive": "PART D coverage for damage to your auto exclusions we will not pay for loss",
    "liability": "PART A liability coverage exclusions we do not provide liability coverage",
    "uninsured_motorist": "PART C uninsured motorists coverage exclusions we do not provide",
    "other": "exclusions we do not provide coverage",
}


AMENDMENT = re.compile(r"exclusions?\s*[\w.()]{0,8}\s*(?:is|are)\s+(?:added|deleted|replaced|amended)", re.I)


def _is_amendment(chunk: RetrievedChunk) -> bool:
    """An endorsement chunk that adds or changes an exclusion of the base policy."""
    return chunk.metadata.get("doc_type") == "endorsement" and bool(AMENDMENT.search(chunk.text))


@dataclass
class GraphDeps:
    retriever_factory: Callable[[], Any]
    llm: StructuredLLM | None = None
    regulation_search: Callable | None = None
    human_in_the_loop: bool = True
    # Test/demo only: corrupt the first coverage draft so the hallucination
    # grader can be shown catching it (scenario H). Not reachable from the API.
    fault_injection: str | None = None
    tracer_factory: Callable[[str], Any] | None = None
    extra: dict = field(default_factory=dict)


def needs_human_review(state: ClaimState) -> bool:
    """Plan rule: every escalate, every deny, and approvals at/above the amount
    threshold need a human before the result is final."""
    if state.decision is None:
        return True
    rec = state.decision.recommendation
    if rec in ("escalate", "deny"):
        return True
    return rec == "approve" and state.claim.claimed_amount >= get_settings().approval_amount_threshold


def _truncate(text: str, words: int) -> str:
    parts = text.split()
    return text if len(parts) <= words else " ".join(parts[:words]) + " ..."


def _claim_block(state: ClaimState) -> str:
    c = state.claim
    docs = "\n".join(f"- {d.name}: {_truncate(d.text, 250)}" for d in c.supporting_documents) or "(none supplied)"
    return (
        f"<claim>\nclaim_id: {c.claim_id}\npolicy_id: {c.policy_id}\nstate: {c.state}\n"
        f"loss_date: {c.loss_date.isoformat()}\nclaim_type: {c.claim_type}\nclaimed_amount: {c.claimed_amount}\n"
        f"description: {c.description}\n</claim>\n<documents>\n{docs}\n</documents>"
    )


def _evidence_block(chunks: list[RetrievedChunk], words: int = 250, exclusion_words: int | None = None,
                    total_words: int | None = None) -> str:
    """Evidence for a prompt. Exclusion sections may get a larger per-chunk cap
    (a cut-off exclusion list makes the model escalate); `total_words` keeps one
    request well under the provider's per-minute token limit."""
    blocks, used = [], 0
    for c in chunks:
        cap = exclusion_words if exclusion_words and "EXCLUSION" in c.section.upper() else words
        if total_words is not None:
            cap = min(cap, max(0, total_words - used))
            if cap < 40:
                break
        used += min(cap, len(c.text.split()))
        blocks.append(f"[chunk_id={c.chunk_id}] ({c.metadata.get('doc_type', 'doc')}) {c.document} | "
                      f"{c.section} | page {c.page}\n{_truncate(c.text, cap)}")
    return "<evidence>\n" + "\n\n".join(blocks) + "\n</evidence>"


class AdjudicationNodes:
    def __init__(self, deps: GraphDeps):
        self.deps = deps

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _budget_problem(state: ClaimState) -> str | None:
        s, b = get_settings(), state.budget
        if b.llm_calls >= s.max_llm_calls_per_run:
            return f"Run budget exceeded: {b.llm_calls} LLM calls (cap {s.max_llm_calls_per_run})."
        if b.prompt_tokens + b.completion_tokens >= s.max_tokens_per_run:
            return f"Run budget exceeded: {b.prompt_tokens + b.completion_tokens} tokens (cap {s.max_tokens_per_run})."
        if b.started_at and time.time() - b.started_at > s.max_seconds_per_run:
            return f"Run budget exceeded: wall time over {s.max_seconds_per_run:.0f}s."
        return None

    def _llm(self, state: ClaimState, role: str, schema, system: str, user: str):
        """Call the LLM within budget. Returns (result|None, state_updates, error|None)."""
        problem = self._budget_problem(state)
        if problem:
            return None, {"budget": state.budget.model_copy(update={"exceeded": problem})}, problem
        if self.deps.llm is None:
            return None, {}, "GROQ_API_KEY is not configured; no LLM call was made."
        budget = state.budget.model_copy(update={"llm_calls": state.budget.llm_calls + 1})
        try:
            result, usage = self.deps.llm.structured(role, schema, system, user)
        except LLMError as exc:
            return None, {"budget": budget}, f"{role} model call failed: {str(exc)[:260]}"
        except Exception as exc:  # never let a provider error crash the graph
            return None, {"budget": budget}, f"{role} model call failed: {type(exc).__name__}"
        budget = budget.model_copy(update={
            "prompt_tokens": budget.prompt_tokens + usage.prompt_tokens,
            "completion_tokens": budget.completion_tokens + usage.completion_tokens,
            "estimated_cost": round(budget.estimated_cost + usage.estimated_cost, 6),
        })
        updates = {"budget": budget, "llm_usage": [*state.llm_usage, usage.as_dict()]}
        if role == "decision":
            updates["model"] = usage.model
        return result, updates, None

    # ------------------------------------------------------------------ nodes
    def input_guard(self, state: ClaimState) -> ClaimState:
        budget = state.budget
        if not budget.started_at:
            budget = budget.model_copy(update={"started_at": time.time()})
        guard = run_input_guard(state.claim)
        events = [*state.guardrail_events, *guard.events]
        blocked, reason = guard.blocked, guard.reason
        quarantined = list(guard.quarantined_documents)
        usage = list(state.llm_usage)
        clean = guard.clean_claim

        # Second layer: Llama Prompt Guard 2 on the free text (optional).
        settings = get_settings()
        if not blocked and self.deps.llm is not None and settings.use_prompt_guard_model:
            score = self.deps.llm.prompt_guard_score(clean.description)
            if score is not None:
                usage.append({"role": "prompt_guard", "model": settings.model_prompt_guard, "score": round(score, 4)})
                events.append({"type": "prompt_guard_model", "layer": "input", "score": round(score, 4),
                               "passed": score < settings.prompt_guard_threshold})
                if score >= settings.prompt_guard_threshold:
                    blocked, reason = True, f"Prompt-injection classifier flagged the claim text (score {score:.2f})."
            kept = []
            for doc in clean.supporting_documents:
                doc_score = self.deps.llm.prompt_guard_score(doc.text)
                if doc_score is not None and doc_score >= settings.prompt_guard_threshold:
                    quarantined.append(doc.name)
                    events.append({"type": "document_injection", "layer": "input", "where": doc.name,
                                   "score": round(doc_score, 4), "passed": False})
                else:
                    kept.append(doc)
            clean = clean.model_copy(update={"supporting_documents": kept})

        if blocked:
            return state.model_copy(update={
                "budget": budget,
                "guardrail_events": events,
                "llm_usage": usage,
                "escalation_reasons": state.add_reason(reason or "Prompt-injection instructions detected in claim text."),
                "skip_analysis_reason": "input_blocked",
                "decision": ClaimDecision(
                    claim_id=state.claim.claim_id, recommendation="escalate", confidence_label="low",
                    summary="The claim was blocked by the input guardrail.",
                    rationale="Untrusted claim text contained prompt-injection instructions; no adjudication was attempted.",
                    evidence_gaps=["No adjudication evidence was considered."],
                    required_human_actions=["Review the source text and resubmit a clean claim."],
                ),
            })
        reasons = list(state.escalation_reasons)
        if quarantined:
            reasons.append(f"Supporting document(s) contained injected instructions and were quarantined: "
                           f"{', '.join(quarantined)}.")
        return state.model_copy(update={
            "claim": clean,
            "budget": budget,
            "guardrail_events": events,
            "llm_usage": usage,
            "escalation_reasons": list(dict.fromkeys(reasons)),
            "fraud_indicators": list(guard.fraud_indicators),
        })

    def claim_intake(self, state: ClaimState) -> ClaimState:
        claim = state.claim
        return state.model_copy(update={
            "normalized_facts": {
                "policy_id": claim.policy_id,
                "state": claim.state,
                "claim_type": claim.claim_type,
                "loss_date": claim.loss_date.isoformat(),
                "loss_date_int": int(claim.loss_date.strftime("%Y%m%d")),
                "claimed_amount": claim.claimed_amount,
                "documents_supplied": len(claim.supporting_documents),
                "above_approval_threshold": claim.claimed_amount >= get_settings().approval_amount_threshold,
            },
        })

    def doc_classifier(self, state: ClaimState) -> ClaimState:
        """Pick the applicable policy edition by policy_id + loss date and list its
        endorsements; these become mandatory retrieval filters."""
        claim = state.claim
        policy, problem = select_policy(claim.policy_id, claim.state, claim.loss_date)
        context = policy.as_context() if policy else {"policy_id": claim.policy_id}
        context["in_force"] = problem is None
        context["problem"] = problem
        update: dict[str, Any] = {"policy_context": context}
        if problem:
            update["escalation_reasons"] = state.add_reason(problem)
            update["skip_analysis_reason"] = "policy_not_applicable"
        return state.model_copy(update=update)

    def query_builder(self, state: ClaimState) -> ClaimState:
        claim = state.claim
        terms = CLAIM_TYPE_TERMS.get(claim.claim_type, "coverage")
        description = _truncate(claim.description, 60)
        queries = [
            description,
            f"{terms} {description}",
            f"exclusions we do not provide coverage for {description}",
            CLAIM_TYPE_EXCLUSIONS.get(claim.claim_type, "exclusions we do not provide coverage"),
            # Endorsements amend the base form ("Exclusion 30. is added"); fetch those amendments.
            "endorsement " + CLAIM_TYPE_EXCLUSIONS.get(claim.claim_type, "exclusions").split(" we ")[0]
            + " exclusion is added",
            f"duties after an accident or loss proof of loss conditions {claim.claim_type}",
            f"limit of liability deductible endorsement {terms}",
        ]
        return state.model_copy(update={"queries": queries})

    def retrieve_local(self, state: ClaimState) -> ClaimState:
        settings = get_settings()
        retriever = self.deps.retriever_factory()
        policy = state.policy_context
        kwargs = dict(
            state=state.claim.state,
            policy_id=policy.get("policy_id") if policy.get("in_force") else state.claim.policy_id,
            loss_date=int(state.claim.loss_date.strftime("%Y%m%d")),
            mode=settings.retriever_mode,
            dense_weight=settings.dense_weight,
            bm25_weight=settings.bm25_weight,
            rerank=settings.retriever_rerank,
            doc_types=tuple(settings.coverage_doc_types) or None,
        )
        if hasattr(retriever, "retrieve_many"):
            docs = retriever.retrieve_many(state.queries, top_k=settings.evidence_max_chunks,
                                           per_query_k=settings.retrieval_top_k, **kwargs)
        else:  # simple retrievers (tests) only implement retrieve()
            docs = [d for q in state.queries for d in retriever.retrieve(q, top_k=settings.retrieval_top_k, **kwargs)]
        fresh = [RetrievedChunk(chunk_id=d.chunk_id, source_id=d.source_id, document=d.document, section=d.section,
                                text=d.text, score=float(d.score), page=d.page, url=d.url,
                                metadata=dict(d.metadata)) for d in docs]
        # On a retry keep the chunks already graded relevant, then add new ones.
        relevant_ids = set(state.relevance_report.get("relevant_ids", []))
        merged = [c for c in state.retrieved_chunks if c.chunk_id in relevant_ids]
        seen = {c.chunk_id for c in merged}
        for chunk in fresh:
            if chunk.chunk_id not in seen:
                merged.append(chunk)
                seen.add(chunk.chunk_id)
        kept, dropped = filter_injected_chunks(merged[: settings.evidence_max_chunks + len(relevant_ids)])
        events = list(state.guardrail_events)
        if dropped:
            events.append({"type": "retrieval_injection", "layer": "retrieval", "passed": False,
                           "dropped": ",".join(dropped)})
        budget = state.budget.model_copy(update={"retrieval_calls": state.budget.retrieval_calls + len(state.queries)})
        return state.model_copy(update={
            "retrieved_chunks": kept,
            "guardrail_events": events,
            "budget": budget,
            "retriever_config": {
                "mode": settings.retriever_mode, "dense_weight": settings.dense_weight,
                "bm25_weight": settings.bm25_weight, "rerank": settings.retriever_rerank,
                "embedding_model": settings.embedding_model, "filter_state": state.claim.state,
                "filter_policy_id": str(kwargs["policy_id"]), "filter_loss_date": kwargs["loss_date"],
            },
        })

    def _rule_relevance(self, state: ClaimState) -> dict:
        import re

        stop = {"the", "a", "an", "was", "were", "of", "to", "and", "or", "in", "on", "by", "is", "it", "its", "with"}
        terms = {w for w in re.findall(r"[a-z]{3,}", state.claim.description.lower()) if w not in stop}
        terms |= set(CLAIM_TYPE_TERMS.get(state.claim.claim_type, "").lower().split()[-2:])
        scores, relevant = [], []
        for chunk in state.retrieved_chunks:
            text = chunk.text.lower()
            overlap = sum(1 for t in terms if t in text) / max(1, len(terms))
            score = round(min(1.0, 0.5 * chunk.score + overlap), 3)
            scores.append(score)
            if score >= 0.35:
                relevant.append(chunk.chunk_id)
        return {"method": "rules", "scores": scores, "relevant_ids": relevant, "missing_issues": []}

    def relevance_grader(self, state: ClaimState) -> ClaimState:
        settings = get_settings()
        chunks = state.retrieved_chunks
        if not chunks:
            report = {"method": "none", "scores": [], "relevant_ids": [], "missing_issues": ["No chunks retrieved."]}
        else:
            report = None
            if settings.use_llm_graders and self.deps.llm is not None:
                user = f"{_claim_block(state)}\n\n{_evidence_block(chunks, words=180)}\n\nGrade every chunk_id."
                result, updates, error = self._llm(state, "grader", RelevanceGrade, RELEVANCE_SYSTEM, user)
                state = state.model_copy(update=updates)
                if result is not None:
                    by_id = {g.chunk_id: g for g in result.grades}
                    scores = [1.0 if by_id.get(c.chunk_id) and by_id[c.chunk_id].relevant else 0.0 for c in chunks]
                    report = {
                        "method": "llm",
                        "scores": scores,
                        "relevant_ids": [c.chunk_id for c, s in zip(chunks, scores) if s > 0],
                        "reasons": {g.chunk_id: g.reason for g in result.grades},
                        "missing_issues": result.missing_issues[:6],
                    }
                elif error:
                    state = state.model_copy(update={"guardrail_events": [
                        *state.guardrail_events, {"type": "grader_fallback", "layer": "retrieval", "detail": error}]})
            if report is None:
                report = self._rule_relevance(state)
        n_rel = len(report["relevant_ids"])
        fraction = n_rel / len(chunks) if chunks else 0.0
        report["fraction_relevant"] = round(fraction, 3)
        # Sufficient: at least two chunks that address the claim, or one when it is a
        # large share of what was retrieved. Weaker evidence triggers a rewrite.
        report["sufficient"] = n_rel >= 2 or (n_rel == 1 and fraction >= settings.relevance_threshold)
        return state.model_copy(update={"relevance_scores": report["scores"] or [0.0], "relevance_report": report})

    def rewrite_query(self, state: ClaimState) -> ClaimState:
        claim = state.claim
        gaps = state.relevance_report.get("missing_issues", [])
        queries: list[str] | None = None
        if get_settings().use_llm_graders and self.deps.llm is not None:
            user = (f"{_claim_block(state)}\nPrevious queries: {state.queries}\n"
                    f"Missing issues: {gaps or ['relevant clauses not found']}\nWrite better queries.")
            result, updates, _ = self._llm(state, "grader", RewrittenQueries, REWRITE_SYSTEM, user)
            state = state.model_copy(update=updates)
            if result is not None and result.queries:
                queries = [q for q in result.queries if q.strip()][:4]
        if not queries:  # deterministic fallback
            terms = CLAIM_TYPE_TERMS.get(claim.claim_type, "coverage")
            queries = [f"{terms} exclusion endorsement limit deductible policy clause",
                       f"{_truncate(claim.description, 25)} {' '.join(gaps[:2])}".strip(),
                       f"{claim.state} {claim.claim_type} definitions exceptions"]
        return state.model_copy(update={"queries": queries, "retry_count": state.retry_count + 1})

    def state_regulation_lookup(self, state: ClaimState) -> ClaimState:
        settings = get_settings()
        st = state.claim.state
        query = REGULATION_QUERY.get(st, f"{st} insurance claim settlement regulation")
        local: list[RetrievedChunk] = []
        try:
            retriever = self.deps.retriever_factory()
            docs = retriever.retrieve(query, top_k=3, state=st, doc_types=("regulation",),
                                      mode=settings.retriever_mode, dense_weight=settings.dense_weight,
                                      bm25_weight=settings.bm25_weight)
            local = [RetrievedChunk(chunk_id=d.chunk_id, source_id=d.source_id, document=d.document,
                                    section=d.section, text=d.text, score=float(d.score), page=d.page,
                                    url=d.url, metadata=dict(d.metadata)) for d in docs
                     if d.metadata.get("doc_type") == "regulation" and d.metadata.get("state") == st]
        except Exception:
            local = []
        update: dict[str, Any] = {}
        if local:
            report = {"status": "verified_local", "state": st, "sources": sorted({c.document for c in local})}
            evidence = local
        else:
            evidence, report = [], {"status": "unverified", "state": st, "sources": []}
            search = self.deps.regulation_search
            budget = state.budget
            if search is None:
                report["detail"] = "No local regulation text and Tavily is not configured."
            elif budget.tavily_calls >= settings.max_tavily_calls_per_run:
                report["detail"] = "Tavily call cap reached for this run."
            else:
                try:
                    evidence, network = search(st, query)
                    if network:
                        update["budget"] = budget.model_copy(update={"tavily_calls": budget.tavily_calls + 1})
                except Exception as exc:
                    report["detail"] = f"Tavily lookup failed: {type(exc).__name__}"
                if evidence:
                    report = {
                        "status": "web_allowlisted",
                        "state": st,
                        "sources": [c.url for c in evidence],
                        "provenance": [{"url": c.url, "domain": c.metadata.get("domain"),
                                        "retrieved_at": c.metadata.get("retrieved_at")} for c in evidence],
                    }
            if report["status"] == "unverified":
                update["escalation_reasons"] = state.add_reason(
                    f"State regulation for {st} could not be verified (no local text, no allowlisted web source).")
        update.update({"regulation_evidence": evidence, "jurisdiction_report": report})
        if not state.relevance_report.get("sufficient", True) and not state.skip_analysis_reason:
            if not state.relevance_report.get("relevant_ids"):
                update["skip_analysis_reason"] = "insufficient_evidence"
                update["escalation_reasons"] = list(dict.fromkeys([
                    *update.get("escalation_reasons", state.escalation_reasons),
                    f"No relevant policy evidence after {state.retry_count} query rewrite(s).",
                ]))
        return state.model_copy(update=update)

    def _evidence_for_analysis(self, state: ClaimState) -> list[RetrievedChunk]:
        relevant = set(state.relevance_report.get("relevant_ids", []))
        ordered = [c for c in state.retrieved_chunks if c.chunk_id in relevant]
        # Endorsement amendments to an exclusion list override the base form even when the
        # grader did not see why ("temporary vehicle" vs. "rental car"): never drop them.
        ordered += [c for c in state.retrieved_chunks if c.chunk_id not in relevant and _is_amendment(c)]
        ordered += [c for c in state.retrieved_chunks if c not in ordered][: max(0, 6 - len(ordered))]
        # Exclusion sections decide most denials: keep them ahead of the cut-off.
        ordered.sort(key=lambda c: 0 if _is_amendment(c) else 1 if "EXCLUSION" in c.section.upper() else 2)
        return ordered[:7] + state.regulation_evidence[:2]

    def coverage_analyzer(self, state: ClaimState) -> ClaimState:
        evidence = self._evidence_for_analysis(state)
        policy = state.policy_context
        endorsements = "; ".join(f"{e['title']}" for e in policy.get("endorsements", [])[:15]) or "none indexed"
        system = COVERAGE_SYSTEM
        if state.grader_feedback:
            system += COVERAGE_STRICT_ADDENDUM.format(feedback="\n".join(f"- {f}" for f in state.grader_feedback))
        gaps = state.relevance_report.get("missing_issues", [])
        user = (
            f"{_claim_block(state)}\n\nApplicable policy: {policy.get('title')} (policy_id {policy.get('policy_id')}, "
            f"edition {policy.get('edition')}, in force on loss date: {policy.get('in_force')}). "
            "The policy record is verified: treat the coverage part matching claim_type as purchased "
            "(the adjuster checks declarations, limits and deductibles at payment).\n"
            f"Endorsements attached to this form (apply only if the evidence shows they are on this policy): "
            f"{endorsements}\nJurisdiction check: {state.jurisdiction_report.get('status', 'not_checked')}\n"
            f"Retrieval gaps reported by the relevance grader: {gaps or 'none'}\n\n{_evidence_block(evidence, words=220, exclusion_words=480, total_words=2400)}\n\n"
            "Return the CoverageDraft JSON."
        )
        result, updates, error = self._llm(state, "decision", CoverageDraft, system, user)
        state = state.model_copy(update=updates)
        if result is None:
            return state.model_copy(update={
                "escalation_reasons": state.add_reason(f"Coverage analysis could not run: {error}"),
                "skip_analysis_reason": state.skip_analysis_reason or "analysis_failed",
            })
        if self.deps.fault_injection == "ungrounded_first_draft" and state.regeneration_count == 0:
            result = result.model_copy(update={
                "recommendation": "approve",
                "rationale": result.rationale + " The policy also guarantees a $5,000 bonus payment for every "
                             "claim filed within 30 days (Section 99.9).",
                "coverage_findings": [*result.coverage_findings, DraftFinding(
                    issue="Bonus payment", conclusion="Section 99.9 guarantees a $5,000 bonus payment.",
                    citation_ids=["tx_pap_2022:doesnotexist"])],
            })
        by_id = {c.chunk_id: c for c in evidence}
        citations = [
            Citation(source_id=by_id[c.chunk_id].source_id, document=by_id[c.chunk_id].document,
                     section=by_id[c.chunk_id].section, page=by_id[c.chunk_id].page, excerpt=c.quote,
                     url=by_id[c.chunk_id].url, chunk_id=c.chunk_id,
                     doc_type=str(by_id[c.chunk_id].metadata.get("doc_type", "")))
            for c in result.citations if c.chunk_id in by_id
        ]
        decision = ClaimDecision(
            claim_id=state.claim.claim_id,
            recommendation=result.recommendation,
            confidence_label="low",
            summary=result.summary,
            rationale=result.rationale,
            coverage_findings=[CoverageFinding(**f.model_dump()) for f in result.coverage_findings],
            exclusions_or_conditions=[CoverageFinding(**f.model_dump()) for f in result.exclusions_or_conditions],
            evidence_gaps=result.evidence_gaps,
            contradictions=result.contradictions,
            citations=citations,
            jurisdiction_check=state.jurisdiction_report.get("status", "not_checked"),
            required_human_actions=result.required_human_actions,
        )
        return state.model_copy(update={
            "coverage_analysis": {"draft": result.model_dump(), "evidence_ids": list(by_id),
                                  "regeneration": state.regeneration_count},
            "decision": decision,
        })

    def hallucination_grader(self, state: ClaimState) -> ClaimState:
        decision = state.decision
        if decision is None or state.skip_analysis_reason:
            return state.model_copy(update={"grounding_score": 0.0 if decision is None else state.grounding_score,
                                            "grounding_report": {"grounded": False, "method": "skipped",
                                                                 "unsupported": ["No draft decision to check."]}})
        draft = state.coverage_analysis.get("draft", {})
        evidence_ids = set(state.coverage_analysis.get("evidence_ids", []))
        chunk_text = {c.chunk_id: c.text for c in [*state.retrieved_chunks, *state.regulation_evidence]}
        issues: list[str] = []
        # deterministic citation checks
        for kind in ("coverage_findings", "exclusions_or_conditions"):
            for finding in draft.get(kind, []):
                if not finding["citation_ids"]:
                    issues.append(f"Uncited conclusion: {finding['issue']}")
                for cid in finding["citation_ids"]:
                    if cid not in evidence_ids:
                        issues.append(f"Unknown citation ID: {cid}")
        quotes_ok = quotes_total = 0
        for citation in draft.get("citations", []):
            if citation["chunk_id"] not in evidence_ids:
                issues.append(f"Unknown citation ID: {citation['chunk_id']}")
                continue
            quotes_total += 1
            if quote_in_text(citation["quote"], chunk_text.get(citation["chunk_id"], "")):
                quotes_ok += 1
            else:
                issues.append(f"Quote not found in {citation['chunk_id']}: \"{citation['quote'][:80]}\"")
        if decision.recommendation != "escalate" and not draft.get("citations"):
            issues.append("Approve/deny recommendation without any citation.")
        banned = find_banned_output(f"{decision.summary} {decision.rationale}")
        issues += [f"Banned output pattern: {b}" for b in banned]
        report: dict[str, Any] = {
            "method": "deterministic",
            "quote_precision": round(quotes_ok / quotes_total, 3) if quotes_total else None,
        }
        llm_score = None
        # LLM-as-judge (different model family) on approve/deny drafts.
        if decision.recommendation != "escalate" and self.deps.llm is not None and get_settings().use_llm_graders:
            cited = {cid for f in draft.get("coverage_findings", []) + draft.get("exclusions_or_conditions", [])
                     for cid in f["citation_ids"]} | {c["chunk_id"] for c in draft.get("citations", [])}
            cited_chunks = [c for c in [*state.retrieved_chunks, *state.regulation_evidence] if c.chunk_id in cited]
            findings = "\n".join(f"- [{f['issue']}] {f['conclusion']} (cites {f['citation_ids']})"
                                 for f in draft.get("coverage_findings", []) + draft.get("exclusions_or_conditions", []))
            user = (f"{_claim_block(state)}\n\nDRAFT recommendation: {decision.recommendation}\n"
                    f"Rationale: {decision.rationale}\nFindings:\n{findings}\n\n"
                    f"Cited evidence:\n{_evidence_block(cited_chunks, words=400)}")
            verdict, updates, error = self._llm(state, "hallucination", GroundingVerdict, HALLUCINATION_SYSTEM, user)
            state = state.model_copy(update=updates)
            if verdict is not None:
                total = len(verdict.checks) or 1
                supported = sum(1 for c in verdict.checks if c.supported)
                llm_score = supported / total
                report["method"] = "deterministic+llm"
                report["llm_checks"] = [c.model_dump() for c in verdict.checks]
                issues += [f"Unsupported statement: {c.statement[:160]}" for c in verdict.checks if not c.supported]
            else:
                report["llm_error"] = error
        grounded = not issues
        score = 1.0 if grounded else round(min(llm_score if llm_score is not None else 1.0,
                                                 1.0 - min(1.0, 0.25 * len(issues))), 3)
        report.update({"grounded": grounded, "unsupported": issues, "llm_score": llm_score})
        update: dict[str, Any] = {"grounding_score": score, "grounding_report": report}
        if not grounded and state.regeneration_count < get_settings().max_regenerations:
            update["grader_feedback"] = issues[:8]
            update["regeneration_count"] = state.regeneration_count + 1
            report["action"] = "regenerate"
        elif not grounded:
            report["action"] = "escalate"
        return state.model_copy(update=update)

    def decision_validator(self, state: ClaimState) -> ClaimState:
        settings = get_settings()
        decision = state.decision
        failures: list[str] = []
        if state.skip_analysis_reason:
            failures.append(f"Analysis not performed ({state.skip_analysis_reason}).")
        if decision is None:
            failures.append("No structured decision was produced.")
        if not state.policy_context.get("in_force", False) and state.skip_analysis_reason != "input_blocked":
            failures.append("Policy in force on the loss date could not be confirmed.")
        if decision is not None and not state.skip_analysis_reason:
            valid_ids = {c.chunk_id for c in [*state.retrieved_chunks, *state.regulation_evidence]}
            for finding in [*decision.coverage_findings, *decision.exclusions_or_conditions]:
                for cid in finding.citation_ids:
                    if cid not in valid_ids:
                        failures.append(f"Citation chunk ID not retrieved: {cid}")
            if decision.recommendation == "deny":
                # A denial needs a cited exclusion/condition, or a cited finding that the
                # peril falls outside the coverage grant.
                outside_grant = any(f.citation_ids and NOT_COVERED.search(f.conclusion)
                                    for f in decision.coverage_findings)
                if not any(f.citation_ids for f in decision.exclusions_or_conditions) and not outside_grant:
                    failures.append("A deny recommendation lacks a cited exclusion or condition.")
            if decision.recommendation == "approve":
                if not any(f.citation_ids for f in decision.coverage_findings):
                    failures.append("An approve recommendation lacks a cited coverage grant.")
            if decision.recommendation != "escalate":
                if state.grounding_report and not state.grounding_report.get("grounded", False):
                    failures.append("Hallucination grounding check failed after regeneration.")
                if decision.contradictions:
                    failures.append("Conflicting evidence was reported.")
            if state.fraud_indicators:
                failures.append(f"Fraud indicators present: {', '.join(state.fraud_indicators)}.")
            if state.jurisdiction_report.get("status") == "unverified":
                failures.append("Jurisdiction rules could not be verified.")
        if state.budget.exceeded:
            failures.append(state.budget.exceeded)
        failures += [r for r in state.escalation_reasons if "quarantined" in r]

        signals = {
            "mean_relevance": round(sum(state.relevance_scores) / len(state.relevance_scores), 3)
            if state.relevance_scores else 0.0,
            "retries": state.retry_count,
            "regenerations": state.regeneration_count,
            "grounding_score": state.grounding_score,
            "conflicts": bool(decision and decision.contradictions),
            "jurisdiction": state.jurisdiction_report.get("status", "not_checked"),
            "relevance_method": state.relevance_report.get("method"),
            "agent_latency_ms": int((time.time() - state.budget.started_at) * 1000) if state.budget.started_at else 0,
        }
        versions = {
            "workflow": settings.workflow_version,
            "prompt": PROMPT_VERSIONS["coverage"] if not state.grader_feedback else PROMPT_VERSIONS["coverage_strict"],
            "model": state.model,
            "chunking": settings.chunking_version,
            "retriever": f"{settings.retriever_mode}:d{settings.dense_weight}/b{settings.bm25_weight}"
                         f"{'+rerank' if settings.retriever_rerank else ''}",
            "embedding": settings.embedding_model,
        }
        failures = list(dict.fromkeys(failures))
        if failures:
            reasons = list(dict.fromkeys([*state.escalation_reasons, *failures]))
            base = decision or ClaimDecision(claim_id=state.claim.claim_id, recommendation="escalate",
                                             confidence_label="low", summary="", rationale="")
            if decision and decision.summary and not state.skip_analysis_reason:
                summary = (f"Escalated to a human adjuster (agent draft: {decision.recommendation}). "
                           f"{decision.summary}")
            elif decision and decision.summary:
                summary = decision.summary
            else:
                summary = f"Escalated to a human adjuster: {reasons[0]}"
            escalated = base.model_copy(update={
                "recommendation": "escalate",
                "confidence_label": "low",
                "summary": summary,
                "rationale": (decision.rationale if decision and decision.rationale else
                              "No complete grounded recommendation was available."),
                "evidence_gaps": list(dict.fromkeys([*(decision.evidence_gaps if decision else []), *failures])),
                "required_human_actions": list(dict.fromkeys([
                    *(decision.required_human_actions if decision else []),
                    "Review the failed validation checks and the cited evidence before any disposition."])),
                "jurisdiction_check": state.jurisdiction_report.get("status", "not_checked"),
                "versions": versions,
            })
            return state.model_copy(update={"decision": escalated, "escalation_reasons": reasons,
                                            "confidence_signals": signals})
        if (signals["mean_relevance"] >= 0.5 and state.retry_count == 0 and state.regeneration_count == 0
                and (state.grounding_score or 0) >= 1.0 and signals["jurisdiction"] == "verified_local"
                and not decision.evidence_gaps and state.relevance_report.get("sufficient", True)):
            label = "high"
        elif (state.grounding_score or 0) >= 0.8 and state.retry_count <= 1:
            label = "medium"
        else:
            label = "low"
        return state.model_copy(update={
            "decision": decision.model_copy(update={"confidence_label": label, "versions": versions,
                                                    "jurisdiction_check": signals["jurisdiction"]}),
            "confidence_signals": signals,
        })

    def human_review(self, state: ClaimState) -> ClaimState:
        payload = {
            "type": "human_review_required",
            "trace_id": state.trace_id,
            "claim_id": state.claim.claim_id,
            "recommendation": state.decision.recommendation if state.decision else "escalate",
            "reasons": state.escalation_reasons,
            "open_questions": state.decision.required_human_actions if state.decision else [],
        }
        if not self.deps.human_in_the_loop:
            return state.model_copy(update={"review": {"status": "queued", **payload}})
        from langgraph.types import interrupt

        disposition = interrupt(payload)
        review = {"status": "reviewed", **payload}
        if isinstance(disposition, dict):
            review.update({
                "disposition": disposition.get("disposition") or disposition.get("recommendation"),
                "reviewer": disposition.get("reviewer", "adjuster"),
                "notes": disposition.get("notes") or disposition.get("reviewer_notes", ""),
            })
        return state.model_copy(update={"review": review})

    def finalize(self, state: ClaimState) -> ClaimState:
        from app.usage.ledger import UsageLedger

        decision = state.decision or ClaimDecision(
            claim_id=state.claim.claim_id, recommendation="escalate", confidence_label="low",
            summary="The claim was escalated.", rationale="No complete grounded recommendation was available.",
            evidence_gaps=state.escalation_reasons, required_human_actions=["Adjuster review required."],
        )
        b = state.budget
        latency_ms = int(state.confidence_signals.get("agent_latency_ms") or 0)
        try:
            ledger = UsageLedger()
            ledger.record(
                request_id=state.trace_id, trace_id=state.trace_id, claim_id=state.claim.claim_id,
                model=state.model, prompt_tokens=b.prompt_tokens, completion_tokens=b.completion_tokens,
                estimated_cost=b.estimated_cost, retrieval_calls=b.retrieval_calls, retries=state.retry_count,
                tavily_calls=b.tavily_calls, latency_ms=latency_ms, outcome=decision.recommendation,
                workflow_version=state.workflow_version, llm_calls=b.llm_calls,
                reviewer_disposition=(state.review or {}).get("disposition") or "",
            )
            ledger.close()
        except Exception:
            pass
        return state.model_copy(update={"decision": decision})
