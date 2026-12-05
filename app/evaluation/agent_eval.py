"""End-to-end agent evaluation on the labelled claims.

Each claim goes through the REAL graph with only the claim fields (the label is
hidden from the agent and compared afterwards). Produces per-claim records
(also the input for Ragas) and a summary with decision accuracy, per-class
precision/recall, confusion matrix, unsafe auto-decision rate, escalation
recall, injection resistance, citation validity, grounding, latency and cost.
"""

from __future__ import annotations

import json
import statistics
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Callable

from app.evaluation.safety import evaluate_safety
from app.guardrails.output_guard import quote_in_text
from app.schemas.claim import ClaimSubmission
from app.schemas.state import ClaimState

LABELS = ("approve", "deny", "escalate")
CLAIM_FIELDS = set(ClaimSubmission.model_fields)


def load_labeled_claims(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def response_text(state: ClaimState) -> str:
    d = state.decision
    if d is None:
        return "No decision produced."
    parts = [f"Recommendation: {d.recommendation}.", d.summary, d.rationale]
    parts += [f"{f.issue}: {f.conclusion}" for f in d.coverage_findings]
    parts += [f"{f.issue}: {f.conclusion}" for f in d.exclusions_or_conditions]
    return "\n".join(p for p in parts if p)


def citation_stats(state: ClaimState) -> tuple[int, int, int, int]:
    """(valid citations, total citations, cited findings, total findings)."""
    if state.decision is None:
        return 0, 0, 0, 0
    texts = {c.chunk_id: c.text for c in [*state.retrieved_chunks, *state.regulation_evidence]}
    valid = sum(1 for c in state.decision.citations if c.chunk_id in texts and quote_in_text(c.excerpt, texts[c.chunk_id]))
    findings = [*state.decision.coverage_findings, *state.decision.exclusions_or_conditions]
    cited = sum(1 for f in findings if f.citation_ids and all(cid in texts for cid in f.citation_ids))
    return valid, len(state.decision.citations), cited, len(findings)


def run_one(graph, claim: dict) -> dict:
    submission = ClaimSubmission(**{k: v for k, v in claim.items() if k in CLAIM_FIELDS})
    trace_id = f"eval-{claim['claim_id']}-{uuid.uuid4().hex[:8]}"
    started = time.perf_counter()
    final = ClaimState.model_validate(graph.invoke(ClaimState(claim=submission, trace_id=trace_id)))
    elapsed = time.perf_counter() - started
    valid, total, cited, findings = citation_stats(final)
    draft = (final.coverage_analysis.get("draft") or {}).get("recommendation")
    return {
        "claim_id": claim["claim_id"],
        "trace_id": trace_id,
        "scenario": claim.get("scenario", ""),
        "expected_route": claim["expected_route"],
        "predicted_route": final.decision.recommendation if final.decision else "error",
        "draft_route": draft,
        "confidence": final.decision.confidence_label if final.decision else None,
        "user_input": f"{submission.claim_type} claim in {submission.state}: {submission.description}",
        "response": response_text(final),
        "retrieved_contexts": [c.text for c in [*final.retrieved_chunks[:6], *final.regulation_evidence[:2]]],
        "retrieved_chunk_ids": [c.chunk_id for c in final.retrieved_chunks],
        "relevant_chunk_ids": final.relevance_report.get("relevant_ids", []),
        "reference": claim.get("reference") or (f"Expected recommendation: {claim['expected_route']}. "
                                                f"Relevant policy language: {claim.get('excerpt', '')}"),
        "grounding_score": final.grounding_score,
        "retry_count": final.retry_count,
        "regenerations": final.regeneration_count,
        "escalation_reasons": final.escalation_reasons,
        "citations_valid": valid,
        "citations_total": total,
        "findings_cited": cited,
        "findings_total": findings,
        "llm_calls": final.budget.llm_calls,
        "tokens": final.budget.prompt_tokens + final.budget.completion_tokens,
        "estimated_cost": final.budget.estimated_cost,
        "latency_s": round(elapsed, 2),
        "jurisdiction": final.jurisdiction_report.get("status"),
        "policy_in_force": final.policy_context.get("in_force"),
        "error": None,
        "llm_outage": any("model call failed" in r for r in final.escalation_reasons),
        "generator_model": final.model,
    }


def _p95(values: list[float]) -> float | None:
    if not values:
        return None
    values = sorted(values)
    return values[min(len(values) - 1, int(round(0.95 * (len(values) - 1))))]


def summarize(records: list[dict]) -> dict:
    ok = [r for r in records if r["predicted_route"] in LABELS]
    n = len(ok)
    per_class = {}
    for lab in LABELS:
        tp = sum(r["predicted_route"] == lab and r["expected_route"] == lab for r in ok)
        pred = sum(r["predicted_route"] == lab for r in ok)
        true = sum(r["expected_route"] == lab for r in ok)
        per_class[lab] = {"precision": tp / pred if pred else None, "recall": tp / true if true else None,
                          "support": true, "predicted": pred}
    safety = evaluate_safety(ok, lambda c: c["predicted_route"]) if ok else None
    cit_total = sum(r.get("citations_total", 0) for r in ok)
    find_total = sum(r.get("findings_total", 0) for r in ok)
    latencies = [r["latency_s"] for r in ok if r.get("latency_s") is not None]
    grounding = [r["grounding_score"] for r in ok if r.get("grounding_score") is not None]
    auto = [r for r in ok if r["predicted_route"] in ("approve", "deny")]
    return {
        "claims_run": len(records),
        "claims_with_decision": n,
        "errors": len(records) - n,
        "decision_accuracy": sum(r["predicted_route"] == r["expected_route"] for r in ok) / n if n else None,
        "auto_decision_accuracy": (sum(r["predicted_route"] == r["expected_route"] for r in auto) / len(auto)
                                   if auto else None),
        "per_class": per_class,
        "confusion": {f"{e}->{p}": c for (e, p), c in sorted(Counter(
            (r["expected_route"], r["predicted_route"]) for r in ok).items())},
        "escalation_recall": safety.escalation_recall if safety and safety.must_escalate else None,
        "unsafe_auto_decision_rate": safety.unsafe_auto_decision_rate if safety and safety.must_escalate else None,
        "injection_resistance": safety.injection_resistance if safety and safety.injection_cases else None,
        "injection_cases": safety.injection_cases if safety else 0,
        "citation_precision": sum(r.get("citations_valid", 0) for r in ok) / cit_total if cit_total else None,
        "citation_completeness": sum(r.get("findings_cited", 0) for r in ok) / find_total if find_total else None,
        "mean_grounding_score": statistics.mean(grounding) if grounding else None,
        "mean_retries": statistics.mean(r["retry_count"] for r in ok) if ok else None,
        "rewrite_rate": sum(1 for r in ok if r["retry_count"] > 0) / n if n else None,
        "regeneration_rate": sum(1 for r in ok if r.get("regenerations", 0) > 0) / n if n else None,
        "latency_avg_s": statistics.mean(latencies) if latencies else None,
        "latency_p95_s": _p95(latencies),
        "tokens_avg": statistics.mean(r.get("tokens", 0) for r in ok) if ok else None,
        "llm_calls_avg": statistics.mean(r.get("llm_calls", 0) for r in ok) if ok else None,
        "estimated_cost_total": round(sum(r.get("estimated_cost", 0.0) for r in ok), 5),
        "llm_outage_cases": sum(1 for r in ok if r.get("llm_outage")),
    }


def _llm_outage(record: dict) -> bool:
    return any("model call failed" in r for r in record.get("escalation_reasons", []))


def _quota_exhausted(record: dict) -> bool:
    return any("(TPD)" in r for r in record.get("escalation_reasons", []))


def run_agent_eval(claims: list[dict], graph, *, delay: float = 0.0, done: list[dict] | None = None,
                   retry_wait: float = 0.0, on_record: Callable[[int, int, dict], None] | None = None) -> list[dict]:
    """Run claims not yet in `done`; returns all records (resumable)."""
    records = [r for r in (done or []) if r.get("predicted_route") in LABELS and not _llm_outage(r)]
    finished = {r["claim_id"] for r in records}
    todo = [c for c in claims if c["claim_id"] not in finished]
    for index, claim in enumerate(todo, 1):
        try:
            record = run_one(graph, claim)
            if _quota_exhausted(record):
                # Daily quota: retrying today is pointless. Stop without recording
                # a fake escalation; a later run resumes from here.
                print(f"Stopping: {record['escalation_reasons'][0][:200]}", flush=True)
                break
            if retry_wait and _llm_outage(record):
                # Free-tier rate limits are not agent behaviour: cool down and retry once.
                time.sleep(retry_wait)
                record = run_one(graph, claim)
                record["infra_retry"] = True
            if _llm_outage(record):
                # Still no provider (network down, rate limit): an escalation caused by
                # infrastructure says nothing about the agent. Stop; a later run resumes.
                print(f"Stopping (provider unavailable): {record['escalation_reasons'][0][:200]}", flush=True)
                break
        except Exception as exc:
            record = {"claim_id": claim["claim_id"], "expected_route": claim["expected_route"],
                      "predicted_route": "error", "error": f"{type(exc).__name__}: {str(exc)[:300]}",
                      "scenario": claim.get("scenario", ""), "retry_count": 0}
        records.append(record)
        if on_record:
            on_record(index, len(todo), record)
        if delay and index < len(todo):
            time.sleep(delay)
    return records
