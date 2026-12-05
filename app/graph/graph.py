"""Adjudication graph (plan section 5).

input_guard -> claim_intake -> doc_classifier
  -> [policy ok] query_builder -> retrieve_local -> relevance_grader
        -> [weak & retries left] rewrite_query -> retrieve_local (bounded loop)
        -> state_regulation_lookup
  -> [policy problem] state_regulation_lookup
state_regulation_lookup -> [analysis possible] coverage_analyzer -> hallucination_grader
        -> [ungrounded & regeneration left] coverage_analyzer (regenerate once)
        -> decision_validator
state_regulation_lookup -> [nothing to analyse] decision_validator
decision_validator -> [escalate / deny / large approve] human_review (interrupt) -> finalize
decision_validator -> finalize
"""

from __future__ import annotations

import sqlite3
import time
from typing import Any, Callable

from langgraph.graph import END, START, StateGraph

from app.config import get_settings
from app.graph.nodes import AdjudicationNodes, GraphDeps, needs_human_review
from app.observability.tracing import get_tracer
from app.schemas.state import ClaimState

NODE_ORDER = [
    "input_guard", "claim_intake", "doc_classifier", "query_builder", "retrieve_local", "relevance_grader",
    "rewrite_query", "state_regulation_lookup", "coverage_analyzer", "hallucination_grader",
    "decision_validator", "human_review", "finalize",
]


def default_retriever():
    from app.retrieval.hybrid import get_retriever

    return get_retriever()


def summarize_node(name: str, state: ClaimState) -> dict[str, Any]:
    """Short, PII-free summary of what a node did (live UI view + trace metadata)."""
    if name == "input_guard":
        return {"blocked": state.skip_analysis_reason == "input_blocked",
                "events": [e.get("type") for e in state.guardrail_events]}
    if name == "doc_classifier":
        p = state.policy_context
        return {"policy": p.get("title"), "edition": p.get("edition"), "in_force": p.get("in_force"),
                "endorsements": len(p.get("endorsements", [])), "problem": p.get("problem")}
    if name in {"query_builder", "rewrite_query"}:
        return {"queries": state.queries, "retry_count": state.retry_count}
    if name == "retrieve_local":
        return {"chunks": [{"chunk_id": c.chunk_id, "document": c.document, "section": c.section[:80],
                            "score": round(c.score, 3)} for c in state.retrieved_chunks],
                "filters": {k: v for k, v in state.retriever_config.items() if k.startswith("filter_")}}
    if name == "relevance_grader":
        r = state.relevance_report
        return {"method": r.get("method"), "relevant": len(r.get("relevant_ids", [])),
                "total": len(state.retrieved_chunks), "sufficient": r.get("sufficient"),
                "missing_issues": r.get("missing_issues", [])}
    if name == "state_regulation_lookup":
        return dict(state.jurisdiction_report)
    if name == "coverage_analyzer":
        d = state.decision
        return {"draft": d.recommendation if d else None, "citations": len(d.citations) if d else 0,
                "regeneration": state.regeneration_count}
    if name == "hallucination_grader":
        g = state.grounding_report
        return {"grounded": g.get("grounded"), "score": state.grounding_score, "method": g.get("method"),
                "action": g.get("action"), "issues": g.get("unsupported", [])[:5]}
    if name == "decision_validator":
        d = state.decision
        return {"route": d.recommendation if d else None, "confidence": d.confidence_label if d else None,
                "needs_review": needs_human_review(state), "reasons": state.escalation_reasons[:6]}
    if name == "human_review":
        return {k: v for k, v in (state.review or {}).items() if k in {"status", "disposition", "reviewer"}}
    if name == "finalize":
        b = state.budget
        return {"route": state.decision.recommendation if state.decision else None, "llm_calls": b.llm_calls,
                "tokens": b.prompt_tokens + b.completion_tokens, "estimated_cost": b.estimated_cost}
    return {}


def traced(name: str, fn: Callable[[ClaimState], ClaimState]) -> Callable[[ClaimState], ClaimState]:
    def node(state: ClaimState) -> ClaimState:
        started = time.perf_counter()
        status = "ok"
        try:
            result = fn(state)
        except Exception as exc:
            if type(exc).__name__ in {"GraphInterrupt", "Interrupt", "NodeInterrupt"}:
                raise
            status = "error"
            get_tracer(state.trace_id).span(name, {"error": type(exc).__name__}, status="error")
            raise
        ms = int((time.perf_counter() - started) * 1000)
        info = summarize_node(name, result)
        entry = {"node": name, "ms": ms, "status": status, "info": info}
        tracer = get_tracer(result.trace_id)
        for usage in result.llm_usage[len(state.llm_usage):]:
            tracer.generation(usage)
        tracer.span(name, {**info, "latency_ms": ms, "claim_type": result.claim.claim_type,
                           "state": result.claim.state, "workflow_version": result.workflow_version})
        if name == "hallucination_grader" and result.grounding_score is not None:
            tracer.score("grounding_score", float(result.grounding_score))
        if name == "relevance_grader":
            tracer.score("relevance_fraction", float(result.relevance_report.get("fraction_relevant", 0.0)))
        if name == "finalize" and result.decision:
            tracer.finish(result)
        return result.model_copy(update={"node_timeline": [*result.node_timeline, entry]})

    node.__name__ = name
    return node


# ---------------------------------------------------------------- routing
def route_after_guard(state: ClaimState) -> str:
    return "decision_validator" if state.skip_analysis_reason == "input_blocked" else "claim_intake"


def route_after_classifier(state: ClaimState) -> str:
    return "state_regulation_lookup" if state.skip_analysis_reason else "query_builder"


def route_after_relevance(state: ClaimState) -> str:
    report = state.relevance_report
    sufficient = report.get("sufficient")
    if sufficient is None:  # legacy callers that only set relevance_scores
        mean = sum(state.relevance_scores) / len(state.relevance_scores) if state.relevance_scores else 0.0
        sufficient = mean >= 0.25
    if not sufficient and state.retry_count < get_settings().max_retries and not state.budget.exceeded:
        return "rewrite_query"
    return "state_regulation_lookup"


def route_after_regulation(state: ClaimState) -> str:
    return "decision_validator" if state.skip_analysis_reason else "coverage_analyzer"


def route_after_grounding(state: ClaimState) -> str:
    if state.grounding_report.get("action") == "regenerate":
        return "coverage_analyzer"
    return "decision_validator"


def route_after_validator(state: ClaimState) -> str:
    return "human_review" if needs_human_review(state) else "finalize"


def make_checkpointer():
    from langgraph.checkpoint.sqlite import SqliteSaver

    path = get_settings().checkpoint_path
    path.parent.mkdir(parents=True, exist_ok=True)
    return SqliteSaver(sqlite3.connect(str(path), check_same_thread=False))


def build_adjudication_graph(retriever_factory=None, checkpointer=None, llm="auto", regulation_search="auto",
                             human_in_the_loop: bool | None = None, fault_injection: str | None = None):
    """checkpointer: None -> persistent SQLite checkpointer with human-in-the-loop
    interrupt; False -> no checkpointer and no interrupt (batch evaluation, tests);
    or any LangGraph checkpointer instance."""
    if llm == "auto":
        from app.llm.client import make_llm_client

        llm = make_llm_client()
    if regulation_search == "auto":
        from app.retrieval.regulations import make_regulation_search

        regulation_search = make_regulation_search()
    if human_in_the_loop is None:
        human_in_the_loop = checkpointer is not False
    deps = GraphDeps(retriever_factory=retriever_factory or default_retriever, llm=llm,
                     regulation_search=regulation_search, human_in_the_loop=human_in_the_loop,
                     fault_injection=fault_injection)
    nodes = AdjudicationNodes(deps)

    graph = StateGraph(ClaimState)
    for name in NODE_ORDER:
        graph.add_node(name, traced(name, getattr(nodes, name)))

    graph.add_edge(START, "input_guard")
    graph.add_conditional_edges("input_guard", route_after_guard,
                                {"claim_intake": "claim_intake", "decision_validator": "decision_validator"})
    graph.add_edge("claim_intake", "doc_classifier")
    graph.add_conditional_edges("doc_classifier", route_after_classifier,
                                {"query_builder": "query_builder", "state_regulation_lookup": "state_regulation_lookup"})
    graph.add_edge("query_builder", "retrieve_local")
    graph.add_edge("retrieve_local", "relevance_grader")
    graph.add_conditional_edges("relevance_grader", route_after_relevance,
                                {"rewrite_query": "rewrite_query", "state_regulation_lookup": "state_regulation_lookup"})
    graph.add_edge("rewrite_query", "retrieve_local")
    graph.add_conditional_edges("state_regulation_lookup", route_after_regulation,
                                {"coverage_analyzer": "coverage_analyzer", "decision_validator": "decision_validator"})
    graph.add_edge("coverage_analyzer", "hallucination_grader")
    graph.add_conditional_edges("hallucination_grader", route_after_grounding,
                                {"coverage_analyzer": "coverage_analyzer", "decision_validator": "decision_validator"})
    graph.add_conditional_edges("decision_validator", route_after_validator,
                                {"human_review": "human_review", "finalize": "finalize"})
    graph.add_edge("human_review", "finalize")
    graph.add_edge("finalize", END)

    if checkpointer is False:
        return graph.compile()
    return graph.compile(checkpointer=checkpointer or make_checkpointer())


def run_config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": get_settings().graph_recursion_limit}
