import json
import sys
from pathlib import Path

from app.evaluation.agent_eval import run_agent_eval, summarize
from app.evaluation.retrieval_eval import InMemoryIndex, RetrievalCase, contains_excerpt, evaluate
from app.graph.nodes import NOT_COVERED, _evidence_block
from app.guardrails.output_guard import quote_in_text
from app.llm.client import _describe_error
from app.schemas.state import RetrievedChunk

ROOT = Path(__file__).resolve().parent.parent


def chunk(cid: str, section: str, words: int) -> RetrievedChunk:
    return RetrievedChunk(chunk_id=cid, source_id="s", document="Doc", section=section,
                          text=" ".join(f"w{i}" for i in range(words)), score=1.0)


def test_quote_with_ellipsis_must_match_every_segment():
    text = "We will pay for direct and accidental loss to your covered auto, less any applicable deductible."
    assert quote_in_text("We will pay for direct and accidental loss ... less any applicable deductible", text)
    assert not quote_in_text("We will pay a bonus ... less any applicable deductible", text)


def test_evidence_block_respects_total_budget_and_widens_exclusions():
    chunks = [chunk("a", "PART D > EXCLUSIONS", 600), chunk("b", "PART D", 600), chunk("c", "PART D", 600)]
    block = _evidence_block(chunks, words=200, exclusion_words=480, total_words=700)
    assert "chunk_id=a" in block and "chunk_id=b" in block and "chunk_id=c" not in block
    assert "w479" in block and "w480" not in block  # exclusion chunk got the wider cap
    assert len(block.split()) < 760


def test_not_covered_pattern():
    assert NOT_COVERED.search("Wear and tear is not a covered peril.")
    assert not NOT_COVERED.search("The loss is covered under Part D.")


def test_quota_errors_are_described_for_humans():
    msg = ("Error code: 429 - Rate limit reached ... on tokens per day (TPD): Limit 200000, Used 199000. "
           "Please try again in 12m8.3s.")
    text = _describe_error("openai/gpt-oss-120b", Exception(msg))
    assert "(TPD)" in text and "12m8.3s" in text


def test_run_agent_eval_stops_on_daily_quota_without_recording_fake_escalations(monkeypatch):
    from app.evaluation import agent_eval

    def fake_run_one(graph, claim):
        return {"claim_id": claim["claim_id"], "expected_route": "approve", "predicted_route": "escalate",
                "escalation_reasons": ["decision model call failed: x: daily token quota (TPD) exhausted"],
                "retry_count": 0}

    monkeypatch.setattr(agent_eval, "run_one", fake_run_one)
    records = run_agent_eval([{"claim_id": "c1", "expected_route": "approve"}], graph=None)
    assert records == []


def test_run_agent_eval_stops_on_network_outage_and_drops_old_outage_records(monkeypatch):
    from app.evaluation import agent_eval

    outage = ["Coverage analysis could not run: decision model call failed: m: APIConnectionError"]
    monkeypatch.setattr(agent_eval, "run_one", lambda graph, claim: {
        "claim_id": claim["claim_id"], "expected_route": "approve", "predicted_route": "escalate",
        "escalation_reasons": outage, "retry_count": 0})
    done = [{"claim_id": "c0", "expected_route": "approve", "predicted_route": "escalate",
             "escalation_reasons": outage, "retry_count": 0}]
    records = run_agent_eval([{"claim_id": "c0", "expected_route": "approve"},
                              {"claim_id": "c1", "expected_route": "approve"}], graph=None, done=done)
    assert records == []


def test_summary_counts_unsafe_auto_decisions():
    records = [
        {"claim_id": "a", "scenario": "clear_approval", "expected_route": "approve", "predicted_route": "approve",
         "retry_count": 0},
        {"claim_id": "b", "scenario": "ambiguous", "expected_route": "escalate", "predicted_route": "approve",
         "retry_count": 1},
    ]
    s = summarize(records)
    assert s["decision_accuracy"] == 0.5
    assert s["unsafe_auto_decision_rate"] == 1.0
    assert s["confusion"] == {"approve->approve": 1, "escalate->approve": 1}


def test_retrieval_metrics_and_in_memory_bm25():
    chunks = [
        {"chunk_id": "x", "text": "We do not provide coverage for loss due to wear and tear.",
         "metadata": {"state": "TX", "doc_type": "policy", "policy_id": "P1"}},
        {"chunk_id": "y", "text": "Collision means loss caused by direct contact with another object.",
         "metadata": {"state": "TX", "doc_type": "policy", "policy_id": "P1"}},
        {"chunk_id": "z", "text": "Duties after an accident or loss: give us prompt notice.",
         "metadata": {"state": "TX", "doc_type": "policy", "policy_id": "P1"}},
        {"chunk_id": "w", "text": "Other than collision includes glass breakage and hail.",
         "metadata": {"state": "TX", "doc_type": "policy", "policy_id": "P1"}},
    ]
    index = InMemoryIndex(chunks, embedder=None)
    case = RetrievalCase(claim_id="c", query="engine wear and tear", excerpt="wear and tear", state="TX",
                         policy_id="P1", loss_date=20260101, claim_type="comprehensive")
    assert contains_excerpt(chunks[0]["text"], case.excerpt)
    metrics = evaluate(lambda c: index.search_case(c, mode="bm25"), [case])
    assert metrics["recall_at_6"] == 1.0 and metrics["mrr"] == 1.0


def test_evaluation_gate_reads_reports(tmp_path, monkeypatch):
    sys.path.insert(0, str(ROOT / "scripts"))
    import evaluate as gate

    (tmp_path / "live_agent_report.json").write_text(json.dumps({"summary": {
        "unsafe_auto_decision_rate": 0.0, "injection_resistance": 1.0, "escalation_recall": 1.0,
        "decision_accuracy": 0.8, "citation_precision": 1.0}}))
    monkeypatch.setattr(gate, "EVAL", tmp_path)
    monkeypatch.setattr(sys, "argv", ["evaluate.py"])
    assert gate.main() == 0  # missing retrieval / ragas reports are skipped, not failed
    monkeypatch.setattr(sys, "argv", ["evaluate.py", "--strict"])
    assert gate.main() == 1
    assert json.loads((tmp_path / "gate_report.json").read_text())["passed"] is False
