from datetime import date

from app.observability.tracing import Tracing, read_trace
from app.policies import select_policy
from app.usage.ledger import UsageLedger


def test_tracing_writes_span_and_score(tmp_path):
    log = tmp_path / "traces.jsonl"
    trace = Tracing(trace_id="trace-obs-001", log_path=log)
    event = trace.span("retrieve_local", metadata={"state": "TX", "chunks": 6})
    trace.score("grounding_score", 1.0)
    assert event.trace_id == "trace-obs-001" and event.status == "ok"
    names = [e["span_name"] for e in read_trace("trace-obs-001", log)]
    assert names == ["retrieve_local", "score:grounding_score"]


def test_usage_ledger_records_and_summarises(tmp_path):
    ledger = UsageLedger(tmp_path / "usage.sqlite")
    ledger.record(request_id="r1", trace_id="t1", claim_id="CLM-001", model="openai/gpt-oss-120b", prompt_tokens=100,
                  completion_tokens=50, estimated_cost=0.01, retrieval_calls=4, retries=1, llm_calls=3, latency_ms=250,
                  outcome="escalate", workflow_version="1.0.0")
    row = ledger.connection.execute("SELECT claim_id, outcome, retries, llm_calls FROM usage_ledger").fetchone()
    assert row == ("CLM-001", "escalate", 1, 3)
    summary = ledger.summary()
    assert summary["runs"] == 1 and summary["total_tokens"] == 150 and summary["outcomes"] == {"escalate": 1}
    ledger.close()


def test_policy_registry_selects_edition_by_loss_date():
    policy, problem = select_policy("TX-PAP-0423", "TX", date(2024, 5, 1))
    assert problem is None and policy.source_id == "tx_pap_2023"
    _, problem = select_policy("TX-PAP-0423", "TX", date(2022, 5, 1))
    assert "No edition" in problem
    _, problem = select_policy("TX-PAP-003", "CA", date(2024, 5, 1))
    assert "TX form" in problem
    policy, problem = select_policy("NOPE-1", "TX", date(2024, 5, 1))
    assert policy is None and "not in the indexed corpus" in problem
    policy, _ = select_policy("TX-PAP-003", "TX", date(2024, 5, 1))
    assert policy.endorsements[0]["source_id"] == "tx_pap_2022_end_temp_043"
