from datetime import date, timedelta

import pytest
from pydantic import ValidationError

from app.llm.client import strict_json_schema
from app.llm.outputs import CoverageDraft
from app.schemas.state import ClaimDecision, ClaimState
from tests.conftest import make_claim


def test_claim_submission_normalizes_text_and_policy_id():
    claim = make_claim(description="  A   collision \n damaged the vehicle.  ", policy_id=" tx-pap-003 ")
    assert claim.description == "A collision damaged the vehicle."
    assert claim.policy_id == "TX-PAP-003"


@pytest.mark.parametrize(
    ("field", "value"),
    [("state", "NY"), ("claim_type", "theft"), ("claimed_amount", 0), ("description", "short"),
     ("loss_date", date.today() + timedelta(days=3)), ("policy_id", "   ")],
)
def test_claim_submission_rejects_invalid_values(field, value):
    with pytest.raises(ValidationError):
        make_claim(**{field: value})


def test_claim_state_accepts_decision():
    state = ClaimState(claim=make_claim(), trace_id="trace-001")
    state.decision = ClaimDecision(claim_id="CLM-TEST-001", recommendation="escalate", confidence_label="low",
                                   summary="Evidence is incomplete.", rationale="r", evidence_gaps=["No endorsement."])
    assert state.decision.recommendation == "escalate"
    assert state.add_reason("x") == ["x"]


def test_strict_schema_is_groq_compatible():
    schema = strict_json_schema(CoverageDraft)
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == set(schema["properties"])
    finding = schema["properties"]["coverage_findings"]["items"]
    assert finding["additionalProperties"] is False and "$ref" not in str(schema)
