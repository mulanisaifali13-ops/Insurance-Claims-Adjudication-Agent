from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from app.schemas.claim import ClaimSubmission  # noqa: E402
from app.ui import streamlit_app  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app" / "ui" / "streamlit_app.py")


def test_form_options_match_schema():
    from typing import get_args

    assert set(streamlit_app.CLAIM_TYPES) == set(get_args(ClaimSubmission.model_fields["claim_type"].annotation))
    assert "medical" not in streamlit_app.CLAIM_TYPES


@pytest.mark.parametrize("page", streamlit_app.PAGES)
def test_every_page_renders_without_exception(page):
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception


def _report_app():
    from app.schemas.state import ClaimState
    from app.ui.streamlit_app import render_decision_report

    state = ClaimState.model_validate({
        "trace_id": "t", "claim": {"claim_id": "C1", "policy_id": "TX-PAP-003", "state": "TX",
                                   "claim_type": "collision", "loss_date": "2026-01-10",
                                   "description": "Brakes failed from wear.", "claimed_amount": 4200},
        "decision": {"claim_id": "C1", "recommendation": "deny", "confidence_label": "high",
                     "summary": "Wear and tear is excluded.",
                     "rationale": "The damage comes from worn brakes, which Part D excludes.",
                     "coverage_findings": [{"issue": "Collision grant", "conclusion": "Mechanical breakdown is not a collision."}],
                     "exclusions_or_conditions": [{"issue": "Wear and tear", "conclusion": "Excluded by Part D."}],
                     "citations": [{"source_id": "s", "document": "Texas Personal Auto Policy",
                                    "section": "PART D > EXCLUSIONS", "page": 14,
                                    "excerpt": "Damage due and confined to wear and tear", "chunk_id": "c1"}]}})
    render_decision_report(state, "needs_review")


def test_decision_report_shows_plain_language_sections():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_function(_report_app, default_timeout=60).run()
    assert not at.exception
    subs = [s.value for s in at.subheader]
    assert subs == ["1. Reason for decision", "2. Policy evidence", "3. Coverage explanation",
                    "4. Missing evidence", "Final summary"]
    text = " ".join(m.value for m in at.markdown)
    assert "Claim Rejected" in text and "page 14" in text and "wear and tear" in text
    assert "is not covered by your policy" in at.success[0].value


def test_plain_language_rewrites_only_matching_reasons():
    from app.ui.streamlit_app import _plain

    gap = "No text specifying the deductible amount for collision coverage."
    assert _plain(gap) == gap  # "amount" alone must not become the auto-decision threshold message
    assert _plain("The insured states the light was green.").startswith("The insured")
    assert _plain("Jurisdiction rules could not be verified.").startswith("State insurance rules")
