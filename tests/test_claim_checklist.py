"""Claim intake: document classification, facts found in documents, missing-documents checklist."""

from datetime import date

import pymupdf
import pytest

from app.ingestion.claim_checklist import analyse, classify
from app.ingestion.claim_documents import PHOTO_PREFIX, extract_claim_document
from app.ingestion.ocr import ocr_status

CLAIM_REPORT = """Motor Vehicle Accident Claim Report
Claim ID: TEST-CLM-0001 | Texas Personal Auto
Date and time
March 3, 2026, about 8:10 AM
Location
Main Street and 5th Avenue, Austin, Texas
Incident description
The insured was stopped at a red light when another vehicle struck the rear bumper. The other driver
apologised at the scene.
Police report
Not supplied.
Photos
Not included with this report."""

ESTIMATE = """Preliminary Vehicle Repair Estimate
Rear bumper cover - replace ... $900.00
Labor ... $400.00
Subtotal $1,300.00
Tax $100.00
Estimate total
$1,400.00"""

DECLARATIONS = """Personal Auto Policy Declarations
Named insured: Test Person
Policy number: TXA-555-0101   Policy period: 01/01/2026 to 07/01/2026
Collision deductible: $500"""


def _docs(*pairs):
    return [{"name": n, "text": t} for n, t in pairs]


def test_documents_are_classified_by_their_title_not_by_mentions():
    assert classify("report.pdf", CLAIM_REPORT) == "claim_report"  # says "Police report: Not supplied"
    assert classify("estimate.pdf", ESTIMATE) == "repair_estimate"
    assert classify("dec.pdf", DECLARATIONS) == "declarations"


def test_facts_are_found_with_their_source_document():
    report = analyse(_docs(("report.pdf", CLAIM_REPORT), ("estimate.pdf", ESTIMATE)))
    f = report.facts
    assert f["claim_id"].value == "TEST-CLM-0001"
    assert f["loss_date"].value == date(2026, 3, 3)
    assert f["claimed_amount"].value == 1400.0 and f["claimed_amount"].source == "estimate.pdf"  # total, not subtotal
    assert f["state"].value == "TX" and f["claim_type"].value == "collision"
    assert "struck the rear bumper" in f["description"].value


def test_checklist_lists_missing_documents_and_stated_gaps():
    report = analyse(_docs(("report.pdf", CLAIM_REPORT), ("estimate.pdf", ESTIMATE)))
    status = {c["item"].split(" (")[0]: c["status"] for c in report.checklist}
    assert status["Repair estimate or invoice"] == "present"
    assert status["Policy declarations page"] == "missing"
    assert status["Police / crash report"] == "missing"  # another vehicle is involved
    assert any("Police report: Not supplied" in g["line"] for g in report.stated_gaps)
    level, message = report.readiness()
    assert level == "review_likely" and "Policy declarations page" in message


def test_declarations_page_supplies_the_policy_number():
    report = analyse(_docs(("dec.pdf", DECLARATIONS), ("estimate.pdf", ESTIMATE)), claim_type="comprehensive")
    assert report.facts["policy_id"].value == "TXA-555-0101"
    assert report.checklist[0]["status"] == "present"


def test_injury_mentioned_requires_medical_records():
    report = analyse(_docs(("r.txt", CLAIM_REPORT + "\nThe insured reports neck pain.")))
    assert any(c["item"].startswith("Medical records") and c["status"] == "missing" for c in report.checklist)


@pytest.mark.skipif(not ocr_status()["available"], reason="images need Tesseract")
def test_a_photo_without_text_is_kept_as_photo_evidence():
    doc = pymupdf.open()
    page = doc.new_page()
    page.draw_rect(pymupdf.Rect(100, 100, 400, 300), color=(0.2, 0.3, 0.8), fill=(0.2, 0.3, 0.8))
    png = page.get_pixmap(dpi=72).tobytes("png")
    out = extract_claim_document(png, "dent.png")
    assert out["method"] == "photo" and out["text"].startswith(PHOTO_PREFIX)
    report = analyse([out], claim_type="collision")
    assert report.documents[0]["doc_type"] == "photo"
    assert any(c["item"] == "Damage photos" and c["status"] == "present" for c in report.checklist)
