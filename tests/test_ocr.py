"""OCR for scanned PDFs and images (PyMuPDF + Tesseract language data).
Tests that need Tesseract are skipped on machines without it."""

import pymupdf
import pytest

from app.ingestion.claim_documents import OCR_NOTICE, extract_claim_document
from app.ingestion.documents import split_pdf
from app.ingestion.ocr import ocr_status

needs_ocr = pytest.mark.skipif(not ocr_status()["available"], reason="Tesseract language data not installed")

REPORT = ["POLICE REPORT No. 2025-0417", "Vehicle struck from behind on Main Street, Houston TX.",
          "Rear bumper and trunk lid damaged. Other driver cited."]


def _text_page(doc, lines, size=14):
    page = doc.new_page()
    for i, line in enumerate(lines):
        page.insert_text((60, 90 + i * 30), line, fontsize=size)
    return page


def _png(lines) -> bytes:
    doc = pymupdf.open()
    png = _text_page(doc, lines).get_pixmap(dpi=150, colorspace="gray").tobytes("png")
    doc.close()
    return png


def _scanned_pdf(pages, caption: str | None = None) -> bytes:
    """A PDF whose pages are pictures of text (no text layer), like a scanner produces."""
    out = pymupdf.open()
    for lines in pages:
        page = out.new_page()
        page.insert_image(page.rect, stream=_png(lines))
        if caption:
            page.insert_text((10, 830), caption, fontsize=7)
    data = out.tobytes(garbage=3, deflate=True)
    out.close()
    return data


@needs_ocr
def test_scanned_pdf_is_read_with_ocr():
    out = extract_claim_document(_scanned_pdf([REPORT]), "scan.pdf")
    assert out["method"] == "ocr" and out["ocr_pages"] == [1]
    assert out["text"].startswith(OCR_NOTICE)
    assert "POLICE REPORT" in out["text"] and "Houston" in out["text"]


@needs_ocr
def test_photo_of_a_document_is_read_with_ocr():
    out = extract_claim_document(_png(REPORT), "estimate_photo.png")
    assert out["method"] == "ocr"
    assert "Rear bumper" in out["text"]


@needs_ocr
def test_scanner_caption_does_not_hide_a_scanned_page():
    out = extract_claim_document(_scanned_pdf([REPORT], caption="Scanned with a phone scanner app"), "cam.pdf")
    assert out["ocr_pages"] == [1] and "struck from behind" in out["text"]


@needs_ocr
def test_mixed_pdf_ocrs_only_the_scanned_page():
    doc = pymupdf.open()
    _text_page(doc, ["Repair estimate: rear bumper replacement, parts and labor, total $1,850.00."])
    doc.insert_pdf(pymupdf.open("pdf", _scanned_pdf([REPORT])))
    out = extract_claim_document(doc.tobytes(garbage=3, deflate=True), "bundle.pdf")
    assert out["method"] == "pdf+ocr" and out["ocr_pages"] == [2]
    assert "$1,850.00" in out["text"] and "POLICE REPORT" in out["text"]


def test_digital_pdf_keeps_its_text_layer_without_ocr():
    doc = pymupdf.open()
    _text_page(doc, REPORT)
    out = extract_claim_document(doc.tobytes(), "digital.pdf")
    assert out["method"] == "pdf" and out["ocr_pages"] == []
    assert not out["text"].startswith(OCR_NOTICE)


def test_images_are_rejected_clearly_when_ocr_is_disabled(monkeypatch):
    from app.config import get_settings

    monkeypatch.setattr(get_settings(), "ocr_enabled", False)
    with pytest.raises(ValueError, match="OCR"):
        extract_claim_document(_png(REPORT), "photo.jpg")


@needs_ocr
def test_scanned_policy_pages_are_ingested_and_marked(tmp_path):
    lines = ["PART D - COVERAGE FOR DAMAGE TO YOUR AUTO", "INSURING AGREEMENT",
             "We will pay for direct and accidental loss to your covered auto."]
    path = tmp_path / "scanned_policy.pdf"
    path.write_bytes(_scanned_pdf([lines]))
    row = {"id": "upload_scan", "title": "Scanned policy", "url": "upload://scan.pdf", "state": "TX",
           "doc_type": "policy", "policy_id": "SCAN-1"}
    docs, _ = split_pdf(path, row)
    assert docs and "accidental loss" in docs[0].text
    assert docs[0].metadata["ocr_pages"] == "1"
