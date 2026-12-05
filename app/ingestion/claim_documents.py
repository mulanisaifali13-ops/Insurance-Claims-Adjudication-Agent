"""Text extraction for documents a claimant attaches to a claim (police report,
repair estimate, photographed invoice...). Accepts PDF (digital or scanned),
images (PNG/JPG/TIFF/BMP/GIF/WEBP, read with OCR) and plain-text files.

The extracted text becomes a SupportingDocument: it is untrusted DATA. The input
guard scans it for injected instructions and quarantines it if needed; it is
never indexed into the policy corpus. OCR'd text starts with a notice line so
the agent and the adjuster know it may contain recognition errors."""

from __future__ import annotations

from pathlib import Path

from app.ingestion.ocr import IMAGE_SUFFIXES, image_to_pdf, ocr_status, pdf_page_texts

MAX_CLAIM_DOC_BYTES = 10 * 1024 * 1024
MAX_TEXT_CHARS = 20_000  # SupportingDocument.text limit
TEXT_SUFFIXES = {".txt", ".md", ".csv", ".eml"}
ACCEPTED_SUFFIXES = sorted({".pdf", *TEXT_SUFFIXES, *IMAGE_SUFFIXES})
OCR_NOTICE = "[Text below was read by OCR from a scanned page or image; it may contain recognition errors.]"
PHOTO_PREFIX = "[Photo attached:"


def extract_claim_document(data: bytes, filename: str) -> dict:
    """Return {"name", "text", "truncated", "pages", "ocr_pages", "method"} or raise ValueError.
    method is pdf | ocr | pdf+ocr | text | photo (an image with no readable text)."""
    if not data:
        raise ValueError(f"{filename}: file is empty.")
    if len(data) > MAX_CLAIM_DOC_BYTES:
        raise ValueError(f"{filename}: file is larger than 10 MB.")
    suffix = Path(filename).suffix.lower()
    pages = None
    ocr_pages: list[int] = []
    method = "text"
    if data.startswith(b"%PDF") or suffix in IMAGE_SUFFIXES:
        import pymupdf

        is_image = not data.startswith(b"%PDF")
        if is_image and not ocr_status()["available"]:
            raise ValueError(f"{filename}: images need OCR, which is not available here ({ocr_status()['status']}).")
        try:
            pdf = image_to_pdf(data, filename) if is_image else pymupdf.open(stream=data, filetype="pdf")
            with pdf:
                page_texts = pdf_page_texts(pdf)
        except ValueError:
            raise
        except Exception as exc:  # corrupt or encrypted PDF
            raise ValueError(f"{filename}: could not read the file ({type(exc).__name__}).") from exc
        pages = len(page_texts)
        ocr_pages = [i for i, p in enumerate(page_texts, start=1) if p.ocr]
        method = "ocr" if ocr_pages and len(ocr_pages) == pages else ("pdf+ocr" if ocr_pages else "pdf")
        text = "\n\n".join(p.text.strip() for p in page_texts if p.text.strip())
        if ocr_pages:
            text = f"{OCR_NOTICE}\n{text}"
    elif suffix in TEXT_SUFFIXES or not suffix:
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            text = data.decode("latin-1")
    else:
        raise ValueError(f"{filename}: accepted types are {', '.join(ACCEPTED_SUFFIXES)}.")
    text = "\n".join(line.rstrip() for line in text.replace("\x00", "").splitlines()).strip()
    readable = sum(ch.isalnum() for ch in text.replace(OCR_NOTICE, ""))
    if suffix in IMAGE_SUFFIXES and readable < 15:
        # A damage photo has no text to read. Keep it as evidence that a photo was supplied;
        # its visual content is not analysed by this system.
        name = (Path(filename).name or "photo")[:200]
        return {"name": name, "text": f"{PHOTO_PREFIX} {name}. No readable text; the image itself is not analysed.]",
                "truncated": False, "pages": pages, "ocr_pages": [], "method": "photo"}
    if not text or text == OCR_NOTICE:
        hint = "" if ocr_status()["available"] else f" OCR is unavailable: {ocr_status()['status']}."
        raise ValueError(f"{filename}: no readable text found.{hint}")
    truncated = len(text) > MAX_TEXT_CHARS
    return {"name": (Path(filename).name or "document")[:200], "text": text[:MAX_TEXT_CHARS],
            "truncated": truncated, "pages": pages, "ocr_pages": ocr_pages, "method": method}
