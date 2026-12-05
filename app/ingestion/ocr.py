"""OCR for scanned PDFs and photographed documents.

PyMuPDF bundles the Tesseract engine; it only needs the language data folder
(`tessdata`). A PDF page is OCR'd only when it has (almost) no text layer, so
born-digital pages keep their exact text and OCR cost is paid only for scans.

OCR text is never treated as more reliable than it is: callers record which
pages were OCR'd and claim documents carry a visible "OCR" notice so the agent
and the adjuster know the text may contain recognition errors.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from app.config import get_settings

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".gif", ".webp"}
_COMMON_TESSDATA = (
    "C:/Program Files/Tesseract-OCR/tessdata",
    "C:/Program Files (x86)/Tesseract-OCR/tessdata",
    "/usr/share/tesseract-ocr/5/tessdata",
    "/usr/share/tesseract-ocr/4.00/tessdata",
    "/usr/share/tessdata",
    "/usr/local/share/tessdata",
    "/opt/homebrew/share/tessdata",
)


@dataclass
class PageText:
    text: str
    ocr: bool = False


@lru_cache(maxsize=1)
def find_tessdata() -> str | None:
    """Locate a tessdata folder that holds the configured language."""
    settings = get_settings()
    lang = settings.ocr_language.split("+")[0]
    candidates = [settings.tessdata_dir, os.environ.get("TESSDATA_PREFIX", "")]
    exe = shutil.which("tesseract")
    if exe:
        candidates.append(str(Path(exe).resolve().parent / "tessdata"))
    candidates += list(_COMMON_TESSDATA)
    for folder in candidates:
        if folder and (Path(folder) / f"{lang}.traineddata").exists():
            return str(Path(folder))
    return None


def ocr_status() -> dict:
    settings = get_settings()
    tessdata = find_tessdata() if settings.ocr_enabled else None
    if not settings.ocr_enabled:
        reason = "disabled (OCR_ENABLED=false)"
    elif not tessdata:
        reason = (f"Tesseract language data '{settings.ocr_language}' not found; install Tesseract "
                  "or set TESSDATA_DIR")
    else:
        reason = "ready"
    return {"available": bool(tessdata), "tessdata": tessdata, "language": settings.ocr_language,
            "dpi": settings.ocr_dpi, "status": reason}


def _ocr_page(page) -> str:
    settings = get_settings()
    textpage = page.get_textpage_ocr(language=settings.ocr_language, dpi=settings.ocr_dpi, full=True,
                                     tessdata=find_tessdata())
    return page.get_text(textpage=textpage)


def _needs_ocr(page, text: str) -> bool:
    """A page is treated as scanned when it has almost no text layer, or when an image
    covers most of it and the text layer is only a stamp/header (e.g. scanner-app captions)."""
    chars = len("".join(text.split()))
    if chars < get_settings().ocr_min_chars:
        return True
    if chars >= 200:
        return False
    area = abs(page.rect)
    import pymupdf

    covered = sum(abs(pymupdf.Rect(img["bbox"]) & page.rect) for img in page.get_image_info())
    return area > 0 and covered / area > 0.5


def pdf_page_texts(pdf, *, max_ocr_pages: int | None = None) -> list[PageText]:
    """Text of every page of an open PyMuPDF document; scanned pages go through OCR
    (when available) up to `max_ocr_pages`."""
    settings = get_settings()
    can_ocr = settings.ocr_enabled and find_tessdata() is not None
    budget = settings.ocr_max_pages if max_ocr_pages is None else max_ocr_pages
    pages: list[PageText] = []
    for page in pdf:
        text = page.get_text()
        if can_ocr and budget > 0 and _needs_ocr(page, text):
            budget -= 1
            ocr_text = _ocr_page(page)
            if len(ocr_text.strip()) > len(text.strip()):
                pages.append(PageText(ocr_text, ocr=True))
                continue
        pages.append(PageText(text))
    return pages


def image_to_pdf(data: bytes, filename: str):
    """Open an image (PNG/JPG/TIFF...; multi-page TIFF included) as a PyMuPDF PDF document."""
    import pymupdf

    suffix = Path(filename).suffix.lower().lstrip(".") or None
    try:
        with pymupdf.open(stream=data, filetype=suffix) as img:
            return pymupdf.open("pdf", img.convert_to_pdf())
    except Exception as exc:  # unsupported or corrupt image
        raise ValueError(f"{filename}: could not read the image ({type(exc).__name__}).") from exc
