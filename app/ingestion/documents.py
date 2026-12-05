"""Turn raw source files into *logical documents* before chunking.

A downloaded policy PDF is really a bundle: the base policy form, a dozen
endorsements, notices and a copy of the TDI Bill of Rights. The document
classifier below splits it by the form number printed on every page
(e.g. "TX 01-DD-042 (09-20)"), so each endorsement becomes its own document
with its own source_id, and duplicate or non-English pages are skipped.
Page-range overrides in data/manifests/document_map.csv handle PDFs that have
no per-page form numbers.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

FORM_PATTERN = re.compile(r"\b(TX\s?\d{2})-([A-Z]+)-(\d{3})\s*\((\d{2})-(\d{2})\)")
SPANISH_WORDS = {
    "de", "la", "que", "el", "los", "las", "del", "por", "para", "su", "una", "seguro",
    "póliza", "compañía", "usted", "derechos", "reclamación", "tiene", "con", "puede",
}
BOILERPLATE = (
    re.compile(r"[«»«»]"),
    re.compile(r"^page \d+ of \d+$", re.I),
    re.compile(r"^administered by", re.I),
    re.compile(r"^naic code", re.I),
    re.compile(r"^license #", re.I),
    re.compile(r"^\d{1,3}$"),
)
NOTICE_FORMS = {"IN", "NAF"}
POLICY_FORMS = {"PAP"}


@dataclass
class LogicalDocument:
    source_id: str
    parent_source_id: str
    title: str
    doc_type: str  # policy | endorsement | notice | regulation | procedure
    url: str
    state: str
    pages: list[tuple[int, list[str]]] = field(default_factory=list)
    metadata: dict[str, str | int | float | bool] = field(default_factory=dict)

    @property
    def text(self) -> str:
        return "\n".join(line for _, lines in self.pages for line in lines)


def date_to_int(value: str | date | None, default: int) -> int:
    if not value:
        return default
    if isinstance(value, date):
        return int(value.strftime("%Y%m%d"))
    return int(str(value).replace("-", "")[:8])


def is_spanish(lines: list[str]) -> bool:
    words = re.findall(r"[a-záéíóúñ]+", " ".join(lines).lower())
    if len(words) < 30:
        return False
    return sum(word in SPANISH_WORDS for word in words) / len(words) > 0.12


# Texas Legislature statute PDFs render their fixed-width spaces as a literal
# "A" ("Sec.A601.001.AASHORT TITLE", "(1)AA\"Department\""). Restore the spaces
# so section numbers and words tokenize correctly for BM25 and citations.
STATUTE_SEC_A = re.compile(r"\bSec\.A(?=\d)")
STATUTE_AA = re.compile(r"(?<=[.)])AA(?=[A-Za-z\"'(\d$])")


def fix_statute_spacing(line: str) -> str:
    return STATUTE_AA.sub(" ", STATUTE_SEC_A.sub("Sec. ", line))


def clean_lines(text: str) -> list[str]:
    lines = []
    for raw in text.splitlines():
        line = re.sub(r"\s+", " ", fix_statute_spacing(raw.replace("", " "))).strip()
        if not line or FORM_PATTERN.fullmatch(line) or any(p.search(line) for p in BOILERPLATE):
            continue
        lines.append(line)
    return lines


def slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def load_document_map(path: Path) -> dict[str, list[dict]]:
    if not path.exists():
        return {}
    mapping: dict[str, list[dict]] = {}
    for row in csv.DictReader(path.open(encoding="utf-8")):
        first, _, last = row["pages"].partition("-")
        row["first"], row["last"] = int(first), int(last or first)
        mapping.setdefault(row["source_id"], []).append(row)
    return mapping


def _base_metadata(row: dict) -> dict[str, str | int | float | bool]:
    return {
        "state": row["state"],
        "licence_note": row.get("licence_note", ""),
        "policy_id": (row.get("policy_id") or "").upper(),
        "effective_from": date_to_int(row.get("effective_from"), 0),
        "effective_to": date_to_int(row.get("effective_to"), 99991231),
        "edition": row.get("edition", ""),
        "citation": row.get("citation", ""),
    }


def _pdf_pages(path: Path) -> tuple[list[str], list[int]]:
    """Page texts plus the 1-based numbers of pages read by OCR (scanned pages)."""
    try:
        import pymupdf

        from app.ingestion.ocr import pdf_page_texts

        with pymupdf.open(str(path)) as pdf:
            pages = pdf_page_texts(pdf, max_ocr_pages=len(pdf))
        return [p.text for p in pages], [i for i, p in enumerate(pages, start=1) if p.ocr]
    except ImportError:  # pragma: no cover - pypdf fallback
        from pypdf import PdfReader

        return [page.extract_text() or "" for page in PdfReader(str(path)).pages], []


def split_pdf(path: Path, row: dict, overrides: list[dict] | None = None) -> tuple[list[LogicalDocument], list[dict]]:
    """Classify each page and group consecutive pages into logical documents.
    Returns (documents, skipped_page_log)."""
    base = _base_metadata(row)
    manifest_type = row["doc_type"]
    documents: dict[str, LogicalDocument] = {}
    skipped: list[dict] = []
    previous_key: str | None = None

    def get_doc(key: str, title: str, doc_type: str, extra: dict) -> LogicalDocument:
        if key not in documents:
            documents[key] = LogicalDocument(
                source_id=key,
                parent_source_id=row["id"],
                title=title,
                doc_type=doc_type,
                url=row["url"],
                state=row["state"],
                metadata={**base, **extra},
            )
        return documents[key]

    page_texts, ocr_pages = _pdf_pages(path)
    for page_no, raw in enumerate(page_texts, start=1):
        lines = clean_lines(raw)
        if not lines:
            continue
        override = next((o for o in overrides or [] if o["first"] <= page_no <= o["last"]), None)
        if override:
            if override["doc_type"] == "skip":
                skipped.append({"source": row["id"], "page": page_no, "reason": override.get("title") or "skip"})
                continue
            suffix = override.get("doc_suffix") or slug(override["title"])
            key = row["id"] if override["doc_type"] == manifest_type and not override.get("doc_suffix") else f"{row['id']}_{suffix}"
            doc = get_doc(key, override["title"], override["doc_type"],
                          {"form_id": override.get("form_id", ""), "doc_role": override["doc_type"]})
            doc.pages.append((page_no, lines))
            previous_key = key
            continue

        if is_spanish(lines):
            skipped.append({"source": row["id"], "page": page_no, "reason": "non-English page"})
            continue

        match = FORM_PATTERN.search(raw)
        if match:
            prefix, code, number, month, year = match.groups()
            form_id = re.sub(r"\s+", " ", match.group(0))
            if code in POLICY_FORMS:
                key, title, doc_type = row["id"], row["title"], manifest_type
            elif code in NOTICE_FORMS:
                key = f"{row['id']}_notice_{code.lower()}_{number}"
                title, doc_type = f"{lines[0].title()} ({form_id})", "notice"
            else:
                key = f"{row['id']}_end_{code.lower()}_{number}"
                heading = next((ln for ln in lines if ln.isupper() and len(ln) > 6), lines[0])
                title, doc_type = f"{heading.title()} Endorsement ({form_id})", "endorsement"
                if "endorsement" in heading.lower():
                    title = f"{heading.title()} ({form_id})"
            edition = f"20{year}-{month}"
            doc = get_doc(key, title, doc_type, {"form_id": form_id, "edition": edition, "doc_role": doc_type})
            doc.pages.append((page_no, lines))
            previous_key = key
            continue

        joined = " ".join(lines[:8]).upper()
        if "BILL OF RIGHTS" in joined and manifest_type != "procedure":
            previous_key = "__skip_bill_of_rights__"
        if previous_key == "__skip_bill_of_rights__":
            skipped.append({"source": row["id"], "page": page_no,
                            "reason": "duplicate of tx_tdi_bill_of_rights"})
            continue
        if previous_key and previous_key in documents:
            documents[previous_key].pages.append((page_no, lines))
            continue
        doc = get_doc(row["id"], row["title"], manifest_type, {"doc_role": manifest_type})
        doc.pages.append((page_no, lines))
        previous_key = row["id"]

    for doc in documents.values():
        doc_ocr = [p for p, _ in doc.pages if p in ocr_pages]
        if doc_ocr:  # cited text from these pages was machine-read
            doc.metadata["ocr_pages"] = ",".join(map(str, doc_ocr))
        if doc.doc_type == "endorsement":
            doc.metadata["overrides_policy"] = base["policy_id"]
    return list(documents.values()), skipped


def split_html(path: Path, row: dict) -> list[LogicalDocument]:
    """Statute HTML pages (flsenate.gov): keep only the statute body."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="ignore"), "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer", "form"]):
        tag.decompose()
    body = soup.find("div", class_="Section") or soup.find("span", class_="SectionBody") \
        or soup.find(id="statutes") or soup.find("main") or soup.body or soup
    text = re.sub(r"\s+", " ", body.get_text(" ", strip=True))
    number = re.match(r"(\d{3,4}\.\d+)", text)
    paragraphs: list[str] = []
    if number:
        # Split at top-level subsections "(1) ", "(2) ", ... found in sequence, and give
        # each one a heading line such as "626.9541(1)" so it becomes its own section.
        sec, cursor, expected, cuts = number.group(1), 0, 1, []
        while True:
            pos = text.find(f" ({expected}) ", cursor)
            if pos < 0:
                break
            cuts.append((pos, expected))
            cursor, expected = pos + 4, expected + 1
        paragraphs.append(text[: cuts[0][0]] if cuts else text)
        for i, (pos, n) in enumerate(cuts):
            end = cuts[i + 1][0] if i + 1 < len(cuts) else len(text)
            paragraphs += [f"{sec}({n})", text[pos:end].strip()]
    else:
        paragraphs = clean_lines(body.get_text("\n"))
    meta = _base_metadata(row)
    meta["doc_role"] = row["doc_type"]
    return [LogicalDocument(
        source_id=row["id"], parent_source_id=row["id"], title=row["title"], doc_type=row["doc_type"],
        url=row["url"], state=row["state"], pages=[(1, paragraphs)], metadata=meta,
    )]


def extract_documents(raw_dir: Path, manifest: Path, document_map: Path) -> tuple[list[LogicalDocument], list[dict]]:
    overrides = load_document_map(document_map)
    documents: list[LogicalDocument] = []
    skipped: list[dict] = []
    for row in csv.DictReader(manifest.open(encoding="utf-8")):
        url = (row.get("url") or "").strip()
        if not url or url.upper() == "MANUAL" or row.get("ingest", "yes") == "no":
            continue
        path = raw_dir / row["folder"] / row["filename"]
        if not path.exists():
            continue
        if path.suffix.lower() == ".pdf":
            docs, skip = split_pdf(path, row, overrides.get(row["id"]))
            documents.extend(docs)
            skipped.extend(skip)
        elif path.suffix.lower() in {".html", ".htm"}:
            documents.extend(split_html(path, row))
    return documents, skipped
