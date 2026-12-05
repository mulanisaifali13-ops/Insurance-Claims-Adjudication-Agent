"""Chunking strategies. Production uses C ("structure-first-v2"): split each
logical document at its headings (keeping a PART > SECTION path), split long
sections by size with overlap, and prefix every chunk with a contextual header
(document, form/edition, section path) that is embedded with the text.

The other strategies exist for the chunking experiments (scripts/chunking_experiments.py):
  A recursive      fixed-size word windows over the whole document, no header
  B structure      structure-first sections, no header
  C structure_hdr  B + contextual header  (production)
  D parent_child   small child chunks for search, the parent section is returned
  E semantic       sentence-embedding breakpoints, then header
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

from app.ingestion.documents import LogicalDocument

CHUNKING_VERSION = "structure-first-v2"

HEADING_PATTERN = re.compile(
    r"^(?:"
    r"(?:SECTION|CHAPTER|SUBCHAPTER|PART)\s+[A-Z0-9.]"
    r"|(?:Sec\.?\s*)?[A-Z]?\s*\d{3,4}\.\d+"
    r"|[A-Z][A-Z0-9 /&,'’()–-]{3,70}$"
    r")"
)
PART_PATTERN = re.compile(r"^PART\s+[A-Z0-9]+", re.I)

# Plan section 7.2: starting sizes (words) per document type.
SIZE_BY_TYPE = {
    "policy": (450, 50),
    "endorsement": (450, 50),
    "notice": (350, 40),
    "regulation": (600, 60),
    "procedure": (350, 40),
}


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    source_id: str
    document: str
    section: str
    text: str
    page: int | None
    url: str | None
    metadata: dict[str, str | int | float | bool]


def estimate_tokens(text: str) -> int:
    return max(1, len(text.split()))


def _chunk_id(source_id: str, seed: str) -> str:
    return f"{source_id}:{hashlib.sha256(seed.encode('utf-8')).hexdigest()[:16]}"


def make_header(document: str, section: str, metadata: dict | None = None) -> str:
    metadata = metadata or {}
    parts = [f"Document: {document}"]
    if metadata.get("form_id"):
        parts.append(f"Form: {metadata['form_id']}")
    elif metadata.get("citation"):
        parts.append(f"Citation: {metadata['citation']}")
    parts.append(f"Section: {section}")
    return " | ".join(parts)


def chunk_text(
    text: str,
    *,
    source_id: str,
    document: str,
    url: str | None,
    section: str,
    page: int | None,
    chunk_size: int = 450,
    overlap: int = 50,
    metadata: dict[str, str | int | float | bool] | None = None,
    occurrence: int = 0,
    header: bool = True,
    version: str = CHUNKING_VERSION,
) -> list[Chunk]:
    words = text.split()
    if not words:
        return []
    overlap = min(overlap, max(0, chunk_size - 1))
    chunks: list[Chunk] = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        body = " ".join(words[start:end]).strip()
        full = f"{make_header(document, section, metadata)}\n{body}" if header else body
        chunks.append(
            Chunk(
                chunk_id=_chunk_id(source_id, f"{source_id}|{page or 0}|{section}|{occurrence}|{start}|{full}"),
                source_id=source_id,
                document=document,
                section=section,
                text=full,
                page=page,
                url=url,
                metadata={
                    "source_id": source_id,
                    "document": document,
                    "section": section[:200],
                    "page": page or 0,
                    "url": url or "",
                    **(metadata or {}),
                    "chunking_version": version,
                },
            )
        )
        if end == len(words):
            break
        start = end - overlap
    return chunks


def split_sections(doc: LogicalDocument) -> list[tuple[str, int, list[str]]]:
    """(section_path, start_page, lines). Sections may span pages; a PART heading
    becomes the parent of the headings under it."""
    sections: list[tuple[str, int, list[str]]] = []
    current_part = ""
    current = doc.title
    current_page = doc.pages[0][0] if doc.pages else 1
    buffer: list[str] = []
    for page_no, lines in doc.pages:
        for line in lines:
            if HEADING_PATTERN.match(line) and len(line) <= 120:
                heading = line[:120]
                if (len(buffer) == 1 and HEADING_PATTERN.match(buffer[0]) and not PART_PATTERN.match(heading)
                        and not PART_PATTERN.match(buffer[0])):
                    # two-column layouts break one heading over two lines ("LIMIT OF" / "LIABILITY")
                    heading = f"{buffer[0]} {heading}"[:120]
                    current = current.rsplit(" > ", 1)[0] if " > " in current else current_part
                    buffer = []
                if buffer:
                    sections.append((current, current_page, buffer))
                if PART_PATTERN.match(heading):
                    current_part, current = heading, heading
                else:
                    current = f"{current_part} > {heading}" if current_part else heading
                current_page, buffer = page_no, [line]
            else:
                if not buffer:
                    current_page = page_no
                buffer.append(line)
    if buffer:
        sections.append((current, current_page, buffer))
    # merge tiny sections (a lone heading) into the next one so a term never
    # gets separated from its definition
    merged: list[tuple[str, int, list[str]]] = []
    carry: tuple[str, int, list[str]] | None = None
    for section in sections:
        if carry:
            section = (carry[0], carry[1], carry[2] + section[2])
            carry = None
        if len(" ".join(section[2]).split()) < 12:
            carry = section
            continue
        merged.append(section)
    if carry:
        if merged:
            last = merged.pop()
            merged.append((last[0], last[1], last[2] + carry[2]))
        else:
            merged.append(carry)
    return merged


def _doc_metadata(doc: LogicalDocument) -> dict:
    return {
        **doc.metadata,
        "doc_type": doc.doc_type,
        "state": doc.state,
        "parent_source_id": doc.parent_source_id,
    }


def chunk_structure(doc: LogicalDocument, *, header: bool = True, size: int | None = None,
                    overlap: int | None = None, version: str = CHUNKING_VERSION) -> list[Chunk]:
    default_size, default_overlap = SIZE_BY_TYPE.get(doc.doc_type, (450, 50))
    size = size or default_size
    overlap = default_overlap if overlap is None else overlap
    chunks: list[Chunk] = []
    for index, (section, page, lines) in enumerate(split_sections(doc)):
        chunks.extend(
            chunk_text(
                "\n".join(lines), source_id=doc.source_id, document=doc.title, url=doc.url,
                section=section, page=page, chunk_size=size, overlap=overlap,
                metadata=_doc_metadata(doc), occurrence=index, header=header, version=version,
            )
        )
    return chunks


def chunk_recursive(doc: LogicalDocument, size: int = 450, overlap: int = 50) -> list[Chunk]:
    return chunk_text(doc.text, source_id=doc.source_id, document=doc.title, url=doc.url,
                      section=doc.title, page=doc.pages[0][0] if doc.pages else None,
                      chunk_size=size, overlap=overlap, metadata=_doc_metadata(doc),
                      header=False, version="A-recursive")


def chunk_parent_child(doc: LogicalDocument, child_size: int = 150, child_overlap: int = 30) -> list[Chunk]:
    """Children are searched; metadata['parent_text'] holds the full section that
    is returned to the model (plan 7.3 'parent expansion')."""
    chunks: list[Chunk] = []
    for index, (section, page, lines) in enumerate(split_sections(doc)):
        parent_text = f"{make_header(doc.title, section, doc.metadata)}\n" + " ".join(lines)
        parent_text = " ".join(parent_text.split()[:900])
        for child in chunk_text("\n".join(lines), source_id=doc.source_id, document=doc.title, url=doc.url,
                                section=section, page=page, chunk_size=child_size, overlap=child_overlap,
                                metadata=_doc_metadata(doc), occurrence=index, header=True,
                                version="D-parent-child"):
            child.metadata["parent_text"] = parent_text
            chunks.append(child)
    return chunks


def chunk_semantic(doc: LogicalDocument, embed: Callable[[list[str]], list[list[float]]],
                   max_words: int = 450, percentile: float = 0.2) -> list[Chunk]:
    import numpy as np

    sentences = [s.strip() for s in re.split(r"(?<=[.;:])\s+(?=[A-Z0-9(])", doc.text) if s.strip()]
    if len(sentences) < 3:
        return chunk_structure(doc, version="E-semantic")
    vectors = np.array(embed(sentences))
    sims = (vectors[:-1] * vectors[1:]).sum(axis=1)
    cut = float(np.quantile(sims, percentile))
    groups, current = [], [sentences[0]]
    for sentence, sim in zip(sentences[1:], sims):
        if sim < cut or len(" ".join(current).split()) > max_words:
            groups.append(current)
            current = []
        current.append(sentence)
    groups.append(current)
    chunks: list[Chunk] = []
    for index, group in enumerate(groups):
        section = f"{doc.title} segment {index + 1}"
        chunks.extend(chunk_text(" ".join(group), source_id=doc.source_id, document=doc.title, url=doc.url,
                                 section=section, page=doc.pages[0][0] if doc.pages else None,
                                 chunk_size=max_words + 100, overlap=0, metadata=_doc_metadata(doc),
                                 occurrence=index, header=True, version="E-semantic"))
    return chunks


def chunk_documents(docs: Iterable[LogicalDocument]) -> list[Chunk]:
    """Production chunker (strategy C)."""
    chunks: list[Chunk] = []
    for doc in docs:
        chunks.extend(chunk_structure(doc))
    return chunks


def chunks_from_pdf(path: Path, *, source_id: str, document: str, url: str | None,
                    metadata: dict | None = None) -> list[Chunk]:
    """Single-file helper (used for user-uploaded policies)."""
    from app.ingestion.documents import split_pdf

    metadata = metadata or {}
    row = {
        "id": source_id, "title": document, "url": url or "", "state": str(metadata.get("state", "")),
        "doc_type": str(metadata.get("doc_type", "policy")), "policy_id": str(metadata.get("policy_id", "")),
        "effective_from": str(metadata.get("effective_from", "")), "effective_to": str(metadata.get("effective_to", "")),
        "licence_note": str(metadata.get("licence_note", "user upload")),
    }
    docs, _ = split_pdf(Path(path), row)
    return chunk_documents(docs)
