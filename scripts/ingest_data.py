"""Parse data/raw/ into logical documents and citation-ready chunks.

    python scripts/ingest_data.py

Writes:
  data/processed/chunks.jsonl     production chunks (strategy C, structure-first-v2)
  data/processed/documents.json   logical documents (policy / endorsement / notice / regulation / procedure)
  data/processed/ingest_report.json  counts, skipped pages and why
"""

import json
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.ingestion.chunking import CHUNKING_VERSION, chunk_documents  # noqa: E402
from app.ingestion.documents import extract_documents  # noqa: E402

MANIFEST = ROOT / "data" / "manifests" / "sources.csv"
DOCUMENT_MAP = ROOT / "data" / "manifests" / "document_map.csv"
OUT = ROOT / "data" / "processed"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    documents, skipped = extract_documents(ROOT / "data" / "raw", MANIFEST, DOCUMENT_MAP)
    if not documents:
        print("No source files found. Run: python scripts/fetch_data.py --core")
        return 1
    chunks = chunk_documents(documents)
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids)), "duplicate chunk IDs"

    with (OUT / "chunks.jsonl").open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")

    doc_rows = []
    for doc in documents:
        n = sum(1 for c in chunks if c.source_id == doc.source_id)
        doc_rows.append({
            "source_id": doc.source_id, "parent_source_id": doc.parent_source_id, "title": doc.title,
            "doc_type": doc.doc_type, "state": doc.state, "url": doc.url,
            "policy_id": doc.metadata.get("policy_id", ""), "form_id": doc.metadata.get("form_id", ""),
            "edition": doc.metadata.get("edition", ""), "effective_from": doc.metadata.get("effective_from", 0),
            "effective_to": doc.metadata.get("effective_to", 99991231), "citation": doc.metadata.get("citation", ""),
            "pages": [p for p, _ in doc.pages], "chunks": n,
        })
        print(f"[{n:4} chunks] {doc.doc_type:11} {doc.source_id:40} {doc.title[:60]}")
    (OUT / "documents.json").write_text(json.dumps(doc_rows, indent=2), encoding="utf-8")

    report = {
        "chunking_version": CHUNKING_VERSION,
        "documents": len(documents),
        "chunks": len(chunks),
        "chunks_by_doc_type": dict(Counter(c.metadata["doc_type"] for c in chunks)),
        "chunks_by_state": dict(Counter(c.metadata["state"] for c in chunks)),
        "documents_by_type": dict(Counter(d.doc_type for d in documents)),
        "skipped_pages": skipped,
    }
    (OUT / "ingest_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "skipped_pages"}, indent=2))
    print(f"Skipped {len(skipped)} pages (non-English or duplicate). Wrote {len(chunks)} chunks.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
