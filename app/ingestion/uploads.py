"""Bring-your-own policy: an uploaded PDF is split into logical documents,
chunked with the production chunker, scanned for injected instructions
(flagged chunks are quarantined, never indexed), embedded into a SEPARATE
Chroma collection ("user_policies") and registered so the doc_classifier can
select it by policy_id and loss date."""

from __future__ import annotations

import json
import re
import tempfile
from dataclasses import asdict
from pathlib import Path

from app.config import get_settings
from app.guardrails.input_guard import detect_injection
from app.ingestion.documents import date_to_int, split_pdf
from app.ingestion.chunking import chunk_documents

MAX_UPLOAD_BYTES = 15 * 1024 * 1024


def add_user_policy(pdf_bytes: bytes, *, filename: str, policy_id: str, state: str, title: str | None = None,
                    effective_from: str = "", effective_to: str = "") -> dict:
    if not pdf_bytes.startswith(b"%PDF"):
        raise ValueError("Only PDF files are accepted.")
    if len(pdf_bytes) > MAX_UPLOAD_BYTES:
        raise ValueError("File is larger than 15 MB.")
    policy_id = policy_id.strip().upper()
    if not re.fullmatch(r"[A-Z0-9][A-Z0-9._-]{1,60}", policy_id):
        raise ValueError("policy_id may contain letters, digits, '.', '_' and '-'.")
    if state not in {"TX", "CA", "FL"}:
        raise ValueError("state must be TX, CA or FL.")

    settings = get_settings()
    uploads = settings.uploads_dir
    uploads.mkdir(parents=True, exist_ok=True)
    source_id = f"upload_{re.sub(r'[^a-z0-9]+', '_', policy_id.lower())}"
    row = {
        "id": source_id, "title": title or f"Uploaded policy {policy_id}", "url": f"upload://{filename}",
        "state": state, "doc_type": "policy", "policy_id": policy_id, "licence_note": "user upload",
        "effective_from": effective_from, "effective_to": effective_to,
    }
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "upload.pdf"
        path.write_bytes(pdf_bytes)
        docs, skipped = split_pdf(path, row)
    if not docs:
        from app.ingestion.ocr import ocr_status

        ocr = ocr_status()
        hint = "" if ocr["available"] else f" Scanned PDFs need OCR, which is unavailable: {ocr['status']}."
        raise ValueError("No extractable English text found in the PDF." + hint)
    chunks = chunk_documents(docs)
    clean = [c for c in chunks if not detect_injection(c.text)]
    quarantined = [c.chunk_id for c in chunks if detect_injection(c.text)]

    from app.retrieval.hybrid import UPLOAD_COLLECTION, SentenceTransformerEmbedding, get_retriever
    import chromadb

    client = chromadb.PersistentClient(path=str(settings.chroma_path))
    collection = client.get_or_create_collection(UPLOAD_COLLECTION, metadata={"hnsw:space": "cosine"})
    existing = collection.get(where={"parent_source_id": source_id})
    if existing["ids"]:
        collection.delete(ids=existing["ids"])
    if clean:
        embedder = SentenceTransformerEmbedding(settings.embedding_model)
        collection.add(
            ids=[c.chunk_id for c in clean],
            documents=[c.text for c in clean],
            embeddings=embedder.embed_documents([c.text for c in clean]),
            metadatas=[{k: v for k, v in c.metadata.items() if isinstance(v, (str, int, float, bool))} for c in clean],
        )

    chunks_file = uploads / "chunks.jsonl"
    kept_rows = []
    if chunks_file.exists():
        kept_rows = [line for line in chunks_file.read_text(encoding="utf-8").splitlines()
                     if line.strip() and json.loads(line)["metadata"].get("parent_source_id") != source_id]
    kept_rows += [json.dumps(asdict(c), ensure_ascii=False) for c in clean]
    chunks_file.write_text("\n".join(kept_rows) + "\n", encoding="utf-8")

    docs_file = uploads / "documents.json"
    registry = json.loads(docs_file.read_text(encoding="utf-8")) if docs_file.exists() else []
    registry = [d for d in registry if d.get("parent_source_id") != source_id]
    for doc in docs:
        registry.append({
            "source_id": doc.source_id, "parent_source_id": doc.parent_source_id, "title": doc.title,
            "doc_type": doc.doc_type, "state": doc.state, "policy_id": policy_id, "url": doc.url,
            "edition": doc.metadata.get("edition", ""), "form_id": doc.metadata.get("form_id", ""),
            "effective_from": date_to_int(effective_from, 0), "effective_to": date_to_int(effective_to, 99991231),
            "pages": [p for p, _ in doc.pages],
        })
    docs_file.write_text(json.dumps(registry, indent=2), encoding="utf-8")
    try:
        get_retriever(refresh=True)
    except Exception:
        pass
    return {
        "policy_id": policy_id, "source_id": source_id, "documents": len(docs),
        "chunks_indexed": len(clean), "chunks_quarantined": len(quarantined),
        "quarantined_ids": quarantined, "skipped_pages": len(skipped),
    }
