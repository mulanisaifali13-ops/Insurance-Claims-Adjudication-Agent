"""Bundled demo pack (plan 12.1): a prebuilt Chroma + BM25 index and sample
claims in data/demo/, so a fresh clone works offline apart from the LLM call.

`load_demo_data()` (the UI's "Load demo data" button, `make demo`) copies the
prebuilt index into data/ when no index exists yet. It never overwrites an
existing index unless force=True."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from app.config import get_settings

DEMO_FILES = {
    "chroma_db": "chroma_db",
    "bm25/bm25.pkl": "bm25/bm25.pkl",
    "processed/chunks.jsonl": "processed/chunks.jsonl",
    "processed/documents.json": "processed/documents.json",
    "processed/ingest_report.json": "processed/ingest_report.json",
}


def demo_dir() -> Path:
    return get_settings().data_dir / "demo"


def index_ready() -> bool:
    s = get_settings()
    return ((s.chroma_path / "chroma.sqlite3").exists() and s.bm25_path.exists()
            and (s.data_dir / "processed" / "documents.json").exists())


def demo_pack_available() -> bool:
    return (demo_dir() / "index" / "bm25" / "bm25.pkl").exists()


def load_demo_data(force: bool = False) -> dict:
    data = get_settings().data_dir
    source = demo_dir() / "index"
    if not demo_pack_available():
        return {"loaded": False, "reason": "Demo pack not found; run scripts/build_demo_pack.py."}
    if index_ready() and not force:
        return {"loaded": False, "reason": "An index already exists; nothing was overwritten."}
    copied = []
    for src_rel, dst_rel in DEMO_FILES.items():
        src, dst = source / src_rel, data / dst_rel
        if not src.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(src, dst)
        copied.append(dst_rel)
    try:
        from app.retrieval.hybrid import get_retriever

        get_retriever(refresh=True)
    except Exception:
        pass
    return {"loaded": True, "copied": copied}


def sample_claims() -> list[dict]:
    path = demo_dir() / "claims" / "sample_claims.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
