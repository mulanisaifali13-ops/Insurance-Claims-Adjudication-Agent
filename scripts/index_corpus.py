"""Build the persistent dense (Chroma) and BM25 indices from processed chunks.

    python scripts/index_corpus.py
"""

import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import get_settings  # noqa: E402
from app.retrieval.hybrid import COLLECTION, SentenceTransformerEmbedding, tokenize  # noqa: E402

CHUNKS = ROOT / "data" / "processed" / "chunks.jsonl"


def main() -> int:
    import chromadb
    from rank_bm25 import BM25Okapi

    settings = get_settings()
    rows = [json.loads(line) for line in CHUNKS.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise RuntimeError("No processed chunks found. Run scripts/ingest_data.py first.")

    chroma, bm25_path = settings.chroma_path, settings.bm25_path
    chroma.mkdir(parents=True, exist_ok=True)
    bm25_path.parent.mkdir(parents=True, exist_ok=True)

    embedder = SentenceTransformerEmbedding(settings.embedding_model)
    client = chromadb.PersistentClient(path=str(chroma))
    for name in (COLLECTION, "user_policies"):  # rebuild from chunks (the index is derived data)
        try:
            client.delete_collection(name)
        except Exception:
            pass
    collection = client.create_collection(name=COLLECTION, metadata={"hnsw:space": "cosine",
                                                                     "embedding_model": settings.embedding_model})
    texts = [row["text"] for row in rows]
    print(f"Embedding {len(rows)} chunks with {settings.embedding_model} ...")
    vectors = embedder.embed_documents(texts)
    metadatas = [{k: v for k, v in row["metadata"].items() if isinstance(v, (str, int, float, bool))} for row in rows]
    for start in range(0, len(rows), 256):
        end = start + 256
        collection.add(ids=[r["chunk_id"] for r in rows[start:end]], documents=texts[start:end],
                       embeddings=vectors[start:end], metadatas=metadatas[start:end])

    bm25 = BM25Okapi([tokenize(t) for t in texts])
    with bm25_path.open("wb") as handle:
        pickle.dump({"bm25": bm25, "chunk_ids": [r["chunk_id"] for r in rows],
                     "chunks": {r["chunk_id"]: r for r in rows}, "tokenizer": "v2",
                     "embedding_model": settings.embedding_model}, handle)

    uploads = settings.uploads_dir / "chunks.jsonl"
    if uploads.exists() and uploads.read_text(encoding="utf-8").strip():
        up_rows = [json.loads(line) for line in uploads.read_text(encoding="utf-8").splitlines() if line.strip()]
        up = client.create_collection(name="user_policies", metadata={"hnsw:space": "cosine"})
        up.add(ids=[r["chunk_id"] for r in up_rows], documents=[r["text"] for r in up_rows],
               embeddings=embedder.embed_documents([r["text"] for r in up_rows]),
               metadatas=[{k: v for k, v in r["metadata"].items() if isinstance(v, (str, int, float, bool))}
                          for r in up_rows])
        print(f"Re-indexed {len(up_rows)} user-uploaded chunks.")
    print(f"Indexed {len(rows)} chunks in ChromaDB ({chroma.relative_to(ROOT)}) and BM25 ({bm25_path.relative_to(ROOT)}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
