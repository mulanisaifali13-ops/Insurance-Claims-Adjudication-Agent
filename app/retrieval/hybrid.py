"""Hybrid retrieval: metadata filter first, then dense (Chroma) + BM25 fused with
weighted Reciprocal Rank Fusion, optional cross-encoder rerank.

Filters (plan 7.3): state; document type; and for policy documents the policy_id
plus the edition's effective window, stored as integers (YYYYMMDD) because Chroma
range filters only work on numbers. Regulations/procedures are filtered by state
only. User-uploaded policies live in a separate Chroma collection and BM25 file.
"""

from __future__ import annotations

import json
import pickle
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

COLLECTION = "claims_corpus"
UPLOAD_COLLECTION = "user_policies"
NON_POLICY_TYPES = ["regulation", "procedure"]
STOPWORDS = {
    "the", "a", "an", "of", "to", "and", "or", "in", "on", "for", "is", "was", "be", "by", "with",
    "as", "at", "it", "this", "that", "any", "if", "are", "from", "we", "you", "your", "our",
}
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def tokenize(text: str) -> list[str]:
    return [tok for tok in re.findall(r"[a-z0-9]+(?:[.'-][a-z0-9]+)*", text.lower()) if tok not in STOPWORDS]


@dataclass(frozen=True)
class RetrievedDocument:
    chunk_id: str
    source_id: str
    document: str
    section: str
    text: str
    score: float
    page: int | None
    url: str | None
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class RetrievalFilter:
    state: str | None = None
    doc_types: tuple[str, ...] | None = None
    policy_id: str | None = None
    loss_date: int | None = None  # YYYYMMDD

    def where(self) -> dict | None:
        clauses: list[dict] = []
        if self.state:
            clauses.append({"state": self.state})
        if self.doc_types:
            clauses.append({"doc_type": {"$in": list(self.doc_types)}})
        if self.policy_id:
            policy_clause: list[dict] = [{"policy_id": self.policy_id}]
            if self.loss_date:
                policy_clause += [{"effective_from": {"$lte": self.loss_date}},
                                  {"effective_to": {"$gte": self.loss_date}}]
            clauses.append({"$or": [{"$and": policy_clause} if len(policy_clause) > 1 else policy_clause[0],
                                    {"doc_type": {"$in": NON_POLICY_TYPES}}]})
        if not clauses:
            return None
        return clauses[0] if len(clauses) == 1 else {"$and": clauses}

    def matches(self, meta: dict) -> bool:
        if self.state and meta.get("state") != self.state:
            return False
        if self.doc_types and meta.get("doc_type") not in self.doc_types:
            return False
        if self.policy_id and meta.get("doc_type") not in NON_POLICY_TYPES:
            if str(meta.get("policy_id", "")).upper() != self.policy_id:
                return False
            if self.loss_date and not (int(meta.get("effective_from", 0)) <= self.loss_date
                                       <= int(meta.get("effective_to", 99991231))):
                return False
        return True


class SentenceTransformerEmbedding:
    """Chroma-compatible embedding function with a separate query encoder."""

    def __init__(self, model_name: str = "BAAI/bge-base-en-v1.5"):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def __call__(self, input):  # noqa: A002 - Chroma's signature
        return self.model.encode(list(input), normalize_embeddings=True, convert_to_numpy=True,
                                 batch_size=16).tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        prefix = "passage: " if "e5" in self.model_name.lower() else ""
        return self.model.encode([prefix + t for t in texts], normalize_embeddings=True,
                                 convert_to_numpy=True, batch_size=16).tolist()

    def embed_query(self, text: str) -> list[float]:
        name = self.model_name.lower()
        prefix = BGE_QUERY_PREFIX if "bge" in name and "m3" not in name else ("query: " if "e5" in name else "")
        return self.model.encode([prefix + text], normalize_embeddings=True, convert_to_numpy=True)[0].tolist()

    @staticmethod
    def name() -> str:
        return "sentence-transformers"

    def is_legacy(self) -> bool:
        return False

    def get_config(self) -> dict:
        return {"model_name": self.model_name}

    @staticmethod
    def build_from_config(config: dict) -> "SentenceTransformerEmbedding":
        return SentenceTransformerEmbedding(config.get("model_name", "BAAI/bge-base-en-v1.5"))


class HybridRetriever:
    def __init__(
        self,
        chroma_path: str | Path,
        bm25_path: str | Path,
        embedding_model: str = "BAAI/bge-base-en-v1.5",
        reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        uploads_dir: str | Path | None = None,
    ):
        import chromadb
        from rank_bm25 import BM25Okapi

        self.chroma_path = Path(chroma_path)
        self.bm25_path = Path(bm25_path)
        self.embedding = SentenceTransformerEmbedding(embedding_model)
        self.client = chromadb.PersistentClient(path=str(self.chroma_path))
        self.collection = self.client.get_collection(name=COLLECTION)
        with self.bm25_path.open("rb") as handle:
            payload = pickle.load(handle)
        self.chunks: dict[str, dict] = dict(payload["chunks"])
        self.chunk_ids: list[str] = list(payload["chunk_ids"])
        self.upload_collection = None
        uploads_file = Path(uploads_dir) / "chunks.jsonl" if uploads_dir else None
        if uploads_file and uploads_file.exists():
            try:
                self.upload_collection = self.client.get_collection(name=UPLOAD_COLLECTION)
                for line in uploads_file.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        row = json.loads(line)
                        self.chunks[row["chunk_id"]] = row
                        self.chunk_ids.append(row["chunk_id"])
            except Exception:
                self.upload_collection = None
        if len(self.chunk_ids) != len(payload["chunk_ids"]) or payload.get("tokenizer") != "v2":
            self.bm25 = BM25Okapi([tokenize(self.chunks[cid]["text"]) for cid in self.chunk_ids])
        else:
            self.bm25 = payload["bm25"]
        self.reranker_model = reranker_model
        self._reranker = None

    @property
    def reranker(self):
        if self._reranker is None:
            from sentence_transformers import CrossEncoder

            self._reranker = CrossEncoder(self.reranker_model)
        return self._reranker

    @staticmethod
    def reciprocal_rank_fusion(dense_ids: Iterable[str], bm25_ids: Iterable[str], k: int = 60) -> dict[str, float]:
        return HybridRetriever.weighted_reciprocal_rank_fusion(dense_ids, bm25_ids, 1.0, 1.0, k)

    @staticmethod
    def weighted_reciprocal_rank_fusion(dense_ids: Iterable[str], bm25_ids: Iterable[str],
                                        dense_weight: float = 0.5, bm25_weight: float = 0.5,
                                        k: int = 60) -> dict[str, float]:
        fused: dict[str, float] = {}
        for rank, chunk_id in enumerate(dense_ids):
            fused[chunk_id] = fused.get(chunk_id, 0.0) + dense_weight / (k + rank + 1)
        for rank, chunk_id in enumerate(bm25_ids):
            fused[chunk_id] = fused.get(chunk_id, 0.0) + bm25_weight / (k + rank + 1)
        return fused

    def _dense(self, query: str, k: int, flt: RetrievalFilter) -> list[str]:
        vector = self.embedding.embed_query(query)
        scored: list[tuple[float, str]] = []
        for collection in filter(None, [self.collection, self.upload_collection]):
            try:
                result = collection.query(query_embeddings=[vector], n_results=k, where=flt.where(),
                                          include=["distances"])
            except Exception:
                continue
            scored += list(zip(result["distances"][0], result["ids"][0]))
        return [cid for _, cid in sorted(scored)[:k] if cid in self.chunks]

    def _bm25(self, query: str, k: int, flt: RetrievalFilter) -> tuple[list[str], dict[str, float]]:
        scores = self.bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        ids, score_map = [], {}
        for index in order:
            if scores[index] <= 0:
                break
            chunk_id = self.chunk_ids[index]
            if not flt.matches(self.chunks[chunk_id].get("metadata", {})):
                continue
            ids.append(chunk_id)
            score_map[chunk_id] = float(scores[index])
            if len(ids) == k:
                break
        return ids, score_map

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 6,
        dense_k: int = 20,
        bm25_k: int = 20,
        state: str | None = None,
        doc_type: str | None = None,
        doc_types: tuple[str, ...] | None = None,
        policy_id: str | None = None,
        loss_date: int | None = None,
        mode: str = "hybrid",
        dense_weight: float = 0.5,
        bm25_weight: float = 0.5,
        rerank: bool = False,
    ) -> list[RetrievedDocument]:
        flt = RetrievalFilter(state=state, doc_types=doc_types or ((doc_type,) if doc_type else None),
                              policy_id=policy_id.upper() if policy_id else None, loss_date=loss_date)
        if mode == "dense":
            ids = self._dense(query, max(dense_k, top_k), flt)
            fused = {cid: 1.0 / (rank + 1) for rank, cid in enumerate(ids)}
        elif mode == "bm25":
            ids, fused = self._bm25(query, max(bm25_k, top_k), flt)
        else:
            dense_ids = self._dense(query, dense_k, flt)
            bm25_ids, _ = self._bm25(query, bm25_k, flt)
            fused = self.weighted_reciprocal_rank_fusion(dense_ids, bm25_ids, dense_weight, bm25_weight)
            ids = sorted(fused, key=fused.get, reverse=True)[:dense_k]
        if rerank and ids:
            scores = self.reranker.predict([(query, self.chunks[cid]["text"]) for cid in ids])
            reranked = sorted(zip(ids, scores), key=lambda item: item[1], reverse=True)
            ids = [cid for cid, _ in reranked]
            # map logits to (0,1) so scores stay non-negative
            fused = {cid: float(1 / (1 + pow(2.718281828, -float(s)))) for cid, s in reranked}
        return [self._to_doc(cid, fused[cid]) for cid in ids[:top_k]]

    def retrieve_many(self, queries: list[str], *, top_k: int = 10, per_query_k: int = 6,
                      **kwargs) -> list[RetrievedDocument]:
        """Run every query, then fuse the per-query rankings with RRF."""
        fused: dict[str, float] = {}
        for query in queries:
            for rank, doc in enumerate(self.retrieve(query, top_k=per_query_k, **kwargs)):
                fused[doc.chunk_id] = fused.get(doc.chunk_id, 0.0) + 1.0 / (60 + rank + 1)
        ranked = sorted(fused, key=fused.get, reverse=True)[:top_k]
        top = max(fused.values()) if fused else 1.0
        return [self._to_doc(cid, fused[cid] / top) for cid in ranked]

    def _to_doc(self, chunk_id: str, score: float) -> RetrievedDocument:
        chunk = self.chunks[chunk_id]
        metadata = {k: v for k, v in chunk.get("metadata", {}).items()
                    if isinstance(v, (str, int, float, bool)) and k != "parent_text"}
        return RetrievedDocument(
            chunk_id=chunk_id,
            source_id=chunk["source_id"],
            document=chunk["document"],
            section=chunk["section"],
            text=chunk["text"],
            score=max(0.0, float(score)),
            page=chunk.get("page"),
            url=chunk.get("url"),
            metadata=metadata,
        )


_CACHE: dict[str, HybridRetriever] = {}


def get_retriever(refresh: bool = False) -> HybridRetriever:
    """Process-wide cached retriever (loading the embedding model is slow)."""
    from app.config import get_settings

    settings = get_settings()
    if refresh or "default" not in _CACHE:
        _CACHE["default"] = HybridRetriever(
            settings.chroma_path, settings.bm25_path,
            embedding_model=settings.embedding_model,
            reranker_model=settings.reranker_model,
            uploads_dir=settings.uploads_dir,
        )
    return _CACHE["default"]
