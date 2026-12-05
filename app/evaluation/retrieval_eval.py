"""Retrieval evaluation shared by the benchmark, chunking and embedding experiments.

Ground truth
------------
* excerpt match (automatic): each labelled claim names the policy language that
  decides it (`excerpt`). A retrieved chunk is a hit when its text contains that
  excerpt and it is allowed by the claim's filters (state, policy_id, loss date).
  Claims whose excerpt is too generic (matches more than `max_hits` chunks, e.g.
  "declarations") are left out. Used for Recall@k / MRR / nDCG.
* qrels (data/evaluation/retrieval_qrels.json): per-claim chunk judgments
  (relevant 1 / not relevant 0) from scripts/label_chunks.py. Used for
  Precision@k. LLM-assisted labels are marked `silver` until a human confirms them.

Queries are the claim description (what a user actually types), not hand-written
probes, so the numbers reflect production conditions.
"""

from __future__ import annotations

import json
import math
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from app.guardrails.output_guard import normalize
from app.retrieval.hybrid import RetrievalFilter, tokenize

K = 6


@dataclass
class RetrievalCase:
    claim_id: str
    query: str
    excerpt: str
    state: str
    policy_id: str
    loss_date: int
    claim_type: str
    queries: list[str] = field(default_factory=list)  # production multi-query set

    @property
    def filter(self) -> RetrievalFilter:
        return RetrievalFilter(state=self.state, policy_id=self.policy_id.upper(), loss_date=self.loss_date)

    @property
    def filter_kwargs(self) -> dict:
        return {"state": self.state, "policy_id": self.policy_id, "loss_date": self.loss_date}


def contains_excerpt(text: str, excerpt: str) -> bool:
    return bool(excerpt) and normalize(excerpt) in normalize(text)


def production_queries(claim: dict) -> list[str]:
    from app.graph.nodes import AdjudicationNodes, GraphDeps
    from app.schemas.claim import ClaimSubmission
    from app.schemas.state import ClaimState

    from app.evaluation.agent_eval import CLAIM_FIELDS

    submission = ClaimSubmission(**{k: v for k, v in claim.items() if k in CLAIM_FIELDS})
    node = AdjudicationNodes(GraphDeps(retriever_factory=lambda: None))
    return node.query_builder(ClaimState(claim=submission, trace_id="bench")).queries


def build_cases(claims: list[dict], chunks: list[dict], *, max_hits: int = 12) -> list[RetrievalCase]:
    cases = []
    for claim in claims:
        excerpt = (claim.get("excerpt") or "").strip()
        if not excerpt or "prompt injection" in excerpt.lower():
            continue
        case = RetrievalCase(
            claim_id=claim["claim_id"], query=claim["description"], excerpt=excerpt, state=claim["state"],
            policy_id=claim["policy_id"], loss_date=int(str(claim["loss_date"]).replace("-", "")),
            claim_type=claim["claim_type"],
        )
        flt = case.filter
        hits = [c for c in chunks if contains_excerpt(c["text"], excerpt)]
        allowed = [c for c in hits if flt.matches(c.get("metadata", {}))]
        if not allowed or len(hits) > max_hits:
            continue
        case.queries = production_queries(claim)
        cases.append(case)
    return cases


def load_qrels(path: Path) -> dict[str, dict[str, int]]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {cid: {k: int(v["relevant"]) if isinstance(v, dict) else int(v) for k, v in judged.items()}
            for cid, judged in data.get("judgments", {}).items()}


def evaluate(search: Callable[[RetrievalCase], list[tuple[str, str]]], cases: list[RetrievalCase], *,
             k: int = K, qrels: dict[str, dict[str, int]] | None = None) -> dict:
    """`search(case)` returns ranked (chunk_id, text) pairs."""
    recall, rr, ndcg, prec_excerpt, prec_qrels, judged_share, latency = [], [], [], [], [], [], []
    for case in cases:
        started = time.perf_counter()
        ranked = search(case)[:k]
        latency.append((time.perf_counter() - started) * 1000)
        rel = [contains_excerpt(text, case.excerpt) for _, text in ranked]
        recall.append(1.0 if any(rel) else 0.0)
        first = next((i for i, r in enumerate(rel) if r), None)
        rr.append(0.0 if first is None else 1.0 / (first + 1))
        dcg = sum(1.0 / math.log2(i + 2) for i, r in enumerate(rel) if r)
        ideal = sum(1.0 / math.log2(i + 2) for i in range(min(k, max(1, sum(rel)))))
        ndcg.append(dcg / ideal if ideal else 0.0)
        prec_excerpt.append(sum(rel) / k)
        judged = (qrels or {}).get(case.claim_id)
        if judged:
            prec_qrels.append(sum(judged.get(cid, 0) for cid, _ in ranked) / k)
            judged_share.append(sum(1 for cid, _ in ranked if cid in judged) / max(1, len(ranked)))
    out = {
        "cases": len(cases),
        f"recall_at_{k}": round(statistics.mean(recall), 3) if recall else None,
        "mrr": round(statistics.mean(rr), 3) if rr else None,
        f"ndcg_at_{k}": round(statistics.mean(ndcg), 3) if ndcg else None,
        f"precision_at_{k}_excerpt": round(statistics.mean(prec_excerpt), 3) if prec_excerpt else None,
        f"precision_at_{k}_qrels": round(statistics.mean(prec_qrels), 3) if prec_qrels else None,
        "qrels_cases": len(prec_qrels),
        "qrels_judged_share": round(statistics.mean(judged_share), 3) if judged_share else None,
        "latency_ms": round(statistics.mean(latency), 1) if latency else None,
    }
    return out


class InMemoryIndex:
    """Dense + BM25 + weighted RRF over an arbitrary chunk list (no Chroma), so
    chunking strategies and embedding models can be compared on equal terms."""

    def __init__(self, chunks: list[dict], embedder=None):
        import numpy as np
        from rank_bm25 import BM25Okapi

        self.np = np
        self.chunks = chunks
        self.texts = [c["text"] for c in chunks]
        self.meta = [c.get("metadata", {}) for c in chunks]
        self.bm25 = BM25Okapi([tokenize(t) for t in self.texts])
        self.embedder = embedder
        self.matrix = np.array(embedder.embed_documents(self.texts), dtype="float32") if embedder else None

    def _allowed(self, flt: RetrievalFilter) -> list[int]:
        return [i for i, m in enumerate(self.meta) if flt.matches(m)]

    def dense(self, query: str, flt: RetrievalFilter, n: int = 20) -> list[int]:
        allowed = self._allowed(flt)
        if not allowed or self.matrix is None:
            return []
        q = self.np.array(self.embedder.embed_query(query), dtype="float32")
        scores = self.matrix[allowed] @ q
        order = self.np.argsort(-scores)[:n]
        return [allowed[i] for i in order]

    def sparse(self, query: str, flt: RetrievalFilter, n: int = 20) -> list[int]:
        scores = self.bm25.get_scores(tokenize(query))
        allowed = set(self._allowed(flt))
        order = sorted(allowed, key=lambda i: scores[i], reverse=True)
        return [i for i in order if scores[i] > 0][:n]

    def search(self, query: str, flt: RetrievalFilter, *, mode: str = "hybrid", dense_weight: float = 0.3,
               bm25_weight: float = 0.7, n: int = 20) -> list[int]:
        if mode == "dense":
            return self.dense(query, flt, n)
        if mode == "bm25":
            return self.sparse(query, flt, n)
        fused: dict[int, float] = {}
        for w, ids in ((dense_weight, self.dense(query, flt, n)), (bm25_weight, self.sparse(query, flt, n))):
            for rank, i in enumerate(ids):
                fused[i] = fused.get(i, 0.0) + w / (60 + rank + 1)
        return sorted(fused, key=fused.get, reverse=True)[:n]

    def search_case(self, case: RetrievalCase, **kwargs) -> list[tuple[str, str]]:
        ids = self.search(case.query, case.filter, **kwargs)
        return [(self.chunks[i]["chunk_id"], self.texts[i]) for i in ids]
