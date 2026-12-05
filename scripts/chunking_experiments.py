"""Chunking strategies A-E, a size/overlap sweep and an embedding-model comparison.

    python scripts/chunking_experiments.py                 (everything, ~10-20 min on CPU)
    python scripts/chunking_experiments.py --skip-embeddings
    python scripts/chunking_experiments.py --skip-chunking

Every variant is indexed in memory (dense + BM25, weighted RRF 0.3/0.7) and
queried with the labelled claims' descriptions under production filters, so
the strategies compete on equal terms. A hit = a retrieved chunk (for D: its
parent section) contains the claim's decisive policy excerpt.

Strategies
  A  recursive fixed-size split of the whole document (450 words / 50 overlap), no header
  B  structure-first sections, no contextual header
  C  structure-first sections + "Document | Form | Section" header  (PRODUCTION)
  D  parent-child: 150-word children searched, parent section returned
  E  semantic: sentence-embedding breakpoints (20th percentile similarity)

Writes data/evaluation/chunking_experiments.json and embedding_comparison.json.
"""

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.evaluation.retrieval_eval import InMemoryIndex, build_cases, evaluate  # noqa: E402
from app.ingestion.chunking import (  # noqa: E402
    chunk_parent_child, chunk_recursive, chunk_semantic, chunk_structure,
)
from app.ingestion.documents import extract_documents  # noqa: E402
from app.retrieval.hybrid import SentenceTransformerEmbedding  # noqa: E402

EVAL = ROOT / "data" / "evaluation"
PRODUCTION_EMBEDDING = "BAAI/bge-base-en-v1.5"
WORD_BUDGET = 1200  # roughly what the coverage analyzer reads per claim
EMBEDDING_MODELS = ["sentence-transformers/all-MiniLM-L6-v2", "BAAI/bge-small-en-v1.5",
                    PRODUCTION_EMBEDDING, "intfloat/e5-base-v2"]


def as_dicts(chunks) -> list[dict]:
    rows = []
    for c in chunks:
        row = asdict(c)
        # D: relevance is judged on the parent section the model would receive
        if "parent_text" in row["metadata"]:
            row["eval_text"] = row["metadata"]["parent_text"]
        rows.append(row)
    return rows


def run_variant(name: str, chunks: list[dict], claims: list[dict], embedder, base_cases) -> dict:
    started = time.perf_counter()
    index = InMemoryIndex(chunks, embedder)
    build_s = time.perf_counter() - started
    eval_texts = [c.get("eval_text", c["text"]) for c in chunks]

    def search(case):
        seen, out = set(), []
        for i in index.search(case.query, case.filter, mode="hybrid", dense_weight=0.3, bm25_weight=0.7, n=30):
            key = eval_texts[i]
            if key in seen:  # D: several children of one parent count once
                continue
            seen.add(key)
            out.append((chunks[i]["chunk_id"], key))
        return out

    metrics = evaluate(search, base_cases)

    def budgeted(case):
        # Same amount of text for every strategy: chunks until 1,200 words.
        out, used = [], 0
        for cid, text in search(case):
            if used >= WORD_BUDGET:
                break
            out.append((cid, text))
            used += len(text.split())
        return out

    at_budget = evaluate(budgeted, base_cases, k=50)
    words = [len(c["text"].split()) for c in chunks]
    row = {"variant": name, "chunks": len(chunks), "avg_words": round(sum(words) / len(words), 1),
           "index_build_s": round(build_s, 1), **metrics,
           f"recall_at_{WORD_BUDGET}_words": at_budget["recall_at_50"], f"mrr_at_{WORD_BUDGET}_words": at_budget["mrr"]}
    print(f"{name:38} chunks={row['chunks']:4} avg={row['avg_words']:6} R@6={row['recall_at_6']} "
          f"MRR={row['mrr']} nDCG={row['ndcg_at_6']} R@{WORD_BUDGET}w={row[f'recall_at_{WORD_BUDGET}_words']}",
          flush=True)
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-chunking", action="store_true")
    ap.add_argument("--skip-embeddings", action="store_true")
    args = ap.parse_args()
    docs, _ = extract_documents(ROOT / "data" / "raw", ROOT / "data" / "manifests" / "sources.csv",
                                ROOT / "data" / "manifests" / "document_map.csv")
    claims = json.loads((EVAL / "labeled_claims.json").read_text(encoding="utf-8"))
    production = as_dicts([c for d in docs for c in chunk_structure(d)])
    # Same case set for every variant: built from the production chunks.
    cases = build_cases(claims, production)
    print(f"{len(docs)} logical documents, {len(cases)} benchmark cases")

    if not args.skip_chunking:
        embedder = SentenceTransformerEmbedding(PRODUCTION_EMBEDDING)
        variants = [
            ("A recursive 450/50", as_dicts([c for d in docs for c in chunk_recursive(d)])),
            ("B structure, no header", as_dicts([c for d in docs for c in chunk_structure(d, header=False)])),
            ("C structure + header (production)", production),
            ("D parent-child 150/30", as_dicts([c for d in docs for c in chunk_parent_child(d)])),
            ("E semantic breakpoints", as_dicts([c for d in docs for c in chunk_semantic(
                d, lambda s: embedder.embed_documents(s))])),
        ]
        sweep = [(f"C size {size} / overlap {overlap}",
                  as_dicts([c for d in docs for c in chunk_structure(d, size=size, overlap=overlap)]))
                 for size, overlap in [(250, 25), (350, 50), (600, 60), (450, 0), (450, 100)]]
        rows = [run_variant(n, ch, claims, embedder, cases) for n, ch in variants]
        sweep_rows = [run_variant(n, ch, claims, embedder, cases) for n, ch in sweep]
        budget_key = f"recall_at_{WORD_BUDGET}_words"
        best = max(rows, key=lambda r: (r[budget_key], r["mrr"]))
        (EVAL / "chunking_experiments.json").write_text(json.dumps({
            "results": rows + sweep_rows,
            "strategies": rows,
            "size_overlap_sweep": sweep_rows,
            "winner": best["variant"],
            "production": "C structure + header (production), 450/50 policy, 600/60 regulation",
            "cases": len(cases),
            "winner_metric": budget_key,
            "note": ("Hybrid RRF 0.3/0.7 with bge-base; queries are claim descriptions with production filters. "
                     "Recall@6 favours large chunks (6 x 400-word chunks carry twice the text of 6 x 190), so "
                     f"the winner is picked at an equal {WORD_BUDGET}-word budget. Production keeps C: "
                     "section-aligned chunks give each citation an exact section and page, which A (one "
                     "title for the whole document) and E lose. With ~50 cases, one case = ~0.02, so "
                     "differences under ~0.04 are noise."),
        }, indent=2), encoding="utf-8")

    if not args.skip_embeddings:
        results = []
        for model in EMBEDDING_MODELS:
            try:
                embedder = SentenceTransformerEmbedding(model)
            except Exception as exc:
                print(f"skip {model}: {type(exc).__name__}")
                continue
            started = time.perf_counter()
            index = InMemoryIndex(production, embedder)
            build_s = time.perf_counter() - started
            for mode in ("dense", "hybrid"):
                metrics = evaluate(lambda case: index.search_case(case, mode=mode), cases)
                results.append({"model": model, "mode": mode, "dim": len(index.matrix[0]),
                                "index_build_s": round(build_s, 1), **metrics})
                print(f"{model:42} {mode:6} R@6={metrics['recall_at_6']} MRR={metrics['mrr']} "
                      f"{metrics['latency_ms']} ms", flush=True)
        hybrid = [r for r in results if r["mode"] == "hybrid"]
        winner = max(hybrid, key=lambda r: (r["recall_at_6"], r["mrr"]))["model"] if hybrid else None
        (EVAL / "embedding_comparison.json").write_text(json.dumps({
            "results": results, "winner": winner, "production": PRODUCTION_EMBEDDING, "cases": len(cases),
            "note": ("Strategy C chunks, production filters. bge models use the bge query instruction, "
                     "e5 uses query:/passage: prefixes. Dense-only numbers show the embedding itself; "
                     "hybrid shows what the agent actually gets after RRF with BM25."),
        }, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
