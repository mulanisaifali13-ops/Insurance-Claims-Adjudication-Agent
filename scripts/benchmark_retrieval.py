"""Retrieval benchmark on the real index (no LLM calls).

    python scripts/benchmark_retrieval.py              (all configurations incl. rerankers)
    python scripts/benchmark_retrieval.py --no-rerank  (fast: skip cross-encoders)

Queries are the labelled claims' own descriptions, with the production filters
(state, policy_id, loss date). Ground truth: see app/evaluation/retrieval_eval.py.

Writes data/evaluation/retrieval_report.json and data/evaluation/reranker_benchmark.json.
Exit code 1 if the production configuration falls below the Recall@6 gate.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import get_settings  # noqa: E402
from app.evaluation.retrieval_eval import K, build_cases, evaluate, load_qrels  # noqa: E402
from app.retrieval.hybrid import HybridRetriever  # noqa: E402

EVAL = ROOT / "data" / "evaluation"
# Regression gate: the measured production value on 2026-12-04 was 0.774 (53 cases).
RECALL_GATE = 0.75

RERANKERS = {
    "ms-marco-MiniLM-L-6-v2": "cross-encoder/ms-marco-MiniLM-L-6-v2",
    "ms-marco-MiniLM-L-12-v2": "cross-encoder/ms-marco-MiniLM-L-12-v2",
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-rerank", action="store_true")
    args = ap.parse_args()
    s = get_settings()
    chunks = [json.loads(line) for line in (ROOT / "data" / "processed" / "chunks.jsonl").read_text(
        encoding="utf-8").splitlines() if line.strip()]
    claims = json.loads((EVAL / "labeled_claims.json").read_text(encoding="utf-8"))
    cases = build_cases(claims, chunks)
    qrels = load_qrels(EVAL / "retrieval_qrels.json")
    retriever = HybridRetriever(s.chroma_path, s.bm25_path, embedding_model=s.embedding_model)
    print(f"{len(cases)} benchmark cases (of {len(claims)} labelled claims); qrels for {len(qrels)} claims")

    def single(**opts):
        return lambda case: [(d.chunk_id, d.text) for d in retriever.retrieve(
            case.query, top_k=K, **case.filter_kwargs, **opts)]

    def multi(**opts):
        return lambda case: [(d.chunk_id, d.text) for d in retriever.retrieve_many(
            case.queries, top_k=s.evidence_max_chunks, per_query_k=s.retrieval_top_k, **case.filter_kwargs, **opts)]

    production_opts = {"mode": s.retriever_mode, "dense_weight": s.dense_weight, "bm25_weight": s.bm25_weight,
                       "rerank": s.retriever_rerank, "doc_types": tuple(s.coverage_doc_types) or None}
    configs = [
        ("dense (bge-base)", single(mode="dense"), "single"),
        ("bm25", single(mode="bm25"), "single"),
        ("rrf 0.5/0.5", single(mode="hybrid", dense_weight=0.5, bm25_weight=0.5), "single"),
        ("rrf dense 0.7/0.3", single(mode="hybrid", dense_weight=0.7, bm25_weight=0.3), "single"),
        ("rrf bm25 0.3/0.7", single(mode="hybrid", dense_weight=0.3, bm25_weight=0.7), "single"),
        ("multi-query rrf 0.3/0.7, all doc types", multi(**{**production_opts, "doc_types": None}), "multi"),
        ("production: multi-query rrf 0.3/0.7, contract docs", multi(**production_opts), "multi"),
    ]
    rows, rerank_rows = [], []
    for name, fn, kind in configs:
        metrics = evaluate(fn, cases, qrels=qrels)
        rows.append({"configuration": name, "queries": kind, **metrics})
        print(f"{name:42} R@6={metrics['recall_at_6']} MRR={metrics['mrr']} nDCG={metrics['ndcg_at_6']} "
              f"P@6(qrels)={metrics['precision_at_6_qrels']} {metrics['latency_ms']} ms")
    if not args.no_rerank:
        base = next(r for r in rows if r["configuration"] == "rrf bm25 0.3/0.7")
        rerank_rows.append({"reranker": "none (rrf bm25 0.3/0.7)", **{k: v for k, v in base.items()
                                                                       if k not in ("configuration", "queries")}})
        for label, model in RERANKERS.items():
            try:
                retriever.reranker_model, retriever._reranker = model, None
                _ = retriever.reranker
            except Exception as exc:
                print(f"skip reranker {model}: {type(exc).__name__}")
                continue
            metrics = evaluate(single(mode="hybrid", dense_weight=0.3, bm25_weight=0.7, rerank=True), cases,
                               qrels=qrels)
            rows.append({"configuration": f"rrf bm25 0.3/0.7 + rerank {label}", "queries": "single", **metrics})
            rerank_rows.append({"reranker": label, **metrics})
            print(f"rerank {label:34} R@6={metrics['recall_at_6']} MRR={metrics['mrr']} "
                  f"nDCG={metrics['ndcg_at_6']} {metrics['latency_ms']} ms")

    production = next(r for r in rows if r["configuration"].startswith("production"))
    report = {
        "production": production,
        "production_config": {**production_opts, "embedding_model": s.embedding_model,
                              "top_k": s.evidence_max_chunks, "per_query_k": s.retrieval_top_k,
                              "chunking": s.chunking_version},
        "configurations": rows,
        "gate": {"metric": "recall_at_6", "threshold": RECALL_GATE, "passed": production["recall_at_6"] >= RECALL_GATE},
        "note": ("Queries are claim descriptions with production filters. Recall/MRR/nDCG use automatic "
                 "excerpt-match ground truth; Precision@6 (qrels) uses data/evaluation/retrieval_qrels.json "
                 "(silver LLM-assisted labels unless marked human)."),
    }
    (EVAL / "retrieval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if rerank_rows:
        best = max(rerank_rows, key=lambda r: (r["mrr"] or 0, -(r["latency_ms"] or 0)))
        (EVAL / "reranker_benchmark.json").write_text(json.dumps({
            "results": rerank_rows, "winner": best["reranker"],
            "note": ("Cross-encoders rerank the top-20 fused candidates of a single description query. "
                     f"Production keeps rerank={s.retriever_rerank}: the multi-query fusion already reaches "
                     f"R@6={production['recall_at_6']} and reranking adds CPU latency per query."),
        }, indent=2), encoding="utf-8")
    print(f"production R@6={production['recall_at_6']} gate {RECALL_GATE}: "
          f"{'PASS' if report['gate']['passed'] else 'FAIL'}")
    return 0 if report["gate"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
