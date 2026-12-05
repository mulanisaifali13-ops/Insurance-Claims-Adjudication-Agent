"""Relevance labels (qrels) for retrieval Precision@k.

    python scripts/label_chunks.py --human             label in the terminal (y / n / s=skip / q=quit)
    python scripts/label_chunks.py --auto --limit 20   LLM-assisted SILVER labels (grader model)
    python scripts/label_chunks.py --stats

Pooling: for every benchmark claim the top-6 chunks of three retrievers (dense,
BM25, production multi-query) are pooled, so every configuration in the
benchmark is judged on the same chunks. Labels are saved after every claim in
data/evaluation/retrieval_qrels.json:

    {"meta": {...}, "judgments": {"demo-001": {"chunk_id": {"relevant": 1, "source": "human"}}}}

A human label always overrides a silver one; silver labels are never presented
as human-verified (the benchmark reports the share of each).
"""

import argparse
import json
import os
import sys
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from app.config import get_settings  # noqa: E402
from app.evaluation.retrieval_eval import K, build_cases  # noqa: E402

EVAL = ROOT / "data" / "evaluation"
QRELS = EVAL / "retrieval_qrels.json"


def load() -> dict:
    if QRELS.exists():
        return json.loads(QRELS.read_text(encoding="utf-8"))
    return {"meta": {"created": date.today().isoformat(),
                     "pooling": "top-6 of dense, bm25 and production multi-query",
                     "relevant_means": "the chunk helps decide this claim (grant, definition, exclusion, "
                                       "condition, limit or claim-handling rule)"},
            "judgments": {}}


def save(data: dict) -> None:
    counts = {"human": 0, "silver-llm": 0}
    for judged in data["judgments"].values():
        for v in judged.values():
            counts[v["source"]] = counts.get(v["source"], 0) + 1
    data["meta"]["label_counts"] = counts
    data["meta"]["updated"] = date.today().isoformat()
    QRELS.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def pool(retriever, case) -> list:
    s = get_settings()
    seen, out = set(), []
    runs = [
        retriever.retrieve(case.query, top_k=K, mode="dense", **case.filter_kwargs),
        retriever.retrieve(case.query, top_k=K, mode="bm25", **case.filter_kwargs),
        retriever.retrieve_many(case.queries, top_k=K, per_query_k=s.retrieval_top_k, mode="hybrid",
                                dense_weight=s.dense_weight, bm25_weight=s.bm25_weight, **case.filter_kwargs),
    ]
    for run in runs:
        for doc in run:
            if doc.chunk_id not in seen:
                seen.add(doc.chunk_id)
                out.append(doc)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--human", action="store_true")
    mode.add_argument("--auto", action="store_true")
    mode.add_argument("--stats", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--delay", type=float, default=8.0)
    args = ap.parse_args()
    data = load()
    if args.stats:
        save(data)
        print(json.dumps(data["meta"], indent=2))
        print(f"claims judged: {len(data['judgments'])}")
        return 0

    from app.retrieval.hybrid import get_retriever

    chunks = [json.loads(line) for line in (ROOT / "data" / "processed" / "chunks.jsonl").read_text(
        encoding="utf-8").splitlines() if line.strip()]
    claims = json.loads((EVAL / "labeled_claims.json").read_text(encoding="utf-8"))
    by_id = {c["claim_id"]: c for c in claims}
    cases = build_cases(claims, chunks)[: args.limit]
    retriever = get_retriever()
    llm = None
    if args.auto:
        from app.llm.client import make_llm_client
        llm = make_llm_client()
        if llm is None:
            print("GROQ_API_KEY is not set.")
            return 2

    for n, case in enumerate(cases, 1):
        judged = data["judgments"].setdefault(case.claim_id, {})
        docs = [d for d in pool(retriever, case)
                if d.chunk_id not in judged or (args.human and judged[d.chunk_id]["source"] != "human")]
        if not docs:
            continue
        claim = by_id[case.claim_id]
        print(f"\n[{n}/{len(cases)}] {case.claim_id} ({claim['claim_type']}, {claim['state']}): {claim['description']}")
        if args.human:
            for doc in docs:
                print(f"\n--- {doc.chunk_id} | {doc.document} | {doc.section}\n{doc.text[:900]}")
                answer = input("relevant? [y/n/s/q] ").strip().lower()
                if answer == "q":
                    save(data)
                    return 0
                if answer in ("y", "n"):
                    judged[doc.chunk_id] = {"relevant": int(answer == "y"), "source": "human"}
        else:
            from app.llm.outputs import RelevanceGrade
            from app.prompts import RELEVANCE_SYSTEM

            evidence = "\n\n".join(f"[chunk_id={d.chunk_id}] {d.document} | {d.section}\n"
                                   f"{' '.join(d.text.split()[:180])}" for d in docs)
            user = (f"<claim>\nclaim_type: {claim['claim_type']}\nstate: {claim['state']}\n"
                    f"description: {claim['description']}\n</claim>\n<evidence>\n{evidence}\n</evidence>\n"
                    "Grade every chunk_id.")
            try:
                grade, _ = llm.structured("grader", RelevanceGrade, RELEVANCE_SYSTEM, user)
            except Exception as exc:
                print(f"stopped: {str(exc)[:200]}")
                break
            for g in grade.grades:
                if g.chunk_id in {d.chunk_id for d in docs}:
                    judged[g.chunk_id] = {"relevant": int(g.relevant), "source": "silver-llm"}
            print(f"  silver: {sum(g.relevant for g in grade.grades)}/{len(grade.grades)} relevant")
            time.sleep(args.delay)
        save(data)
    save(data)
    print(json.dumps(data["meta"].get("label_counts"), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
