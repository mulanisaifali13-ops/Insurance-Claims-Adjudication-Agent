from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class RetrievalMetrics:
    recall_at_k: float
    precision_at_k: float
    mrr: float
    probes: int
    capped_precision_at_k: float = 0.0


def evaluate_retrieval(
    cases: Iterable[dict],
    retrieve,
    k: int = 6,
) -> RetrievalMetrics:
    cases = list(cases)
    recall_hits = 0
    precision_total = 0.0
    capped_precision_total = 0.0
    reciprocal_ranks = []

    for case in cases:
        results = retrieve(case["query"], top_k=k)
        excerpts = [e.lower() for e in case.get("excerpts", [case["excerpt"]])]
        source_ids = set(case.get("source_ids", [case["source_id"]])) if case.get("source_id") or case.get("source_ids") else None

        def _is_relevant(result) -> bool:
            if source_ids is not None and result.source_id not in source_ids:
                return False
            haystack = f"{result.section}\n{result.text}".lower()
            return any(ex in haystack for ex in excerpts)

        relevant_ranks = [
            rank
            for rank, result in enumerate(results, start=1)
            if _is_relevant(result)
        ]
        if relevant_ranks:
            recall_hits += 1
            reciprocal_ranks.append(1.0 / relevant_ranks[0])
            relevant_count = sum(_is_relevant(result) for result in results)
            precision_total += relevant_count / len(results)
            denom = min(len(results), case["total_relevant"]) if case.get("total_relevant") else len(results)
            capped_precision_total += relevant_count / denom
        else:
            reciprocal_ranks.append(0.0)

    count = len(cases)
    if count == 0:
        return RetrievalMetrics(0.0, 0.0, 0.0, 0, 0.0)
    return RetrievalMetrics(
        recall_at_k=recall_hits / count,
        precision_at_k=precision_total / count,
        mrr=sum(reciprocal_ranks) / count,
        probes=count,
        capped_precision_at_k=capped_precision_total / count,
    )
