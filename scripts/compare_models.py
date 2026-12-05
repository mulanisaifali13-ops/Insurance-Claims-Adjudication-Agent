"""Compare Groq models in the decision (coverage analyzer) role on the REAL graph.

    python scripts/compare_models.py                  (3 models x 8 claims, ~30 min on free tier)
    python scripts/compare_models.py --claims 4 --models openai/gpt-oss-120b,openai/gpt-oss-20b

Only MODEL_DECISION changes between runs; retrieval, graders, prompts and the
claim set stay fixed. Fallback use is recorded per claim, because a rate-limited
call that falls back to another model is not a result of the model under test.

Writes data/evaluation/model_comparison.json ({summary: [...], per_claim: [...], note}).
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from app.config import get_settings  # noqa: E402
from app.evaluation.agent_eval import run_one, summarize  # noqa: E402
from app.graph.graph import build_adjudication_graph  # noqa: E402

EVAL = ROOT / "data" / "evaluation"
DEFAULT_MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b"]
# Balanced: approve / deny / escalate, incl. an exclusion-on-the-edge and an injection case.
DEFAULT_IDS = ["demo-002", "demo-065", "demo-009", "demo-015", "demo-010", "demo-011", "demo-049", "demo-022"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS))
    ap.add_argument("--claims", type=int, default=len(DEFAULT_IDS))
    ap.add_argument("--delay", type=float, default=25.0)
    args = ap.parse_args()
    settings = get_settings()
    if not settings.groq_api_key:
        print("GROQ_API_KEY is not set.")
        return 2
    labeled = {c["claim_id"]: c for c in json.loads((EVAL / "labeled_claims.json").read_text(encoding="utf-8"))}
    claims = [labeled[i] for i in DEFAULT_IDS[: args.claims] if i in labeled]
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    original = settings.model_decision
    per_claim, summary = [], []
    try:
        for model in models:
            settings.model_decision = model
            graph = build_adjudication_graph(checkpointer=False)
            records = []
            for index, claim in enumerate(claims, 1):
                try:
                    rec = run_one(graph, claim)
                except Exception as exc:
                    rec = {"claim_id": claim["claim_id"], "expected_route": claim["expected_route"],
                           "predicted_route": "error", "error": f"{type(exc).__name__}: {exc}"[:300], "retry_count": 0}
                rec["model_under_test"] = model
                rec["fallback_used"] = rec.get("generator_model") not in (None, model)
                records.append(rec)
                print(f"{model:24} {rec['claim_id']:9} expected={rec['expected_route']:8} "
                      f"got={rec['predicted_route']:8} decided_by={rec.get('generator_model')} "
                      f"{rec.get('latency_s')}s", flush=True)
                if index < len(claims):
                    time.sleep(args.delay)
            s = summarize(records)
            summary.append({
                "model": model, "claims": len(records), "accuracy": s["decision_accuracy"],
                "unsafe_auto_decision_rate": s["unsafe_auto_decision_rate"],
                "escalation_recall": s["escalation_recall"], "citation_precision": s["citation_precision"],
                "mean_grounding": s["mean_grounding_score"], "regeneration_rate": s["regeneration_rate"],
                "latency_avg_s": s["latency_avg_s"], "tokens_avg": s["tokens_avg"],
                "cost_total_usd": s["estimated_cost_total"],
                "fallback_cases": sum(1 for r in records if r.get("fallback_used")),
                "errors": s["errors"],
            })
            per_claim += [{k: r.get(k) for k in ("model_under_test", "claim_id", "scenario", "expected_route",
                                                  "predicted_route", "draft_route", "generator_model",
                                                  "grounding_score", "latency_s", "tokens", "estimated_cost",
                                                  "error")} for r in records]
            time.sleep(args.delay)
    finally:
        settings.model_decision = original
    best = max(summary, key=lambda r: ((r["accuracy"] or 0), -(r["unsafe_auto_decision_rate"] or 0)))
    (EVAL / "model_comparison.json").write_text(json.dumps({
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "role": "decision (coverage analyzer)", "claim_ids": [c["claim_id"] for c in claims],
        "summary": summary, "per_claim": per_claim, "best": best["model"],
        "note": (f"{len(claims)} claims per model on the real graph; graders fixed "
                 f"({settings.model_grader} relevance, {settings.model_hallucination} grounding). "
                 "Small sample: treat differences of one claim as noise. Costs are estimates."),
    }, indent=2), encoding="utf-8")
    for row in summary:
        print(row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
