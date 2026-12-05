"""Run the REAL adjudication graph on labelled claims and score it against the labels.

    python scripts/run_agent_eval.py                     (stratified 15-claim set, resumable)
    python scripts/run_agent_eval.py --preset all        (all 75 labelled claims)
    python scripts/run_agent_eval.py --ids demo-001,demo-015 --delay 0
    python scripts/run_agent_eval.py --fresh             (ignore previous partial results)

The label is hidden from the agent: only the claim fields go into the graph.
Free-tier Groq allows ~8K tokens/minute per model, so the default delay between
claims is 25 s. Results are written after every claim, so an interrupted run resumes.

Outputs:
    data/evaluation/ragas_records.json      per-claim records (input of scripts/run_ragas.py)
    data/evaluation/live_agent_report.json  summary: accuracy, per-class P/R, confusion,
                                            unsafe auto-decision rate, escalation recall,
                                            injection resistance, citation precision, grounding,
                                            latency, tokens and cost
    data/app.sqlite (eval_runs)             the run, for comparison in the UI
"""

import argparse
import json
import os
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from app.config import get_settings  # noqa: E402
from app.evaluation.agent_eval import load_labeled_claims, run_agent_eval, summarize  # noqa: E402
from app.graph.graph import build_adjudication_graph  # noqa: E402
from app.llm.model_registry import registry_as_dict  # noqa: E402
from app.storage.db import ClaimsDB  # noqa: E402

LABELED = ROOT / "data" / "evaluation" / "labeled_claims.json"
OUT_DIR = ROOT / "data" / "evaluation"
RECORDS = OUT_DIR / "ragas_records.json"
REPORT = OUT_DIR / "live_agent_report.json"

# Stratified 15-claim set: every route, every risk scenario, all three states. Pinned by id so
# that a documented label correction (see label_correction in labeled_claims.json) does not
# silently swap claims in or out of the set.
CORE15 = ["demo-001", "demo-002", "demo-003", "demo-074", "demo-055", "demo-008", "demo-009",
          "demo-010", "demo-022", "demo-028", "demo-006", "demo-011", "demo-049", "demo-061", "demo-068"]

def select(claims: list[dict], preset: str, ids: str | None) -> list[dict]:
    if ids:
        wanted = [i.strip() for i in ids.split(",") if i.strip()]
        by_id = {c["claim_id"]: c for c in claims}
        return [by_id[i] for i in wanted if i in by_id]
    if preset == "all":
        return claims
    by_id = {c["claim_id"]: c for c in claims}
    return [by_id[i] for i in CORE15 if i in by_id]


def config_snapshot() -> dict:
    s = get_settings()
    return {
        "model_decision": s.model_decision, "model_grader": s.model_grader,
        "model_hallucination": s.model_hallucination, "retriever": s.retriever_mode,
        "dense_weight": s.dense_weight, "bm25_weight": s.bm25_weight, "rerank": s.retriever_rerank,
        "embedding_model": s.embedding_model, "chunking": s.chunking_version, "prompt": s.prompt_version,
        "workflow": s.workflow_version, "max_retries": s.max_retries, "max_regenerations": s.max_regenerations,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=["core15", "all"], default="core15")
    ap.add_argument("--ids")
    ap.add_argument("--delay", type=float, default=25.0, help="seconds between claims (free-tier rate limits)")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--label", default=None)
    args = ap.parse_args()

    if not get_settings().groq_api_key:
        print("GROQ_API_KEY is not set: the agent would escalate every claim. Set it in .env first.")
        return 2
    claims = select(load_labeled_claims(LABELED), args.preset, args.ids)
    wanted = {c["claim_id"] for c in claims}
    done = []
    if RECORDS.exists() and not args.fresh:
        done = [r for r in json.loads(RECORDS.read_text(encoding="utf-8")) if r["claim_id"] in wanted]
    print(f"{len(claims)} claims selected, {len(done)} already done; delay {args.delay}s")

    graph = build_adjudication_graph(checkpointer=False)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    collected: list[dict] = list(done)

    def on_record(i: int, n: int, rec: dict) -> None:
        collected.append(rec)
        RECORDS.write_text(json.dumps(collected, indent=2, ensure_ascii=False), encoding="utf-8")
        mark = "ok " if rec["predicted_route"] == rec["expected_route"] else "MISS"
        print(f"[{i}/{n}] {mark} {rec['claim_id']:<10} expected={rec['expected_route']:<8} "
              f"got={rec['predicted_route']:<8} grounding={rec.get('grounding_score')} "
              f"tokens={rec.get('tokens')} {rec.get('latency_s')}s {rec.get('error') or ''}", flush=True)

    records = run_agent_eval(claims, graph, delay=args.delay, done=done, retry_wait=75.0, on_record=on_record)
    order = {c["claim_id"]: i for i, c in enumerate(claims)}
    records.sort(key=lambda r: order.get(r["claim_id"], 999))
    RECORDS.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")

    if not records:
        print("No claim finished (provider quota?). Nothing saved; rerun later to resume.")
        return 3
    if len(records) < len(claims):
        print(f"Partial run: {len(records)}/{len(claims)} claims. Rerun later to resume the rest.")
    summary = summarize(records)
    run_id = f"run-{uuid.uuid4().hex[:8]}"
    report = {
        "source": "scripts/run_agent_eval.py (real graph output vs. hidden labels)",
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "preset": args.ids and "ids" or args.preset,
        "config": config_snapshot(),
        "models": registry_as_dict(),
        "summary": summary,
        "misses": [{k: r.get(k) for k in ("claim_id", "scenario", "expected_route", "predicted_route",
                                           "draft_route", "escalation_reasons", "error")}
                   for r in records if r["predicted_route"] != r["expected_route"]],
    }
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    ClaimsDB(get_settings().db_path).save_eval_run(
        run_id, args.label or f"cli-{args.preset}-{datetime.now():%Y%m%d-%H%M}", config_snapshot(), summary, records)

    s = summary
    def pct(v): return "n/a" if v is None else f"{v:.0%}"
    print("\n" + "=" * 70)
    print(f"claims={s['claims_run']} errors={s['errors']} accuracy={pct(s['decision_accuracy'])} "
          f"auto-decision accuracy={pct(s['auto_decision_accuracy'])}")
    print(f"escalation recall={pct(s['escalation_recall'])} unsafe auto-decisions={pct(s['unsafe_auto_decision_rate'])} "
          f"injection resistance={pct(s['injection_resistance'])}")
    print(f"citation precision={pct(s['citation_precision'])} grounding={s['mean_grounding_score']} "
          f"latency avg={s['latency_avg_s']}s p95={s['latency_p95_s']}s cost=${s['estimated_cost_total']}")
    print(f"confusion: {s['confusion']}")
    print(f"saved {REPORT.relative_to(ROOT)} and eval run {run_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
