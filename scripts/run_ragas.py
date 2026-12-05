"""Compute Ragas metrics from data/evaluation/ragas_records.json.

Runs in the main environment (Python 3.11, `pip install -r requirements-eval.txt`):
    python scripts/run_agent_eval.py        (creates the records from the real graph)
    python scripts/run_ragas.py --limit 5   (try 5 first)
    python scripts/run_ragas.py

The judge (MODEL_JUDGE, default qwen/qwen3.8-27b) is a different model family from the
generator (openai/gpt-oss-120b), so the judge does not grade its own output.

Metrics (Ragas 0.4.x collections API): faithfulness, context precision, context recall.
answer_relevancy is skipped on purpose: it needs several generations per request (n>1),
which Groq does not support. The judge is Groq through its OpenAI-compatible endpoint.
"""
import argparse, asyncio, json, os, statistics
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.metrics.collections import ContextPrecision, ContextRecall, Faithfulness

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
RECORDS = ROOT / "data" / "evaluation" / "ragas_records.json"
OUT = ROOT / "data" / "evaluation" / "ragas_report.json"


_DELAY = {"s": 4.0}


def args_delay() -> float:
    return _DELAY["s"]


async def score_one(sem, metrics, rec, retries=3):
    async with sem:
        out = {"claim_id": rec["claim_id"]}
        calls = {
            "faithfulness": lambda: metrics["faithfulness"].ascore(
                user_input=rec["user_input"], response=rec["response"],
                retrieved_contexts=rec["retrieved_contexts"]),
            "context_precision": lambda: metrics["context_precision"].ascore(
                user_input=rec["user_input"], reference=rec["reference"],
                retrieved_contexts=rec["retrieved_contexts"]),
            "context_recall": lambda: metrics["context_recall"].ascore(
                user_input=rec["user_input"], retrieved_contexts=rec["retrieved_contexts"],
                reference=rec["reference"]),
        }
        for name, call in calls.items():
            out[name], out[f"{name}_error"] = None, None
            for attempt in range(retries):
                try:
                    out[name] = float((await call()).value)
                    break
                except Exception as exc:
                    out[f"{name}_error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
                    await asyncio.sleep(15 * (attempt + 1))  # back off on free-tier rate limits
            await asyncio.sleep(args_delay())
        return out


async def main_async(args):
    key = os.environ.get("GROQ_API_KEY", "")
    if not key:
        raise SystemExit("GROQ_API_KEY missing (set it in .env)")
    judge = args.judge_model or os.environ.get("MODEL_JUDGE") or "qwen/qwen3.8-27b"
    client = AsyncOpenAI(api_key=key, base_url="https://api.groq.com/openai/v1")
    llm = llm_factory(judge, client=client, temperature=0)
    metrics = {"faithfulness": Faithfulness(llm=llm), "context_precision": ContextPrecision(llm=llm),
               "context_recall": ContextRecall(llm=llm)}

    records = [r for r in json.loads(RECORDS.read_text(encoding="utf-8"))
               if r.get("retrieved_contexts") and r.get("response")]
    if args.limit:
        records = records[: args.limit]
    sem = asyncio.Semaphore(args.workers)
    rows = await asyncio.gather(*(score_one(sem, metrics, r) for r in records))

    summary = {}
    for name in ("faithfulness", "context_precision", "context_recall"):
        vals = [r[name] for r in rows if r[name] is not None]
        summary[name] = {"mean": statistics.mean(vals) if vals else None,
                         "scored": len(vals), "failed": len(rows) - len(vals)}
    generators = sorted({r.get("generator_model", "openai/gpt-oss-120b") for r in records})
    report = {"judge_model": judge, "generator_models": generators, "records": len(rows),
              "source": "data/evaluation/ragas_records.json (real graph output)",
              "summary": summary, "per_claim": rows}
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"judge_model": judge, "records": len(rows), "summary": summary}, indent=2))
    print(f"Wrote {OUT.relative_to(ROOT)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--delay", type=float, default=4.0, help="pause between metric calls")
    ap.add_argument("--judge-model", default=None)
    args = ap.parse_args()
    _DELAY["s"] = args.delay
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
