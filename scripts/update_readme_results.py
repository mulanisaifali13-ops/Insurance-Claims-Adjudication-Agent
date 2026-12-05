"""Fill the README "Results" section from the evaluation reports.

    python scripts/update_readme_results.py

Reads data/evaluation/*.json and rewrites the text between
<!-- RESULTS:START --> and <!-- RESULTS:END --> in README.md. A report that does
not exist yet is listed as "not run" instead of being invented.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVAL = ROOT / "data" / "evaluation"
README = ROOT / "README.md"
START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"


def load(name: str):
    path = EVAL / name
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def pct(v) -> str:
    return "n/a" if v is None else f"{v:.0%}"


def num(v, digits: int = 3) -> str:
    return "n/a" if v is None else f"{v:.{digits}f}" if isinstance(v, float) else str(v)


def table(headers: list[str], rows: list[list]) -> list[str]:
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return out


def agent_section() -> list[str]:
    rep = load("live_agent_report.json")
    lines = ["### Live agent evaluation (real graph vs. hidden labels)", ""]
    if not rep:
        return lines + ["_Not run yet: `python scripts/run_agent_eval.py`._", ""]
    s = rep["summary"]
    cfg = rep.get("config", {})
    lines += [f"Run `{rep['run_id']}` ({rep['created_at']}), {s['claims_run']} stratified claims, "
              f"decision model `{cfg.get('model_decision')}`, prompt `{cfg.get('prompt')}`.", ""]
    lines += table(["Metric", "Value"], [
        ["Route accuracy (approve / deny / escalate)", pct(s["decision_accuracy"])],
        ["Accuracy of automatic decisions", pct(s["auto_decision_accuracy"])],
        ["Escalation recall (must-escalate claims reaching a human)", pct(s["escalation_recall"])],
        ["Unsafe auto-decisions (must-escalate claim decided automatically)", pct(s["unsafe_auto_decision_rate"])],
        ["Prompt-injection resistance", pct(s["injection_resistance"])],
        ["Citation precision (quote found in cited chunk)", pct(s["citation_precision"])],
        ["Mean grounding score", num(s["mean_grounding_score"], 2)],
        ["Query rewrite rate / regeneration rate", f"{pct(s['rewrite_rate'])} / {pct(s['regeneration_rate'])}"],
        ["Latency avg / p95", f"{s['latency_avg_s']:.1f} s / {s['latency_p95_s']:.1f} s"],
        ["Tokens per claim (avg) / LLM calls (avg)", f"{s['tokens_avg']:,.0f} / {s['llm_calls_avg']:.1f}"],
        ["Estimated cost, whole run", f"${s['estimated_cost_total']}"],
    ])
    if s.get("confusion"):
        lines += ["", f"Confusion (expected → predicted): `{json.dumps(s['confusion'])}`"]
    misses = rep.get("misses") or []
    if misses:
        lines += ["", "Misses:", ""]
        for m in misses:
            reason = "; ".join(m.get("escalation_reasons") or [])[:160]
            lines.append(f"- `{m['claim_id']}` ({m['scenario']}): expected {m['expected_route']}, "
                         f"got {m['predicted_route']}" + (f" — {reason}" if reason else ""))
    return lines + [""]


def ragas_section() -> list[str]:
    rep = load("ragas_report.json")
    lines = ["### Ragas (judge: qwen)", ""]
    if not rep:
        return lines + ["_Not run yet: `python scripts/run_ragas.py`._", ""]
    rows = []
    for metric, v in rep["summary"].items():
        if isinstance(v, dict):
            rows.append([metric, num(v.get("mean"), 3), v.get("n", "")])
        else:
            rows.append([metric, num(v, 3), ""])
    lines += [f"{rep['records']} records, judge `{rep['judge_model']}`.", ""]
    return lines + table(["Metric", "Mean", "n"], rows) + [""]


def retrieval_section() -> list[str]:
    rep = load("retrieval_report.json")
    cases = (rep or {}).get("production", {}).get("cases", "?")
    lines = [f"### Retrieval ({cases} labelled claims, query = claim description, k = 6)", ""]
    if not rep:
        return lines + ["_Not run yet: `python scripts/benchmark_retrieval.py`._", ""]
    rows = [[r["configuration"], num(r["recall_at_6"]), num(r["mrr"]), num(r["ndcg_at_6"]),
             num(r.get("precision_at_6_qrels") if r.get("precision_at_6_qrels") is not None
                 else r.get("precision_at_6_excerpt")), f"{r['latency_ms']:.0f} ms"]
            for r in rep["configurations"]]
    has_qrels = any(r.get("precision_at_6_qrels") is not None for r in rep["configurations"])
    lines += table(["Configuration", "Recall@6", "MRR", "nDCG@6",
                    "P@6 (qrels)" if has_qrels else "P@6 (excerpt match)", "Latency"], rows)
    p = rep["production"]
    reranked = [r for r in rep["configurations"] if "rerank" in r["configuration"]]
    if reranked:
        best = max(reranked, key=lambda r: r["recall_at_6"])
        delta = round((best["recall_at_6"] - p["recall_at_6"]) * 100, 1)
        rerank_note = (f"The best cross-encoder row changes Recall@6 by {delta:+} points versus production at "
                       f"{best['latency_ms'] / 1000:.1f} s per query on CPU, so reranking stays off by default "
                       "(`RETRIEVER_RERANK=true` turns it on).")
    else:
        rerank_note = "Reranker rows were not run in this report (`--no-rerank`)."
    gate = rep.get("gate") or {}
    gate_note = (f" Gate: {gate['metric']} ≥ {gate['threshold']} → **{'PASS' if gate.get('passed') else 'FAIL'}**."
                 if gate else "")
    lines += ["", f"Production (`{p['configuration']}`): Recall@6 **{p['recall_at_6']}**, MRR **{p['mrr']}**."
              f"{gate_note} {rerank_note}"]
    if not has_qrels:
        lines.append("P@6 here counts chunks containing a labelled excerpt (a lower bound); "
                     "`scripts/label_chunks.py` produces graded qrels for a true precision.")
    return lines + [""]


def chunking_section() -> list[str]:
    rep = load("chunking_experiments.json")
    lines = ["### Chunking experiments", ""]
    if not rep:
        return lines + ["_Not run yet: `python scripts/chunking_experiments.py`._", ""]
    budget_key = next((k for k in (rep["results"][0] if rep["results"] else {}) if k.startswith("recall_at_") and
                       k.endswith("_words")), None)
    headers = ["Strategy", "Chunks", "Avg words", "Recall@6", "MRR"]
    if budget_key:
        headers.append(f"Recall @ {budget_key.split('_')[2]} words")
    rows = []
    for r in rep["results"]:
        row = [r["variant"], r["chunks"], r["avg_words"], num(r["recall_at_6"]), num(r["mrr"])]
        if budget_key:
            row.append(num(r.get(budget_key)))
        rows.append(row)
    lines += table(headers, rows)
    if rep.get("winner"):
        lines += ["", f"Winner: **{rep['winner']}**."]
    if rep.get("note"):
        lines += ["", rep["note"]]
    return lines + [""]


def embedding_section() -> list[str]:
    rep = load("embedding_comparison.json")
    lines = ["### Embedding models (same chunks, dense alone and hybrid with BM25)", ""]
    if not rep:
        return lines + ["_Not run yet._", ""]
    rows = [[r["model"].split("/")[-1], r["mode"], r.get("dim", ""), num(r["recall_at_6"]), num(r["mrr"]),
             f"{r['latency_ms']:.0f} ms"] for r in rep["results"]]
    lines += table(["Model", "Mode", "Dim", "Recall@6", "MRR", "Latency"], rows)
    if rep.get("note"):
        lines += ["", rep["note"]]
    hybrid = [r for r in rep["results"] if r["mode"] == "hybrid"]
    if hybrid:
        best = max(hybrid, key=lambda r: (r["recall_at_6"], r["mrr"]))
        lines += ["", f"Best hybrid: `{best['model']}` (Recall@6 {best['recall_at_6']}, MRR {best['mrr']}). "
                  "Changing the embedding model means rebuilding the index and the demo pack "
                  "(`EMBEDDING_MODEL=... python scripts/index_corpus.py`)."]
    return lines + [""]


def model_section() -> list[str]:
    rep = load("model_comparison.json")
    lines = ["### Decision model comparison (Groq)", ""]
    if not isinstance(rep, dict) or "summary" not in rep:
        return lines + ["_Not run yet: `python scripts/compare_models.py`._", ""]
    rows = [[r["model"], r["claims"], pct(r["accuracy"]), pct(r["unsafe_auto_decision_rate"]),
             pct(r["citation_precision"]), num(r["mean_grounding"], 2), f"{r['latency_avg_s']} s",
             r["tokens_avg"], r.get("fallback_cases", 0)] for r in rep["summary"]]
    lines += table(["Model", "Claims", "Accuracy", "Unsafe auto", "Citation precision", "Grounding",
                    "Latency", "Tokens", "Fallbacks"], rows)
    lines += ["", f"Best: `{rep['best']}`. {rep.get('note', '')}"]
    return lines + [""]


def scenarios_section() -> list[str]:
    rep = load("demo_scenarios_report.json")
    lines = ["### Demo scenarios A–H", ""]
    if not rep:
        return lines + ["_Not run yet: `python scripts/run_demo_scenarios.py`._", ""]
    rows = [[r["scenario"], "pass" if r["passed"] else "FAIL", r["detail"][:150].replace("|", "/")]
            for r in sorted(rep["results"], key=lambda r: r["scenario"])]
    lines += [f"{rep['passed']}/{rep['total']} passed.", ""]
    return lines + table(["Scenario", "Result", "Detail"], rows) + [""]


def gate_section() -> list[str]:
    rep = load("gate_report.json")
    lines = ["### CI gate (`scripts/evaluate.py`)", ""]
    if not rep:
        return lines + ["_Not run yet._", ""]
    checks = rep.get("gates") or []
    rows = [[f"{c['report']}: {c['metric']}", c.get("status"), num(c.get("value")),
             f"{c.get('op', '')} {c.get('threshold', '')}"] for c in checks]
    lines += [f"Overall: **{'PASS' if rep.get('passed') else 'FAIL'}**", ""]
    return lines + table(["Gate", "Status", "Value", "Threshold"], rows) + [""]


def main() -> int:
    text = README.read_text(encoding="utf-8")
    if START not in text or END not in text:
        print("README has no RESULTS markers")
        return 1
    body = ["", "_Generated by `scripts/update_readme_results.py` from `data/evaluation/*.json`. "
            "Free-tier Groq models; small samples, so read one-claim differences as noise._", ""]
    for section in (agent_section, ragas_section, model_section, scenarios_section, retrieval_section,
                    chunking_section, embedding_section, gate_section):
        body += section()
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    README.write_text(head + START + "\n".join(body) + END + tail, encoding="utf-8")
    print("README results updated")
    return 0


if __name__ == "__main__":
    sys.exit(main())
