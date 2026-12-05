"""Run one claim through the REAL graph and print every step.

    python scripts/run_claim.py demo-001            (a labelled / sample claim by ID)
    python scripts/run_claim.py --json my_claim.json
    python scripts/run_claim.py demo-001 --fault ungrounded_first_draft   (scenario H demo)

No human-in-the-loop pause here (batch mode); the review route is reported.
"""

import argparse
import json
import os
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from app.graph.graph import build_adjudication_graph, run_config  # noqa: E402
from app.schemas.claim import ClaimSubmission  # noqa: E402
from app.schemas.state import ClaimState  # noqa: E402

CLAIM_FIELDS = set(ClaimSubmission.model_fields)


def load_claim(args) -> dict:
    if args.json:
        return json.loads(Path(args.json).read_text(encoding="utf-8"))
    for path in (ROOT / "data" / "evaluation" / "labeled_claims.json", ROOT / "data" / "demo" / "claims" / "sample_claims.json"):
        if path.exists():
            for claim in json.loads(path.read_text(encoding="utf-8")):
                if claim["claim_id"] == args.claim_id:
                    return claim
    raise SystemExit(f"claim {args.claim_id} not found")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("claim_id", nargs="?")
    ap.add_argument("--json")
    ap.add_argument("--fault", default=None, help="test-only fault injection, e.g. ungrounded_first_draft")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    raw = load_claim(args)
    claim = ClaimSubmission(**{k: v for k, v in raw.items() if k in CLAIM_FIELDS})
    graph = build_adjudication_graph(checkpointer=False, fault_injection=args.fault)
    trace_id = f"cli-{uuid.uuid4().hex[:12]}"
    final = None
    for chunk in graph.stream(ClaimState(claim=claim, trace_id=trace_id), run_config(trace_id), stream_mode="updates"):
        for node, update in chunk.items():
            state = update if isinstance(update, ClaimState) else ClaimState.model_validate(update)
            final = state
            if not args.quiet:
                info = state.node_timeline[-1]["info"] if state.node_timeline else {}
                if node == "retrieve_local":
                    info = {**info, "chunks": [f"{c['document'][:40]} | {c['section'][:50]} | {c['score']}"
                                               for c in info.get("chunks", [])]}
                print(f"\n[{node}] {state.node_timeline[-1]['ms'] if state.node_timeline else ''} ms")
                print(json.dumps(info, indent=1, ensure_ascii=False, default=str)[:1500])
    d = final.decision
    print("\n" + "=" * 70)
    print(f"claim {claim.claim_id}: {d.recommendation.upper()} (confidence {d.confidence_label}); "
          f"expected: {raw.get('expected_route', 'n/a')}")
    print(f"summary: {d.summary}")
    for f in [*d.coverage_findings, *d.exclusions_or_conditions]:
        print(f"  - {f.issue}: {f.conclusion} {f.citation_ids}")
    for c in d.citations:
        print(f"  cite: {c.document} | {c.section[:60]} | p.{c.page} | \"{c.excerpt[:90]}\"")
    if final.grounding_report.get("unsupported"):
        print("grounding issues:\n  " + "\n  ".join(final.grounding_report["unsupported"][:8]))
    if final.escalation_reasons:
        print("escalation reasons:\n  " + "\n  ".join(final.escalation_reasons))
    b = final.budget
    print(f"llm_calls={b.llm_calls} tokens={b.prompt_tokens + b.completion_tokens} cost~${b.estimated_cost} "
          f"retries={final.retry_count} regenerations={final.regeneration_count} trace={trace_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
