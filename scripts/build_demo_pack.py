"""Build the bundled demo pack in data/demo/:

  data/demo/index/      prebuilt Chroma + BM25 index, chunks.jsonl, documents.json
  data/demo/claims/sample_claims.json   sample claims WITHOUT expected answers
  data/demo/claims/*.txt                the same claims as plain text

Expected outcomes stay in data/evaluation/labeled_claims.json (Evaluation page only).

    python scripts/build_demo_pack.py
"""

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.demo import DEMO_FILES  # noqa: E402
from app.schemas.claim import ClaimSubmission  # noqa: E402

LABELED = ROOT / "data" / "evaluation" / "labeled_claims.json"
DEMO = ROOT / "data" / "demo"
CLAIM_FIELDS = set(ClaimSubmission.model_fields)


def main() -> int:
    index = DEMO / "index"
    index.mkdir(parents=True, exist_ok=True)
    for src_rel in DEMO_FILES:
        src, dst = ROOT / "data" / src_rel, index / src_rel
        if not src.exists():
            print(f"missing {src_rel}: run scripts/ingest_data.py and scripts/index_corpus.py first")
            return 1
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)

    labeled = json.loads(LABELED.read_text(encoding="utf-8"))
    samples = [c for c in labeled if c.get("demo")]
    claims_dir = DEMO / "claims"
    claims_dir.mkdir(parents=True, exist_ok=True)
    public = []
    for claim in samples:
        row = {k: v for k, v in claim.items() if k in CLAIM_FIELDS}
        row["scenario"] = claim.get("scenario", "")  # scenario tag, never the expected answer
        public.append(row)
        lines = [f"{k}: {v}" for k, v in row.items() if k != "supporting_documents"]
        for doc in row.get("supporting_documents", []):
            lines.append(f"document {doc['name']}: {doc['text']}")
        (claims_dir / f"{row['claim_id']}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (claims_dir / "sample_claims.json").write_text(json.dumps(public, indent=2), encoding="utf-8")
    # claims.json: every authored claim, facts only (the labels live in data/evaluation/)
    facts_only = [{k: v for k, v in c.items() if k in CLAIM_FIELDS} for c in labeled]
    (claims_dir / "claims.json").write_text(json.dumps(facts_only, indent=1), encoding="utf-8")
    size = sum(p.stat().st_size for p in index.rglob("*") if p.is_file()) / 1e6
    print(f"Demo pack: {len(public)} sample claims, index {size:.1f} MB in {DEMO.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
