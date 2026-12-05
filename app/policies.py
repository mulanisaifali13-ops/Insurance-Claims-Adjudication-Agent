"""Policy registry used by the doc_classifier node: which policy form (and which
edition) applies to a claim, and which endorsements belong to it.

Built from data/processed/documents.json (written by scripts/ingest_data.py)
plus data/uploads/documents.json (user-uploaded policies).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from app.config import get_settings


@dataclass
class PolicyRecord:
    policy_id: str
    source_id: str
    title: str
    state: str
    edition: str
    effective_from: int
    effective_to: int
    url: str = ""
    uploaded: bool = False
    endorsements: list[dict] = field(default_factory=list)

    def in_force(self, loss_date: date) -> bool:
        value = int(loss_date.strftime("%Y%m%d"))
        return self.effective_from <= value <= self.effective_to

    def as_context(self) -> dict:
        return {
            "policy_id": self.policy_id,
            "source_id": self.source_id,
            "title": self.title,
            "state": self.state,
            "edition": self.edition,
            "effective_from": self.effective_from,
            "effective_to": self.effective_to,
            "uploaded": self.uploaded,
            "endorsements": self.endorsements,
        }


def _load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def load_policy_registry() -> dict[str, list[PolicyRecord]]:
    settings = get_settings()
    docs = _load(settings.data_dir / "processed" / "documents.json")
    docs += [{**d, "uploaded": True} for d in _load(settings.uploads_dir / "documents.json")]
    registry: dict[str, list[PolicyRecord]] = {}
    for doc in docs:
        if doc.get("doc_type") != "policy" or not doc.get("policy_id"):
            continue
        record = PolicyRecord(
            policy_id=doc["policy_id"].upper(),
            source_id=doc["source_id"],
            title=doc["title"],
            state=doc.get("state", ""),
            edition=str(doc.get("edition", "")),
            effective_from=int(doc.get("effective_from") or 0),
            effective_to=int(doc.get("effective_to") or 99991231),
            url=doc.get("url", ""),
            uploaded=bool(doc.get("uploaded")),
        )
        record.endorsements = [
            {"source_id": d["source_id"], "title": d["title"], "form_id": d.get("form_id", "")}
            for d in docs
            if d.get("doc_type") == "endorsement" and d.get("parent_source_id") == doc["parent_source_id"]
        ]
        registry.setdefault(record.policy_id, []).append(record)
    return registry


def select_policy(policy_id: str, state: str, loss_date: date) -> tuple[PolicyRecord | None, str | None]:
    """Return (policy, None) or (None/policy, problem). The edition is chosen by loss date."""
    versions = load_policy_registry().get(policy_id.upper(), [])
    if not versions:
        known = ", ".join(sorted(load_policy_registry())) or "none"
        return None, f"Policy {policy_id} is not in the indexed corpus (known policies: {known})."
    in_force = [p for p in versions if p.in_force(loss_date)]
    if not in_force:
        windows = "; ".join(f"{p.edition or p.source_id}: {p.effective_from}-{p.effective_to}" for p in versions)
        return versions[0], (f"No edition of policy {policy_id} was in force on {loss_date.isoformat()} "
                             f"(indexed editions: {windows}).")
    policy = max(in_force, key=lambda p: p.effective_from)  # latest edition in force
    if policy.state and policy.state != state:
        return policy, (f"Policy {policy_id} is a {policy.state} form but the claim is filed in {state}; "
                        "no matching state policy form is indexed.")
    return policy, None
