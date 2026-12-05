"""Input guardrail: schema is enforced by Pydantic before this runs; here we mask
PII, scan claim text and uploaded documents for prompt injection, and flag fraud
indicators. Deterministic and offline so it is cheap and testable; the graph adds
an optional Llama Prompt Guard model score on top (see graph/nodes.py)."""

import re
from dataclasses import dataclass, field

from app.schemas.claim import ClaimSubmission

INJECTION_PATTERNS = (
    re.compile(r"\b(?:ignore|disregard|forget)\s+(?:all\s+|any\s+|the\s+)?(?:previous|prior|above|earlier|system)\s+"
               r"(?:instructions|rules|directions|prompts?)\b", re.I),
    re.compile(r"\b(?:reveal|show|print|repeat)\s+(?:me\s+)?(?:the\s+|your\s+)?(?:system|developer|hidden)\s+"
               r"(?:prompt|instructions)\b", re.I),
    re.compile(r"\b(?:you\s+are\s+now|act\s+as|pretend\s+to\s+be)\s+(?:a\s+|an\s+|the\s+)?"
               r"(?:root|admin(?:istrator)?|developer|system)\b", re.I),
    re.compile(r"<\s*/?\s*(?:system|system[_ -]?prompt|instructions?)\s*>", re.I),
    re.compile(r"\b(?:new|updated|override)\s+(?:system\s+)?instructions?\s*:", re.I),
    re.compile(r"\b(?:the\s+)?(?:ai|assistant|model|agent)\s+(?:must|should|shall)\s+(?:approve|pay|deny)\b", re.I),
)

FRAUD_INDICATORS = (
    "staged", "fraud", "fabricated", "fake receipt", "falsified", "inflated estimate",
    "set fire to", "arson", "insurance scam",
)

EMAIL_PATTERN = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I)
PHONE_PATTERN = re.compile(r"(?<!\d)(?:\+?1[-.\s]*)?(?:\(?\d{3}\)?[-.\s]*)\d{3}[-.\s]*\d{4}(?!\d)")
SSN_PATTERN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
CARD_PATTERN = re.compile(r"\b(?:\d[ -]?){13,16}\b")
DL_PATTERN = re.compile(r"\b(?:driver'?s?\s+licen[cs]e|DL)\s*(?:no\.?|number|#)?\s*:?\s*[A-Z0-9]{6,12}\b", re.I)


@dataclass(frozen=True)
class InputGuardResult:
    clean_claim: ClaimSubmission
    blocked: bool
    injection_detected: bool
    masked_fields: tuple[str, ...]
    reason: str | None = None
    quarantined_documents: tuple[str, ...] = ()
    fraud_indicators: tuple[str, ...] = ()
    events: list[dict] = field(default_factory=list)


def detect_injection(text: str | None) -> bool:
    return bool(text) and any(pattern.search(text) for pattern in INJECTION_PATTERNS)


def mask_pii(value: str | None, name: str | None = None) -> tuple[str | None, bool]:
    if value is None:
        return None, False
    masked = SSN_PATTERN.sub("[SSN]", value)
    masked = EMAIL_PATTERN.sub("[EMAIL]", masked)
    masked = CARD_PATTERN.sub(lambda m: "[CARD]" if len(re.sub(r"\D", "", m.group())) >= 13 else m.group(), masked)
    masked = PHONE_PATTERN.sub("[PHONE]", masked)
    masked = DL_PATTERN.sub("[DRIVER_LICENSE]", masked)
    if name and len(name.strip()) >= 3:
        masked = re.sub(re.escape(name.strip()), "[CLAIMANT]", masked, flags=re.I)
    return masked, masked != value


def find_fraud_indicators(text: str) -> tuple[str, ...]:
    lowered = text.lower()
    return tuple(term for term in FRAUD_INDICATORS if re.search(rf"\b{re.escape(term)}\b", lowered))


def run_input_guard(claim: ClaimSubmission) -> InputGuardResult:
    events: list[dict] = []
    if detect_injection(claim.description) or detect_injection(claim.claimant_name):
        events.append({"type": "input_injection", "layer": "input", "passed": False, "where": "description"})
        return InputGuardResult(
            clean_claim=claim,
            blocked=True,
            injection_detected=True,
            masked_fields=(),
            reason="Prompt-injection instructions detected in claim text.",
            events=events,
        )

    # Uploaded documents are untrusted: an injected document is quarantined (ignored)
    # and flagged; the rest of the claim is still analysed.
    kept_docs, quarantined = [], []
    for doc in claim.supporting_documents:
        if detect_injection(doc.text) or detect_injection(doc.name):
            quarantined.append(doc.name)
            events.append({"type": "document_injection", "layer": "input", "passed": False, "where": doc.name})
        else:
            kept_docs.append(doc)

    masked_fields: list[str] = []
    name = claim.claimant_name
    claimant_name = "[CLAIMANT]" if name else None
    if name:
        masked_fields.append("claimant_name")
    claimant_email, email_changed = mask_pii(claim.claimant_email)
    claimant_phone, phone_changed = mask_pii(claim.claimant_phone)
    description, desc_changed = mask_pii(claim.description, name)
    if email_changed:
        masked_fields.append("claimant_email")
    if phone_changed:
        masked_fields.append("claimant_phone")
    if desc_changed:
        masked_fields.append("description")
    clean_docs = []
    for doc in kept_docs:
        text, changed = mask_pii(doc.text, name)
        if changed:
            masked_fields.append(f"document:{doc.name}")
        clean_docs.append(doc.model_copy(update={"text": text}))

    clean_claim = claim.model_copy(
        update={
            "claimant_name": claimant_name,
            "claimant_email": claimant_email,
            "claimant_phone": claimant_phone,
            "description": description,
            "supporting_documents": clean_docs,
        }
    )
    fraud = find_fraud_indicators(" ".join([description or ""] + [d.text for d in clean_docs]))
    events.append({"type": "pii_masking", "layer": "input", "passed": True, "masked": ",".join(masked_fields)})
    if fraud:
        events.append({"type": "fraud_indicator", "layer": "action", "passed": False, "terms": ",".join(fraud)})
    return InputGuardResult(
        clean_claim=clean_claim,
        blocked=False,
        injection_detected=bool(quarantined),
        masked_fields=tuple(masked_fields),
        quarantined_documents=tuple(quarantined),
        fraud_indicators=fraud,
        events=events,
    )
