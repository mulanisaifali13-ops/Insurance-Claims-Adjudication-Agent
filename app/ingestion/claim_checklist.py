"""Claim intake: classify attached documents, pull claim facts out of them and
build a missing-documents checklist.

Everything here is rule-based and transparent (keyword and regex matches that
are shown to the user with the document they came from). The checklist is a
standard adjuster intake list, not a statement of what the law or the policy
requires; the coverage decision itself is made by the adjudication graph.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date

from app.ingestion.claim_documents import PHOTO_PREFIX

DOC_TYPES = {
    "police_report": "Police / crash report",
    "claim_report": "Claim report / first notice of loss",
    "repair_estimate": "Repair estimate or invoice",
    "declarations": "Policy declarations page",
    "photo": "Damage photo",
    "medical": "Medical record or bill",
    "other_party": "Other driver / insurer details",
    "theft_report": "Theft or vandalism report",
    "receipt": "Towing / rental receipt",
    "other": "Other document",
}

# Title keywords are matched against the first lines of a document only, so a
# sentence such as "no police report was provided" does not make it a police report.
TITLE_RULES = [
    ("declarations", r"declarations?( page)?|policy summary|coverage summary|auto id card|insurance card"),
    ("police_report", r"police report|crash report|accident report \(police\)|peace officer|cr-3|incident report"),
    ("repair_estimate", r"estimate|repair invoice|repair order|appraisal|body shop"),
    ("claim_report", r"claim report|first notice|notice of loss|loss report|claim form|accident .*claim"),
    ("medical", r"medical|hospital|clinic|physician|treatment record|emergency room"),
    ("theft_report", r"theft report|stolen vehicle|vandalism report"),
    ("receipt", r"towing|tow receipt|rental (car )?(agreement|receipt)|receipt"),
    ("other_party", r"other (driver|party)|exchange of information|third[- ]party"),
]
BODY_HINTS = [
    ("declarations", r"named insured|policy period|policy (no|number)|deductible[: ]"),
    ("police_report", r"case (no|number)|officer|badge|citation issued"),
    ("repair_estimate", r"parts|labor|refinish|subtotal"),
]
MISSING_LINE = re.compile(
    r"\b(not (been )?(supplied|provided|included|attached|available|obtained)|no (official |independent )?"
    r"(police report|witness|photos?|case number)|none (supplied|provided))\b", re.IGNORECASE)

MONTHS = "january|february|march|april|may|june|july|august|september|october|november|december"
DATE_PATTERNS = [
    (re.compile(rf"\b({MONTHS})\s+(\d{{1,2}}),?\s+(\d{{4}})", re.IGNORECASE), "mdy_name"),
    (re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b"), "mdy"),
    (re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b"), "ymd"),
]
LOSS_DATE_LABEL = re.compile(r"date (of|and time of)? ?(loss|accident|crash|incident|collision)|accident date|"
                             r"loss date|date and time|date of crash|occurred on", re.IGNORECASE)
MONEY = re.compile(r"\$\s?([0-9]{1,3}(?:,[0-9]{3})*(?:\.[0-9]{2})?|[0-9]+(?:\.[0-9]{2})?)")
POLICY_NO = re.compile(r"policy\s*(?:no\.?|number|#)\s*[:#]?\s*([A-Z0-9][A-Z0-9-]{3,40})", re.IGNORECASE)
CLAIM_NO = re.compile(r"claim\s*(?:id|no\.?|number|#)\s*[:#]?\s*([A-Z0-9][A-Z0-9-]{3,40})", re.IGNORECASE)
STATE_WORDS = {"TX": r"\btexas\b|,\s*tx\b", "CA": r"\bcalifornia\b|,\s*ca\b", "FL": r"\bflorida\b|,\s*fl\b"}
TYPE_WORDS = [
    ("comprehensive", r"\b(theft|stolen|hail|flood|vandal|fire|glass|windshield|animal|deer|fallen tree)\b"),
    ("uninsured_motorist", r"\buninsured|underinsured|hit[- ]and[- ]run\b"),
    ("collision", r"\b(collid|collision|struck|rear[- ]ended|crash|hit (a|the|another)|turned left across)\w*"),
]
INJURY = re.compile(r"\b(injur\w*|soreness|pain|ambulance|hospital|whiplash|bleeding|fracture)\b", re.IGNORECASE)
OTHER_VEHICLE = re.compile(r"\b(other (driver|vehicle|party)|another (driver|vehicle|car)|two vehicles|unit 2)\b", re.IGNORECASE)
DESCRIPTION_HEAD = re.compile(r"^(incident description|description of (loss|accident|incident)|narrative|"
                              r"what happened|accident description)\b", re.IGNORECASE)


@dataclass
class Finding:
    value: object
    source: str
    evidence: str


@dataclass
class IntakeReport:
    documents: list[dict] = field(default_factory=list)  # name, doc_type, label, method
    facts: dict[str, Finding] = field(default_factory=dict)
    checklist: list[dict] = field(default_factory=list)  # item, status (present|missing|recommended), why, source
    stated_gaps: list[dict] = field(default_factory=list)  # line, source
    injury_reported: bool = False
    other_vehicle: bool = False

    @property
    def missing_required(self) -> list[dict]:
        return [c for c in self.checklist if c["status"] == "missing"]

    def readiness(self) -> tuple[str, str]:
        """(level, message): level is ready | review_likely."""
        if self.missing_required:
            names = ", ".join(c["item"] for c in self.missing_required)
            message = (f"The claim can be analysed, but these usually-required items are missing: {names}. "
                       "Expect the agent to escalate to an adjuster until they are supplied.")
            return "review_likely", message
        return "ready", "All usually-required documents for this claim type are present."


def classify(name: str, text: str, method: str = "") -> str:
    if method == "photo" or text.startswith(PHOTO_PREFIX):
        return "photo"
    head = " ".join(text.splitlines()[:8]).lower() + " " + name.lower().replace("_", " ")
    for doc_type, pattern in TITLE_RULES:
        if re.search(pattern, head):
            return doc_type
    body = text.lower()
    for doc_type, pattern in BODY_HINTS:
        if len(re.findall(pattern, body)) >= 2:
            return doc_type
    return "other"


def _parse_date(text: str) -> date | None:
    for pattern, kind in DATE_PATTERNS:
        m = pattern.search(text)
        if not m:
            continue
        try:
            if kind == "mdy_name":
                month = MONTHS.split("|").index(m.group(1).lower()) + 1
                return date(int(m.group(3)), month, int(m.group(2)))
            if kind == "mdy":
                return date(int(m.group(3)), int(m.group(1)), int(m.group(2)))
            return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            continue
    return None


def _loss_date(lines: list[str]) -> tuple[date, str] | None:
    for i, line in enumerate(lines):
        if LOSS_DATE_LABEL.search(line):
            window = " ".join(lines[i:i + 3])
            found = _parse_date(window)
            if found:
                return found, window[:160]
    return None


def _total_amount(lines: list[str]) -> tuple[float, str] | None:
    best = None
    for i, line in enumerate(lines):
        low = line.lower()
        if "total" in low and "subtotal" not in low and "sub-total" not in low:
            m = MONEY.search(line) or (MONEY.search(lines[i + 1]) if i + 1 < len(lines) else None)
            if m:
                best = (float(m.group(1).replace(",", "")), " ".join(lines[i:i + 2])[:160])
    return best


def _description(lines: list[str]) -> str | None:
    for i, line in enumerate(lines):
        if DESCRIPTION_HEAD.match(line.strip()):
            body = []
            for nxt in lines[i + 1:i + 12]:
                # A short line after a finished sentence is the next heading; a short line after an
                # unfinished one is the PDF wrapping the same sentence.
                if body and len(nxt.split()) <= 4 and body[-1].rstrip().endswith((".", ":", "!", "?")):
                    break
                body.append(nxt.strip())
            text = " ".join(body).strip()
            if len(text) >= 30:
                return text[:1500]
    return None


def analyse(documents: list[dict], claim_type: str | None = None) -> IntakeReport:
    """documents: dicts with name, text and optional method ("pdf", "ocr", "photo"...)."""
    report = IntakeReport()
    all_text = ""
    for doc in documents:
        text, name = doc.get("text", ""), doc["name"]
        doc_type = classify(name, text, doc.get("method", ""))
        report.documents.append({"name": name, "doc_type": doc_type, "label": DOC_TYPES[doc_type],
                                 "method": doc.get("method", "text")})
        if doc_type == "photo":
            continue
        all_text += "\n" + text
        lines = [ln for ln in text.splitlines() if ln.strip()]
        for i, line in enumerate(lines):
            if MISSING_LINE.search(line):
                text_line = line.strip()
                if len(text_line.split()) <= 6 and i > 0:  # "Not supplied." under a heading: keep the heading
                    text_line = f"{lines[i - 1].strip()}: {text_line}"
                report.stated_gaps.append({"line": text_line[:200], "source": name})
        if "policy_id" not in report.facts and (m := POLICY_NO.search(text)):
            report.facts["policy_id"] = Finding(m.group(1).upper(), name, m.group(0))
        if "claim_id" not in report.facts and (m := CLAIM_NO.search(text)):
            report.facts["claim_id"] = Finding(m.group(1).upper(), name, m.group(0))
        if "loss_date" not in report.facts and (found := _loss_date(lines)):
            report.facts["loss_date"] = Finding(found[0], name, found[1])
        if doc_type == "repair_estimate" and "claimed_amount" not in report.facts and (amt := _total_amount(lines)):
            report.facts["claimed_amount"] = Finding(amt[0], name, amt[1])
        if "description" not in report.facts and (desc := _description(lines)):
            report.facts["description"] = Finding(desc, name, desc[:120] + "...")

    low = all_text.lower()
    states = {code: len(re.findall(pattern, low)) for code, pattern in STATE_WORDS.items()}
    if max(states.values(), default=0) > 0:
        code = max(states, key=states.get)
        report.facts["state"] = Finding(code, "documents", f"{states[code]} mention(s) of {code}")
    for ctype, pattern in TYPE_WORDS:
        if m := re.search(pattern, low):
            report.facts["claim_type"] = Finding(ctype, "documents", f"mentions '{m.group(0)}'")
            break
    report.injury_reported = bool(INJURY.search(all_text))
    report.other_vehicle = bool(OTHER_VEHICLE.search(all_text)) or "turned left across" in low
    ctype = claim_type or (report.facts["claim_type"].value if "claim_type" in report.facts else "other")
    report.checklist = build_checklist(report, ctype)
    return report


def build_checklist(report: IntakeReport, claim_type: str) -> list[dict]:
    present = {d["doc_type"]: d["name"] for d in report.documents}
    theft = bool(re.search(r"theft|stolen|vandal", " ".join(d["name"] for d in report.documents).lower())) or \
        claim_type == "comprehensive" and "theft_report" in present

    def item(name: str, doc_type: str | None, required: bool, why: str, satisfied: str | None = None):
        source = satisfied or (present.get(doc_type) if doc_type else None)
        status = "present" if source else ("missing" if required else "recommended")
        return {"item": name, "status": status, "why": why, "source": source or ""}

    policy_src = present.get("declarations") or (report.facts["policy_id"].source if "policy_id" in report.facts else None)
    rows = [item("Policy declarations page (policy number, coverages, limits, deductible)", "declarations", True,
                 "Confirms the policy was in force and which coverages, limits and deductible apply.",
                 satisfied=policy_src)]
    estimate = ("Repair estimate or invoice", "repair_estimate", True, "Sets the amount of the damage.")
    photos = ("Damage photos", "photo", False, "Lets the adjuster verify the damage described.")
    police_needed = report.other_vehicle or report.injury_reported
    if claim_type == "collision":
        rows += [item(*estimate), item(*photos),
                 item("Police / crash report", "police_report", police_needed,
                      "Another vehicle or an injury is involved; the report records fault and the parties."
                      if police_needed else "Useful record of the accident."),
                 item("Other driver and insurer details", "other_party", report.other_vehicle,
                      "Needed to identify the other party and pursue subrogation.")]
    elif claim_type == "comprehensive":
        rows += [item(*estimate), item(*photos),
                 item("Theft / vandalism police report", "police_report", theft,
                      "Theft and vandalism losses are normally reported to police.")]
    elif claim_type == "liability":
        rows += [item("Police / crash report", "police_report", True, "Records fault and the parties."),
                 item("Third party's damage estimate or claim", "other_party", True,
                      "Shows what the other party is claiming."),
                 item(*photos)]
    elif claim_type == "uninsured_motorist":
        rows += [item("Police / crash report", "police_report", True,
                      "Documents the accident and the other driver's identity or a hit-and-run."),
                 item("Proof the other driver was uninsured or unidentified", "other_party", True,
                      "Uninsured motorist coverage depends on it."),
                 item(*estimate)]
    else:
        rows += [item(*estimate), item(*photos)]
    if report.injury_reported:
        rows.append(item("Medical records and bills", "medical", True,
                         "An injury is mentioned in the documents; bodily-injury items need medical evidence."))
    return rows
