"""Streamlit UI & Evaluation Dashboard for the Insurance Claims Adjudication Agent.

Pages: Overview | Submit Claim (plain-language decision report) | My Claim Decisions | AI Processing Details |
Human Review | Evaluation | Usage & Traces | Policies & Data. The UI calls the same ClaimService as the
FastAPI app, so claims, reviews and audit records are shared.
"""

import json
import re
import sys
import uuid
from datetime import date, datetime
from pathlib import Path
from typing import get_args

import pandas as pd
import streamlit as st
from pydantic import ValidationError

# `streamlit run` only puts this file's folder on sys.path, so add the project root
# before importing the `app` package.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from app.config import get_settings  # noqa: E402
from app.demo import demo_pack_available, index_ready, load_demo_data, sample_claims  # noqa: E402
from app.graph.nodes import needs_human_review  # noqa: E402,F401
from app.ingestion.claim_documents import ACCEPTED_SUFFIXES, OCR_NOTICE  # noqa: E402
from app.ingestion.ocr import ocr_status  # noqa: E402
from app.schemas.claim import ClaimSubmission, SupportingDocument  # noqa: E402
from app.schemas.state import ClaimState  # noqa: E402
from app.ui import theme  # noqa: E402
from app.ui.theme import esc, html_block, pill  # noqa: E402
from app.usage.ledger import UsageLedger  # noqa: E402

ROOT = _PROJECT_ROOT
EVAL_DIR = ROOT / "data" / "evaluation"
LABELED_PATH = EVAL_DIR / "labeled_claims.json"
CLAIM_TYPES = list(get_args(ClaimSubmission.model_fields["claim_type"].annotation))
STATES = list(get_args(ClaimSubmission.model_fields["state"].annotation))
PAGES = ["Overview", "Submit Claim", "My Claim Decisions", "AI Processing Details", "Human Review", "Evaluation",
         "Usage & Traces", "Policies & Data"]
PAGE_ICON = {"Overview": "📊", "Submit Claim": "📝", "My Claim Decisions": "📄", "AI Processing Details": "🧠",
             "Human Review": "🧑‍⚖️", "Evaluation": "🎯", "Usage & Traces": "📈", "Policies & Data": "📚"}
ROUTE_COLOR = {"approve": "green", "deny": "red", "escalate": "orange"}
ROUTE_PILL = {"approve": "ok", "deny": "bad", "escalate": "warn"}
STATUS_LABEL = {"submitted": ("Submitted", "mute"), "running": ("Running", "info"), "error": ("Error", "bad"),
                "needs_review": ("Awaiting adjuster", "warn"), "completed": ("Completed", "ok"),
                "awaiting_documents": ("Awaiting documents", "warn"), "adjudicated": ("Final · automatic", "ok")}
NODE_LABEL = {
    "input_guard": "Input guardrail", "claim_intake": "Claim intake", "doc_classifier": "Policy / edition selection",
    "query_builder": "Query builder", "retrieve_local": "Hybrid retrieval (Chroma + BM25)",
    "relevance_grader": "Relevance grader", "rewrite_query": "Query rewrite (retry)",
    "state_regulation_lookup": "State regulation lookup", "coverage_analyzer": "Coverage analysis",
    "hallucination_grader": "Hallucination grader", "decision_validator": "Decision validator",
    "human_review": "Human review queue", "finalize": "Finalize",
}
PIPELINE = ["Guardrail", "Intake", "Policy edition", "Hybrid retrieval", "Relevance grading", "State rules",
            "Coverage analysis", "Grounding check", "Validator", "Human review"]


def _index(options: list[str], value: str | None) -> int:
    return options.index(value) if value in options else 0


def _load_json(path: Path):
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _fmt(value, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _pct(value) -> str:
    return "n/a" if value is None else f"{value * 100:.0f}%"


@st.cache_resource(show_spinner="Loading the adjudication graph and retrieval models...")
def get_service():
    from app.services.claims import ClaimService

    return ClaimService()


def route_badge(route: str | None) -> str:
    route = route or "n/a"
    return f":{ROUTE_COLOR.get(route, 'gray')}[**{route.upper()}**]"


def status_pill(status: str) -> str:
    if status.startswith("reviewed_"):
        return pill(f"Reviewed · {status.removeprefix('reviewed_')}", "info")
    label, kind = STATUS_LABEL.get(status, (status, "mute"))
    return pill(label, kind)


def _event_summary(node: str, info: dict) -> str:
    if node == "retrieve_local":
        return f"{len(info.get('chunks', []))} policy chunks retrieved"
    if node == "relevance_grader":
        return f"{info.get('relevant')}/{info.get('total')} chunks relevant · sufficient={info.get('sufficient')}"
    if node in {"query_builder", "rewrite_query"}:
        return f"{len(info.get('queries', []))} search queries"
    if node == "hallucination_grader":
        return f"grounding {_fmt(info.get('score'), 2)} · {info.get('action') or 'pass'}"
    parts = [f"{k}={v}" for k, v in info.items() if v not in (None, [], {}) and not isinstance(v, (list, dict))]
    return ", ".join(parts[:3])[:140]


def render_event(container, node: str, info: dict) -> None:
    label = NODE_LABEL.get(node, node)
    if node == "retrieve_local":
        container.write(f"**{label}**: {len(info.get('chunks', []))} chunks, filters {info.get('filters')}")
        rows = pd.DataFrame(info.get("chunks", []))
        if not rows.empty:
            container.dataframe(rows, hide_index=True)
    elif node == "relevance_grader":
        container.write(f"**{label}** ({info.get('method')}): {info.get('relevant')}/{info.get('total')} relevant, "
                        f"sufficient={info.get('sufficient')}")
        if info.get("missing_issues"):
            container.caption("Gaps: " + "; ".join(info["missing_issues"]))
    elif node in {"query_builder", "rewrite_query"}:
        container.write(f"**{label}** (retry {info.get('retry_count', 0)}):")
        container.caption(" | ".join(info.get("queries", [])))
    elif node == "hallucination_grader":
        container.write(f"**{label}**: grounded={info.get('grounded')} score={_fmt(info.get('score'))} "
                        f"method={info.get('method')} action={info.get('action') or 'pass'}")
        for issue in info.get("issues", []):
            container.caption(f"- {issue}")
    else:
        container.write(f"**{label}**: " + ", ".join(f"{k}={v}" for k, v in info.items() if v not in (None, [], {})))


def render_document_cards(details: list[dict]) -> None:
    for d in details:
        if d.get("ocr_pages"):
            badge = pill(f"OCR · page{'s' if len(d['ocr_pages']) > 1 else ''} {', '.join(map(str, d['ocr_pages']))}",
                         "warn")
        else:
            badge = pill("Text layer", "ok")
        pages = f"{d['pages']} page(s) · " if d.get("pages") else ""
        trunc = " · first 20,000 characters used" if d.get("truncated") else ""
        html_block(f'<div class="doc"><div class="fi">📎</div><div style="flex:1"><div class="nm">{esc(d["name"])}</div>'
                   f'<div class="ds">{esc(pages)}{len(d["text"]):,} characters extracted{esc(trunc)}</div></div>'
                   f'{badge}</div>')


# ------------------------------------------------------------------ overview
def _live_report_stale(live: dict | None) -> bool:
    """True when retrieval results were regenerated after the live agent evaluation ran."""
    retrieval = EVAL_DIR / "retrieval_report.json"
    if not live or not retrieval.exists() or not live.get("created_at"):
        return False
    created = datetime.fromisoformat(live["created_at"]).timestamp()
    return retrieval.stat().st_mtime > created + 60


def _outcome_figure(counts: dict[str, int]):
    import plotly.graph_objects as go

    order = [r for r in ("approve", "deny", "escalate")]
    labels = {"approve": "✔ Approve", "deny": "✖ Deny", "escalate": "⚠ Escalate"}
    fig = go.Figure(go.Bar(
        y=[labels[r] for r in order], x=[counts.get(r, 0) for r in order], orientation="h",
        marker={"color": [theme.STATUS[r] for r in order], "line": {"color": "#FFFFFF", "width": 2}},
        text=[counts.get(r, 0) for r in order], textposition="outside", textfont={"color": theme.INK},
        hovertemplate="%{y}: %{x} claim(s)<extra></extra>", width=0.55))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(title=None, dtick=1, rangemode="tozero")
    return theme.plotly_layout(fig, 220)


def page_overview(service) -> None:
    theme.hero("", "Drive Smarter. Claim Smarter.",
               "Intelligent claim assessment powered by policy-aware AI, evidence-based decisions, and transparent "
               "coverage analysis.",
               ["Texas Auto Insurance", "Agentic AI", "Human Review"],
               subtitle="AI-Powered Auto Insurance Claims Adjudication")

    claims = service.db.list_claims(limit=500)
    done = [c for c in claims if c.get("result")]
    routes = [((c["result"] or {}).get("decision") or {}).get("recommendation") for c in done]
    counts = {r: routes.count(r) for r in ("approve", "deny", "escalate")}
    waiting = sum(c["status"] == "needs_review" for c in claims)
    awaiting_docs = sum(c["status"] == "awaiting_documents" for c in claims)
    # Grounding is only meaningful for claims whose coverage analysis ran and was graded.
    grounding = [c["result"]["grounding_score"] for c in done
                 if c["result"].get("grounding_score") is not None
                 and ((c["result"].get("decision") or {}).get("citations"))]
    theme.section("Claims in this workspace")
    theme.kpis([
        ("Claims analysed", f"{len(done)}", f"{len(claims)} submitted in total", "brand"),
        ("Awaiting adjuster", f"{waiting}", f"in the review queue · {awaiting_docs} waiting for claimant documents",
         "warn" if waiting else None),
        ("Recommended to pay", f"{counts['approve']}", "approve recommendations", None),
        ("Mean grounding", f"{sum(grounding) / len(grounding):.2f}" if grounding else "n/a",
         f"over {len(grounding)} graded claim(s)" if grounding else "no graded coverage analysis yet", None),
    ])

    left, right = st.columns([1.05, 1])
    with left:
        with st.container(border=True):
            st.markdown("**Recommendations so far**")
            if done:
                st.plotly_chart(_outcome_figure(counts), config={"displayModeBar": False})
            else:
                st.caption("No claim analysed yet. Open **Submit Claim** to run the first one.")
    with right:
        with st.container(border=True):
            st.markdown("**Recent claims**")
            if claims:
                rows = []
                for c in claims[:8]:
                    d = ((c.get("result") or {}).get("decision") or {})
                    rows.append({"Claim": c["claim_id"], "Type": c["claim"]["claim_type"].replace("_", " "),
                                 "Amount": c["claim"]["claimed_amount"], "Recommendation": d.get("recommendation") or "-",
                                 "Status": c["status"].replace("_", " "), "Updated": c["updated_at"][:16].replace("T", " ")})
                st.dataframe(pd.DataFrame(rows), hide_index=True,
                             column_config={"Amount": st.column_config.NumberColumn(format="$%,.0f")})
            else:
                st.caption("Nothing here yet.")

    live = _load_json(EVAL_DIR / "live_agent_report.json")
    retrieval = _load_json(EVAL_DIR / "retrieval_report.json") or {}
    theme.section("Measured quality (from the evaluation reports, not estimates)")
    if live:
        sm = live.get("summary", live)
        unsafe = sm.get("unsafe_auto_decision_rate")
        prod = retrieval.get("production", {})
        gate = retrieval.get("gate", {})
        rec = prod.get("recall_at_6")
        theme.kpis([
            ("Decision accuracy", _pct(sm.get("decision_accuracy")), f"{sm.get('claims_run')} labelled claims", "brand"),
            ("Escalation recall", _pct(sm.get("escalation_recall")), "must-escalate claims sent to a human",
             "good" if (sm.get("escalation_recall") or 0) >= 0.9 else "bad"),
            ("Unsafe auto-decisions", _pct(unsafe), "target 0%", "good" if unsafe == 0 else "bad"),
            ("Citation precision", _pct(sm.get("citation_precision")), "citations that exist in the evidence", None),
            ("Retrieval Recall@6", _fmt(rec), (f"gate ≥ {gate.get('threshold')} · "
                                               f"{'PASS' if gate.get('passed') else 'FAIL'}") if gate else "",
             "good" if gate.get("passed") else ("bad" if gate else None)),
        ])
        note = f"Agent evaluation {live.get('run_id', '')} · {live.get('created_at', '')[:16].replace('T', ' ')} UTC."
        if _live_report_stale(live):
            note += (" Retrieval was changed after this run, so these agent numbers are out of date until the "
                     "evaluation is run again (Evaluation page).")
        html_block(f'<div class="notice">{esc(note)}</div>')
    else:
        st.info("No live evaluation yet. Run it from the **Evaluation** page.")

    theme.section("How a claim is decided")
    theme.flow(PIPELINE)
    st.caption("Supported jurisdiction: Texas (policy forms + Insurance Code ch. 542 + Transportation Code ch. 601). "
               "California and Florida have regulations indexed but no policy form, so their claims always go to a "
               "human adjuster.")


# ------------------------------------------------------------------ submit
def _policy_options() -> dict[str, str]:
    """policy_id -> label, for every indexed or uploaded policy form."""
    from app.policies import load_policy_registry

    options = {}
    for pid, versions in sorted(load_policy_registry().items()):
        latest = max(versions, key=lambda p: p.effective_from)
        tag = " · uploaded" if latest.uploaded else ""
        options[pid] = f"{pid} · {latest.title} ({latest.state}, edition {latest.edition or 'n/a'}){tag}"
    return options


def _default_policy(options: dict[str, str], state: str, loss: date) -> str | None:
    from app.policies import load_policy_registry

    registry = load_policy_registry()
    in_force = [(p.effective_from, pid) for pid, versions in registry.items() for p in versions
                if p.state == state and p.in_force(loss)]
    return max(in_force)[1] if in_force else next(iter(options), None)


def _read_uploads(files) -> list[dict]:
    """Extract every uploaded file once per upload set (cached in the session)."""
    from app.ingestion.claim_documents import extract_claim_document

    cache = st.session_state.setdefault("doc_cache", {})
    out = []
    for f in files[:5]:
        data = f.getvalue()
        key = (f.name, len(data), hash(data))
        if key not in cache:
            try:
                cache[key] = extract_claim_document(data, f.name)
            except ValueError as exc:
                cache[key] = {"name": f.name, "error": str(exc)}
        out.append(cache[key])
    return out


CHECK_PILL = {"present": ("Received", "ok"), "missing": ("Missing", "bad"), "recommended": ("Recommended", "warn")}
FACT_LABEL = {"claim_id": "Claim ID", "policy_id": "Policy number", "loss_date": "Loss date",
              "claimed_amount": "Claimed amount", "state": "State", "claim_type": "Claim type",
              "description": "What happened"}


def render_intake(report) -> None:
    """Document types, facts found, the missing-documents checklist and a readiness verdict."""
    level, message = report.readiness()
    kind = {"ready": "ok", "review_likely": "warn"}.get(level, "bad")
    html_block(f'<div class="readiness {kind}"><b>{"✔ Ready for adjudication" if level == "ready" else "⚠ Documents missing"}'
               f'</b><div>{esc(message)}</div></div>')
    left, right = st.columns([1, 1.15], gap="medium")
    with left:
        with st.container(border=True):
            st.markdown("**Documents received**")
            for d in report.documents:
                method = {"ocr": " · OCR", "pdf+ocr": " · partly OCR", "photo": " · photo"}.get(d["method"], "")
                html_block(f'<div class="doc"><div class="fi">📎</div><div style="flex:1"><div class="nm">'
                           f'{esc(d["name"])}</div><div class="ds">{esc(d["label"])}{esc(method)}</div></div></div>')
            if report.facts:
                st.markdown("**Found in the documents**")
                rows = [{"Field": FACT_LABEL.get(k, k),
                         "Value": (f"${f.value:,.2f}" if k == "claimed_amount" else str(f.value))[:90],
                         "Source": f.source} for k, f in report.facts.items()]
                st.dataframe(pd.DataFrame(rows), hide_index=True)
    with right:
        with st.container(border=True):
            st.markdown("**Document checklist**")
            for c in report.checklist:
                label, pk = CHECK_PILL[c["status"]]
                src = f'<div class="ds">from {esc(c["source"])}</div>' if c["source"] else ""
                html_block(f'<div class="check"><div style="flex:1"><div class="nm">{esc(c["item"])}</div>'
                           f'<div class="ds">{esc(c["why"])}</div>{src}</div>{pill(label, pk)}</div>')
            if report.stated_gaps:
                st.markdown("**The documents themselves say these are missing**")
                for g in report.stated_gaps[:8]:
                    st.caption(f"• {g['line']}  —  _{g['source']}_")
            st.caption("Standard adjuster intake checklist (rule-based). The coverage decision itself comes from "
                       "the policy analysis below.")


def page_submit(service) -> None:
    from app.ingestion.claim_checklist import analyse

    theme.page_header("📝", "Submit a claim", "Upload the claim documents, check what is missing, then get a cited "
                      "recommendation.")
    samples = sample_claims()
    labels = ["Custom"] + [f"{c['claim_id']} [{c.get('scenario', '')}] {c['description'][:70]}" for c in samples]
    ocr = ocr_status()

    main, side = st.columns([2.2, 1], gap="large")
    with side:
        with st.container(border=True):
            st.markdown("**How it works**")
            theme.steps([
                ("Upload documents", "PDF text layers directly; scanned pages and photos with OCR."),
                ("Check the checklist", "We list what was found and which documents are missing."),
                ("Policy is located", "The edition in force on the loss date, with its endorsements."),
                ("Coverage is analysed", "Every statement must quote retrieved policy text."),
                ("A human confirms", "Denials, escalations and large approvals go to an adjuster."),
            ])
        with st.container(border=True):
            st.markdown("**Document intake**")
            html_block(pill("OCR ready", "ok") if ocr["available"] else pill("OCR unavailable", "bad"))
            st.caption(f"Accepted: {', '.join(s.lstrip('.') for s in ACCEPTED_SUFFIXES)} · up to 5 files, 10 MB each."
                       + ("" if ocr["available"] else f" {ocr['status']}."))

    with main:
        selected = st.selectbox("Start from a sample claim (expected answers are hidden; see the Evaluation page)",
                                labels)
        sample = samples[labels.index(selected) - 1] if selected != "Custom" else {}
        docs = sample.get("supporting_documents", [])

        theme.section("Step 1 · Claim documents")
        doc_files = st.file_uploader(
            "Police report, repair estimate, declarations page, photos (PDF, scanned PDF, JPG/PNG/TIFF, TXT)",
            type=[s.lstrip(".") for s in ACCEPTED_SUFFIXES], accept_multiple_files=True, key="intake_files")
        extracted = _read_uploads(doc_files or [])
        for bad in [d for d in extracted if "error" in d]:
            st.error(bad["error"])
        good = [d for d in extracted if "error" not in d]
        intake = analyse(good) if good else None
        facts = intake.facts if intake else {}
        if intake:
            render_intake(intake)

        def fact(name, fallback):
            return sample.get(name) if sample.get(name) is not None else (facts[name].value if name in facts else fallback)

        theme.section("Step 2 · Claim details" + (" (pre-filled from the documents; please check)" if facts else ""))
        sig = f"{selected}|{'|'.join(d['name'] for d in good)}"
        options = _policy_options()
        with st.form(f"claim_form_{abs(hash(sig))}"):
            c1, c2, c3 = st.columns(3)
            claim_id = c1.text_input("Claim ID", value=str(fact("claim_id", f"CLM-{uuid.uuid4().hex[:6].upper()}")))
            state_code = c2.selectbox("State", STATES, index=_index(STATES, fact("state", "TX")))
            claim_type = c3.selectbox("Claim type", CLAIM_TYPES, index=_index(CLAIM_TYPES, fact("claim_type", None)),
                                      format_func=lambda t: t.replace("_", " ").title())
            c4, c5 = st.columns(2)
            loss_default = fact("loss_date", date(2026, 1, 15))
            loss_default = date.fromisoformat(loss_default) if isinstance(loss_default, str) else loss_default
            loss_date_val = c4.date_input("Loss date", value=min(loss_default, date.today()),
                                          min_value=date(1990, 1, 1), max_value=date.today())
            claimed_amount = c5.number_input("Claimed amount ($)", min_value=0.0,
                                             value=float(fact("claimed_amount", 3500.0)), step=100.0)
            found_policy = str(facts["policy_id"].value) if "policy_id" in facts else None
            default_pid = (sample.get("policy_id") or (found_policy if found_policy in options else None)
                           or _default_policy(options, fact("state", "TX"), min(loss_default, date.today())))
            keys = list(options) or [""]
            policy_choice = st.selectbox("Policy form used for coverage analysis", keys,
                                         index=_index(keys, default_pid), format_func=lambda k: options.get(k, k))
            custom_policy = st.text_input("Or enter another policy ID (optional, e.g. one you uploaded)",
                                          value=found_policy if found_policy and found_policy not in options else "")
            if not sample.get("policy_id") and not found_policy:
                st.caption("No policy number was found in the documents, so the standard form in force on the loss "
                           "date is pre-selected. The customer's declarations page is still needed to confirm "
                           "coverages, limits and deductible.")
            description = st.text_area("What happened?", value=str(fact("description", "")), height=120,
                                       placeholder="e.g. Another driver rear-ended my parked car on Main St...")
            with st.expander("Paste extra document text (optional)", expanded=bool(docs)):
                doc_name = st.text_input("Document name", value=docs[0]["name"] if docs else "")
                doc_text = st.text_area("Document text (treated as untrusted data)",
                                        value=docs[0]["text"] if docs else "", height=110)
            submitted = st.form_submit_button("Run adjudication", type="primary", use_container_width=True)

    if not submitted:
        return
    if not index_ready():
        st.error("No index found. Open **Policies & Data** and click **Load demo data** first.")
        return
    policy_id = (custom_policy or policy_choice or "").strip()
    problems = []
    if not policy_id:
        problems.append("choose a policy form (or upload the declarations page / policy on **Policies & Data**)")
    if len(description.strip()) < 10:
        problems.append("describe what happened in at least a sentence")
    if problems:
        st.error("Before the claim can be analysed: " + "; ".join(problems) + ".")
        return
    attached = [SupportingDocument(name=doc_name or "document", text=doc_text)] if doc_text.strip() else []
    attached += [SupportingDocument(name=d["name"], text=d["text"]) for d in good][: 5 - len(attached)]
    try:
        submission = ClaimSubmission(
            claim_id=claim_id, policy_id=policy_id, state=state_code, claim_type=claim_type,
            loss_date=loss_date_val, description=description, claimed_amount=claimed_amount,
            supporting_documents=attached,
        )
    except ValidationError as exc:
        fields = {"policy_id": "Policy", "claim_id": "Claim ID", "description": "What happened",
                  "claimed_amount": "Claimed amount"}
        st.error("Please fix the claim form: " + "; ".join(
            f"{fields.get(str(e['loc'][0]), e['loc'][0])}: {e['msg']}" for e in exc.errors()))
        return

    service.submit(submission)
    events: list[dict] = []
    status = st.status("Analysing the claim against the policy... usually 20-60 seconds.", expanded=True)

    def on_event(node: str, info: dict) -> None:
        events.append({"node": node, "info": info})
        status.markdown(f"✅ **{NODE_LABEL.get(node, node)}** — {_event_summary(node, info)}")
        status.update(label=f"{NODE_LABEL.get(node, node)}...")

    try:
        service.adjudicate(submission.claim_id, on_event=on_event)
    except Exception as exc:  # noqa: BLE001 - shown to the user
        status.update(label="Analysis failed", state="error")
        st.error(f"We could not analyze this claim right now ({type(exc).__name__}). Please try again later.")
        return
    status.update(label=f"Analysis complete · {len(events)} pipeline steps", state="complete", expanded=False)
    st.session_state["last_claim_id"] = submission.claim_id
    st.session_state["last_events"] = events
    record = service.get(submission.claim_id)
    render_decision_report(ClaimState.model_validate(record["result"]), record["status"])
    if record["status"] == "awaiting_documents":
        st.info("Open **My Claim Decisions** to upload the missing documents for this claim.")
    st.caption("Technical details (retrieval, chunking, model calls) are on **AI Processing Details**.")


DECISION_TITLE = {"approve": ("Claim Approved", "green"), "deny": ("Claim Rejected", "red"),
                  "escalate": ("Needs Human Review", "orange")}
DECISION_ICON = {"approve": "✔", "deny": "✖", "escalate": "⚠"}
BUSY_MARKERS = ("quota", "model call failed", "could not run", "rate limit", "budget")
INTERNAL_MARKERS = ("analysis not performed", "no structured decision", "failed validation checks",
                    "no complete grounded recommendation", "grounding", "chunk")


def _is_internal(text: str) -> bool:
    return any(m in text.lower() for m in INTERNAL_MARKERS)


def _plain_text(text: str) -> str:
    """Free-text summary/rationale, with internal failure messages replaced."""
    if any(m in text.lower() for m in BUSY_MARKERS):
        return ("The AI could not finish analyzing this claim because the AI service was temporarily busy. "
                "A human adjuster will review it.")
    return text


def _plain(reason: str) -> str:
    """Turn an internal escalation reason into a sentence a claimant understands."""
    low = reason.lower()
    if any(m in low for m in BUSY_MARKERS):
        return "Our AI service was temporarily unavailable, so a human adjuster will review the claim."
    if "inject" in low or "quarantin" in low:
        return "An attached document contained unusual instructions and was set aside for a human to check."
    if "not in force" in low or "edition" in low or "policy not found" in low or "unknown policy" in low:
        return "We could not confirm that the policy was active on the date of loss."
    # Match whole phrases only: a gap such as "no deductible amount" or "the insured states" must
    # not be rewritten into an unrelated reason.
    if re.search(r"jurisdiction|\bstate (insurance )?(law|rule|regulation)s?\b|regulations? could not", low):
        return "State insurance rules need to be checked by a licensed adjuster."
    if re.search(r"approval (amount )?threshold|above the (auto|approval)|exceeds? the (auto|approval)", low):
        return "The claimed amount is above the limit for automatic decisions."
    if "fraud" in low:
        return "Some details need verification before a decision can be made."
    return reason


def render_decision_report(state: ClaimState, status: str) -> None:
    d = state.decision
    if d is None:
        st.warning("No decision was produced for this claim.")
        return
    title, _color = DECISION_TITLE[d.recommendation]
    claim = state.claim
    kind, kicker = d.recommendation, f"AI recommendation · claim {claim.claim_id}"
    if status == "awaiting_documents":
        title = "Documents Needed"
    elif status.startswith("reviewed_"):
        final = status.removeprefix("reviewed_")
        title = {"approve": "Claim Approved", "deny": "Claim Rejected", "escalate": "Under Investigation"}.get(final, title)
        kind = final if final in DECISION_ICON else kind
        kicker = f"Final decision by adjuster · AI recommended {d.recommendation} · claim {claim.claim_id}"
    conf_kind = {"high": "ok", "medium": "info", "low": "warn"}.get(d.confidence_label, "mute")
    doc_pills = "".join(pill(f"📎 {doc.name}" + (" · OCR" if doc.text.startswith(OCR_NOTICE) else ""), "mute")
                        for doc in claim.supporting_documents)
    html_block(
        f'<div class="decision {kind}"><div class="icon">{DECISION_ICON[kind]}</div>'
        f'<div style="flex:1"><div class="kicker">{esc(kicker)}</div>'
        f'<h2>{esc(title)}</h2><div class="meta">{esc(claim.claim_type.replace("_", " ").title())} · '
        f'${claim.claimed_amount:,.2f} · loss date {esc(claim.loss_date)} · policy {esc(claim.policy_id)} '
        f'({esc(claim.state)})</div><div style="margin-top:10px">{pill(f"Confidence: {d.confidence_label}", conf_kind)}'
        f'{status_pill(status)}{doc_pills}</div></div></div>')
    if status == "needs_review" and d.recommendation != "escalate":
        st.info("This is the AI's recommendation. A licensed adjuster confirms it before it becomes final.")
    if status == "awaiting_documents":
        st.warning("The policy analysis could not finish because required documents are missing. Upload them "
                   "below and the claim is analysed again; no adjuster is needed for this step.")
    review = state.review or {}
    if status.startswith("reviewed_") and review.get("notes"):
        st.info(f"Adjuster note ({review.get('reviewer', 'adjuster')}): {review['notes']}")

    with st.container(border=True):
        st.subheader("1. Reason for decision")
        reasons = ([_plain(r) for r in state.escalation_reasons if not _is_internal(r)]
                   if d.recommendation == "escalate" else [])
        rationale = d.rationale if d.rationale and not _is_internal(d.rationale) else d.summary
        st.write(_plain_text(rationale))
        for r in dict.fromkeys(reasons):
            st.markdown(f"- {r}")

    with st.container(border=True):
        st.subheader("2. Policy evidence")
        if d.citations:
            for c in d.citations:
                page = f"page {c.page}" if c.page else "page not available"
                html_block(f'<div class="cite"><span class="src">{esc(c.document)}</span>'
                           f'<span class="where">{esc(c.section)} · {esc(page)}</span>'
                           f'<q>“{esc(c.excerpt)}”</q></div>')
        else:
            st.write("No policy clause could be cited for this claim.")

    with st.container(border=True):
        st.subheader("3. Coverage explanation")
        if d.coverage_findings or d.exclusions_or_conditions:
            for f in d.coverage_findings:
                st.markdown(f"- **{f.issue}:** {f.conclusion}")
            for f in d.exclusions_or_conditions:
                st.markdown(f"- **Exclusion / condition: {f.issue}:** {f.conclusion}")
        else:
            st.write("The policy text found was not enough to say whether this damage is covered.")

    from app.ingestion.claim_checklist import analyse

    intake = analyse([{"name": doc.name, "text": doc.text} for doc in claim.supporting_documents], claim.claim_type)
    missing_docs = intake.missing_required
    if d.recommendation != "approve" or d.evidence_gaps or missing_docs:
        with st.container(border=True):
            st.subheader("4. Missing evidence")
            if missing_docs:
                st.markdown("**Documents still needed**")
                for c in missing_docs:
                    st.markdown(f"- **{c['item']}** — {c['why']}")
            missing = [_plain(m) for m in [*d.evidence_gaps, *d.required_human_actions] if not _is_internal(m)]
            if missing and missing_docs:
                st.markdown("**Points the adjuster must check**")
            if missing:
                for m in dict.fromkeys(missing):
                    st.markdown(f"- {m}")
            elif missing_docs:
                pass
            elif d.recommendation == "deny":
                st.write("Nothing is missing: the decision follows from the policy terms quoted above.")
            else:
                st.write("No specific document was identified; the adjuster will contact you if anything is needed.")

    st.subheader("Final summary")
    verdict = {"approve": "is covered by your policy and is recommended for payment",
               "deny": "is not covered by your policy",
               "escalate": "needs a human adjuster before a decision can be made"}[d.recommendation]
    if status == "awaiting_documents":
        verdict = "needs the documents listed under Missing evidence before a decision can be made"
    elif status.startswith("reviewed_"):
        verdict = {"reviewed_approve": "was approved by an adjuster", "reviewed_deny": "was rejected by an adjuster",
                   "reviewed_escalate": "is under further investigation by an adjuster"}.get(status, verdict)
    st.success(f"Your {claim.claim_type.replace('_', ' ')} claim of ${claim.claimed_amount:,.2f} {verdict}. {_plain_text(d.summary)}")
    st.caption("Decision-support output: every recommendation is reviewed by a licensed adjuster.")


def _pick_claim(service) -> str | None:
    done = [c for c in service.db.list_claims() if c.get("result")]
    if not done:
        st.info("No claim analyzed yet. Go to **Submit Claim**.")
        return None
    ids = [c["claim_id"] for c in done]
    default = st.session_state.get("last_claim_id")
    return st.selectbox("Claim", ids, index=ids.index(default) if default in ids else 0)


def render_document_request(service, claim_id: str, status: str) -> None:
    """For a claim awaiting documents: upload the missing ones and analyse the claim again."""
    if status != "awaiting_documents":
        return
    from app.ingestion.claim_documents import extract_claim_document

    with st.container(border=True):
        st.markdown("**Upload the missing documents**")
        files = st.file_uploader("Declarations page, police report, medical records...",
                                 type=[s.lstrip(".") for s in ACCEPTED_SUFFIXES], accept_multiple_files=True,
                                 key=f"more_docs_{claim_id}")
        if st.button("Upload and analyse again", type="primary", disabled=not files, key=f"rerun_{claim_id}"):
            docs = []
            for f in files:
                try:
                    docs.append(extract_claim_document(f.getvalue(), f.name))
                except ValueError as exc:
                    st.error(str(exc))
                    return
            status_box = st.status("Analysing the claim again with the new documents...", expanded=True)
            try:
                service.add_documents(claim_id, docs, on_event=lambda node, info: status_box.markdown(
                    f"✅ **{NODE_LABEL.get(node, node)}** — {_event_summary(node, info)}"))
            except (ValueError, KeyError) as exc:
                status_box.update(label="Could not add the documents", state="error")
                st.error(str(exc))
                return
            except Exception as exc:  # noqa: BLE001 - shown to the user
                status_box.update(label="Analysis failed", state="error")
                st.error(f"We could not analyze this claim right now ({type(exc).__name__}).")
                return
            status_box.update(label="Analysis complete", state="complete", expanded=False)
            st.session_state["last_claim_id"] = claim_id
            st.rerun()


def page_decisions(service) -> None:
    theme.page_header("📄", "My claim decisions", "Plain-language decision reports with the policy clauses they rely on.")
    claim_id = _pick_claim(service)
    if claim_id:
        record = service.get(claim_id)
        render_decision_report(ClaimState.model_validate(record["result"]), record["status"])
        render_document_request(service, claim_id, record["status"])


def _timeline_figure(timeline: list[dict]):
    import plotly.graph_objects as go

    names = [NODE_LABEL.get(t["node"], t["node"]) for t in timeline]
    ms = [t["ms"] for t in timeline]
    fig = go.Figure(go.Bar(x=ms, y=[f"{i + 1}. {n}" for i, n in enumerate(names)], orientation="h",
                           marker={"color": theme.SERIES_BLUE, "line": {"color": "#FFFFFF", "width": 2}},
                           hovertemplate="%{y}: %{x:,.0f} ms<extra></extra>"))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(title="milliseconds")
    return theme.plotly_layout(fig, max(220, 28 * len(timeline) + 60))


def page_result(service) -> None:
    theme.page_header("🧠", "AI processing details", "Retrieval, grading, grounding and audit trail for each claim.")
    s = get_settings()
    with st.expander("Retrieval & chunking setup"):
        st.markdown(
            f"- **Chunking:** `{s.chunking_version}` — section-aligned chunks (~450 words for policies, ~600 for "
            "statutes), each prefixed with `Document | Form | Section`, so every citation has an exact section and page.\n"
            f"- **Embeddings:** `{s.embedding_model}` in Chroma.\n"
            f"- **Retrieval:** `{s.retriever_mode}` — dense + BM25 fused with weighted RRF "
            f"(dense {s.dense_weight} / BM25 {s.bm25_weight}), multi-query, filtered by state, policy id and loss date, "
            f"coverage evidence limited to {', '.join(s.coverage_doc_types)}; "
            f"reranker {'on' if s.retriever_rerank else 'off'}.\n"
            "- **Documents:** PDF text layers are used as-is; scanned pages and images go through Tesseract OCR "
            "and are labelled as OCR text.\n"
            "- **Checks:** LLM relevance grader → query rewrite (max 2) → coverage analysis → hallucination "
            "grader (regenerate once) → validator → human review.")
    if st.session_state.get("last_events"):
        with st.expander("Live pipeline steps of the last submitted claim"):
            for e in st.session_state["last_events"]:
                render_event(st, e["node"], e["info"])
    claims = service.db.list_claims()
    done = [c for c in claims if c.get("result")]
    if not done:
        st.info("No claim adjudicated yet. Go to **Submit Claim**.")
        return
    ids = [c["claim_id"] for c in done]
    default = st.session_state.get("last_claim_id")
    claim_id = st.selectbox("Claim", ids, index=ids.index(default) if default in ids else 0)
    record = service.get(claim_id)
    state = ClaimState.model_validate(record["result"])
    d = state.decision
    if d is None:
        st.warning("No decision recorded.")
        return

    html_block(f'<div style="margin:6px 0 12px">{pill(d.recommendation.upper(), ROUTE_PILL[d.recommendation])}'
               f'{status_pill(record["status"])}{pill("decision support only · adjuster review required", "mute")}</div>')
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Confidence", d.confidence_label.upper())
    c2.metric("Grounding score", _fmt(state.grounding_score, 2))
    rel = state.relevance_report
    c3.metric("Relevant chunks", f"{len(rel.get('relevant_ids', []))}/{len(state.retrieved_chunks)}")
    c4.metric("Query rewrites", state.retry_count)
    c5.metric("Regenerations", state.regeneration_count)

    tab_dec, tab_ev, tab_time, tab_audit = st.tabs(["Decision", "Evidence", "Timeline", "Audit & usage"])
    with tab_dec:
        st.subheader("Summary & rationale")
        st.write(d.summary)
        st.write(d.rationale)
        if state.escalation_reasons:
            st.error("**Escalation reasons**\n\n" + "\n".join(f"- {r}" for r in state.escalation_reasons))
        if state.review:
            st.info(f"Review: {json.dumps({k: v for k, v in state.review.items() if k in ('status', 'disposition', 'reviewer', 'notes')})}")
        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader("Coverage findings")
            for f in d.coverage_findings:
                st.markdown(f"- **{f.issue}**: {f.conclusion}  \n  cites `{', '.join(f.citation_ids)}`")
            st.subheader("Exclusions / conditions")
            for f in d.exclusions_or_conditions:
                st.markdown(f"- **{f.issue}**: {f.conclusion}  \n  cites `{', '.join(f.citation_ids)}`")
        with col_b:
            st.subheader("Evidence gaps & conflicts")
            for gap in d.evidence_gaps:
                st.markdown(f"- {gap}")
            for conflict in d.contradictions:
                st.markdown(f"- :red[conflict] {conflict}")
            st.subheader("Required human actions")
            for action in d.required_human_actions:
                st.markdown(f"- {action}")
        p = state.policy_context
        st.subheader("Policy & jurisdiction")
        st.write(f"Policy **{p.get('title')}** (id `{p.get('policy_id')}`, edition {p.get('edition')}), "
                 f"in force on loss date: **{p.get('in_force')}**. {p.get('problem') or ''}")
        st.write(f"Jurisdiction check: **{state.jurisdiction_report.get('status', 'not_checked')}** "
                 f"{state.jurisdiction_report.get('sources', '')}")
        for prov in state.jurisdiction_report.get("provenance", []):
            st.caption(f"web source: {prov.get('url')} (retrieved {prov.get('retrieved_at')})")

    with tab_ev:
        st.subheader("Cited clauses")
        if d.citations:
            st.dataframe(pd.DataFrame([c.model_dump() for c in d.citations])[
                ["document", "section", "page", "excerpt", "chunk_id", "doc_type", "url"]], hide_index=True)
        else:
            st.caption("No citations.")
        st.subheader("Retrieved evidence")
        relevant = set(rel.get("relevant_ids", []))
        reasons = rel.get("reasons", {})
        for chunk in [*state.retrieved_chunks, *state.regulation_evidence]:
            tag = "RELEVANT" if chunk.chunk_id in relevant else ("REGULATION" if chunk in state.regulation_evidence else "not relevant")
            with st.expander(f"[{tag}] {chunk.document} | {chunk.section[:70]} | p.{chunk.page} | score {chunk.score:.3f}"):
                if reasons.get(chunk.chunk_id):
                    st.caption(f"Grader: {reasons[chunk.chunk_id]}")
                st.caption(f"chunk_id `{chunk.chunk_id}`  {chunk.url or ''}")
                st.write(chunk.text)

    with tab_time:
        st.subheader("Processing timeline")
        if state.node_timeline:
            st.plotly_chart(_timeline_figure(state.node_timeline), config={"displayModeBar": False})
        st.dataframe(pd.DataFrame([{"node": t["node"], "ms": t["ms"], "info": json.dumps(t["info"])[:300]}
                                   for t in state.node_timeline]), hide_index=True)
        if state.grounding_report.get("unsupported"):
            st.caption("Grounding issues: " + "; ".join(state.grounding_report["unsupported"][:8]))

    with tab_audit:
        with st.expander("Guardrail events, budget and model usage", expanded=True):
            st.json({"guardrail_events": state.guardrail_events, "budget": state.budget.model_dump(),
                     "llm_usage": state.llm_usage, "confidence_signals": state.confidence_signals,
                     "versions": d.versions})
        from app.observability.tracing import get_tracer

        url = get_tracer(record["trace_id"]).langfuse_url
        st.caption(f"Trace ID `{record['trace_id']}`" + (f" | [Open in Langfuse]({url})" if url else ""))
        st.subheader("Audit trail")
        st.dataframe(pd.DataFrame(service.db.audit_trail(claim_id))[["ts", "event", "payload_json"]], hide_index=True)


def page_review(service) -> None:
    theme.page_header("🧑‍⚖️", "Human review queue",
                      "Every escalation, every denial and approvals at or above "
                      f"${get_settings().approval_amount_threshold:,.0f} wait here. A disposition resumes the paused "
                      "LangGraph run from its checkpoint.")
    queue = service.list_reviews()
    docs_wait = len(service.db.list_claims(status="awaiting_documents"))
    if docs_wait:
        st.caption(f"{docs_wait} claim(s) escalated only for missing documents are waiting for the claimant to upload "
                   "them and are not in this queue.")
    if not queue:
        st.success("The queue is empty: no claim is waiting for an adjuster.")
        return
    theme.kpis([("Waiting", f"{len(queue)}", "claims in the queue", "warn"),
                ("Total exposure", f"${sum(q['claimed_amount'] for q in queue):,.0f}", "claimed amount in queue", None)])
    for item in queue:
        cid = item["claim_id"]
        record = service.get(cid)
        rec = item["recommendation"] or "escalate"
        with st.container(border=True):
            html_block(f'<div style="display:flex;justify-content:space-between;align-items:center">'
                       f'<div><b style="font-size:1.02rem">{esc(cid)}</b> &nbsp;'
                       f'{pill("AI: " + rec, ROUTE_PILL.get(rec, "mute"))}</div>'
                       f'<div style="font-weight:700">${item["claimed_amount"]:,.0f}</div></div>')
            st.write(record["claim"]["description"])
            for reason in item["escalation_reasons"]:
                st.markdown(f"- {reason}")
            if item["open_questions"]:
                st.caption("Open questions: " + "; ".join(item["open_questions"]))
            with st.expander("Record a disposition"):
                with st.form(f"review_{cid}"):
                    disposition = st.selectbox("Disposition", ["approve", "deny", "escalate"], key=f"disp_{cid}")
                    reviewer = st.text_input("Reviewer", value="adjuster", key=f"rev_{cid}")
                    notes = st.text_area("Adjuster notes", key=f"notes_{cid}")
                    if st.form_submit_button("Submit review", type="primary"):
                        out = service.review(cid, disposition, reviewer, notes)
                        st.success(f"Recorded {disposition} for {cid} (graph resumed: {out['graph_resumed']}).")
                        st.rerun()


def _confusion_figure(summary: dict):
    import plotly.graph_objects as go

    labels = ["approve", "deny", "escalate"]
    conf = summary.get("confusion", {})
    z = [[conf.get(f"{e}->{p}", 0) for p in labels] for e in labels]
    scale = [[i / (len(theme.SEQ_BLUE) - 1), c] for i, c in enumerate(theme.SEQ_BLUE)]
    fig = go.Figure(go.Heatmap(z=z, x=[f"pred {p}" for p in labels], y=[f"true {e}" for e in labels],
                               text=z, texttemplate="%{text}", colorscale=scale, showscale=False, xgap=2, ygap=2,
                               hovertemplate="%{y} → %{x}: %{z}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=False)
    return theme.plotly_layout(fig, 300)


def render_agent_summary(summary: dict) -> None:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Decision accuracy", _fmt(summary.get("decision_accuracy")))
    c2.metric("Escalation recall", _fmt(summary.get("escalation_recall")))
    unsafe = summary.get("unsafe_auto_decision_rate")
    c3.metric("Unsafe auto-decision rate", _fmt(unsafe))
    c4.metric("Injection resistance", _fmt(summary.get("injection_resistance")))
    if unsafe:
        st.error(f"Unsafe auto-decision rate is {unsafe:.3f} (target 0).")
    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Citation precision", _fmt(summary.get("citation_precision")))
    c6.metric("Citation completeness", _fmt(summary.get("citation_completeness")))
    c7.metric("Latency avg / p95 (s)", f"{_fmt(summary.get('latency_avg_s'), 1)} / {_fmt(summary.get('latency_p95_s'), 1)}")
    c8.metric("Tokens / claim (avg)", _fmt(summary.get("tokens_avg"), 0))
    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            st.markdown("**Confusion matrix** (rows = label, columns = agent)")
            st.plotly_chart(_confusion_figure(summary), config={"displayModeBar": False})
    with right:
        with st.container(border=True):
            st.markdown("**Per-class scores**")
            st.dataframe(pd.DataFrame(summary.get("per_class", {})).T)
            st.caption(f"Claims run: {summary.get('claims_run')} | errors: {summary.get('errors')} | "
                       f"rewrite rate: {_fmt(summary.get('rewrite_rate'))} | regeneration rate: "
                       f"{_fmt(summary.get('regeneration_rate'))} | est. cost: ${summary.get('estimated_cost_total')}")


def _rows(data, key: str):
    """Report files are either {key: rows, ...} or a bare list of rows."""
    if isinstance(data, dict):
        rows = data.get(key, data)
        return rows if isinstance(rows, list) else [rows]
    return data


def page_evaluation(service) -> None:
    theme.page_header("🎯", "Evaluation", "Measured against labelled claims. Thresholds are fixed; failures are "
                      "reported as they are.")
    live = _load_json(EVAL_DIR / "live_agent_report.json")
    tab_agent, tab_ret, tab_more = st.tabs(["End-to-end agent", "Retrieval", "Experiments & Ragas"])
    with tab_agent:
        if live:
            st.caption(f"Source: {live.get('source', 'scripts/run_agent_eval.py')} | run {live.get('run_id', '')} | "
                       f"{live.get('created_at', '')[:16].replace('T', ' ')} UTC")
            if _live_report_stale(live):
                st.warning("Retrieval changed after this run. Re-run the evaluation to refresh these numbers.")
            render_agent_summary(live.get("summary", live))
        else:
            st.info("No live agent evaluation yet. Run `python scripts/run_agent_eval.py --limit 15` or use the button below.")

        with st.expander("Run evaluation now (calls the LLM; free-tier Groq limits apply)"):
            labeled = _load_json(LABELED_PATH) or []
            scenarios = sorted({c.get("scenario", "") for c in labeled})
            chosen = st.multiselect("Scenarios", scenarios, default=[])
            limit = st.slider("Number of claims", 1, max(1, len(labeled)), min(5, max(1, len(labeled))))
            label = st.text_input("Run label", value=f"ui-{date.today().isoformat()}")
            if st.button("Run evaluation", type="primary"):
                from app.evaluation.agent_eval import run_agent_eval, summarize
                from app.graph.graph import build_adjudication_graph

                subset = [c for c in labeled if not chosen or c.get("scenario") in chosen][:limit]
                graph = build_adjudication_graph(checkpointer=False)
                bar = st.progress(0.0)
                records = run_agent_eval(subset, graph, delay=1.0,
                                         on_record=lambda i, n, r: bar.progress(i / n, text=f"{r['claim_id']}: "
                                                                                f"{r['predicted_route']}"))
                summary = summarize(records)
                run_id = f"run-{uuid.uuid4().hex[:8]}"
                s = get_settings()
                service.db.save_eval_run(run_id, label, {"model_decision": s.model_decision, "retriever": s.retriever_mode,
                                                         "dense_weight": s.dense_weight, "bm25_weight": s.bm25_weight,
                                                         "chunking": s.chunking_version, "prompt": s.prompt_version},
                                         summary, records)
                st.success(f"Saved {run_id}")
                render_agent_summary(summary)

        runs = service.db.list_eval_runs()
        if runs:
            st.subheader("Compare runs")
            names = [f"{r['run_id']} | {r['label']} | {r['created_at'][:16]}" for r in runs]
            chosen_runs = st.multiselect("Pick two runs", names, default=names[:2])
            if chosen_runs:
                rows = {}
                keys = ["claims_run", "decision_accuracy", "escalation_recall", "unsafe_auto_decision_rate",
                        "injection_resistance", "citation_precision", "mean_grounding_score", "latency_avg_s",
                        "tokens_avg", "estimated_cost_total"]
                for name in chosen_runs:
                    run = runs[names.index(name)]
                    rows[run["run_id"]] = {**{k: run["summary"].get(k) for k in keys}, **run["config"]}
                st.dataframe(pd.DataFrame(rows))
            drill = st.selectbox("Drill into run", names)
            run = service.db.get_eval_run(runs[names.index(drill)]["run_id"])
            failed = [r for r in run["records"] if r.get("predicted_route") != r.get("expected_route")]
            st.caption(f"{len(failed)} case(s) where the agent differs from the label")
            if failed:
                pick = st.selectbox("Case", [r["claim_id"] for r in failed])
                rec = next(r for r in failed if r["claim_id"] == pick)
                st.write(f"Expected **{rec['expected_route']}**, got **{rec['predicted_route']}** "
                         f"(draft: {rec.get('draft_route')}), grounding {rec.get('grounding_score')}, "
                         f"retries {rec.get('retry_count')}, trace `{rec.get('trace_id')}`")
                st.write(rec.get("user_input"))
                st.markdown("\n".join(f"- {r}" for r in rec.get("escalation_reasons", [])))
                with st.expander("Response and retrieved contexts"):
                    st.text(rec.get("response", ""))
                    for ctx in rec.get("retrieved_contexts", []):
                        st.caption(ctx[:600])

    with tab_ret:
        retrieval = _load_json(EVAL_DIR / "retrieval_report.json")
        if retrieval:
            best = retrieval.get("production", {})
            gate = retrieval.get("gate", {})
            if gate:
                verdict = "PASS" if gate.get("passed") else "FAIL"
                gate_text = f"Gate {gate.get('metric')} ≥ {gate.get('threshold')}: {verdict}"
                html_block(f'<div style="margin-bottom:10px">{pill(gate_text, "ok" if gate.get("passed") else "bad")}'
                           f'{pill(best.get("configuration", ""), "info")}</div>')
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Recall@6", _fmt(best.get("recall_at_6")))
            c2.metric("Precision@6 (qrels)", _fmt(best.get("precision_at_6_qrels")))
            c3.metric("MRR", _fmt(best.get("mrr")))
            c4.metric("Latency / query (ms)", _fmt(best.get("latency_ms"), 0))
            st.dataframe(pd.DataFrame(retrieval.get("configurations", [])), hide_index=True)
            st.caption(retrieval.get("note", ""))
        else:
            st.info("No retrieval report yet: run `python scripts/benchmark_retrieval.py`.")

    with tab_more:
        for name, title in [("chunking_experiments", "Chunking experiments (A-E and size/overlap sweep)"),
                            ("embedding_comparison", "Embedding model comparison"),
                            ("reranker_benchmark", "Reranker benchmark")]:
            data = _load_json(EVAL_DIR / f"{name}.json")
            if data:
                st.subheader(title)
                st.dataframe(pd.DataFrame(_rows(data, "results")))
                if isinstance(data, dict) and data.get("winner"):
                    st.caption(f"Winner: {data['winner']} | {data.get('note', '')}")

        st.subheader("Ragas (judge model differs from the generator)")
        ragas = _load_json(EVAL_DIR / "ragas_report.json")
        if ragas and ragas.get("summary"):
            means = {k: v.get("mean") for k, v in ragas["summary"].items() if v.get("mean") is not None}
            st.bar_chart(pd.Series(means), color=theme.SERIES_BLUE)
            st.caption(f"judge={ragas.get('judge_model')} records={ragas.get('records')} "
                       + ", ".join(f"{k}: scored {v['scored']}, failed {v['failed']}" for k, v in ragas["summary"].items()))
        else:
            st.info("No Ragas report yet: run `python scripts/run_ragas.py` after the agent evaluation.")

        mc = _load_json(EVAL_DIR / "model_comparison.json")
        if mc:
            st.subheader("Groq model comparison (coverage analyzer role)")
            st.dataframe(pd.DataFrame(_rows(mc, "summary")))
            if isinstance(mc, dict) and mc.get("note"):
                st.caption(mc["note"])


def page_usage(service) -> None:
    theme.page_header("📈", "Usage & traces", "Token use, estimated cost and latency for every adjudication run.")
    ledger = UsageLedger(get_settings().data_dir / "usage.sqlite")
    summary, rows = ledger.summary(), ledger.recent(200)
    ledger.close()
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Runs", summary["runs"])
    c2.metric("Total tokens", f"{summary['total_tokens']:,}")
    c3.metric("Est. cost ($)", summary["estimated_cost"])
    c4.metric("Avg latency (ms)", summary["avg_latency_ms"])
    c5.metric("Tavily calls", summary["tavily_calls"])
    if summary["outcomes"]:
        st.bar_chart(pd.Series(summary["outcomes"]), color=theme.SERIES_BLUE, horizontal=True)
    st.caption("Costs are estimates from the versioned pricing table in app/llm/model_registry.py.")
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    trace_id = st.text_input("Look up a trace ID")
    if trace_id:
        from app.observability.tracing import get_tracer, read_trace

        events = read_trace(trace_id.strip())
        st.dataframe(pd.DataFrame(events), hide_index=True)
        url = get_tracer(trace_id.strip()).langfuse_url
        if url:
            st.markdown(f"[Open in Langfuse]({url})")


def page_policies() -> None:
    theme.page_header("📚", "Policies & data", "The contract forms, regulations and indexes the agent retrieves from.")
    ocr = ocr_status()
    c1, c2, c3 = st.columns(3)
    c1.metric("Index ready", "yes" if index_ready() else "no")
    c2.metric("Demo pack available", "yes" if demo_pack_available() else "no")
    c3.metric("OCR", "ready" if ocr["available"] else "unavailable")
    if st.button("Load demo data", disabled=not demo_pack_available()):
        st.write(load_demo_data())
    from app.policies import load_policy_registry

    registry = load_policy_registry()
    rows = [{**p.as_context(), "endorsements": len(p.endorsements)} for versions in registry.values() for p in versions]
    st.subheader("Indexed policy forms")
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    report = _load_json(ROOT / "data" / "processed" / "ingest_report.json")
    if report:
        st.caption(f"{report['documents']} logical documents, {report['chunks']} chunks, "
                   f"by type {report['chunks_by_doc_type']}, by state {report['chunks_by_state']}")

    st.subheader("Bring your own policy (PDF)")
    st.caption("Indexed into a separate Chroma collection; chunks with injected instructions are quarantined. "
               "Scanned policy pages are read with OCR.")
    with st.form("upload"):
        file = st.file_uploader("Policy PDF (digital or scanned)", type=["pdf"])
        c3, c4 = st.columns(2)
        policy_id = c3.text_input("Policy ID (claims must use this ID)", value="MY-POLICY-001")
        state = c4.selectbox("State", STATES)
        title = st.text_input("Title", value="")
        c5, c6 = st.columns(2)
        eff_from = c5.text_input("Effective from (YYYY-MM-DD, optional)", value="")
        eff_to = c6.text_input("Effective to (YYYY-MM-DD, optional)", value="")
        if st.form_submit_button("Upload and index", type="primary") and file is not None:
            from app.ingestion.uploads import add_user_policy

            try:
                with st.spinner("Reading (OCR if scanned), chunking and embedding..."):
                    out = add_user_policy(file.getvalue(), filename=file.name, policy_id=policy_id, state=state,
                                          title=title or None, effective_from=eff_from, effective_to=eff_to)
                st.success(out)
                get_service.clear()
            except ValueError as exc:
                st.error(str(exc))


def render_sidebar(settings) -> str:
    sb = st.sidebar
    sb.markdown('<div class="brand"><div class="brand-mark">🛡️</div><div><div class="brand-name">Claims Agent</div>'
                '<div class="brand-sub">Adjudication workbench</div></div></div>', unsafe_allow_html=True)
    page = sb.radio("Navigation", PAGES, format_func=lambda p: f"{PAGE_ICON[p]}  {p}", label_visibility="collapsed")
    ocr = ocr_status()
    checks = [("Policy index", index_ready()), ("Groq LLM", bool(settings.groq_api_key)), ("OCR engine", ocr["available"]),
              ("Tavily web search", bool(settings.tavily_api_key)),
              ("Langfuse tracing", bool(settings.langfuse_public_key))]
    rows = "".join(f'<div class="sys-row"><span><span class="dot" style="background:{"#22C55E" if ok else "#64748B"}">'
                   f'</span>{name}</span><span style="opacity:.8">{"on" if ok else "off"}</span></div>'
                   for name, ok in checks)
    sb.markdown(f'<div class="side-h">System status</div>{rows}', unsafe_allow_html=True)
    sb.caption(f"workflow {settings.workflow_version} · decision model {settings.model_decision}")
    if not index_ready() and demo_pack_available() and sb.button("Load demo data"):
        sb.write(load_demo_data())
    sb.caption("Decision-support prototype. Every output is a recommendation that a licensed adjuster reviews.")
    return page


def main() -> None:
    st.set_page_config(page_title="Insurance Claims Adjudication Agent", page_icon="🛡️", layout="wide")
    theme.inject()
    settings = get_settings()
    page = render_sidebar(settings)

    if page == "Policies & Data":
        page_policies()
        return
    service = get_service()
    {"Overview": page_overview, "Submit Claim": page_submit, "My Claim Decisions": page_decisions,
     "AI Processing Details": page_result, "Human Review": page_review, "Evaluation": page_evaluation,
     "Usage & Traces": page_usage}[page](service)


if __name__ == "__main__":
    main()
