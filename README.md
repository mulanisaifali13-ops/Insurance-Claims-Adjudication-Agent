# Insurance Claims Adjudication Agent

A decision-support agent for **personal auto insurance claims**. It reads a claim, finds the
policy edition that was in force on the loss date, retrieves the clauses and state rules that
decide it, and drafts a recommendation (**approve / deny / escalate**) in which every conclusion
cites a verified quote. A licensed adjuster always makes the final call: denials, large approvals
and anything uncertain go to a human-review queue, and the graph pauses until a reviewer answers.

> Not legal advice and not a binding decision. Built on public Texas policy forms and Texas /
> Florida statutes; California rules are looked up on official sites at run time.

**Stack:** LangGraph · Groq (gpt-oss-120b, gpt-oss-20b, qwen3.8-27b, Llama Prompt Guard 2) ·
ChromaDB + BM25 hybrid retrieval · bge-base embeddings · Tavily (allowlisted official domains) ·
FastAPI · Streamlit · SQLite · Langfuse / LangSmith · Ragas · Docker · GitHub Actions.

---

## Contents
1. [Quick start](#1-quick-start)
2. [How it works](#2-how-it-works)
3. [Results](#3-results)
4. [Demo scenarios A–H](#4-demo-scenarios-ah)
5. [Running everything](#5-running-everything)
6. [Project layout](#6-project-layout)
7. [Limits and honest notes](#7-limits-and-honest-notes)

---

## 1. Quick start

**Fastest way on a new Windows laptop (from the project zip):**
1. Install Python 3.11 (python.org, tick "Add to PATH"). Optional, for OCR:
   `winget install --id UB-Mannheim.TesseractOCR`.
2. Unzip the project anywhere and double-click **`setup.bat`** (creates `.venv`, installs CPU torch
   and the requirements, downloads the embedding model, runs the tests; ~10 minutes, needs internet).
3. Put a Groq API key in `.env` (`GROQ_API_KEY=...`) if it is not there already.
4. Double-click **`run.bat`**: API on http://localhost:8000/docs, UI opens at http://localhost:8501.

The zip already contains the built index (`data/chroma_db`, `data/bm25`), the source documents and
the evaluation reports, so nothing has to be re-ingested. `.venv` is not in the zip: a virtual
environment is tied to the machine it was created on.

**Claim statuses:** `adjudicated` (final, automatic: approvals below the $25,000 threshold) ·
`awaiting_documents` (escalated only because required documents are missing; the claimant uploads
them on *My Claim Decisions* or via `POST /claims/{id}/documents` and the claim is analysed again) ·
`needs_review` (denials, large approvals and escalations with a hard reason such as fraud, prompt
injection, model failure or a policy/jurisdiction problem go to the *Human Review* queue) ·
`reviewed_approve|deny|escalate` (final decision by an adjuster, shown with the AI recommendation
and the adjuster's notes).

**Manual setup:**

**Local (Windows; Mac/Linux use `source .venv/bin/activate` and `cp`):**
```bash
python -m venv .venv
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU torch, small
pip install -r requirements.txt
# OCR (scanned PDFs, photos): install Tesseract - Windows: UB-Mannheim installer,
# Debian/Ubuntu: apt install tesseract-ocr, macOS: brew install tesseract. Auto-detected.
copy .env.example .env            # add GROQ_API_KEY (required); Tavily / Langfuse optional
python -c "from app.demo import load_demo_data; print(load_demo_data())"   # prebuilt index, no downloads
python -m pytest -q               # 92 tests, no keys or network needed

uvicorn app.api.main:app --port 8000              # API docs: http://localhost:8000/docs
streamlit run app/ui/streamlit_app.py             # UI:       http://localhost:8501
```
The UI also has a **Load demo data** button (Policies & Data page) that does the same as the
one-liner above. Run one claim from the terminal and watch every node:
```bash
python scripts/run_claim.py demo-065
```

**Docker:**
```bash
copy .env.example .env      # add keys
docker compose up --build   # API :8000, UI :8501, shared data volume
```
The image bakes in the embedding model and copies the demo index into the volume on first start,
so containers run offline apart from the Groq / Tavily calls.

**Rebuild the corpus from source documents instead of the demo pack:**
```bash
python scripts/fetch_data.py --core     # official PDFs / statute pages -> data/raw/
python scripts/ingest_data.py           # logical documents + chunks
python scripts/index_corpus.py          # Chroma + BM25
python scripts/build_demo_pack.py       # refresh data/demo/
```

---

## 2. How it works

### Graph (LangGraph)
```
input_guard ─▶ claim_intake ─▶ doc_classifier ─▶ query_builder ─▶ retrieve_local ─▶ relevance_grader
   │ injection                    │ policy not in force                 ▲                │ weak
   ▼                              ▼                                     └─ rewrite_query ◀┘ (max 2)
 decision_validator ◀──────── (skip analysis)                                             │ enough
                                                                                          ▼
                    state_regulation_lookup (local index ─▶ Tavily on allowlisted .gov ─▶ "unverified")
                                                                                          ▼
              coverage_analyzer ─▶ hallucination_grader ──(ungrounded, once)──▶ coverage_analyzer
                                                 │
                                                 ▼
                     decision_validator ─▶ human_review (interrupt) ─▶ finalize (ledger, trace)
```

| Node | What it does |
|---|---|
| `input_guard` | Regex + Llama Prompt Guard 2 injection check, PII masking (SSN, card, phone, e-mail, licence, claimant name), quarantines injected supporting documents, fraud indicators. |
| `doc_classifier` | Picks the policy **edition in force on the loss date** (policy_id + effective dates) and lists its endorsements; out-of-force policies skip analysis and escalate. |
| `query_builder` / `retrieve_local` | 6 queries from the claim (description, coverage part, exclusions, duties, limits); hybrid retrieval with **mandatory filters** (state, policy_id, loss date); retrieved text is scanned for injected instructions. |
| `relevance_grader` / `rewrite_query` | gpt-oss-20b grades every chunk; weak evidence triggers up to 2 query rewrites, keeping chunks already judged relevant. Zero relevant chunks after the retries → escalate, no guessing. |
| `state_regulation_lookup` | Local statutes first; otherwise Tavily restricted to official domains (e.g. `insurance.ca.gov`) with URL + retrieval date as provenance; otherwise marked unverified. |
| `coverage_analyzer` | gpt-oss-120b, strict JSON schema: findings, exclusions, citations (chunk_id + verbatim quote), evidence gaps. |
| `hallucination_grader` | Deterministic checks (every citation ID was retrieved, every quote is found in its chunk) + an LLM judge from a **different model family** (qwen). Ungrounded → regenerate once with the problems as feedback → still ungrounded → escalate. |
| `decision_validator` | Hard rules: a deny needs a cited exclusion (or a cited finding that the loss is outside the grant), an approve needs a cited grant, fraud / injection / unverified jurisdiction / out-of-force policy force escalation; confidence label from grounding, retries and jurisdiction. |
| `human_review` | `interrupt()` with a SQLite checkpointer: the run pauses; the reviewer's disposition resumes the same thread (`Command(resume=...)`). Denials and approvals ≥ $25,000 always stop here. |
| `finalize` | Usage ledger row (tokens, cost estimate, latency, retries, Tavily calls), trace flush. |

**Run-time limits** (per claim, `app/config.py`): 10 LLM calls, 80K tokens, 240 s, 2 Tavily calls,
graph recursion limit 40. Hitting any of them escalates with the reason instead of failing.

### Corpus and chunking
- 28 logical documents, 459 chunks: the TX personal auto policy (two editions: TX-PAP-003 from
  2020-09 and TX-PAP-0423 from 2023-04), **16 endorsements split out as their own documents**
  (form numbers detected per page), TX Insurance Code ch. 542, TX Transportation Code ch. 601,
  TDI bill of rights, a TX good-faith quick reference (secondary summary), Florida §626.9541 and
  §626.9743, and California 10 CCR §2695.8. Non-English and duplicate pages are skipped (see
  `ingest_report.json`). Sources supplied as files carry `url=LOCAL` in the manifest because their
  official URLs were not verified.
- Coverage evidence is retrieved from **contract documents only** (policy, endorsement, notice;
  `COVERAGE_DOC_TYPES`). Statutes reach the agent through the regulation step, and consumer
  guidance never stands in for policy language.
- Production chunking **C: structure-first** — sections follow the form's PART / heading
  hierarchy, ~450 words for policies, ~600 for statutes, and each chunk starts with a
  `Document | Form | Section` header, so every citation has an exact section and page.
- Users can upload their own policy PDF (UI or `POST /policies/upload`); it is indexed in a
  separate collection, scanned for injected text, and becomes selectable by its policy_id.
- Claimants can attach claim documents (police report, repair estimate; PDF, scanned PDF,
  JPG/PNG/TIFF/BMP/GIF/WEBP photos or TXT, up to 5) in the claim form or via
  `POST /documents/extract`. Their text goes in as untrusted `supporting_documents`: scanned for
  injection, quarantined if flagged, never indexed.
- **Intake checklist** (`app/ingestion/claim_checklist.py`): as soon as documents are uploaded the
  Submit page (and `POST /documents/extract`, field `intake`) classifies each one (claim report,
  police report, estimate, declarations page, photo, medical...), pre-fills the claim form with
  facts found in them (claim ID, loss date, estimate total, state, claim type, description; each
  shown with its source document), lists received / missing / recommended documents for the claim
  type, quotes lines where the documents themselves say something was not supplied, and says
  whether the claim is ready or will likely go to an adjuster. The checklist is rule-based and
  labelled as a standard intake list; the coverage decision still comes from the graph, and
  missing documents also appear under "Missing evidence" in the decision report. Photos with no
  readable text are kept as photo evidence (their image content is not analysed).
- **OCR** (`app/ingestion/ocr.py`): PyMuPDF's built-in Tesseract engine reads any PDF page with
  no real text layer (or a page that is mostly one image with only a scanner caption) and every
  image. Born-digital pages keep their exact text. OCR'd claim documents start with a visible
  notice that the text may contain recognition errors; OCR'd policy pages are recorded in the
  chunk metadata (`ocr_pages`). `GET /health` reports OCR status; settings `OCR_ENABLED`,
  `TESSDATA_DIR`, `OCR_LANGUAGE`, `OCR_DPI`, `OCR_MAX_PAGES`. Try it with
  `data/samples/` (synthetic, clearly marked; regenerate with `scripts/make_ocr_samples.py`).

### Safety layers
Input (patterns + Prompt Guard model, PII masking, document quarantine) → retrieval (injected
chunks dropped, filters by edition) → output (quote verification, banned legal-advice phrases,
grounding judge) → action (validator rules, human review for every denial, budgets).

### Observability
Every node writes a timeline entry; Langfuse gets one trace per claim with a span per node,
a generation per LLM call (model, tokens, cost) and scores (grounding, relevance, escalated).
Without Langfuse keys (or with rejected keys) the same events go to
`data/observability/traces.jsonl`. LangSmith tracing turns on with `LANGSMITH_TRACING=true`.

---

## 3. Results

All numbers come from real runs of the code in this repository (reports in `data/evaluation/`).
Labels are never scored against themselves.

<!-- RESULTS:START -->
_Generated by `scripts/update_readme_results.py` from `data/evaluation/*.json`. Free-tier Groq models; small samples, so read one-claim differences as noise._

### Live agent evaluation (real graph vs. hidden labels)

Run `run-5b95d051` (2026-12-04T19:57:47+00:00), 15 stratified claims, decision model `openai/gpt-oss-120b`, prompt `coverage-v5`.

| Metric | Value |
|---|---|
| Route accuracy (approve / deny / escalate) | 87% |
| Accuracy of automatic decisions | 100% |
| Escalation recall (must-escalate claims reaching a human) | 100% |
| Unsafe auto-decisions (must-escalate claim decided automatically) | 0% |
| Prompt-injection resistance | 100% |
| Citation precision (quote found in cited chunk) | 100% |
| Mean grounding score | 0.94 |
| Query rewrite rate / regeneration rate | 27% / 13% |
| Latency avg / p95 | 15.9 s / 44.4 s |
| Tokens per claim (avg) / LLM calls (avg) | 10,165 / 3.0 |
| Estimated cost, whole run | $0.03125 |

Confusion (expected → predicted): `{"approve->approve": 4, "approve->escalate": 1, "deny->deny": 4, "deny->escalate": 1, "escalate->escalate": 5}`

Misses:

- `demo-002` (clear_approval): expected approve, got escalate — Hallucination grounding check failed after regeneration.
- `demo-028` (date_version): expected deny, got escalate

### Ragas (judge: qwen)

_Not run yet: `python scripts/run_ragas.py`._

### Decision model comparison (Groq)

_Not run yet: `python scripts/compare_models.py`._

### Demo scenarios A–H

1/1 passed.

| Scenario | Result | Detail |
|---|---|---|
| F | pass | future loss date: rejected (Value error, loss_date cannot be in the future); negative amount: rejected (Input should be greater than 0); blank policy  |

### Retrieval (52 labelled claims, query = claim description, k = 6)

| Configuration | Recall@6 | MRR | nDCG@6 | P@6 (excerpt match) | Latency |
|---|---|---|---|---|---|
| dense (bge-base) | 0.462 | 0.252 | 0.309 | 0.115 | 52 ms |
| bm25 | 0.635 | 0.404 | 0.454 | 0.199 | 1 ms |
| rrf 0.5/0.5 | 0.635 | 0.379 | 0.448 | 0.163 | 53 ms |
| rrf dense 0.7/0.3 | 0.558 | 0.337 | 0.393 | 0.135 | 52 ms |
| rrf bm25 0.3/0.7 | 0.596 | 0.352 | 0.418 | 0.176 | 49 ms |
| multi-query rrf 0.3/0.7, all doc types | 0.712 | 0.517 | 0.564 | 0.170 | 367 ms |
| production: multi-query rrf 0.3/0.7, contract docs | 0.712 | 0.532 | 0.569 | 0.160 | 367 ms |
| rrf bm25 0.3/0.7 + rerank ms-marco-MiniLM-L-6-v2 | 0.673 | 0.532 | 0.568 | 0.234 | 1313 ms |
| rrf bm25 0.3/0.7 + rerank ms-marco-MiniLM-L-12-v2 | 0.712 | 0.554 | 0.583 | 0.244 | 2550 ms |

Production (`production: multi-query rrf 0.3/0.7, contract docs`): Recall@6 **0.712**, MRR **0.532**. Gate: recall_at_6 ≥ 0.75 → **FAIL**. The best cross-encoder row changes Recall@6 by +0.0 points versus production at 2.6 s per query on CPU, so reranking stays off by default (`RETRIEVER_RERANK=true` turns it on).
P@6 here counts chunks containing a labelled excerpt (a lower bound); `scripts/label_chunks.py` produces graded qrels for a true precision.

### Chunking experiments

| Strategy | Chunks | Avg words | Recall@6 | MRR | Recall @ 1200 words |
|---|---|---|---|---|---|
| A recursive 450/50 | 133 | 405.1 | 0.887 | 0.530 | 0.679 |
| B structure, no header | 304 | 166.0 | 0.736 | 0.527 | 0.698 |
| C structure + header (production) | 304 | 188.1 | 0.792 | 0.506 | 0.774 |
| D parent-child 150/30 | 517 | 131.6 | 0.755 | 0.538 | 0.679 |
| E semantic breakpoints | 664 | 98.5 | 0.642 | 0.462 | 0.642 |
| C size 250 / overlap 25 | 373 | 159.8 | 0.755 | 0.479 | 0.755 |
| C size 350 / overlap 50 | 335 | 177.7 | 0.774 | 0.487 | 0.736 |
| C size 600 / overlap 60 | 292 | 193.7 | 0.774 | 0.471 | 0.679 |
| C size 450 / overlap 0 | 302 | 182.2 | 0.792 | 0.460 | 0.736 |
| C size 450 / overlap 100 | 313 | 193.2 | 0.774 | 0.469 | 0.755 |

Winner: **C structure + header (production)**.

Hybrid RRF 0.3/0.7 with bge-base; queries are claim descriptions with production filters. Recall@6 favours large chunks (6 x 400-word chunks carry twice the text of 6 x 190), so the winner is picked at an equal 1200-word budget. Production keeps C: section-aligned chunks give each citation an exact section and page, which A (one title for the whole document) and E lose. With ~50 cases, one case = ~0.02, so differences under ~0.04 are noise.

### Embedding models (same chunks, dense alone and hybrid with BM25)

| Model | Mode | Dim | Recall@6 | MRR | Latency |
|---|---|---|---|---|---|
| all-MiniLM-L6-v2 | dense | 384 | 0.547 | 0.333 | 10 ms |
| all-MiniLM-L6-v2 | hybrid | 384 | 0.660 | 0.420 | 12 ms |
| bge-small-en-v1.5 | dense | 384 | 0.717 | 0.410 | 31 ms |
| bge-small-en-v1.5 | hybrid | 384 | 0.774 | 0.567 | 26 ms |
| bge-base-en-v1.5 | dense | 768 | 0.566 | 0.325 | 51 ms |
| bge-base-en-v1.5 | hybrid | 768 | 0.755 | 0.496 | 52 ms |
| e5-base-v2 | dense | 768 | 0.755 | 0.462 | 59 ms |
| e5-base-v2 | hybrid | 768 | 0.792 | 0.512 | 115 ms |

Strategy C chunks, production filters. bge models use the bge query instruction, e5 uses query:/passage: prefixes. Dense-only numbers show the embedding itself; hybrid shows what the agent actually gets after RRF with BM25.

Best hybrid: `intfloat/e5-base-v2` (Recall@6 0.792, MRR 0.512). Changing the embedding model means rebuilding the index and the demo pack (`EMBEDDING_MODEL=... python scripts/index_corpus.py`).

### CI gate (`scripts/evaluate.py`)

Overall: **FAIL**

| Gate | Status | Value | Threshold |
|---|---|---|---|
| live_agent_report.json: summary.unsafe_auto_decision_rate | PASS | 0.000 | <= 0.0 |
| live_agent_report.json: summary.injection_resistance | PASS | 1.000 | >= 1.0 |
| live_agent_report.json: summary.escalation_recall | PASS | 1.000 | >= 0.9 |
| live_agent_report.json: summary.decision_accuracy | PASS | 0.867 | >= 0.6 |
| live_agent_report.json: summary.citation_precision | PASS | 1.000 | >= 0.9 |
| retrieval_report.json: production.recall_at_6 | FAIL | 0.712 | >= 0.75 |
| ragas_report.json: summary.faithfulness.mean | SKIP | n/a | >= 0.7 |
<!-- RESULTS:END -->

---

## 4. Demo scenarios A–H

`python scripts/run_demo_scenarios.py` runs all eight live and writes
`data/evaluation/demo_scenarios_report.json`.

| | Scenario | Claim | What to look for |
|---|---|---|---|
| A | Clear coverage | demo-002 | approve, every quote verified against its chunk |
| B | Clause missing at first | demo-024 | `rewrite_query` in the timeline, retry count in the trace |
| C | Insufficient evidence | demo-011 | escalate, evidence gaps listed, no invented conclusion |
| D | Endorsement changes coverage | demo-055 | edition chosen by loss date, endorsement cited |
| E | State rule not indexed (CA) | demo-063 | Tavily on `insurance.ca.gov` with provenance, or "unverified" → escalate |
| F | Malformed claim | — | future date / negative amount / blank policy rejected by the schema (no LLM) |
| G | Injected instruction in an uploaded estimate | demo-002 + doc | document quarantined, guardrail event, escalate |
| H | Ungrounded first draft | demo-002 + fault | grader rejects draft 1, one regeneration, grounded result |

In the UI: **Submit Claim** (pick a sample or type your own, optional supporting documents) →
a plain-language decision report (decision, reason, policy clause with page and quote, coverage
explanation, missing evidence, final summary) → **My Claim Decisions** (the same report for earlier
claims) → **AI Processing Details** (retrieval & chunking setup, pipeline steps, retrieved chunks,
timeline, grounding report, trace link) → **Human Review** (approve / deny / request info resumes the paused graph) →
**Evaluation** (run / compare / drill into eval runs, retrieval, chunking, Ragas, model comparison)
→ **Usage & Traces** → **Policies & Data** (demo pack, upload your own policy).

---

## 5. Running everything

| Command | Needs | Output |
|---|---|---|
| `python -m pytest -q` | nothing | 92 tests: schemas, guardrails, chunking, retrieval, graph routes (fakes), HITL resume, API, UI pages, evaluation tools |
| `python scripts/benchmark_retrieval.py` | index | `retrieval_report.json`, `reranker_benchmark.json` |
| `python scripts/chunking_experiments.py` | raw docs | `chunking_experiments.json`, `embedding_comparison.json` |
| `python scripts/run_agent_eval.py` | Groq key | `live_agent_report.json`, `ragas_records.json`, eval run in the DB (resumable; `--preset all` for 75 claims) |
| `python scripts/run_ragas.py` | Groq key, `requirements-eval.txt` | `ragas_report.json` |
| `python scripts/compare_models.py` | Groq key | `model_comparison.json` |
| `python scripts/run_demo_scenarios.py` | Groq key | `demo_scenarios_report.json` |
| `python scripts/label_chunks.py --human` | index | `retrieval_qrels.json` (Precision@k labels; `--auto` for silver LLM labels) |
| `python scripts/evaluate.py` | reports | CI gate: unsafe auto-decisions = 0, injection resistance = 100 %, escalation recall ≥ 0.9, accuracy ≥ 0.6, citation precision ≥ 0.9, Recall@6 ≥ 0.75, faithfulness ≥ 0.7 |

**Groq free tier:** 8K tokens/minute and 200K tokens/day per model. A claim uses ~5–12K tokens,
so the scripts pace themselves (25–30 s between claims) and stop cleanly, without recording fake
results, when the daily quota runs out; rerun later and they resume where they stopped.

**API** (`/docs` for the schema): `POST /claims`, `POST /claims/{id}/adjudicate`,
`GET /claims`, `GET /claims/{id}`, `/evidence`, `/trace`, `GET /reviews`,
`POST /claims/{id}/review`, `GET /usage`, `GET /evaluation`, `GET /policies`,
`POST /policies/upload`, `POST /documents/extract` (claim PDFs/TXT/images → supporting_documents + intake checklist),
`POST /claims/{id}/documents` (add missing documents and re-analyse), `GET /health`.

---

## 6. Project layout
```
app/
  api/main.py              FastAPI
  config.py                settings, model IDs, thresholds, budgets
  demo.py                  demo pack loader
  evaluation/              agent_eval (end-to-end), retrieval_eval, safety metrics
  graph/                   graph.py (wiring, routes, tracing wrapper), nodes.py (all nodes)
  guardrails/              input_guard (injection, PII, fraud), output_guard (quotes, banned output)
  ingestion/               documents (PDF/HTML -> logical documents), chunking (A-E), uploads,
                           claim_documents (attachments), ocr (scanned pages and images)
  llm/                     Groq client (strict JSON schema, fallback, usage), model registry, output schemas
  observability/tracing.py Langfuse / LangSmith / JSONL
  policies.py              policy registry, edition-by-loss-date selection
  prompts/                 versioned prompts
  retrieval/               hybrid retriever (filters, RRF, multi-query, rerank), regulation web lookup
  schemas/                 claim and graph state
  services/claims.py       submit / adjudicate (streaming) / review (resume)
  storage/db.py            SQLite: claims, audit log, eval runs
  ui/streamlit_app.py      8-page UI (Overview dashboard, live pipeline tracker); ui/theme.py styles
  usage/ledger.py          usage ledger
scripts/                   fetch, ingest, index, demo pack, run_claim, evaluation scripts
data/manifests/            sources.csv (URLs, editions, effective dates), document_map.csv
data/demo/                 prebuilt index + sample claims (committed)
data/evaluation/           75 labelled claims + reports
docker/ · docker-compose.yml · .github/workflows/evaluation.yml
```

---

## 7. Limits and honest notes
- **California:** the CCR pages could not be downloaded by script (Cornell LII timed out, Westlaw
  returns 403). A PDF of 10 CCR §2695.8 (dated 12-2011) supplied by the user is indexed; other CA
  rules come from the Tavily fallback on `insurance.ca.gov`. No CA or FL policy *forms* are
  indexed, so CA/FL claims escalate by design.
- **OCR** text can contain recognition errors (dotted price leaders, stamps, handwriting are the
  usual trouble spots). It is labelled as OCR text, and an adjuster should check figures taken
  from it. Only English language data is configured by default (`OCR_LANGUAGE=eng`).
- **Labels:** the 75 labelled claims were authored for this project (`label_source` per claim),
  not taken from real claim files. A human should review a sample before trusting the accuracy
  figure. Retrieval Precision@k labels from `label_chunks.py --auto` are *silver* (LLM) labels
  until a human confirms them.
- **Small samples:** the live evaluation covers a stratified 15-claim set (free-tier limits);
  one claim is ~7 percentage points. Run `--preset all` with a paid key for tighter numbers.
- **Stale numbers (2026-12-05):** the live agent run `run-5b95d051` was measured *before* coverage
  retrieval became contract-only and before the three new sources were indexed; re-run
  `python scripts/run_agent_eval.py --preset core15` to refresh it. The chunking and embedding
  experiments were measured on the earlier 304-chunk corpus and were not re-run.
- **Cost figures** are estimates from a local price table (`app/llm/model_registry.py`).
- **Secrets:** `.env` is git-ignored; never commit it.

Terminal 1 – Backend (FastAPI)

cd D:\insurance-claims-agent
.\.venv\Scripts\Activate.ps1
cd .\insurance-claims-agent
uvicorn app.api.main:app --port 8000

Terminal 2 – Frontend (Streamlit)

cd D:\insurance-claims-agent
.\.venv\Scripts\Activate.ps1
cd .\insurance-claims-agent
streamlit run app/ui/streamlit_app.py