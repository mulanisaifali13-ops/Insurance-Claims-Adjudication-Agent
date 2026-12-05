# Project Audit — Insurance Claims Adjudication Agent (Phase 0)

Date: 2026-12-05. Read-only audit. No project code was changed for this report.
Every number below comes from a file in `data/evaluation/` or a command run on this date.

## 1. Existing implementation

| Layer | What exists | Where |
|---|---|---|
| Workflow | LangGraph StateGraph over a Pydantic `ClaimState`. Nodes: input guard → policy/jurisdiction check → query builder → hybrid retrieval → relevance grader → query rewrite (max retries) → coverage analysis → hallucination/grounding check → validator → human-review interrupt. SqliteSaver checkpoints support interrupt and resume. | `app/graph/` |
| LLMs | Groq free tier. Decision model: gpt-oss-120b, with qwen as fallback. Grader: gpt-oss-20b. Strict JSON schema output. Every call is recorded in the usage ledger. | `app/llm/`, `app/usage/` |
| Retrieval | Chroma (bge-base dense) and BM25, fused with weighted RRF (dense 0.3, BM25 0.7). Multi-query search with state, policy_id and loss-date filters. Optional cross-encoder reranker (off by default). Tavily fallback for regulations, limited to allowlisted domains. | `app/retrieval/` |
| Ingestion | Structure-first chunking (`structure-first-v2`). The policy bundle is split into endorsements by form number. Non-English pages and duplicate pages are skipped. A user can upload a policy PDF. Claim attachments are extracted as untrusted data. | `app/ingestion/` |
| Guardrails | Prompt-injection scan of the input and a quarantine step. Output guard checks that each cited quote appears in its source chunk. Deterministic escalation rules: wrong state, policy not in force, amount threshold, fraud signals. | `app/guardrails/`, `app/graph/nodes.py` |
| Interfaces | FastAPI: claims CRUD, adjudicate, evidence, trace, reviews, usage, evaluation, policy upload, `/documents/extract`. Streamlit app with 7 pages; the Submit page shows a plain decision report. | `app/api/main.py`, `app/ui/streamlit_app.py` |
| Evaluation | Live agent eval, Ragas runner, retrieval benchmark, chunking and embedding comparisons, model comparison, demo scenarios, CI gate script. | `app/evaluation/`, `scripts/` |
| Ops | Dockerfile and docker-compose, GitHub workflow, local JSONL traces. | `docker/`, `.github/` |

## 2. Feature status

### Working (verified today)

- **Unit and integration tests:** `pytest` gives **74 passed** (13.6 s). The suite covers the API, the UI (AppTest), the eval tools and the guardrails.
- **API and UI run locally:** FastAPI on :8000 and Streamlit on :8501.
- **Live agent eval v5:** completed on 15 claims (results in section 6).
- **Indexes are consistent:** Chroma `claims_corpus` holds **304** vectors, and BM25 holds **304** chunk ids. Both match `chunks.jsonl`.
- **Claim attachments:** PDF and text extraction works, with injection scanning. Tested.

### Broken or unreliable

- **CI gate report is stale.** `gate_report.json` says `passed: false` and has no `created_at`. It was not re-run after v5. The gate is untrusted until it is re-run.
- **Ragas, model comparison and demo-scenario reports are stale.** They are from v4 or earlier. The demo-scenario report shows only 1/1 scenarios instead of A–H.
- **Langfuse returns 401.** Remote tracing does not work; only local JSONL traces exist.
- **Groq free tier limits runs.** The limit is 8K tokens per minute and 200K tokens per day per model. A full 75-claim eval cannot run in one day without pacing.

### Missing

- **LangSmith:** not implemented.
- **Presidio PII redaction:** removed earlier. There is no automated PII masking.
- **Docker:** never tested on this machine (no Docker installed).
- **Labelled claims:** 75 exist (23 approve, 25 deny, 27 escalate). The spec asks for 100 or more.
- **Graded qrels:** none. `precision_at_6_qrels` is null, so retrieval precision is only a lower bound based on excerpt matching.
- **California and Florida:** not supported (see section 5).

## 3. Document ingestion status

All 3 PDFs the user supplied are already in `data/raw/`. They are listed in `data/manifests/sources.csv` and indexed.

| Source id | File | Type | Chunks |
|---|---|---|---|
| tx_pap_2022 (+ 16 endorsements, 1 notice) | policies/TX/Personal-Auto-Policy.pdf (TX 01-PAP-003) | policy / endorsement | 69 base + 29 endorsement + 1 notice |
| tx_ins_542_pdf | regulations/TX/IN.542.pdf (Tex. Ins. Code ch. 542) | regulation | 50 |
| tx_tdi_bill_of_rights | procedures/TX/consumer bill of right.pdf (TDI 2026) | procedure | 9 |
| tx_pap_2023 (+ package, notices) | policies/TX/tx_personal_auto_policy_0423.pdf | policy | 76 + 31 + 11 |
| fl_626_9541, fl_626_9743 | FL statutes (HTML) | regulation | 19 + 10 |

**Totals:** 25 logical documents and 304 chunks.

| By state | Chunks |
|---|---|
| TX | 275 |
| FL | 29 |
| CA | 0 |

**Pages skipped by design:**
- tx_pap_2022 pages 1–2 are Spanish.
- tx_pap_2022 pages 40+ duplicate the TDI Bill of Rights.

**Gaps:**
- The TDI Bill of Rights is consumer guidance (`doc_type=procedure`). It is retrieved as context, not as contract language. The prompt should keep it separate from the policy, and the audit found nothing that confuses the two. This was not exhaustively tested.
- The `tx_state_farm_manual` row in sources.csv has `url=MANUAL` and no file. It is not ingested. Leave it out or remove the row; never fabricate a URL for it.
- The CA rows are blocked downloads (Cornell timeout, Westlaw 403). They were not ingested.

## 4. Retrieval quality

Measured on 53 labelled claims, using the claim description as the query, k = 6 (`retrieval_report.json`):

| Configuration | Recall@6 | MRR |
|---|---|---|
| dense only (bge-base) | 0.566 | 0.325 |
| BM25 only | 0.736 | 0.475 |
| **production: multi-query RRF 0.3/0.7** | **0.774** | **0.575** |
| + rerank MiniLM-L-6 | 0.792 | 0.602 |
| + rerank MiniLM-L-12 | 0.811 | 0.604 |

**Production details:**
- nDCG@6 is 0.606.
- Excerpt-match P@6 is 0.189. This is a lower bound, because no qrels exist.
- Latency is about 290 ms.

**Known retrieval weaknesses:**
- Dense retrieval alone is weak on the legal form text, so BM25 carries the hybrid.
- In about 1 in 4 cases the labelled clause is not in the top 6.
- Exclusion and endorsement clauses are the most often missed. An endorsement-amendment query was added in v5. It fixed demo-022 (TEMP-043 Exclusion 30).
- The Part D EXCLUSIONS chunk is not guaranteed to reach the coverage analysis. This caused the demo-002 regression.

## 5. Safety issues

1. **API keys were exposed.** The earlier `.env.example.txt` contained real keys. **Rotate the Groq, Tavily and Langfuse keys.** `.env` must never be committed. No git repo exists yet, so add `.gitignore` before `git init`.
2. **No PII masking.** Presidio was removed. Claim text, including names and plates, is stored in SQLite and traces, and sent to Groq.
3. **Jurisdiction:** only TX is grounded in real documents.
   - FL has just 2 statutes and no policy form.
   - CA has no ingested sources at all; it relies on the Tavily web fallback.
   - The app must not claim CA or FL support, and these claims should escalate.
4. **Label changes.** Two labels were corrected on 2026-12-05 with documented reasons (`label_correction` field):
   - demo-006: escalate → deny (Part D exclusion 19).
   - demo-008: deny → escalate (exclusion 23 needs scope of employment).

   These raise the score, so the eval is reported both with and without them in section 6.
5. **Consumer guidance vs. contract.** The TDI Bill of Rights must not override policy terms. A specific test for this is still missing.
6. **Escalation was safe in v5.** Escalation recall was 100% and unsafe auto-decisions were 0% in v5. Both misses escalated to a human.

## 6. Evaluation results

**Live agent v5** (run-5b95d051, prompt coverage-v5, 15 stratified claims, `live_agent_report.json`):

| Metric | v4 baseline | v5 |
|---|---|---|
| Route accuracy | 67% (10/15) | **87% (13/15)** |
| Auto-decision accuracy | 75% | 100% |
| Escalation recall | 80% | 100% |
| Unsafe auto-decisions | 20% (demo-006) | 0% |
| Citation precision | 100% | 100% |
| Mean grounding | 0.92 | 0.94 |
| Tokens per claim | ~10.5K | ~10.2K |
| Latency avg | — | 15.9 s |

**Read these numbers with caution:**
- **Label corrections:** 2 of the 5 points of improvement come from the corrected labels (demo-006, demo-008). Under the **old labels** v5 would score 11/15 (73%), and demo-006's deny would count as an unsafe auto-decision.
- **Rule-based cases:** 3 of the 13 correct answers (demo-049, 061, 068) were escalated by deterministic rules with 0 LLM calls. The LLM itself was right on 10 of 12 claims.
- **Small sample:** 15 claims on free-tier models. A one-claim difference is noise.

**Remaining misses:**
- **demo-002 (expected approve, got escalate).** Grounding was 0.25. The Part D exclusions chunk was missing from the evidence, so the model's claim that "no exclusion applies" was flagged as ungrounded. v4 got this right with the same evidence, so the regression comes from LLM variance plus an evidence-selection gap.
- **demo-028 (expected deny, got escalate).** Grounding was 1.0. The model still would not deny based on the policy-period fact stated in the claim. Prompt rule 7 did not fix it.

**Other reports** (all stale, from v4 or earlier):
- Chunking: production strategy C 0.774 vs A 0.679 at an equal word budget.
- Embeddings (hybrid Recall@6): e5-base 0.792, bge-small 0.774, bge-base 0.755.
- Ragas, model comparison and demo scenarios need to be re-run against v5.

## 7. Recommended implementation order

Each phase is small and tested. It needs approval before it starts.

1. **Housekeeping and security.**
   - Rotate keys.
   - Add `.gitignore` and `git init`.
   - Archive stale files (`batch-report*.yaml`, week4/5 reports, `checkpoints/tasks-to-impl.yaml`) into `archive/`; do not delete them.
   - Fix or remove the `tx_state_farm_manual` row.
2. **Evidence-selection fix.** Always include the Part D EXCLUSIONS chunk for collision and comprehensive claims. Re-test demo-002 and demo-028. Add a test that consumer guidance never outranks contract text.
3. **Re-run the stale evaluations** on v5: Ragas, model comparison, demo scenarios A–H, and the CI gate. Pace them for the Groq limits, and update the README results.
4. **Retrieval.** Add graded qrels (`scripts/label_chunks.py`) for a true precision measure. Evaluate e5-base and the reranker against latency.
5. **Dataset.** Grow the labelled claims from 75 to 100 or more, written from the real TX policy text. Every label must cite a clause, and no labels may be invented without a clause.
6. **Jurisdiction.** Either add and test official CA and FL policy and regulation sources, or make CA and FL explicitly "unsupported → escalate" in the UI and README.
7. **PII and observability.**
   - Re-add PII masking (Presidio or regex) before LLM calls.
   - Fix the Langfuse credentials, or document local traces as the only tracing.
8. **Docker.** Verify on a machine that has Docker.

## Update 2026-12-05: three new sources supplied by the owner

**Added.** All three are marked `url=LOCAL` in `data/manifests/sources.csv`. Their original URLs were not verified, so none was invented.

| Source id | File | Type | Chunks | Caveat |
|---|---|---|---|---|
| ca_2695_8 | regulations/CA/ca_10ccr_2695_8.pdf | regulation (CA) | 5 | Pages dated 12-2011, publisher not stated. Later amendments may be missing. There is still **no CA policy form**, so CA claims still escalate (verified: demo-063 and demo-064 → escalate, 0 LLM calls). |
| tx_transp_601 | regulations/TX/TN.601.pdf | regulation (TX) | 142 | Tex. Transp. Code ch. 601. The 30/60/25 minimum limits are in §601.072. |
| tx_good_faith_guide | procedures/TX/tx_good_faith_quick_reference.pdf | procedure (TX) | 8 | Secondary summary of 28 TAC 21.203 and Ins. Code 541/542. It is guidance, not contract language. |

**Corpus totals:** 304 → 459 chunks (TX 425, FL 29, CA 5). Chroma and BM25 were rebuilt and hold 459 each.

**Code changes:**
1. **Statute text fix** (`app/ingestion/documents.py`, `fix_statute_spacing`). Texas Legislature PDFs printed their spaces as the letter "A", e.g. "Sec.A601.001.AASHORT". The existing IN.542 chunks had this problem too: 48 of 50 were affected. The fix restores the spaces, and only 1 artifact remains in TN.601.
2. **Coverage evidence now comes from contract documents only** (`coverage_doc_types` in `app/config.py`, used in `retrieve_local`). The default is policy, endorsement and notice. Regulations still reach the model through the regulation step. Consumer guidance no longer appears as coverage evidence. To restore the old behaviour, set `COVERAGE_DOC_TYPES` to include `regulation` and `procedure`.
3. **Retrieval benchmark** (`scripts/benchmark_retrieval.py`). The production row now uses the same contract-only filter as the agent. The all-doc-types row is still reported beside it for comparison.

**Measured effect.** These are excerpt-match numbers. The 0.75 gate threshold is unchanged.

| Index / filter | Cases | Recall@6 | MRR |
|---|---|---|---|
| Before (304 chunks, report of 2026-12-04) | 53 | 0.774 | 0.575 |
| 304 chunks + statute fix (ablation, same 53 cases) | 53 | 0.755 | — |
| 459 chunks, all doc types | 52 | 0.731 | 0.520 |
| **459 chunks, contract docs (production)** | 52 | **0.712** | **0.532** |

**Retrieval gate: FAIL (0.712 < 0.75).**

**Why the number dropped.**
- The new Ch. 601 and Good Faith chunks pushed policy clauses out of the top 6 for demo-040 ("burden of proof") and demo-046 ("seizure").
- The contract-only filter brings back demo-009, 040 and 046.
- It loses 4 hits that the old metric counted:
  - demo-061 and demo-062: the expected text is in a FL statute.
  - demo-027 and demo-068: the hit came from the consumer Bill of Rights, not the policy.
- The excerpt-match metric counts a statute or guidance chunk as a "hit" for coverage language. That is one reason the number fell. It still has to be reported as measured.

**Not done yet:**
- **The live agent eval was not re-run** after these changes. Today's Groq daily quota was largely used by the v5 run. Re-run the 15 claims before trusting the decision metrics.
- `retrieval_report.json` was last written with `--no-rerank`, so the reranker rows are missing until a full run.
- The demo pack (`data/demo/index`) is stale. Rebuild it with `scripts/build_demo_pack.py`.

## Update 2026-12-05 (later): OCR, UI redesign, refreshed reports

**OCR (new `app/ingestion/ocr.py`).**
- **Engine:** PyMuPDF's built-in Tesseract engine, using the installed `C:/Program Files/Tesseract-OCR/tessdata` (auto-detected; `TESSDATA_DIR` overrides it).
- **When a PDF page is OCR'd:** it has fewer than 20 non-space characters of native text, or an image covers more than half the page and the text layer is under 200 characters (the scanner-app caption case). Images (PNG/JPG/TIFF/BMP/GIF/WEBP) are always OCR'd.
- **Claim attachments** (`claim_documents.py`) now accept images and scanned PDFs, and report `method` (pdf / ocr / pdf+ocr) and `ocr_pages`. OCR text starts with a visible notice that it may contain recognition errors. That notice does not trip the injection guard (checked).
- **Corpus ingestion and policy uploads** (`documents._pdf_pages`) use the same code and record `ocr_pages` in the document metadata. All 7 corpus PDFs are born-digital (0 low-text pages), so the indexed corpus did not change.
- **API:** `/health` now includes OCR status, and `/documents/extract` returns the OCR details.
- **Docker:** the image installs `tesseract-ocr`, but the image is untested (Docker is not installed here).
- **Samples:** `scripts/make_ocr_samples.py` writes two synthetic sample documents, clearly marked, to `data/samples/`.
- **Measured through the API:** both samples were read correctly. The repair estimate's dotted price leaders came out as noise (`B 902.50`), which is why OCR text is labelled.
- **Tests:** `tests/test_ocr.py` adds 7 tests: scanned PDF, photo, scanner caption, mixed PDF, a digital PDF that is not OCR'd, OCR disabled, and a scanned policy page.

**UI (`app/ui/streamlit_app.py`, new `app/ui/theme.py`, new `.streamlit/config.toml`).**
- **New Overview page.** It shows:
  - claim KPIs from the database
  - an outcomes bar chart using status colours plus icon and label
  - recent claims
  - quality KPIs read from the report files, with the gate status shown (FAIL in red)
  - a notice when the agent run predates the latest retrieval report
- **Grounding KPI:** averaged only over claims whose decision has citations. Escalations from quota errors and injections carry a placeholder 0.0, which earlier showed up as "0.00".
- **Submit page:**
  - two-column layout
  - accepts all OCR types
  - document cards with OCR badges and an extracted-text preview
  - a live pipeline tracker (`st.status` fed by the graph's event stream)
- **Decision report:** a banner, a citation card for each clause, and the attached documents marked when OCR was used. The section names and order are unchanged, so the UI tests still pass.
- **AI details and Evaluation pages:** reorganised into tabs. Adds a node-latency chart and a visible retrieval gate pill.
- **Sidebar:** a styled navigation menu with live system status.
- **Behaviour:** all service, review, eval and upload logic is unchanged.

**Reports refreshed.**
- **Full `benchmark_retrieval.py` with rerank:** production Recall@6 is 0.712, MRR 0.532, and the gate still FAILS at 0.712 < 0.75.
  - The "all doc types" row measured 0.712 in this run. The earlier no-rerank run measured 0.731. Both numbers are reported as measured.
  - Reranker L-6 measured 0.673 and L-12 measured 0.712, so reranking does not help and stays off.
- **`scripts/evaluate.py`:** re-run, so `gate_report.json` is current. Everything passes except retrieval Recall@6 (FAIL); Ragas is skipped because there is no report.
- **README results** regenerated. `update_readme_results.py` no longer hardcodes the "+3 points" reranker sentence, and it formats latency and tokens.
- **Demo pack** rebuilt (459 chunks).

**Still open:**
- **Live 15-claim agent eval:** the Groq daily quota was still used up from the v5 run.
- **Part D exclusions evidence gap** (demo-002).
- **Ragas.**
- **Housekeeping:** `.gitignore`/git, qrels, more labelled claims, PII masking review, Langfuse 401.

**Tests:** 82 passed (74 before, plus 7 OCR tests and the new Overview page in the UI page test).

## Update 2026-12-05 (later): document intake checklist

**Problem the user reported.** They uploaded a claim report and a repair estimate but left Policy ID empty. The page answered only "policy_id: String should have at least 1 character". It said nothing about whether the claim could go ahead or which documents were missing.

**Changes:**
- **New `app/ingestion/claim_checklist.py`.** It is rule-based and every match is shown with its source document. It:
  - classifies each document by its title lines, not by mentions, so "no police report was provided" does not count as a police report;
  - extracts the claim ID, policy number, loss date, estimate total (not the subtotal), state, claim type, description, and whether an injury or another vehicle is mentioned;
  - builds a received / missing / recommended checklist for the claim type;
  - collects lines in which the documents say something was not supplied.
- **Submit page reorganised into two steps.**
  - Step 1: documents are read on upload and the checklist and readiness verdict are shown.
  - Step 2: the form is pre-filled from the documents.
  - Policy is now a dropdown of indexed or uploaded forms. When no policy number is found, the form in force on the loss date is pre-selected, with a visible note that the declarations page is still needed.
  - Errors now use plain field names.
- **Decision report:** "4. Missing evidence" lists the checklist's missing documents.
- **Images with no readable text** are kept as photo evidence instead of raising an error.
- **`POST /documents/extract`** returns `intake`.
- **Bug fixed in `_plain()`:** "amount" anywhere in a reason (for example "no deductible amount") was rewritten as "claimed amount is above the limit for automatic decisions", and "state" anywhere as a state-rules reason. It now matches whole phrases.

**Run on the user's two sample PDFs** (live, through the API; Groq quota was available again):
- **Checklist before the run:** the declarations page, police report, other driver details and medical records (wrist soreness is mentioned) are missing.
- **Agent result:** escalate, confidence medium, grounding 1.0.
- **Citation:** TX PAP 2023 Part D p.8, "We will pay for loss caused by collision only if the Declarations indicate that Collision Coverage is provided."

**Not changed:** a Streamlit run stops if the browser tab closes mid-adjudication, which leaves the claim in `running`. Resubmitting resets it.

**Tests:** 90 passed. New: `tests/test_claim_checklist.py` (6 tests), an intake test in `test_api.py`, and a `_plain` test in `test_ui.py`.

## Update 2026-12-05 (later): fewer human reviews, documents go back to the claimant

**User decision:** keep human review, but send fewer claims to it.

**What happens to each kind of claim:**
- **Approvals below $25,000** were already final without review (status `adjudicated`).
- **Escalations caused only by missing documents** now get the new status `awaiting_documents` and do not enter the review queue.
  - "Only missing documents" means two things: no hard reason (injection, fraud, budget, model failure, jurisdiction, policy not in force, grounding failure, conflict), and at least one required item missing in the intake checklist.
  - The claimant sees a "Documents Needed" banner with the missing list and an upload box on My Claim Decisions.
  - `ClaimService.add_documents` merges the new files and adjudicates the claim again. `POST /claims/{id}/documents` does the same through the API.
- **Denials, hard-reason escalations and large approvals** still go to an adjuster.

**After review:**
- The banner shows the adjuster's final decision.
- The kicker shows what the AI recommended.
- Adjuster notes are displayed.

**Live check:** the user's two sample PDFs, run as claim DEMO-CLM-2026-0042-B, gave AI = escalate (declarations page missing), status `awaiting_documents`, and an empty review queue.

**Tests:** 92 passed.

## Files changed in Phase 0

- `PROJECT_AUDIT.md`: this report. It is the only new file.
- A stray empty `data/chroma/` directory that an audit probe created was removed. The real index is `data/chroma_db/` and was not touched.

## Files changed on 2026-12-05 (OCR + UI)

- New: `app/ingestion/ocr.py`, `app/ui/theme.py`, `.streamlit/config.toml`, `tests/test_ocr.py`, `scripts/make_ocr_samples.py`, `data/samples/*` (synthetic).
- Changed: `app/ingestion/claim_documents.py`, `app/ingestion/documents.py`, `app/ingestion/uploads.py`, `app/api/main.py`, `app/config.py`, `app/ui/streamlit_app.py`, `scripts/update_readme_results.py`, `docker/Dockerfile`, `.env.example`, `README.md`.
- Regenerated: `data/evaluation/retrieval_report.json`, `data/evaluation/gate_report.json`, `data/demo/`.
