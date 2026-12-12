# Approach

## Architecture

Each request runs through state reconstruction, guards, a planner LLM call (JSON) and a decision engine. That leads to BM25 retrieval plus a selector LLM call and catalogue validation, a grounded comparison, or a deterministic clarify/refuse/confirm. The LLM (`claude-haiku-5.5` via `OPENAI_BASE_URL`) proposes and the code decides. Product eligibility, names, URLs, `test_type`, list length, `[]` on refusals, the clarification budget and the turn cap are all deterministic. The stack is FastAPI, Pydantic and the `openai` SDK, with no vector database or framework (about 1,100 lines).

## Catalogue

`catalog.py` loads the unmodified JSON (377 items). It drops invalid records and duplicate URLs, excludes pre-packaged job solutions (none are present) and derives `test_type` from `keys` (e.g. `"C, K"`). Recommendations are built only from loaded products, so names and URLs are verbatim. Aliases (OPQ, GSA, G+), acronyms from names and formatting-insensitive matching resolve user mentions.

## Retrieval

I wrote my own BM25 over name (3x boost), keys, description and job levels. Tokenisation keeps `C++`, `C#`, `.NET` and `G+`, and a few synonyms expand queries. The planner rewrites the conversation into catalogue-vocabulary queries. BM25 needs no network, so `/health` never depends on the LLM.

I measured against embeddings instead of assuming (`eval/retrieval_experiment.py`, same raw query per trace). Label recall at 20 candidates was 0.624 for BM25, 0.437 for `text-embedding-3-small` and 0.610 for a BM25+embedding RRF hybrid. The hybrid won only at K=5 (0.372 vs 0.332), but the selector sees 40–75 candidates. Embeddings add about 0.5 s per query, so they were not adopted.

The candidate pool (at most 75 items) always includes the current shortlist, named products and 14 broadly applicable anchors (OPQ32r, Verify Interactive, DSI, GSA and others). Per-query hits are interleaved round-robin so "java" can't crowd out "docker". The selector returns ids, and any id outside the pool is discarded. If one is rejected, the reply text is replaced so it never describes unreturned items.

## Prompts and context

- **Planner** (reasoning effort "none", about 1.5 s): the transcript as tagged untrusted data plus trusted facts from code (turn count, questions asked, current shortlist), returning JSON with the action, requirements, search queries and compare targets.
- **Selector** (reasoning effort "low"): rules for ordering (the first five must be essential), one test per skill, level matching, refinement and no padding, plus short catalogue usage notes (e.g. OPQ32r is the default personality measure).
- **Compare**: answers only from the resolved products' catalogue records.

Because the API is stateless, each shortlist is written into the reply as `1. Name (K)` lines and parsed back on the next call. That is how refinement works without server state.

## Decision engine

- **Injection:** regexes refuse before any LLM call. Legal, off-topic and injection refusals return `[]`.
- **Vague openers** (no role, skill or assessment signal) always get a question, even if the LLM wants to recommend.
- **Clarification budget:** after two questions, from turn 4, once a shortlist exists, or on "no preference", a clarify becomes a recommend. From turn 7 it always recommends, so the 8-turn cap is respected.
- **"Drop X"** is enforced in code against the current shortlist, even if the LLM keeps the item.
- **Language:** spoken screens exist per language and accent, so phone roles without a stated call language get one question, plus one accent follow-up if the catalogue has several variants. Proficiency tests (identified from catalogue names) are filtered out unless the user asks to measure that language, or it is a phone role's call language. "Bilingual" and "assessed in Spanish" don't count.
- **Pushback** about a shortlisted item is answered, never refused.
- **Compare and question turns** keep the current shortlist, so they never wipe it. A confirmation returns the shortlist with `end_of_conversation: true`.
- **Failures:** LLM timeouts, HTTP errors or malformed JSON fall back to rules plus BM25 (25 s budget, at most one retry). Unexpected exceptions still return a schema-valid reply.

## Evaluation

`eval/run_eval.py` parses `sample_cases/*.md` (labels are each case's final shortlist). Its modes are **replay** (user turns verbatim), **simulate** (an LLM user from the trace's facts, stopping at the first shortlist like the real harness) and **probes** (23 binary checks: clarification, refusals, injection, compare, "no preference", add/drop, corrections, out-of-order facts, language handling). It also reports candidate-pool recall and token usage, and schema/URL-checks every response. `tests/` has 62 offline tests with a mocked LLM.

Mean Recall@5 (first shortlist, 10 public traces):
- rules + BM25 only (no LLM): 0.551
- planner + selector, first prompts: 0.585
- after the pool fix and selector rules: 0.629, and 0.655 on a rerun of the same code. Run-to-run noise is about ±0.03.
- after the language, pushback and anchor fixes: 0.680, 0.705 and 0.680 over three runs (mean 0.688; pool recall 0.92)

Probes went from 20/23 to 23/23, fixing a guessed call language and Spanish tests for "bilingual" or "assessed in Spanish". There were zero schema errors. Maximum latency was 12.6 s, and a replay costs about 60 LLM calls (215k prompt, 27k completion tokens).

## What didn't work

- **Hidden reasoning tokens** truncated the selector's JSON, causing silent fallbacks. Fixed with per-call reasoning effort and a higher `max_tokens`.
- **The first pool** cut anchors (OPQ32r, G+) under its size cap. Fixed with protected anchors and round-robin interleaving.
- **Pushback** ("do we really need G+?") was refused as off-topic, which only the new probes revealed.
- **Prompt-only language rules** didn't stop Spanish tests for "assessed in Spanish". Deterministic filtering did.
- **An encoding slip** (a Windows shell edit) silently dropped two anchors. Tests now check that anchors resolve and that sources are clean.

Known weaknesses: selection, not retrieval, loses most recall (pool recall 0.92 vs Recall@5 about 0.69). Ten traces are too few to tune hard, so I avoided per-trace rules.

## AI tools used

I used Claude Code (an agentic coding assistant) to inspect the repo and traces, draft the code, tests, evaluation harness and docs, and run the validator and evaluations. I reviewed the design decisions. All numbers come from `eval/run_eval.py` runs.
