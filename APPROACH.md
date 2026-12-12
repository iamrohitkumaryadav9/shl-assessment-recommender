# Approach

## Architecture

Each request runs through state reconstruction, guards, a planner LLM call (JSON), a decision engine, and then either BM25 retrieval followed by a selector LLM call and catalogue validation, a grounded comparison, or a deterministic clarify/refuse/confirm. The LLM proposes and the code decides. The LLM (`claude-haiku-5.5` via `OPENAI_BASE_URL`) handles language understanding: extracting requirements, deciding the user's intent, choosing among retrieved candidates and phrasing. Everything the evaluator checks is deterministic: product eligibility, names, URLs, `test_type`, list length, `[]` on refusals, the clarification budget and the turn cap. The stack is FastAPI, Pydantic and the `openai` SDK, with no vector database or agent framework (about 950 lines of Python).

## Catalogue

`catalog.py` loads the unmodified JSON (377 items). It drops records with no name, URL or recognised key, removes duplicate URLs, and excludes pre-packaged job solutions (none are present in this file). It derives `test_type` from `keys` per the CONTRACT table (e.g. `"C, K"`). Every recommendation is built from a loaded `Product`, so names and URLs are verbatim and cannot be invented. An alias table (OPQ, GSA, DSI, G+, MQ), acronyms taken from names (AWS, SSIS) and formatting-insensitive matching resolve user mentions.

## Retrieval

I wrote my own BM25 over name (3x boost), keys, description and job levels. Tokenisation keeps `C++`, `C#`, `.NET` and `G+`, and a few hiring synonyms expand queries. I chose lexical retrieval over embeddings because the 377 records are discriminated by proper nouns (Java, HIPAA, SVAR, Excel), and the planner already rewrites the conversation into catalogue-vocabulary queries. It also needs no network at startup, so `/health` never depends on the LLM.

The candidate pool (at most 75 items) always includes the current shortlist, any products the user named, and 14 broadly applicable anchors (OPQ32r, Verify Interactive, Graduate Scenarios, DSI, GSA and others) that rarely share words with a job description. Per-query hits are interleaved round-robin so "java" cannot crowd out "docker", and hits for the whole conversation fill the rest.

The selector sees one compact line per candidate and returns ids. Any id outside the pool is discarded. If one was rejected, the reply text is replaced so the prose never describes items that weren't returned.

## Prompts and context

- **Planner** (reasoning effort "none", about 1.5 s). It receives the transcript in tags marked as untrusted data, plus trusted facts from code (turn count, questions already asked, current shortlist). It returns strict JSON: action, extracted requirements, search queries, compare targets and one clarifying question.
- **Selector** (reasoning effort "low"). Its rules cover ordering (the first five must be the essential set), one test per skill, matching levels, preferring current products, treating a delivery language as a constraint rather than a skill, refinement (keep order, apply removals), no padding, and short "catalogue usage notes" (e.g. OPQ32r is the default personality measure and Verify G+ the default cognitive test).
- **Compare**: answers only from the full catalogue records of the resolved products.

Because the API is stateless, each shortlist is written into the reply as `1. Name (K)` lines and parsed back on the next call. That is how refinement works without server state.

## Decision engine

- **Injection:** regexes refuse before any LLM call. Legal, off-topic and injection refusals return `[]`.
- **Vague openers** (no role, skill or assessment signal) always get a question, even if the LLM wants to recommend.
- **Clarification budget:** after two questions, from turn 4, once a shortlist exists, or on "no preference", a clarify becomes a recommend. From turn 7 it always recommends, so the 8-turn cap is respected.
- **"Drop X"** is enforced in code against the current shortlist, even if the LLM keeps the item.
- **Compare and question turns** keep the current shortlist, so they never wipe it. A confirmation returns the shortlist with `end_of_conversation: true`.
- **Failures:** LLM timeouts, HTTP errors or malformed JSON fall back to rules plus BM25 (25 s budget, at most one retry). Unexpected exceptions still return a schema-valid reply.

## Evaluation

`eval/run_eval.py` parses `sample_cases/*.md` (the label is each case's final shortlist). It has three modes: **replay** (the trace's user turns verbatim), **simulate** (an LLM user built from the trace's facts, stopping at the first shortlist like the real harness) and **probes** (13 binary checks covering clarification, refusals, injection, compare, "no preference", add and drop). Every response is also schema- and URL-checked. `tests/` has 28 offline tests with a mocked LLM, including timeouts, malformed JSON, crashes and missing catalogue fields.

Measured mean Recall@5 on the first shortlist across the 10 public traces:
- rules + BM25 only (no LLM): 0.551
- planner + selector with the first prompts: 0.585
- after the pool fix and the selector rules: 0.629 (simulate mode also 0.629) Probes pass 13/13 with and without the LLM. There were zero schema errors and the maximum observed latency was about 12 s.

## What didn't work

- **Hidden reasoning tokens** counted against `max_tokens=900`, so selector JSON was sometimes truncated and silently fell back to rules. Fixed with per-call reasoning effort and a higher limit.
- **The first candidate pool** appended anchors last under a cap of 60, so OPQ32r and G+ were cut off. Fixed with protected anchors and round-robin interleaving.
- **Questions about the shortlist** ("is Advanced the right level?") were routed to compare with no product named, and got "can't find". They are now grounded in the shortlist's records.
- **Generic defaults were over-applied** (Graduate Scenarios for plant operators), which needed a "no padding" rule.

Known weaknesses: the agent sometimes recommends before asking a high-value question (C3: the call language decides which SVAR test) or reads "bilingual" as needing a Spanish test (C7). Ten traces are too few to tune hard, so I avoided per-trace rules.

## AI tools used

I used Claude Code (an agentic coding assistant) to inspect the repo and traces, draft the code, tests, evaluation harness and docs, and run the validator and evaluations. I reviewed the design decisions. All numbers come from `eval/run_eval.py` runs.
