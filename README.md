# SHL Assessment Recommender (conversational)

A FastAPI service that takes a hiring conversation and replies with either a clarifying question, a grounded shortlist of SHL **Individual Test Solutions**, a catalogue-grounded comparison, or a refusal. Built on the starter repository: see [CONTRACT.md](CONTRACT.md) for the API and runtime contract and [APPROACH.md](APPROACH.md) for design decisions and evaluation.

## API

- `GET /health` → `{"status": "ok"}`
- `POST /chat` with `{"messages": [{"role": "user"|"assistant", "content": "..."}]}` → `{"reply": str, "recommendations": [{"name", "url", "test_type"}], "end_of_conversation": bool}`

The service is stateless. Every call carries the full history.

## Run

Environment variables (only these): `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `PORT`.

```bash
docker build -t shl-recommender .
docker run -p 8000:8000 -e PORT=8000 -e OPENAI_API_KEY=... -e OPENAI_BASE_URL=... shl-recommender
```

Without Docker:

```bash
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}
```

If the LLM is unreachable, `/health` still comes up and `/chat` falls back to deterministic rules plus BM25 ranking.

## Layout

```
app/
  main.py          FastAPI routes; contract-safe error handling
  schemas.py       request/response models (exact contract)
  catalog.py       catalogue loading, validation, test-type codes, name/alias resolution
  retrieval.py     BM25 index + candidate pool construction
  conversation.py  stateless context reconstruction, guards, rule-based fallbacks
  agent.py         decision engine: clarify / recommend+refine / compare / confirm / refuse
  prompts.py       planner, selector and comparison prompts
  llm.py           OpenAI-compatible client with deadlines, retry, JSON parsing
eval/run_eval.py   trace replay + simulated user (Recall@5) and behaviour probes
eval/retrieval_experiment.py  retrieval-only comparison (BM25 / embeddings / RRF hybrid)
tests/             offline unit/API tests with a mocked LLM
data/              SHL catalogue (unmodified)
sample_cases/      public conversation traces
```

## Test and evaluate

```bash
pip install -r requirements.txt -r requirements-dev.txt
pytest -q                                  # 62 offline tests, mocked LLM
python -m eval.run_eval --mode replay      # replays sample_cases: Recall@5, pool recall, latency, tokens (needs .env)
python -m eval.run_eval --mode simulate    # LLM-simulated user, stops at first shortlist
python -m eval.run_eval --probes           # 23 behaviour probes
python -m eval.retrieval_experiment        # BM25 vs embeddings vs hybrid on identical queries
./scripts/validate_submission.sh           # official contract checker
```

`eval/run_eval.py` reads a local `.env` for development convenience. The service itself reads only real environment variables.
