"""FastAPI entry point: GET /health and POST /chat."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request

from .agent import Agent, AgentReply
from .catalog import load_catalog
from .llm import LLMClient
from .retrieval import BM25Index
from .schemas import ChatRequest, ChatResponse, HealthResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("app")

FALLBACK_REPLY = ("Sorry, something went wrong on my side. Could you tell me about the role you're hiring for "
                  "and what you'd like to assess?")


def build_agent(llm: LLMClient | None = None) -> Agent:
    catalog = load_catalog()  # local file only: startup never touches the network
    return Agent(catalog, BM25Index(catalog), llm or LLMClient())


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not hasattr(app.state, "agent"):
        app.state.agent = build_agent()
    yield


app = FastAPI(title="SHL Assessment Recommender", lifespan=lifespan)


@app.get("/health", response_model=HealthResponse)
def health() -> dict:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(body: ChatRequest, request: Request) -> dict:
    # Sync handler: FastAPI runs it in a worker thread, so blocking LLM calls don't stall /health.
    agent: Agent = request.app.state.agent
    messages = [m.model_dump() for m in body.messages]
    try:
        result = agent.respond(messages)
    except Exception:  # the contract must hold even on unexpected bugs
        log.exception("agent failure")
        result = AgentReply(FALLBACK_REPLY)
    return result.to_response()
