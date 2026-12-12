"""FastAPI entry point: GET /health and POST /chat."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse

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


CHAT_PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>SHL Assessment Recommender</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
 body{font-family:system-ui,sans-serif;max-width:760px;margin:2rem auto;padding:0 1rem;color:#1a1a1a}
 h1{font-size:1.3rem} #log{border:1px solid #ddd;border-radius:8px;padding:1rem;min-height:300px;max-height:65vh;overflow:auto}
 .m{margin:.6rem 0;white-space:pre-wrap} .u{color:#0b57d0} .a{color:#1a1a1a} .e{color:#b3261e}
 table{border-collapse:collapse;margin:.4rem 0 .8rem;font-size:.9rem} td,th{border:1px solid #ddd;padding:.25rem .5rem;text-align:left}
 form{display:flex;gap:.5rem;margin-top:1rem} input{flex:1;padding:.6rem;font-size:1rem} button{padding:.6rem 1rem;font-size:1rem}
</style></head><body>
<h1>SHL Assessment Recommender</h1>
<div id="log"></div>
<form id="f"><input id="q" placeholder="e.g. Give me assessments for an ML engineer" autocomplete="off" autofocus>
<button>Send</button><button type="button" id="reset">New chat</button></form>
<p style="font-size:.85rem;color:#666">API: <a href="/docs">/docs</a> &middot; <a href="/health">/health</a></p>
<script>
const log=document.getElementById('log'),q=document.getElementById('q');let msgs=[];
function add(cls,text){const d=document.createElement('div');d.className='m '+cls;d.textContent=text;log.appendChild(d);log.scrollTop=log.scrollHeight;return d}
function recs(list){if(!list.length)return;const t=document.createElement('table');
 t.innerHTML='<tr><th>#</th><th>Assessment</th><th>Type</th></tr>';
 list.forEach((r,i)=>{const tr=t.insertRow();tr.insertCell().textContent=i+1;const a=document.createElement('a');
  a.href=r.url;a.target='_blank';a.textContent=r.name;tr.insertCell().appendChild(a);tr.insertCell().textContent=r.test_type});
 log.appendChild(t);log.scrollTop=log.scrollHeight}
document.getElementById('f').onsubmit=async e=>{e.preventDefault();const text=q.value.trim();if(!text)return;q.value='';
 add('u','You: '+text);msgs.push({role:'user',content:text});const w=add('a','Thinking...');
 try{const r=await fetch('/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({messages:msgs})});
  if(!r.ok)throw new Error('HTTP '+r.status);const j=await r.json();w.textContent='Assistant: '+j.reply;recs(j.recommendations||[]);
  msgs.push({role:'assistant',content:j.reply});}catch(err){w.className='m e';w.textContent='Error: '+err.message;msgs.pop()}};
document.getElementById('reset').onclick=()=>{msgs=[];log.innerHTML='';q.focus()};
</script></body></html>"""


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def index() -> str:
    return CHAT_PAGE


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
