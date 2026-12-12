"""Retrieval-only experiment: BM25 vs embeddings vs hybrid (RRF) on identical data.

Query per trace = all user turns concatenated (no LLM rewriting), labels = the
trace's final shortlist. Reports label recall@K of the ranked catalogue, plus
the anchor-augmented pool the agent actually uses. Embeddings are computed with
text-embedding-3-small via OPENAI_BASE_URL and cached locally in eval_results/.

  python -m eval.retrieval_experiment
"""
from __future__ import annotations

import json
import math
import time

from eval.run_eval import ROOT, parse_case  # also loads .env for local runs
from app.catalog import load_catalog
from app.llm import LLMClient
from app.retrieval import BM25Index

EMB_MODEL = "text-embedding-3-small"
CACHE = ROOT / "eval_results" / "catalog_embeddings.json"


def doc_text(p) -> str:
    return f"{p.name}. {', '.join(p.keys)}. {p.description}"


def embed(client, texts: list[str]) -> list[list[float]]:
    out = []
    for i in range(0, len(texts), 100):
        r = client.embeddings.create(model=EMB_MODEL, input=texts[i:i + 100])
        out += [d.embedding for d in r.data]
    return out


def cos(a, b) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def recall(ranked_urls: list[str], labels: list[str], k: int) -> float:
    top = set(ranked_urls[:k])
    return sum(u in top for u in labels) / len(labels)


def main() -> None:
    cat = load_catalog()
    bm25 = BM25Index(cat)
    client = LLMClient()._get()
    if CACHE.exists():
        doc_vecs = json.loads(CACHE.read_text())
    else:
        CACHE.parent.mkdir(exist_ok=True)
        doc_vecs = embed(client, [doc_text(p) for p in cat.products])
        CACHE.write_text(json.dumps(doc_vecs))
    cases = [parse_case(p) for p in sorted((ROOT / "sample_cases").glob("C*.md"), key=lambda p: int(p.stem[1:]))]
    anchors = [p.url for p in cat.anchors]
    ks = [5, 10, 20, 40]
    agg = {m: {k: 0.0 for k in ks} for m in ["bm25", "embed", "hybrid", "bm25+anchors"]}
    q_latency = []
    for c in cases:
        q = " ".join(c["users"])
        b = [p.url for p, _ in bm25.search(q, len(cat))]
        t0 = time.monotonic()
        qv = embed(client, [q])[0]
        q_latency.append(time.monotonic() - t0)
        sims = sorted(range(len(cat)), key=lambda i: cos(qv, doc_vecs[i]), reverse=True)
        e = [cat.products[i].url for i in sims]
        rrf: dict[str, float] = {}
        for ranking in (b, e):
            for r, u in enumerate(ranking):
                rrf[u] = rrf.get(u, 0) + 1 / (60 + r)
        h = sorted(rrf, key=rrf.get, reverse=True)
        ba = anchors + [u for u in b if u not in anchors]
        for name, ranking in [("bm25", b), ("embed", e), ("hybrid", h), ("bm25+anchors", ba)]:
            for k in ks:
                agg[name][k] += recall(ranking, c["expected"], k) / len(cases)
    print(f"{'method':<14}" + "".join(f"R@{k:<6}" for k in ks))
    for name, row in agg.items():
        print(f"{name:<14}" + "".join(f"{row[k]:<8.3f}" for k in ks))
    print(f"query embedding latency: mean {sum(q_latency) / len(q_latency):.2f}s, max {max(q_latency):.2f}s")


if __name__ == "__main__":
    main()
