"""Lexical retrieval: a small, dependency-free BM25 over the catalogue.

Why BM25 and not embeddings: the catalogue is 377 short records whose
discriminating signal is mostly proper nouns (Java, Spring, HIPAA, SVAR,
Excel). The LLM planner rewrites the conversation into catalogue-style search
queries, which removes most of the vocabulary-mismatch problem embeddings
would solve, without adding a startup-time network dependency.
"""
from __future__ import annotations

import math
import re
from collections import Counter

from .catalog import Catalog, Product

_STOP = set(
    "a an and are as at be by for from has have in is it its of on or that the their this to was were will with "
    "who which you your we our they them can may also using use used how what new test tests assessment assessments "
    "candidate candidates level measures measure designed knowledge".split()
)

# Spell out symbols that the tokenizer would otherwise destroy.
_SYMBOLS = [
    (r"c\+\+", " cplusplus "),
    (r"c#", " csharp "),
    (r"\.net\b", " dotnet "),
    (r"\bg\+", " gplus "),
    (r"node\.js", " nodejs "),
    (r"react\.js", " reactjs "),
]

# Light query-side synonym expansion for frequent hiring vocabulary.
_SYNONYMS = {
    "personality": ["personality", "behavior", "behavioural", "opq"],
    "cognitive": ["cognitive", "reasoning", "ability", "aptitude", "verify"],
    "sjt": ["situational", "judgment", "scenarios"],
    "situational": ["situational", "judgment", "scenarios"],
    "numerical": ["numerical", "reasoning"],
    "verbal": ["verbal", "reasoning", "comprehension"],
    "excel": ["excel"],
    "spreadsheet": ["excel"],
    "customer": ["customer", "service"],
    "call": ["call", "contact", "center", "phone"],
    "safety": ["safety", "dependability"],
    "leadership": ["leadership", "leader", "executive", "manager"],
    "coding": ["coding", "programming", "automata"],
    "developer": ["developer", "development", "programming"],
    "javascript": ["javascript", "js"],
}


def tokenize(text: str) -> list[str]:
    t = text.lower().replace("–", "-")
    for pat, rep in _SYMBOLS:
        t = re.sub(pat, rep, t)
    toks = re.findall(r"[a-z0-9]+", t)
    out = []
    for tok in toks:
        if tok in _STOP or len(tok) < 2 and not tok.isdigit():
            continue
        # crude plural stemming keeps "simulations" ~ "simulation"
        if len(tok) > 4 and tok.endswith("s") and not tok.endswith("ss"):
            tok = tok[:-1]
        out.append(tok)
    return out


def _doc_text(p: Product) -> str:
    # Name carries the most signal, so it is repeated (simple field boosting).
    return " ".join([p.name] * 3 + list(p.keys) + [p.description] + list(p.job_levels))


class BM25Index:
    def __init__(self, catalog: Catalog, k1: float = 1.4, b: float = 0.75):
        self.catalog = catalog
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(_doc_text(p))) for p in catalog.products]
        self.lens = [sum(d.values()) for d in self.docs]
        self.avglen = sum(self.lens) / len(self.lens)
        df: Counter = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def _expand(self, query: str) -> list[str]:
        toks = tokenize(query)
        out = list(toks)
        for t in toks:
            out.extend(_SYNONYMS.get(t, []))
        return out

    def scores(self, query: str) -> list[float]:
        q = Counter(self._expand(query))
        res = [0.0] * len(self.docs)
        for term, qtf in q.items():
            idf = self.idf.get(term)
            if idf is None:
                continue
            for i, d in enumerate(self.docs):
                tf = d.get(term)
                if tf:
                    denom = tf + self.k1 * (1 - self.b + self.b * self.lens[i] / self.avglen)
                    res[i] += idf * tf * (self.k1 + 1) / denom * (1 + 0.2 * (qtf - 1))
        return res

    def search(self, query: str, k: int = 10) -> list[tuple[Product, float]]:
        s = self.scores(query)
        ranked = sorted(range(len(s)), key=lambda i: s[i], reverse=True)
        return [(self.catalog.products[i], s[i]) for i in ranked[:k] if s[i] > 0]


def candidate_pool(index: BM25Index, queries: list[str], context: str, extra: list[Product] | None = None,
                   per_query: int = 6, context_k: int = 15, limit: int = 75) -> list[Product]:
    """Candidates for the selector.

    - `extra` (current shortlist, products the user named) and the anchors are always included.
    - Per-query hits are interleaved round-robin (rank 1 of every query, then rank 2, ...),
      so one frequent term ("java") can't crowd out a rarer requested one ("docker"),
      and the size cap trims the weakest hits rather than whole queries.
    - Hits for the whole conversation context fill the remaining room.
    """
    pool: list[Product] = []

    def add(p: Product) -> None:
        if p not in pool:
            pool.append(p)

    for p in list(extra or []) + index.catalog.anchors:
        add(p)
    ranked = [[p for p, _ in index.search(q, per_query)] for q in dict.fromkeys(queries[:15])]
    for rank in range(per_query):
        for hits in ranked:
            if rank < len(hits) and len(pool) < limit:
                add(hits[rank])
    for p, _ in index.search(context, context_k):
        if len(pool) < limit:
            add(p)
    return pool
