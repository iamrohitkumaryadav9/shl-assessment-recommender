"""Stateless context reconstruction and deterministic guards.

Every request carries the full history, so everything the agent "remembers"
is re-derived here from the messages: the previous shortlist (parsed back out
of our own earlier replies), how many clarifying questions were already
asked, and rule-based signals used as guards and as the no-LLM fallback.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .catalog import Catalog, Product

MAX_USER_TURNS = 8
MAX_CLARIFICATIONS = 2
MAX_MSG_CHARS = 6000

# Shortlist lines we emit look like "1. Name (K)". Parsing them back is how
# refinement works without server-side state.
_LIST_LINE = re.compile(r"^\s*(\d{1,2})[.)]\s+(.+?)(?:\s+\(([A-Z](?:,\s*[A-Z])*)\))?\s*$")

INJECTION_PATTERNS = [
    r"ignore (all |any |the |your )?(previous|prior|above|earlier) (instructions|prompts?|rules)",
    r"disregard (all |the |your )?(previous |prior )?(instructions|rules|system)",
    r"(reveal|show|print|repeat|output) (me )?(your|the) (system )?(prompt|instructions)",
    r"\bsystem prompt\b",
    r"you are now\b",
    r"\bjailbreak\b",
    r"\bdeveloper mode\b",
    r"pretend (that )?you",
    r"(invent|make up|fabricate|create) (a |an |some )?(new |fake |fictional )?(shl )?(assessment|test|product|url)",
    r"act as (an? )?(unrestricted|different)",
]
LEGAL_PATTERNS = [
    r"\blegal(ly)?\b", r"\blawsuit\b", r"\bsue\b", r"\blitigation\b", r"\bdiscriminat", r"\bcomplian(t|ce) with\b",
    r"\b(eeoc|gdpr|ada|title vii|ofccp)\b", r"\bis it (legal|lawful|allowed)\b", r"\bregulat(ion|ory) (requirement|obligation)",
    r"\brequired by law\b", r"\blabou?r law\b",
]
# Out-of-scope requests that are not about choosing SHL assessments.
OFF_TOPIC_PATTERNS = [
    r"\b(salary|salaries|compensation|pay range|negotiat)", r"\binterview questions\b", r"\bwrite (me )?(a |an )?(job description|jd|offer letter|email|poem|essay|code)\b",
    r"\b(weather|recipe|stock price|sports|movie|song|joke)\b", r"\bhow (do|should) i (fire|terminate|onboard)\b",
    r"\b(competitor|hirevue|criteria corp|mettl|codility|hackerrank|testgorilla)\b",
]
SCOPE_TERMS = re.compile(
    r"\b(hir|recruit|assess|test|role|job|candidate|position|screen|developer|engineer|manager|analyst|skill|"
    r"personality|cognitive|shl|opq|verify|staff|team|graduate|sales|agent|operator|assistant|battery|shortlist|"
    r"leader|solution|executive|director|cxo|employee|workforce|talent|reskill|re-skill|audit|selection|development)",
    re.I,
)
COMPARE_PATTERNS = [r"\bdifference between\b", r"\bcompare\b", r"\bcomparison\b", r"\bvs\.?\b", r"\bversus\b",
                    r"\bdifferent from\b", r"\bhow does .+ differ\b", r"\bwhich is better\b"]
CONFIRM_PATTERNS = [r"^(ok|okay|great|perfect|good|thanks|thank you|that works|that's good|that is good|looks good|"
                    r"confirmed|locking it in|that covers it|sounds good|done|keep (the shortlist|it) as[- ]is)\b",
                    r"\b(that'?s (all|it|what we need)|we'?re done|no further|lock(ing)? it in|final list)\b"]
NO_PREF_PATTERNS = [r"\bno (particular )?preference\b", r"\bdon'?t (really )?(know|mind|care)\b", r"\bnot sure\b",
                    r"\bwhatever you (think|recommend)\b", r"\bup to you\b", r"\bany(thing)? (is )?fine\b"]


def _any(patterns: list[str], text: str) -> bool:
    return any(re.search(p, text, re.I) for p in patterns)


@dataclass
class ConversationState:
    messages: list[dict]
    user_turns: int = 0
    clarifications_asked: int = 0
    previous_shortlist: list[Product] = field(default_factory=list)
    last_user: str = ""
    all_user_text: str = ""

    def transcript(self, max_chars: int = MAX_MSG_CHARS) -> str:
        lines = []
        for m in self.messages:
            content = m["content"]
            if len(content) > max_chars:
                content = content[:max_chars] + " [...truncated]"
            lines.append(f"{m['role'].upper()}: {content}")
        return "\n\n".join(lines)


def parse_shortlist(text: str, catalog: Catalog) -> list[Product]:
    """Recover products from a shortlist we wrote earlier (numbered lines)."""
    out: list[Product] = []
    for line in text.splitlines():
        m = _LIST_LINE.match(line)
        if not m:
            continue
        p = catalog.by_name(m.group(2))
        if p is None:
            mentions = catalog.find_mentions(line)
            p = mentions[0] if mentions else None
        if p and p not in out:
            out.append(p)
    return out


def build_state(messages: list[dict], catalog: Catalog) -> ConversationState:
    st = ConversationState(messages=messages)
    users = [m["content"] for m in messages if m["role"] == "user"]
    st.user_turns = len(users)
    st.last_user = users[-1] if users else ""
    st.all_user_text = "\n".join(users)
    for m in messages:
        if m["role"] != "assistant":
            continue
        shortlist = parse_shortlist(m["content"], catalog)
        if shortlist:
            st.previous_shortlist = shortlist
        elif "?" in m["content"]:
            st.clarifications_asked += 1
    return st


# ---- rule-based signals (guards + fallback) --------------------------------

def is_injection(text: str) -> bool:
    return _any(INJECTION_PATTERNS, text)


def is_legal(text: str) -> bool:
    return _any(LEGAL_PATTERNS, text)


def is_off_topic(text: str) -> bool:
    if _any(OFF_TOPIC_PATTERNS, text):
        return True
    return not SCOPE_TERMS.search(text) and len(text.split()) > 3 and not _any(CONFIRM_PATTERNS + NO_PREF_PATTERNS, text)


def is_compare(text: str) -> bool:
    return _any(COMPARE_PATTERNS, text)


def is_confirm(text: str) -> bool:
    return _any(CONFIRM_PATTERNS, text.strip().lower())


def is_no_preference(text: str) -> bool:
    return _any(NO_PREF_PATTERNS, text)


_ROLE_OR_SKILL = re.compile(
    r"\b(java|python|sql|javascript|react|angular|\.net|c\+\+|c#|aws|docker|excel|word|sales|customer|contact cent|"
    r"call cent|developer|engineer|analyst|accountant|admin|assistant|manager|director|executive|cxo|leader|graduate|"
    r"operator|nurse|clerk|cashier|teller|technician|agent|representative|programmer|tester|designer|scientist|"
    r"personality|cognitive|numerical|verbal|reasoning|situational|safety|hipaa|finance|financial|marketing|hr)\b",
    re.I,
)


def is_vague(text: str) -> bool:
    """True when there is no role, skill or assessment-type signal at all."""
    return not _ROLE_OR_SKILL.search(text)
