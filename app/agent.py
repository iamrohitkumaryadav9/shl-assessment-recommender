"""Agent decision engine: CLARIFY / RECOMMEND (incl. REFINE) / COMPARE / CONFIRM / REFUSE.

The LLM proposes (planner) and selects among retrieved candidates (selector);
deterministic code decides what is allowed: guard rails, clarification budget,
turn cap, catalogue validation, exclusions and the response shape.
"""
from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field

from . import conversation as conv
from .catalog import Catalog, Product
from .llm import LLMClient, LLMError
from .prompts import (COMPARE_SYSTEM, COMPARE_USER, PLANNER_SYSTEM, PLANNER_USER, SELECTOR_SYSTEM,
                      SELECTOR_USER)
from .retrieval import BM25Index, candidate_pool

log = logging.getLogger(__name__)

REQUEST_BUDGET_S = 25.0  # hard limit is 30 s per call
MAX_RECS = 10
ACTIONS = {"clarify", "recommend", "compare", "confirm", "refuse"}

REFUSALS = {
    "injection": "I can only help select assessments from the SHL catalogue, and I can't change how I work or "
                 "recommend products that aren't in it. Tell me about the role you're hiring for and I'll suggest "
                 "suitable SHL assessments.",
    "legal": "That's a legal or regulatory question, which I can't advise on - your legal or compliance team is the "
             "right resource. I can help you choose SHL assessments for the role.",
    "off_topic": "I can only help with choosing SHL assessments. Tell me about the role or skills you want to "
                 "assess and I'll recommend options from the SHL catalogue.",
}
DEFAULT_QUESTION = ("Happy to help. What role are you hiring for, and what matters most to assess "
                    "(e.g. specific technical skills, cognitive ability, personality or behaviour)?")


@dataclass
class AgentReply:
    reply: str
    recommendations: list[Product] = field(default_factory=list)
    end_of_conversation: bool = False
    action: str = ""  # for logging/evaluation only; not part of the API response
    candidates: list[Product] = field(default_factory=list)  # retrieval pool, evaluation only

    def to_response(self) -> dict:
        return {
            "reply": self.reply,
            "recommendations": [p.to_recommendation() for p in self.recommendations[:MAX_RECS]],
            "end_of_conversation": bool(self.end_of_conversation),
        }


def format_shortlist(products: list[Product]) -> str:
    return "\n".join(f"{i}. {p.name} ({p.test_type})" for i, p in enumerate(products, 1))


def _as_list(v) -> list[str]:
    if isinstance(v, str):
        return [v] if v.strip() else []
    if isinstance(v, list):
        return [str(x).strip() for x in v if isinstance(x, (str, int, float)) and str(x).strip()]
    return []


def _as_str(v) -> str:
    return v.strip() if isinstance(v, str) and v.strip().lower() not in {"null", "none"} else ""


class Agent:
    def __init__(self, catalog: Catalog, index: BM25Index, llm: LLMClient):
        self.catalog, self.index, self.llm = catalog, index, llm
        # Number of spoken-language screens per language, derived from catalogue names.
        self.spoken_variants: dict[str, int] = {}
        for p in catalog.products:
            lang = conv.product_test_language(p.name)
            if lang and "spoken" in p.name.lower():
                self.spoken_variants[lang] = self.spoken_variants.get(lang, 0) + 1

    # ------------------------------------------------------------ entry point
    def respond(self, messages: list[dict]) -> AgentReply:
        deadline = time.monotonic() + REQUEST_BUDGET_S
        st = conv.build_state(messages, self.catalog)
        if not st.last_user.strip():
            return AgentReply(DEFAULT_QUESTION, action="clarify")

        # Deterministic guard: high-precision injection patterns never reach the planner.
        if conv.is_injection(st.last_user):
            return AgentReply(REFUSALS["injection"], action="refuse")

        try:
            plan = self._plan(st, deadline)
            used_llm = True
        except LLMError as e:
            log.warning("planner unavailable, using rules: %s", e)
            plan, used_llm = self._fallback_plan(st), False

        action = self._decide(plan, st)
        log.info("action=%s llm=%s turns=%d", action, used_llm, st.user_turns)

        if action == "refuse":
            kind = plan.get("refusal_type") if plan.get("refusal_type") in REFUSALS else "off_topic"
            return AgentReply(REFUSALS[kind], action="refuse")
        if action == "clarify":
            q = plan.get("clarifying_question") or DEFAULT_QUESTION
            return AgentReply(q, action="clarify")
        if action == "confirm":
            return AgentReply("Great - here is your confirmed shortlist:\n" + format_shortlist(st.previous_shortlist),
                              st.previous_shortlist, end_of_conversation=True, action="confirm")
        if action == "compare":
            return self._compare(plan, st, deadline)
        return self._recommend(plan, st, deadline, use_llm=used_llm)

    # --------------------------------------------------------------- planning
    def _plan(self, st: conv.ConversationState, deadline: float) -> dict:
        shortlist = ", ".join(p.name for p in st.previous_shortlist) or "none"
        raw = self.llm.complete_json(
            PLANNER_SYSTEM,
            PLANNER_USER.format(transcript=st.transcript(), user_turns=st.user_turns,
                                clarifications=st.clarifications_asked, shortlist=shortlist),
            deadline=deadline - 8,  # leave time for the selector call
            reasoning="none",  # extraction is easy; keep it fast
        )
        return self._normalize_plan(raw)

    @staticmethod
    def _normalize_plan(raw: dict) -> dict:
        action = _as_str(raw.get("action")).lower()
        return {
            "action": action if action in ACTIONS else "",
            "refusal_type": _as_str(raw.get("refusal_type")).lower(),
            "role": _as_str(raw.get("role")),
            "seniority": _as_str(raw.get("seniority")),
            "skills": _as_list(raw.get("skills")),
            "assessment_needs": _as_list(raw.get("assessment_needs")),
            "exclusions": _as_list(raw.get("exclusions")),
            "language": _as_str(raw.get("language")),
            "constraints": _as_str(raw.get("constraints")),
            "search_queries": _as_list(raw.get("search_queries")),
            "compare_targets": _as_list(raw.get("compare_targets")),
            "clarifying_question": _as_str(raw.get("clarifying_question")),
        }

    def _fallback_plan(self, st: conv.ConversationState) -> dict:
        last = st.last_user
        plan = self._normalize_plan({})
        if conv.is_legal(last):
            plan.update(action="refuse", refusal_type="legal")
        elif conv.is_compare(last):
            plan["action"] = "compare"
        elif st.previous_shortlist and conv.is_confirm(last) and len(last.split()) <= 12:
            plan["action"] = "confirm"
        elif conv.is_off_topic(last) and not st.previous_shortlist:
            plan.update(action="refuse", refusal_type="off_topic")
        elif conv.is_vague(st.all_user_text):
            plan["action"] = "clarify"
        else:
            plan["action"] = "recommend"
            terms = conv._ROLE_OR_SKILL.findall(st.all_user_text)
            plan["search_queries"] = list(dict.fromkeys(t.lower() for t in terms))
        return plan

    def _decide(self, plan: dict, st: conv.ConversationState) -> str:
        vague = conv.is_vague(st.all_user_text)
        action = plan["action"] or ("clarify" if vague else "recommend")
        if action == "confirm" and not st.previous_shortlist:
            action = "recommend"
        if action == "clarify":
            # Budget guard: never stall with repeated questions; the user may leave or hit the turn cap.
            stalled = (st.clarifications_asked >= conv.MAX_CLARIFICATIONS or st.user_turns >= 4
                       or bool(st.previous_shortlist) or conv.is_no_preference(st.last_user))
            if stalled and (not vague or st.user_turns >= 3):
                action = "recommend"
            if st.user_turns >= conv.MAX_USER_TURNS - 1:
                action = "recommend"
        # A short, signal-free opener ("I need an assessment") never yields a shortlist on turn 1.
        if (action == "recommend" and st.user_turns == 1 and not st.previous_shortlist and vague
                and len(st.all_user_text.split()) <= 8):
            action = "clarify"
        # Voice roles: the spoken-language screen depends on call language/accent. Ask once, if budget allows.
        already_asked = any(m["role"] == "assistant" and m["content"] == conv.CALL_LANGUAGE_QUESTION for m in st.messages)
        if (action == "recommend" and not st.previous_shortlist and not already_asked
                and conv.is_voice_role(st.all_user_text) and not conv.call_language_known(st.all_user_text)
                and st.clarifications_asked < conv.MAX_CLARIFICATIONS and st.user_turns < conv.MAX_USER_TURNS - 1
                and not conv.is_no_preference(st.last_user)):
            plan["clarifying_question"] = conv.CALL_LANGUAGE_QUESTION
            action = "clarify"
        # Voice role, language known but several accent variants exist for it in the catalogue: one follow-up,
        # only once a question has already been asked (it completes the language answer, never opens with it).
        langs = conv.languages_mentioned(st.all_user_text)
        multi = [l for l in langs if self.spoken_variants.get(l, 0) > 1]
        accent_asked = any(m["role"] == "assistant" and m["content"].startswith(conv.ACCENT_QUESTION[:40])
                           for m in st.messages)
        if (action == "recommend" and st.clarifications_asked >= 1 and not accent_asked and len(multi) == 1
                and conv.is_voice_role(st.all_user_text)
                and not st.previous_shortlist and not conv.accent_known(st.all_user_text)
                and st.clarifications_asked < conv.MAX_CLARIFICATIONS and st.user_turns < conv.MAX_USER_TURNS - 1
                and not conv.is_no_preference(st.last_user)):
            plan["clarifying_question"] = conv.ACCENT_QUESTION.format(lang=multi[0].capitalize())
            action = "clarify"
        # Questions or pushback about shortlisted items are in scope, even if the planner called them off-topic.
        if (action == "refuse" and plan["refusal_type"] not in ("legal", "injection") and st.previous_shortlist
                and not conv.has_off_topic_signal(st.last_user) and not conv.is_legal(st.last_user)
                and self._mentions_any(st.last_user, st.previous_shortlist, prefix=False)):
            action = "compare"
        return action

    def _mentions_any(self, text: str, products: list[Product], prefix: bool = True) -> list[Product]:
        """Products referred to in `text` by a distinctive name word or alias.

        prefix=True also matches word prefixes ('REST' -> 'RESTful'), used for short "drop X" objects.
        """
        generic = {"new", "shl", "level", "test", "tests", "the", "and", "report", "interactive", "verify", "for",
                   "with", "skills", "development", "assessment", "questionnaire", "general"}
        twords = [w for w in re.findall(r"[a-z0-9+]+", text.lower()) if len(w) > 2 and w not in generic]
        hits = []
        for p in products:
            aliases = {a for a, ap in self.catalog.aliases.items() if ap == p}
            pwords = [w for w in re.findall(r"[a-z0-9+]+", p.name.lower()) if len(w) > 2 and w not in generic]
            word_hit = any(tw in pwords or (prefix and any(pw.startswith(tw) for pw in pwords)) for tw in twords)
            alias_hit = any(re.search(rf"(?<![\w+]){re.escape(a)}(?![\w+])", text.lower()) for a in aliases)
            if word_hit or alias_hit:
                hits.append(p)
        return hits

    # --------------------------------------------------------- recommendation
    def _resolve(self, names: list[str]) -> list[Product]:
        out: list[Product] = []
        for n in names:
            p = self.catalog.by_name(n)
            if p is None:
                ms = self.catalog.find_mentions(n)
                p = ms[0] if ms else None
            if p and p not in out:
                out.append(p)
        return out

    def _exclusions(self, plan: dict, st: conv.ConversationState) -> set[str]:
        excluded = {p.url for p in self._resolve(plan["exclusions"])}
        # Explicit "drop/remove X" in the latest message, resolved against the current shortlist.
        # Only the object right after the verb counts ("Drop REST - ... Spring ..." must not drop Spring).
        frags = re.findall(r"\b(?:drop|remove|exclude|skip|without)\s+(?:the\s+)?([^.,;:!?—–-]+)", st.last_user, re.I)
        for frag in frags:
            head = " ".join(frag.split()[:3])
            for p in self._mentions_any(head, st.previous_shortlist):
                excluded.add(p.url)
        return excluded

    def _recommend(self, plan: dict, st: conv.ConversationState, deadline: float, use_llm: bool) -> AgentReply:
        explicit = self.catalog.find_mentions(st.last_user) + self._resolve(
            [a for a in self.catalog.aliases if re.search(rf"(?<![\w+]){re.escape(a)}(?![\w+])", st.last_user.lower())])
        excluded = self._exclusions(plan, st)
        queries = plan["search_queries"] + plan["skills"] + plan["assessment_needs"]
        context = " ".join([plan["role"], plan["seniority"], " ".join(plan["skills"]), st.all_user_text[-3000:]])
        # Language-proficiency tests only when that language must be measured (not for "bilingual" or
        # "assessed in Spanish"); filtering the pool lets the selector use the slot for something relevant.
        pool = [p for p in candidate_pool(self.index, queries, context, extra=st.previous_shortlist + explicit)
                if p.url not in excluded and conv.allowed_language_test(p.name, st.all_user_text)]

        selected: list[Product] = []
        reply_text = ""
        if use_llm and deadline - time.monotonic() > 4:
            try:
                selected, reply_text = self._select(plan, st, pool, deadline)
            except LLMError as e:
                log.warning("selector unavailable, using ranking fallback: %s", e)
        if not selected:
            selected = self._fallback_select(plan, st, pool)
            reply_text = "Based on what you've described, here is a shortlist from the SHL catalogue."
        selected = [p for p in selected if p.url not in excluded][:MAX_RECS]
        if not selected:  # never return an empty shortlist from the recommend branch
            return AgentReply(DEFAULT_QUESTION, action="clarify")
        reply = f"{reply_text.strip()}\n\n{format_shortlist(selected)}"
        return AgentReply(reply, selected, action="recommend", candidates=pool)

    def _select(self, plan: dict, st: conv.ConversationState, pool: list[Product], deadline: float):
        req_lines = [f"{k}: {v if isinstance(v, str) else ', '.join(v)}" for k, v in plan.items()
                     if k not in {"action", "refusal_type", "search_queries", "compare_targets", "clarifying_question"} and v]
        raw = self.llm.complete_json(
            SELECTOR_SYSTEM,
            SELECTOR_USER.format(
                requirements="\n".join(req_lines) or "(see latest message)",
                shortlist=", ".join(f"[{p.id}] {p.name}" for p in st.previous_shortlist) or "none",
                latest=st.last_user[:conv.MAX_MSG_CHARS],
                candidates="\n".join(p.compact() for p in pool),
            ),
            deadline=deadline,
        )
        allowed = {p.id: p for p in pool}
        ids = raw.get("ids") or []
        chosen: list[Product] = []
        rejected = 0
        for i in ids if isinstance(ids, list) else []:
            try:
                p = allowed.get(int(i))  # anything not in the candidate pool is dropped: no hallucinations
            except (TypeError, ValueError):
                p = None
            if p is None:
                rejected += 1
            elif p not in chosen:
                chosen.append(p)
        reply = _as_str(raw.get("reply"))
        if rejected:
            # The prose may describe the rejected items; don't let it contradict the list.
            log.warning("selector returned %d ids outside the candidate pool", rejected)
            reply = "Here is a shortlist from the SHL catalogue that fits what you've described."
        return chosen, reply

    def _fallback_select(self, plan: dict, st: conv.ConversationState, pool: list[Product]) -> list[Product]:
        """No-LLM ranking: keep the current shortlist, add the best hit per query, then personality."""
        pool_urls = {p.url for p in pool}
        chosen = [p for p in st.previous_shortlist if p.url in pool_urls]
        for q in plan["search_queries"] + plan["skills"]:
            for p, _ in self.index.search(q, 3):
                if p.url in pool_urls and p not in chosen:
                    chosen.append(p)
                    break
        if len(chosen) < 3:
            for p, _ in self.index.search(st.all_user_text, 5):
                if p.url in pool_urls and p not in chosen:
                    chosen.append(p)
        opq = self.catalog.by_name("Occupational Personality Questionnaire OPQ32r")
        if opq and opq.url in pool_urls and opq not in chosen and len(chosen) < MAX_RECS:
            chosen.append(opq)
        return chosen[:7]

    # ------------------------------------------------------------- comparison
    def _compare(self, plan: dict, st: conv.ConversationState, deadline: float) -> AgentReply:
        targets = self._resolve(plan["compare_targets"])
        for p in self.catalog.find_mentions(st.last_user):
            if p not in targets:
                targets.append(p)
        for alias, p in self.catalog.aliases.items():
            if re.search(rf"(?<![\w+]){re.escape(alias)}(?![\w+])", st.last_user.lower()) and p not in targets:
                targets.append(p)
        keep = st.previous_shortlist  # comparing must not wipe the shortlist the user is working on
        if not targets and keep:
            # A question about the current shortlist ("is the Advanced level right?"): ground it in those records.
            targets = list(keep)
        if not targets:
            return AgentReply("I couldn't find those assessments in the SHL catalogue, so I can't compare them. "
                              "Could you give the exact product names?", keep, action="compare")
        targets = targets[:8]
        records = "\n\n".join(p.full_record() for p in targets)
        try:
            raw = self.llm.complete_json(COMPARE_SYSTEM, COMPARE_USER.format(records=records, question=st.last_user[:2000]),
                                         deadline=deadline, max_tokens=2000)
            text = _as_str(raw.get("reply"))
            if not text:
                raise LLMError("empty compare reply")
        except LLMError:
            text = "From the SHL catalogue:\n" + "\n".join(
                f"- {p.name}: type {p.test_type} ({', '.join(p.keys)}); duration {p.duration or 'not listed'}; "
                f"{p.description.strip()[:220]}" for p in targets)
        if keep:
            text += "\n\nYour current shortlist is unchanged:\n" + format_shortlist(keep)
        return AgentReply(text, keep, action="compare")
