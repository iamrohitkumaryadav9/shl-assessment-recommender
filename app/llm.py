"""Thin LLM client over the OpenAI-compatible endpoint (LiteLLM proxy).

Reads only OPENAI_API_KEY and OPENAI_BASE_URL. Every call is bounded by a
deadline, and failures raise LLMError so the agent can fall back to
deterministic logic instead of breaking the response contract.
"""
from __future__ import annotations

import json
import logging
import os
import re
import time

log = logging.getLogger(__name__)

CHAT_MODEL = "claude-haiku-5.5"


class LLMError(RuntimeError):
    pass


class LLMClient:
    def __init__(self, api_key: str | None = None, base_url: str | None = None, model: str = CHAT_MODEL):
        self.api_key = api_key if api_key is not None else os.getenv("OPENAI_API_KEY", "")
        self.base_url = base_url if base_url is not None else os.getenv("OPENAI_BASE_URL", "")
        self.model = model
        self._client = None
        # Cumulative usage, for evaluation/cost reporting only (not per-conversation state).
        self.usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    def _get(self):
        if self._client is None:
            from openai import OpenAI  # imported lazily: startup must not depend on it

            kwargs = {"api_key": self.api_key, "max_retries": 0}
            if self.base_url:
                kwargs["base_url"] = self.base_url
            self._client = OpenAI(**kwargs)
        return self._client

    def complete_json(self, system: str, user: str, deadline: float, max_tokens: int = 3000,
                      reasoning: str | None = "low") -> dict:
        """Call the chat model and parse a JSON object; one retry if time allows.

        The model emits hidden reasoning tokens that count against max_tokens,
        so max_tokens is generous and reasoning effort is set per call
        ("none" for the fast planner, "low" for selection/comparison).
        """
        if not self.available:
            raise LLMError("no API key configured")
        last_err: Exception | None = None
        for attempt in range(2):
            remaining = deadline - time.monotonic()
            if remaining < 3:
                break
            try:
                extra = {"reasoning_effort": reasoning} if reasoning else {}
                resp = self._get().chat.completions.create(
                    model=self.model,
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                    temperature=0,
                    max_tokens=max_tokens,
                    timeout=min(remaining - 1, 14),
                    **extra,
                )
                self.usage["calls"] += 1
                if getattr(resp, "usage", None):
                    self.usage["prompt_tokens"] += resp.usage.prompt_tokens or 0
                    self.usage["completion_tokens"] += resp.usage.completion_tokens or 0
                text = resp.choices[0].message.content or ""
                return parse_json_object(text)
            except Exception as e:  # network, timeout, HTTP or parse errors
                last_err = e
                log.warning("LLM call failed (attempt %d): %s", attempt + 1, type(e).__name__)
                if type(e).__name__ == "BadRequestError" and reasoning:
                    reasoning = None  # endpoint may not support the parameter: retry without it
        raise LLMError(str(last_err) if last_err else "deadline exceeded")


def parse_json_object(text: str) -> dict:
    """Extract the first JSON object from a model reply (tolerates ``` fences and prose)."""
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if fenced:
        text = fenced.group(1)
    start = text.find("{")
    if start == -1:
        raise ValueError("no JSON object in LLM reply")
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                obj = json.loads(text[start : i + 1])
                if not isinstance(obj, dict):
                    raise ValueError("LLM JSON is not an object")
                return obj
    raise ValueError("unterminated JSON object in LLM reply")
