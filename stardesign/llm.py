"""Wrappers over the SciLifeLab Open LLM (OpenAI-compatible) API.

`LLM` is one model. `LLMRouter` gives each agent role its own model(s):

    OPENLLM_MODEL                 default for every role (empty = first listed chat model)
    OPENLLM_MODEL_ASSEMBLER       }  override per role. The two proposer roles also accept a
    OPENLLM_MODEL_REVISER         }  comma-separated list: every model proposes and the
                                     validated proposals are merged (more diverse candidates).
    OPENLLM_MODEL_DIAGNOSTICIAN   one model; writes the per-round explanation
    OPENLLM_MODEL_REPORTER        one model; writes the report summary

All agent logic works without any of this: a missing key or `enabled=False` makes every call
return None and callers fall back to their deterministic policy. LLM output is untrusted;
callers validate it before use. The scorer never calls an LLM.
"""
from __future__ import annotations

import json
import os
import re
from collections import Counter
from typing import Any

from dotenv import load_dotenv

ROLES = ("assembler", "diagnostician", "reviser", "reporter")
PROPOSER_ROLES = ("assembler", "reviser")  # these may use several models at once
# Embedding / reranking models cannot chat; never pick one as the automatic default.
NON_CHAT = re.compile(r"bge|embed|e5-|gte-|rerank|minilm", re.I)


def chat_models(client: Any) -> list[str]:
    """Models the endpoint lists that can chat, in listed order."""
    ids = [m.id for m in client.models.list().data]
    return [i for i in ids if not NON_CHAT.search(i)] or ids


class LLM:
    """One model behind the OpenAI-compatible endpoint."""

    def __init__(self, enabled: bool = True, client: Any = None, model: str | None = None):
        load_dotenv()
        self.last_error: str | None = None
        self.calls = 0
        self.model = model or None  # None = pick the first listed chat model on first use
        self.client = client
        if client is None and enabled and os.getenv("OPENLLM_API_KEY"):
            from openai import OpenAI

            self.client = OpenAI(
                api_key=os.environ["OPENLLM_API_KEY"],
                base_url=os.getenv("OPENLLM_BASE_URL", "https://openllm.scilifelab.se/api"),
                timeout=90.0,
            )
        self.enabled = bool(enabled and self.client is not None)

    def _model(self) -> str:
        if not self.model:
            self.model = chat_models(self.client)[0]
        return self.model

    def chat(self, system: str, user: str, temperature: float = 0.3) -> str | None:
        if not self.enabled:
            return None
        self.last_error = None  # describes the latest call only
        try:
            self.calls += 1
            r = self.client.chat.completions.create(
                model=self._model(),
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                temperature=temperature,
                max_tokens=1500,
            )
            if getattr(r.choices[0], "finish_reason", None) == "length":  # JSON cut off mid-way looks like 'bad JSON'; say why
                self.last_error = "reply cut off at max_tokens"
            return r.choices[0].message.content or ""
        except Exception as e:  # network, auth, model errors: degrade, don't crash the graph
            self.last_error = f"{type(e).__name__}: {e}"
            return None

    def json(self, system: str, user: str, temperature: float = 0.3) -> dict | None:
        text = self.chat(system + "\nReply with a single JSON object and nothing else.", user, temperature=temperature)
        if text is None:  # the error is already recorded by chat()
            return None
        if not text.strip():  # e.g. a reasoning model that spent its whole token budget before answering
            self.last_error = "empty reply (token budget spent before the answer?)"
            return None
        cut = self.last_error == "reply cut off at max_tokens"  # keep the real cause if the JSON is merely incomplete
        m = re.search(r"\{.*\}", text, flags=re.S)
        if not m:
            self.last_error = "reply cut off at max_tokens (no complete JSON)" if cut else "no JSON object in reply"
            return None
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError as e:
            self.last_error = "reply cut off at max_tokens (incomplete JSON)" if cut else f"bad JSON: {e}"
            return None
        return obj if isinstance(obj, dict) else None


class _Bound:
    """An LLM seen by one role; counts that role's calls so reports can say who did what."""

    def __init__(self, llm: LLM, role: str, tally: Counter):
        self._llm, self._role, self._tally = llm, role, tally

    @property
    def enabled(self) -> bool:
        return self._llm.enabled

    @property
    def model(self) -> str | None:
        return self._llm.model

    @property
    def last_error(self) -> str | None:
        return self._llm.last_error

    def chat(self, *a, **k) -> str | None:
        before = self._llm.calls
        out = self._llm.chat(*a, **k)
        if self._llm.calls > before:
            self._tally[(self._role, self._llm.model)] += 1
        return out

    def json(self, *a, **k) -> dict | None:
        before = self._llm.calls
        out = self._llm.json(*a, **k)
        if self._llm.calls > before:
            self._tally[(self._role, self._llm.model)] += 1
        return out


class LLMRouter:
    """Per-role models. Proposer roles hold a list of models; the others use the first."""

    def __init__(self, by_role: dict[str, list[LLM]]):
        self._tally: Counter = Counter()
        self._by_role = {r: [_Bound(l, r, self._tally) for l in by_role[r]] for r in ROLES}
        self._unique = {id(l): l for ls in by_role.values() for l in ls}.values()

    # -- construction -------------------------------------------------------------------------
    @classmethod
    def single(cls, llm: LLM) -> "LLMRouter":
        """One LLM object for every role (what a plain `llm=` argument means)."""
        return cls({r: [llm] for r in ROLES})

    @classmethod
    def from_env(cls, enabled: bool = True, client: Any = None) -> "LLMRouter":
        load_dotenv()
        base = LLM(enabled=enabled, client=client)
        if not base.enabled:
            return cls.single(base)

        def spec(role: str) -> list[str | None]:
            raw = os.getenv(f"OPENLLM_MODEL_{role.upper()}") or os.getenv("OPENLLM_MODEL") or ""
            names = [x.strip() for x in raw.split(",") if x.strip()] or [None]
            return names if role in PROPOSER_ROLES else names[:1]

        return cls({r: [LLM(client=base.client, model=m) for m in spec(r)] for r in ROLES})

    # -- what the graph uses ------------------------------------------------------------------
    @property
    def assembler(self) -> list[_Bound]:
        return self._by_role["assembler"]

    @property
    def reviser(self) -> list[_Bound]:
        return self._by_role["reviser"]

    @property
    def diagnostician(self) -> _Bound:
        return self._by_role["diagnostician"][0]

    @property
    def reporter(self) -> _Bound:
        return self._by_role["reporter"][0]

    @property
    def enabled(self) -> bool:
        return any(l.enabled for l in self._unique)

    @property
    def calls(self) -> int:
        return sum(l.calls for l in self._unique)

    @property
    def last_error(self) -> str | None:
        return next((l.last_error for l in self._unique if l.last_error), None)

    def models_used(self) -> dict[str, list[str]]:
        """role -> models that actually answered at least one call from that role."""
        out: dict[str, list[str]] = {}
        for (role, model), _n in self._tally.items():
            out.setdefault(role, [])
            if model not in out[role]:
                out[role].append(model)
        return out

    def calls_by_role(self) -> dict[str, int]:
        out: Counter = Counter()
        for (role, _m), n in self._tally.items():
            out[role] += n
        return dict(out)
