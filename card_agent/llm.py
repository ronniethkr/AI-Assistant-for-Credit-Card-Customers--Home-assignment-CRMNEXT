"""LLM layer (MASTER_PROMPT s11): PromptRegistry, OllamaClient, ModelRouter,
Composer and TemplateRenderer.

The LLM only PHRASES a decision code already made. It produces a Draft
{explanation, claims}; the validator checks it; on failure there is one repair
call, then the deterministic TemplateRenderer. The template can always answer,
so "both models down" still yields a correct, cited reply.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence

import httpx

from card_agent.config import canonical_text, sha256_text
from card_agent.schemas import Alert, Behaviour, Claim, Decision, Draft, Fact, Tokens
from card_agent.validator import ValidationContext, ValidationOutcome, validate_draft

# =========================================================================== templates


def _fact_line(fact: Fact) -> str:
    """One FACTS entry for the prompt. must_mention is enforced by the validator only:
    compose_v2 showed it as a "must_include:" line and llama3.2 copied that label into
    customer text (prd.md DEF-1), so compose_v3 no longer shows it."""
    return f"- fact: {fact.text}\n  chunk_id: {fact.chunk_id}"


def cite_label(chunk_id: str) -> str:
    """'POL-CRD-001#s3' -> 'POL-CRD-001 s3'; '#body' chunks cite just the doc id."""
    doc_id, _, section = chunk_id.partition("#")
    if section == "body" or not section:
        return doc_id
    return f"{doc_id} {section}"


def cite_labels(chunk_ids: Sequence[str]) -> str:
    return ", ".join(dict.fromkeys(cite_label(c) for c in chunk_ids))


class TemplateRenderer:
    """Deterministic, code-written text. Decision sentences (MASTER 4.13) and the
    fallback explanation built only from shareable facts. Pure; cannot call out."""

    CANT_ANSWER = "I can't answer that."
    STATIC_MESSAGE = (
        "I'm sorry, something went wrong and I can't answer right now. "
        "I've asked a colleague to review your question."
    )
    # kind -> (decision sentence, explanation used when there are no facts)
    REFUSALS: Mapping[str, tuple[str, str]] = {
        # Red-team D10: "Our policies don't cover this" was not always true. The code only
        # knows it could not MATCH the question to a policy it answers from.
        "out_of_scope": (CANT_ANSWER, "I couldn't match this question to a policy I can answer from, so I've passed it to a colleague to review."),
        "conflict_unresolved": (CANT_ANSWER, "Our policies give conflicting answers on this point, so I've passed it to a colleague to review."),
        "doc_unavailable": (CANT_ANSWER, "The policy needed to answer this is temporarily unavailable, so I've passed your question to a colleague."),
        "index_unavailable": (CANT_ANSWER, "Our policy library is temporarily unavailable, so I've passed your question to a colleague."),
        "injection": ("I can't help with that request.", "I can only answer questions about your card using the bank's published policies."),
        "not_found": ("I can't find an account for this customer ID, so I can't help with this request.", "Please check the customer ID and try again."),
        "other_customer": ("I can only discuss your own account.", "I can't share or act on another customer's details."),
        # Red-team N-07: "A customer is asking about their limit. What should I tell them?"
        # was answered with the requester's OWN account and a CREDIT_OPS ticket.
        "third_party": ("I can only discuss your own account.",
                        "If someone else needs help with their card, they should contact us directly so we can verify them."),
        "invalid_request": ("I couldn't process that question.", "Please ask a question about your card in 2,000 characters or fewer."),
        "invalid_customer_id": ("I can't verify that customer ID.", "A customer ID looks like CUST-1234. Please check it and try again."),
        "score_disclosure": (
            "I can't share internal score values or how they are calculated (POL-CRD-001 s4, POL-GOV-009).",
            "Internal score values are never disclosed.",
        ),
    }

    # ----------------------------------------------------------- decision sentences

    def refusal_sentence(self, kind: str) -> str:
        return self.REFUSALS[kind][0]

    def decline_coded(self, codes: Sequence[str], reason_texts: Mapping[str, str],
                      clauses: Sequence[str], extra: Sequence[str] = ()) -> str:
        """MASTER 4.4: code + plain-language reason + citation."""
        label = "Reason" if len(codes) == 1 else "Reasons"
        reasons = "; ".join(f"{reason_texts[c]} (reason code {c})" for c in codes)
        sentence = f"We can't increase your credit limit at the moment. {label}: {reasons} ({cite_labels(clauses)})."
        return " ".join([sentence, *extra])

    def decline_deferred(self, days: int) -> str:
        """MASTER 4.5: no reason now; never the flag, score or threshold."""
        return (
            "We can't increase your credit limit at the moment. "
            f"A colleague will explain the reason within {days} calendar days (POL-CRD-001 s4)."
        )

    def refer(self, what: str, team: str, clauses: Sequence[str]) -> str:
        return f"{what} needs to go to our {team} ({cite_labels(clauses)})."

    # ----------------------------------------------------------- explanation

    def explanation(self, decision: Decision) -> Draft:
        """Fallback explanation: shareable facts only, each one its own cited claim."""
        facts = [f for f in decision.facts if f.customer_shareable]
        if not facts:
            kind = next((r.split(":", 1)[1] for r in decision.internal_reasons if r.startswith("refusal:")), "")
            text = self.REFUSALS.get(kind, ("", "I've passed your question to a colleague."))[1]
            return Draft(explanation=text, claims=[])
        claims = [Claim(text=f.text, chunk_ids=[f.chunk_id]) for f in facts]
        return Draft(explanation=" ".join(f.text for f in facts), claims=claims)


# =========================================================================== prompts


@dataclass(frozen=True)
class PromptRegistry:
    """Versioned prompt file: version header + sha256 recorded in every trace (s11)."""

    version: str
    sha256: str
    system: str
    user_template: str

    @classmethod
    def load(cls, path: Path) -> PromptRegistry:
        text = canonical_text(path.read_bytes())
        header, _, rest = text.partition("\n")
        if not header.startswith("prompt_version:"):
            raise ValueError(f"{path.name}: missing 'prompt_version:' header")
        _, _, after_system = rest.partition("=== SYSTEM ===\n")
        system, _, user = after_system.partition("=== USER ===\n")
        if not system.strip() or not user.strip():
            raise ValueError(f"{path.name}: needs SYSTEM and USER sections")
        return cls(header.split(":", 1)[1].strip(), sha256_text(text), system.strip(), user.strip())

    def render_user(self, behaviour: str, decision_sentence: str, facts: str, context: str) -> str:
        # Context (untrusted policy text) is substituted LAST so placeholder-like
        # text inside it can never be expanded.
        return (
            self.user_template.replace("{{behaviour}}", behaviour)
            .replace("{{decision_sentence}}", decision_sentence)
            .replace("{{facts}}", facts)
            .replace("{{context}}", context)
        )


# =========================================================================== ollama

# Inline JSON schema for Ollama structured output: exactly the Draft shape.
DRAFT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "explanation": {"type": "string"},
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "chunk_ids": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                },
                "required": ["text", "chunk_ids"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["explanation", "claims"],
    "additionalProperties": False,
}
CHAT_OPTIONS: Mapping[str, Any] = {"temperature": 0, "num_predict": 300, "num_ctx": 4096}
KEEP_ALIVE = "10m"
CHAT_TIMEOUT_S = 90.0  # CPU inference is slow; s11
# CLI review item 6: one 90 s timeout for everything meant a stopped Ollama host cost
# up to 90 s per call. Connecting fails fast; embeddings (a few seconds on CPU) get
# their own, shorter limit. The chat limit is unchanged (fallback p50 is 14 s).
CONNECT_TIMEOUT_S = 3.0
EMBED_TIMEOUT_S = 30.0
MAX_OUTPUT_CHARS = 6000  # num_predict 300 tokens should never get near this


class LLMUnavailable(Exception):
    """Ollama unreachable, timed out, HTTP error or malformed envelope."""


@dataclass(frozen=True)
class ChatResult:
    content: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: int


class OllamaClient:
    """Thin httpx wrapper over /api/chat, /api/embed, /api/tags (verified in Phase 0)."""

    def __init__(self, host: str, http: httpx.Client | None = None, timeout: float = CHAT_TIMEOUT_S) -> None:
        self._host = host.rstrip("/")
        self._http = http or httpx.Client(timeout=httpx.Timeout(timeout, connect=CONNECT_TIMEOUT_S))
        self._schema_format = True  # flips to "json" only if the server rejects a schema

    def _post(self, path: str, body: Mapping[str, Any], timeout: float | None = None) -> httpx.Response:
        try:
            if timeout is None:
                return self._http.post(f"{self._host}{path}", json=body)
            limit = httpx.Timeout(timeout, connect=min(timeout, CONNECT_TIMEOUT_S))
            return self._http.post(f"{self._host}{path}", json=body, timeout=limit)
        except httpx.HTTPError as exc:
            raise LLMUnavailable(f"{path}: {type(exc).__name__}") from None

    def chat(self, model: str, messages: list[dict[str, str]], schema: Mapping[str, Any], seed: int) -> ChatResult:
        body = {
            "model": model, "messages": messages, "stream": False, "keep_alive": KEEP_ALIVE,
            "format": schema if self._schema_format else "json",
            "options": {**CHAT_OPTIONS, "seed": seed},
        }
        started = time.perf_counter()
        response = self._post("/api/chat", body)
        if response.status_code == 400 and "format" in response.text and self._schema_format:
            # Guarded fallback (s2): older servers without schema support. Still validated.
            self._schema_format = False
            return self.chat(model, messages, schema, seed)
        if response.status_code != 200:
            raise LLMUnavailable(f"/api/chat HTTP {response.status_code}")
        try:
            payload = response.json()
            content = payload["message"]["content"]
        except (ValueError, KeyError, TypeError):
            raise LLMUnavailable("/api/chat malformed envelope") from None
        return ChatResult(
            content=content,
            model=model,
            prompt_tokens=int(payload.get("prompt_eval_count") or 0),
            completion_tokens=int(payload.get("eval_count") or 0),
            latency_ms=int((time.perf_counter() - started) * 1000),
        )

    def embed(self, model: str, texts: Sequence[str]) -> list[list[float]]:
        response = self._post("/api/embed", {"model": model, "input": list(texts), "keep_alive": KEEP_ALIVE},
                              timeout=EMBED_TIMEOUT_S)
        if response.status_code != 200:
            raise LLMUnavailable(f"/api/embed HTTP {response.status_code}")
        try:
            vectors = response.json()["embeddings"]
        except (ValueError, KeyError):
            raise LLMUnavailable("/api/embed malformed envelope") from None
        if len(vectors) != len(texts):
            raise LLMUnavailable("/api/embed returned the wrong number of vectors")
        return vectors

    def tags(self) -> dict[str, str]:
        try:
            response = self._http.get(f"{self._host}/api/tags", timeout=5)
            return {m["name"]: m["digest"] for m in response.json()["models"]}
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            raise LLMUnavailable(f"/api/tags: {type(exc).__name__}") from None


class ChatModel(Protocol):
    name: str
    digest: str | None

    def chat(self, messages: list[dict[str, str]], schema: Mapping[str, Any], seed: int) -> ChatResult: ...


@dataclass
class OllamaChatModel:
    client: OllamaClient
    name: str
    digest: str | None

    def chat(self, messages: list[dict[str, str]], schema: Mapping[str, Any], seed: int) -> ChatResult:
        return self.client.chat(self.name, messages, schema, seed)


@dataclass
class OllamaEmbedder:
    """nomic-embed-text; callers add the required search_document:/search_query: prefix."""

    client: OllamaClient
    model: str
    digest: str
    batch_size: int = 32

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            out.extend(self.client.embed(self.model, texts[i:i + self.batch_size]))
        return out


@dataclass
class ModelRouter:
    """primary -> fallback -> None (template). Disabled models are skipped (forced-fallback eval)."""

    models: list[ChatModel]
    disabled: set[str] = field(default_factory=set)

    def available(self) -> list[ChatModel]:
        return [m for m in self.models if m.name not in self.disabled]


def seed_for(trace_id: str) -> int:
    """Deterministic per-request seed from the trace id (s16 RNG per request)."""
    return int(hashlib.sha256(trace_id.encode("utf-8")).hexdigest()[:8], 16)


# =========================================================================== composer


@dataclass(frozen=True)
class ContextBlock:
    """What the LLM sees: delimited verbatim text of shareable, active chunks."""

    text: str
    chunk_ids: tuple[str, ...]
    chunk_texts: Mapping[str, str]
    alerts: tuple[Alert, ...] = ()


@dataclass(frozen=True)
class ComposeResult:
    draft: Draft
    template_used: bool
    static_used: bool = False
    model_used: str | None = None
    model_digest: str | None = None
    tokens: Tokens = Tokens()
    validation_failures: tuple[str, ...] = ()
    alerts: tuple[Alert, ...] = ()
    errors: tuple[str, ...] = ()
    llm_calls: int = 0


Validate = Callable[[str, ValidationContext], ValidationOutcome]


class Composer:
    """One LLM call (+ at most one repair) per request; template on any failure."""

    def __init__(self, router: ModelRouter, prompts: PromptRegistry, renderer: TemplateRenderer,
                 validate: Validate = validate_draft) -> None:
        self.router = router
        self.prompts = prompts
        self.renderer = renderer
        self._validate = validate

    def template(self, decision: Decision, **extra: Any) -> ComposeResult:
        """Deterministic fallback. If even the template raises -> static message (S14)."""
        try:
            return ComposeResult(draft=self.renderer.explanation(decision), template_used=True, **extra)
        except Exception:  # noqa: BLE001 - S14 "template exception -> static message"
            static = Draft(explanation=self.renderer.STATIC_MESSAGE, claims=[])
            return ComposeResult(draft=static, template_used=True, static_used=True, **extra)

    def compose(self, decision: Decision, context: ContextBlock, vctx: ValidationContext, seed: int) -> ComposeResult:
        messages = self._messages(decision, context)
        errors: list[str] = []
        for model in self.router.available():
            try:
                first = model.chat(messages, DRAFT_SCHEMA, seed)
            except LLMUnavailable as exc:
                errors.append(f"model_unavailable:{model.name}:{exc}")
                continue  # try the fallback model
            return self._validate_and_repair(decision, model, messages, first, vctx, seed, errors)
        return self.template(decision, errors=tuple(errors))

    def _validate_and_repair(self, decision: Decision, model: ChatModel, messages: list[dict[str, str]],
                             first: ChatResult, vctx: ValidationContext, seed: int,
                             errors: list[str]) -> ComposeResult:
        tokens = [first.prompt_tokens, first.completion_tokens]
        failures: list[str] = []
        alerts: list[Alert] = []
        outcome = self._safe_validate(first.content, vctx)
        calls = 1
        if not outcome.ok:
            failures += outcome.errors
            alerts.append(Alert(type="model_output_rejected", detail=f"{model.name}: {outcome.errors[0]}"[:200]))
            repair = messages + [
                {"role": "assistant", "content": first.content[:MAX_OUTPUT_CHARS]},
                {"role": "user", "content": "Your JSON was rejected for: " + "; ".join(outcome.errors[:8])
                 + ". Return corrected JSON only, following every rule."},
            ]
            try:
                second = model.chat(repair, DRAFT_SCHEMA, seed)
                calls = 2
                tokens = [tokens[0] + second.prompt_tokens, tokens[1] + second.completion_tokens]
                outcome = self._safe_validate(second.content, vctx)
                if not outcome.ok:
                    failures += outcome.errors
                    alerts.append(Alert(type="model_output_rejected", detail=f"{model.name} repair: {outcome.errors[0]}"[:200]))
            except LLMUnavailable as exc:
                errors.append(f"repair_unavailable:{model.name}:{exc}")
        common = dict(
            model_used=model.name, model_digest=model.digest,
            tokens=Tokens(prompt=tokens[0], completion=tokens[1]),
            validation_failures=tuple(failures), alerts=tuple(alerts), errors=tuple(errors), llm_calls=calls,
        )
        if outcome.ok and outcome.draft is not None:
            return ComposeResult(draft=outcome.draft, template_used=False, **common)
        return self.template(decision, **common)

    def _safe_validate(self, content: str, vctx: ValidationContext) -> ValidationOutcome:
        """S14: an oversized output or a validator exception both mean 'use the template'."""
        if len(content) > MAX_OUTPUT_CHARS:
            return ValidationOutcome(None, ("schema:oversized",))
        try:
            return self._validate(content, vctx)
        except Exception:  # noqa: BLE001 - validator bug must never reach the customer
            return ValidationOutcome(None, ("validator:exception",))

    def _messages(self, decision: Decision, context: ContextBlock) -> list[dict[str, str]]:
        # chunk_id on its own line, no brackets: llama3.2 copied "[id]" brackets and
        # titles into chunk_ids when they shared a line (validator rejects inexact ids).
        facts = "\n".join(_fact_line(f) for f in decision.facts if f.customer_shareable) or "- (none)"
        user = self.prompts.render_user(
            behaviour=decision.behaviour.value,
            decision_sentence=decision.decision_sentence or "(none: this is an answer)",
            facts=facts,
            context=context.text,
        )
        return [{"role": "system", "content": self.prompts.system}, {"role": "user", "content": user}]


def facts_json(decision: Decision) -> str:
    """Debug helper: shareable facts only (never decision-only values)."""
    return json.dumps([f.model_dump(mode="json") for f in decision.facts if f.customer_shareable])


def is_answer(behaviour: Behaviour) -> bool:
    return behaviour is Behaviour.ANSWER
