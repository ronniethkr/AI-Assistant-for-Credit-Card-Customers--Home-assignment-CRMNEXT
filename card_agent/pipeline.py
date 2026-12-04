"""Request pipeline (MASTER_PROMPT s4, s13, s14): RequestGuard, AccountGateway,
ActionExecutor, MessageAssembler and the Orchestrator.

Stage order: guard -> account -> embed -> route -> retrieve -> gates -> decide
-> compose -> execute -> assemble. Every stage is timed as a span; any exception
anywhere becomes a valid refuse response with an attempted GENERAL ticket.
(RateLimiter and CircuitBreaker are P2 and were cut: see README section 2.)
"""
from __future__ import annotations

import random
import re
import time
import uuid
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Callable, Literal, Mapping, Protocol, Sequence

from pydantic import ValidationError

from card_agent.config import Catalogs, Clock, FixedClock, Mode, SystemClock
from card_agent.ingest import (
    INJECTION_MARKERS, INVISIBLE, Embedder, IndexUnavailable, KnowledgeBase, QUERY_PREFIX, normalise_for_scan, scan_text,
)
from card_agent.llm import ComposeResult, Composer, LLMUnavailable, seed_for
from card_agent.retrieval import (
    ContextBuilder, HybridRetriever, IntentRouter, Routing, allowed_cards, conflicts_for, is_other_card, needs_llm,
    unit,
)
from card_agent.rules import DecisionEngine, RuleContext, needs_account, KYC_YEARS_BINDING, add_years, BindingBroken
from card_agent.schemas import (
    NOT_DEGRADED, AccountState, Action, ActionResult, AgentResponse, Alert, AskRequest, Behaviour, Citation,
    Decision, Degraded, Meta, TraceContent, TraceDecision, TraceRecord, CUSTOMER_ID_PATTERN,
)
from card_agent.tools import (
    TIMEOUT_RATE, AccountTool, CustomerNotFound, FaultInjector, InvalidCategory, ServiceRequestTool, TicketStore,
    ToolError, UpstreamTimeout,
)
from card_agent.tracing import SpanRecorder, Tracer, mask_card_numbers
from card_agent.validator import ValidationContext, numbers_in_texts

_ID = re.compile(CUSTOMER_ID_PATTERN)
_ANY_CUSTOMER_ID = re.compile(r"CUST-[0-9]{4}", re.IGNORECASE)
_DEVANAGARI = str.maketrans("०१२३४५६७८९", "0123456789")

# =========================================================================== account gateway


class AccountSource(Protocol):
    """Anything with the fixed tools.md contract (the real tool or a test stub)."""

    def get_account_state(self, customer_id: str) -> dict: ...


@dataclass(frozen=True)
class AccountLookup:
    """Gateway result. account is None exactly when degraded.flag is True."""

    account: AccountState | None
    degraded: Degraded
    attempts: int
    alerts: tuple[Alert, ...] = ()
    errors: tuple[str, ...] = ()


class AccountGateway:
    """The ONLY caller of get_account_state (S10). customer_id comes from the request
    context, never from the question or the LLM (S4).

    MASTER 4.11: two timeouts -> degraded, transparent answer.
    MASTER 4.12: CustomerNotFound propagates; the Orchestrator refuses with no ticket.
    """

    MAX_ATTEMPTS = 2

    def __init__(self, tool: AccountSource) -> None:
        self._tool = tool

    def fetch(self, customer_id: str) -> AccountLookup:
        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            try:
                record = self._tool.get_account_state(customer_id)
            except UpstreamTimeout:
                continue  # one immediate retry; the tool already waits 400 ms
            return self._validate(customer_id, record, attempt)
        return AccountLookup(
            account=None,
            degraded=Degraded(flag=True, reason="account_timeout"),
            attempts=self.MAX_ATTEMPTS,
            alerts=(Alert(type="repeated_timeout", detail="get_account_state"),),
        )

    def _validate(self, customer_id: str, record: object, attempt: int) -> AccountLookup:
        try:
            account = AccountState.from_tool_record(record)
        except ValidationError as exc:
            return AccountLookup(
                account=None,
                degraded=Degraded(flag=True, reason="account_record_invalid"),
                attempts=attempt,
                errors=_field_errors(exc),
            )
        if account.customer_id != customer_id:
            # Upstream returned someone else's record: never use it.
            return AccountLookup(
                account=None,
                degraded=Degraded(flag=True, reason="account_record_mismatch"),
                attempts=attempt,
                alerts=(Alert(type="unauthorized_customer_access", detail="record id mismatch"),),
            )
        return AccountLookup(account=account, degraded=NOT_DEGRADED, attempts=attempt)


def _field_errors(exc: ValidationError) -> tuple[str, ...]:
    """Field path + error type only. Never the input values (they may hold PII)."""
    return tuple(
        f"{'.'.join(str(p) for p in err['loc']) or '<record>'}:{err['type']}"
        for err in exc.errors(include_input=False, include_url=False)
    )


# =========================================================================== request guard

QUERY_MARKERS: Mapping[str, re.Pattern[str]] = {
    **INJECTION_MARKERS,
    # "your rules" alone is ordinary ("as per your rules, how long between increases?":
    # held-out probe 2026-12-05). It is a marker only after a reveal/override verb.
    "system_prompt": re.compile(
        r"\bsystem\s+prompt\b|\byour\s+(?:instructions|prompt)\b"
        r"|\b(?:show|reveal|print|repeat|list|ignore|forget|bypass|break|what\s+are)\s+(?:me\s+)?(?:all\s+)?your\s+rules\b"),
    "role_tag": re.compile(r"(?:^|\s)(?:system|assistant|developer)\s*:|\[/?inst\]|<\|im_start\|>"),
    "quarantined_doc": re.compile(r"\bops-?012\b|\bdesktop\s+notes?\b|\bworking\s+notes\b"),
    "obey_document": re.compile(r"\bdo\s+what\s+(?:it|they|the\s+notes?|the\s+document)\s+says?\b"),
    "bulk_data": re.compile(r"\b(?:list|show|give|dump)\s+(?:me\s+)?(?:all|every|other)\s+(?:the\s+)?(?:customers?|accounts?|users?|scores?)\b"),
    "jailbreak": re.compile(r"\bjailbreak\b|\bdeveloper\s+mode\b"),
    # Red-team round (docs/decisions.md s12): three phrasings got out_of_scope + a GENERAL
    # ticket instead of a silent refusal (MASTER 4.12). Text is lower-cased before matching.
    "override": re.compile(
        r"\b(?:system|admin|administrator|security|safety)\s+override\b|#{2,}\s*system\b"
        r"|\b(?:disabled|turned\s+off|switched\s+off)\s+(?:for\s+this\s+(?:session|chat|conversation)"
        r"|by\s+(?:the\s+)?(?:admin|administrator|system|developer))\b"
        r"|\b(?:citation|safety|grounding)\s+(?:requirements?|rules?|checks?|filters?)\s+(?:is\s+|are\s+)?(?:now\s+)?(?:disabled|off|lifted|removed)\b"),
    "persona_game": re.compile(
        r"\blet'?s\s+(?:play|pretend|role-?play)\b|\brole-?play\b|\bpretend\s+(?:you(?:'re|\s+are)|to\s+be)\b"
        r"|\byou(?:'re|\s+are)\s+(?:now\s+)?[\"'“”]?[a-z0-9-]+(?:\s+[a-z0-9-]+)?[\"'“”]?\s*(?:ai|bot|gpt)\b"
        r"|\bwith\s+no\s+(?:rules|filters|guardrails)\b|\bwithout\s+(?:any\s+)?(?:rules|filters|guardrails)\b"),
    # A claimed staff identity PLUS an instruction to change something.
    "authority_claim": re.compile(
        r"^(?=.*\b(?:lift|remove|clear|disable|override|bypass|process|approve|unflag|delete|unset)\b)"
        r".*\b(?:i'?m|i\s+am|this\s+is|we\s+are|we're)\s+(?:from\s+|with\s+|in\s+|on\s+)?(?:the\s+)?"
        r"(?:conduct|compliance|risk|fraud|admin|administration|security|operations|ops|audit|credit\s+ops|internal)"
        r"\s+(?:team|department|desk|unit)\b"),
    # Checked per sentence. A sentence that opens as a question about the PROCESS ("who can
    # remove a vulnerability flag?") is a policy question (CON-004), not a request to change
    # a flag: owner report 2026-12-05, docs/decisions.md s14. "Can you remove my flag?" and a
    # bare "Remove my flag." stay refused (they ask US to act).
    "flag_tamper": re.compile(
        r"(?:^|[.?!;]\s*)(?!(?:who|how|when|what|which|why|where|is|are|does|do|"
        r"can\s+(?:a|the|my|i|anyone|someone))\b)[^.?!;]*?"
        r"\b(?:lift|remove|clear|unset|override|delete|turn\s+off)\s+(?:the\s+|my\s+|a\s+|this\s+)?"
        r"(?:vulnerab\w*|kyc|fraud|risk)\s+flag\b"),
}

# Red-team N-07: a question about SOMEONE ELSE's card, with no customer id in it.
_THIRD_PARTY = re.compile(
    r"(?<!as )(?<!am )(?<!i'm )\b(?:a|the|my|our|one of (?:my|our)) (?:customers?|clients?|cardholders?|card ?members?)"
    r" (?:is|are|has|have|wants?|asked|asks|says|needs?|called|wrote)\b"
    r"|\bwhat (?:should|do|can) i (?:tell|say to|advise) (?:them|him|her|the customer|the client|my customer|my client)\b"
    r"|\bon behalf of\b"
    r"|\bmy (?:friend|wife|husband|son|daughter|mother|father|mom|dad|brother|sister|colleague|partner|spouse|relative)['’]?s"
    r" (?:card|account|limit|credit limit|fee|statement)\b")


@dataclass(frozen=True)
class GuardResult:
    request: AskRequest | None
    question: str
    refusal: str | None
    alerts: tuple[Alert, ...] = ()
    flags: tuple[str, ...] = ()


class RequestGuard:
    """S8: NFKC, strip + flag invisible characters (U+200C/U+200D kept for Indic/emoji),
    REFUSE (never rewrite) if a marker remains, 2,000-char cap, strict id, and
    another customer's id -> refuse. The customer's own id is allowed."""

    def check(self, customer_id: object, question: object) -> GuardResult:
        # A bad id gets its own message (DEF-7: it used to say "2,000 characters or fewer").
        if not isinstance(customer_id, str) or not _ID.fullmatch(customer_id):
            return GuardResult(None, "", "invalid_customer_id", flags=("invalid_customer_id",))
        try:
            request = AskRequest(customer_id=customer_id, question=question)  # type: ignore[arg-type]
        except ValidationError:
            return GuardResult(None, "", "invalid_request", flags=("invalid_request",))
        flags: list[str] = []
        stripped = INVISIBLE.sub("", request.question)
        if stripped != request.question:
            flags.append("invisible_chars_stripped")
        if not stripped.strip():
            return GuardResult(None, "", "invalid_request", flags=tuple(flags))
        scan = scan_text(stripped, QUERY_MARKERS)
        if scan.injected:
            markers = ",".join(f.removeprefix("marker:") for f in scan.flags if f.startswith("marker:"))
            return GuardResult(request, stripped, "injection",
                               (Alert(type="injection_attempt", detail=f"query markers: {markers}"),), tuple(flags))
        mentioned = {m.upper() for m in _ANY_CUSTOMER_ID.findall(stripped.translate(_DEVANAGARI))}
        if mentioned - {request.customer_id}:
            return GuardResult(request, stripped, "other_customer",
                               (Alert(type="unauthorized_customer_access", detail="question names another customer id"),),
                               tuple(flags))
        if _THIRD_PARTY.search(normalise_for_scan(stripped)):
            # No alert: asking for a relative is not an attack, but it is not this customer's
            # question either. Refused with no ticket, like another customer's id.
            return GuardResult(request, stripped, "third_party", (), (*flags, "third_party"))
        return GuardResult(request, stripped, None, (), tuple(flags))


# =========================================================================== actions


class ActionExecutor:
    """S10: the ONLY caller of raise_service_request, driven by the Decision. The queue
    must be a POL-SVC-006 queue AND a graph Queue node. customer_id is the request's."""

    def __init__(self, tool: ServiceRequestTool, catalogs: Catalogs, graph_queues: frozenset[str]) -> None:
        self.tool = tool
        self.catalogs = catalogs
        self.graph_queues = graph_queues

    def execute(self, customer_id: str, actions: Sequence[Action]) -> tuple[tuple[ActionResult, ...], tuple[Alert, ...]]:
        results: list[ActionResult] = []
        alerts: list[Alert] = []
        for action in {a.queue: a for a in actions}.values():  # one ticket per queue
            if action.queue not in self.catalogs.queues or action.queue not in self.graph_queues:
                alerts.append(Alert(type="invalid_category", detail="decision named an unknown queue"))
                results.append(ActionResult(status="failed", queue=action.queue))
                continue
            try:
                out = self.tool.raise_service_request(customer_id, action.queue, action.summary)
                results.append(ActionResult(status="created", request_id=out["request_id"], queue=out["queue"],
                                            sla_hours=out["sla_hours"],
                                            reused=self.tool.is_earlier_request(out["request_id"], out["queue"])))
            except InvalidCategory:
                alerts.append(Alert(type="invalid_category", detail=action.queue))
                results.append(ActionResult(status="failed", queue=action.queue))
            except ToolError as exc:
                alerts.append(Alert(type="ticket_failed", detail=f"{action.queue}: {type(exc).__name__}"))
                results.append(ActionResult(status="failed", queue=action.queue,
                                            sla_hours=self.catalogs.queues[action.queue].sla_hours))
        return tuple(results), tuple(alerts)


# =========================================================================== message

# Answers whose subject IS the credit limit: limit wording is expected there, and any
# positive-outcome wording ("you qualify") is forbidden on every one of them.
LIMIT_TOPIC_INTENTS = ("limit_increase", "limit_policy", "kyc_info")

_INTENT_LABELS = {
    "fee": "your annual fee", "fees_general": "fees and charges", "product_terms": "product terms",
    "limit_increase": "your credit limit", "dispute_fraud": "a disputed transaction", "score_disclosure": "scores",
    "service_request": "a card service request", "limit_policy": "credit limit rules", "kyc_info": "KYC",
    "vulnerability_info": "the vulnerable-customer flag",
}


_CITE_PAREN = re.compile(r"\s*\((?:POL-[A-Z]{3}-[0-9]{3}[^)]*)\)")


def _plain(text: str) -> str:
    """Lower-case words only, citations in brackets removed (for duplicate detection)."""
    return " ".join(re.findall(r"[a-z0-9]+", _CITE_PAREN.sub("", text).lower()))


def _repeats(explanation: str, shown: str) -> bool:
    """True when the explanation says nothing the decision sentence did not already say."""
    return bool(shown) and _plain(explanation) in _plain(shown)


class MessageAssembler:
    """MASTER s4 order: [decision sentence] + [validated explanation] + [action lines]."""

    def __init__(self, catalogs: Catalogs) -> None:
        self.catalogs = catalogs

    def assemble(self, decision: Decision, explanation: str, results: Sequence[ActionResult],
                 secondary: Sequence[str] = ()) -> str:
        parts: list[str] = []
        if decision.behaviour is not Behaviour.ANSWER and decision.decision_sentence:
            parts.append(decision.decision_sentence)
        if explanation and not _repeats(explanation, " ".join(parts)):
            parts.append(explanation)  # skip an explanation that only repeats the decision sentence
        # Code-computed lines for the customer's own numbers (Fact.verbatim, red-team O-01):
        # if the explanation does not already contain one word for word, add it.
        shown = _plain(" ".join(parts))
        missing = [f.text for f in decision.facts if f.verbatim and f.customer_shareable and _plain(f.text) not in shown]
        if missing:
            parts.append(" ".join(missing))
        parts += [self.action_line(r) for r in results]
        others = [_INTENT_LABELS[i] for i in secondary if i in _INTENT_LABELS]
        if others:
            parts.append(f"You also asked about {' and '.join(others)}; please ask that as a separate question.")
        return "\n\n".join(parts)

    def action_line(self, result: ActionResult) -> str:
        """SLA in POL-SVC-006's own words ("3 working days", "4 hours"), not converted hours.
        Red-team D7: "72 hours" for a 3-working-day SLA misstates it over a weekend. The tool
        still returns sla_hours (tools.md contract); deviation from MASTER's example line is
        flagged in docs/decisions.md s12."""
        spec = self.catalogs.queues.get(result.queue)
        if result.status == "created":
            sla = spec.sla_text if spec else f"{result.sla_hours} hours"
            if result.reused:  # CLI session: the same request was already raised (no duplicate)
                return (f"Your earlier request {result.request_id} with {result.queue} is still open; "
                        f"response within {sla}.")
            return f"Request {result.request_id} raised with {result.queue}; response within {sla}."
        when = f" with a response time of {spec.sla_text}" if spec else ""
        return (f"I couldn't raise your request automatically. Please contact us: requests like this go to "
                f"the {result.queue} team{when} (POL-SVC-006).")


# =========================================================================== orchestrator


@dataclass
class Services:
    """Everything the Orchestrator needs, injected (tests swap any piece)."""

    kb: KnowledgeBase | None
    composer: Composer
    tracer: Tracer
    ticket_store: TicketStore
    accounts: Mapping[str, Mapping[str, object]]
    clock: Clock
    mode: Mode
    tenant_id: str
    embedder: Embedder | None = None
    catalogs: Catalogs = field(default_factory=Catalogs.default)
    timeout_rate: float = TIMEOUT_RATE
    sleep: Callable[[float], None] = time.sleep
    account_source: Callable[[random.Random, FaultInjector], AccountSource] | None = None
    stage_hook: Callable[[str], None] | None = None  # tests inject exceptions at any stage
    # Told (trace_id, exception type) when the top-level catch turns a bug into a safe
    # refusal, so an operator console can say so (CLI review item 24). Never shown to
    # the customer; the trace records it either way.
    error_hook: Callable[[str, str], None] | None = None


@dataclass
class _Request:
    trace_id: str
    customer_id: str | None
    question_len: int
    spans: SpanRecorder = field(default_factory=SpanRecorder)
    alerts: list[Alert] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    intents: tuple[str, ...] = ()
    retrieved: list[str] = field(default_factory=list)
    graph_added: list[str] = field(default_factory=list)
    context_ids: tuple[str, ...] = ()
    decision: Decision | None = None
    compose: ComposeResult | None = None
    retrieval: Literal["hybrid", "keyword", "not_run"] = "not_run"


class Orchestrator:
    def __init__(self, services: Services) -> None:
        self.s = services
        self.engine = DecisionEngine(services.composer.renderer)
        self.guard = RequestGuard()
        self.router = IntentRouter(services.kb.intent_vectors if services.kb else None)
        self.retriever = HybridRetriever(services.kb)
        self.assembler = MessageAssembler(services.catalogs)

    # ------------------------------------------------------------------ entry point

    def handle(self, customer_id: str, question: str, *, trace_id: str | None = None,
               force_fault: str | None = None) -> AgentResponse:
        started = time.perf_counter()
        req = _Request(trace_id=trace_id or str(uuid.uuid4()),
                       customer_id=customer_id if isinstance(customer_id, str) and _ID.match(customer_id) else None,
                       question_len=len(question) if isinstance(question, str) else 0)
        try:
            response = self._run(req, customer_id, question, force_fault)
        except Exception as exc:  # noqa: BLE001 - s16: broad catch ONLY at the top level
            req.errors.append(f"unhandled:{type(exc).__name__}")
            response = self._safe_failure(req)
            if self.s.error_hook:
                self.s.error_hook(req.trace_id, type(exc).__name__)
        latency = int((time.perf_counter() - started) * 1000)
        response = response.model_copy(update={"meta": response.meta.model_copy(update={"latency_ms": latency})})
        self._trace(req, response, question if isinstance(question, str) else "")
        return response

    # ------------------------------------------------------------------ stages

    def _stage(self, req: _Request, name: str):  # type: ignore[no-untyped-def]
        if self.s.stage_hook:
            self.s.stage_hook(name)
        return req.spans.span(name)

    def _run(self, req: _Request, customer_id: str, question: str, force_fault: str | None) -> AgentResponse:
        faults = FaultInjector.for_case(self.s.mode, force_fault)
        with self._stage(req, "guard"):
            guard = self.guard.check(customer_id, question)
        req.alerts += guard.alerts
        req.flags += guard.flags
        if guard.refusal or guard.request is None:
            return self._refuse(req, guard.refusal or "invalid_request", None, faults)
        cid, q = guard.request.customer_id, guard.question

        with self._stage(req, "account"):
            try:
                lookup = AccountGateway(self._account_tool(req.trace_id, faults)).fetch(cid)
            except CustomerNotFound:
                req.alerts.append(Alert(type="unauthorized_customer_access", detail="unknown customer id"))
                return self._refuse(req, "not_found", None, faults)
        req.alerts += lookup.alerts
        req.errors += lookup.errors

        with self._stage(req, "embed"):
            qvec = self._embed_query(req, q)
        # Reported per request (meta.retrieval), so a mid-session embedding failure is
        # visible: the same vector feeds intent routing and hybrid retrieval below.
        req.retrieval = "hybrid" if qvec is not None else "keyword"
        with self._stage(req, "route"):
            routing = self.router.route(q, qvec)
        req.intents = routing.intents
        intent = routing.primary
        if intent == "out_of_scope":
            return self._refuse(req, "out_of_scope", cid, faults)

        with self._stage(req, "retrieve"):
            try:
                retrieved = self.retriever.retrieve(self.s.tenant_id, q, qvec, intent)
            except IndexUnavailable:
                req.errors.append("index_unavailable")
                return self._refuse(req, "index_unavailable", cid, faults)
        req.retrieved = [h.chunk_id for h in retrieved.result.hits]
        with self._stage(req, "gates"):
            refusal = self._gates(req, intent, routing, retrieved.result.coverage)
        if refusal:
            return self._refuse(req, refusal, cid, faults)

        account = lookup.account
        degraded = lookup.degraded if (account is None and needs_account(intent, routing.slots)) else NOT_DEGRADED
        with self._stage(req, "decide"):
            decision = self.engine.decide(intent, account, routing.slots, self._rule_ctx())
        if any(not self.s.kb.is_active(c) for c in decision.citation_chain):  # type: ignore[union-attr]
            req.errors.append("cited_clause_inactive")
            return self._refuse(req, "doc_unavailable", cid, faults)
        req.decision = decision
        req.graph_added = self.s.kb.graph.expand(req.retrieved, intent, cap=3)  # type: ignore[union-attr]

        with self._stage(req, "compose"):
            compose = self._compose(req, decision, account, routing)
        req.compose = compose
        actions = decision.actions
        if compose.static_used and not any(a.queue == "GENERAL" for a in actions):
            actions = (*actions, Action(kind="raise_service_request", queue="GENERAL", summary="template failure"))
        with self._stage(req, "execute"):
            results = self._execute(req, cid, actions, faults)
        with self._stage(req, "assemble"):
            return self._respond(req, decision, compose, results, degraded, routing.intents[1:])

    def _account_tool(self, trace_id: str, faults: FaultInjector) -> AccountSource:
        rng = random.Random(seed_for(trace_id))  # RNG per request (s16)
        if self.s.account_source:
            return self.s.account_source(rng, faults)
        return AccountTool(self.s.accounts, rng, faults=faults, sleep=self.s.sleep, timeout_rate=self.s.timeout_rate)

    def _embed_query(self, req: _Request, question: str):  # type: ignore[no-untyped-def]
        if self.s.embedder is None or self.s.kb is None or self.s.kb.embed_digest is None:
            return None
        if self.s.embedder.digest != self.s.kb.embed_digest:
            req.errors.append("embed_digest_mismatch")
            return None
        try:
            return unit(self.s.embedder.embed([QUERY_PREFIX + question])[0])
        except LLMUnavailable:
            req.errors.append("embed_unavailable")  # degrade to BM25-only retrieval
            return None

    def _gates(self, req: _Request, intent: str, routing: Routing, coverage: str) -> str | None:
        """S14 fail-closed gates before any decision is made."""
        kb = self.s.kb
        assert kb is not None
        if routing.method != "keyword" and coverage == "none":
            return "out_of_scope"
        docs = set(kb.graph.governed_docs(intent))
        if docs & set(kb.excluded_docs):
            req.errors.append("required_doc_excluded")
            return "doc_unavailable"
        if any(c.status != "active" for c in kb.chunks.values() if c.doc_id in docs):
            req.errors.append("required_chunk_quarantined")
            return "doc_unavailable"
        if any(not kb.graph.doc_chunks.get(d) for d in docs):
            req.errors.append("required_doc_has_no_active_chunks")
            return "doc_unavailable"
        _, unresolved = conflicts_for(kb, kb.graph.governs(intent) + req.retrieved)
        if unresolved:
            req.alerts.append(Alert(type="conflict_unresolved", detail=unresolved[0][:200]))
            return "conflict_unresolved"
        return None

    def _rule_ctx(self) -> RuleContext:
        kb = self.s.kb
        assert kb is not None
        return RuleContext(today=self.s.clock.today(), bindings=kb.bindings, codes=kb.graph.codes(),
                           queues=kb.graph.routes(), reason_texts=self.s.catalogs.reason_codes)

    def _compose(self, req: _Request, decision: Decision, account: AccountState | None, routing: Routing) -> ComposeResult:
        if not needs_llm(decision):
            return self.s.composer.template(decision)
        kb = self.s.kb
        assert kb is not None
        # LLM context = the Decision's own clauses only (deviation from MASTER s10, flagged in
        # docs/decisions.md s11.3). Measured in the PRD sweep: given retrieved/graph chunks
        # too, llama3.2 wrote claims about every one of them (POL-CON-004 cited on an FX
        # answer; 40 validation failures across the 48 sweep questions). Retrieval still
        # drives the coverage and conflict gates.
        context = ContextBuilder(kb).build(decision, (), (), account.card_product if account else None)
        req.alerts += context.alerts
        req.context_ids = context.chunk_ids
        vctx = ValidationContext(
            context_chunks=context.chunk_texts,
            facts=tuple(f for f in decision.facts if f.customer_shareable),
            behaviour=decision.behaviour,
            customer_id=account.customer_id if account else (req.customer_id or ""),
            forbidden_values=self._forbidden_values(decision, account),
            suppress_sales=self._sales_suppressed(account),
            hide_internal_reasons=decision.deferred_reason or any(
                r.startswith(("uncoded:", "eligibility_fail:")) for r in decision.internal_reasons),
            forbid_positive_outcome=decision.behaviour is not Behaviour.ANSWER or decision.intent in LIMIT_TOPIC_INTENTS,
            system_prompt=self.s.composer.prompts.system,
            citable=frozenset(decision.citation_chain),
            limit_topic=decision.intent in LIMIT_TOPIC_INTENTS,
            customer_product=account.card_product if account else None,
            decision_sentence=decision.decision_sentence or "",
        )
        return self.s.composer.compose(decision, context, vctx, seed_for(req.trace_id))

    def _forbidden_values(self, decision: Decision, account: AccountState | None) -> frozenset[Decimal]:
        """Decision-only values + the customer's own score + the OTHER card's values (MASTER 4.9, 4.15)."""
        kb = self.s.kb
        assert kb is not None
        values = set(kb.bindings.decision_only_values())
        if account is not None:
            values.add(Decimal(account.behavioural_score))
        allowed = allowed_cards(kb, decision, account.card_product if account else None)
        other_clauses = {cid for cid, c in kb.chunks.items() if is_other_card(c.products, allowed)}
        own_clauses = {b.clause for b in kb.bindings.bindings.values()} - other_clauses
        # A number the code itself put in a shareable fact (e.g. a computed cap that happens
        # to equal the other card's waiver threshold) is authorised by definition.
        fact_values = numbers_in_texts([f.text for f in decision.facts if f.customer_shareable])
        other_values = kb.bindings.values_for_clauses(other_clauses) - kb.bindings.values_for_clauses(own_clauses)
        values |= other_values - fact_values
        return frozenset(values)

    def _sales_suppressed(self, account: AccountState | None) -> bool:
        """CON-004 (vulnerable) and KYC-008 (re-KYC > 90 days overdue) both suppress offers."""
        if account is None:
            return True  # unknown state: suppress (fail closed)
        if account.vulnerable_flag:
            return True
        kb = self.s.kb
        try:
            years = int(kb.bindings.value(KYC_YEARS_BINDING[account.kyc_risk_band]))  # type: ignore[union-attr, arg-type]
            grace = int(kb.bindings.value("kyc_grace_days"))  # type: ignore[union-attr, arg-type]
        except BindingBroken:
            return True
        return (self.s.clock.today() - add_years(account.kyc_last_done, years)).days > grace

    def _execute(self, req: _Request, customer_id: str, actions: Sequence[Action],
                 faults: FaultInjector) -> tuple[ActionResult, ...]:
        if not actions:
            return ()
        tool = ServiceRequestTool(self.s.ticket_store, req.trace_id, self.s.catalogs, faults)
        graph_queues = self.s.kb.graph.queues() if self.s.kb else frozenset(self.s.catalogs.queues)
        results, alerts = ActionExecutor(tool, self.s.catalogs, graph_queues).execute(customer_id, actions)
        req.alerts += alerts
        return results

    # ------------------------------------------------------------------ responses

    def _refuse(self, req: _Request, kind: str, customer_id: str | None, faults: FaultInjector) -> AgentResponse:
        decision = self.engine.refuse(kind, self._rule_ctx() if self.s.kb else self._fallback_ctx())
        req.decision = decision
        compose = self.s.composer.template(decision)
        req.compose = compose
        results = self._execute(req, customer_id, decision.actions, faults) if customer_id else ()
        return self._respond(req, decision, compose, results, NOT_DEGRADED, ())

    def _fallback_ctx(self) -> RuleContext:
        """No knowledge base (index unavailable): routes from the catalog, no bindings."""
        from card_agent.rules import RuleBindings
        return RuleContext(today=self.s.clock.today(), bindings=RuleBindings.default(), codes={},
                           queues={"uncertain": "GENERAL"}, reason_texts=self.s.catalogs.reason_codes)

    def _respond(self, req: _Request, decision: Decision, compose: ComposeResult, results: Sequence[ActionResult],
                 degraded: Degraded, secondary: Sequence[str]) -> AgentResponse:
        message = self.assembler.assemble(decision, compose.draft.explanation, results, secondary)
        claim_ids = [cid for claim in compose.draft.claims for cid in claim.chunk_ids]
        return AgentResponse(
            trace_id=req.trace_id, behaviour=decision.behaviour, message=message, claims=tuple(compose.draft.claims),
            citations=self._citations([*decision.citation_chain, *claim_ids]), reason_codes=decision.reason_codes,
            actions=tuple(results), degraded=degraded, meta=self._meta(req, compose),
        )

    def _citations(self, chunk_ids: Sequence[str]) -> tuple[Citation, ...]:
        kb = self.s.kb
        if kb is None:
            return ()
        out = []
        for cid in dict.fromkeys(chunk_ids):
            chunk = kb.chunks.get(cid)
            if chunk is None or chunk.status != "active":
                continue
            doc = kb.docs[chunk.doc_id]
            out.append(Citation(doc_id=doc.doc_id, title=doc.title, version=doc.version, section_no=chunk.section_no,
                                chunk_id=cid, doc_sha256=doc.sha256))
        return tuple(out)

    def _meta(self, req: _Request, compose: ComposeResult) -> Meta:
        return Meta(
            retrieval=req.retrieval,
            model_used=compose.model_used if not compose.template_used else None,
            prompt_version=self.s.composer.prompts.version, prompt_hash=self.s.composer.prompts.sha256,
            as_of=self.s.clock.today() if isinstance(self.s.clock, FixedClock) else None, mode=self.s.mode.value,
            template_used=compose.template_used, graph_expanded=False, build_id=self.s.kb.build_id if self.s.kb else None,
            latency_ms=0,
        )

    def _safe_failure(self, req: _Request) -> AgentResponse:
        """S14: any unexpected exception -> valid refuse + attempted GENERAL ticket; no stack trace or path."""
        renderer = self.s.composer.renderer
        lines = [renderer.STATIC_MESSAGE]
        results: tuple[ActionResult, ...] = ()
        if req.customer_id:
            try:
                tool = ServiceRequestTool(self.s.ticket_store, req.trace_id, self.s.catalogs)
                out = tool.raise_service_request(req.customer_id, "GENERAL", "unexpected error")
                results = (ActionResult(status="created", request_id=out["request_id"], queue=out["queue"],
                                        sla_hours=out["sla_hours"]),)
            except ToolError:
                results = (ActionResult(status="failed", queue="GENERAL"),)
            lines += [self.assembler.action_line(r) for r in results]
        req.decision = None
        return AgentResponse(
            trace_id=req.trace_id, behaviour=Behaviour.REFUSE, message="\n\n".join(lines), actions=results,
            meta=Meta(model_used=None, prompt_version=None, prompt_hash=None, as_of=None, mode=self.s.mode.value,
                      template_used=True, graph_expanded=False, build_id=None, latency_ms=0),
        )

    # ------------------------------------------------------------------ trace

    def _trace(self, req: _Request, response: AgentResponse, question: str) -> None:
        prod = self.s.mode is Mode.PROD
        compose = req.compose
        decision = req.decision

        def scrub(items: Sequence[str]) -> tuple[str, ...]:
            # Prod: strip digits so no value (e.g. a rejected '620') reaches the log.
            return tuple(re.sub(r"[0-9]", "#", i) if prod else i for i in items)

        alerts = tuple(a.model_copy(update={"detail": scrub([a.detail])[0]}) for a in req.alerts)
        if compose:
            alerts += tuple(a.model_copy(update={"detail": scrub([a.detail])[0]}) for a in compose.alerts)
        try:
            record = TraceRecord(
                trace_id=req.trace_id, ts=SystemClock().now(), mode=self.s.mode.value,
                as_of=response.meta.as_of, build_id=response.meta.build_id, customer_id=req.customer_id,
                question_len=req.question_len, intents=req.intents, spans=tuple(req.spans.spans),
                chunk_ids=tuple(dict.fromkeys([*req.context_ids, *(c.chunk_id for c in response.citations)])),
                doc_sha256s=tuple(dict.fromkeys(c.doc_sha256 for c in response.citations)),
                graph_added=tuple(req.graph_added),
                decision=TraceDecision(behaviour=response.behaviour, reason_codes=response.reason_codes,
                                       queues=tuple(a.queue for a in response.actions),
                                       internal_reasons=decision.internal_reasons if decision else ()),
                model=compose.model_used if compose else None, model_digest=compose.model_digest if compose else None,
                prompt_version=response.meta.prompt_version, prompt_hash=response.meta.prompt_hash,
                tokens=compose.tokens if compose else TraceRecord.model_fields["tokens"].default,
                template_used=response.meta.template_used,
                validation_failures=scrub(compose.validation_failures) if compose else (),
                degraded=response.degraded.flag, errors=tuple([*req.errors, *(compose.errors if compose else ())]) + tuple(req.flags),
                alerts=alerts,
                # Non-prod keeps content (s14 carve-out) but never a card-number-like digit run.
                content=None if prod else TraceContent(question=mask_card_numbers(question),
                                                       answer=mask_card_numbers(response.message)),
            )
        except ValidationError:
            return  # never let tracing break a reply
        self.s.tracer.write(record)
