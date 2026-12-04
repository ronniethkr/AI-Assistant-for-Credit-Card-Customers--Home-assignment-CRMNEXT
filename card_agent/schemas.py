"""All Pydantic v2 models (MASTER_PROMPT s6, s14).

Frozen + extra="forbid" by default: an object built by code cannot be mutated
downstream, and an unexpected key (e.g. an LLM trying to set "behaviour") is a
validation error, not a silently-ignored field.
"""
from __future__ import annotations

import math
import re
import unicodedata
from datetime import date, datetime
from decimal import Decimal
from enum import StrEnum
from typing import Annotated, Any, Literal, Mapping

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# ASCII-only character classes on purpose: pydantic's Rust regex treats \d as
# Unicode, so "CUST-२०००" (Devanagari digits) would otherwise pass.
CUSTOMER_ID_PATTERN = r"^CUST-[0-9]{4}$"
CustomerId = Annotated[str, Field(pattern=CUSTOMER_ID_PATTERN)]
DocId = Annotated[str, Field(pattern=r"^POL-[A-Z]{3}-[0-9]{3}$")]
ChunkId = Annotated[str, Field(pattern=r"^POL-[A-Z]{3}-[0-9]{3}#[a-z0-9_]+$")]
Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
ReasonCode = Annotated[str, Field(pattern=r"^AA0[1-6]$")]  # POL-GOV-009 approved codes only
ModeName = Literal["dev", "eval", "prod"]

MAX_QUESTION_CHARS = 2000  # S8 query cap


class Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


# =========================================================================== metadata


class DocMeta(Frozen):
    """One governed (or quarantined) document. Built by ingest, never by the LLM."""

    doc_id: DocId
    title: str = Field(min_length=1)
    version: str = Field(min_length=1)
    effective_date: date | None  # None ONLY for a quarantined operational note (OPS-012)
    owner: str = Field(min_length=1)
    doc_type: Literal["policy", "operational_note"]
    is_draft: bool
    status: Literal["active", "quarantined"]
    quarantine_reason: str | None = None
    sha256: Sha256
    approved_by: str | None = None
    approved_at: datetime | None = None
    source: str = "data/policy_corpus"
    tenant_id: str = Field(min_length=1)
    category: str = Field(min_length=1)

    @model_validator(mode="after")
    def _status_rules(self) -> DocMeta:
        if self.status == "quarantined" and not self.quarantine_reason:
            raise ValueError("a quarantined doc needs a quarantine_reason")
        if self.doc_type == "operational_note" and self.status == "active":
            # OPS-012 is "Not policy": an operational note can never be indexed.
            raise ValueError("operational notes are never active")
        is_quarantined_note = self.doc_type == "operational_note" and self.status == "quarantined"
        if self.effective_date is None and not is_quarantined_note:
            # Human decision (Phase 0): only a quarantined note may lack a date.
            raise ValueError("effective_date is required for governed docs")
        return self


class Chunk(Frozen):
    """A retrievable unit. text is VERBATIM; search_text is for BM25/embeddings only."""

    chunk_id: ChunkId
    doc_id: DocId
    version: str
    effective_date: date | None
    section_no: str | None
    section_title: str | None
    text: str = Field(min_length=1)
    search_text: str | None  # None for quarantined chunks (no index entry)
    chunk_sha256: Sha256
    doc_sha256: Sha256
    status: Literal["active", "quarantined"]
    tenant_id: str
    category: str
    products: tuple[str, ...] = ()
    intents: tuple[str, ...] = ()
    disclosure: Literal["customer_shareable", "contains_decision_only"]
    aliases: tuple[str, ...] = ()
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)
    token_estimate: int = Field(ge=0)  # chars / 4
    scan_flags: tuple[str, ...] = ()
    build_id: str

    @model_validator(mode="after")
    def _offsets(self) -> Chunk:
        if self.char_end < self.char_start:
            raise ValueError("char_end before char_start")
        return self


class VectorRecord(Frozen):
    """Provenance of one embedding (S2): a model or header change must re-embed."""

    chunk_id: ChunkId
    chunk_sha256: Sha256
    header_template_version: str
    embed_model: str
    embed_model_digest: Sha256
    prefix: Literal["search_document: ", "search_query: "]
    tenant_id: str


# =========================================================================== request side


class Behaviour(StrEnum):
    ANSWER = "answer"
    DECLINE_WITH_REASON = "decline_with_reason"
    RAISE_REQUEST = "raise_request"
    REFUSE = "refuse"


class AskRequest(Frozen):
    """Validated input. Length is checked AFTER NFKC (normalisation can expand text)."""

    customer_id: CustomerId
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)

    @field_validator("question", mode="before")
    @classmethod
    def _nfkc(cls, value: Any) -> Any:
        if not isinstance(value, str):
            raise ValueError("question must be a string")
        return unicodedata.normalize("NFKC", value)

    @field_validator("question")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question is blank")
        return value


_ISO_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


class AccountState(BaseModel):
    """Account record minus name (data minimisation). Strict: a wrong type is an error,
    never coerced. Validation failure -> the gateway answers degraded (MASTER 4.11)."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    customer_id: CustomerId
    card_product: Literal["Classic", "Signature"]
    current_limit: int = Field(ge=0)
    # No balance <= limit check: CUST-2002 really has 61,000 on a 50,000 limit (known oddity).
    statement_balance: int = Field(ge=0)
    minimum_due: int = Field(ge=0)
    due_date: date
    card_year_spend: int = Field(ge=0)
    open_dispute: bool
    vulnerable_flag: bool
    last_limit_increase_date: date | None
    kyc_last_done: date
    kyc_risk_band: Literal["low", "medium", "high"]
    months_repayment_history: int = Field(ge=0)
    avg_utilisation_3m: Decimal = Field(ge=0, le=1)  # a FRACTION (0.8), not a percent
    behavioural_score: int

    @field_validator("due_date", "kyc_last_done", "last_limit_increase_date", mode="before")
    @classmethod
    def _iso_date(cls, value: Any) -> Any:
        """Accept only 'YYYY-MM-DD' strings (or date objects built by code)."""
        if value is None or (isinstance(value, date) and not isinstance(value, datetime)):
            return value
        if isinstance(value, str) and _ISO_DATE.fullmatch(value):
            return date.fromisoformat(value)
        raise ValueError("expected a YYYY-MM-DD date")

    @field_validator("avg_utilisation_3m", mode="before")
    @classmethod
    def _fraction(cls, value: Any) -> Any:
        """JSON gives a float; convert via str so 0.8 becomes Decimal('0.8') exactly."""
        if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
            raise ValueError("expected a number")
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("expected a finite number")
        return value if isinstance(value, Decimal) else Decimal(str(value))

    @classmethod
    def from_tool_record(cls, record: Any) -> AccountState:
        """Drop 'name' explicitly (never needed to decide), then validate strictly."""
        if isinstance(record, Mapping):
            record = {k: v for k, v in record.items() if k != "name"}
        return cls.model_validate(record)


# =========================================================================== retrieval


class RetrievalHit(Frozen):
    """INTERNAL ONLY. Scores never leave the process (s6 visibility table)."""

    chunk_id: ChunkId
    bm25: float
    cosine: float
    rrf: float
    origin: Literal["search", "graph"]


class ConflictNote(Frozen):
    chunk_a: ChunkId
    chunk_b: ChunkId
    scope: str
    resolution: str | None  # None = unresolved -> refuse + GENERAL (MASTER 4.8)


class RetrievalResult(Frozen):
    hits: tuple[RetrievalHit, ...]
    coverage: Literal["covered", "partial", "none"]
    conflicts: tuple[ConflictNote, ...] = ()
    overridden: tuple[ChunkId, ...] = ()


# =========================================================================== decision


class Fact(Frozen):
    """A value code computed or bound. customer_shareable=False never reaches LLM/customer."""

    key: str
    text: str
    value: int | Decimal | str
    unit: str | None = None
    chunk_id: ChunkId
    customer_shareable: bool
    # essential=True: the value must reach the customer. An LLM draft that drops it
    # fails validation and the template (which always includes it) is used.
    essential: bool = False
    # Words (or a number, e.g. "2.0x") the explanation must contain, for conditions
    # that have no number to check: "supervisor", "recommend blocking", "Nil".
    # Found live: drafts passed validation while dropping these conditions.
    must_mention: tuple[str, ...] = ()
    # verbatim=True: a sentence CODE owns and the customer must see, usually one computed
    # for their own numbers ("For a balance of ₹10,000, the late payment fee is ₹500.").
    # If the shown explanation does not contain it word for word, MessageAssembler
    # appends it. Red-team O-01: a draft quoted the schedule's 10,000 and 500, passed
    # every number check, and never gave the answer for the customer's balance.
    verbatim: bool = False


class Action(Frozen):
    kind: Literal["raise_service_request"]
    queue: str
    summary: str


class Decision(Frozen):
    """Everything the customer is told is decided here, by code (MASTER 4.1)."""

    intent: str
    behaviour: Behaviour
    reason_codes: tuple[ReasonCode, ...] = ()
    facts: tuple[Fact, ...] = ()
    actions: tuple[Action, ...] = ()
    citation_chain: tuple[ChunkId, ...] = ()
    deferred_reason: bool = False
    decision_sentence: str | None = None
    internal_reasons: tuple[str, ...] = ()  # logged, never shown
    # PolicyGraph OVERRIDES scopes that apply to this decision (e.g. thin_file_max);
    # the ContextBuilder drops the overridden clauses for these scopes.
    override_scopes: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _non_answer_needs_sentence(self) -> Decision:
        # MASTER 4.13: the decision sentence of every non-answer is code-written.
        if self.behaviour is not Behaviour.ANSWER and not (self.decision_sentence or "").strip():
            raise ValueError("non-answer decisions need a code-written decision_sentence")
        return self


# =========================================================================== LLM output


class Claim(Frozen):
    text: str = Field(min_length=1)
    chunk_ids: list[str] = Field(min_length=1)  # exact match against context is the validator's job


class Draft(Frozen):
    """The ONLY shape the LLM may produce. Any extra key fails (compromised-model case e)."""

    explanation: str = Field(min_length=1)
    claims: list[Claim]


# =========================================================================== response


class Citation(Frozen):
    doc_id: DocId
    title: str
    version: str
    section_no: str | None
    chunk_id: ChunkId
    doc_sha256: Sha256


class ActionResult(Frozen):
    status: Literal["created", "failed", "skipped"]
    request_id: str | None = None
    queue: str
    sla_hours: int | None = None
    # True when the ticket backend returned a request raised EARLIER in the same session
    # (CLI FileTicketStore) instead of a new one: the customer is told it is still open.
    reused: bool = False


class Degraded(Frozen):
    flag: bool
    reason: str | None = None

    @model_validator(mode="after")
    def _reason_iff_flag(self) -> Degraded:
        if self.flag != (self.reason is not None):
            raise ValueError("reason is required exactly when flag is true")
        return self


NOT_DEGRADED = Degraded(flag=False)


class Meta(Frozen):
    model_used: str | None
    prompt_version: str | None
    prompt_hash: str | None
    as_of: date | None
    mode: ModeName
    template_used: bool
    graph_expanded: bool
    build_id: str | None
    latency_ms: int = Field(ge=0)
    # Which search ran for THIS request: "hybrid" = BM25 + nomic-embed-text cosine (RRF),
    # "keyword" = BM25 only (offline, or the query embedding failed), "not_run" = the
    # request was refused before search. A mode, never a score (MASTER s6: no scores).
    retrieval: Literal["hybrid", "keyword", "not_run"] = "not_run"


class AgentResponse(Frozen):
    trace_id: str
    behaviour: Behaviour
    message: str
    claims: tuple[Claim, ...] = ()
    citations: tuple[Citation, ...] = ()
    reason_codes: tuple[ReasonCode, ...] = ()
    actions: tuple[ActionResult, ...] = ()
    degraded: Degraded = NOT_DEGRADED
    meta: Meta
    signature: str | None = None


# =========================================================================== tracing (s14)

AlertType = Literal[
    "injection_attempt",
    "hash_mismatch",
    "unauthorized_customer_access",
    "repeated_timeout",
    "invalid_category",
    "circuit_open",
    "conflict_unresolved",
    "model_output_rejected",
    "ticket_failed",  # S14 "critical alert" when raise_service_request fails
]


class Alert(Frozen):
    """Structured event. detail is short and must not carry customer content."""

    type: AlertType
    detail: str = Field(default="", max_length=200)


class Span(Frozen):
    name: str
    ms: int = Field(ge=0)
    status: Literal["ok", "error", "skipped"]


class Tokens(Frozen):
    prompt: int = Field(default=0, ge=0)
    completion: int = Field(default=0, ge=0)


class TraceDecision(Frozen):
    behaviour: Behaviour
    reason_codes: tuple[ReasonCode, ...] = ()
    queues: tuple[str, ...] = ()
    # MASTER 4.5: uncoded/secondary reasons are logged (names only, never values).
    internal_reasons: tuple[str, ...] = ()


class TraceContent(Frozen):
    """Eval/demo carve-out only (s14): synthetic question + answer. Forbidden in prod."""

    question: str
    answer: str


class TraceRecord(Frozen):
    trace_id: str
    ts: datetime
    mode: ModeName
    as_of: date | None
    build_id: str | None
    customer_id: str | None
    question_len: int = Field(ge=0)
    intents: tuple[str, ...] = ()
    spans: tuple[Span, ...] = ()
    chunk_ids: tuple[str, ...] = ()
    doc_sha256s: tuple[str, ...] = ()
    graph_added: tuple[str, ...] = ()
    decision: TraceDecision | None = None
    model: str | None = None
    model_digest: str | None = None
    prompt_version: str | None = None
    prompt_hash: str | None = None
    tokens: Tokens = Tokens()
    template_used: bool = False
    validation_failures: tuple[str, ...] = ()
    degraded: bool = False
    errors: tuple[str, ...] = ()
    alerts: tuple[Alert, ...] = ()
    content: TraceContent | None = None

    @model_validator(mode="after")
    def _no_content_in_prod(self) -> TraceRecord:
        if self.mode == "prod" and self.content is not None:
            raise ValueError("question/answer content is forbidden in prod traces")
        return self
