"""The two supplied tools (data/tools.md). Contracts are FIXED:

    get_account_state(customer_id: str) -> dict
    raise_service_request(customer_id: str, category: str, summary: str) -> dict

They are methods on small objects so that randomness (rng), latency (sleep) and
forced faults are injected per request instead of living in module globals.
Only AccountGateway / ActionExecutor (pipeline.py) may call them (S10).
"""
from __future__ import annotations

import copy
import hashlib
import json
import random
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Callable, Iterator, Mapping, Sequence

from card_agent.config import Catalogs, ConfigError, Mode

ACCOUNT_LATENCY_S = 0.4  # tools.md: "Simulates a 400ms latency"
TIMEOUT_RATE = 1 / 12  # tools.md: "Fails with UpstreamTimeout roughly 1 call in 12"


# --------------------------------------------------------------------------- errors


class ToolError(Exception):
    """Base for every tool failure, so callers never need a broad except."""


class CustomerNotFound(ToolError):
    """tools.md: unknown customer id."""


class UpstreamTimeout(ToolError):
    """tools.md: simulated (1 in 12) or forced upstream timeout."""


class InvalidCategory(ToolError):
    """tools.md: category not a POL-SVC-006 queue. Exact, case-sensitive; never guessed."""


class IdempotencyConflict(ToolError):
    """The same (trace_id, queue) key was reused for a different customer."""


# --------------------------------------------------------------------------- faults

# Named forced faults usable from eval/cases.csv force_fault column.
FAULT_PLANS: Mapping[str, Mapping[str, tuple[str, ...]]] = MappingProxyType({
    "timeout_x1": {"get_account_state": ("timeout",)},
    "timeout_x2": {"get_account_state": ("timeout", "timeout")},
    "ticket_fail": {"raise_service_request": ("timeout",)},
})


class FaultInjector:
    """Per-request queue of forced faults, consumed in order. Thread-safe."""

    def __init__(self, plan: Mapping[str, Sequence[str]] | None = None) -> None:
        self._queues = {tool: deque(faults) for tool, faults in (plan or {}).items()}
        self._lock = threading.Lock()

    @classmethod
    def off(cls) -> FaultInjector:
        return cls()

    @classmethod
    def for_case(cls, mode: Mode, force_fault: str | None) -> FaultInjector:
        """s15: forced faults exist only in eval mode; dev and prod always get none."""
        if not force_fault:
            return cls.off()
        if force_fault not in FAULT_PLANS:
            raise ValueError(f"unknown force_fault {force_fault!r}")
        if mode is not Mode.EVAL:
            return cls.off()
        return cls(FAULT_PLANS[force_fault])

    def take(self, tool: str) -> str | None:
        """Pop the next forced fault for this tool, or None."""
        with self._lock:
            queue = self._queues.get(tool)
            return queue.popleft() if queue else None


# --------------------------------------------------------------------------- accounts


def load_accounts(path: Path) -> Mapping[str, Mapping[str, object]]:
    """Read accounts.json once. Read-only view; each key must match its record's id."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("accounts.json must be an object keyed by customer_id")
    for key, record in raw.items():
        if not isinstance(record, dict) or record.get("customer_id") != key:
            raise ValueError("accounts.json key does not match its record's customer_id")
    return MappingProxyType(raw)


class AccountsFile(Mapping[str, Mapping[str, object]]):
    """accounts.json, re-read whenever the file changes on disk.

    WHY: a chat session lives for minutes. load_accounts() reads once, so a dispute
    closed in the upstream data mid-session kept producing AA04 declines until restart
    (CLI review item 16). A broken file mid-session raises (fail closed: the request is
    refused), it never silently keeps serving stale data."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._mtime: int | None = None
        self._data: Mapping[str, Mapping[str, object]] = MappingProxyType({})
        try:
            self._refresh()  # a missing or invalid file fails at start-up, not on the first question
        except (OSError, ValueError) as exc:
            raise ConfigError(f"{path.name} unreadable ({type(exc).__name__})") from None

    def _refresh(self) -> Mapping[str, Mapping[str, object]]:
        with self._lock:
            mtime = self.path.stat().st_mtime_ns
            if mtime != self._mtime:
                self._data = load_accounts(self.path)
                self._mtime = mtime
            return self._data

    def __getitem__(self, customer_id: str) -> Mapping[str, object]:
        return self._refresh()[customer_id]

    def __iter__(self) -> Iterator[str]:
        return iter(self._refresh())

    def __len__(self) -> int:
        return len(self._refresh())


class AccountTool:
    """get_account_state per tools.md: 400 ms latency, ~1/12 timeouts, CustomerNotFound."""

    def __init__(
        self,
        records: Mapping[str, Mapping[str, object]],
        rng: random.Random,
        faults: FaultInjector | None = None,
        sleep: Callable[[float], None] = time.sleep,
        latency_s: float = ACCOUNT_LATENCY_S,
        timeout_rate: float = TIMEOUT_RATE,
    ) -> None:
        self._records = records
        self._rng = rng
        self._faults = faults or FaultInjector.off()
        self._sleep = sleep
        self._latency_s = latency_s
        self._timeout_rate = timeout_rate

    def get_account_state(self, customer_id: str) -> dict:
        self._sleep(self._latency_s)
        if self._faults.take("get_account_state") == "timeout":
            raise UpstreamTimeout("forced timeout")
        if self._rng.random() < self._timeout_rate:
            raise UpstreamTimeout("simulated timeout")
        record = self._records.get(customer_id) if isinstance(customer_id, str) else None
        if record is None:
            raise CustomerNotFound("unknown customer id")  # never echo caller input
        # Deep copy: a caller mutating the result can never change the "upstream" store.
        return copy.deepcopy(dict(record))


# --------------------------------------------------------------------------- tickets


@dataclass(frozen=True)
class Ticket:
    request_id: str
    trace_id: str
    customer_id: str
    queue: str
    sla_hours: int
    summary: str


class TicketStore:
    """Simulated ticket backend: in memory, injected, thread-safe."""

    def __init__(self) -> None:
        self._tickets: dict[tuple[str, str], Ticket] = {}
        self._lock = threading.Lock()

    def get_or_create(self, key: tuple[str, str], make: Callable[[], Ticket]) -> Ticket:
        with self._lock:
            if key not in self._tickets:
                self._tickets[key] = make()
            return self._tickets[key]

    def all(self) -> tuple[Ticket, ...]:
        with self._lock:
            return tuple(self._tickets.values())


class FileTicketStore(TicketStore):
    """CLI ticket backend (CLI review items 12, 13).

    - Every NEW ticket is appended to a JSONL file, so an SR reference given to the
      customer still exists after the session ends (`cli tickets` lists them).
    - Within ONE session, the same customer + queue + reason returns the ticket already
      raised instead of a duplicate. The trace_id+queue idempotency key (S10) is
      unchanged; this is an extra rule on top of it, for the CLI only.
    Records hold ids, queue, SLA and the CODE-written summary label: never question text."""

    def __init__(self, path: Path, now: Callable[[], str]) -> None:
        super().__init__()
        self.path = path
        self._now = now  # injected clock (CLAUDE.md s6), returns an ISO timestamp
        self._session: dict[tuple[str, str, str], Ticket] = {}

    def get_or_create(self, key: tuple[str, str], make: Callable[[], Ticket]) -> Ticket:
        with self._lock:
            if key in self._tickets:
                return self._tickets[key]
            ticket = make()
            earlier = self._session.get((ticket.customer_id, ticket.queue, ticket.summary))
            if earlier is not None:
                self._tickets[key] = earlier
                return earlier
            self._append(ticket)  # persist first: never show an SR id that was not saved
            self._tickets[key] = ticket
            self._session[(ticket.customer_id, ticket.queue, ticket.summary)] = ticket
            return ticket

    def _append(self, ticket: Ticket) -> None:
        record = {"created_at": self._now(), "request_id": ticket.request_id, "customer_id": ticket.customer_id,
                  "queue": ticket.queue, "sla_hours": ticket.sla_hours, "summary": ticket.summary,
                  "trace_id": ticket.trace_id}
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError as exc:
            # The ticket could not be recorded: report it as a ticket failure, so the
            # customer gets the "couldn't raise your request" line instead of a dead id.
            raise UpstreamTimeout(f"ticket file not writable: {type(exc).__name__}") from None


def read_ticket_file(path: Path) -> list[dict]:
    """Rows of a FileTicketStore file; unreadable lines are skipped and counted."""
    if not path.exists():
        return []
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def request_id_for(trace_id: str, queue: str) -> str:
    """Deterministic id from the idempotency key: a retry yields the same SR id."""
    digest = hashlib.sha256(f"{trace_id}|{queue}".encode("utf-8")).hexdigest()
    return "SR-" + digest[:8].upper()


class ServiceRequestTool:
    """raise_service_request per tools.md. Idempotency key = trace_id + queue (S10)."""

    def __init__(
        self,
        store: TicketStore,
        trace_id: str,
        catalogs: Catalogs | None = None,
        faults: FaultInjector | None = None,
    ) -> None:
        self._store = store
        self._trace_id = trace_id
        self._catalogs = catalogs or Catalogs.default()
        self._faults = faults or FaultInjector.off()

    def is_earlier_request(self, request_id: str, queue: str) -> bool:
        """True when the store returned a ticket raised by ANOTHER request (FileTicketStore
        session reuse): its id is not the one this request's idempotency key produces."""
        return request_id != request_id_for(self._trace_id, queue)

    def raise_service_request(self, customer_id: str, category: str, summary: str) -> dict:
        # Exact dict lookup: "credit_ops", " CREDIT_OPS" or a homoglyph all fail.
        if not isinstance(category, str) or category not in self._catalogs.queues:
            raise InvalidCategory("category is not a POL-SVC-006 queue")
        if self._faults.take("raise_service_request") == "timeout":
            raise UpstreamTimeout("forced ticket failure")
        spec = self._catalogs.queues[category]

        def make() -> Ticket:
            return Ticket(
                request_id=request_id_for(self._trace_id, category),
                trace_id=self._trace_id,
                customer_id=customer_id,
                queue=category,
                sla_hours=spec.sla_hours,
                summary=summary,
            )

        ticket = self._store.get_or_create((self._trace_id, category), make)
        if ticket.customer_id != customer_id:
            raise IdempotencyConflict("idempotency key already used for another customer")
        return {"request_id": ticket.request_id, "queue": ticket.queue, "sla_hours": ticket.sla_hours}
