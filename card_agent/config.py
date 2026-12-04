"""Settings, Mode, Clock, Catalogs and GovernedManifest (MASTER_PROMPT s5, s7.2, s15, s16)."""
from __future__ import annotations

import hashlib
import hmac
import json
import re
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, timezone
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import Mapping, Protocol

# --------------------------------------------------------------------------- mode


class Mode(StrEnum):
    """Run mode. Controls AS_OF, trace content and fault injection (s15)."""

    DEV = "dev"
    EVAL = "eval"
    PROD = "prod"


class ConfigError(Exception):
    """Startup refusal. Intended behaviour, not a runtime failure (s7.9)."""


# --------------------------------------------------------------------------- clock

# Fixed UTC+05:30 offset. India has no DST, so a fixed offset is exact and we
# avoid a zoneinfo/tzdata dependency (s16).
IST = timezone(timedelta(hours=5, minutes=30), "IST")

# MASTER 4.2: between CRD-011's 3-month date (2026-09-19) and CRD-001's 6-month
# date (2026-12-19) for CUST-2001, so only this date exercises the contradiction.
EVAL_AS_OF = date(2026, 12, 3)


class Clock(Protocol):
    """Injected into everything that needs 'today'. Rules never call datetime.now()."""

    def now(self) -> datetime: ...

    def today(self) -> date: ...


class SystemClock:
    """Real wall clock in IST. Used in prod (AS_OF is forbidden there)."""

    def now(self) -> datetime:
        return datetime.now(IST)

    def today(self) -> date:
        return self.now().date()


@dataclass(frozen=True)
class FixedClock:
    """Pinned date for eval/dev, so expected outcomes never drift with the calendar."""

    as_of: date

    def now(self) -> datetime:
        return datetime.combine(self.as_of, time(0, 0), IST)

    def today(self) -> date:
        return self.as_of


# --------------------------------------------------------------------------- settings

_ISO_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
DEMO_SECRET_PREFIX = "synthetic-demo-only"
DEFAULT_TENANT = "default"


def parse_iso_date(text: str) -> date:
    """Strict YYYY-MM-DD (ASCII digits only). date.fromisoformat alone accepts more forms."""
    if not _ISO_DATE.fullmatch(text):
        raise ValueError("expected YYYY-MM-DD")
    return date.fromisoformat(text)


def read_env_file(path: Path) -> dict[str, str]:
    """Minimal KEY=VALUE reader for .env (no python-dotenv dependency). Missing file -> {}."""
    if not path.exists():
        return {}
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip()
    return values


@dataclass(frozen=True)
class Settings:
    """Validated runtime settings. Secrets are excluded from repr so they never hit logs."""

    mode: Mode
    as_of: date | None
    root: Path
    ollama_host: str
    tenant_id: str
    manifest_key: str = field(repr=False)
    log_salt: str | None = field(default=None, repr=False)

    @classmethod
    def from_env(cls, env: Mapping[str, str], root: Path) -> Settings:
        """Build from an explicit mapping (tests pass a dict; the CLI passes .env + os.environ)."""
        mode = _parse_mode(env.get("CARD_AGENT_MODE"))
        as_of = _parse_as_of(env.get("AS_OF"), mode)
        key = env.get("CORPUS_MANIFEST_KEY") or ""
        if not key:
            # Fail closed in every mode: without the key the corpus cannot be verified (S1).
            raise ConfigError("CORPUS_MANIFEST_KEY is required")
        salt = env.get("LOG_SALT") or None
        if mode is Mode.PROD:
            _refuse_demo_secrets(key, salt)
        return cls(
            mode=mode,
            as_of=as_of,
            root=root,
            ollama_host=env.get("OLLAMA_HOST", "http://localhost:11434"),
            tenant_id=env.get("CARD_AGENT_TENANT", DEFAULT_TENANT),
            manifest_key=key,
            log_salt=salt,
        )

    def clock(self) -> Clock:
        """FixedClock when AS_OF is set (dev/eval), SystemClock otherwise (prod)."""
        return FixedClock(self.as_of) if self.as_of else SystemClock()

    @property
    def corpus_dir(self) -> Path:
        return self.root / "data" / "policy_corpus"

    @property
    def accounts_path(self) -> Path:
        return self.root / "data" / "accounts.json"

    @property
    def config_dir(self) -> Path:
        return self.root / "config"

    @property
    def prompts_dir(self) -> Path:
        return self.root / "prompts"

    @property
    def artifacts_dir(self) -> Path:
        return self.root / "artifacts"

    @property
    def results_dir(self) -> Path:
        return self.root / "results"


def load_settings(root: Path, environ: Mapping[str, str]) -> Settings:
    """.env supplies defaults; real environment variables win (CI sets them directly)."""
    merged = {**read_env_file(root / ".env"), **environ}
    return Settings.from_env(merged, root)


def _parse_mode(raw: str | None) -> Mode:
    # No default: silently falling back to dev in a prod deployment would turn on
    # AS_OF and content-in-traces. An explicit mode is required.
    if not raw:
        raise ConfigError("CARD_AGENT_MODE is required (dev|eval|prod)")
    try:
        return Mode(raw)
    except ValueError:
        raise ConfigError("CARD_AGENT_MODE must be dev, eval or prod") from None


def _parse_as_of(raw: str | None, mode: Mode) -> date | None:
    """s15: AS_OF allowed in dev, required (= EVAL_AS_OF) in eval, forbidden in prod."""
    if mode is Mode.PROD:
        if raw:
            raise ConfigError("AS_OF is forbidden in prod; refusing to start")
        return None
    if not raw:
        if mode is Mode.EVAL:
            raise ConfigError(f"AS_OF={EVAL_AS_OF.isoformat()} is required in eval")
        return None
    try:
        as_of = parse_iso_date(raw)
    except ValueError:
        raise ConfigError("AS_OF must be YYYY-MM-DD") from None
    if mode is Mode.EVAL and as_of != EVAL_AS_OF:
        # Eval expectations were computed for this date only (the "AS_OF time bomb").
        raise ConfigError(f"eval requires AS_OF={EVAL_AS_OF.isoformat()}")
    return as_of


def _refuse_demo_secrets(key: str, salt: str | None) -> None:
    """The .env.example demo values are public; prod must use real secrets."""
    if key.startswith(DEMO_SECRET_PREFIX) or (salt or "").startswith(DEMO_SECRET_PREFIX):
        raise ConfigError("demo secrets are not allowed in prod")


# --------------------------------------------------------------------------- catalogs

# Documented assumption (MASTER s3): 1 working day = 24 hours for sla_hours.
HOURS_PER_WORKING_DAY = 24
_SLA = re.compile(r"(\d+) (hours?|working days?)")


def normalise_ws(text: str) -> str:
    """Collapse whitespace so a quote that wraps across lines in the doc still matches."""
    return " ".join(text.split())


def sla_to_hours(sla_text: str) -> int:
    """'4 hours' -> 4; '3 working days' -> 72. The ONE place SLA text becomes hours."""
    match = _SLA.fullmatch(sla_text)
    if not match:
        raise ValueError(f"unrecognised SLA text: {sla_text!r}")
    amount, unit = int(match.group(1)), match.group(2)
    return amount if unit.startswith("hour") else amount * HOURS_PER_WORKING_DAY


@dataclass(frozen=True)
class QueueSpec:
    """A queue named in POL-SVC-006, bound to the exact sentence that names it."""

    queue: str
    source_quote: str  # verbatim from POL-SVC-006 (whitespace-normalised)
    sla_text: str  # must be a substring of source_quote

    @property
    def sla_hours(self) -> int:
        return sla_to_hours(self.sla_text)


QUEUE_SOURCE_DOC = "POL-SVC-006"
REASON_SOURCE_DOC = "POL-GOV-009"

# "Verify, don't extract": catalogs are written once in code with their source
# quote; Catalogs.verify() proves each quote is still in the governed doc.
_QUEUES: tuple[QueueSpec, ...] = (
    QueueSpec("CARDS_URGENT", "Card block or replacement -> CARDS_URGENT, SLA 4 hours", "4 hours"),
    QueueSpec("DISPUTES", "Transaction dispute -> DISPUTES, SLA 2 working days", "2 working days"),
    QueueSpec("SELFSERVE", "Statement or certificate request -> SELFSERVE, SLA 1 working day", "1 working day"),
    QueueSpec("CREDIT_OPS", "Limit change -> CREDIT_OPS, SLA 3 working days", "3 working days"),
    QueueSpec("PAYMENTS", "Standing instruction change -> PAYMENTS, SLA 2 working days", "2 working days"),
    QueueSpec("COMPLAINTS", "Complaint -> COMPLAINTS, SLA 5 working days", "5 working days"),
    QueueSpec(
        "GENERAL",
        "routed to GENERAL and must be reviewed by a human within 1 working day",
        "1 working day",
    ),
)

# POL-GOV-009 approved reason codes; the text is the plain-language reason.
_REASON_CODES: dict[str, str] = {
    "AA01": "recent missed payments",
    "AA02": "existing obligations relative to income",
    "AA03": "limited credit history with us",
    "AA04": "an open dispute on the account",
    "AA05": "a recent change to your limit",
    "AA06": "information we hold needs to be refreshed",
}

PRODUCTS: tuple[str, ...] = ("Classic", "Signature")


@dataclass(frozen=True)
class Catalogs:
    """Read-only catalogs of queues, reason codes and card products."""

    queues: Mapping[str, QueueSpec]
    reason_codes: Mapping[str, str]
    products: tuple[str, ...]

    @classmethod
    def default(cls) -> Catalogs:
        return cls(
            queues=MappingProxyType({q.queue: q for q in _QUEUES}),
            reason_codes=MappingProxyType(dict(_REASON_CODES)),
            products=PRODUCTS,
        )

    def verify(self, doc_texts: Mapping[str, str]) -> list[str]:
        """Return problems (empty = OK): every bound quote must appear in its source doc."""
        problems: list[str] = []
        queue_doc = normalise_ws(doc_texts.get(QUEUE_SOURCE_DOC, ""))
        for spec in self.queues.values():
            if spec.sla_text not in spec.source_quote:
                problems.append(f"{spec.queue}: sla_text not inside its quote")
            if normalise_ws(spec.source_quote) not in queue_doc:
                problems.append(f"{spec.queue}: quote missing from {QUEUE_SOURCE_DOC}")
        reason_doc = normalise_ws(doc_texts.get(REASON_SOURCE_DOC, ""))
        for code, text in self.reason_codes.items():
            if f"{code} {text}" not in reason_doc:
                problems.append(f"{code}: quote missing from {REASON_SOURCE_DOC}")
        return problems


# --------------------------------------------------------------------------- manifest (S1)

MANIFEST_PATH = Path("config") / "governed_docs.json"
# Governed non-corpus files: every config JSON (except the manifest itself) + prompts.
GOVERNED_FILE_GLOBS: tuple[str, ...] = ("config/*.json", "prompts/*.txt")


class ManifestError(Exception):
    """Manifest missing, unsigned or tampered. The build stops (fail closed)."""


def canonical_text(data: bytes) -> str:
    """s7.1: decode utf-8-sig (drops a BOM) and CRLF -> LF, so a Windows checkout or
    a BOM never changes the hash. Raises UnicodeDecodeError for non-UTF-8 bytes."""
    return data.decode("utf-8-sig").replace("\r\n", "\n")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _payload_bytes(payload: Mapping[str, object]) -> bytes:
    """Deterministic JSON of everything except the signature (what the HMAC covers)."""
    body = {k: v for k, v in payload.items() if k != "signature"}
    return json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sign_payload(payload: Mapping[str, object], key: str) -> str:
    return hmac.new(key.encode("utf-8"), _payload_bytes(payload), hashlib.sha256).hexdigest()


def governed_files(root: Path) -> list[str]:
    """Relative paths (posix) of config/prompt files the manifest must cover."""
    found: set[str] = set()
    for pattern in GOVERNED_FILE_GLOBS:
        for path in root.glob(pattern):
            rel = path.relative_to(root).as_posix()
            if rel != MANIFEST_PATH.as_posix():
                found.add(rel)
    return sorted(found)


@dataclass(frozen=True)
class DocEntry:
    """Reviewed classification of one corpus file (only approve_corpus writes it)."""

    doc_id: str
    file: str
    sha256: str
    doc_type: str  # policy | operational_note
    status: str  # active | quarantined
    quarantine_reason: str | None


@dataclass(frozen=True)
class GovernedManifest:
    """Signed allowlist: corpus docs + config + prompts, each with a canonical sha256."""

    docs: Mapping[str, DocEntry]
    files: Mapping[str, str]
    approved_by: str
    approved_at: str
    tenant_id: str
    signature: str

    @classmethod
    def load(cls, root: Path, key: str) -> GovernedManifest:
        """Verify the HMAC first; nothing in an unverified manifest is trusted."""
        path = root / MANIFEST_PATH
        if not path.exists():
            raise ManifestError("manifest missing: run python -m card_agent.approve_corpus")
        payload = json.loads(path.read_text(encoding="utf-8"))
        expected = sign_payload(payload, key)
        if not hmac.compare_digest(expected, str(payload.get("signature", ""))):
            raise ManifestError("manifest signature invalid (wrong key or edited manifest)")
        docs = {
            doc_id: DocEntry(doc_id=doc_id, **entry) for doc_id, entry in payload["docs"].items()
        }
        return cls(
            docs=MappingProxyType(docs),
            files=MappingProxyType(dict(payload["files"])),
            approved_by=payload["approved_by"],
            approved_at=payload["approved_at"],
            tenant_id=payload["tenant_id"],
            signature=payload["signature"],
        )

    def doc_for_file(self, file_name: str) -> DocEntry | None:
        return next((d for d in self.docs.values() if d.file == file_name), None)

    def file_mismatches(self, root: Path) -> list[str]:
        """Config/prompt files that are changed, missing, or not in the manifest."""
        problems: list[str] = []
        on_disk = set(governed_files(root))
        for rel, digest in self.files.items():
            path = root / rel
            if not path.exists():
                problems.append(f"{rel}: missing")
            elif sha256_text(canonical_text(path.read_bytes())) != digest:
                problems.append(f"{rel}: hash mismatch")
        for rel in sorted(on_disk - set(self.files)):
            problems.append(f"{rel}: not in manifest")
        return problems
