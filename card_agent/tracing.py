"""Tracer + alerts (MASTER_PROMPT s14). One JSON line per request.

Prod traces carry ids, hashes, spans, decisions and token counts, never the raw
question, retrieved text, LLM input/output, names or decision-only values.
Logging must never break a reply, so write() is the one place with a broad catch
besides the Orchestrator top level.
"""
from __future__ import annotations

import hashlib
import hmac
import re
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from card_agent.config import Mode
from card_agent.schemas import Span, TraceRecord

# 13-19 digits, optionally grouped by single spaces or hyphens: the shape of a card
# number (PAN). Shorter runs (amounts such as 1,50,000, ids such as 2000) are kept.
_CARD_NUMBER = re.compile(r"(?<![0-9])[0-9](?:[ -]?[0-9]){12,18}(?![0-9])")


def mask_card_numbers(text: str) -> str:
    """Non-prod traces keep the question (s14 carve-out) but never a card-number-like
    digit run a customer may have typed (CLI review item 22)."""
    return _CARD_NUMBER.sub("[card number removed]", text)


class Tracer:
    def __init__(self, path: Path | None, mode: Mode, salt: str | None = None,
                 max_bytes: int | None = None) -> None:
        self.path = path
        self.mode = mode
        self.salt = salt
        # When set, the file is rotated to <name>.1.jsonl once it passes this size, so a
        # long-running CLI never grows the log without bound. None = never rotate (eval).
        self.max_bytes = max_bytes
        self._lock = threading.Lock()
        self.failures = 0  # visible to tests / ops when the log is unwritable

    def fingerprint(self, question: str) -> str | None:
        """Optional HMAC fingerprint (LOG_SALT) so repeated questions can be correlated without content."""
        if not self.salt:
            return None
        return hmac.new(self.salt.encode("utf-8"), question.encode("utf-8"), hashlib.sha256).hexdigest()[:16]

    def write(self, record: TraceRecord) -> None:
        if self.path is None:
            return
        try:
            line = record.model_dump_json() + "\n"
            with self._lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self._rotate_if_full()
                with self.path.open("a", encoding="utf-8") as handle:
                    handle.write(line)
        except Exception:  # noqa: BLE001 - s14: logging must never break a reply
            self.failures += 1

    def _rotate_if_full(self) -> None:
        if self.max_bytes is None or self.path is None or not self.path.exists():
            return
        if self.path.stat().st_size >= self.max_bytes:
            self.path.replace(self.path.with_name(self.path.stem + ".1" + self.path.suffix))


class SpanRecorder:
    """Times named stages; a stage that raises is recorded as status=error."""

    def __init__(self) -> None:
        self.spans: list[Span] = []

    @contextmanager
    def span(self, name: str) -> Iterator[None]:
        started = time.perf_counter()
        status = "ok"
        try:
            yield
        except BaseException:
            status = "error"
            raise
        finally:
            self.spans.append(Span(name=name, ms=int((time.perf_counter() - started) * 1000), status=status))

    def skip(self, name: str) -> None:
        self.spans.append(Span(name=name, ms=0, status="skipped"))
