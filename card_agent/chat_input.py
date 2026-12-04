"""What the person typed into `cli chat`, before it reaches the pipeline.

The chat is a stateless REPL (Phase 0 decision): every line is a separate request,
and the pipeline answers anything it can't match with "I can't answer that" + a
GENERAL ticket (MASTER 4.8). In a console that turned "bye", "thanks" or "and for
Signature?" into tickets nobody needed (CLI review item 11). This module sorts a line
into one of four kinds; ONLY a real question goes to the pipeline.

Safety: an exit word or small-talk phrase must match EXACTLY (after trimming case and
end punctuation), so no instruction can hide in one. A follow-up shortcut is taken only
when the injection guard finds nothing in the line (cli.py checks RequestGuard first),
so an attack never loses its alert by looking like a follow-up.
"""
from __future__ import annotations

import os
import re
import sys
import time
from dataclasses import dataclass
from typing import Callable, Literal

Kind = Literal["exit", "small_talk", "follow_up", "question"]

EXIT_WORDS = frozenset({"exit", "quit", "q", "bye", "goodbye", "bye bye", "see you"})
# Exact phrases only. Each maps to a fixed reply written here, never by the LLM.
SMALL_TALK: dict[str, str] = {
    **dict.fromkeys(("hi", "hello", "hey", "good morning", "good afternoon", "good evening", "namaste"),
                    "Hello. Ask me about your card: fees, limits, disputes or card terms."),
    **dict.fromkeys(("thanks", "thank you", "thankyou", "thanks a lot", "ty", "cheers"),
                    "You're welcome. Ask another question whenever you like."),
    **dict.fromkeys(("ok", "okay", "cool", "great", "fine", "got it", "noted", "alright"),
                    "Okay. Ask another question whenever you like."),
}
FOLLOW_UP_REPLY = ("I don't remember earlier questions, so I can't tell what this refers to. "
                   "Please ask the full question, for example \"What is the late payment fee?\"")
# A short line that only makes sense after an earlier answer.
_FOLLOW_UP_LEAD = re.compile(r"^(?:and|also|but|so|then|or|what about|how about|what if|same for|why not|why)\b")
_BARE_FOLLOW_UP = frozenset({"why", "how", "yes", "no", "really", "sure", "what", "huh", "and", "more"})
FOLLOW_UP_MAX_WORDS = 4  # "and for Signature?" is 3; "why was my limit declined?" (5) is a question


def normalise(line: str) -> str:
    """Lower case, single spaces, no punctuation at either end: "Bye!" -> "bye"."""
    text = " ".join(line.lower().split())
    return re.sub(r"^[\s.!?,;:'\"]+|[\s.!?,;:'\"]+$", "", text)


@dataclass(frozen=True)
class Line:
    kind: Kind
    text: str
    reply: str | None = None  # fixed reply for small talk / follow-up


def classify(line: str) -> Line:
    key = normalise(line)
    if key in EXIT_WORDS:
        return Line("exit", line)
    if key in SMALL_TALK:
        return Line("small_talk", line, SMALL_TALK[key])
    words = key.split()
    if key in _BARE_FOLLOW_UP or (words and len(words) <= FOLLOW_UP_MAX_WORDS and _FOLLOW_UP_LEAD.match(key)):
        return Line("follow_up", line, FOLLOW_UP_REPLY)
    return Line("question", line)


# --------------------------------------------------------------------------- pasted text

PASTE_GRACE_S = 0.05  # pasted characters arrive within milliseconds; typing is far slower


def more_input_waiting() -> bool:
    """True when more typed or pasted text is already waiting on a REAL console.

    CLI review item 10: input() returns one line, so a pasted 3-line message became 3
    separate requests (and up to 3 tickets). Piped input is NOT joined: there each line
    is meant as its own question."""
    if not sys.stdin.isatty():
        return False
    time.sleep(PASTE_GRACE_S)
    if os.name == "nt":
        import msvcrt  # noqa: PLC0415 - Windows only
        return bool(msvcrt.kbhit())
    import select  # noqa: PLC0415 - POSIX only
    ready, _, _ = select.select([sys.stdin], [], [], 0)
    return bool(ready)


def read_message(prompt: str, read: Callable[[str], str] = input,
                 waiting: Callable[[], bool] = more_input_waiting, max_lines: int = 50) -> str:
    """One message = the first line plus every line pasted with it, joined by spaces."""
    lines = [read(prompt)]
    while len(lines) < max_lines and waiting():
        lines.append(read(""))
    return " ".join(strip_bom(part).strip() for part in lines if strip_bom(part).strip())


def strip_bom(line: str) -> str:
    """Windows PowerShell 5.1 starts piped text with a byte-order mark (U+FEFF). It is an
    encoding artefact, not something the person typed: without this, "thanks" arrived as
    "\\ufeffthanks", missed the small-talk match and raised a GENERAL ticket."""
    return line.lstrip("\ufeff")
