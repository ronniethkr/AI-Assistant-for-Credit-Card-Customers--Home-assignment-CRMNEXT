"""Terminal rendering for `cli chat` / `cli ask` (presentation only).

Pure: it formats an AgentResponse that code already built and validated. It never
adds, drops or rewrites content: the message text is shown paragraph by paragraph,
in the order MessageAssembler wrote it (MASTER s4: decision sentence -> explanation
-> action lines). It only adds layout: labels, wrapping, spacing, colour.

Standard library only (CLAUDE.md s5 allows no UI dependency). Colour is ANSI and is
switched off when the output is not a terminal or NO_COLOR is set (no-color.org).
"""
from __future__ import annotations

import os
import re
import shutil
import sys
import textwrap
import unicodedata
from dataclasses import dataclass
from typing import Mapping, TextIO

from card_agent.schemas import AgentResponse, Behaviour

MIN_WIDTH, MAX_WIDTH = 50, 100
INDENT = "   "
# Plain-language status for the footer. Behaviour values are code-owned (MASTER 4.1).
_STATUS: Mapping[Behaviour, str] = {
    Behaviour.ANSWER: "Answered",
    Behaviour.DECLINE_WITH_REASON: "Declined",
    Behaviour.RAISE_REQUEST: "Passed to a team",
    Behaviour.REFUSE: "Not answered",
}
_SECONDARY = re.compile(r"^You also asked about ")
# A sentence ends at . ? ! followed by a space and a capital or ₹ ("s2, POL-SVC-006)." stays whole).
_SENTENCE_END = re.compile(r"(?<=[.?!])\s+(?=[A-Z₹])")
# CLI review item 19: never end a line after an abbreviation ("approx. Rs 500").
_ABBREVIATIONS = ("approx.", "e.g.", "i.e.", "etc.", "vs.", "no.", "nos.", "rs.", "mr.", "mrs.", "ms.", "dr.",
                  "st.", "max.", "min.", "incl.", "excl.", "p.a.", "a/c.")
# CLI review item 21: text from the LLM or the command line is printed, so terminal
# control characters are removed first. C0/C1 controls and ESC could move the cursor,
# recolour or clear the screen; bidi overrides could make text read differently from
# what it is. Newlines are kept; zero-width joiners (emoji) are not controls and stay.
_UNSAFE = re.compile(r"[\x00-\x09\x0b-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]")


def clean(text: str) -> str:
    """Remove terminal control characters. Layout only: no printable character changes."""
    return _UNSAFE.sub("", text)


def json_safe(dumped: str) -> str:
    """For `--json`: json.dumps already escapes C0 controls; DEL, C1 and bidi controls
    pass through raw with ensure_ascii=False. Escape them too (still valid JSON, since
    they can only occur inside strings), so printing the JSON can't drive the terminal."""
    return re.sub(r"[\x7f-\x9f\u202a-\u202e\u2066-\u2069]", lambda m: f"\\u{ord(m.group()):04x}", dumped)


def display_width(text: str) -> int:
    """Columns a string takes in a terminal: wide (CJK, most emoji) count 2, combining
    marks and zero-width characters 0 (CLI review item 20; len() miscounts both)."""
    width = 0
    for ch in text:
        if unicodedata.combining(ch) or unicodedata.category(ch) in ("Mn", "Me", "Cf"):
            continue
        width += 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
    return width


def fit(text: str, columns: int) -> str:
    """Cut text to at most `columns` display columns, ending in … when cut, then pad."""
    if display_width(text) <= columns:
        return text + " " * (columns - display_width(text))
    out = ""
    for ch in text:
        if display_width(out + ch) > columns - 1:
            break
        out += ch
    return out + "…" + " " * (columns - 1 - display_width(out))


@dataclass(frozen=True)
class Style:
    """ANSI codes, or empty strings when colour is off."""

    on: bool

    def _code(self, code: str, text: str) -> str:
        return f"\033[{code}m{text}\033[0m" if self.on else text

    def bold(self, text: str) -> str:
        return self._code("1", text)

    def dim(self, text: str) -> str:
        return self._code("2", text)

    def accent(self, text: str) -> str:  # labels and the header frame
        return self._code("36", text)

    def you(self, text: str) -> str:
        return self._code("1;32", text)

    def bot(self, text: str) -> str:
        return self._code("1;36", text)

    def warn(self, text: str) -> str:
        return self._code("33", text)

    def ticket(self, text: str) -> str:
        return self._code("35", text)


def colour_enabled(stream: TextIO | None = None, env: Mapping[str, str] | None = None) -> bool:
    """Colour only on a real terminal, and never when NO_COLOR is set."""
    stream = stream or sys.stdout
    env = os.environ if env is None else env
    if env.get("NO_COLOR") or not getattr(stream, "isatty", lambda: False)():
        return False
    return _enable_windows_vt()


def _enable_windows_vt() -> bool:
    """Windows consoles need virtual-terminal processing switched on for ANSI codes.
    Windows Terminal and VS Code already have it; the classic console may not."""
    if os.name != "nt":
        return True
    try:
        import ctypes  # noqa: PLC0415 - Windows only
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        handle = kernel32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
        mode = ctypes.c_uint32()
        if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            return False
        return bool(kernel32.SetConsoleMode(handle, mode.value | 0x0004))  # ENABLE_VIRTUAL_TERMINAL_PROCESSING
    except (AttributeError, OSError):
        return False


def terminal_width() -> int:
    return max(MIN_WIDTH, min(MAX_WIDTH, shutil.get_terminal_size((88, 24)).columns - 2))


def _wrap(text: str, width: int, indent: str = INDENT) -> list[str]:
    # Never split a word: ids such as POL-FEE-007#charges or SR-1A2B3C4D stay whole.
    return textwrap.wrap(text, width=width, initial_indent=indent, subsequent_indent=indent,
                         break_long_words=False, break_on_hyphens=False) or [indent]


# =========================================================================== blocks


def header(customer_id: str, style: Style, width: int, search: str | None = None) -> str:
    inner = width - 2
    title = " Card Service Assistant "
    rows = [
        # Not "Signed in": the id comes from --customer and is not authenticated (item 14).
        f"Customer {clean(customer_id)} (from --customer, not verified)",
        "Answers come only from the bank's published card policies.",
        *([f"Search: {search}"] if search else []),  # which retrieval this session runs
        "Each question is answered on its own: I don't remember earlier ones.",
        "Type 'exit' or press Ctrl+C to leave.",
    ]
    lines = [
        style.accent("╭─" + title + "─" * max(0, inner - len(title) - 1) + "╮"),
        # fit(): a long or wide id is cut with … so the right border never moves (item 20).
        *(style.accent("│") + fit(f" {text}", inner) + style.accent("│") for text in rows),
        style.accent("╰" + "─" * inner + "╯"),
    ]
    return "\n".join(lines)


# Footer label for meta.retrieval. "not_run" (refused before search) shows nothing.
_SEARCH_LABEL: Mapping[str, str] = {"hybrid": "hybrid search", "keyword": "keyword search only"}


def you_prompt(style: Style) -> str:
    return "\n" + style.you(" You ›") + " "


def thinking_line(style: Style) -> str:
    # Ctrl+C is the way out of a slow model call (item 6), so say so while waiting.
    return style.dim(f"{INDENT}… looking that up (Ctrl+C to stop)")


def local_reply(text: str, style: Style, width: int) -> str:
    """A fixed reply written by chat_input, not by the agent: no pipeline, no ticket."""
    out = ["", style.bot(" Assistant"), "", *_wrap(text, width)]
    note = "not sent to the agent · no ticket"
    out += ["", INDENT + style.dim("─" * max(4, width - len(note) - len(INDENT) - 1) + " " + note)]
    return "\n".join(out)


def render(response: AgentResponse, style: Style, width: int) -> str:
    """The assistant's turn: label, paragraphs, sources, footer."""
    out = ["", style.bot(" Assistant")]
    paragraphs = [p.strip() for p in clean(response.message).split("\n\n") if p.strip()]
    actions = _action_indexes(paragraphs, len(response.actions))
    for i, paragraph in enumerate(paragraphs):
        out.append("")
        out += _paragraph(paragraph, first=i == 0, is_action=i in actions, response=response,
                          style=style, width=width)
    out += _sources(response, style, width)
    out += ["", _footer(response, style, width)]
    return "\n".join(out)


def _action_indexes(paragraphs: list[str], n_actions: int) -> set[int]:
    """Which paragraphs are ticket lines, found from STRUCTURE, not wording (item 18).

    MessageAssembler writes exactly one line per action result, after the explanation
    and before the optional "You also asked about…" note (MASTER s4 order). So they are
    the last n_actions paragraphs, ignoring that note."""
    end = len(paragraphs) - (1 if paragraphs and _SECONDARY.match(paragraphs[-1]) else 0)
    return set(range(max(0, end - n_actions), end))


def _paragraph(text: str, *, first: bool, is_action: bool, response: AgentResponse, style: Style,
               width: int) -> list[str]:
    if is_action:
        lines = _wrap(text, width - 2, indent="")
        return [INDENT + style.ticket(("▸ " if i == 0 else "  ") + line) for i, line in enumerate(lines)]
    if _SECONDARY.match(text):
        return [style.dim(line) for line in _wrap(text, width)]
    # One sentence per line: an explanation of 4-6 facts reads as a wall of text when
    # wrapped as one block. Layout only: the words and their order are unchanged.
    lines = [line for sentence in split_sentences(text) for line in _wrap(sentence, width)]
    # Non-answers open with the code-written decision sentence (MASTER 4.13): emphasise it.
    if first and response.behaviour is not Behaviour.ANSWER:
        return [style.bold(line) for line in lines]
    return lines


def split_sentences(text: str) -> list[str]:
    """Split at sentence ends, then re-join any piece that ended on an abbreviation."""
    out: list[str] = []
    for piece in _SENTENCE_END.split(text):
        # Whole last word only: "hours." must not match the abbreviation "rs.".
        if out and out[-1].split() and out[-1].split()[-1].lower() in _ABBREVIATIONS:
            out[-1] = f"{out[-1]} {piece}"
        else:
            out.append(piece)
    return out


def _sources(response: AgentResponse, style: Style, width: int) -> list[str]:
    """One line per policy document, with the sections cited. Never scores or hashes."""
    sections: dict[str, list[str]] = {}
    titles: dict[str, str] = {}
    for c in response.citations:
        titles[c.doc_id] = clean(c.title)
        # "s5" for numbered sections; otherwise the chunk's own name ("charges").
        label = f"s{c.section_no}" if c.section_no else c.chunk_id.split("#", 1)[1].replace("_", " ")
        if label not in sections.setdefault(c.doc_id, []):
            sections[c.doc_id].append(label)
    if not sections:
        return []
    out = ["", INDENT + style.dim("Sources")]
    for doc_id, labels in sections.items():
        named = [x for x in labels if x != "body"]  # "body" = the whole document: no label needed
        text = f"• {doc_id} {titles[doc_id]}" + (f" ({', '.join(named)})" if named else "")
        out += [style.dim(line) for line in _wrap(text, width, indent=INDENT + "  ")]
    return out


def _footer(response: AgentResponse, style: Style, width: int) -> str:
    """A thin rule ending in the status, any reason codes and a short trace reference
    (what a colleague needs to find this answer in the trace log)."""
    parts = [_STATUS.get(response.behaviour, response.behaviour.value)]
    if response.reason_codes:
        parts.append("reason " + ", ".join(response.reason_codes))
    if response.meta.retrieval in _SEARCH_LABEL:
        # Per answer: shows when semantic search (nomic-embed-text) actually ran.
        parts.append(_SEARCH_LABEL[response.meta.retrieval])
    parts.append(f"ref {response.trace_id[:8]}")
    text = " · ".join(parts)
    room = width - len(INDENT)
    if len(text) + 5 <= room:  # fits after a rule of at least 4: one line
        line = INDENT + style.dim("─" * (room - len(text) - 1) + " " + text)
    else:  # narrow terminal: the rule alone, then the parts wrapped (never past `width`)
        wrapped = textwrap.wrap(text, room, break_long_words=False, break_on_hyphens=False)
        line = "\n".join([INDENT + style.dim("─" * room), *(INDENT + style.dim(w) for w in wrapped)])
    if response.degraded.flag:
        line += "\n" + INDENT + style.warn("⚠ Limited answer: your account details couldn't be loaded.")
    return line
