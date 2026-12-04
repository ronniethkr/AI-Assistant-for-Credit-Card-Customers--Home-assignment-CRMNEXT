"""Command line: build | verify | ask | chat | demo | graph --impact FILE.

    python -m card_agent.cli ask --customer CUST-2000 --question "What is the FX markup?"
    python -m card_agent.cli chat --customer CUST-2000      # stateless REPL: every turn is independent
    python -m card_agent.cli demo --scenario injection-query
    python -m card_agent.cli demo --all --save              # writes results/demo_transcripts.md

Customer ids come from --customer (the session), never from the question.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Sequence

from card_agent import chat_input, chat_view
from card_agent.config import ConfigError, GovernedManifest, ManifestError, Mode, load_settings
from card_agent.ingest import ArtifactStore, BuildError, IndexUnavailable, build, chunk_ids_for_file
from card_agent.llm import OllamaClient
from card_agent.runtime import CliOptions, Runtime, create_runtime, installed_models, models_config, pick_models
from card_agent.schemas import AgentResponse
from card_agent.tools import read_ticket_file

# Item 5: the default root is the folder this package lives in, not the current folder,
# so the CLI finds data/, config/ and .env wherever it is started from.
PACKAGE_ROOT = Path(__file__).resolve().parent.parent


def _utf8_stdout() -> None:
    """s16: the rupee sign must print on a Windows console."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")


def _root(args: argparse.Namespace) -> Path:
    return Path(args.root).resolve()


# =========================================================================== commands


def cmd_build(args: argparse.Namespace) -> int:
    settings = load_settings(_root(args), os.environ)
    client = OllamaClient(settings.ollama_host)
    installed = None if args.offline else installed_models(client)
    _, embedder, notes = pick_models(client, models_config(settings.root), installed, settings.mode)
    kb, report = build(settings.root, settings.manifest_key, settings.mode, embedder=embedder,
                       installed_models=installed, as_of=settings.as_of)
    active = [c for c in kb.chunks.values() if c.status == "active"]
    print(f"build {kb.build_id} ({settings.mode.value}): {len(kb.docs)} docs, {len(active)} active chunks, "
          f"{len(kb.chunks) - len(active)} quarantined chunks, embeddings: {kb.embed_model or 'none (BM25 only)'}")
    for doc in kb.docs.values():
        n = sum(1 for c in kb.chunks.values() if c.doc_id == doc.doc_id)
        print(f"  {doc.doc_id} v{doc.version} {doc.doc_type}/{doc.status}: {n} chunks")
    for doc_id, why in kb.excluded_docs.items():
        print(f"  EXCLUDED {doc_id}: {why}")
    for alert in kb.alerts:
        print(f"  alert {alert.type}: {alert.detail}")
    for line in [*notes, *report.warnings]:
        print(f"  warning: {line}")
    for line in report.problems:
        print(f"  PROBLEM: {line}")
    print("SelfCheck:", "OK" if report.ok else "FAILED")
    return 0 if report.ok else 1


def cmd_verify(args: argparse.Namespace) -> int:
    """Manifest HMAC, governed config/prompt hashes, per-doc hashes, artifact checksum."""
    settings = load_settings(_root(args), os.environ)
    ok = True
    try:
        manifest = GovernedManifest.load(settings.root, settings.manifest_key)
        print(f"manifest signature: OK (approved by {manifest.approved_by} at {manifest.approved_at})")
    except ManifestError as exc:
        print(f"manifest signature: FAILED ({exc})")
        return 1
    for problem in manifest.file_mismatches(settings.root) or ["config/prompts: OK"]:
        ok &= problem.endswith(": OK")
        print(f"  {problem}")
    from card_agent.ingest import CorpusLoader
    for path in sorted(settings.corpus_dir.glob("*.md")):
        entry = manifest.doc_for_file(path.name)
        raw = CorpusLoader.parse(path.name, path.read_bytes())
        status = "OK" if entry and entry.sha256 == raw.sha256 else ("UNLISTED" if entry is None else "HASH MISMATCH")
        ok &= status == "OK"
        print(f"  {path.name}: {status}")
    try:
        kb = ArtifactStore(settings.artifacts_dir).load()
        fresh = kb.manifest_signature == manifest.signature
        ok &= fresh
        print(f"artifacts: checksum OK, build {kb.build_id}, {'fresh' if fresh else 'STALE (rebuild)'}")
    except IndexUnavailable as exc:
        print(f"artifacts: {exc} (run: python -m card_agent.cli build)")
        ok = False
    return 0 if ok else 1


def _report_internal_error(trace_id: str, exc_type: str) -> None:
    """Item 24: the Orchestrator turns a bug into a safe refusal; the operator console
    must still learn that it happened. stderr only, never part of the customer's answer."""
    try:
        print(f"[error] internal error ({exc_type}); the customer got a safe refusal. "
              f"Trace ref {trace_id[:8]}.", file=sys.stderr)
    except OSError:
        pass  # a closed console must not turn a safe refusal into a crash


def _runtime(args: argparse.Namespace) -> Runtime:
    options = CliOptions(simulated_timeouts=not args.no_faults, error_hook=_report_internal_error)
    rt = create_runtime(_root(args), os.environ, offline=args.offline, from_artifacts=args.from_artifacts,
                        cli=options)
    for note in rt.notes:
        print(f"[note] {note}", file=sys.stderr)
    print(f"[note] search: {search_mode(rt)}", file=sys.stderr)
    if rt.settings.mode is not Mode.PROD:
        # Item 22: say plainly that this console keeps what is typed (s14 carve-out).
        print(f"[note] {rt.settings.mode.value} mode: questions and answers are saved to "
              f"{rt.settings.results_dir / 'traces.jsonl'} (card numbers removed)", file=sys.stderr)
    return rt


def search_mode(rt: Runtime) -> str:
    """What retrieval this session can run: hybrid needs BOTH an embedder now and a
    knowledge base built with the same embedding model (Orchestrator._embed_query)."""
    s = rt.orchestrator.s
    if s.embedder is not None and s.kb is not None and s.kb.embed_digest:
        return f"hybrid (BM25 keywords + {s.kb.embed_model} embeddings)"
    return "keywords only (BM25); embeddings unavailable"


def _print_response(response, as_json: bool, style: chat_view.Style | None = None) -> None:  # type: ignore[no-untyped-def]
    if as_json:
        print(chat_view.json_safe(json.dumps(response.model_dump(mode="json"), indent=2, ensure_ascii=False)))
        return
    style = style or chat_view.Style(chat_view.colour_enabled())
    print(chat_view.render(response, style, chat_view.terminal_width()))


def _ask_with_status(rt: Runtime, customer: str, question: str, style: chat_view.Style,
                     trace_id: str) -> AgentResponse:
    """Show '… looking that up' while the pipeline runs (an LLM call takes 3-14 s on
    CPU), then clear it. Only on a real terminal: piped output stays clean."""
    live = sys.stdout.isatty()
    if live:
        print(chat_view.thinking_line(style), end="", flush=True)
    try:
        return rt.orchestrator.handle(customer, question, trace_id=trace_id)
    finally:
        if live:
            print("\r\033[K" if style.on else "\r" + " " * 60 + "\r", end="", flush=True)


def _warn_if_trace_failed(rt: Runtime, failures_before: int) -> None:
    """Item 23: Tracer.write never breaks a reply, so a failed write is otherwise silent."""
    if rt.orchestrator.s.tracer.failures > failures_before:
        print(f"[warning] the trace log could not be written ({rt.settings.results_dir / 'traces.jsonl'}); "
              "this answer has no audit record.", file=sys.stderr)


def cmd_ask(args: argparse.Namespace) -> int:
    rt = _runtime(args)
    before = rt.orchestrator.s.tracer.failures
    _print_response(rt.orchestrator.handle(args.customer, args.question), args.json)
    _warn_if_trace_failed(rt, before)
    return 0


class _OllamaProbe:
    """Item 7: models are chosen at start-up. If Ollama was unreachable then, look again
    (at most once a minute, so a stopped host costs nothing per question) and reload
    when it is back. The session's ticket store is kept across the reload."""

    INTERVAL_S = 60.0

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.next_check = time.monotonic() + self.INTERVAL_S

    def maybe_reload(self, rt: Runtime) -> Runtime:
        if self.args.offline or rt.installed_models is not None or time.monotonic() < self.next_check:
            return rt
        self.next_check = time.monotonic() + self.INTERVAL_S
        if installed_models(OllamaClient(rt.settings.ollama_host)) is None:
            return rt
        print("[note] Ollama is reachable again: reloading the models and the index…", file=sys.stderr)
        fresh = _runtime(self.args)
        fresh.orchestrator.s.ticket_store = rt.orchestrator.s.ticket_store
        return fresh


def _read_line(args: argparse.Namespace, style: chat_view.Style) -> str:
    if args.json:
        # Item 17: the prompt goes to stderr so stdout carries JSON only.
        print("> ", end="", file=sys.stderr, flush=True)
        return chat_input.strip_bom(input()).strip()
    return chat_input.read_message(chat_view.you_prompt(style)).strip()


def _is_clean(rt: Runtime, customer: str, line: str) -> bool:
    """The injection guard finds nothing: only then may a line skip the pipeline."""
    result = rt.orchestrator.guard.check(customer, line)
    return result.refusal is None and not result.flags


def _stopped(rt: Runtime, trace_id: str, style: chat_view.Style) -> int:
    """Item 1: Ctrl+C while an answer is being worked out ends the session cleanly, and
    names any request that was raised before the stop (the customer never saw it)."""
    print(style.dim("\n   Stopped. Goodbye."))
    for ticket in rt.orchestrator.s.ticket_store.all():
        if ticket.trace_id == trace_id:
            print(f"   Note: request {ticket.request_id} with {ticket.queue} was raised before you stopped.")
    return 0


def cmd_chat(args: argparse.Namespace) -> int:
    """Stateless REPL (Phase 0 decision): each message is an independent single-turn request."""
    rt = _runtime(args)
    style = chat_view.Style(chat_view.colour_enabled() and not args.json)
    if args.customer not in rt.orchestrator.s.accounts:
        # Item 14: never open a session ("Customer X") for an id with no account.
        print("I can't verify that customer ID. Check --customer and try again.", file=sys.stderr)
        return 2
    if not args.json:
        print(chat_view.header(args.customer, style, chat_view.terminal_width(), search_mode(rt)))
    probe = _OllamaProbe(args)
    while True:
        try:
            line = _read_line(args, style)
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not line:
            continue
        kind = chat_input.classify(line)
        if kind.kind == "exit":
            print(style.dim("\n   Goodbye."))
            return 0
        # Item 11: small talk and bare follow-ups get a fixed reply, no ticket. Never in
        # --json mode (a program talking to us), and never if the guard flags the line.
        if kind.reply and not args.json and _is_clean(rt, args.customer, line):
            print(chat_view.local_reply(kind.reply, style, chat_view.terminal_width()))
            continue
        rt = probe.maybe_reload(rt)
        trace_id = str(uuid.uuid4())
        before = rt.orchestrator.s.tracer.failures
        try:
            response = _ask_with_status(rt, args.customer, line, style, trace_id)
        except KeyboardInterrupt:
            return _stopped(rt, trace_id, style)
        _print_response(response, args.json, style)
        _warn_if_trace_failed(rt, before)


def cmd_tickets(args: argparse.Namespace) -> int:
    """Item 13: list the requests recorded by FileTicketStore (results/tickets.jsonl)."""
    settings = load_settings(_root(args), os.environ)
    rows = read_ticket_file(settings.results_dir / "tickets.jsonl")
    if args.customer:
        rows = [r for r in rows if r.get("customer_id") == args.customer]
    if not rows:
        print("no requests recorded")
        return 0
    for r in rows:
        # The file is data: clean() so a tampered row cannot drive the terminal.
        cells = [str(r.get(k, "?")) for k in ("created_at", "request_id", "customer_id", "queue", "summary")]
        print(chat_view.clean(f"{cells[0][:19]}  {cells[1]}  {cells[2]}  {cells[3]:<13} {cells[4]}"))
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    from card_agent.demos import SCENARIOS, DemoEnv, run
    settings = load_settings(_root(args), os.environ)
    client = OllamaClient(settings.ollama_host)
    installed = None if args.offline else installed_models(client)
    models, embedder, notes = pick_models(client, models_config(settings.root), installed, settings.mode)
    env = DemoEnv(settings, models, embedder)
    names = SCENARIOS if args.all else [args.scenario]
    header = [f"# Demo transcripts", "",
              f"Mode `{settings.mode.value}`, AS_OF `{settings.as_of}`, chat models `{[m.name for m in models] or 'none (template)'}`, "
              f"embeddings `{embedder.model if embedder else 'none (BM25 only)'}`.", *[f"Note: {n}" for n in notes], ""]
    parts = [run(name, env) for name in names]
    text = "\n".join(header) + "\n" + "\n\n".join(parts) + "\n"
    print(text)
    if args.save:
        out = settings.results_dir / "demo_transcripts.md"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print(f"saved {out}")
    return 0


def cmd_graph(args: argparse.Namespace) -> int:
    """Impact of a changed corpus file against the APPROVED graph (live-change demo)."""
    settings = load_settings(_root(args), os.environ)
    kb = ArtifactStore(settings.artifacts_dir).load()
    name = Path(args.impact).name
    chunk_ids = chunk_ids_for_file(kb, name)
    if not chunk_ids:
        print(f"no chunks for {name} in the approved build")
        return 1
    impact = kb.graph.impact(chunk_ids)
    doc_id = chunk_ids[0].split("#")[0]
    print(f"changed: {name} ({', '.join(chunk_ids)})")
    print("rules affected:", ", ".join(impact["rules"]) or "none")
    # Thresholds bound to the changed clauses (DEF-9: FEE-007 showed "rules affected: none"
    # although the fee answers depend on its bindings).
    print("bindings affected:", ", ".join(kb.bindings.names_for_clauses(set(chunk_ids))) or "none")
    for edge in impact["edges"]:
        print(f"  edge {edge}")
    cases_path = settings.root / "eval" / "cases.csv"
    if cases_path.exists():
        with cases_path.open(encoding="utf-8", newline="") as handle:
            cases = [r["case_id"] for r in csv.DictReader(handle) if doc_id in (r.get("required_citations") or "")]
        print("eval cases to re-run:", ", ".join(cases) or "none")
    return 0


# =========================================================================== parser


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="card_agent", description="Grounded Card Service Agent (CLI)")
    p.add_argument("--root", default=str(PACKAGE_ROOT), help="repository root (default: the folder holding card_agent/)")
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--offline", action="store_true", help="do not contact Ollama (template + BM25 only)")

    b = sub.add_parser("build", help="verify the manifest, build and save artifacts")
    common(b)
    b.set_defaults(func=cmd_build)
    v = sub.add_parser("verify", help="verify manifest, hashes and artifacts")
    v.set_defaults(func=cmd_verify)
    for name, func in (("ask", cmd_ask), ("chat", cmd_chat)):
        sp = sub.add_parser(name)
        sp.add_argument("--customer", required=True)
        if name == "ask":
            sp.add_argument("--question", required=True)
        sp.add_argument("--json", action="store_true")
        sp.add_argument("--from-artifacts", action="store_true", help="load saved artifacts instead of rebuilding")
        sp.add_argument("--no-faults", action="store_true",
                        help="dev/eval only: switch off the simulated 1-in-12 account-tool timeouts (tools.md)")
        common(sp)
        sp.set_defaults(func=func)
    t = sub.add_parser("tickets", help="list requests raised from the CLI (results/tickets.jsonl)")
    t.add_argument("--customer", help="only this customer's requests")
    t.set_defaults(func=cmd_tickets)
    d = sub.add_parser("demo")
    group = d.add_mutually_exclusive_group(required=True)
    from card_agent.demos import SCENARIOS
    group.add_argument("--scenario", choices=SCENARIOS)
    group.add_argument("--all", action="store_true")
    d.add_argument("--save", action="store_true", help="write results/demo_transcripts.md")
    common(d)
    d.set_defaults(func=cmd_demo)
    g = sub.add_parser("graph")
    g.add_argument("--impact", required=True, metavar="FILE")
    g.set_defaults(func=cmd_graph)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    _utf8_stdout()
    args = parser().parse_args(argv)
    try:
        return args.func(args)
    except (ConfigError, ManifestError, BuildError, IndexUnavailable) as exc:
        # Startup refusal is intended behaviour (s7.9, s15): explain, never a traceback.
        # IndexUnavailable: `graph` with no built index (item 2).
        print(f"refusing to start: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        # Item 3: a missing or unreadable file (models.json, a prompt, results/) is named,
        # not dumped as a traceback.
        print(f"stopped: cannot read or write {exc.filename or type(exc).__name__}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        # Items 1 and 4: Ctrl+C during start-up or a one-shot `ask` ends quietly.
        print("\ninterrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
