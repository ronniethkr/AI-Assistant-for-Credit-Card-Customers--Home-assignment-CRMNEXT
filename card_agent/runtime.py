"""Composition root: settings -> Ollama check -> build (or load) -> Orchestrator.

The ONLY place where real Ollama clients are created. Everything below this layer
receives its dependencies, so tests and demos swap in stubs (MASTER s16).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Sequence

from card_agent.config import (
    Catalogs, ConfigError, GovernedManifest, ManifestError, Mode, Settings, SystemClock, canonical_text, load_settings,
)
from card_agent.ingest import ArtifactStore, IndexUnavailable, KnowledgeBase, SelfCheckReport, build
from card_agent.llm import (
    ChatModel, Composer, LLMUnavailable, ModelRouter, OllamaChatModel, OllamaClient, OllamaEmbedder, PromptRegistry,
    TemplateRenderer,
)
from card_agent.pipeline import Orchestrator, Services
from card_agent.tools import AccountsFile, FileTicketStore, TicketStore
from card_agent.tracing import Tracer

# v3: no must_include lines (they leaked, DEF-1), rule 10 keeps conditions, rule 11 no labels.
# v1 and v2 are kept unedited for rollback.
PROMPT_FILE = "compose_v3.txt"


@dataclass
class Runtime:
    settings: Settings
    kb: KnowledgeBase | None
    report: SelfCheckReport | None
    orchestrator: Orchestrator
    installed_models: Mapping[str, str] | None
    chat_models: tuple[str, ...]
    notes: tuple[str, ...]


def models_config(root: Path) -> dict:
    """CLI review item 3: a missing or broken models.json is a start-up refusal, not a traceback."""
    try:
        return json.loads(canonical_text((root / "config" / "models.json").read_bytes()))
    except (OSError, ValueError) as exc:
        raise ConfigError(f"config/models.json unreadable ({type(exc).__name__})") from None


def installed_models(client: OllamaClient) -> dict[str, str] | None:
    """name -> digest from /api/tags, or None when Ollama is unreachable."""
    try:
        return client.tags()
    except LLMUnavailable:
        return None


def pick_models(client: OllamaClient, cfg: Mapping, installed: Mapping[str, str] | None,
                mode: Mode) -> tuple[list[ChatModel], OllamaEmbedder | None, list[str]]:
    """primary -> fallback order from config/models.json. s15: a digest mismatch is a
    warning in dev/eval and disables the model in prod (the SelfCheck also fails)."""
    notes: list[str] = []
    if installed is None:
        return [], None, ["Ollama unreachable: template-only replies, BM25-only retrieval"]
    chat: list[ChatModel] = []
    for role in ("primary", "fallback"):
        name, digest = cfg[role]["name"], cfg[role]["digest"]
        if name not in installed:
            notes.append(f"{role} model {name} not installed")
            continue
        if installed[name] != digest:
            notes.append(f"{role} model {name} digest differs from config/models.json")
            if mode is Mode.PROD:
                continue
        chat.append(OllamaChatModel(client, name, installed[name]))
    embed_cfg = cfg["embed"]
    embedder = None
    if embed_cfg["name"] in installed and (installed[embed_cfg["name"]] == embed_cfg["digest"] or mode is not Mode.PROD):
        embedder = OllamaEmbedder(client, embed_cfg["name"], installed[embed_cfg["name"]])
    else:
        notes.append("embedding model unavailable: BM25-only retrieval")
    return chat, embedder, notes


def load_or_build(settings: Settings, embedder: OllamaEmbedder | None, installed: Mapping[str, str] | None,
                  from_artifacts: bool) -> tuple[KnowledgeBase | None, SelfCheckReport | None, list[str]]:
    """Default: rebuild at start (fast; embeddings are cached). --from-artifacts loads the
    checksummed artifacts and fails CLOSED (kb=None -> every question refused + GENERAL)
    if they are missing, corrupt or stale against the signed manifest."""
    if from_artifacts:
        try:
            kb = ArtifactStore(settings.artifacts_dir).load()
            manifest = GovernedManifest.load(settings.root, settings.manifest_key)
            if kb.manifest_signature != manifest.signature:
                raise IndexUnavailable("artifacts are stale (manifest changed)")
            return kb, None, []
        except (IndexUnavailable, ManifestError) as exc:
            return None, None, [f"index unavailable: {exc}"]
    kb, report = build(settings.root, settings.manifest_key, settings.mode, embedder=embedder,
                       installed_models=installed, as_of=settings.as_of)
    return kb, report, list(report.warnings)


OFFLINE_NOTE = "offline mode (--offline): template-only replies, BM25-only retrieval"
# The CLI trace log is rotated at this size (CLI review item 22); eval traces never are.
CLI_TRACE_MAX_BYTES = 5_000_000


@dataclass(frozen=True)
class CliOptions:
    """Console-only behaviour (CLI review items 9, 12, 13, 16, 22, 24). The API and the
    eval call create_runtime without it and keep the defaults exactly as before."""

    persist_tickets: bool = True        # FileTicketStore: results/tickets.jsonl + session reuse
    simulated_timeouts: bool = True     # tools.md's 1-in-12 timeouts; --no-faults turns them off
    error_hook: Callable[[str, str], None] | None = None


def create_runtime(root: Path, environ: Mapping[str, str], *, offline: bool = False,
                   from_artifacts: bool = False, chat_models: Sequence[ChatModel] | None = None,
                   cli: CliOptions | None = None) -> Runtime:
    """Raises ConfigError / ManifestError / BuildError when the service must not start."""
    settings = load_settings(root, environ)
    if cli and not cli.simulated_timeouts and settings.mode is Mode.PROD:
        raise ConfigError("--no-faults is for dev/eval only")
    client = OllamaClient(settings.ollama_host)
    installed = None if offline else installed_models(client)
    models, embedder, notes = pick_models(client, models_config(root), installed, settings.mode)
    if chat_models is not None:
        models = list(chat_models)
    kb, report, build_notes = load_or_build(settings, embedder, installed, from_artifacts)
    if offline:
        # CLI review item 15: "--offline" is a choice, not "Ollama unreachable".
        notes, build_notes = [OFFLINE_NOTE], [n for n in build_notes if "Ollama unreachable" not in n]
    composer = Composer(ModelRouter(models), PromptRegistry.load(settings.prompts_dir / PROMPT_FILE), TemplateRenderer())
    services = Services(
        kb=kb, composer=composer,
        tracer=Tracer(settings.results_dir / "traces.jsonl", settings.mode, settings.log_salt,
                      max_bytes=CLI_TRACE_MAX_BYTES if cli else None),
        ticket_store=_ticket_store(settings, cli), accounts=AccountsFile(settings.accounts_path),
        clock=settings.clock(), mode=settings.mode, tenant_id=settings.tenant_id,
        embedder=embedder if kb is not None and kb.embed_digest else None, catalogs=Catalogs.default(),
    )
    if cli:
        services.error_hook = cli.error_hook
        if not cli.simulated_timeouts:
            services.timeout_rate = 0.0
    return Runtime(settings, kb, report, Orchestrator(services), installed,
                   tuple(m.name for m in models), tuple(notes + build_notes))


def _ticket_store(settings: Settings, cli: CliOptions | None) -> TicketStore:
    if cli and cli.persist_tickets:
        return FileTicketStore(settings.results_dir / "tickets.jsonl", lambda: SystemClock().now().isoformat())
    return TicketStore()


def runtime_from_env(root: Path | None = None) -> Runtime:
    import os
    return create_runtime(root or Path.cwd(), os.environ)


__all__ = ["CliOptions", "Runtime", "create_runtime", "load_settings", "runtime_from_env"]
