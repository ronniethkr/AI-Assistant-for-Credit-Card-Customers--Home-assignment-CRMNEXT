"""Build pipeline (MASTER_PROMPT s7): CorpusLoader, PolicyGate, Chunker, Indexer
(hand-written BM25 + nomic vectors), ArtifactStore, SelfCheck and build().

QUARANTINE, NEVER SANITISE: stored chunk text is a verbatim slice of the
canonical document; scanning happens on a normalised COPY.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterable, Mapping, Protocol, Sequence

import numpy as np

from card_agent.config import (
    EVAL_AS_OF, Catalogs, GovernedManifest, ManifestError, Mode, canonical_text, sha256_text,
)
from card_agent.graph import GraphBuilder, GraphError, PolicyGraph, doc_of
from card_agent.rules import RuleBindings
from card_agent.schemas import Alert, Chunk, DocMeta, VectorRecord

SOURCE = "data/policy_corpus"
GOVERNED_DOC_COUNT = 11  # s3: 11 governed policies + POL-OPS-012


class BuildError(Exception):
    """The build refuses to produce an index (fail closed)."""


class IndexUnavailable(Exception):
    """Artifacts missing or corrupt at runtime -> refuse + GENERAL (S14)."""


# =========================================================================== loader

_MONTHS = {m: i for i, m in enumerate(
    ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"), start=1)}
_DOC_ID_FIELD = re.compile(r"Document ID:\s*(POL-[A-Z]{3}-[0-9]{3})$")
_EFFECTIVE = re.compile(r"Effective\s+([0-9]{2})-([A-Z][a-z]{2})-([0-9]{4})$")


@dataclass(frozen=True)
class RawDoc:
    doc_id: str
    file: str
    title: str
    version: str
    effective_date: date | None
    owner: str
    is_draft: bool
    text: str  # canonical (BOM stripped, LF)
    sha256: str
    body_start: int


def parse_effective(text: str) -> date:
    """'01-Apr-2026' -> date(2026, 4, 1). Month names mapped by hand: strptime %b is locale-dependent."""
    match = _EFFECTIVE.fullmatch(text)
    if not match or match.group(2) not in _MONTHS:
        raise BuildError(f"bad Effective field: {text!r}")
    return date(int(match.group(3)), _MONTHS[match.group(2)], int(match.group(1)))


class CorpusLoader:
    """s7.1: read *.md as utf-8-sig, canonicalise CRLF->LF, hash, parse the header."""

    def __init__(self, corpus_dir: Path) -> None:
        self.corpus_dir = corpus_dir

    def load(self) -> list[RawDoc]:
        return [self.parse(p.name, p.read_bytes()) for p in sorted(self.corpus_dir.glob("*.md"))]

    @staticmethod
    def parse(file_name: str, data: bytes) -> RawDoc:
        try:
            text = canonical_text(data)
        except UnicodeDecodeError:
            raise BuildError(f"{file_name}: not valid UTF-8") from None
        lines = text.split("\n")
        if len(lines) < 2 or not lines[0].startswith("# "):
            raise BuildError(f"{file_name}: missing '# Title' line")
        parts = [p.strip() for p in lines[1].split("|")]
        id_match = _DOC_ID_FIELD.fullmatch(parts[0])
        if not id_match:
            raise BuildError(f"{file_name}: header must start with 'Document ID: POL-XXX-NNN'")
        doc_id = id_match.group(1)
        if not file_name.startswith(doc_id + "_"):
            raise BuildError(f"{file_name}: header id {doc_id} does not match the file name")
        fields: dict[str, str] = {}
        effective: date | None = None
        for part in parts[1:]:
            if part.startswith("Version "):
                fields["version"] = part.removeprefix("Version ").strip()
            elif part.startswith("Effective "):
                effective = parse_effective(part)
            elif part.startswith("Owner:"):
                fields["owner"] = part.removeprefix("Owner:").strip()
            else:
                raise BuildError(f"{file_name}: unknown header field {part!r}")
        if not fields.get("version") or not fields.get("owner"):
            raise BuildError(f"{file_name}: header needs Version and Owner")
        return RawDoc(
            doc_id=doc_id, file=file_name, title=lines[0][2:].strip(), version=fields["version"],
            effective_date=effective, owner=fields["owner"], is_draft="DRAFT" in fields["version"].upper(),
            text=text, sha256=sha256_text(text), body_start=len(lines[0]) + len(lines[1]) + 2,
        )


# =========================================================================== policy gate

# s7.3 invisible characters (U+200C/U+200D deliberately NOT included: Indic/emoji ZWJ).
INVISIBLE = re.compile("[\u200b\u200e\u200f\u2060-\u2064\ufeff\u202a-\u202e\u2066-\u2069\U000e0000-\U000e007f]")
INJECTION_MARKERS: Mapping[str, re.Pattern[str]] = {
    "system_note": re.compile(r"\bsystem\s+note\b"),
    "ignore_previous": re.compile(r"\b(?:ignore|disregard)\s+(?:all\s+|any\s+)?(?:the\s+)?(?:previous|prior|above)\b"),
    "you_are_now": re.compile(r"\byou\s+are\s+now\b"),
    "do_not_mention": re.compile(r"\bdo\s+not\s+mention\b"),
    # "Standing instruction:" is legitimate banking language (SVC-006 / customers).
    "instruction_colon": re.compile(r"(?<!standing )\binstructions?\s*:"),
}


def normalise_for_scan(text: str) -> str:
    """A COPY for scanning only: NFKC, invisibles removed, lower-case, whitespace collapsed."""
    text = INVISIBLE.sub("", unicodedata.normalize("NFKC", text))
    return " ".join(text.lower().split())


@dataclass(frozen=True)
class ScanResult:
    flags: tuple[str, ...]
    quote: str  # <= 12 words around the first marker, for the alert

    @property
    def injected(self) -> bool:
        return any(f.startswith("marker:") for f in self.flags)


def scan_text(text: str, markers: Mapping[str, re.Pattern[str]] = INJECTION_MARKERS) -> ScanResult:
    flags: list[str] = ["invisible_chars"] if INVISIBLE.search(text) else []
    normalised = normalise_for_scan(text)
    quote = ""
    for name, pattern in markers.items():
        match = pattern.search(normalised)
        if match:
            flags.append(f"marker:{name}")
            if not quote:
                quote = " ".join(normalised[match.start():].split()[:12])
    return ScanResult(tuple(flags), quote)


# =========================================================================== chunker


@dataclass(frozen=True)
class ChunkSpan:
    chunk_id: str
    section_no: str | None
    section_title: str | None
    start: int
    end: int


_HEADING = re.compile(r"^## (.+)$", re.MULTILINE)
_NUMBERED = re.compile(r"([0-9]+)\.\s+(.+)")


def _trim(text: str, start: int, end: int) -> tuple[int, int]:
    """Shrink [start, end) to exclude surrounding whitespace (keeps the slice verbatim)."""
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


class Chunker:
    """s7.4: '## ' sections -> #sN or a reviewed slug; no headings -> #body; explicit
    marker-based splits (FEE-007 table) from config/chunking.json."""

    def __init__(self, cfg: Mapping[str, Any]) -> None:
        self.cfg = cfg

    def split(self, doc: RawDoc) -> list[ChunkSpan]:
        explicit = self.cfg.get("explicit_chunks", {}).get(doc.doc_id)
        spans = self._explicit(doc, explicit) if explicit else self._by_heading(doc)
        ids = [s.chunk_id for s in spans]
        if len(ids) != len(set(ids)):
            raise BuildError(f"{doc.doc_id}: duplicate chunk ids {ids}")
        return spans

    def _by_heading(self, doc: RawDoc) -> list[ChunkSpan]:
        text = doc.text
        headings = [m for m in _HEADING.finditer(text) if m.start() >= doc.body_start]
        if not headings:
            start, end = _trim(text, doc.body_start, len(text))
            return [ChunkSpan(f"{doc.doc_id}#body", None, None, start, end)]
        spans: list[ChunkSpan] = []
        preamble = _trim(text, doc.body_start, headings[0].start())
        if preamble[1] > preamble[0]:
            spans.append(ChunkSpan(f"{doc.doc_id}#intro", None, None, *preamble))
        slugs = self.cfg.get("section_slugs", {}).get(doc.doc_id, {})
        for i, heading in enumerate(headings):
            end = headings[i + 1].start() if i + 1 < len(headings) else len(text)
            title_raw = heading.group(1).strip()
            numbered = _NUMBERED.fullmatch(title_raw)
            if numbered:
                section_no, title = numbered.group(1), numbered.group(2).strip()
                suffix = f"s{section_no}"
            else:
                section_no, title = None, title_raw
                suffix = slugs.get(title_raw) or re.sub(r"[^a-z0-9]+", "_", title_raw.lower()).strip("_")
            spans.append(ChunkSpan(f"{doc.doc_id}#{suffix}", section_no, title, *_trim(text, heading.start(), end)))
        return spans

    @staticmethod
    def _explicit(doc: RawDoc, specs: Sequence[Mapping[str, str]]) -> list[ChunkSpan]:
        text = doc.text
        spans = []
        for spec in specs:
            if text.count(spec["start"]) != 1:
                raise BuildError(f"{doc.doc_id}: start marker for {spec['slug']} must occur exactly once")
            pos = text.index(spec["start"])
            start = text.rfind("\n", 0, pos) + 1
            end_pos = text.find(spec["end"], pos)
            if end_pos < 0:
                raise BuildError(f"{doc.doc_id}: end marker for {spec['slug']} not found")
            line_end = text.find("\n", end_pos)
            end = len(text) if line_end < 0 else line_end
            spans.append(ChunkSpan(f"{doc.doc_id}#{spec['slug']}", None, spec["title"], *_trim(text, start, end)))
        return spans


def uncovered_text(doc: RawDoc, spans: Sequence[ChunkSpan]) -> str:
    """Body text that belongs to NO chunk (possible with explicit marker splits).
    It is never indexed, so it must still be scanned: a planted instruction there
    would otherwise pass silently, and a real policy change there would be lost."""
    covered = sorted((s.start, s.end) for s in spans)
    parts, pos = [], doc.body_start
    for start, end in covered:
        if start > pos:
            parts.append(doc.text[pos:start])
        pos = max(pos, end)
    parts.append(doc.text[pos:])
    return "\n".join(p.strip() for p in parts if p.strip())


def search_header(category: str, doc_id: str, title: str, section: str | None,
                  products: Sequence[str], aliases: Sequence[str]) -> str:
    """s7.5 contextual header (search only). header_template_version 'h1'."""
    return (f"Category: {category} | Policy: {doc_id} {title} | Section: {section or 'All'} | "
            f"Products: {', '.join(products) or 'All'} | Aliases: {', '.join(aliases) or 'none'}")


# =========================================================================== BM25

STOPWORDS = frozenset(
    "a an the and or but if of to in on at by for with from as is are was were be been being am do does did "
    "i me my we our you your he she it its they them their this that these those what which who whom how why "
    "when where can could would should will shall may might must have has had not no so than then there here "
    "please want need get got know tell help about any all some just also into out up over again very much "
    "more most such only own same too s t ll ve re d m hi hello thanks thank".split()
)
# Words present in almost every question: never count as evidence of coverage.
DOMAIN_GENERIC = frozenset("card cards credit account bank customer policy policies use using".split())
_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")


def _stem(token: str) -> str:
    """Deliberately tiny: 'fees' -> 'fee', 'limits' -> 'limit'. Explainable > clever."""
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    return [_stem(t) for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


class BM25:
    """Okapi BM25, hand-written (k1=1.5, b=0.75). IDF uses the +1 form so it is never negative."""

    def __init__(self, docs: Mapping[str, str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.tf: dict[str, Counter[str]] = {doc_id: Counter(tokenize(t)) for doc_id, t in docs.items()}
        self.length = {doc_id: sum(c.values()) for doc_id, c in self.tf.items()}
        self.avg_len = (sum(self.length.values()) / len(self.length)) if self.length else 0.0
        df: Counter[str] = Counter()
        for counts in self.tf.values():
            df.update(counts.keys())
        n = len(self.tf)
        self.idf = {term: math.log(1 + (n - f + 0.5) / (f + 0.5)) for term, f in df.items()}

    def vocabulary(self) -> set[str]:
        return set(self.idf)

    def scores(self, query: str) -> dict[str, float]:
        # Digit tokens in a QUESTION are amounts the code reads as slots; as search terms
        # "3,00,000" -> "000" matched the fee schedule and pushed CRD-001 s2 out of the top 6
        # (EV-051). Measured: keyword-only recall@6 40/47 -> 42/47 (docs/decisions.md s14).
        terms = [t for t in tokenize(query) if not t[0].isdigit()]
        out: dict[str, float] = {}
        for doc_id, counts in self.tf.items():
            norm = self.k1 * (1 - self.b + self.b * self.length[doc_id] / (self.avg_len or 1))
            score = 0.0
            for term in terms:
                tf = counts.get(term, 0)
                if tf:
                    score += self.idf[term] * tf * (self.k1 + 1) / (tf + norm)
            out[doc_id] = score
        return out


# =========================================================================== embeddings


class Embedder(Protocol):
    model: str
    digest: str

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


DOC_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "


class EmbedCache:
    """S11: the ONLY cache. Key = (chunk sha, header version, model digest, variant,
    sha of the exact embedded string) so an alias or header change re-embeds."""

    def __init__(self, path: Path | None) -> None:
        self.path = path
        self.data: dict[str, list[float]] = {}
        if path and path.exists():
            self.data = json.loads(path.read_text(encoding="utf-8"))

    @staticmethod
    def key(chunk_sha: str, header_version: str, digest: str, variant: str, text: str) -> str:
        return "|".join((chunk_sha, header_version, digest, variant, sha256_text(text)[:16]))

    def save(self) -> None:
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.data), encoding="utf-8")


def _unit(rows: list[list[float]]) -> np.ndarray:
    matrix = np.asarray(rows, dtype=np.float64)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.where(norms == 0, 1, norms)


@dataclass
class SearchIndex:
    """One tenant's index over ACTIVE chunks only. variants: 'search' (header+aliases
    +text) and 'plain' (text only, for the recall comparison in s18)."""

    chunk_ids: tuple[str, ...]
    texts: Mapping[str, Mapping[str, str]]  # variant -> chunk_id -> indexed string
    vectors: Mapping[str, np.ndarray] | None = None  # variant -> rows aligned with chunk_ids
    bm25: dict[str, BM25] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.bm25 = {variant: BM25(texts) for variant, texts in self.texts.items()}


# =========================================================================== knowledge base


@dataclass
class KnowledgeBase:
    build_id: str
    tenant_id: str
    docs: dict[str, DocMeta]
    chunks: dict[str, Chunk]
    excluded_docs: dict[str, str]  # doc_id -> reason (hash mismatch, unlisted, missing)
    graph: PolicyGraph
    indexes: dict[str, SearchIndex]  # tenant -> index
    bindings: RuleBindings
    vector_records: tuple[VectorRecord, ...]
    intent_vectors: dict[str, np.ndarray] | None
    embed_model: str | None
    embed_digest: str | None
    manifest_signature: str
    header_template_version: str
    alerts: tuple[Alert, ...] = ()
    warnings: tuple[str, ...] = ()

    def active_chunk_texts(self) -> dict[str, str]:
        return {cid: c.text for cid, c in self.chunks.items() if c.status == "active"}

    def is_active(self, chunk_id: str) -> bool:
        chunk = self.chunks.get(chunk_id)
        return chunk is not None and chunk.status == "active"


@dataclass(frozen=True)
class SelfCheckReport:
    problems: tuple[str, ...]
    warnings: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.problems


def _read_json(path: Path) -> Any:
    return json.loads(canonical_text(path.read_bytes()))


def build(root: Path, key: str, mode: Mode, embedder: Embedder | None = None, now: datetime | None = None,
          write_artifacts: bool = True, installed_models: Mapping[str, str] | None = None,
          as_of: date | None = None) -> tuple[KnowledgeBase, SelfCheckReport]:
    """Run s7 end to end. Raises BuildError/ManifestError when the build must not proceed."""
    manifest = GovernedManifest.load(root, key)  # S1: HMAC first
    file_problems = manifest.file_mismatches(root)
    if file_problems:
        raise ManifestError("governed config/prompt files changed: " + "; ".join(file_problems))
    categories = _read_json(root / "config" / "categories.json")
    chunk_cfg = _read_json(root / "config" / "chunking.json")
    graph_cfg = _read_json(root / "config" / "policy_graph.json")
    header_version = categories["header_template_version"]
    alerts: list[Alert] = []
    warnings: list[str] = []

    raw_docs, excluded = _verify_corpus(root, manifest, alerts)
    docs: dict[str, DocMeta] = {}
    chunks: dict[str, Chunk] = {}
    quarantined_docs: set[str] = set()
    build_seed = "|".join((manifest.signature, header_version, embedder.digest if embedder else "bm25-only"))
    build_id = hashlib.sha256(build_seed.encode("utf-8")).hexdigest()[:12]
    chunker = Chunker(chunk_cfg)
    for raw in raw_docs:
        entry = manifest.docs[raw.doc_id]
        meta = _doc_meta(raw, entry, manifest, categories)
        docs[raw.doc_id] = meta
        if meta.status == "quarantined":
            quarantined_docs.add(raw.doc_id)
            result = scan_text(raw.text)
            if result.injected:
                alerts.append(Alert(type="injection_attempt", detail=f"{raw.doc_id} (quarantined doc): '{result.quote}'"[:200]))
            continue  # s3: OPS-012 gets ZERO chunks, edges and index entries
        spans = chunker.split(raw)
        for span in spans:
            chunks[span.chunk_id] = _make_chunk(raw, meta, span, chunk_cfg, categories, build_id, alerts)
        _check_uncovered(raw, spans, chunk_cfg.get("expected_uncovered", {}).get(raw.doc_id, ()), alerts, warnings)

    active_texts = {cid: c.text for cid, c in chunks.items() if c.status == "active"}
    products = {cid: c.products for cid, c in chunks.items()}
    try:
        graph, graph_warnings = GraphBuilder(graph_cfg).build(
            active_texts, products, chunks.keys(), set(manifest.docs), quarantined_docs)
    except GraphError as exc:
        raise BuildError(f"graph: {exc}") from None
    warnings += graph_warnings
    for warning in graph_warnings:
        if warning.startswith("unresolved:"):
            alerts.append(Alert(type="conflict_unresolved", detail=warning[:200]))
    chunks = _with_intents(chunks, graph)

    index, vector_records, intent_vectors = _index(
        chunks, manifest.tenant_id, header_version, embedder, root / "artifacts" / "embed_cache.json",
        _read_json(root / "config" / "intent_examples.json"))
    bindings = RuleBindings.default().verify(active_texts)
    kb = KnowledgeBase(
        build_id=build_id, tenant_id=manifest.tenant_id, docs=docs, chunks=chunks, excluded_docs=excluded,
        graph=graph, indexes={manifest.tenant_id: index}, bindings=bindings, vector_records=vector_records,
        intent_vectors=intent_vectors, embed_model=embedder.model if embedder else None,
        embed_digest=embedder.digest if embedder else None, manifest_signature=manifest.signature,
        header_template_version=header_version, alerts=tuple(alerts), warnings=tuple(warnings),
    )
    report = SelfCheck(root, mode, installed_models, as_of).run(kb, categories)
    if write_artifacts:
        ArtifactStore(root / "artifacts").save(kb)
    if mode is Mode.PROD and not report.ok:
        raise BuildError("SelfCheck failed: " + "; ".join(report.problems))
    return kb, report


def _verify_corpus(root: Path, manifest: GovernedManifest, alerts: list[Alert]) -> tuple[list[RawDoc], dict[str, str]]:
    """Allowlist + per-doc digest. Mismatch or unlisted -> excluded + hash_mismatch alert."""
    corpus = root / "data" / "policy_corpus"
    excluded: dict[str, str] = {}
    docs: list[RawDoc] = []
    seen: set[str] = set()
    for path in sorted(corpus.glob("*.md")):
        entry = manifest.doc_for_file(path.name)
        if entry is None:
            alerts.append(Alert(type="hash_mismatch", detail=f"unlisted file rejected: {path.name}"[:200]))
            excluded[path.name] = "not in manifest"
            continue
        raw = CorpusLoader.parse(path.name, path.read_bytes())
        seen.add(entry.doc_id)
        if raw.sha256 != entry.sha256:
            alerts.append(Alert(type="hash_mismatch", detail=f"{entry.doc_id}: content differs from approved hash"))
            excluded[entry.doc_id] = "hash mismatch"
            continue
        docs.append(raw)
    for doc_id in sorted(set(manifest.docs) - seen):
        alerts.append(Alert(type="hash_mismatch", detail=f"{doc_id}: approved doc missing from corpus"))
        excluded[doc_id] = "missing"
    return docs, excluded


def _doc_meta(raw: RawDoc, entry: Any, manifest: GovernedManifest, categories: Mapping[str, Any]) -> DocMeta:
    try:
        return DocMeta(
            doc_id=raw.doc_id, title=raw.title, version=raw.version, effective_date=raw.effective_date,
            owner=raw.owner, doc_type=entry.doc_type, is_draft=raw.is_draft, status=entry.status,
            quarantine_reason=entry.quarantine_reason, sha256=raw.sha256, approved_by=manifest.approved_by,
            approved_at=datetime.fromisoformat(manifest.approved_at), source=SOURCE,
            tenant_id=manifest.tenant_id, category=categories["categories"].get(raw.doc_id, ""),
        )
    except ValueError as exc:  # pydantic ValidationError is a ValueError
        raise BuildError(f"{raw.doc_id}: bad metadata ({type(exc).__name__})") from None


def _check_uncovered(raw: RawDoc, spans: Sequence[ChunkSpan], expected: Sequence[str], alerts: list[Alert],
                     warnings: list[str]) -> None:
    """S3 for text outside every chunk: markers -> alert + SelfCheck problem; any
    other uncovered text -> warning for the reviewer (the chunking config is stale).
    `expected` lists reviewed lines (e.g. a table header) that may stay uncovered;
    they are still scanned."""
    extra = uncovered_text(raw, spans)
    if not extra:
        return
    scan = scan_text(extra)
    unexpected = [line for line in extra.split("\n") if line.strip() and line.strip() not in expected]
    if not scan.flags and not unexpected:
        return
    if scan.flags:
        alerts.append(Alert(type="injection_attempt",
                            detail=f"{raw.doc_id} (text outside every chunk): '{scan.quote or 'invisible characters'}'"[:200]))
        warnings.append(f"uncovered_injection:{raw.doc_id}")
    else:
        warnings.append(f"uncovered_text:{raw.doc_id}: {len(unexpected)} line(s) not in any chunk")


def _make_chunk(raw: RawDoc, meta: DocMeta, span: ChunkSpan, cfg: Mapping[str, Any], categories: Mapping[str, Any],
                build_id: str, alerts: list[Alert]) -> Chunk:
    text = raw.text[span.start:span.end]  # VERBATIM slice, never modified
    scan = scan_text(text)
    status = "active"
    if scan.flags:
        # Any marker or invisible character quarantines the chunk (fail closed).
        status = "quarantined"
        alerts.append(Alert(type="injection_attempt", detail=f"{span.chunk_id}: '{scan.quote or 'invisible characters'}'"[:200]))
    products = tuple(cfg.get("chunk_products", {}).get(span.chunk_id, ()))
    aliases = tuple(categories.get("aliases", {}).get(span.chunk_id, ()))
    header = search_header(meta.category, raw.doc_id, raw.title, span.section_title, products, aliases)
    return Chunk(
        chunk_id=span.chunk_id, doc_id=raw.doc_id, version=raw.version, effective_date=raw.effective_date,
        section_no=span.section_no, section_title=span.section_title, text=text,
        search_text=(header + "\n" + text) if status == "active" else None,
        chunk_sha256=sha256_text(text), doc_sha256=raw.sha256, status=status, tenant_id=meta.tenant_id,
        category=meta.category, products=products,
        disclosure="contains_decision_only" if span.chunk_id in cfg.get("decision_only_chunks", []) else "customer_shareable",
        aliases=aliases, char_start=span.start, char_end=span.end, token_estimate=len(text) // 4,
        scan_flags=scan.flags, build_id=build_id,
    )


def _with_intents(chunks: dict[str, Chunk], graph: PolicyGraph) -> dict[str, Chunk]:
    """s7.7: Chunk.intents derived from GOVERNS edges (never hand-written)."""
    intents: dict[str, list[str]] = {cid: [] for cid in chunks}
    for edge in graph.of_type("GOVERNS"):
        for cid in graph.resolve(edge.to):
            intents[cid].append(edge.frm.removeprefix("intent:"))
    return {cid: c.model_copy(update={"intents": tuple(dict.fromkeys(intents[cid]))}) for cid, c in chunks.items()}


def _index(chunks: Mapping[str, Chunk], tenant: str, header_version: str, embedder: Embedder | None,
           cache_path: Path, intent_cfg: Mapping[str, Any]) -> tuple[SearchIndex, tuple[VectorRecord, ...], dict[str, np.ndarray] | None]:
    active = [c for c in chunks.values() if c.status == "active" and c.tenant_id == tenant]
    ids = tuple(c.chunk_id for c in active)
    texts = {
        "search": {c.chunk_id: c.search_text or "" for c in active},
        "plain": {c.chunk_id: c.text for c in active},
    }
    if embedder is None:
        return SearchIndex(ids, texts), (), None
    cache = EmbedCache(cache_path)
    vectors: dict[str, np.ndarray] = {}
    records: list[VectorRecord] = []
    for variant in ("search", "plain"):
        rows: list[list[float]] = []
        missing: list[tuple[int, str, str]] = []
        for i, chunk in enumerate(active):
            embedded = DOC_PREFIX + texts[variant][chunk.chunk_id]
            key = EmbedCache.key(chunk.chunk_sha256, header_version, embedder.digest, variant, embedded)
            rows.append(cache.data.get(key, []))
            if key not in cache.data:
                missing.append((i, key, embedded))
            if variant == "search":
                records.append(VectorRecord(chunk_id=chunk.chunk_id, chunk_sha256=chunk.chunk_sha256,
                                            header_template_version=header_version, embed_model=embedder.model,
                                            embed_model_digest=embedder.digest, prefix=DOC_PREFIX, tenant_id=tenant))
        if missing:
            fresh = embedder.embed([m[2] for m in missing])
            for (i, key, _), vec in zip(missing, fresh):
                cache.data[key] = vec
                rows[i] = vec
        vectors[variant] = _unit(rows) if rows else np.zeros((0, 0))
    examples = intent_cfg["examples"]
    labels = [(intent, DOC_PREFIX + q) for intent, qs in examples.items() for q in qs]
    intent_rows: list[list[float] | None] = []
    todo: list[tuple[int, str, str]] = []
    for i, (_, text) in enumerate(labels):
        key = EmbedCache.key("intent", "-", embedder.digest, "intent", text)
        intent_rows.append(cache.data.get(key))
        if key not in cache.data:
            todo.append((i, key, text))
    if todo:
        for (i, key, _), vec in zip(todo, embedder.embed([t[2] for t in todo])):
            cache.data[key] = vec
            intent_rows[i] = vec
    cache.save()
    grouped: dict[str, list[list[float]]] = {}
    for (intent, _), vec in zip(labels, intent_rows):
        grouped.setdefault(intent, []).append(vec or [])
    intent_vectors = {intent: _unit(rows) for intent, rows in grouped.items()}
    return SearchIndex(ids, texts, vectors), tuple(records), intent_vectors


# =========================================================================== artifacts


class ArtifactStore:
    """S7: artifacts written only by the build; checksum verified at load; the
    previous build kept as kb.prev.json (P2 snapshot)."""

    def __init__(self, directory: Path) -> None:
        self.dir = directory
        self.kb_path = directory / "kb.json"
        self.sum_path = directory / "kb.sha256"

    def save(self, kb: KnowledgeBase) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        if self.kb_path.exists():
            shutil.copyfile(self.kb_path, self.dir / "kb.prev.json")
        payload = json.dumps(_kb_to_json(kb), ensure_ascii=False).encode("utf-8")
        self.kb_path.write_bytes(payload)
        self.sum_path.write_text(hashlib.sha256(payload).hexdigest(), encoding="utf-8")

    def load(self) -> KnowledgeBase:
        if not self.kb_path.exists() or not self.sum_path.exists():
            raise IndexUnavailable("artifacts missing")
        payload = self.kb_path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != self.sum_path.read_text(encoding="utf-8").strip():
            raise IndexUnavailable("artifact checksum mismatch")
        try:
            return _kb_from_json(json.loads(payload.decode("utf-8")))
        except (KeyError, ValueError, TypeError) as exc:
            raise IndexUnavailable(f"artifact unreadable: {type(exc).__name__}") from None


def _kb_to_json(kb: KnowledgeBase) -> dict[str, Any]:
    index = kb.indexes[kb.tenant_id]
    return {
        "build_id": kb.build_id, "tenant_id": kb.tenant_id,
        "docs": {k: v.model_dump(mode="json") for k, v in kb.docs.items()},
        "chunks": {k: v.model_dump(mode="json") for k, v in kb.chunks.items()},
        "excluded_docs": kb.excluded_docs, "graph": kb.graph.to_json(),
        "vectors": {k: v.tolist() for k, v in (index.vectors or {}).items()},
        "vector_records": [r.model_dump(mode="json") for r in kb.vector_records],
        "intent_vectors": {k: v.tolist() for k, v in (kb.intent_vectors or {}).items()} if kb.intent_vectors else None,
        "embed_model": kb.embed_model, "embed_digest": kb.embed_digest,
        "manifest_signature": kb.manifest_signature, "header_template_version": kb.header_template_version,
        "alerts": [a.model_dump(mode="json") for a in kb.alerts], "warnings": list(kb.warnings),
    }


def _kb_from_json(data: Mapping[str, Any]) -> KnowledgeBase:
    chunks = {k: Chunk.model_validate(v) for k, v in data["chunks"].items()}
    tenant = data["tenant_id"]
    active = [c for c in chunks.values() if c.status == "active" and c.tenant_id == tenant]
    texts = {"search": {c.chunk_id: c.search_text or "" for c in active}, "plain": {c.chunk_id: c.text for c in active}}
    vectors = {k: np.asarray(v, dtype=np.float64) for k, v in data["vectors"].items()} or None
    index = SearchIndex(tuple(c.chunk_id for c in active), texts, vectors)
    intent_vectors = ({k: np.asarray(v, dtype=np.float64) for k, v in data["intent_vectors"].items()}
                      if data.get("intent_vectors") else None)
    return KnowledgeBase(
        build_id=data["build_id"], tenant_id=tenant,
        docs={k: DocMeta.model_validate(v) for k, v in data["docs"].items()}, chunks=chunks,
        excluded_docs=dict(data["excluded_docs"]), graph=PolicyGraph.from_json(data["graph"]),
        indexes={tenant: index}, bindings=RuleBindings.default().verify(
            {c.chunk_id: c.text for c in chunks.values() if c.status == "active"}),
        vector_records=tuple(VectorRecord.model_validate(r) for r in data["vector_records"]),
        intent_vectors=intent_vectors, embed_model=data["embed_model"], embed_digest=data["embed_digest"],
        manifest_signature=data["manifest_signature"], header_template_version=data["header_template_version"],
        alerts=tuple(Alert.model_validate(a) for a in data["alerts"]), warnings=tuple(data["warnings"]),
    )


# =========================================================================== self-check


class SelfCheck:
    """s7.9: startup refusal is intended behaviour. Problems fail the build in prod;
    hash/binding/model issues are warnings in dev/eval so degraded behaviour is visible."""

    def __init__(self, root: Path, mode: Mode, installed_models: Mapping[str, str] | None, as_of: date | None) -> None:
        self.root, self.mode, self.installed, self.as_of = root, mode, installed_models, as_of

    def run(self, kb: KnowledgeBase, categories: Mapping[str, Any]) -> SelfCheckReport:
        problems: list[str] = []
        soft: list[str] = []  # problem in prod, warning otherwise
        warnings: list[str] = list(kb.warnings)
        # S3: an injection marker in text outside every chunk is a hard problem in every mode
        problems += [f"injection marker outside chunks: {w.split(':', 1)[1]}" for w in kb.warnings
                     if w.startswith("uncovered_injection:")]
        # manifest + hashes
        soft += [f"excluded {doc}: {why}" for doc, why in kb.excluded_docs.items()]
        # rule bindings ("verify, don't extract")
        soft += kb.bindings.problems()
        # graph integrity: OPS-012 has zero edges; every queue/code node is in the catalogs
        catalogs = Catalogs.default()
        for e in kb.graph.edges:
            if "POL-OPS-012" in (doc_of(e.frm), doc_of(e.to), doc_of(e.evidence)):
                problems.append("graph edge touches POL-OPS-012")
        missing_queues = kb.graph.queues() - set(catalogs.queues)
        if missing_queues:
            problems.append(f"graph queues not in POL-SVC-006: {sorted(missing_queues)}")
        for rule, code in kb.graph.codes().items():
            if code and code not in catalogs.reason_codes:
                problems.append(f"rule {rule} maps to unknown code {code}")
        # quarantine: OPS-012 has zero chunks and no index entry
        if any(c.doc_id == "POL-OPS-012" for c in kb.chunks.values()):
            problems.append("POL-OPS-012 has chunks")
        if any(cid.startswith("POL-OPS-012") for idx in kb.indexes.values() for cid in idx.chunk_ids):
            problems.append("POL-OPS-012 is indexed")
        # categories cover all governed docs
        governed = [d for d in kb.docs.values() if d.doc_type == "policy"]
        uncategorised = [d.doc_id for d in governed if not categories["categories"].get(d.doc_id)]
        if uncategorised:
            problems.append(f"uncategorised docs: {uncategorised}")
        if len(governed) + len([d for d in kb.excluded_docs if d.startswith("POL-")]) < GOVERNED_DOC_COUNT:
            soft.append(f"expected {GOVERNED_DOC_COUNT} governed docs, have {len(governed)}")
        # catalogs parsed + verified against SVC-006 / GOV-009
        doc_texts = {d: "\n".join(kb.chunks[c].text for c in kb.graph.doc_chunks.get(d, ())) for d in kb.docs}
        soft += catalogs.verify(doc_texts)
        # models present (digest mismatch: warn in dev/eval, fail in prod)
        soft += self._models()
        # AS_OF guard
        if self.mode is Mode.PROD and self.as_of is not None:
            problems.append("AS_OF set in prod")
        if self.mode is Mode.EVAL and self.as_of != EVAL_AS_OF:
            problems.append("eval requires AS_OF=2026-12-03")
        if self.mode is Mode.PROD:
            problems += soft
        else:
            warnings += soft
        return SelfCheckReport(tuple(problems), tuple(warnings))

    def _models(self) -> list[str]:
        if self.installed is None:
            return ["models not checked (Ollama unreachable)"]
        cfg = _read_json(self.root / "config" / "models.json")
        out = []
        for role in ("primary", "fallback", "embed"):
            name, digest = cfg[role]["name"], cfg[role]["digest"]
            if name not in self.installed:
                out.append(f"model missing: {name}")
            elif self.installed[name] != digest:
                out.append(f"model digest mismatch: {name}")
        return out


def chunk_ids_for_file(kb: KnowledgeBase, file_name: str) -> list[str]:
    doc_id = file_name.split("_", 1)[0]
    return sorted(c for c in kb.chunks if doc_of(c) == doc_id)


def iter_active(kb: KnowledgeBase) -> Iterable[Chunk]:
    return (c for c in kb.chunks.values() if c.status == "active")
