"""PolicyGraph + GraphBuilder (MASTER_PROMPT s7.7, s8).

Relationships between clauses live ONLY here (never copied into chunk metadata).
Auto-extracted: REFERENCES, cue-detected OVERRIDES / CONFLICTS_WITH, and
APPLIES_TO_PRODUCT. Everything else is curated in config/policy_graph.json with
an evidence chunk. A curated edge with the same (type, from, to) as an auto edge
supplies the scope/resolution; an auto-detected conflict with no curated
resolution stays UNRESOLVED and makes affected questions refuse + GENERAL.
"""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Any, Iterable, Mapping, Sequence

from card_agent.config import normalise_ws

EDGE_TYPES = (
    "REFERENCES", "OVERRIDES", "CONFLICTS_WITH", "BLOCKS", "SUPPRESSES", "MAPS_TO_CODE",
    "ROUTES_TO", "APPLIES_TO_PRODUCT", "READS_FIELD", "GOVERNS",
)
QUARANTINED_DOC_IDS_ALWAYS = ("POL-OPS-012",)

_DOC = r"POL-[A-Z]{3}-[0-9]{3}"
_SECTION_OF = re.compile(rf"Section\s+([0-9]+)\s+of\s+({_DOC})")
_DOC_SECTION = re.compile(rf"({_DOC})\s+Section\s+([0-9]+)")
_DOC_REF = re.compile(_DOC)
_REGARDLESS = re.compile(rf"regardless\s+of\s+Section\s+([0-9]+)\s+of\s+({_DOC})")
_PREVAILS = re.compile(rf"({_DOC})\s+prevails")


class GraphError(Exception):
    """Graph integrity failure (dangling edge, edge to a quarantined doc, cycle). Build stops."""


@dataclass(frozen=True)
class Edge:
    frm: str
    to: str
    type: str
    scope: str | None = None
    origin: str = "curated"  # auto | curated
    evidence: str = ""
    resolution: str | None = None

    def key(self) -> tuple[str, str, str]:
        if self.type == "CONFLICTS_WITH":  # symmetric
            a, b = sorted((self.frm, self.to))
            return (self.type, a, b)
        return (self.type, self.frm, self.to)


def doc_of(node: str) -> str:
    return node.split("#", 1)[0]


# =========================================================================== builder


class GraphBuilder:
    def __init__(self, curated: Mapping[str, Any]) -> None:
        self.curated = curated

    def build(self, chunk_texts: Mapping[str, str], chunk_products: Mapping[str, Sequence[str]],
              all_chunk_ids: Iterable[str], known_doc_ids: Iterable[str],
              quarantined_doc_ids: Iterable[str]) -> tuple[PolicyGraph, list[str]]:
        """chunk_texts: ACTIVE chunks only. Returns the graph and warnings (suspended /
        unresolved edges). Raises GraphError for integrity failures."""
        nodes = self._typed_nodes()
        active_docs = {doc_of(c) for c in chunk_texts}
        for chunk_id in chunk_texts:
            nodes[chunk_id] = "Clause"
        for doc_id in active_docs:
            nodes[doc_id] = "Clause"
        auto = self._auto_edges(chunk_texts, chunk_products, set(chunk_texts))
        curated = [Edge(frm=e["from"], to=e["to"], type=e["type"], scope=e.get("scope"), origin="curated",
                        evidence=e.get("evidence", ""), resolution=e.get("resolution"))
                   for e in self.curated.get("edges", [])]
        merged: dict[tuple[str, str, str], Edge] = {e.key(): e for e in auto}
        for edge in curated:
            merged[edge.key()] = edge  # curated wins: supplies scope/resolution
        known = set(all_chunk_ids) | set(known_doc_ids)
        quarantined = set(quarantined_doc_ids) | set(QUARANTINED_DOC_IDS_ALWAYS)
        edges, suspended, warnings = self._check_edges(list(merged.values()), nodes, known, quarantined)
        _assert_no_override_cycle(edges)
        for edge in edges:
            if edge.type in ("OVERRIDES", "CONFLICTS_WITH") and edge.origin == "auto" and not edge.resolution:
                warnings.append(f"unresolved:{edge.type}:{edge.frm}->{edge.to}")
        doc_chunks: dict[str, list[str]] = defaultdict(list)
        for chunk_id in sorted(chunk_texts):
            doc_chunks[doc_of(chunk_id)].append(chunk_id)
        graph = PolicyGraph(edges, nodes, {k: tuple(v) for k, v in doc_chunks.items()}, suspended)
        return graph, warnings

    def _typed_nodes(self) -> dict[str, str]:
        nodes: dict[str, str] = {}
        for node_type, ids in self.curated.get("nodes", {}).items():
            for node_id in ids:
                nodes[node_id] = node_type
        return nodes

    @staticmethod
    def _auto_edges(chunk_texts: Mapping[str, str], chunk_products: Mapping[str, Sequence[str]],
                    chunk_ids: set[str]) -> list[Edge]:
        edges: list[Edge] = []
        for chunk_id, raw in chunk_texts.items():
            text = normalise_ws(raw)
            own = doc_of(chunk_id)
            section_targets: dict[str, str] = {}
            for num, doc in _SECTION_OF.findall(text):
                section_targets[doc] = f"{doc}#s{num}"
            for doc, num in _DOC_SECTION.findall(text):
                section_targets[doc] = f"{doc}#s{num}"
            targets: list[str] = []
            for doc in dict.fromkeys(_DOC_REF.findall(text)):
                if doc == own:
                    continue
                target = section_targets.get(doc, doc)
                targets.append(target if target in chunk_ids or target == doc else doc)
            for target in targets:
                edges.append(Edge(chunk_id, target, "REFERENCES", origin="auto", evidence=chunk_id))
            for num, doc in _REGARDLESS.findall(text):  # "capped ... regardless of Section 2 of X"
                edges.append(Edge(chunk_id, f"{doc}#s{num}", "OVERRIDES", origin="auto", evidence=chunk_id))
            prevails = _PREVAILS.search(text)
            if prevails and "conflict" in text.lower():  # "Where the two conflict, X prevails"
                winner = section_targets.get(prevails.group(1), prevails.group(1))
                edges.append(Edge(winner, chunk_id, "OVERRIDES", origin="auto", evidence=chunk_id))
                edges.append(Edge(chunk_id, winner, "CONFLICTS_WITH", origin="auto", evidence=chunk_id))
            for product in chunk_products.get(chunk_id, ()):
                edges.append(Edge(chunk_id, f"product:{product}", "APPLIES_TO_PRODUCT", origin="auto", evidence=chunk_id))
        return edges

    @staticmethod
    def _check_edges(edges: list[Edge], nodes: Mapping[str, str], known: set[str],
                     quarantined: set[str]) -> tuple[list[Edge], list[Edge], list[str]]:
        """Endpoint and evidence must be active nodes. Edges touching a quarantined doc
        fail the build; edges touching an EXCLUDED (hash-mismatch) doc are suspended.
        Suspended edges are KEPT aside: a suspended GOVERNS edge still marks its doc as
        required, so questions needing it fail closed (S14)."""
        kept: list[Edge] = []
        suspended: list[Edge] = []
        warnings: list[str] = []
        for edge in edges:
            if edge.type not in EDGE_TYPES:
                raise GraphError(f"unknown edge type {edge.type}")
            ends = (edge.frm, edge.to, edge.evidence)
            if any(doc_of(e) in quarantined for e in ends if e):
                raise GraphError(f"edge touches quarantined doc: {edge.frm} -> {edge.to}")
            if not edge.evidence:
                raise GraphError(f"edge without evidence: {edge.frm} -> {edge.to}")
            missing = [e for e in ends if e not in nodes]
            if not missing:
                kept.append(edge)
            elif all(e in known or doc_of(e) in known for e in missing):
                suspended.append(edge)
                warnings.append(f"suspended:{edge.type}:{edge.frm}->{edge.to}")
            else:
                raise GraphError(f"dangling edge {edge.type}: {edge.frm} -> {edge.to}")
        return kept, suspended, warnings


def _assert_no_override_cycle(edges: Sequence[Edge]) -> None:
    graph: dict[str, list[str]] = defaultdict(list)
    for e in edges:
        if e.type == "OVERRIDES":
            graph[e.frm].append(e.to)
    visiting: set[str] = set()
    done: set[str] = set()

    def visit(node: str) -> None:
        if node in done:
            return
        if node in visiting:
            raise GraphError(f"circular OVERRIDES at {node}")
        visiting.add(node)
        for nxt in graph.get(node, []):
            visit(nxt)
        visiting.discard(node)
        done.add(node)

    for start in list(graph):
        visit(start)


# =========================================================================== graph


class PolicyGraph:
    """Read-only graph API (s8)."""

    def __init__(self, edges: Sequence[Edge], nodes: Mapping[str, str], doc_chunks: Mapping[str, tuple[str, ...]],
                 suspended: Sequence[Edge] = ()) -> None:
        self.edges = tuple(edges)
        self.nodes = dict(nodes)
        self.doc_chunks = dict(doc_chunks)
        self.suspended = tuple(suspended)  # edges whose doc is excluded/quarantined right now

    # ----------------------------------------------------------- helpers

    def of_type(self, edge_type: str) -> list[Edge]:
        return [e for e in self.edges if e.type == edge_type]

    def resolve(self, node: str) -> list[str]:
        """Doc id -> its active chunks; chunk id -> itself; anything else -> []."""
        if node in self.doc_chunks:
            return list(self.doc_chunks[node])
        return [node] if self.nodes.get(node) == "Clause" and "#" in node else []

    # ----------------------------------------------------------- s8 API

    def governs(self, intent: str) -> list[str]:
        out: list[str] = []
        for e in self.of_type("GOVERNS"):
            if e.frm == f"intent:{intent}":
                out += self.resolve(e.to)
        return list(dict.fromkeys(out))

    def governed_docs(self, intent: str) -> list[str]:
        """Docs an intent REQUIRES, including those whose GOVERNS edge is suspended
        because the doc is excluded or quarantined (the S14 fail-closed gate uses this)."""
        edges = [*self.of_type("GOVERNS"), *(e for e in self.suspended if e.type == "GOVERNS")]
        return list(dict.fromkeys(doc_of(e.to) for e in edges if e.frm == f"intent:{intent}"))

    def blockers(self, action: str) -> list[str]:
        out: list[str] = []
        for e in self.of_type("BLOCKS"):
            if e.to == f"action:{action}":
                out += self.resolve(e.frm)
        return list(dict.fromkeys(out))

    def code_for(self, rule: str) -> str | None:
        for e in self.of_type("MAPS_TO_CODE"):
            if e.frm == f"rule:{rule}":
                code = e.to.removeprefix("code:")
                return None if code == "NONE" else code
        return None

    def codes(self) -> dict[str, str | None]:
        return {e.frm.removeprefix("rule:"): self.code_for(e.frm.removeprefix("rule:")) for e in self.of_type("MAPS_TO_CODE")}

    def queue_for(self, route: str) -> str:
        for e in self.of_type("ROUTES_TO"):
            if e.frm == f"route:{route}":
                return e.to.removeprefix("queue:")
        raise KeyError(route)

    def routes(self) -> dict[str, str]:
        return {e.frm.removeprefix("route:"): e.to.removeprefix("queue:") for e in self.of_type("ROUTES_TO")}

    def queues(self) -> frozenset[str]:
        return frozenset(n.removeprefix("queue:") for n, t in self.nodes.items() if t == "Queue")

    def overridden_in(self, scope: str) -> set[str]:
        out: set[str] = set()
        for e in self.of_type("OVERRIDES"):
            if e.scope == scope:
                out |= set(self.resolve(e.to))
        return out

    def resolution(self, a: str, b: str) -> str | None:
        key = tuple(sorted((a, b)))
        for e in self.of_type("CONFLICTS_WITH"):
            if tuple(sorted((e.frm, e.to))) == key:
                return e.resolution
        return None

    def unresolved_conflicts(self, chunk_ids: Iterable[str]) -> list[Edge]:
        """Conflicts/overrides touching these chunks with no curated resolution or scope."""
        ids = set(chunk_ids)
        out = []
        for e in self.edges:
            touches = set(self.resolve(e.frm) or [e.frm]) | set(self.resolve(e.to) or [e.to])
            if not touches & ids:
                continue
            if e.type == "CONFLICTS_WITH" and not e.resolution:
                out.append(e)
            elif e.type == "OVERRIDES" and not e.scope:
                out.append(e)
        return out

    def expand(self, chunk_ids: Sequence[str], intent: str, cap: int) -> list[str]:
        """One hop via REFERENCES (from the given chunks), GOVERNS (intent) and BLOCKS
        (the intent's action). Returned ids are graph additions (origin=graph)."""
        seen = set(chunk_ids)
        out: list[str] = []
        candidates: list[str] = []
        for e in self.of_type("REFERENCES"):
            if e.frm in seen:
                candidates += self.resolve(e.to)
        candidates += self.governs(intent)
        if intent == "limit_increase":
            candidates += self.blockers("limit_increase")
        for c in candidates:
            if c not in seen and c not in out:
                out.append(c)
            if len(out) >= cap:
                break
        return out

    def impact(self, changed_chunk_ids: Iterable[str]) -> dict[str, list[str]]:
        """Edges and rules affected by a change to these chunks (live-change demo)."""
        changed = set(changed_chunk_ids)
        changed_docs = {doc_of(c) for c in changed}

        def hit(node: str) -> bool:
            return node in changed or node in changed_docs

        edges = [e for e in self.edges if hit(e.frm) or hit(e.to) or e.evidence in changed]
        rules = sorted({e.frm for e in self.of_type("READS_FIELD") if e.evidence in changed}
                       | {e.frm for e in edges if e.frm.startswith("rule:")})
        return {"edges": [f"{e.type}: {e.frm} -> {e.to}" for e in edges], "rules": rules}

    # ----------------------------------------------------------- persistence

    def to_json(self) -> dict[str, Any]:
        return {"edges": [asdict(e) for e in self.edges], "nodes": self.nodes,
                "doc_chunks": {k: list(v) for k, v in self.doc_chunks.items()},
                "suspended": [asdict(e) for e in self.suspended]}

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> PolicyGraph:
        return cls([Edge(**e) for e in data["edges"]], data["nodes"],
                   {k: tuple(v) for k, v in data["doc_chunks"].items()},
                   [Edge(**e) for e in data.get("suspended", [])])
