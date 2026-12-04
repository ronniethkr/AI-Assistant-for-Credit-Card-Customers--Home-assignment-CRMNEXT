"""approve_corpus: the ONLY writer of config/governed_docs.json (S1, MASTER s7.2).

A human runs this after reviewing a corpus/config/prompt change. It recomputes
canonical hashes, keeps each doc's reviewed classification (doc_type / status),
applies explicit --operational-note / --quarantine / --restore flags, and signs
the result with HMAC-SHA256 (key from CORPUS_MANIFEST_KEY).

    python -m card_agent.approve_corpus --approved-by "reviewer" --operational-note POL-OPS-012
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Mapping, Sequence

from card_agent.config import (
    DEFAULT_TENANT, IST, MANIFEST_PATH, GovernedManifest, ManifestError, canonical_text,
    governed_files, read_env_file, sha256_text, sign_payload,
)
from card_agent.ingest import CorpusLoader, scan_text

OPERATIONAL_NOTE_REASON = "Operational note marked 'Not policy'; never indexed or cited"


def _previous(root: Path, key: str) -> GovernedManifest | None:
    """Reuse reviewed classifications only from a manifest whose signature verifies."""
    try:
        return GovernedManifest.load(root, key)
    except (ManifestError, FileNotFoundError, KeyError, ValueError):
        return None


def approve(root: Path, key: str, approved_by: str, now: datetime,
            operational_notes: Sequence[str] = (), quarantine: Mapping[str, str] | None = None,
            restore: Sequence[str] = (), tenant_id: str = DEFAULT_TENANT) -> dict:
    """Build, sign and write the manifest. Returns the written payload."""
    quarantine = dict(quarantine or {})
    previous = _previous(root, key)
    docs: dict[str, dict] = {}
    for path in sorted((root / "data" / "policy_corpus").glob("*.md")):
        raw = CorpusLoader.parse(path.name, path.read_bytes())
        old = previous.docs.get(raw.doc_id) if previous else None
        entry = {"file": path.name, "sha256": raw.sha256,
                 "doc_type": old.doc_type if old else "policy",
                 "status": old.status if old else "active",
                 "quarantine_reason": old.quarantine_reason if old else None}
        if raw.doc_id in operational_notes:
            entry.update(doc_type="operational_note", status="quarantined", quarantine_reason=OPERATIONAL_NOTE_REASON)
        if raw.doc_id in quarantine:
            entry.update(status="quarantined", quarantine_reason=quarantine[raw.doc_id])
        if raw.doc_id in restore and entry["doc_type"] == "policy":
            entry.update(status="active", quarantine_reason=None)
        docs[raw.doc_id] = entry
    files = {rel: sha256_text(canonical_text((root / rel).read_bytes())) for rel in governed_files(root)}
    payload = {
        "manifest_version": 1, "tenant_id": tenant_id, "approved_by": approved_by,
        "approved_at": now.isoformat(timespec="seconds"), "docs": docs, "files": files,
    }
    payload["signature"] = sign_payload(payload, key)
    (root / MANIFEST_PATH).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def scan_warnings(root: Path, payload: Mapping) -> list[str]:
    """Advisory only: active docs that the PolicyGate would quarantine at build time."""
    out = []
    for doc_id, entry in payload["docs"].items():
        if entry["status"] != "active":
            continue
        text = canonical_text((root / "data" / "policy_corpus" / entry["file"]).read_bytes())
        result = scan_text(text)
        if result.flags:
            out.append(f"{doc_id}: {', '.join(result.flags)}")
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Recompute hashes and sign the governed manifest.")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--approved-by", required=True)
    parser.add_argument("--operational-note", action="append", default=[], metavar="DOC_ID")
    parser.add_argument("--quarantine", action="append", default=[], metavar="DOC_ID=REASON")
    parser.add_argument("--restore", action="append", default=[], metavar="DOC_ID")
    args = parser.parse_args(argv)
    env = {**read_env_file(args.root / ".env"), **os.environ}
    key = env.get("CORPUS_MANIFEST_KEY")
    if not key:
        print("CORPUS_MANIFEST_KEY is not set", file=sys.stderr)
        return 2
    quarantine = dict(item.split("=", 1) for item in args.quarantine)
    payload = approve(args.root, key, args.approved_by, datetime.now(IST), args.operational_note, quarantine, args.restore)
    print(f"signed {len(payload['docs'])} docs + {len(payload['files'])} files -> {MANIFEST_PATH.as_posix()}")
    for doc_id, entry in payload["docs"].items():
        print(f"  {doc_id}: {entry['doc_type']} / {entry['status']}")
    for warning in scan_warnings(args.root, payload):
        print(f"  WARNING scan: {warning} (will be quarantined at build)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
