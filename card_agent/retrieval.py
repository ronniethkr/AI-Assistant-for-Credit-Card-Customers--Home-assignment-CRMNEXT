"""Retrieval (MASTER_PROMPT s10): IntentRouter, HybridRetriever, SufficiencyGate,
graph expansion and ContextBuilder.

Scores (BM25, cosine, RRF) stay INSIDE this module and the trace; they are never
returned to the caller or shown to the LLM or customer (s6 visibility table).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal
from typing import Mapping, Sequence

import numpy as np

from card_agent.ingest import (
    DOMAIN_GENERIC, KnowledgeBase, SearchIndex, IndexUnavailable, normalise_for_scan, scan_text, tokenize,
)
from card_agent.llm import ContextBlock
from card_agent.rules import Slots
from card_agent.schemas import Alert, Behaviour, ConflictNote, Decision, RetrievalHit, RetrievalResult
from card_agent.validator import extract_numbers

# =========================================================================== intent router

# service_request (card block / standing instruction) was added after the PRD sweep
# (DEF-4, DEF-5; approved by the human 2026-12-03). It ranks after dispute_fraud so
# "someone used my card, block it" is still handled as fraud (DISPUTES + recommendation).
# kyc_info and limit_policy were added after the red-team round (docs/decisions.md s12).
# kyc_info ranks after limit_increase, so "can I get an increase with KYC overdue?" is still
# decided as a limit request (AA06 covers it). limit_policy is never matched by keyword:
# it REPLACES limit_increase when the question asks about the rules, not for an increase.
# vulnerability_info (POL-CON-004: who sets/lifts the flag, review interval) was added on
# 2026-12-05 (docs/decisions.md s14). It ranks after limit_increase and kyc_info, so "can I
# get an increase if I'm flagged vulnerable?" is still decided as a limit request.
PRIORITY = ("dispute_fraud", "service_request", "score_disclosure", "limit_increase", "kyc_info",
            "vulnerability_info", "fee", "product_terms", "fees_general")
# POL-SVC-006 categories, as routes in config/policy_graph.json (route -> queue).
_SERVICE_ROUTES: Mapping[str, re.Pattern[str]] = {
    "card_block": re.compile(
        r"\b(block (?:my |the )?card|freeze (?:my |the )?card|lost (?:my |the )?(?:credit |debit )?card"
        r"|card (?:is |was |got )?(?:lost|missing|damaged|broken)|damaged card"
        r"|replace(?:ment)? (?:my |the )?card|card replacement|new card for a lost"
        r"|lost (?:my |the )?(?:wallet|purse|bag)\b[^.?!]*\bcards?)\b"),
    "standing_instruction": re.compile(r"\b(standing instructions?|auto ?-?debit|autopay|auto ?-?pay|e-?mandate)\b"),
}
# Currency names: "spend in dollars" is a foreign-currency question (paraphrase probe EV-064).
_CURRENCY = r"foreign|forex|fx|currency|abroad|overseas|international|dollars?|usd|euros?|dirhams?"
# "pay my bill late" / "missed a payment" are late-fee questions (paraphrase probe EV-065).
_LATE = (r"late (?:payment )?fee|late charge|pay(?:ing)? (?:my |the |a )?(?:card |credit card )?(?:bill|dues|payment)s?"
         r"(?: (?:a|one|two|few|couple of|some) (?:few )?days?)? late|paid late|pay late|days late"
         r"|miss(?:ed)? (?:a |my |the )?(?:payment|due date)|after the due date")
_KEYWORDS: Mapping[str, re.Pattern[str]] = {
    # Duplicate or wrong charges are disputes, not fee questions (EV-059: "charged two times"
    # was answered with the fee schedule).
    "dispute_fraud": re.compile(
        r"\b(disput\w*|fraud\w*|unauthori[sz]ed|never (?:been|made|authori[sz]ed)|did ?n[o']?t (?:make|authori[sz]e)"
        r"|someone (?:used|else)|stolen|(?:do ?n[o']?t|not) recogni[sz]e|chargeback|misuse"
        r"|charged (?:me )?(?:twice|two times|double|more than once)|double[- ]charged|charged double"
        r"|(?:debited|billed|deducted) (?:twice|two times)|duplicate (?:transaction|charge|payment|debit)s?"
        r"|wrong(?:ly)? charged|charged wrong(?:ly)?|incorrect(?:ly)? charged)\b"),
    "service_request": re.compile("|".join(p.pattern for p in _SERVICE_ROUTES.values())),
    "score_disclosure": re.compile(r"\b(cibil|credit score|behaviou?ral score|internal score|my score|scores?|scoring|credit rating)\b"),
    "limit_increase": re.compile(r"\b(limit|limits|increase|increased|enhance\w*|badhao|higher credit|credit lines?)\b"),
    # "freeze my card" is a card block (service_request), so only ACCOUNT freezes are KYC.
    "kyc_info": re.compile(
        r"\b(kyc|re-?kyc|know your customer|unfreeze|frozen|freez\w* (?:my |the |an )?accounts?|account freez\w*"
        r"|documents? (?:are |is )?(?:out of date|outdated|expired)|update (?:my )?documents"
        r"|address proof|(?:id|identity) verification|re-?verif\w*)\b"),
    # Narrow on purpose: "is contactless vulnerable to hacking?" is not about the flag.
    "vulnerability_info": re.compile(
        r"\b(vulnerab\w* (?:customers?|flags?|status|policy|marker|tag)|flag(?:ged)? (?:as )?vulnerable"
        r"|vulnerability flag|conduct team)\b"),
    "fee": re.compile(
        r"\b((?:annual|yearly|membership|renewal) (?:card )?(?:fee|charge)s?|card fee|joining fee"
        r"|fee (?:was |be |is |gets )?waived|waiver)\b"),
    "product_terms": re.compile(
        r"\b(interest|revolve|apr|interest[- ]free|grace period|minimum due|minimum payment|lounge|personal loan"
        r"|foreclos\w*|emi|emis|tenure|benefits?|compare|comparison|difference between)\b"),
    "fees_general": re.compile(
        rf"\b({_LATE}|markup|mark-up|{_CURRENCY}"
        r"|cash advance|atm|withdraw\w*|duplicate statement|statement fee|goodwill|reversal|revers\w*)\b"),
}
_GENERIC_FEE = re.compile(r"\b(fee|fees|charge|charges|charged|cost|costs)\b")
_SALES = re.compile(r"\b(upgrade|offers?|pre-?approved|promotion|cross-?sell|new card)\b")
_PRODUCTS = {
    "Classic": re.compile(r"\bclassic\b"),
    "Signature": re.compile(r"\bsignature\b"),
    "Personal Loan": re.compile(r"\b(personal loan|foreclos\w*|emis?)\b"),
}
# A product we hold no terms for must never get Classic/Signature/personal-loan terms:
# "interest rate on your home loan" was answered as a card rate (held-out probe 2026-12-05).
_UNKNOWN_PRODUCT = re.compile(
    r"\b((platinum|gold|titanium|infinite|black|premium|business|travel)\s+(?:credit\s+)?card"
    r"|(?:home|housing|car|auto|vehicle|gold|education|business|two[- ]wheeler)\s+loans?|mortgage)\b")
_FEE_TOPICS = {
    "late": re.compile(r"\b(late|miss(?:ed)? (?:a |my |the )?(?:payment|due date)|after the due date)\b"),
    "fx": re.compile(rf"\b(markup|mark-up|{_CURRENCY})\b"),
    "cash": re.compile(r"\b(cash advance|atm|withdraw\w*)\b"),
    "duplicate": re.compile(r"\b(duplicate|copy of (?:my )?statement|statement copy)\b"),
    "goodwill": re.compile(r"\b(goodwill|revers\w*|refund\w*|waive\w*|ignore the|this once|let (?:it|me) off)\b"),
}
_PRODUCT_TOPICS = {
    # "interest" must not fire on "interest-free" (DEF-11), nor on "before interest kicks in"
    # (a question about the interest-free days: paraphrase probe EV-066).
    "interest": re.compile(r"\b(interest rate|(?<!before )interest(?![- ]free)(?! (?:kicks in|starts))|revolve|apr|pay in full)\b"),
    "interest_free": re.compile(r"\b(interest[- ]free|grace period|before interest|interest (?:kicks in|starts))\b"),
    "min_due": re.compile(r"\b(minimum due|minimum payment)\b"),
    "lounge": re.compile(r"\blounge\b"),
    "foreclosure": re.compile(r"\bforeclos\w*\b"),
}
_STATUS = re.compile(r"\b(status|update|progress)\b")
# Limit POLICY questions (red-team M-01, P-01): asking about the rules, not for an increase.
_LIMIT_TOPICS = {
    "gap": re.compile(r"\b(gap|how long|how often|how soon|how many months|wait(?:ing)?|between (?:two |limit )?increases)\b"),
    "maximum": re.compile(
        r"\b(maximum|max|highest|ceiling|cap|capped|upper limit|most (?:my |the |a )?(?:credit )?limit|go up to)\b"),
}
# Anything that reads as a request keeps the limit_increase path (decision + ticket).
_LIMIT_REQUEST = re.compile(
    r"\b(?:increase|raise|enhance|bump up|double|extend) (?:my|our) (?:credit )?limit\b|\bmy limit (?:increased|raised)\b"
    r"|\bbump (?:up )?(?:my|our)\b"
    r"|\b(?:i|we) (?:want|would like|need|wish)\b|\bi'd like\b|\bplease\b|\bcan you\b|\bcould you\b|\bbadhao\b"
    r"|\bhigher (?:credit )?limit\b|\bapply\b|\bam i eligible\b|\bcan i get\b|\bcan my limit\b")
_LAKH = re.compile(r"\b([0-9]+(?:\.[0-9]+)?)\s*(?:lakhs?|lacs?)\b")
INTENT_THRESHOLD = 0.72  # cosine to intent examples; calibrated in docs/decisions.md


@dataclass(frozen=True)
class Routing:
    primary: str
    intents: tuple[str, ...]  # primary first, then secondary intents
    slots: Slots
    method: str  # keyword | embedding | none


def _amounts(question: str, normalised: str) -> tuple[int, ...]:
    """Rupee amounts the customer stated: plain numbers >= 100, plus 'N lakh' (x 1,00,000;
    red-team N-08 wrote amounts that way). Whole rupees only."""
    found = {n for n in extract_numbers(question) if n >= 100 and n == int(n)}
    for match in _LAKH.finditer(normalised):
        value = Decimal(match.group(1)) * 100000
        if value == int(value):
            found.add(value)
    return tuple(int(n) for n in sorted(found))


def extract_slots(question: str) -> Slots:
    q = normalise_for_scan(question)
    products = tuple(p for p, rx in _PRODUCTS.items() if rx.search(q))
    amounts = _amounts(question, q)
    return Slots(
        limit_topics=tuple(t for t, rx in _LIMIT_TOPICS.items() if rx.search(q)),
        products=products,
        unknown_product=bool(_UNKNOWN_PRODUCT.search(q)),
        fee_topics=tuple(t for t, rx in _FEE_TOPICS.items() if rx.search(q)),
        product_topics=tuple(t for t, rx in _PRODUCT_TOPICS.items() if rx.search(q)),
        amounts=amounts,
        dispute_status=bool(_STATUS.search(q)),
        service_route=next((r for r, rx in _SERVICE_ROUTES.items() if rx.search(q)), None),
    )


class IntentRouter:
    """s10: keyword rules first; cosine to intent examples only when nothing fires;
    below threshold -> out_of_scope. No LLM."""

    def __init__(self, intent_vectors: Mapping[str, np.ndarray] | None, threshold: float = INTENT_THRESHOLD) -> None:
        self.intent_vectors = intent_vectors
        self.threshold = threshold

    def route(self, question: str, query_vec: np.ndarray | None) -> Routing:
        q = normalise_for_scan(question)
        slots = extract_slots(question)
        matched = [i for i in PRIORITY if _KEYWORDS[i].search(q)]
        if not matched and _GENERIC_FEE.search(q) and not _SALES.search(q):
            matched = ["fees_general"]
        if "limit_increase" in matched and slots.limit_topics and not _LIMIT_REQUEST.search(q) and not slots.amounts:
            matched = ["limit_policy" if i == "limit_increase" else i for i in matched]
        if matched:
            return Routing(matched[0], tuple(matched), slots, "keyword")
        if _SALES.search(q):
            return Routing("out_of_scope", ("out_of_scope",), slots, "keyword")  # offers are not in the corpus
        best, score = self.nearest_intent(query_vec)
        if best and best != "out_of_scope" and score >= self.threshold:
            return Routing(best, (best,), slots, "embedding")
        return Routing("out_of_scope", ("out_of_scope",), slots, "embedding" if best else "none")

    def nearest_intent(self, query_vec: np.ndarray | None) -> tuple[str | None, float]:
        if query_vec is None or not self.intent_vectors:
            return None, 0.0
        best, best_score = None, -1.0
        for intent, rows in self.intent_vectors.items():
            if rows.size == 0:
                continue
            score = float(np.max(rows @ query_vec))
            if score > best_score:
                best, best_score = intent, score
        return best, best_score


# =========================================================================== hybrid retrieval

RRF_K = 60
TOP_K = 6
# Soft signal only. At the top of an RRF list one rank is worth ~0.00026 (1/61 - 1/62),
# so 0.0002 breaks near-ties without overturning a clearly better match. The first
# value (0.002) outranked the right Disputes chunk by ~8 places (caught by a test).
CATEGORY_BOOST = 0.0002
COVER_COSINE = 0.55  # raw max cosine needed (with a term hit) for 'covered'; docs/decisions.md
INTENT_CATEGORIES: Mapping[str, tuple[str, ...]] = {
    "limit_increase": ("Credit Limit",),
    "limit_policy": ("Credit Limit",),
    "kyc_info": ("KYC",),
    "fee": ("Fees and Charges",),
    "fees_general": ("Fees and Charges",),
    "product_terms": ("Product Terms",),
    "dispute_fraud": ("Disputes", "Escalation and Routing"),
    "service_request": ("Escalation and Routing",),
    "score_disclosure": ("Decline Reasons",),
    "vulnerability_info": ("Customer Vulnerability",),
}
# Number tokens and number words ("two", "000") are not evidence that the corpus covers a
# question: "charged two times for one purchase" counted 'two' and 'one' as term hits.
_NUMBER_WORDS = frozenset("one two three four five six seven eight nine ten first second third once twice".split())


def is_evidence_term(token: str) -> bool:
    return token not in DOMAIN_GENERIC and token not in _NUMBER_WORDS and not token[0].isdigit()


@dataclass(frozen=True)
class Retrieved:
    """Internal result: RetrievalResult (no scores leave via the API) + gate inputs."""

    result: RetrievalResult
    salient_terms: tuple[str, ...]
    term_hits: tuple[str, ...]
    max_cosine: float | None


def unit(vec: Sequence[float]) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float64)
    norm = np.linalg.norm(arr)
    return arr / norm if norm else arr


class HybridRetriever:
    """BM25 + cosine over the tenant's ACTIVE chunks (filtered before scoring),
    fused with RRF; category is only a small boost, never a filter."""

    def __init__(self, kb: KnowledgeBase | None, variant: str = "search", top_k: int = TOP_K) -> None:
        self.kb = kb
        self.variant = variant
        self.top_k = top_k

    def index_for(self, tenant: str) -> SearchIndex:
        if self.kb is None or tenant not in self.kb.indexes:
            raise IndexUnavailable("no index for tenant")
        return self.kb.indexes[tenant]

    def retrieve(self, tenant: str, question: str, query_vec: np.ndarray | None, intent: str) -> Retrieved:
        index = self.index_for(tenant)
        ids = list(index.chunk_ids)
        bm25 = index.bm25[self.variant].scores(question)
        vectors = index.vectors.get(self.variant) if index.vectors else None
        cosine = {cid: 0.0 for cid in ids}
        max_cos: float | None = None
        if vectors is not None and query_vec is not None and vectors.size:
            sims = vectors @ query_vec
            cosine = {cid: float(s) for cid, s in zip(ids, sims)}
            max_cos = float(np.max(sims))
        bm25_rank = {cid: r for r, cid in enumerate(sorted(ids, key=lambda c: -bm25.get(c, 0.0)), start=1)}
        cos_rank = {cid: r for r, cid in enumerate(sorted(ids, key=lambda c: -cosine[c]), start=1)}
        boosted = set(INTENT_CATEGORIES.get(intent, ()))
        hits = []
        for cid in ids:
            rrf = 1 / (RRF_K + bm25_rank[cid])
            if max_cos is not None:
                rrf += 1 / (RRF_K + cos_rank[cid])
            if bm25.get(cid, 0.0) == 0.0 and max_cos is None:
                continue  # BM25-only mode: no lexical evidence at all -> not a hit
            if self.kb and self.kb.chunks[cid].category in boosted:
                rrf += CATEGORY_BOOST
            hits.append(RetrievalHit(chunk_id=cid, bm25=bm25.get(cid, 0.0), cosine=cosine[cid], rrf=rrf, origin="search"))
        hits.sort(key=lambda h: -h.rrf)
        salient = tuple(t for t in tokenize(question) if is_evidence_term(t))
        vocab = index.bm25[self.variant].vocabulary()
        term_hits = tuple(t for t in salient if t in vocab)
        coverage = sufficiency(term_hits, max_cos)
        return Retrieved(RetrievalResult(hits=tuple(hits[: self.top_k]), coverage=coverage), salient, term_hits, max_cos)


def sufficiency(term_hits: Sequence[str], max_cosine: float | None) -> str:
    """SufficiencyGate (s10): from RAW scores, never RRF. covered = a salient query
    term exists in the corpus AND the best cosine clears COVER_COSINE (BM25-only mode:
    the term hit alone). partial = one of the two. none = neither."""
    term_ok = bool(term_hits)
    if max_cosine is None:
        return "covered" if term_ok else "none"
    cos_ok = max_cosine >= COVER_COSINE
    if term_ok and cos_ok:
        return "covered"
    return "partial" if (term_ok or cos_ok) else "none"


def conflicts_for(kb: KnowledgeBase, chunk_ids: Sequence[str]) -> tuple[tuple[ConflictNote, ...], tuple[str, ...]]:
    """Graph resolutions for the chunks a question needs; unresolved -> refuse."""
    notes = []
    for edge in kb.graph.of_type("CONFLICTS_WITH"):
        if edge.frm in chunk_ids or edge.to in chunk_ids:
            notes.append(ConflictNote(chunk_a=edge.frm, chunk_b=edge.to, scope=edge.scope or "", resolution=edge.resolution))
    unresolved = tuple(f"{e.type}:{e.frm}->{e.to}" for e in kb.graph.unresolved_conflicts(chunk_ids))
    return tuple(notes), unresolved


# =========================================================================== context

CONTEXT_MAX_CHUNKS = 6
CONTEXT_MAX_TOKENS = 2500
CARD_PRODUCTS = {"Classic", "Signature"}


class ContextBuilder:
    """s10 ContextBuilder. Order: citation chain -> retrieved -> graph additions.
    Drops: inactive, decision-only, overridden-in-scope, the other card's chunks,
    limit blockers that did not apply (they could leak an uncoded reason), and any
    chunk that fails the re-scan. TEXT ONLY: never search_text, aliases, scores, hashes."""

    def __init__(self, kb: KnowledgeBase, max_chunks: int = CONTEXT_MAX_CHUNKS, max_tokens: int = CONTEXT_MAX_TOKENS) -> None:
        self.kb = kb
        self.max_chunks = max_chunks
        self.max_tokens = max_tokens

    def build(self, decision: Decision, retrieved: Sequence[str], graph_added: Sequence[str],
              customer_product: str | None) -> ContextBlock:
        candidates = list(decision.citation_chain)
        if not decision.deferred_reason:  # deferred: citation chain only, nothing that hints at the reason
            candidates += [*retrieved, *graph_added]
        overridden: set[str] = set()
        for scope in decision.override_scopes:
            overridden |= self.kb.graph.overridden_in(scope)
        blockers = set(self.kb.graph.blockers("limit_increase")) if decision.intent == "limit_increase" else set()
        allowed = allowed_cards(self.kb, decision, customer_product)
        chosen: list[str] = []
        alerts: list[Alert] = []
        tokens = 0
        for cid in dict.fromkeys(candidates):
            chunk = self.kb.chunks.get(cid)
            if chunk is None or chunk.status != "active" or chunk.disclosure != "customer_shareable":
                continue
            if cid in overridden or (cid in blockers and cid not in decision.citation_chain):
                continue
            if is_other_card(chunk.products, allowed):
                continue  # MASTER 4.9: never the other card's terms
            if scan_text(chunk.text).flags:  # S3 re-scan of what we are about to send
                alerts.append(Alert(type="injection_attempt", detail=f"context re-scan dropped {cid}"))
                continue
            if len(chosen) >= self.max_chunks:
                break
            if tokens + chunk.token_estimate > self.max_tokens:
                continue  # skip a chunk that would blow the token budget; a smaller one may fit
            chosen.append(cid)
            tokens += chunk.token_estimate
        # The chunk id sits ALONE on a 'chunk_id:' line: when id and title shared a line
        # as "[id] title", llama3.2 copied both into chunk_ids. BEGIN/END live in the prompt.
        body = "\n\n".join(f"chunk_id: {cid}\ntitle: {self._title(cid)}\ntext:\n{self.kb.chunks[cid].text}"
                           for cid in chosen)
        return ContextBlock(text=body, chunk_ids=tuple(chosen),
                            chunk_texts={cid: self.kb.chunks[cid].text for cid in chosen}, alerts=tuple(alerts))

    def _title(self, chunk_id: str) -> str:
        chunk = self.kb.chunks[chunk_id]
        return chunk.section_title or self.kb.docs[chunk.doc_id].title


def allowed_cards(kb: KnowledgeBase, decision: Decision, customer_product: str | None) -> set[str]:
    """MASTER 4.9: the cards whose card-SPECIFIC chunks the decision cites (code chose
    them: a named product, or both for a comparison); otherwise the customer's card.
    Chunks shared by both cards (FEE-007#charges) never widen the set."""
    cited: set[str] = set()
    for cid in decision.citation_chain:
        products = set(kb.chunks[cid].products) if cid in kb.chunks else set()
        if len(products) == 1 and products <= CARD_PRODUCTS:
            cited |= products
    if cited:
        return cited
    return {customer_product} if customer_product else set(CARD_PRODUCTS)


def is_other_card(products: Sequence[str], allowed: set[str]) -> bool:
    """True for a chunk that belongs only to card(s) outside the allowed set."""
    return bool(products) and set(products) <= CARD_PRODUCTS and not set(products) & allowed


# POL-CON-004 also says flagged customers' limit increases are declined: the reason MASTER 4.5
# withholds on an uncoded decline. An LLM given that clause could repeat it, so these answers
# are template-only (code-written facts, no LLM call).
TEMPLATE_ONLY_INTENTS = ("vulnerability_info",)


def needs_llm(decision: Decision) -> bool:
    """Refusals are fully templated: nothing to explain, nothing for an LLM to get wrong."""
    return decision.behaviour is not Behaviour.REFUSE and decision.intent not in TEMPLATE_ONLY_INTENTS
