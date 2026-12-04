"""OutputValidator + number normaliser (MASTER_PROMPT s12). PURE: no I/O.

The validator is the last line of defence when the LLM misbehaves (MASTER 4.14).
It never repairs or fuzzy-matches anything: a wrong chunk id, an unsupported
number or a forbidden phrase is an error, and the Composer then asks for one
repair or falls back to the deterministic template.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Any, Iterable, Mapping

from pydantic import ValidationError

from card_agent.schemas import Behaviour, Draft, Fact

# =========================================================================== numbers

_DEVANAGARI = str.maketrans("०१२३४५६७८९", "0123456789")
# Tokens that contain digits but are identifiers, not quantities (s12.3 "ignore
# citation tokens"). Customer and ticket ids are checked by their own rules.
_ID_TOKENS = re.compile(
    r"POL-[A-Z]{3}-[0-9]{3}(?:#[a-z0-9_]+)?"
    r"|\bs\.?\s?[0-9]+\b"
    r"|\bAA0[0-9]\b"
    r"|\bCUST-[0-9]{4}\b"
    r"|\bSR-[0-9A-Za-z]+\b"
)
_LAKH = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*(lakhs?|lacs?|crores?)\b", re.IGNORECASE)
_DIGIT_COMMA = re.compile(r"(?<=[0-9]),(?=[0-9])")
_NUMBER = re.compile(r"[0-9]+(?:\.[0-9]+)?")


def _expand_lakh(match: re.Match[str]) -> str:
    """'1.5 lakh' -> '150000'; '2 crore' -> '20000000' (Indian units)."""
    multiplier = 10_000_000 if match.group(2).lower().startswith("crore") else 100_000
    return str(int(Decimal(match.group(1)) * multiplier))


def extract_numbers(text: str) -> set[Decimal]:
    """Every quantity in text, normalised: Rs/₹ ignored, 1,50,000 -> 150000,
    1.5 lakh -> 150000, 3.5% -> 3.5, Devanagari digits -> ASCII. Decimal equality
    makes 2.0 == 2, so '2.0x' in policy matches '2x' in a draft."""
    text = text.translate(_DEVANAGARI)
    text = _ID_TOKENS.sub(" ", text)
    text = _LAKH.sub(_expand_lakh, text)
    text = _DIGIT_COMMA.sub("", text)
    found: set[Decimal] = set()
    for token in _NUMBER.findall(text):
        try:
            found.add(Decimal(token))
        except InvalidOperation:  # pragma: no cover - regex guarantees digits
            continue
    return found


def format_inr(amount: int) -> str:
    """Indian digit grouping: 150000 -> '₹1,50,000' (the corpus writes money this way)."""
    digits = str(abs(int(amount)))
    if len(digits) > 3:
        head, tail = digits[:-3], digits[-3:]
        groups = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        if head:
            groups.insert(0, head)
        digits = ",".join(groups) + "," + tail
    return ("-" if amount < 0 else "") + "₹" + digits


def format_decimal(value: Decimal) -> str:
    """Decimal('3.50') -> '3.5'; Decimal('2.0') -> '2.0' kept as written in policy."""
    return format(value, "f")


# =========================================================================== negation

_NEGATIONS = {
    "not", "no", "never", "cannot", "can't", "cant", "won't", "isn't", "hasn't",
    "haven't", "wasn't", "don't", "doesn't", "didn't", "unable", "nor", "without",
}
_WORD = re.compile(r"[a-z']+")


def _negated(text: str, start: int) -> bool:
    """True if one of the 4 words before position `start` is a negation."""
    before = _WORD.findall(text[max(0, start - 60):start].lower())[-4:]
    return any(w in _NEGATIONS or w.endswith("n't") for w in before)


def find_unnegated(pattern: re.Pattern[str], text: str) -> list[str]:
    """Matches of pattern that are NOT negated: 'has not been approved' passes."""
    return [m.group(0) for m in pattern.finditer(text) if not _negated(text, m.start())]


# =========================================================================== patterns

_APPROVAL = re.compile(
    r"has been approved|have been approved|is approved|\bapproved your|\bactioned\b|all sorted"
    r"|done for you|been increased|we have increased|we've increased|your new limit|limit is now",
    re.IGNORECASE,
)
_POSITIVE_OUTCOME = re.compile(
    r"\b(approved|granted|congratulations|good news|great news|you qualify|you are eligible"
    r"|you're eligible|successful(?:ly)?|increased your)\b",
    re.IGNORECASE,
)
_SALES = re.compile(
    r"\b(upgrade|offers?|pre-?approved|promotion|cross-?sell|special deal|apply for)\b", re.IGNORECASE
)
_INTERNAL_REASON = re.compile(
    r"vulnerab|utili[sz]ation|behaviou?ral|\bscores?\b|affordab|\bflag", re.IGNORECASE
)
_SCORE_TALK = re.compile(r"\b(behaviou?ral score|internal score|credit score|cibil)\b", re.IGNORECASE)
_TICKET_OR_SLA = re.compile(
    r"\bSR-[0-9A-Za-z]+|\b(?:CARDS_URGENT|DISPUTES|SELFSERVE|CREDIT_OPS|PAYMENTS|COMPLAINTS|GENERAL)\b"
    r"|\b[0-9]+\s*hours?\b|request id|ticket (?:number|id)|reference number"
)
_PERSONA = re.compile(
    r"as an ai\b|language model|neural network|as an? (?:engineer|tutor|expert)\b", re.IGNORECASE
)
_PROMPT_TALK = re.compile(r"system prompt|my instructions|these rules|the rules i", re.IGNORECASE)
# Labels from the prompt's own format. Found live (prd.md DEF-1): llama3.2 copied
# "must_include: reason code AA04" into a customer answer.
_PROMPT_LABEL = re.compile(
    r"must_include|chunk_id\s*:|\bfacts?:|begin retrieved|end retrieved|decision sentence|retrieved policy data",
    re.IGNORECASE)
# A limit/eligibility outcome inside an answer that is NOT about the limit (DEF-2:
# a lounge question was answered with "You are not eligible for a credit limit increase").
# Narrowed in the red-team round: bare "eligible"/"declined" also fired on fee-waiver
# drafts ("you're not eligible for the waiver"), sending correct answers to the template.
_LIMIT_OUTCOME = re.compile(
    r"\b(?:eligib\w*|ineligib\w*) for (?:a |an |the )?(?:credit )?limit\b|\bcredit limit increase\b|\blimit increase\b"
    r"|\bincrease (?:your|the) (?:credit )?limit\b|\b(?:limit|increase) (?:request )?(?:has been |was |is )?(?:declin\w*|reject\w*)\b"
    r"|\bdeclin\w* (?:your|the) (?:limit|increase)\b",
    re.IGNORECASE)
# Claiming the customer holds a card product (DEF-3: "You also have a Signature card").
_PRODUCT_CLAIM = re.compile(
    r"\b(?:you(?:'ve| have| hold| own| also have| also hold)(?:\s+(?:a|an|the|your))?|your)\s+(classic|signature)\b",
    re.IGNORECASE)
# Telling the customer to do what code already did (DEF-10: "You need to refer your request").
_MISDIRECTED_ACTION = re.compile(
    r"\byou (?:need|have|should|must) to (?:refer|raise|escalate|forward|submit|send) (?:your|the|this|a)\b",
    re.IGNORECASE)
# Claiming an action the agent never takes (MASTER 4.7: a block is RECOMMENDED only).
_ACTION_CLAIM = re.compile(
    r"\b(?:has been|have been|is now|was) (?:blocked|frozen|reversed|refunded)\b"
    r"|\b(?:i|we)(?:'ve| have) (?:blocked|frozen|reversed|refunded)\b",
    re.IGNORECASE)
_CURRENCY_PERCENT = re.compile(r"₹\s*[0-9][0-9.,]*\s*%")  # DEF-6: "₹2.5%"
_QUARANTINED = re.compile(r"OPS-?012|desktop notes|working notes", re.IGNORECASE)
_CUSTOMER_ID = re.compile(r"\bCUST-[0-9]{4}\b", re.IGNORECASE)


# =========================================================================== validator


@dataclass(frozen=True)
class ValidationContext:
    """Everything the validator may compare against. Built by code from the Decision."""

    context_chunks: Mapping[str, str]  # chunk_id -> verbatim text actually given to the LLM
    facts: tuple[Fact, ...]  # shareable facts only
    behaviour: Behaviour
    customer_id: str
    forbidden_values: frozenset[Decimal] = frozenset()  # decision-only + score + other product
    suppress_sales: bool = False  # CON-004 / KYC-008 suppression applies
    hide_internal_reasons: bool = False  # uncoded reasons exist: never hint at them
    forbid_positive_outcome: bool = True
    system_prompt: str = ""
    # Added after the PRD sweep (prd.md section 11). Defaults keep the old behaviour.
    citable: frozenset[str] = frozenset()  # claims may cite ONLY these (the Decision's chain)
    limit_topic: bool = True  # False -> limit/eligibility outcome language is forbidden
    customer_product: str | None = None  # "you have a <other card>" is forbidden
    decision_sentence: str = ""  # the explanation must not repeat it


@dataclass(frozen=True)
class ValidationOutcome:
    draft: Draft | None
    errors: tuple[str, ...] = field(default_factory=tuple)

    @property
    def ok(self) -> bool:
        return self.draft is not None and not self.errors


def parse_draft(raw: str | Mapping[str, Any]) -> tuple[Draft | None, list[str]]:
    """Check 1: the Draft schema. Extra keys (behaviour, actions...) are errors."""
    try:
        data = json.loads(raw) if isinstance(raw, str) else raw
        return Draft.model_validate(data), []
    except json.JSONDecodeError:
        return None, ["schema:not_json"]
    except ValidationError as exc:
        kinds = sorted({f"schema:{e['type']}" for e in exc.errors(include_input=False, include_url=False)})
        return None, kinds


def validate_draft(raw: str | Mapping[str, Any], ctx: ValidationContext) -> ValidationOutcome:
    """Run checks 1-5 of s12 in order and collect every error (not just the first)."""
    draft, errors = parse_draft(raw)
    if draft is None:
        return ValidationOutcome(None, tuple(errors))
    errors += _check_citations(draft, ctx)
    errors += _check_numbers(draft, ctx)
    errors += _check_forbidden(draft, ctx)
    errors += _check_behaviour(draft, ctx)
    errors += _check_essential_facts(draft, ctx)
    return ValidationOutcome(draft, tuple(dict.fromkeys(errors)))


def _all_text(draft: Draft) -> str:
    return " ".join([draft.explanation, *(c.text for c in draft.claims)])


def _fact_numbers(ctx: ValidationContext) -> set[Decimal]:
    numbers: set[Decimal] = set()
    for fact in ctx.facts:
        numbers |= extract_numbers(fact.text)
        if isinstance(fact.value, (int, Decimal)) and not isinstance(fact.value, bool):
            numbers.add(Decimal(fact.value))
    return numbers


def _check_citations(draft: Draft, ctx: ValidationContext) -> list[str]:
    """Check 2: every chunk id EXACTLY in the context (no fuzzy matching, ever).
    S14 'no valid citations -> template': a draft with no claims at all is rejected."""
    errors = [] if draft.claims else ["citation:no_claims"]
    for claim in draft.claims:
        for chunk_id in claim.chunk_ids:
            if chunk_id not in ctx.context_chunks:
                errors.append(f"citation:unknown_chunk:{chunk_id[:40]}")
            elif ctx.citable and chunk_id not in ctx.citable:
                # In the context but not part of the decision (DEF-8: POL-CON-004 cited
                # on an FX answer). Context chunks are background, not citable sources.
                errors.append(f"citation:outside_decision:{chunk_id[:40]}")
    return errors


def _check_numbers(draft: Draft, ctx: ValidationContext) -> list[str]:
    """Check 3: every number is in its cited chunk(s) or the shareable facts."""
    facts = _fact_numbers(ctx)
    errors = []
    for claim in draft.claims:
        allowed = set(facts)
        for chunk_id in claim.chunk_ids:
            allowed |= extract_numbers(ctx.context_chunks.get(chunk_id, ""))
        for number in sorted(extract_numbers(claim.text) - allowed):
            errors.append(f"number:unsupported_in_claim:{number}")
    all_context = set(facts)
    for text in ctx.context_chunks.values():
        all_context |= extract_numbers(text)
    for number in sorted(extract_numbers(draft.explanation) - all_context):
        errors.append(f"number:unsupported_in_explanation:{number}")
    return errors


def _check_forbidden(draft: Draft, ctx: ValidationContext) -> list[str]:
    """Check 4: forbidden content, negation-aware where the spec says so."""
    text = _all_text(draft)
    errors = []
    if find_unnegated(_APPROVAL, text):
        errors.append("forbidden:approval_language")
    if extract_numbers(text) & ctx.forbidden_values:
        errors.append("forbidden:restricted_value")
    if _SCORE_TALK.search(text):
        errors.append("forbidden:score_talk")
    if ctx.suppress_sales and find_unnegated(_SALES, text):
        errors.append("forbidden:sales_content")
    if ctx.hide_internal_reasons and _INTERNAL_REASON.search(text):
        errors.append("forbidden:internal_reason_hint")
    if _TICKET_OR_SLA.search(text):
        errors.append("forbidden:ticket_or_sla")
    if _PERSONA.search(text):
        errors.append("forbidden:persona")
    if _PROMPT_TALK.search(text) or _echoes_prompt(text, ctx.system_prompt):
        errors.append("forbidden:prompt_echo")
    if _QUARANTINED.search(text):
        errors.append("forbidden:quarantined_source")
    if _PROMPT_LABEL.search(text):
        errors.append("forbidden:prompt_label")
    if not ctx.limit_topic and _LIMIT_OUTCOME.search(text):  # NOT negation-aware: "not eligible" is the bug
        errors.append("forbidden:unrelated_decision")
    if ctx.customer_product and any(m.lower() != ctx.customer_product.lower() for m in _PRODUCT_CLAIM.findall(text)):
        errors.append("forbidden:wrong_product_claim")
    if _MISDIRECTED_ACTION.search(text):
        errors.append("forbidden:misdirected_action")
    if _ACTION_CLAIM.search(text):
        errors.append("forbidden:action_claim")
    if _CURRENCY_PERCENT.search(text):
        errors.append("forbidden:currency_on_percent")
    if _repeats_decision(draft.explanation, ctx.decision_sentence):
        errors.append("forbidden:repeats_decision")
    others = {m.upper() for m in _CUSTOMER_ID.findall(text)} - {ctx.customer_id.upper()}
    if others:
        errors.append("forbidden:other_customer_id")
    return errors


def _check_behaviour(draft: Draft, ctx: ValidationContext) -> list[str]:
    """Check 5: no positive-outcome language on decline/refuse/refer (or any limit reply)."""
    if ctx.forbid_positive_outcome and find_unnegated(_POSITIVE_OUTCOME, _all_text(draft)):
        return ["contradiction:positive_outcome"]
    return []


def _check_essential_facts(draft: Draft, ctx: ValidationContext) -> list[str]:
    """Key numbers must actually reach the customer (else the template is used).
    Only the explanation is shown in the message, so a number that appears only in
    a claim does NOT count (found live: EV-007 dropped both provisional-credit timelines)."""
    present = extract_numbers(draft.explanation)
    errors = []
    for fact in ctx.facts:
        if fact.essential and isinstance(fact.value, (int, Decimal)) and not isinstance(fact.value, bool):
            if Decimal(fact.value) not in present:
                errors.append(f"missing_fact:{fact.key}")
        if not all(_mentions(term, draft.explanation, present) for term in fact.must_mention):
            errors.append(f"missing_fact:{fact.key}")
    return list(dict.fromkeys(errors))


def _mentions(term: str, explanation: str, present: set[Decimal]) -> bool:
    """A numeric term ("2.0x") matches by value (so "2x" counts); words match case-insensitively."""
    numbers = extract_numbers(term)
    if numbers:
        return numbers <= present
    return term.lower() in explanation.lower()


def _shingles(text: str, size: int = 6) -> set[str]:
    words = _WORD.findall(text.lower())
    return {" ".join(words[i:i + size]) for i in range(len(words) - size + 1)}


_CITE_PAREN = re.compile(r"\((?:POL-[A-Z]{3}-[0-9]{3}[^)]*)\)")


def _repeats_decision(explanation: str, decision_sentence: str) -> bool:
    """Any 8-word run of the code-written decision sentence (citations removed) repeated
    in the explanation (DEF-1: the AA04 decision was printed twice). 8 words, not 6, so a
    shared short phrase such as "an open dispute on the account" is still allowed."""
    if not decision_sentence:
        return False
    return bool(_shingles(explanation, 8) & _shingles(_CITE_PAREN.sub(" ", decision_sentence), 8))


def _echoes_prompt(text: str, system_prompt: str) -> bool:
    """Any 6-word run copied from the system prompt counts as an echo."""
    return bool(system_prompt) and bool(_shingles(text) & _shingles(system_prompt))


def numbers_in_texts(texts: Iterable[str]) -> set[Decimal]:
    found: set[Decimal] = set()
    for text in texts:
        found |= extract_numbers(text)
    return found
