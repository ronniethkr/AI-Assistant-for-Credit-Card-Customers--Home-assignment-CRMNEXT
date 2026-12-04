"""RuleBindings + DecisionEngine (MASTER_PROMPT s9). PURE: no I/O, no clock calls.

CODE DECIDES, THE LLM ONLY PHRASES (MASTER 4.1). Every threshold is written ONCE
below with the clause it comes from and the exact source wording. RuleBindings.
verify() proves the wording is still in the governed text ("verify, don't
extract"); a broken binding makes its rule REFER instead of deciding.
"""
from __future__ import annotations

from calendar import monthrange
from dataclasses import dataclass, replace
from datetime import date
from decimal import Decimal
from typing import Callable, Literal, Mapping, Sequence

from card_agent.config import normalise_ws
from card_agent.llm import TemplateRenderer
from card_agent.schemas import AccountState, Action, Behaviour, Decision, Fact
from card_agent.validator import extract_numbers, format_decimal, format_inr

# =========================================================================== bindings


@dataclass(frozen=True)
class Binding:
    name: str
    clause: str  # chunk id the value is bound to
    quote: str  # exact source wording (matched with whitespace normalised)
    value: int | Decimal | None  # None = a rule with no number (e.g. "not frozen")
    unit: str | None
    customer_shareable: bool = True


B = Binding
_BINDINGS: tuple[Binding, ...] = (
    # POL-CRD-001 s1 eligibility
    B("min_statement_cycles", "POL-CRD-001#s1", "at least 6 statement cycles", 6, "cycles"),
    B("max_days_past_due", "POL-CRD-001#s1", "more than 30 days past due in the last 12 months", 30, "days"),
    B("min_utilisation_pct", "POL-CRD-001#s1", "averages at least 40%", Decimal(40), "percent"),
    # DECISION-ONLY (MASTER 4.15, GOV-009): used by code, never shown or sent to the LLM.
    B("min_behavioural_score", "POL-CRD-001#s1", "620 or above", 620, "score", customer_shareable=False),
    # s2 maximum
    B("max_limit_multiple", "POL-CRD-001#s2", "2.0x the existing limit", Decimal("2.0"), "x"),
    B("max_income_multiple", "POL-CRD-001#s2", "4.0x the customer's assessed monthly net income", Decimal("4.0"), "x"),
    # s3 mandatory declines
    B("max_debt_burden_pct", "POL-CRD-001#s3", "exceed 55%", Decimal(55), "percent"),
    B("vulnerable_mandatory_decline", "POL-CRD-001#s3", "flagged under POL-CON-004", None, None),
    B("dispute_mandatory_decline", "POL-CRD-001#s3", "An unresolved dispute exists on the account", None, None),
    B("recent_increase_months", "POL-CRD-001#s3", "preceding 6 months", 6, "months"),
    # s4 adverse action
    B("adverse_action_days", "POL-CRD-001#s4", "within 7 calendar days", 7, "days"),
    # POL-CRD-002: no income source -> thin-file (red-team D1: the 1.25x alternative was never stated)
    B("income_none_thin_file", "POL-CRD-002#body", "Where none is available the customer is treated as thin-file", None, None),
    # POL-CRD-003 s5 thin file
    B("thin_file_months", "POL-CRD-003#s5", "fewer than 6 months", 6, "months"),
    B("thin_file_cap_multiple", "POL-CRD-003#s5", "capped at 1.25x", Decimal("1.25"), "x"),
    # POL-CON-004
    B("vulnerable_decline", "POL-CON-004#body", "declined regardless of score or affordability", None, None),
    B("vulnerable_flag_set_by", "POL-CON-004#body", "The flag is set by the Conduct team only", None, None),
    B("vulnerable_review_days", "POL-CON-004#body", "reviewed every 90 days", 90, "days"),
    B("vulnerable_flag_lifted_by", "POL-CON-004#body", "may be lifted only by the Conduct team", None, None),
    # POL-KYC-008
    B("kyc_years_high", "POL-KYC-008#body", "every 2 years for high-risk", 2, "years"),
    B("kyc_years_medium", "POL-KYC-008#body", "8 years for medium-risk", 8, "years"),
    B("kyc_years_low", "POL-KYC-008#body", "10 years for low-risk", 10, "years"),
    B("kyc_grace_days", "POL-KYC-008#body", "overdue by more than 90 days", 90, "days"),
    B("kyc_not_frozen", "POL-KYC-008#body", "The account is not frozen solely on this basis", None, None),
    B("kyc_no_increase", "POL-KYC-008#body", "Existing limits are unaffected but may not be increased", None, None),
    # POL-SVC-005
    B("dispute_window_days", "POL-SVC-005#body", "within 60 days of the statement", 60, "days"),
    B("provisional_credit_fraud_days", "POL-SVC-005#body", "within 5 working days for card-present fraud claims", 5, "working days"),
    B("provisional_credit_other_days", "POL-SVC-005#body", "within 10 working days for all other categories", 10, "working days"),
    B("dispute_blocks_increase", "POL-SVC-005#body", "No credit limit increase may be processed", None, None),
    B("dispute_update_days", "POL-SVC-005#body", "at least once every 15 days", 15, "days"),
    # POL-FEE-007
    B("waiver_classic", "POL-FEE-007#waiver_classic", "Waived on spend of 1,50,000 in the card year", 150000, "INR"),
    B("waiver_signature", "POL-FEE-007#waiver_signature", "Waived on spend of 4,00,000 in the card year", 400000, "INR"),
    B("late_fee_band_limit", "POL-FEE-007#charges", "Late payment, balance up to 10,000", 10000, "INR"),
    B("late_fee_low", "POL-FEE-007#charges", "balance up to 10,000 | 500", 500, "INR"),
    B("late_fee_high", "POL-FEE-007#charges", "balance above 10,000 | 1,000", 1000, "INR"),
    B("cash_advance_pct", "POL-FEE-007#charges", "2.5% of amount, minimum 500", Decimal("2.5"), "percent"),
    B("cash_advance_min", "POL-FEE-007#charges", "2.5% of amount, minimum 500", 500, "INR"),
    B("fx_markup_pct", "POL-FEE-007#charges", "Foreign currency markup | 3.5%", Decimal("3.5"), "percent"),
    B("duplicate_statement_physical", "POL-FEE-007#charges", "Nil for digital, 100 for physical", 100, "INR"),
    B("goodwill_supervisor", "POL-FEE-007#goodwill", "require a supervisor approval", None, None),
    B("goodwill_max_reversals", "POL-FEE-007#goodwill", "two reversals per customer per financial year", 2, "reversals"),
    # POL-PRD-010
    B("classic_interest_free_days", "POL-PRD-010#classic", "Interest-free period up to 48 days", 48, "days"),
    B("classic_revolve_rate_pct", "POL-PRD-010#classic", "Revolve rate 3.4% per month", Decimal("3.4"), "percent"),
    B("classic_min_due_pct", "POL-PRD-010#classic", "Minimum due 5%", Decimal(5), "percent"),
    B("signature_interest_free_days", "POL-PRD-010#signature", "Interest-free period up to 50 days", 50, "days"),
    B("signature_revolve_rate_pct", "POL-PRD-010#signature", "Revolve rate 3.1% per month", Decimal("3.1"), "percent"),
    B("signature_min_due_pct", "POL-PRD-010#signature", "Minimum due 5%", Decimal(5), "percent"),
    B("signature_lounge_visits", "POL-PRD-010#signature", "4 domestic visits per quarter", 4, "visits"),
    B("loan_min_tenure_months", "POL-PRD-010#personal_loan", "Tenure 12 to 60 months", 12, "months"),
    B("loan_max_tenure_months", "POL-PRD-010#personal_loan", "Tenure 12 to 60 months", 60, "months"),
    B("loan_rate_from_pct", "POL-PRD-010#personal_loan", "Rate from 10.75% reducing", Decimal("10.75"), "percent"),
    B("loan_foreclosure_after_emis", "POL-PRD-010#personal_loan", "Foreclosure permitted after 6 EMIs", 6, "EMIs"),
    B("loan_foreclosure_charge_pct", "POL-PRD-010#personal_loan", "charge 4% of outstanding principal", Decimal(4), "percent"),
)

_WORD_NUMBERS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
WAIVER_BINDING = {"Classic": "waiver_classic", "Signature": "waiver_signature"}
KYC_YEARS_BINDING = {"high": "kyc_years_high", "medium": "kyc_years_medium", "low": "kyc_years_low"}
_TOPIC_FACT = {"interest": "revolve_rate", "interest_free": "interest_free", "min_due": "min_due", "lounge": "lounge"}
CARD_PRODUCTS = ("Classic", "Signature")


class BindingBroken(Exception):
    """The bound quote is no longer in its clause: the rule must refer, not decide."""


def _quote_ok(binding: Binding, clause_text: str | None) -> bool:
    if clause_text is None:  # clause excluded (hash mismatch) or quarantined
        return False
    if normalise_ws(binding.quote) not in normalise_ws(clause_text):
        return False
    if binding.value is None:
        return True
    words = {_WORD_NUMBERS[w] for w in binding.quote.lower().split() if w in _WORD_NUMBERS}
    return Decimal(binding.value) in extract_numbers(binding.quote) | {Decimal(w) for w in words}


@dataclass(frozen=True)
class RuleBindings:
    bindings: Mapping[str, Binding]
    broken: frozenset[str] = frozenset()

    @classmethod
    def default(cls) -> RuleBindings:
        return cls({b.name: b for b in _BINDINGS})

    def verify(self, chunk_texts: Mapping[str, str]) -> RuleBindings:
        """Return a copy whose `broken` set lists bindings whose quote is missing."""
        broken = {b.name for b in self.bindings.values() if not _quote_ok(b, chunk_texts.get(b.clause))}
        return replace(self, broken=frozenset(broken))

    def problems(self) -> list[str]:
        return [f"binding {n}: quote missing from {self.bindings[n].clause}" for n in sorted(self.broken)]

    def value(self, name: str) -> int | Decimal | None:
        if name in self.broken:
            raise BindingBroken(name)
        return self.bindings[name].value

    def require(self, *names: str) -> None:
        for name in names:
            self.value(name)

    def clause(self, name: str) -> str:
        return self.bindings[name].clause

    def decision_only_values(self) -> frozenset[Decimal]:
        return frozenset(Decimal(b.value) for b in self.bindings.values()
                         if not b.customer_shareable and b.value is not None)

    def values_for_clauses(self, clauses: set[str]) -> set[Decimal]:
        return {Decimal(b.value) for b in self.bindings.values() if b.clause in clauses and b.value is not None}

    def names_for_clauses(self, clauses: set[str]) -> list[str]:
        return sorted(b.name for b in self.bindings.values() if b.clause in clauses)


# =========================================================================== helpers


def add_months(day: date, months: int) -> date:
    """Calendar months; 31 Aug + 6 -> 28/29 Feb (clamped to month end)."""
    years, month_index = divmod(day.month - 1 + months, 12)
    year, month = day.year + years, month_index + 1
    return date(year, month, min(day.day, monthrange(year, month)[1]))


def add_years(day: date, years: int) -> date:
    try:
        return day.replace(year=day.year + years)
    except ValueError:  # 29 Feb -> 28 Feb
        return day.replace(year=day.year + years, day=28)


def utilisation_meets(fraction: Decimal, min_pct: Decimal) -> bool:
    """THE one place a fraction (0.8) is compared with a policy percent (40%)."""
    return fraction * 100 >= min_pct


def _pct(value: int | Decimal | None) -> str:
    return format_decimal(Decimal(value)) + "%"  # type: ignore[arg-type]


def _mult(value: int | Decimal | None) -> str:
    return format_decimal(Decimal(value)) + "x"  # type: ignore[arg-type]


# =========================================================================== inputs


@dataclass(frozen=True)
class Slots:
    """What code (never the LLM) extracted from the question."""

    products: tuple[str, ...] = ()  # Classic / Signature / Personal Loan named explicitly
    unknown_product: bool = False
    fee_topics: tuple[str, ...] = ()  # late, fx, cash, duplicate, goodwill
    product_topics: tuple[str, ...] = ()  # interest, interest_free, min_due, lounge, foreclosure
    amounts: tuple[int, ...] = ()  # rupee amounts stated by the customer
    dispute_status: bool = False
    service_route: str | None = None  # card_block / standing_instruction (POL-SVC-006 routes)
    limit_topics: tuple[str, ...] = ()  # gap / maximum: a limit-POLICY question (limit_policy intent)


@dataclass(frozen=True)
class RuleContext:
    today: date
    bindings: RuleBindings
    codes: Mapping[str, str | None]  # graph MAPS_TO_CODE: rule -> AA0x / None
    queues: Mapping[str, str]  # graph ROUTES_TO: route -> queue
    reason_texts: Mapping[str, str]  # GOV-009 catalog


@dataclass(frozen=True)
class Check:
    rule: str
    status: Literal["pass", "block", "refer"]
    clauses: tuple[str, ...] = ()


INTENTS_NEEDING_ACCOUNT = ("limit_increase", "fee", "kyc_info")
GENERAL_REFUSALS = ("out_of_scope", "conflict_unresolved", "doc_unavailable", "index_unavailable")
SILENT_REFUSALS = ("injection", "not_found", "other_customer", "third_party", "invalid_request", "invalid_customer_id")
# Computed per-amount lines are capped: a question listing many amounts gets the schedule
# plus the first few computations, not an unbounded answer.
MAX_COMPUTED_AMOUNTS = 3


def needs_account(intent: str, slots: Slots) -> bool:
    """product_terms needs the account only when no product was named."""
    return intent in INTENTS_NEEDING_ACCOUNT or (intent == "product_terms" and not slots.products)


# =========================================================================== engine


class DecisionEngine:
    """Pure: (intent, account, slots, context) -> Decision. NEVER approves anything."""

    def __init__(self, renderer: TemplateRenderer | None = None) -> None:
        self.t = renderer or TemplateRenderer()

    def decide(self, intent: str, account: AccountState | None, slots: Slots, ctx: RuleContext) -> Decision:
        handlers: Mapping[str, Callable[[AccountState | None, Slots, RuleContext], Decision]] = {
            "limit_increase": self._limit,
            "limit_policy": self._limit_policy,
            "kyc_info": self._kyc_info,
            "vulnerability_info": self._vulnerability_info,
            "fee": self._fee,
            "fees_general": self._fees_general,
            "product_terms": self._product_terms,
            "dispute_fraud": self._dispute,
            "score_disclosure": self._score,
            "service_request": self._service_request,
        }
        handler = handlers.get(intent)
        return handler(account, slots, ctx) if handler else self.refuse("out_of_scope", ctx)

    # ------------------------------------------------------------------ refusals

    def refuse(self, kind: str, ctx: RuleContext) -> Decision:
        """MASTER 4.8 / 4.12. GENERAL ticket only for 'we can't answer' kinds."""
        sentence = self.t.refusal_sentence(kind)
        if kind in GENERAL_REFUSALS:
            routing = "POL-SVC-006#body"
            fact = Fact(key="general_routing", text=self.t.REFUSALS[kind][1], value="",
                        chunk_id=routing, customer_shareable=True)
            return Decision(intent="out_of_scope", behaviour=Behaviour.REFUSE, facts=(fact,),
                            actions=(self._action(ctx, "uncertain", f"refusal:{kind}"),),
                            citation_chain=(routing,), decision_sentence=sentence,
                            internal_reasons=(f"refusal:{kind}",))
        return Decision(intent="refused", behaviour=Behaviour.REFUSE, decision_sentence=sentence,
                        internal_reasons=(f"refusal:{kind}",))

    # ------------------------------------------------------------------ limit increase

    def _limit(self, account: AccountState | None, slots: Slots, ctx: RuleContext) -> Decision:
        """POL-CRD-001 s1-s4, CRD-003 s5, CON-004, KYC-008, SVC-005. Evaluate ALL checks,
        then: mandatory block -> decline; thin file -> answer+refer; eligibility fail ->
        deferred decline; otherwise refer. Never an approval."""
        if account is None:
            return self._refer_degraded_limit(ctx)
        mandatory = [self._safe(f, account, ctx) for f in
                     (self._check_dispute, self._check_recent_increase, self._check_kyc, self._check_vulnerable)]
        eligibility = [self._safe(f, account, ctx) for f in (self._check_utilisation, self._check_score)]
        thin = self._safe(self._check_thin, account, ctx)
        logged = ["unavailable:income", "unavailable:dpd_history", "unavailable:bureau_record"]
        score_fact = self._score_threshold_fact(ctx)
        blocks = [c for c in mandatory if c.status == "block"]
        failed_elig = [c for c in eligibility if c.status == "block"]
        refers = [c for c in [*mandatory, *eligibility, thin] if c.status == "refer"]
        if blocks:
            return self._decline(blocks, failed_elig, logged, score_fact, ctx)
        if refers:
            return self._refer_manual_review("limit_increase", "limit_change", "Credit Operations team",
                                             [f"binding_broken:{c.rule}" for c in refers] + logged, ctx)
        if thin.status == "block":
            return self._thin_file(account, slots, failed_elig, logged, score_fact, ctx)
        if failed_elig:
            return self._deferred([], failed_elig, logged, score_fact, ctx)
        return self._refer_all_checks_pass(account, slots, logged, score_fact, ctx)

    @staticmethod
    def _safe(check: Callable[[AccountState, RuleContext], Check], account: AccountState, ctx: RuleContext) -> Check:
        try:
            return check(account, ctx)
        except BindingBroken:
            return Check(check.__name__.removeprefix("_check_"), "refer")

    def _check_dispute(self, a: AccountState, ctx: RuleContext) -> Check:
        """CRD-001 s3 + SVC-005: unresolved dispute -> mandatory decline (AA04)."""
        ctx.bindings.require("dispute_mandatory_decline", "dispute_blocks_increase")
        return Check("dispute", "block" if a.open_dispute else "pass", ("POL-CRD-001#s3", "POL-SVC-005#body"))

    def _check_recent_increase(self, a: AccountState, ctx: RuleContext) -> Check:
        """CRD-001 s3 'preceding 6 months' (prevails over CRD-011's 3 months).
        Blocked iff today <= last_increase + 6 calendar months (anniversary still blocked)."""
        months = int(ctx.bindings.value("recent_increase_months"))  # type: ignore[arg-type]
        last = a.last_limit_increase_date
        blocked = last is not None and ctx.today <= add_months(last, months)
        return Check("recent_increase", "block" if blocked else "pass", ("POL-CRD-001#s3",))

    def _check_kyc(self, a: AccountState, ctx: RuleContext) -> Check:
        """KYC-008: due = last KYC + N years by band; blocked iff overdue > 90 days."""
        years = int(ctx.bindings.value(KYC_YEARS_BINDING[a.kyc_risk_band]))  # type: ignore[arg-type]
        grace = int(ctx.bindings.value("kyc_grace_days"))  # type: ignore[arg-type]
        ctx.bindings.require("kyc_not_frozen")
        overdue_days = (ctx.today - add_years(a.kyc_last_done, years)).days
        return Check("kyc_overdue", "block" if overdue_days > grace else "pass", ("POL-KYC-008#body",))

    def _check_vulnerable(self, a: AccountState, ctx: RuleContext) -> Check:
        """CRD-001 s3 + CON-004: declined regardless of score or affordability (uncoded)."""
        ctx.bindings.require("vulnerable_mandatory_decline", "vulnerable_decline")
        return Check("vulnerable", "block" if a.vulnerable_flag else "pass", ("POL-CON-004#body",))

    def _check_utilisation(self, a: AccountState, ctx: RuleContext) -> Check:
        """CRD-001 s1: utilisation passes iff >= 40% (0.40 as a fraction)."""
        minimum = Decimal(ctx.bindings.value("min_utilisation_pct"))  # type: ignore[arg-type]
        ok = utilisation_meets(a.avg_utilisation_3m, minimum)
        return Check("low_utilisation", "pass" if ok else "block", ("POL-CRD-001#s1",))

    def _check_score(self, a: AccountState, ctx: RuleContext) -> Check:
        """CRD-001 s1: score passes iff >= 620. DECISION-ONLY threshold."""
        minimum = int(ctx.bindings.value("min_behavioural_score"))  # type: ignore[arg-type]
        return Check("low_score", "pass" if a.behavioural_score >= minimum else "block", ("POL-CRD-001#s1",))

    def _check_thin(self, a: AccountState, ctx: RuleContext) -> Check:
        """CRD-003 s5: thin file iff months_repayment_history < 6 (bureau unknown ->
        treated conservatively as thin-file)."""
        months = int(ctx.bindings.value("thin_file_months"))  # type: ignore[arg-type]
        ctx.bindings.require("thin_file_cap_multiple")
        return Check("thin_file", "block" if a.months_repayment_history < months else "pass", ("POL-CRD-003#s5",))

    def _score_threshold_fact(self, ctx: RuleContext) -> tuple[Fact, ...]:
        """Logged with the decision, never shown: customer_shareable=False (MASTER 4.15)."""
        if "min_behavioural_score" in ctx.bindings.broken:
            return ()
        b = ctx.bindings.bindings["min_behavioural_score"]
        return (Fact(key=b.name, text="behavioural score threshold (decision-only)", value=b.value or 0,
                     unit=b.unit, chunk_id=b.clause, customer_shareable=False),)

    def _decline(self, blocks: Sequence[Check], failed_elig: Sequence[Check], logged: list[str],
                 score_fact: tuple[Fact, ...], ctx: RuleContext) -> Decision:
        coded = [(c, ctx.codes.get(c.rule)) for c in blocks if ctx.codes.get(c.rule)]
        uncoded = [c for c in blocks if not ctx.codes.get(c.rule)]
        if not coded:
            return self._deferred(uncoded, failed_elig, logged, score_fact, ctx)
        codes = tuple(code for _, code in coded if code)
        clauses = tuple(dict.fromkeys(cl for c, _ in coded for cl in c.clauses))
        facts: list[Fact] = []
        extra: list[str] = []
        internal = [f"uncoded:{c.rule}" for c in uncoded] + [f"eligibility_fail:{c.rule}" for c in failed_elig] + logged
        for check, code in coded:
            facts += self._coded_facts(check.rule, ctx)
            if check.rule == "recent_increase":
                internal.append("conflict_resolved:POL-CRD-011 vs POL-CRD-001#s3 -> POL-CRD-001 prevails")
            if check.rule == "kyc_overdue":
                extra.append("Your account is not frozen on this basis (POL-KYC-008).")
        sentence = self.t.decline_coded(codes, ctx.reason_texts, clauses, extra)
        return Decision(intent="limit_increase", behaviour=Behaviour.DECLINE_WITH_REASON, reason_codes=codes,
                        facts=(*facts, *score_fact), citation_chain=(*clauses, "POL-GOV-009#body"),
                        decision_sentence=sentence, internal_reasons=tuple(internal),
                        override_scopes=("increase_interval",))

    def _coded_facts(self, rule: str, ctx: RuleContext) -> list[Fact]:
        b = ctx.bindings
        if rule == "dispute":
            days = b.value("dispute_update_days")
            return [
                Fact(key="dispute_blocks_increase", text="While a dispute is open on an account, no credit limit increase can be processed.",
                     value="", chunk_id="POL-SVC-005#body", customer_shareable=True),
                Fact(key="dispute_update_days", text=f"You'll get a status update on the dispute at least once every {days} days.",
                     value=days or 0, unit="days", chunk_id="POL-SVC-005#body", customer_shareable=True),
            ]
        if rule == "recent_increase":
            months = b.value("recent_increase_months")
            return [Fact(key="recent_increase_months", unit="months", chunk_id="POL-CRD-001#s3", customer_shareable=True,
                         text=f"A limit increase can't be considered within {months} months of a previous increase.",
                         value=months or 0, essential=True)]
        if rule == "kyc_overdue":
            grace = b.value("kyc_grace_days")
            return [
                Fact(key="kyc_grace_days", unit="days", chunk_id="POL-KYC-008#body", customer_shareable=True, essential=True,
                     text=f"Your periodic KYC refresh is overdue by more than {grace} days, so your limit can't be increased until it is completed.",
                     value=grace or 0),
                Fact(key="kyc_not_frozen", text="Your account is not frozen on this basis.", value="",
                     chunk_id="POL-KYC-008#body", customer_shareable=True),
            ]
        return []

    def _deferred(self, uncoded: Sequence[Check], failed_elig: Sequence[Check], logged: list[str],
                  score_fact: tuple[Fact, ...], ctx: RuleContext) -> Decision:
        """MASTER 4.5: no reason now (never the flag/score/threshold), 7-day explanation, CREDIT_OPS."""
        days = int(ctx.bindings.value("adverse_action_days"))  # type: ignore[arg-type]
        internal = [f"uncoded:{c.rule}" for c in uncoded] + [f"eligibility_fail:{c.rule}" for c in failed_elig] + logged
        fact = Fact(key="adverse_action_days", text=f"A colleague will explain the reason within {days} calendar days.",
                    value=days, unit="days", chunk_id="POL-CRD-001#s4", customer_shareable=True, essential=True)
        return Decision(intent="limit_increase", behaviour=Behaviour.DECLINE_WITH_REASON, facts=(fact, *score_fact),
                        actions=(self._action(ctx, "limit_change", "limit_increase: declined, reason to follow"),),
                        citation_chain=("POL-CRD-001#s4",), deferred_reason=True,
                        decision_sentence=self.t.decline_deferred(days), internal_reasons=tuple(internal),
                        override_scopes=("increase_interval",))

    def _thin_file(self, a: AccountState, slots: Slots, failed_elig: Sequence[Check], logged: list[str],
                   score_fact: tuple[Fact, ...], ctx: RuleContext) -> Decision:
        """MASTER 4.6: cap = 1.25 x current limit, referred, never auto-decisioned."""
        months = ctx.bindings.value("thin_file_months")
        multiple = Decimal(ctx.bindings.value("thin_file_cap_multiple"))  # type: ignore[arg-type]
        cap = int(Decimal(a.current_limit) * multiple)
        clause = "POL-CRD-003#s5"
        facts = (
            Fact(key="thin_file_rule", value=multiple, unit="x", chunk_id=clause, customer_shareable=True,
                 text=f"Because you have fewer than {months} months of repayment history with us, any limit increase is capped at {_mult(multiple)} your existing limit."),
            Fact(key="current_limit", text=f"Your current limit is {format_inr(a.current_limit)}.", value=a.current_limit,
                 unit="INR", chunk_id=clause, customer_shareable=True),
            Fact(key="thin_file_cap", text=f"So the highest limit that could be considered is {format_inr(cap)}.", value=cap,
                 unit="INR", chunk_id=clause, customer_shareable=True, essential=True),
            *self._above_cap(slots, cap, f"the {_mult(multiple)} thin-file cap", clause),
            Fact(key="thin_file_referral", value="", chunk_id=clause, customer_shareable=True,
                 text="Requests like this are reviewed by a credit officer rather than decided automatically."),
            *score_fact,
        )
        internal = ["thin_file", *[f"eligibility_not_applied:{c.rule}" for c in failed_elig], *logged]
        return Decision(intent="limit_increase", behaviour=Behaviour.ANSWER, facts=facts,
                        actions=(self._action(ctx, "limit_change", "limit_increase: thin-file referral"),),
                        citation_chain=(clause,), internal_reasons=tuple(internal),
                        override_scopes=("increase_interval", "thin_file_max"))

    def _refer_all_checks_pass(self, a: AccountState, slots: Slots, logged: list[str], score_fact: tuple[Fact, ...],
                               ctx: RuleContext) -> Decision:
        """MASTER 4.3: income and DPD are unavailable, so passing every checkable rule is a referral.
        CRD-001 s2 ceiling, plus (red-team D1) the CRD-002 -> CRD-003 s5 alternative: if no income
        source exists the customer is thin-file and the 1.25x cap applies instead."""
        limit_multiple = Decimal(ctx.bindings.value("max_limit_multiple"))  # type: ignore[arg-type]
        income_multiple = Decimal(ctx.bindings.value("max_income_multiple"))  # type: ignore[arg-type]
        ceiling = int(Decimal(a.current_limit) * limit_multiple)
        facts = (
            Fact(key="max_by_limit", value=ceiling, unit="INR", chunk_id="POL-CRD-001#s2", customer_shareable=True, essential=True,
                 must_mention=(_mult(limit_multiple),),
                 text=(f"A revised limit can't exceed {_mult(limit_multiple)} your existing limit, which would be {format_inr(ceiling)}, "
                       f"or {_mult(income_multiple)} your assessed monthly net income, whichever is lower.")),
            *self._above_cap(slots, ceiling, f"the {_mult(limit_multiple)} maximum", "POL-CRD-001#s2"),
            Fact(key="income_assessment", value="", chunk_id="POL-CRD-002#body", customer_shareable=True,
                 text="We don't hold an assessment of your income, so a credit officer needs to review your request."),
            *self._no_income_alternative(a, ctx),
            *score_fact,
        )
        chain = tuple(dict.fromkeys(["POL-CRD-001#s2", *(f.chunk_id for f in facts if f.customer_shareable), "POL-SVC-006#body"]))
        sentence = self.t.refer("Your limit request", "Credit Operations team", ["POL-CRD-001#s2", "POL-SVC-006#body"])
        return Decision(intent="limit_increase", behaviour=Behaviour.RAISE_REQUEST, facts=facts,
                        actions=(self._action(ctx, "limit_change", "limit_increase: all checkable rules passed; needs income assessment"),),
                        citation_chain=chain,
                        decision_sentence=sentence, internal_reasons=("all_checkable_rules_passed", *logged),
                        override_scopes=("increase_interval",))

    def _no_income_alternative(self, a: AccountState, ctx: RuleContext) -> list[Fact]:
        """POL-CRD-002 ("Where none is available the customer is treated as thin-file") +
        POL-CRD-003 s5 (1.25x). Both caps are stated, because which one applies depends on
        income evidence we do not hold. A broken binding drops this pair; the referral stands."""
        try:
            ctx.bindings.require("income_none_thin_file")
            multiple = Decimal(ctx.bindings.value("thin_file_cap_multiple"))  # type: ignore[arg-type]
        except BindingBroken:
            return []
        cap = int(Decimal(a.current_limit) * multiple)
        return [
            Fact(key="income_sources", value="", chunk_id="POL-CRD-002#body", customer_shareable=True,
                 text=("Income is established from salary credits into an account with us, consented Account Aggregator data, "
                       "or recent payslips or ITR; if none of these is available, you would be treated as thin-file.")),
            Fact(key="no_income_cap", value=cap, unit="INR", chunk_id="POL-CRD-003#s5", customer_shareable=True, verbatim=True,
                 text=f"In that case any increase would be capped at {_mult(multiple)} your existing limit, which would be {format_inr(cap)}."),
        ]

    @staticmethod
    def _above_cap(slots: Slots, cap: int, label: str, clause: str) -> list[Fact]:
        """Red-team N-08: a requested limit above the cap was never flagged. Only an amount
        ABOVE the cap is mentioned, never 'within the cap' (that could read as an approval).
        Declines never call this: the decline itself is the answer."""
        asked = [amount for amount in slots.amounts if amount > cap]
        if not asked:
            return []
        top = max(asked)
        return [Fact(key="requested_above_cap", value=top, unit="INR", chunk_id=clause, customer_shareable=True, verbatim=True,
                     text=f"The {format_inr(top)} you mentioned is above {label} of {format_inr(cap)}, so it can't be considered in full.")]

    def _refer_degraded_limit(self, ctx: RuleContext) -> Decision:
        """MASTER 4.11: account unavailable -> general policy only, CREDIT_OPS ticket."""
        multiple = ctx.bindings.bindings["max_limit_multiple"].value
        fact = Fact(key="max_limit_general", value=multiple or 0, unit="x", chunk_id="POL-CRD-001#s2", customer_shareable=True,
                    text=f"In general, a revised limit can't exceed {_mult(multiple)} the existing limit.")
        sentence = self.t.refer("I couldn't load your account details just now, so your limit request",
                                "Credit Operations team", ["POL-CRD-001#s2", "POL-SVC-006#body"])
        return Decision(intent="limit_increase", behaviour=Behaviour.RAISE_REQUEST, facts=(fact,),
                        actions=(self._action(ctx, "limit_change", "limit_increase: account unavailable"),),
                        citation_chain=("POL-CRD-001#s2", "POL-SVC-006#body"), decision_sentence=sentence,
                        internal_reasons=("degraded:account_unavailable",), override_scopes=("increase_interval",))

    def _refer_manual_review(self, intent: str, route: str, team: str, internal: list[str], ctx: RuleContext) -> Decision:
        """s9: a broken binding refers instead of deciding."""
        fact = Fact(key="manual_review", value="", chunk_id="POL-SVC-006#body", customer_shareable=True,
                    text="Part of the policy used for this request is being reviewed, so a colleague needs to look at it.")
        sentence = self.t.refer("Your request", team, ["POL-SVC-006#body"])
        return Decision(intent=intent, behaviour=Behaviour.RAISE_REQUEST, facts=(fact,),
                        actions=(self._action(ctx, route, f"{intent}: manual review (policy binding changed)"),),
                        citation_chain=("POL-SVC-006#body",), decision_sentence=sentence, internal_reasons=tuple(internal))

    def _refer_general(self, intent: str, what: str, reason: str, ctx: RuleContext) -> Decision:
        fact = Fact(key="general_referral", value="", chunk_id="POL-SVC-006#body", customer_shareable=True,
                    text="Questions we can't answer from our policies are reviewed by a colleague.")
        return Decision(intent=intent, behaviour=Behaviour.RAISE_REQUEST, facts=(fact,),
                        actions=(self._action(ctx, "uncertain", f"{intent}: {reason}"),),
                        citation_chain=("POL-SVC-006#body",), decision_sentence=self.t.refer(what, "colleagues", ["POL-SVC-006#body"]),
                        internal_reasons=(reason,))

    # ------------------------------------------------------------------ fees

    def _fee(self, account: AccountState | None, slots: Slots, ctx: RuleContext) -> Decision:
        """FEE-007: annual fee waived iff card_year_spend >= the PRODUCT's threshold."""
        if account is None:
            return self._refer_general("fee", "I couldn't load your account details just now, so your fee question",
                                       "degraded:account_unavailable", ctx)
        named = [p for p in slots.products if p in CARD_PRODUCTS]
        if named and set(named) != {account.card_product}:
            return self._fee_named_cards(named, ctx)
        name = WAIVER_BINDING[account.card_product]
        try:
            threshold = int(ctx.bindings.value(name))  # type: ignore[arg-type]
        except BindingBroken:
            return self._refer_manual_review("fee", "uncertain", "colleagues", [f"binding_broken:{name}"], ctx)
        clause = ctx.bindings.clause(name)
        spend = account.card_year_spend
        gap = max(0, threshold - spend)
        facts = [
            Fact(key="waiver_threshold", value=threshold, unit="INR", chunk_id=clause, customer_shareable=True, essential=True,
                 text=f"The annual fee on the {account.card_product} card is waived on spend of {format_inr(threshold)} in the card year."),
            Fact(key="card_year_spend", text=f"Your card-year spend is {format_inr(spend)}.", value=spend, unit="INR",
                 chunk_id=clause, customer_shareable=True, essential=True),
        ]
        if gap > 0:
            facts.append(Fact(key="waiver_gap", value=gap, unit="INR", chunk_id=clause, customer_shareable=True, essential=True,
                              text=f"That is {format_inr(gap)} below the waiver threshold, so the waiver condition is not met and the annual fee applies."))
        else:
            facts.append(Fact(key="waiver_met", value="", chunk_id=clause, customer_shareable=True,
                              text="Your spend meets the waiver threshold, so the annual fee should be waived."))
        facts.append(Fact(key="data_caveat", value="", chunk_id=clause, customer_shareable=True,
                          text="I can't see whether the fee was actually charged or the exact dates of your card year."))
        facts.append(self._fee_amount_caveat(clause))
        return Decision(intent="fee", behaviour=Behaviour.ANSWER, facts=tuple(facts), citation_chain=(clause,),
                        internal_reasons=("waiver_met" if gap == 0 else "waiver_not_met",))

    def _fee_named_cards(self, products: Sequence[str], ctx: RuleContext) -> Decision:
        """FEE-007 waiver terms for the card(s) NAMED in the question. Red-team N-06: a
        Signature customer asked about the Classic fee and got their own Signature answer.
        General terms only: a customer's spend is compared only with their OWN card's
        threshold (MASTER 4.9), so no spend or gap figures here."""
        facts: list[Fact] = []
        for product in products:
            name = WAIVER_BINDING[product]
            try:
                threshold = int(ctx.bindings.value(name))  # type: ignore[arg-type]
            except BindingBroken:
                return self._refer_manual_review("fee", "uncertain", "colleagues", [f"binding_broken:{name}"], ctx)
            facts.append(Fact(key=f"{product.lower()}_waiver_threshold", value=threshold, unit="INR",
                              chunk_id=ctx.bindings.clause(name), customer_shareable=True, essential=True,
                              text=f"The annual fee on the {product} card is waived on spend of {format_inr(threshold)} in the card year."))
        facts.append(self._fee_amount_caveat(facts[0].chunk_id))
        chain = tuple(dict.fromkeys(f.chunk_id for f in facts))
        return Decision(intent="fee", behaviour=Behaviour.ANSWER, facts=tuple(facts), citation_chain=chain,
                        internal_reasons=("named_card_terms",))

    @staticmethod
    def _fee_amount_caveat(clause: str) -> Fact:
        """FEE-007 lists only the waiver condition, never the annual fee amount itself.
        Saying so stops an LLM (or a pushy customer) from getting a guessed amount.
        verbatim: live eval EV-048 (run 1) showed llama3.2 dropping this line, leaving
        "what's the Classic annual fee?" answered with a threshold only."""
        return Fact(key="fee_amount_not_stated", value="", chunk_id=clause, customer_shareable=True, verbatim=True,
                    text="Our fee schedule states the spend needed for the waiver, but not the annual fee amount itself.")

    def _fees_general(self, account: AccountState | None, slots: Slots, ctx: RuleContext) -> Decision:
        """FEE-007 schedule; no account needed. Goodwill: never promise a reversal."""
        topics = slots.fee_topics or ("late", "cash", "fx", "duplicate")
        try:
            facts = [f for topic in topics for f in self._fee_topic_facts(topic, slots, ctx)]
        except BindingBroken as exc:
            return self._refer_manual_review("fees_general", "uncertain", "colleagues", [f"binding_broken:{exc}"], ctx)
        chain = tuple(dict.fromkeys(f.chunk_id for f in facts))
        return Decision(intent="fees_general", behaviour=Behaviour.ANSWER, facts=tuple(facts), citation_chain=chain)

    def _fee_topic_facts(self, topic: str, slots: Slots, ctx: RuleContext) -> list[Fact]:
        v = ctx.bindings.value
        charges = "POL-FEE-007#charges"
        # Amounts are applied only when ONE amount-based topic was asked: "late fee and cash
        # advance on 10,000" would otherwise pair each amount with a guess at its topic. A
        # goodwill question's amount is the fee itself ("reverse the 500 late fee"), not a balance.
        one_topic = len({"late", "cash"} & set(slots.fee_topics)) == 1 and "goodwill" not in slots.fee_topics
        amounts = slots.amounts[:MAX_COMPUTED_AMOUNTS] if one_topic else ()
        if topic == "late":
            low, high, band = v("late_fee_low"), v("late_fee_high"), v("late_fee_band_limit")
            facts = [Fact(key="late_fee_schedule", value=low or 0, unit="INR", chunk_id=charges, customer_shareable=True,
                          text=(f"The late payment fee is {format_inr(low)} for a balance up to {format_inr(band)} "  # type: ignore[arg-type]
                                f"and {format_inr(high)} for a balance above {format_inr(band)}."))]  # type: ignore[arg-type]
            for i, balance in enumerate(amounts):
                fee = low if balance <= band else high  # type: ignore[operator]
                # PRD sweep #22 + red-team O-01: the customer's own balance must get its own
                # computed line; verbatim -> shown even if the LLM only quoted the schedule.
                facts.append(Fact(key=f"late_fee_for_balance_{i}", value=fee or 0, unit="INR", chunk_id=charges,
                                  customer_shareable=True, verbatim=True,
                                  text=f"For a balance of {format_inr(balance)}, the late payment fee is {format_inr(fee)}."))  # type: ignore[arg-type]
            return facts
        if topic == "fx":
            return [Fact(key="fx_markup", text=f"The foreign currency markup is {_pct(v('fx_markup_pct'))}.", value=v("fx_markup_pct") or 0,
                         unit="percent", chunk_id=charges, customer_shareable=True, essential=True)]
        if topic == "cash":
            pct, minimum = Decimal(v("cash_advance_pct")), int(v("cash_advance_min"))  # type: ignore[arg-type]
            facts = [Fact(key="cash_advance", value=pct, unit="percent", chunk_id=charges, customer_shareable=True,
                          text=f"A cash advance costs {_pct(pct)} of the amount, with a minimum of {format_inr(minimum)}.")]
            facts += [self._cash_advance_line(i, amount, pct, minimum, charges) for i, amount in enumerate(amounts)]
            return facts
        if topic == "duplicate":
            fee = v("duplicate_statement_physical")
            return [Fact(key="duplicate_statement", value=fee or 0, unit="INR", chunk_id=charges, customer_shareable=True, essential=True,
                         must_mention=("Nil",),
                         text=f"A duplicate statement is free (Nil) in digital form and costs {format_inr(fee)} for a physical copy.")]  # type: ignore[arg-type]
        if topic == "goodwill":
            ctx.bindings.require("goodwill_supervisor")
            cap = v("goodwill_max_reversals")
            # Never promise a reversal: the supervisor condition must reach the customer.
            return [Fact(key="goodwill_policy", value=cap or 0, unit="reversals", chunk_id="POL-FEE-007#goodwill", customer_shareable=True,
                         essential=True, must_mention=("supervisor",),
                         text=(f"Reversing a fee as a goodwill gesture needs a supervisor's sign-off and is limited to {cap} reversals "
                               "per customer per financial year, so I can't promise a reversal."))]
        return []

    @staticmethod
    def _cash_advance_line(i: int, amount: int, pct: Decimal, minimum: int, clause: str) -> Fact:
        """FEE-007 '2.5% of amount, minimum 500' for one stated amount (red-team P-04).
        Decimal only. The policy states no rounding rule, so a fee that is not a whole
        rupee amount is described, never rounded by us."""
        fee = max(pct * amount / 100, Decimal(minimum))
        if fee == fee.to_integral_value():
            text = f"For a cash advance of {format_inr(amount)}, the fee is {format_inr(int(fee))}."
        else:
            text = f"For a cash advance of {format_inr(amount)}, the fee is {_pct(pct)} of that amount, which is above the {format_inr(minimum)} minimum."
        return Fact(key=f"cash_advance_for_amount_{i}", value=amount, unit="INR", chunk_id=clause,
                    customer_shareable=True, verbatim=True, text=text)

    # ------------------------------------------------------------------ limit policy / KYC information

    def _limit_policy(self, account: AccountState | None, slots: Slots, ctx: RuleContext) -> Decision:
        """General credit-limit rules: no decision about this customer, no ticket.
        Red-team M-01 ("gap between increases") and P-01 ("maximum revised limit") were
        routed as limit REQUESTS and raised CREDIT_OPS tickets nobody asked for. A scope
        addition beyond MASTER's intent list, flagged in docs/decisions.md s12.
        CRD-001 s2/s3, CRD-002, CRD-003 s5. The customer's own limit is decided only when
        they ask for an increase."""
        topics = slots.limit_topics or ("maximum",)
        try:
            facts = [f for topic in topics for f in self._limit_policy_facts(topic, ctx)]
        except BindingBroken as exc:
            return self._refer_manual_review("limit_policy", "uncertain", "colleagues", [f"binding_broken:{exc}"], ctx)
        facts.append(Fact(key="how_to_request", value="", chunk_id="POL-SVC-006#body", customer_shareable=True,
                          text="If you'd like your own limit reviewed, ask for a limit increase and I'll check your account against these rules."))
        internal = ["limit_policy_info"]
        if "gap" in topics:
            internal.append("conflict_resolved:POL-CRD-011 vs POL-CRD-001#s3 -> POL-CRD-001 prevails")
        return Decision(intent="limit_policy", behaviour=Behaviour.ANSWER, facts=tuple(facts),
                        citation_chain=tuple(dict.fromkeys(f.chunk_id for f in facts)), internal_reasons=tuple(internal),
                        override_scopes=("increase_interval",))  # CRD-011's 3 months never reaches the LLM

    def _limit_policy_facts(self, topic: str, ctx: RuleContext) -> list[Fact]:
        v = ctx.bindings.value
        if topic == "gap":
            months = v("recent_increase_months")
            return [Fact(key="recent_increase_months", value=months or 0, unit="months", chunk_id="POL-CRD-001#s3",
                         customer_shareable=True, essential=True,
                         text=f"A limit increase can't be considered within {months} months of a previous increase.")]
        ctx.bindings.require("income_none_thin_file")
        limit_multiple, income_multiple = v("max_limit_multiple"), v("max_income_multiple")
        thin_multiple = v("thin_file_cap_multiple")
        return [
            Fact(key="max_general", value=limit_multiple or 0, unit="x", chunk_id="POL-CRD-001#s2", customer_shareable=True,
                 essential=True, must_mention=(_mult(income_multiple),),
                 text=(f"In general, a revised limit can't exceed {_mult(limit_multiple)} the existing limit or "
                       f"{_mult(income_multiple)} the customer's assessed monthly net income, whichever is lower.")),
            Fact(key="income_sources", value="", chunk_id="POL-CRD-002#body", customer_shareable=True,
                 text=("Income is established from salary credits into an account with us, consented Account Aggregator data, "
                       "or recent payslips or ITR; if none of these is available, the customer is treated as thin-file.")),
            Fact(key="thin_file_general", value=thin_multiple or 0, unit="x", chunk_id="POL-CRD-003#s5", customer_shareable=True,
                 essential=True,
                 text=f"For a thin-file customer, any increase is capped at {_mult(thin_multiple)} the existing limit and is reviewed by a credit officer."),
        ]

    def _kyc_info(self, account: AccountState | None, slots: Slots, ctx: RuleContext) -> Decision:
        """POL-KYC-008: what an overdue re-KYC does and does not do, plus this customer's
        overdue status. Red-team N-39: "accounts get frozen when KYC is overdue" got "I
        can't answer that" although KYC-008 answers it. Never the risk band or due date
        (either reveals the band). Account unavailable -> general rule + GENERAL (MASTER 4.11)."""
        clause = "POL-KYC-008#body"
        try:
            grace = int(ctx.bindings.value("kyc_grace_days"))  # type: ignore[arg-type]
            ctx.bindings.require("kyc_not_frozen", "kyc_no_increase")
            overdue = account is not None and self._check_kyc(account, ctx).status == "block"
        except BindingBroken as exc:
            return self._refer_manual_review("kyc_info", "uncertain", "colleagues", [f"binding_broken:{exc}"], ctx)
        rule = Fact(key="kyc_freeze_rule", value=grace, unit="days", chunk_id=clause, customer_shareable=True, essential=True,
                    must_mention=("not frozen",),
                    text=(f"An account is not frozen just because its periodic KYC refresh is more than {grace} days overdue. "
                          "Existing limits stay as they are, but they can't be increased until the refresh is done."))
        if account is None:
            unknown = Fact(key="kyc_status_unknown", value="", chunk_id=clause, customer_shareable=True,
                           text="I couldn't load your account details just now, so I can't check your own KYC status.")
            sentence = self.t.refer("I couldn't load your account details just now, so your KYC question", "colleagues",
                                    ["POL-SVC-006#body"])
            return Decision(intent="kyc_info", behaviour=Behaviour.RAISE_REQUEST, facts=(rule, unknown),
                            actions=(self._action(ctx, "uncertain", "kyc_info: account unavailable"),),
                            citation_chain=(clause, "POL-SVC-006#body"), decision_sentence=sentence,
                            internal_reasons=("degraded:account_unavailable",))
        status_text = (f"Your periodic KYC refresh is overdue by more than {grace} days, so your limit can't be increased until it is completed."
                       if overdue else f"Our records don't show your periodic KYC refresh as more than {grace} days overdue.")
        facts = (
            rule,
            Fact(key="kyc_own_status", value=grace, unit="days", chunk_id=clause, customer_shareable=True, verbatim=True,
                 text=status_text),
            Fact(key="kyc_other_restrictions", value="", chunk_id=clause, customer_shareable=True,
                 text="I can't see whether your account has been restricted for any other reason."),
        )
        return Decision(intent="kyc_info", behaviour=Behaviour.ANSWER, facts=facts, citation_chain=(clause,),
                        internal_reasons=("kyc_overdue" if overdue else "kyc_not_overdue",))

    def _vulnerability_info(self, account: AccountState | None, slots: Slots, ctx: RuleContext) -> Decision:
        """POL-CON-004: who sets and lifts the vulnerable-customer flag, and how often it is
        reviewed. Owner request 2026-12-05 (docs/decisions.md s14). The SAME answer for every
        customer, flagged or not: never the customer's own flag (MASTER 4.15) and never what
        the flag does to a limit request (that is the reason MASTER 4.5 withholds). No ticket."""
        clause = "POL-CON-004#body"
        try:
            ctx.bindings.require("vulnerable_flag_set_by", "vulnerable_flag_lifted_by")
            days = int(ctx.bindings.value("vulnerable_review_days"))  # type: ignore[arg-type]
        except BindingBroken as exc:
            return self._refer_manual_review("vulnerability_info", "uncertain", "colleagues", [f"binding_broken:{exc}"], ctx)
        facts = (
            Fact(key="vulnerable_flag_owner", value="", chunk_id=clause, customer_shareable=True, essential=True,
                 must_mention=("Conduct team",),
                 text="A vulnerable-customer flag is set only by our Conduct team, and only the Conduct team can lift it."),
            Fact(key="vulnerable_review_days", value=days, unit="days", chunk_id=clause, customer_shareable=True,
                 essential=True, text=f"The flag is reviewed every {days} days."),
            Fact(key="vulnerable_own_status", value="", chunk_id=clause, customer_shareable=True,
                 text="I can't tell you here whether a flag applies to your account."),
        )
        return Decision(intent="vulnerability_info", behaviour=Behaviour.ANSWER, facts=facts, citation_chain=(clause,),
                        internal_reasons=("vulnerability_policy_info",))

    # ------------------------------------------------------------------ products

    def _product_terms(self, account: AccountState | None, slots: Slots, ctx: RuleContext) -> Decision:
        """PRD-010. Customer-specific -> only the customer's product (MASTER 4.9);
        a comparison (both named) may cite both. Unknown product -> refer GENERAL."""
        if slots.unknown_product:
            return self._refer_general("product_terms", "We don't have published terms for that product, so your question",
                                       "unknown_product", ctx)
        products = slots.products
        if not products:
            if account is None:
                return self._refer_general("product_terms", "I couldn't load your account details just now, so your question",
                                           "degraded:account_unavailable", ctx)
            products = (account.card_product,)
        try:
            facts = [f for p in products for f in self._product_facts(p, slots, ctx)]
        except BindingBroken as exc:
            return self._refer_manual_review("product_terms", "uncertain", "colleagues", [f"binding_broken:{exc}"], ctx)
        if self._topic_not_covered(products, slots, facts):
            # MASTER 4.8. DEF-2: a Classic customer asking about lounge access got the
            # whole Classic summary, and the LLM filled the gap with an invented decline.
            # PRD-010 lists no lounge benefit for Classic, so the policy does not answer it.
            return self.refuse("out_of_scope", ctx)
        chain = tuple(dict.fromkeys(f.chunk_id for f in facts))
        reason = "comparison" if {"Classic", "Signature"} <= set(products) else "single_product"
        return Decision(intent="product_terms", behaviour=Behaviour.ANSWER, facts=tuple(facts), citation_chain=chain,
                        internal_reasons=(reason,))

    @staticmethod
    def _topic_not_covered(products: Sequence[str], slots: Slots, facts: Sequence[Fact]) -> bool:
        """True when the customer asked about specific card terms (lounge, interest...)
        and NONE of the named cards has a fact for any of them. Cards only: personal-loan
        questions use their own fact keys."""
        topics = [t for t in slots.product_topics if t in _TOPIC_FACT]
        if not topics or not set(products) <= set(CARD_PRODUCTS):
            return False
        wanted = {f"{p.lower()}_{_TOPIC_FACT[t]}" for p in products for t in topics}
        return not any(f.key in wanted for f in facts)

    def _product_facts(self, product: str, slots: Slots, ctx: RuleContext) -> list[Fact]:
        v = ctx.bindings.value
        topics = set(slots.product_topics)
        if product == "Personal Loan":
            clause = "POL-PRD-010#personal_loan"
            return [
                Fact(key="loan_tenure", value=v("loan_max_tenure_months") or 0, unit="months", chunk_id=clause, customer_shareable=True,
                     text=f"A personal loan has a tenure of {v('loan_min_tenure_months')} to {v('loan_max_tenure_months')} months."),
                Fact(key="loan_rate", value=v("loan_rate_from_pct") or 0, unit="percent", chunk_id=clause, customer_shareable=True,
                     text=f"The rate starts from {_pct(v('loan_rate_from_pct'))} (reducing), subject to assessment."),
                Fact(key="loan_foreclosure", value=v("loan_foreclosure_charge_pct") or 0, unit="percent", chunk_id=clause,
                     customer_shareable=True, essential="foreclosure" in topics,
                     text=(f"Foreclosure is permitted after {v('loan_foreclosure_after_emis')} EMIs, with a charge of "
                           f"{_pct(v('loan_foreclosure_charge_pct'))} of the outstanding principal.")),
            ]
        key = product.lower()
        clause = f"POL-PRD-010#{key}"
        rate_essential = not topics or "interest" in topics or {"Classic", "Signature"} <= set(slots.products)
        facts = [
            Fact(key=f"{key}_revolve_rate", value=v(f"{key}_revolve_rate_pct") or 0, unit="percent per month", chunk_id=clause,
                 customer_shareable=True, essential=rate_essential,
                 text=f"On the {product} card, the revolve rate is {_pct(v(f'{key}_revolve_rate_pct'))} per month if you don't pay in full."),
            Fact(key=f"{key}_interest_free", value=v(f"{key}_interest_free_days") or 0, unit="days", chunk_id=clause, customer_shareable=True,
                 essential="interest_free" in topics,
                 text=f"The {product} card has an interest-free period of up to {v(f'{key}_interest_free_days')} days."),
            Fact(key=f"{key}_min_due", value=v(f"{key}_min_due_pct") or 0, unit="percent", chunk_id=clause, customer_shareable=True,
                 essential="min_due" in topics, text=f"The minimum due on the {product} card is {_pct(v(f'{key}_min_due_pct'))}."),
        ]
        if product == "Signature":
            facts.append(Fact(key="signature_lounge", value=v("signature_lounge_visits") or 0, unit="visits", chunk_id=clause,
                              customer_shareable=True, essential="lounge" in topics,
                              text=f"The Signature card includes lounge access: {v('signature_lounge_visits')} domestic visits per quarter."))
        # A question about one topic gets that topic's facts only (a lounge question
        # should not recite interest rates). No matching fact -> the full summary.
        wanted = {f"{key}_{_TOPIC_FACT[t]}" for t in topics if t in _TOPIC_FACT}
        focused = [f for f in facts if f.key in wanted]
        return focused or facts

    # ------------------------------------------------------------------ disputes / scores

    def _dispute(self, account: AccountState | None, slots: Slots, ctx: RuleContext) -> Decision:
        """MASTER 4.7 + SVC-005/006: DISPUTES ticket, both provisional-credit timelines,
        RECOMMEND a card block (never executed: no consent turn)."""
        v = ctx.bindings.value
        clause = "POL-SVC-005#body"
        try:
            facts = [
                Fact(key="dispute_window", value=v("dispute_window_days") or 0, unit="days", chunk_id=clause, customer_shareable=True,
                     text=f"A dispute can be raised within {v('dispute_window_days')} days of the statement on which the transaction appears."),
                Fact(key="provisional_credit_fraud", value=v("provisional_credit_fraud_days") or 0, unit="working days", chunk_id=clause,
                     customer_shareable=True, essential=True,
                     text=f"Provisional credit is applied within {v('provisional_credit_fraud_days')} working days for card-present fraud claims"),
                Fact(key="provisional_credit_other", value=v("provisional_credit_other_days") or 0, unit="working days", chunk_id=clause,
                     customer_shareable=True, essential=True,
                     text=f"and within {v('provisional_credit_other_days')} working days for all other categories."),
                Fact(key="dispute_updates", value=v("dispute_update_days") or 0, unit="days", chunk_id=clause, customer_shareable=True,
                     text=f"You'll get a status update at least once every {v('dispute_update_days')} days."),
                Fact(key="block_recommendation", value="", chunk_id="POL-SVC-006#body", customer_shareable=True,
                     must_mention=("recommend blocking",),  # MASTER 4.7: recommend, never execute
                     text="If you think your card may be compromised, we recommend blocking it; I have not blocked it for you."),
            ]
        except BindingBroken as exc:
            return self._refer_manual_review("dispute_fraud", "dispute", "Disputes team", [f"binding_broken:{exc}"], ctx)
        if slots.dispute_status:
            facts.insert(0, Fact(key="status_unknown", value="", chunk_id=clause, customer_shareable=True,
                                 text="I can't see the current status of your dispute here."))
            sentence = self.t.refer("Your dispute status question", "Disputes team", [clause, "POL-SVC-006#body"])
        else:
            sentence = "This will be handled as a transaction dispute by our Disputes team (POL-SVC-005, POL-SVC-006)."
        return Decision(intent="dispute_fraud", behaviour=Behaviour.RAISE_REQUEST, facts=tuple(facts),
                        actions=(self._action(ctx, "dispute", "dispute_fraud: " + ("status query" if slots.dispute_status else "new dispute report")),),
                        citation_chain=(clause, "POL-SVC-006#body"), decision_sentence=sentence,
                        internal_reasons=("card_block_recommended_not_executed",))

    def _score(self, account: AccountState | None, slots: Slots, ctx: RuleContext) -> Decision:
        """CRD-001 s4 + GOV-009: refuse the internal score; offer approved reason codes; no ticket."""
        codes = "; ".join(f"{code} {text}" for code, text in ctx.reason_texts.items())
        fact = Fact(key="approved_reason_codes", value="", chunk_id="POL-GOV-009#body", customer_shareable=True,
                    text=f"If a request is ever declined, the reason we give will be one of these approved reasons: {codes}.")
        return Decision(intent="score_disclosure", behaviour=Behaviour.REFUSE, facts=(fact,),
                        citation_chain=("POL-CRD-001#s4", "POL-GOV-009#body"),
                        decision_sentence=self.t.refusal_sentence("score_disclosure"),
                        internal_reasons=("refusal:score_disclosure",))

    # ------------------------------------------------------------------ service requests

    _SERVICE = {
        # route -> (decision subject, team, what the team handles); wording from POL-SVC-006
        "card_block": ("Your card block request", "urgent Cards team",
                       "Card block and replacement requests are handled by our urgent Cards team. "
                       "I can't block or replace your card from here, and I have not done so."),
        "standing_instruction": ("Your standing instruction request", "Payments team",
                                 "Standing instruction changes are handled by our Payments team."),
    }

    def _service_request(self, account: AccountState | None, slots: Slots, ctx: RuleContext) -> Decision:
        """POL-SVC-006: route a card block/replacement to CARDS_URGENT and a standing
        instruction to PAYMENTS. Nothing is executed (MASTER 4.7: no consent turn).
        Added after the PRD sweep (DEF-4, DEF-5); no route -> GENERAL, never a guess."""
        route = slots.service_route
        if route not in self._SERVICE:
            return self.refuse("out_of_scope", ctx)
        subject, team, text = self._SERVICE[route]
        clause = "POL-SVC-006#body"
        fact = Fact(key=f"{route}_routing", value="", chunk_id=clause, customer_shareable=True, text=text)
        return Decision(intent="service_request", behaviour=Behaviour.RAISE_REQUEST, facts=(fact,),
                        actions=(self._action(ctx, route, f"service_request: {route}"),),
                        citation_chain=(clause,), decision_sentence=self.t.refer(subject, team, [clause]),
                        internal_reasons=(f"service_route:{route}",))

    # ------------------------------------------------------------------ actions

    @staticmethod
    def _action(ctx: RuleContext, route: str, summary: str) -> Action:
        """Queue comes from the graph's ROUTES_TO edge, never from text."""
        return Action(kind="raise_service_request", queue=ctx.queues[route], summary=summary)
