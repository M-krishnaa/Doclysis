"""Privacy routing (Step 8, spec sections 3, 7.4, 9).

The rule: the WHOLE request stays local if
    - any chunk in the final context is sensitive (decided on the ContextPack, i.e. the
      chunks that will actually be sent, not the ones retrieved),
    - the user switched on "local only" for the question, or
    - the question matches a personal-data pattern (email, phone, ID or card number).
These inputs can only push a request toward local, never away from it.

`decide_privacy` makes the decision; `ensure_remote_allowed` is the one gate every
remote call must pass and raises PrivacyViolation otherwise, so a bug in the router
fails loudly instead of leaking. On escalation the context is rebuilt with the
remote budget (more room, so possibly more chunks): `rebuild_for_remote` re-checks
the new pack, because a chunk that did not fit locally may be sensitive.

The pattern check is deliberately simple (regular expressions). It is not a PII
detector: it misses names, addresses and free-text personal data. Presidio would be
a later upgrade (spec section 3). Prompt Guard is not used here: it detects
injection, not personal data.
"""

import re
from dataclasses import dataclass

from docylsis.generation.context import ContextPack, ModelBudget, build_context
from docylsis.retrieval.search import Hit
from docylsis.tracing import span

PATTERNS: dict[str, re.Pattern] = {
    "email": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    # international (+code), US (555) 123-4567 / 555-123-4567, Indian mobile 9876543210
    "phone": re.compile(r"\+\d{1,3}[\s-]?\d[\d\s-]{7,14}\d"
                        r"|(?<!\d)\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}\b"
                        r"|\b[6-9]\d{9}\b"),
    "us_ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "india_aadhaar": re.compile(r"(?<!\d)(?<!\d[ -])[2-9]\d{3}\s?\d{4}\s?\d{4}(?![ -]?\d)"),  # not inside longer numbers
    "india_pan": re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"),
    "card_number": re.compile(r"\b(?:\d[ -]?){12,18}\d\b"),
}


def _luhn_ok(digits: str) -> bool:
    total, parity = 0, len(digits) % 2
    for i, ch in enumerate(digits):
        d = int(ch)
        if i % 2 == parity:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
    return total % 10 == 0


def find_patterns(text: str) -> list[str]:
    """Names of the patterns found (never the matched text)."""
    found = []
    for name, pattern in PATTERNS.items():
        for m in pattern.finditer(text):
            if name == "card_number":
                digits = re.sub(r"\D", "", m.group())
                if not _luhn_ok(digits):
                    continue
            found.append(name)
            break
    return found


class PrivacyViolation(Exception):
    """A remote call was attempted for a request that must stay local. Always a bug."""


@dataclass(frozen=True)
class PrivacyDecision:
    local_only: bool
    reasons: tuple[str, ...]   # "sensitive_chunk", "user_local_only", "pattern:<name>"


def decide_privacy(question: str, pack: ContextPack, *, user_local_only: bool) -> PrivacyDecision:
    with span("privacy.check", user_local_only=user_local_only, context_chunks=len(pack.chunks)) as attrs:
        reasons = []
        sensitive = [c.chunk_id for c in pack.chunks if c.sensitive]
        if sensitive:
            reasons.append("sensitive_chunk")
        if user_local_only:
            reasons.append("user_local_only")
        reasons += [f"pattern:{p}" for p in find_patterns(question)]
        decision = PrivacyDecision(local_only=bool(reasons), reasons=tuple(reasons))
        attrs.update(local_only=decision.local_only, reasons=list(decision.reasons), sensitive_chunks=sensitive)
    return decision


def ensure_remote_allowed(decision: PrivacyDecision, pack: ContextPack) -> None:
    """Call immediately before any remote model call, with the pack that will be sent."""
    if decision.local_only:
        raise PrivacyViolation(f"request is local-only ({', '.join(decision.reasons)})")
    if pack.sensitive or any(c.sensitive for c in pack.chunks):
        raise PrivacyViolation("context contains a sensitive chunk")


def rebuild_for_remote(question: str, hits: list[Hit], *, budget: ModelBudget, fixed_text: str, max_chunks: int,
                       user_local_only: bool, delimit: bool = True) -> tuple[ContextPack, PrivacyDecision]:
    """Escalation rebuild: a new pack for the remote budget, and a fresh privacy decision on it."""
    with span("escalation.rebuild", model=budget.name):
        pack = build_context(hits, budget=budget, fixed_text=fixed_text, max_chunks=max_chunks, delimit=delimit)
        return pack, decide_privacy(question, pack, user_local_only=user_local_only)
