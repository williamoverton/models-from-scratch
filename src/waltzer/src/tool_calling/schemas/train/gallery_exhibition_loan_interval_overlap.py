"""Audit per-artwork custody across exhibition drafts without altering loans."""

from random import Random

from ...schema_types import (
    Assistant,
    Call,
    Parameter,
    Schema,
    Task,
    Tool,
    User,
    direct_case,
)

WORKS = ("Kite", "Tide", "Moth", "Oar", "Reed", "Clay", "Flint", "Husk")


def _fixtures():
    rng = Random(71052)
    ids = iter(rng.sample(range(1000, 10000), 4 * 512))
    pairings, drafts, registers = {}, {}, {}
    for _ in range(512):
        review, left, right, register = (f"{next(ids)}" for _ in range(4))
        a, b, c = rng.sample(WORKS, 3)
        day = rng.randint(2, 15)
        first = {a: (day, day + 3), b: (day + 1, day + 6), c: ()}
        second = {
            a: (day + rng.choice((2, 3, 4)), day + 8),
            b: rng.choice(
                ((day + 3, day + 5), (day + 7, day + 9), (day + 5, None), (), None)
            ),
            c: (day + 4, day + 6),
        }
        left_closed, right_closed = (rng.choice((True, False)) for _ in range(2))
        pairings[review] = {"first": left, "second": right}
        drafts[left] = left_closed, first
        drafts[right] = right_closed, second
        observed = {
            **second,
            a: rng.choice((second[a], second[a], None, (day + 1, day + 7))),
        }
        # A separate ledger can use the other convention, even for identical dates.
        registers[register] = (
            right,
            rng.choice((right_closed, right_closed, not right_closed)),
            observed,
        )
    return pairings, drafts, registers


PAIRINGS, DRAFTS, REGISTERS = _fixtures()


def _cases(rng, count):
    registers = {draft: key for key, (draft, _, _) in REGISTERS.items()}
    for review in rng.sample(tuple(PAIRINGS), count):
        ids = PAIRINGS[review]
        yield {"review": review, **ids, "register": registers[ids["second"]]}


def _pairing(review):
    return PAIRINGS[review]


def _rule(includes_end):
    return "end date included" if includes_end else "end date excluded"


def _entry(interval):
    if interval is None:
        return "unrecorded"
    if not interval:
        return "no custody"
    start, end = interval
    return f"{start}–{end if end is not None else '?'}"


def _render(includes_end, entries):
    return {
        "rule": _rule(includes_end),
        "entries": "; ".join(
            f"{work}: {_entry(value)}" for work, value in entries.items()
        ),
    }


def _draft(draft):
    return _render(*DRAFTS[draft])


def _register(register):
    _, includes_end, entries = REGISTERS[register]
    return _render(includes_end, entries)


def _coverage(interval, includes_end):
    """Return guaranteed and possible custody dates in April."""
    if interval is None:
        return set(), set(range(1, 31))
    if not interval:
        return set(), set()
    start, end = interval
    if end is None:
        return {start}, set(range(start, 31))
    exact = set(range(start, end + includes_end))
    return exact, exact


def _days(work, dates):
    start, end = min(dates), max(dates)
    return f"{work} day {start}" if start == end else f"{work} days {start}–{end}"


def _overlap(first, second):
    rule_a, records_a = DRAFTS[first]
    rule_b, records_b = DRAFTS[second]
    conflicts, unknown, clear = [], [], []
    for work in sorted(records_a.keys() | records_b.keys()):
        a_certain, a_possible = _coverage(records_a.get(work), rule_a)
        b_certain, b_possible = _coverage(records_b.get(work), rule_b)
        definite = a_certain & b_certain
        possible = a_possible & b_possible
        if not possible:
            clear.append(work)
            continue
        if definite:
            conflicts.append(_days(work, definite))
        if possible != definite:
            unknown.append(_days(work, possible - definite))
    return {
        "rules": f"{first}: {_rule(rule_a)}; {second}: {_rule(rule_b)}",
        "conflicts": ", ".join(conflicts) or "none established",
        "clear": ", ".join(clear) or "none",
        "unknown": ", ".join(unknown) or "none",
    }


def _verify(draft, register):
    registered_draft, ledger_rule, ledger = REGISTERS[register]
    if registered_draft != draft:
        return {"finding": "The register is not for that draft."}
    draft_rule, entries = DRAFTS[draft]
    differences, unresolved = [], []
    for work in sorted(entries.keys() | ledger.keys()):
        a_certain, a_possible = _coverage(entries.get(work), draft_rule)
        b_certain, b_possible = _coverage(ledger.get(work), ledger_rule)
        if a_certain - b_possible or b_certain - a_possible:
            differences.append(
                f"{work} ({_entry(entries.get(work))} vs {_entry(ledger.get(work))})"
            )
        elif a_certain != a_possible or b_certain != b_possible:
            unresolved.append(work)
    return {
        "finding": (
            f"Draft {_rule(draft_rule)}; register {_rule(ledger_rule)}. "
            f"Custody differences: {', '.join(differences) or 'none established'}. "
            f"Unverified: {', '.join(unresolved) or 'none'}."
        )
    }


def _task(name, prompts, *calls, reply):
    return Task(name, ((User(prompts), *calls, Assistant((reply,))),), _cases)


AUDIT = "April custody. {result.rules}. Conflicts: {result.conflicts}. Clear: {result.clear}. Unresolved possible overlaps: {result.unknown}."

SCHEMA = Schema(
    "gallery_exhibition_loan_interval_overlap",
    (
        Tool(
            "pairing",
            ("read_loan_review", "lookup_draft_pair"),
            (
                "Look up the two drafts in a review.",
                "Read which loan drafts were paired.",
            ),
            (Parameter(("review", "review_id")),),
        ),
        Tool(
            "draft",
            ("read_custody_draft", "draft_loan_dates"),
            (
                "Read a draft's end rule and custody by artwork.",
                "Inspect proposed dates without comparing drafts.",
            ),
            (Parameter(("draft", "draft_id")),),
        ),
        Tool(
            "register",
            ("read_custody_ledger", "registered_loan_dates"),
            (
                "Read separately logged artwork custody dates.",
                "Inspect dates and end rule from the register.",
            ),
            (Parameter(("register", "ledger_id")),),
        ),
        Tool(
            "overlap",
            ("audit_custody_overlap", "find_loan_conflicts"),
            (
                "Find conflicting custody per artwork under both drafts' end rules.",
                "Compare two drafts; separate conflicts, clear works, and unknowns.",
            ),
            (Parameter(("first", "left_draft")), Parameter(("second", "right_draft"))),
        ),
        Tool(
            "verify",
            ("check_custody_register", "reconcile_draft_ledger"),
            (
                "Compare one draft with its independent register.",
                "Verify draft and ledger cover the same custody days.",
            ),
            (Parameter(("draft", "draft_id")), Parameter(("register", "ledger_id"))),
        ),
    ),
    (
        _task(
            "paired_audit",
            (
                "Audit the drafts linked to review {review}. Apply each end-date rule and report conflicts and unverified works.",
                "For loan review {review}, find any same-artwork custody collisions. Separate clear works from unknowns.",
                "Which artworks are double-booked in review {review}? Check both drafts and leave the loans unchanged.",
            ),
            Call("pairing", review="{review}", save_as="pair"),
            Call("overlap", first="{pair.first}", second="{pair.second}"),
            reply=AUDIT,
        ),
        _task(
            "named_audit",
            (
                "Compare drafts {first} and {second} directly for double custody, including one-day overlaps if supported.",
                "Find shared custody days per artwork in {first} versus {second}; apply the recorded endpoint conventions.",
                "Audit {first} and {second} for same-work overlap and identify which works you can't clear.",
            ),
            Call("overlap", first="{first}", second="{second}"),
            reply=AUDIT,
        ),
        _task(
            "draft_only",
            (
                "What custody dates and end rule are proposed in draft {second}? Don't amend it.",
                "Pull the proposed loan entries in draft {second}; nobody has approved any changes.",
                "Read {second} as drafted, including missing dates and whether the end is included.",
            ),
            Call("draft", draft="{second}"),
            reply="April custody dates ({result.rule}): {result.entries}.",
        ),
        _task(
            "register_only",
            (
                "What custody weeks or days did the registrar log in register {register}?",
                "Read the actual register entry {register}, not the loan proposal.",
                "Give me the separately recorded custody dates and date convention from {register}.",
            ),
            Call("register", register="{register}"),
            reply="April custody dates ({result.rule}): {result.entries}.",
        ),
        _task(
            "verify",
            (
                "Does proposal {second} agree with registrar entry {register} on the custody days, not just the date labels?",
                "Check draft {second} against register {register}. Flag unverified works separately from differences.",
                "Reconcile {second} and {register} using each record's end-date convention; do not correct either source.",
            ),
            Call("verify", draft="{second}", register="{register}"),
            reply="{result.finding}",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "pairing": (direct_case, _pairing),
    "draft": (direct_case, _draft),
    "register": (direct_case, _register),
    "overlap": (direct_case, _overlap),
    "verify": (direct_case, _verify),
}
