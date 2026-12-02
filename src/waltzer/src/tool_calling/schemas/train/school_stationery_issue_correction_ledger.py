"""Replay one stationery issue and distinguish replacements from returned stock."""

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


def _inventory():
    rng = Random(98012)
    size = 240
    codes = iter(rng.sample(range(1000, 10000), 3 * size))
    issues, journals, receipts, seen = {}, {}, {}, set()
    while len(issues) < size:
        opening = rng.randint(8, 24)
        item = rng.choice(("pencils", "rulers", "erasers", "glue sticks"))
        replacement = opening + rng.choice((-3, -1, 2, 4))
        returned = rng.randint(1, 4)
        correction, return_row = rng.sample((2, 3), 2)
        rows = [(correction, "C", 1, replacement), (return_row, "R", 1, returned)]
        follow = rng.choice(
            ("chain", "stale", "overreturn", "missing", "cut", "wrong_return")
        )
        if follow == "chain":
            rows.append((4, "C", correction, replacement + 2))
        elif follow == "stale":
            rows.extend(
                ((4, "C", 1, opening + 1), (5, "C", correction, replacement + 1))
            )
        elif follow == "overreturn":
            rows.append((4, "R", 1, replacement - returned + rng.randint(1, 3)))
        elif follow == "missing":
            rows.extend(((4, "C", 7, replacement + 1), (5, "R", 1, 1)))
        elif follow == "cut":
            rows.append((4, "C", correction, returned - 1))
        else:
            rows.append((4, "R", correction, rng.randint(1, 3)))
        dispatched = opening + rng.choice((0, 0, 0, -2, -1, 1))
        evidence = (opening, item, tuple(sorted(rows)), dispatched)
        if evidence in seen:
            continue
        seen.add(evidence)
        issue, journal, receipt = (f"{prefix}{next(codes)}" for prefix in "ILD")
        rng.shuffle(rows)
        journals[journal] = ",".join(":".join(map(str, row)) for row in rows)
        issues[issue] = (opening, item, journal, receipt)
        receipts[receipt] = dispatched
    return issues, journals, receipts


ISSUES, JOURNALS, RECEIPTS = _inventory()


def _issue(issue):
    qty, item, journal, receipt = ISSUES[issue]
    return {"opening": qty, "item": item, "journal": journal, "receipt": receipt}


def _adjustments(journal):
    return {"rows": JOURNALS[journal]}


def _receipt(receipt):
    return {"dispatched": RECEIPTS[receipt]}


def _compare(opening, dispatched):
    delta = int(dispatched) - int(opening)
    return {
        "finding": "they match"
        if not delta
        else f"the dispatch slip differs from the issue by {delta:+d}"
    }


def _replay(opening, rows):
    current, returned, head = int(opening), 0, 1
    events = [row.split(":") for row in rows.split(",")]
    unresolved = []
    for raw_seq, kind, raw_link, raw_qty in sorted(events, key=lambda row: int(row[0])):
        seq, link, qty = int(raw_seq), int(raw_link), int(raw_qty)
        if kind == "C":
            if link != head:
                unresolved.append(f"{seq} (not linked to current issue version)")
            elif qty < returned:
                unresolved.append(f"{seq} (replacement below posted returns)")
            else:
                current, head = qty, seq
        elif link != 1:
            unresolved.append(f"{seq} (return not linked to the issue)")
        elif returned + qty > current:
            unresolved.append(f"{seq} (return exceeds balance)")
        else:
            returned += qty
    return {
        "issued": current,
        "returned": returned,
        "known": current - returned,
        "unresolved": ", ".join(unresolved) or "none",
    }


def _cases(rng, count):
    for issue in rng.sample(tuple(ISSUES), count):
        _, item, journal, receipt = ISSUES[issue]
        yield {"issue": issue, "item": item, "journal": journal, "receipt": receipt}


ISSUE = Parameter(("issue", "issue_id"))
JOURNAL = Parameter(("journal", "adjustment_book"))
RECEIPT = Parameter(("receipt", "dispatch_slip"))
ORIGINAL = Call("issue", issue="{issue}", save_as="original")

SCHEMA = Schema(
    id="school_stationery_issue_correction_ledger",
    offer_all_tools=True,
    tools=(
        Tool(
            "issue",
            ("read_original_issue", "get_issue_entry"),
            (
                "Read row 1's issued quantity and linked journal and dispatch slip.",
                "Fetch the original issue, its adjustment book and its receipt key.",
            ),
            (ISSUE,),
        ),
        Tool(
            "adjustments",
            ("read_issue_adjustments", "get_correction_rows"),
            (
                "Read scoped rows as sequence:type:link:quantity (C correction, R return).",
                "Fetch unsorted correction and return rows with numbers, targets and quantities.",
            ),
            (JOURNAL,),
        ),
        Tool(
            "receipt",
            ("read_dispatch_slip", "get_dispatch_count"),
            (
                "Read the independently signed dispatch quantity before adjustments.",
                "Find the original dispatch tally on a slip, not the ledger balance.",
            ),
            (RECEIPT,),
        ),
        Tool(
            "compare",
            ("check_opening_issue", "compare_dispatch_tally"),
            (
                "Compare the original issue quantity and dispatch observation.",
                "Check whether the independently dispatched count agrees with row 1.",
            ),
            (
                Parameter(("opening", "original_qty")),
                Parameter(("dispatched", "slip_qty")),
            ),
        ),
        Tool(
            "replay",
            ("replay_issue_balance", "compute_known_issued_stock"),
            (
                "Replay row 1 quantity and seq:C/R:link:qty rows. C replaces latest valid version; R links to row 1 and subtracts.",
                "Compute known outstanding units in sequence order; apply linked replacements and returns without editing.",
            ),
            (
                Parameter(("opening", "initial_quantity")),
                Parameter(("rows", "adjustment_rows")),
            ),
        ),
    ),
    tasks=(
        Task(
            "replay",
            (
                (
                    User(
                        (
                            "For issue {issue}, replay its linked rows in sequence. Corrections replace the current linked version; returns subtract against row 1. Report the known subtotal and unresolved rows. No edits.",
                            "How many units are known outstanding on {issue}? Use valid linked corrections as replacements and returns as deductions, in row order. Flag unresolved adjustments; leave the ledger alone.",
                            "Reconstruct {issue} without writing anything. Apply changes in sequence: correction replaces its current target, return reduces the row 1 balance. What's known and what can't be applied?",
                        )
                    ),
                    ORIGINAL,
                    Call("adjustments", journal="{original.journal}", save_as="events"),
                    Call("replay", opening="{original.opening}", rows="{events.rows}"),
                    Assistant(
                        (
                            "Known outstanding: {result.known} {original.item} ({result.issued} corrected issue less {result.returned} returned). Unresolved rows: {result.unresolved}. No changes.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "original",
            (
                (
                    User(
                        (
                            "What was initially issued on {issue}, before any returns or corrections?",
                            "Read the first issue entry for {issue}; don't calculate a balance.",
                            "For {issue}, show the original quantity and item only.",
                        )
                    ),
                    ORIGINAL,
                    Assistant(("Original issue: {original.opening} {original.item}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "adjustments",
            (
                (
                    User(
                        (
                            "Transcribe adjustment journal {journal} for review; don't replay the balance.",
                            "Which correction and return rows are recorded in {journal}, including links?",
                            "Read {journal} as raw adjustment entries, not an updated subtotal.",
                        )
                    ),
                    Call("adjustments", journal="{journal}"),
                    Assistant(
                        (
                            "Rows (sequence:C correction or R return:target:quantity): {result.rows}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "receipt",
            (
                (
                    User(
                        (
                            "What quantity was signed out on dispatch slip {receipt}? Ignore the adjustment book.",
                            "Read the original dispatch count on {receipt}, not the ledger quantity.",
                            "I'm transcribing {receipt}; how many units does the slip say were dispatched?",
                        )
                    ),
                    Call("receipt", receipt="{receipt}"),
                    Assistant(
                        ("The signed dispatch slip reports {result.dispatched} units.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "verify",
            (
                (
                    User(
                        (
                            "Does issue {issue}'s original quantity agree with its linked dispatch slip? Compare them and leave both intact.",
                            "Cross-check {issue} against the linked signed slip, before any corrections or returns. Don't fix any mismatch.",
                            "Before adjusting anything, see if row 1 of {issue} agrees with the dispatch count. Report only; do not change the ledger.",
                        )
                    ),
                    ORIGINAL,
                    Call("receipt", receipt="{original.receipt}", save_as="dispatch"),
                    Call(
                        "compare",
                        opening="{original.opening}",
                        dispatched="{dispatch.dispatched}",
                    ),
                    Assistant(
                        (
                            "Original issue: {original.opening}; dispatch slip: {dispatch.dispatched}; {result.finding}. No changes.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "correction_unspecified",
            (
                (
                    User(
                        (
                            "Look up the original quantity on {issue}. I'd like it corrected eventually, but nobody has supplied the replacement amount.",
                            "Read the starting entry for {issue}. Can you correct it if I haven't told you the new quantity?",
                            "What's row 1 of {issue}? I think it's wrong, but the revised count hasn't been approved.",
                        )
                    ),
                    ORIGINAL,
                    Assistant(
                        (
                            "Row 1 records {original.opening} {original.item}. An approved replacement quantity is needed for a correction; nothing changed.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "issue": (direct_case, _issue),
    "adjustments": (direct_case, _adjustments),
    "receipt": (direct_case, _receipt),
    "compare": (direct_case, _compare),
    "replay": (direct_case, _replay),
}
