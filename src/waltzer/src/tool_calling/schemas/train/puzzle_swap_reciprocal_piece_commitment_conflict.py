"""Resolve double promises only when signed priority records corroborate each other."""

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


def _fixtures():
    """Seed two reciprocal slips per case and a separately scoped priority docket."""
    rng = Random(71237)
    refs = iter(rng.sample(range(10000, 99000), 4050))
    books, slips, dockets, receipts = {}, {}, {}, {}
    groups = {"agreed": [], "unclear": [], "not_single": []}
    for _ in range(270):
        for group in groups:
            book, first, second, docket, receipt = (
                f"{next(refs):05}" for _ in range(5)
            )
            one, two = rng.sample(
                ("Mara", "Ivo", "Nell", "Ruth", "Tess", "Bea", "Oren", "Seth"), 2
            )
            ids = [f"P{n}" for n in rng.sample(range(100, 999), 10)]
            overlap = rng.choice((0, 2)) if group == "not_single" else 1
            a = rng.sample(ids[:4], rng.choice((2, 3, 4)))
            b = rng.sample(a, overlap) + rng.sample(ids[4:8], rng.choice((1, 2, 3)))
            rng.shuffle(b)
            slips[first] = (
                one,
                tuple(a),
                ids[8],
                rng.choice(("awaiting pickup", "sealed", "awaiting recount")),
            )
            slips[second] = (
                two,
                tuple(b),
                ids[9],
                rng.choice(("awaiting pickup", "sealed", "awaiting recount")),
            )
            books[book] = (first, second, docket if overlap == 1 else None)
            if overlap == 1:
                piece = next(iter(set(a) & set(b)))
                register = rng.choice((one, two))
                if group == "agreed":
                    minutes = register
                    receipts[receipt] = (piece, register)
                else:
                    minutes = rng.choice((None, two if register == one else one))
                    if minutes is None and rng.random() < 0.5:
                        register, minutes = None, register
                dockets[docket] = (
                    piece,
                    register,
                    minutes,
                    receipt if group == "agreed" else None,
                )
            groups[group].append(
                {"book": book, "docket": docket, "swap": rng.choice((first, second))}
            )
    return books, slips, dockets, receipts, groups


BOOKS, SLIPS, DOCKETS, RECEIPTS, GROUPS = _fixtures()
ALL_CASES = GROUPS["agreed"] + GROUPS["unclear"] + GROUPS["not_single"]
DOCKET_CASES = GROUPS["agreed"] + GROUPS["unclear"]


def _piece_list(pieces):
    """Join compact unique piece tags for display."""
    return ", ".join(pieces)


def _promises(book):
    """Compare exact outgoing piece IDs across promises to distinct recipients."""
    first, second, docket = BOOKS[book]
    one, a, _, _ = SLIPS[first]
    two, b, _, _ = SLIPS[second]
    overlap = sorted(set(a) & set(b))
    if not overlap:
        finding = "No piece is promised to both recipients."
    else:
        finding = f"Promised to both {one} and {two}: {_piece_list(overlap)}."
    result = {one: _piece_list(a), two: _piece_list(b), "finding": finding}
    if docket is not None:
        result["docket"] = docket
    return result


def _priority(docket):
    """Cross-check two signed decisions on priority for the exact contested piece."""
    piece, register, minutes, receipt = DOCKETS[docket]
    if register is None or minutes is None:
        status = "priority unconfirmed: a source is missing"
    elif register != minutes:
        status = "priority disputed"
    else:
        status = f"priority corroborated for {register}"
    result = {
        "piece": piece,
        "queue": register or "not filed",
        "minutes": minutes or "not filed",
        "status": status,
    }
    if receipt is not None:
        result["receipt"] = receipt
    return result


def _record(receipt):
    """Simulate recording allocation only with a corroborated, piece-scoped receipt."""
    if receipt not in RECEIPTS:
        return {"note": "Not recorded: no corroborated priority receipt."}
    piece, recipient = RECEIPTS[receipt]
    return {"note": f"Recorded priority for {recipient} on {piece}. No swap completed."}


def _swap(swap):
    """Quote the two directions of the promise on a single reciprocal slip."""
    recipient, outgoing, returning, _ = SLIPS[swap]
    return {
        "promise": f"Desk promises {_piece_list(outgoing)} to {recipient}; {recipient} promises {returning} in return."
    }


def _holds(book):
    """Read staging notes without freeing pieces or completing handoffs."""
    first, second, _ = BOOKS[book]
    return {
        "holds": f"{SLIPS[first][0]}: {SLIPS[first][3]}; {SLIPS[second][0]}: {SLIPS[second][3]}"
    }


def _agreed_cases(rng, count):
    """Draw single collisions with corroborated priority."""
    return rng.sample(GROUPS["agreed"], count)


def _unclear_cases(rng, count):
    """Draw single collisions with missing or conflicting priority."""
    return rng.sample(GROUPS["unclear"], count)


def _not_single_cases(rng, count):
    """Draw cases with no collision or more than one collision."""
    return rng.sample(GROUPS["not_single"], count)


def _all_cases(rng, count):
    """Draw the same commitments for the read-only requests."""
    return rng.sample(ALL_CASES, count)


def _docket_cases(rng, count):
    """Draw cases for which a priority docket exists."""
    return rng.sample(DOCKET_CASES, count)


def _task(task_id, prompts, reply, *calls, cases=_all_cases):
    """Describe one permitted trace; keep conditional authorization wording shared."""
    return Task(task_id, ((User(prompts), *calls, Assistant((reply,))),), cases)


BOOK = Parameter(("book", "swap_case"))
DOCKET = Parameter(("docket", "priority_file"))
PROMISES = Call("promises", book="{book}")
PRIORITY = Call("priority", save_as="proof", docket="{result.docket}")
CONDITIONAL = (
    "Review case {book}. If exactly one piece is promised to both recipients and signed priority agrees, record priority for it. Don't complete either swap.",
    "Check the two commitments in {book}. Only for a single shared piece with corroborated priority, record who gets precedence. No handoff or swap completion.",
    "For case {book}, record a priority decision only if there is one double promise and both signed sources agree. Otherwise leave it alone. Don't finish either swap.",
)
SCHEMA = Schema(
    id="puzzle_swap_reciprocal_piece_commitment_conflict",
    tools=(
        Tool(
            "promises",
            ("find_double_promises", "compare_outgoing_pieces"),
            (
                "Compare outgoing piece IDs across recipients and locate a sole collision's docket.",
                "Check both slips for pieces promised to different recipients.",
            ),
            (BOOK,),
        ),
        Tool(
            "priority",
            ("check_piece_priority", "verify_priority_sources"),
            (
                "Compare the signed queue and minutes; issue a receipt only if they agree.",
                "Verify priority for the docket's exact piece using both signed records.",
            ),
            (DOCKET,),
        ),
        Tool(
            "record",
            ("record_priority_only", "file_piece_allocation"),
            (
                "Record priority with a corroborated receipt; do not complete swaps.",
                "File the verified piece allocation alone, without a handoff.",
            ),
            (Parameter(("receipt", "proof_ref")),),
        ),
        Tool(
            "swap",
            ("read_reciprocal_slip", "get_swap_promises"),
            (
                "Read the outgoing and return promises on one swap slip.",
                "Read what each side promised on a named swap.",
            ),
            (Parameter(("swap", "slip_ref")),),
        ),
        Tool(
            "holds",
            ("read_pickup_holds", "get_staging_status"),
            (
                "Read staging notes for the case without changing holds.",
                "Show both swaps' current pickup stages.",
            ),
            (BOOK,),
        ),
    ),
    tasks=(
        _task(
            "record_corroborated_priority",
            CONDITIONAL,
            "{result.finding} {record.note}",
            PROMISES,
            PRIORITY,
            Call("record", save_as="record", receipt="{proof.receipt}"),
            cases=_agreed_cases,
        ),
        _task(
            "withhold_uncorroborated_priority",
            CONDITIONAL,
            "{result.finding} {proof.status}. Queue: {proof.queue}; minutes: {proof.minutes}. Nothing recorded or completed.",
            PROMISES,
            PRIORITY,
            cases=_unclear_cases,
        ),
        _task(
            "withhold_without_single_collision",
            CONDITIONAL,
            "{result.finding} There isn't exactly one contested piece, so no priority was recorded and no swap completed.",
            PROMISES,
            cases=_not_single_cases,
        ),
        _task(
            "identify_double_promises_only",
            (
                "Which exact pieces were promised to multiple people in {book}? Report only.",
                "Look for duplicate outgoing promises in case {book}. Don't allocate anything or look up precedence.",
                "I just need the double-promised piece IDs and recipients from case {book} before I decide what to do.",
            ),
            "{result.finding} No allocations changed.",
            PROMISES,
        ),
        _task(
            "inspect_priority_sources",
            (
                "Check the signed priority sources on docket {docket}. Don't record an allocation.",
                "Do the minutes and signed queue in {docket} corroborate priority for the disputed piece? Read only.",
                "For {docket}, compare the signed records for priority, but leave the commitment unchanged.",
            ),
            "{result.piece}: {result.status}. Queue: {result.queue}; minutes: {result.minutes}. Nothing recorded.",
            Call("priority", docket="{docket}"),
            cases=_docket_cases,
        ),
        _task(
            "read_one_bilateral_swap",
            (
                "What did each side promise on slip {swap}? I don't need the other swap.",
                "Read swap {swap} and tell me what goes each way. Don't mark it done.",
                "For reciprocal slip {swap}, quote both directions of the agreement, no handoff.",
            ),
            "{result.promise}",
            Call("swap", swap="{swap}"),
        ),
        _task(
            "read_pickup_staging",
            (
                "What stage are the two pickups at for case {book}? Don't release anything.",
                "On {book}, give me both current pickup statuses, not who has priority.",
                "Check the staging notes in case {book}; I'm not authorizing completion or a change to either hold.",
            ),
            "{result.holds}. No holds changed.",
            Call("holds", book="{book}"),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "promises": (direct_case, _promises),
    "priority": (direct_case, _priority),
    "record": (direct_case, _record),
    "swap": (direct_case, _swap),
    "holds": (direct_case, _holds),
}
