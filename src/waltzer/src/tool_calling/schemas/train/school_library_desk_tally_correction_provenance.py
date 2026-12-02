"""Replay approved transfers without changing the tally or clearing open corrections."""

import random
from functools import partial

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


def _files():
    rng = random.Random(84912)
    for ref in rng.sample(range(0x1000, 0x10000), 120):
        source, dest = rng.sample(("Loans", "Returns", "Renewals"), 2)
        start = {name: rng.randint(7, 27) for name in ("Loans", "Returns", "Renewals")}
        amount = rng.randint(1, 4)
        slip = f"{rng.getrandbits(24):06x}"
        open_ref = f"{rng.getrandbits(24):06x}"
        missing = rng.choice(("second initials", "signed quantity", "source category"))
        day_total = sum(start.values())
        posted = start.copy()
        entered = amount + rng.choice((-1, 0, 0, 1))
        posted[source] -= entered
        posted[dest] += entered
        yield (
            f"{ref:04x}",
            (
                start,
                (slip, source, dest, amount, open_ref, missing),
                posted,
                day_total + rng.choice((-1, 0, 0, 1)),
            ),
        )


FILES = dict(_files())


def _original(day):
    counts = FILES[day][0]
    return {"counts": _compact(counts), "total": sum(counts.values())}


def _journal(day):
    slip, source, dest, amount, open_ref, missing = FILES[day][1]
    return {
        "signed": slip,
        "move": f"{amount} {source} to {dest}",
        "open_ref": open_ref,
        "missing": missing,
    }


def _compact(counts):
    return ", ".join(f"{name} {n}" for name, n in counts.items())


def _replay(day, slip):
    start, (signed, source, dest, amount, _, _), _, _ = FILES[day]
    if signed != slip:
        return {"error": "not a signed transfer for this day"}
    counts = start.copy()
    counts[source] -= amount
    counts[dest] += amount
    return {"counts": _compact(counts), "total": sum(counts.values())}


def _posted(day):
    return {"counts": _compact(FILES[day][2])}


def _counter(day):
    return {"total": FILES[day][3]}


def _cases(rng, count, *, match=None):
    keys = [
        day
        for day, (_, (slip, *_), posted, _) in FILES.items()
        if match is None or (_replay(day, slip)["counts"] == _compact(posted)) == match
    ]
    for _ in range(count):
        day = rng.choice(keys)
        recount = _counter(day)["total"]
        tally = _original(day)["total"]
        yield {
            "day": day,
            "total_check": "They agree" if recount == tally else "They differ",
        }


AUDIT = User(
    (
        "For day {day}, replay only the signed category transfer and check it against posting. Flag the open correction separately.",
        "Compare the posted categories for {day} with a replay of its signed transfer. Report the unsigned item's gap, but don't apply it.",
        "Audit {day}: replay the authorized category move, compare posted counts, and note what still blocks the other correction.",
    )
)
JOURNAL = Call("journal", day="{day}", save_as="journal")
REPLAY = Call("replay", day="{day}", slip="{journal.signed}", save_as="replayed")
POSTED = Call("posted", day="{day}", save_as="posted")
ORIGINAL = Call("original", day="{day}", save_as="original")


def _audit_task(match):
    verdict = "Posting matches" if match else "Posting disagrees"
    trace = (
        AUDIT,
        JOURNAL,
        REPLAY,
        POSTED,
        Assistant(
            (
                f"{verdict}: replay {{replayed.counts}}; posted {{posted.counts}}. Slip {{journal.open_ref}} still needs {{journal.missing}}.",
            )
        ),
    )
    return Task(
        "posting_agrees" if match else "posting_differs",
        (trace,),
        partial(_cases, match=match),
    )


DAY = Parameter(("day", "desk_date_ref"))
SCHEMA = Schema(
    "school_library_desk_tally_correction_provenance",
    (
        Tool(
            "original",
            ("read_original_tally", "opening_counts"),
            ("Read pre-correction counts.", "Fetch the original tally and total."),
            (DAY,),
        ),
        Tool(
            "journal",
            ("read_correction_journal", "transfer_notes"),
            (
                "Read signed moves and open correction evidence.",
                "Find authorized and unresolved tally slips.",
            ),
            (DAY,),
        ),
        Tool(
            "replay",
            ("replay_transfer", "simulate_tally_move"),
            (
                "Replay one signed day transfer without writing.",
                "Calculate counts after the selected signed slip.",
            ),
            (DAY, Parameter(("slip", "signed_ref"))),
        ),
        Tool(
            "posted",
            ("read_posted_tally", "published_categories"),
            ("Read posted category counts.", "Fetch the closing category post."),
            (DAY,),
        ),
        Tool(
            "counter",
            ("read_desk_counter", "independent_day_total"),
            (
                "Read the separate day counter.",
                "Fetch the independent aggregate recount.",
            ),
            (DAY,),
        ),
    ),
    (
        _audit_task(True),
        _audit_task(False),
        Task(
            "day_total",
            (
                (
                    User(
                        (
                            "Do the original summed counts for {day} agree with the separate day counter? A transfer cannot change the total.",
                            "Reconcile {day}'s overall tally against the independent counter, not the posted categories.",
                            "Compare the pre-transfer total with the counter reading for {day}; leave the category slips alone.",
                        )
                    ),
                    ORIGINAL,
                    Call("counter", day="{day}", save_as="counter"),
                    Assistant(
                        (
                            "Original total {original.total}; counter {counter.total}. {total_check}. Category transfers leave the total unchanged.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "open_evidence",
            (
                (
                    User(
                        (
                            "Something is missing on {day}'s pending correction. Can it go through?",
                            "What blocks the open tally change for {day}? Don't assume the signed slip covers it.",
                            "They want the pending correction on {day} applied if its proof is complete. Check first.",
                        )
                    ),
                    JOURNAL,
                    Assistant(
                        (
                            "Open slip {journal.open_ref} lacks {journal.missing}. Leave it unresolved; the signed transfer is separate.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "posted_only",
            (
                (
                    User(
                        (
                            "Read just the posted category counts for {day}.",
                            "What category tally did {day} actually publish?",
                            "Give me {day}'s published category breakdown as filed, no replay.",
                        )
                    ),
                    POSTED,
                    Assistant(("Posted for {day}: {posted.counts}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "preview_transfer",
            (
                (
                    User(
                        (
                            "Show me what the signed correction alone would do to {day}; no posting audit.",
                            "Calculate {day}'s category tally after replaying its signed slip. Don't write anything.",
                            "For {day} preview the authorized transfer only, including the unchanged total.",
                        )
                    ),
                    JOURNAL,
                    REPLAY,
                    Assistant(
                        (
                            "Replay: {journal.move}. Result: {replayed.counts}; total {replayed.total}. Nothing was posted.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "original": (direct_case, _original),
    "journal": (direct_case, _journal),
    "replay": (direct_case, _replay),
    "posted": (direct_case, _posted),
    "counter": (direct_case, _counter),
}
