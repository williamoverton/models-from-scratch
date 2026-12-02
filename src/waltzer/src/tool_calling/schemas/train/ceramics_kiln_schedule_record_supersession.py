"""Supersede administrative schedule records, never operate equipment."""

from functools import partial
from itertools import product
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
    rng = Random(501873)
    conditions = list(product((False, True), repeat=3)) * 192
    rng.shuffle(conditions)
    refs = iter(rng.sample(range(0x10000, 0x100000), 8 * len(conditions)))
    drafts, dockets, acknowledgments, bulletins = {}, {}, {}, {}
    cases = {}
    studios = ("Cedar", "Quarry", "River", "Birch", "Mosaic", "Juniper")
    for exact, timing, agrees in conditions:
        (active, draft, ack, receipt, another, candidate, last_week, docket_ref) = (
            f"{next(refs):05X}" for _ in range(8)
        )
        docket = f"{rng.choice(studios)}-{docket_ref}"
        day = rng.randint(2, 26)
        hour = rng.choice((8, 9, 10, 13, 14, 16, 17))
        window = f"Nov {day}, {hour:02d}:00"
        predecessor = active if exact else rng.choice((another, last_week))
        drafts[draft] = {"replaces": predecessor, "window": window}
        dockets[docket] = {"active": active, "previous": last_week}
        other_window = f"Nov {day + rng.choice((-1, 1, 2))}, {hour:02d}:00"
        acknowledged_draft = draft
        if not timing and rng.choice((False, True)):
            acknowledged_draft = candidate
            other_window = window
        acknowledgments[ack] = {
            "draft": acknowledged_draft,
            "window": window if timing else other_window,
        }
        # The bulletin is a separate projection, potentially still on the old entry.
        bulletins[receipt] = {"active": draft if agrees else active}
        cases[draft] = (docket, ack, receipt)
    return drafts, dockets, acknowledgments, bulletins, cases


_DRAFTS, _DOCKETS, _ACKS, _BULLETINS, _CASES = _fixtures()


def _draft(draft):
    return _DRAFTS[draft]


def _docket(docket):
    return _DOCKETS[docket]


def _ack(ack):
    return _ACKS[ack]


def _supersede(docket, draft, predecessor, ack):
    requested_docket, expected_ack, receipt = _CASES[draft]
    proposal = _DRAFTS[draft]
    if (
        docket != requested_docket
        or ack != expected_ack
        or predecessor != proposal["replaces"]
        or predecessor != _DOCKETS[docket]["active"]
        or _ACKS[ack] != {"draft": draft, "window": proposal["window"]}
    ):
        return {"status": "refused"}
    return {"active": draft, "receipt": receipt}


def _bulletin(receipt):
    return _BULLETINS[receipt]


def _cases(rng, count, *, outcome=None):
    population = []
    for draft, (docket, ack, receipt) in _CASES.items():
        proposal = _DRAFTS[draft]
        if proposal["replaces"] != _DOCKETS[docket]["active"]:
            route = "predecessor_mismatch"
        elif _ACKS[ack] != {"draft": draft, "window": proposal["window"]}:
            route = "timing_not_acknowledged"
        elif _BULLETINS[receipt]["active"] != draft:
            route = "bulletin_disagrees"
        else:
            route = "supersession_verified"
        if outcome is None or route == outcome:
            population.append({"draft": draft, "docket": docket, "ack": ack})
    return rng.sample(population, count)


DRAFT = Parameter(("draft", "proposed_record"))
DOCKET = Parameter(("docket", "schedule_ledger"))
ACK = Parameter(("ack", "timing_ack"))
PREDECESSOR = Parameter(("predecessor", "current_record"))
RECEIPT = Parameter(("receipt", "revision_receipt"))
READ_DRAFT = Call("draft", draft="{draft}", save_as="proposal")
READ_DOCKET = Call("docket", docket="{docket}", save_as="ledger")
READ_ACK = Call("ack", ack="{ack}", save_as="signed")
SUPERSEDE = User(
    (
        "For docket {docket}, file {draft} as the replacement only if it names the active entry exactly and acknowledgment {ack} covers that draft and time. Check the bulletin afterward.",
        "Supersede the active schedule record in {docket} with draft {draft} if its predecessor matches and {ack} acknowledges its exact slot. Verify the bulletin after any filing.",
        "Can {draft} replace the current entry on {docket}? File that change only when the draft cites the active record and {ack} confirms this draft at this time. Then verify what the bulletin lists.",
    )
)


def _supersession_trace(outcome):
    start = (SUPERSEDE, READ_DRAFT, READ_DOCKET, READ_ACK)
    if outcome == "predecessor_mismatch":
        return (
            *start,
            Assistant(
                (
                    "Draft {draft} cites {proposal.replaces}; {docket} has {ledger.active} active. No supersession was filed.",
                )
            ),
        )
    if outcome == "timing_not_acknowledged":
        return (
            *start,
            Assistant(
                (
                    "The predecessor matches {ledger.active}, but {draft} proposes {proposal.window} and {ack} covers {signed.draft} at {signed.window}. No supersession was filed.",
                )
            ),
        )
    end = (
        *start,
        Call(
            "supersede",
            docket="{docket}",
            draft="{draft}",
            predecessor="{ledger.active}",
            ack="{ack}",
            save_as="filed",
        ),
        Call("bulletin", receipt="{filed.receipt}", save_as="notice"),
    )
    if outcome == "bulletin_disagrees":
        return (
            *end,
            Assistant(
                (
                    "The filing reports {filed.active} replacing {ledger.active}, but the bulletin still lists {notice.active}. The replacement is not verified.",
                )
            ),
        )
    return (
        *end,
        Assistant(
            (
                "Filed {filed.active} in place of {ledger.active} at {proposal.window}. The bulletin also lists {notice.active} as active.",
            )
        ),
    )


SIMULATIONS = {
    "draft": (direct_case, _draft),
    "docket": (direct_case, _docket),
    "ack": (direct_case, _ack),
    "supersede": (direct_case, _supersede),
    "bulletin": (direct_case, _bulletin),
}

SCHEMA = Schema(
    id="ceramics_kiln_schedule_record_supersession",
    offer_all_tools=True,
    tools=(
        Tool(
            "draft",
            ("read_schedule_draft", "get_replacement_record"),
            (
                "Read the draft's stated predecessor and proposed time.",
                "Look up a proposal's cited record and slot.",
            ),
            (DRAFT,),
        ),
        Tool(
            "docket",
            ("read_schedule_docket", "get_schedule_index"),
            (
                "Find the active and previous records on a docket.",
                "Read a docket's current and historical schedule references.",
            ),
            (DOCKET,),
        ),
        Tool(
            "ack",
            ("read_timing_ack", "get_slot_signoff"),
            (
                "Read which draft and time were acknowledged.",
                "Look up an independent scheduling acknowledgment.",
            ),
            (ACK,),
        ),
        Tool(
            "supersede",
            ("file_schedule_supersession", "replace_schedule_record"),
            (
                "Replace the exact active record in the administrative docket.",
                "File an acknowledged draft against its cited predecessor.",
            ),
            (DOCKET, DRAFT, PREDECESSOR, ACK),
        ),
        Tool(
            "bulletin",
            ("read_schedule_bulletin", "get_published_schedule_ref"),
            (
                "Read the bulletin's active record by filing receipt.",
                "Look up what the bulletin published for this receipt.",
            ),
            (RECEIPT,),
        ),
    ),
    tasks=(
        *(
            Task(
                outcome,
                (_supersession_trace(outcome),),
                partial(_cases, outcome=outcome),
            )
            for outcome in (
                "predecessor_mismatch",
                "timing_not_acknowledged",
                "bulletin_disagrees",
                "supersession_verified",
            )
        ),
        Task(
            "draft_reference",
            (
                (
                    User(
                        (
                            "Read schedule draft {draft}. Which entry does it cite, and when is its proposed slot?",
                            "Pull the named predecessor and proposed time from {draft}; don't file it.",
                            "What does draft {draft} say it would replace, and at what time?",
                        )
                    ),
                    READ_DRAFT,
                    Assistant(
                        (
                            "{draft} cites {proposal.replaces} and proposes {proposal.window}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "docket_history",
            (
                (
                    User(
                        (
                            "Which schedule entry is active on {docket}, and which came before it?",
                            "Read the active and previous record IDs from {docket} only.",
                            "Look at the admin index for {docket}; I need both current and previous entries.",
                        )
                    ),
                    READ_DOCKET,
                    Assistant(
                        (
                            "On {docket}, {ledger.active} is active; {ledger.previous} preceded it.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "ack_scope",
            (
                (
                    User(
                        (
                            "Which draft and slot are covered by scheduling acknowledgment {ack}?",
                            "Read {ack} without applying it. Tell me the proposal and time actually signed off.",
                            "What draft was acknowledged at what time on {ack}? No changes.",
                        )
                    ),
                    READ_ACK,
                    Assistant(
                        ("{ack} acknowledges draft {signed.draft} at {signed.window}.",)
                    ),
                ),
            ),
            _cases,
        ),
    ),
)
