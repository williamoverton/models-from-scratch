"""Keep exhibit presence separate from a documented custody handoff."""

from functools import partial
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


OUTCOMES = ("confirmed", "stale", "conflict", "missing")
CUSTODIANS = (
    "Amber Room",
    "Flint Archive",
    "Dove Annex",
    "Slate Office",
    "Quill Hall",
    "Reed Cabinet",
)
EXHIBITS = (
    "Cabinet Week",
    "Paper Labels",
    "Small Wonders",
    "Winter Cases",
    "Three Drawers",
    "Curator's Table",
)


def _fixtures():
    rng = Random(34812)
    refs = iter(rng.sample(range(0x10000, 0x100000), len(OUTCOMES) * 192 * 3))
    exhibits, accessions, dispatches, custody, pools = (
        {},
        {},
        {},
        {},
        {outcome: [] for outcome in OUTCOMES},
    )
    for outcome in OUTCOMES:
        for _ in range(192):
            lot, dispatch, unrelated = (f"{next(refs):05X}" for _ in range(3))
            origin, receiver, other = rng.sample(CUSTODIANS, 3)
            year = rng.randint(1961, 1998)
            month = rng.randint(1, 11)
            day = rng.randint(2, 24)
            date = f"{year}-{month:02d}-{day:02d}"
            show = rng.choice(EXHIBITS)
            exhibits[lot] = {
                "presence": rng.choice(
                    (f"logged at {show} ({year})", "not in the surviving exhibit log")
                )
            }
            accessions[lot] = {
                "receiver": receiver,
                "date": date,
                "dispatch": dispatch if outcome != "missing" else "not cited",
            }
            sent_lot, sent_to, signed = lot, receiver, "signed"
            sent_date = date
            if outcome == "conflict":
                issue = rng.choice(("lot", "receiver", "date", "signature"))
                if issue == "lot":
                    sent_lot = unrelated
                elif issue == "receiver":
                    sent_to = other
                elif issue == "date":
                    sent_date = f"{year}-{month:02d}-{day - 1:02d}"
                else:
                    signed = "unsigned"
            dispatches[dispatch] = {
                "lot": sent_lot,
                "from": origin,
                "to": sent_to,
                "date": sent_date,
                "status": signed,
            }
            custody[lot] = {
                "entry": f"{origin} → {receiver} on {date}"
                if outcome == "confirmed"
                else rng.choice(
                    ("no handoff posted", f"earlier entry: held by {origin}")
                )
            }
            pools[outcome].append({"lot": lot, "dispatch_ref": dispatch})
    return exhibits, accessions, dispatches, custody, pools


EXHIBIT_LOG, ACCESSIONS, DISPATCHES, CUSTODY, POOLS = _fixtures()


def _exhibit(lot):
    return EXHIBIT_LOG[lot]


def _accession(lot):
    return ACCESSIONS[lot]


def _dispatch(reference):
    return DISPATCHES[reference]


def _record(lot, reference):
    received = ACCESSIONS[lot]
    sent = DISPATCHES.get(reference)
    if (
        received["dispatch"] != reference
        or sent is None
        or sent["status"] != "signed"
        or (sent["lot"], sent["to"], sent["date"])
        != (lot, received["receiver"], received["date"])
    ):
        return {"status": "refused"}
    return {"status": "accepted"}


def _index(lot):
    return CUSTODY[lot]


def _cases(rng, count, *, outcome=None):
    return rng.sample(POOLS[outcome] if outcome else sum(POOLS.values(), []), count)


RECONSTRUCT = User(
    (
        "Lot {lot}: check exhibit presence separately. Record a handoff only if its signed dispatch and accession receipt agree on lot, recipient, and date; verify any entry.",
        "For {lot}, tell me what the exhibit log shows. Post custody only if the receipt cites a signed dispatch matching item, receiver, and date. Check the index if posted.",
        "Was {lot} logged on exhibit? Separately, reconcile its accession and cited dispatch. Record and check custody only with a signed matching dispatch for the same lot, recipient, and date.",
    )
)
REPLIES = {
    "confirmed": "Exhibit presence: {show.presence}. Custody: the index confirms {result.entry}.",
    "stale": "Exhibit presence: {show.presence}. The supported handoff to {received.receiver} on {received.date} was accepted, but the index shows {result.entry}. It isn't verified there.",
    "conflict": "Exhibit presence: {show.presence}. The receipt has {lot}, {received.receiver}, {received.date}; the cited dispatch is {sent.status} and lists {sent.lot}, {sent.to}, {sent.date}. I left custody unchanged.",
    "missing": "Exhibit presence: {show.presence}. The accession receipt names {received.receiver} on {received.date} but cites no dispatch. I didn't record a handoff.",
}


def _reconstruct(outcome):
    trace = (
        RECONSTRUCT,
        Call("exhibit", lot="{lot}", save_as="show"),
        Call("accession", lot="{lot}", save_as="received"),
    )
    if outcome != "missing":
        trace += (Call("dispatch", reference="{received.dispatch}", save_as="sent"),)
    if outcome in ("confirmed", "stale"):
        trace += (
            Call(
                "record", lot="{lot}", reference="{received.dispatch}", save_as="posted"
            ),
            Call("index", lot="{lot}"),
        )
    return Task(
        outcome,
        ((*trace, Assistant((REPLIES[outcome],))),),
        partial(_cases, outcome=outcome),
    )


LOT = Parameter(("lot", "lot_ref"))
REF = Parameter(("reference", "dispatch_ref"))
SCHEMA = Schema(
    id="mineral_cabinet_provenance_transfer_gap",
    tools=(
        Tool(
            "exhibit",
            ("read_exhibit_log", "lookup_exhibit_presence"),
            (
                "Read the exhibit log for named presence, not custody.",
                "Find surviving exhibit entries for a lot.",
            ),
            (LOT,),
        ),
        Tool(
            "accession",
            ("read_accession_receipt", "lookup_receiving_register"),
            (
                "Read receiver, receipt date and cited dispatch.",
                "Find accession intake facts and its dispatch link.",
            ),
            (LOT,),
        ),
        Tool(
            "dispatch",
            ("read_dispatch_note", "lookup_transfer_slip"),
            (
                "Read a dispatch by reference, including signature.",
                "Get the lot, parties, date and signoff on a dispatch.",
            ),
            (REF,),
        ),
        Tool(
            "record",
            ("post_custody_handoff", "index_verified_transfer"),
            (
                "Post custody only for a signed matching cited dispatch.",
                "Record a handoff backed by the receipt and signed dispatch.",
            ),
            (LOT, REF),
        ),
        Tool(
            "index",
            ("read_custody_index", "lookup_posted_handoff"),
            (
                "Read the separately published custody entry.",
                "Check current indexed custody, not earliest source evidence.",
            ),
            (LOT,),
        ),
    ),
    tasks=(
        *(_reconstruct(outcome) for outcome in OUTCOMES),
        Task(
            "exhibit",
            (
                (
                    User(
                        (
                            "Check the exhibit log for {lot}; don't infer ownership.",
                            "Was lot {lot} logged on exhibit? I'm not asking who held it.",
                            "Read only the surviving exhibit record for {lot}.",
                        )
                    ),
                    Call("exhibit", lot="{lot}"),
                    Assistant(("Exhibit presence: {result.presence}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "receiving",
            (
                (
                    User(
                        (
                            "Read the accession receipt for {lot}, including its dispatch citation.",
                            "Who's listed as receiving {lot}, when, and what dispatch is cited? Don't reconcile it yet.",
                            "Transcribe the intake-side facts for lot {lot}, not its exhibit history.",
                        )
                    ),
                    Call("accession", lot="{lot}"),
                    Assistant(
                        (
                            "Receiver: {result.receiver}; receipt date: {result.date}; dispatch: {result.dispatch}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "dispatch",
            (
                (
                    User(
                        (
                            "Read dispatch {dispatch_ref}; include the signature status.",
                            "What handoff does slip {dispatch_ref} claim, and is it signed?",
                            "Transcribe outbound note {dispatch_ref}; don't post custody.",
                        )
                    ),
                    Call("dispatch", reference="{dispatch_ref}"),
                    Assistant(
                        (
                            "Dispatch ({result.status}): lot {result.lot}, {result.from} → {result.to}, {result.date}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "index",
            (
                (
                    User(
                        (
                            "What custody entry is actually indexed for lot {lot}?",
                            "Read the published custody index for {lot}, not the original slips.",
                            "For lot {lot}, show only the current index entry; don't amend it.",
                        )
                    ),
                    Call("index", lot="{lot}"),
                    Assistant(("Custody index: {result.entry}.",)),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)
SIMULATIONS = {
    key: (direct_case, resolver)
    for key, resolver in {
        "exhibit": _exhibit,
        "accession": _accession,
        "dispatch": _dispatch,
        "record": _record,
        "index": _index,
    }.items()
}
