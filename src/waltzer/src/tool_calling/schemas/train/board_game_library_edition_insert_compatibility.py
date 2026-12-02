"""Match a donated insert to a copy using exact edition records only."""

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

GAMES = (
    "Dune Orchard",
    "Clockwork Bay",
    "Moss Bridges",
    "Cloud Station",
    "Harbor Bells",
    "Paper Atlas",
)
BRANCHES = (
    "confirmed",
    "index_drift",
    "uncataloged",
    "unreadable",
    "different",
    "occupied",
)


def _fixtures():
    rng = Random(70542)
    records, index = {}, {}
    pools = {branch: [] for branch in BRANCHES}
    cases = rng.sample(range(10000, 99999), len(BRANCHES) * 256)
    receipts = iter(rng.sample(range(0x100000, 0x1000000), 512))
    for code, branch in zip(cases, BRANCHES * 256, strict=True):
        case = f"EI-{code}"
        game = rng.choice(GAMES)
        printing, other_printing = rng.sample(("1A", "1B", "2A", "2B", "3A", "3B"), 2)
        locale, other_locale = rng.sample(("en", "fr", "de", "nl"), 2)
        edition = f"{printing}/{locale}"
        near_edition = rng.choice(
            (f"{other_printing}/{locale}", f"{printing}/{other_locale}")
        )
        copy_edition = None if branch == "uncataloged" else edition
        insert_edition = {"unreadable": None, "different": near_edition}.get(
            branch, edition
        )
        current = f"IN-{rng.randrange(1000, 9999)}" if branch == "occupied" else None
        receipt = None
        if branch in ("confirmed", "index_drift"):
            receipt = f"{next(receipts):06x}"
            index[receipt] = edition if branch == "confirmed" else near_edition
        records[case] = (game, copy_edition, insert_edition, current, receipt)
        pools[branch].append(case)
    return records, pools, index


RECORDS, POOLS, LINK_INDEX = _fixtures()


def _copy(case):
    game, edition, *_ = RECORDS[case]
    return {"title": game, "edition": edition or "not cataloged"}


def _insert(case):
    game, _, edition, *_ = RECORDS[case]
    return {"label": game, "edition": edition or "unreadable"}


def _slot(case):
    current = RECORDS[case][3]
    return {"insert": current or "none"}


def _link(case, edition):
    _, copy, donation, current, receipt = RECORDS[case]
    if not receipt or not (edition == copy == donation) or current is not None:
        return {"status": "not linked"}
    return {"receipt": receipt, "linked_edition": edition}


def _indexed_link(receipt):
    return {"indexed_edition": LINK_INDEX[receipt]}


def _cases(rng, count, *, branch=None):
    for case in rng.sample(POOLS[branch] if branch else tuple(RECORDS), count):
        yield {"case": case}


REQUEST = User(
    (
        "For {case}, link the donated insert only if both exact editions match and the copy's insert slot is empty. Verify any link in the index.",
        "Review {case} for an insert link. A title match isn't enough: require exact edition evidence and no existing insert, then check the index if linked.",
        "If the case {case} insert is for the copy's exact edition and the slot is unoccupied, record the link and verify it against the index.",
    )
)
COPY = Call("copy", save_as="copy", case="{case}")
INSERT = Call("insert", save_as="donation", case="{case}")
SLOT = Call("slot", save_as="slot", case="{case}")
FAILURES = {
    "uncataloged": ((COPY,), "No link: the copy has no cataloged edition."),
    "unreadable": (
        (COPY, INSERT),
        "No link: the insert's exact edition is unreadable.",
    ),
    "different": (
        (COPY, INSERT),
        "No link: the insert says {donation.edition}, not the copy's {copy.edition}.",
    ),
    "occupied": (
        (COPY, INSERT, SLOT),
        "No link: the slot already contains an attribution to {slot.insert}.",
    ),
}


def _workflow(branch):
    if branch in FAILURES:
        calls, reply = FAILURES[branch]
    else:
        calls = (
            COPY,
            INSERT,
            SLOT,
            Call("link", save_as="write", case="{case}", edition="{copy.edition}"),
            Call("indexed_link", save_as="index", receipt="{write.receipt}"),
        )
        reply = (
            "Link confirmed for edition {index.indexed_edition}; receipt {write.receipt}."
            if branch == "confirmed"
            else "Receipt {write.receipt} reports {write.linked_edition}, but the index shows {index.indexed_edition}. The link is not verified."
        )
    return Task(
        branch,
        ((REQUEST, *calls, Assistant((reply,))),),
        partial(_cases, branch=branch),
    )


def _lookup(tool, prompts, reply):
    return Task(
        tool, ((User(prompts), Call(tool, case="{case}"), Assistant((reply,))),), _cases
    )


CASE = Parameter(("case", "donation_ref"))
SCHEMA = Schema(
    "board_game_library_edition_insert_compatibility",
    (
        Tool(
            "copy",
            ("copy_edition", "cataloged_printing"),
            (
                "Read the recipient copy's cataloged edition.",
                "Get the target copy's exact edition ID.",
            ),
            (CASE,),
        ),
        Tool(
            "insert",
            ("donated_insert_label", "read_insert_edition"),
            (
                "Read the edition transcribed from the insert.",
                "Look up the donor insert's marked printing.",
            ),
            (CASE,),
        ),
        Tool(
            "slot",
            ("current_insert_link", "read_copy_insert_slot"),
            (
                "Read any existing insert link for the copy.",
                "Look up what currently occupies the insert slot.",
            ),
            (CASE,),
        ),
        Tool(
            "link",
            ("record_insert_link", "link_donated_insert"),
            (
                "Record the donated insert at the specified edition.",
                "Write an edition-specific insert link.",
            ),
            (CASE, Parameter(("edition", "edition_id"))),
        ),
        Tool(
            "indexed_link",
            ("indexed_insert_link", "verify_insert_index"),
            (
                "Read the indexed link edition by receipt.",
                "Check the independent insert index.",
            ),
            (Parameter(("receipt", "link_ref")),),
        ),
    ),
    (
        *(_workflow(branch) for branch in BRANCHES),
        _lookup(
            "copy",
            (
                "Which edition is cataloged for the recipient copy in {case}?",
                "Give me the target copy's edition on {case}, not the insert label.",
                "Read the library copy record for {case}; no linking.",
            ),
            "Copy: {result.title}; edition: {result.edition}.",
        ),
        _lookup(
            "insert",
            (
                "What exact edition does the insert in {case} say?",
                "Read the donated insert label on {case}, not the copy catalog.",
                "For {case}, give me the insert's own transcribed marking.",
            ),
            "Insert label: {result.label}; edition: {result.edition}.",
        ),
        _lookup(
            "slot",
            (
                "For {case}, is anything linked in the copy's insert slot?",
                "Show the existing insert attribution on {case}, without linking a donation.",
                "Read the recipient's current insert-link record on {case}.",
            ),
            "Current insert link: {result.insert}.",
        ),
    ),
    offer_all_tools=True,
)
SIMULATIONS = {
    "copy": (direct_case, _copy),
    "insert": (direct_case, _insert),
    "slot": (direct_case, _slot),
    "link": (direct_case, _link),
    "indexed_link": (direct_case, _indexed_link),
}
