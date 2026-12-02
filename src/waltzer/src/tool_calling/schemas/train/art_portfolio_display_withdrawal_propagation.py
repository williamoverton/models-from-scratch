"""Apply a display withdrawal to the editable draft, not to issued paper."""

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


_DISPLAYS = (
    "foyer",
    "atrium",
    "gallery",
    "library",
    "annex",
    "studio",
    "hall",
    "alcove",
    "commons",
    "lobby",
)
_PLACEMENTS = (
    "overview",
    "key",
    "plan",
    "credits",
    "guide",
    "index",
    "timeline",
    "welcome",
    "route",
    "caption",
    "insert",
    "handout",
    "checklist",
    "foldout",
    "cover",
    "map",
    "legend",
    "schedule",
    "labels",
    "notes",
)


def _records():
    rng = Random(28427)
    specs = list(
        product(
            _DISPLAYS,
            _PLACEMENTS,
            ("issued", "unprinted", "index_conflict", "absent", "pending"),
        )
    )
    rng.shuffle(specs)
    codes = iter(rng.sample(range(0x1000, 0x10000), 5 * len(specs)))
    for display, placement, outcome in specs:
        work, notice, draft, receipt, previous = (
            f"{next(codes):04x}" for _ in range(5)
        )
        printed = outcome != "unprinted"
        listed = outcome != "absent"
        sheet = f"{rng.choice(('proof', 'edition', 'run'))} {rng.randrange(1, 80)}"
        yield (
            (work, display, placement),
            {
                "notice": notice,
                "draft": draft,
                "receipt": receipt,
                "listed": listed,
                "outcome": outcome,
                "signed": outcome != "pending",
                "printed": printed,
                "sheet": sheet,
                "index": {
                    "entry": "listed" if outcome == "index_conflict" else "removed",
                    "receipt": previous if outcome == "index_conflict" else receipt,
                },
            },
        )


_RECORDS = dict(_records())
_NOTICES = {row["notice"]: key for key, row in _RECORDS.items()}


def _notice(work, display, placement):
    row = _RECORDS[work, display, placement]
    if not row["signed"]:
        return {"withdrawal": "awaiting signature"}
    return {"withdrawal": "signed", "notice": row["notice"]}


def _draft(work, display, placement):
    row = _RECORDS[work, display, placement]
    return {"entry": "listed" if row["listed"] else "absent", "draft": row["draft"]}


def _remove(notice, draft):
    row = _RECORDS[_NOTICES[notice]]
    if not row["signed"] or not row["listed"] or row["draft"] != draft:
        return {"status": "draft not edited"}
    return {"entry": "removed", "receipt": row["receipt"]}


def _observe(work, display, placement):
    return dict(_RECORDS[work, display, placement]["index"])


def _print(work, display, placement):
    row = _RECORDS[work, display, placement]
    if not row["printed"]:
        return {"status": "not printed"}
    return {"sheet": row["sheet"], "entry": "listed"}


def _cases(rng, count, *, outcome=None, printed=None):
    pool = {}
    for (work, display, placement), row in _RECORDS.items():
        if outcome is not None and row["outcome"] != outcome:
            continue
        if printed is not None and row["printed"] != printed:
            continue
        pool.setdefault((display, placement), work)
    for display, placement in rng.sample(list(pool), count):
        work = pool[display, placement]
        yield {"work": work, "display": display, "placement": placement}


WORK = Parameter(("work", "artwork_ref"))
DISPLAY = Parameter(("display", "venue"))
PLACEMENT = Parameter(("placement", "display_section"))
NOTICE = Parameter(("notice", "withdrawal_ref"))
DRAFT = Parameter(("draft", "editable_revision"))
_AT = {"work": "{work}", "display": "{display}", "placement": "{placement}"}
READ_NOTICE = Call("notice", **_AT, save_as="notice")
READ_DRAFT = Call("draft", **_AT, save_as="draft")
REMOVE = Call(
    "remove", notice="{notice.notice}", draft="{draft.draft}", save_as="write"
)
OBSERVE = Call("observe", **_AT, save_as="seen")
READ_PRINT = Call("print", **_AT, save_as="paper")
REQUEST = User(
    (
        "If the withdrawal is signed, remove {work} from {display}'s {placement} draft if listed. Verify any edit and tell me if the printed sheet needs replacing.",
        "Apply a signed withdrawal for {work} in {display}/{placement} to the editable draft only, if needed. Check the result and report the paper impact.",
        "For {work}, {display} {placement}, process only a signed withdrawal. Remove any draft listing, verify the edit, and flag any paper sheet that needs replacement.",
    )
)
PRINT_REQUEST = User(
    (
        "For {work} in {display}/{placement}, would a withdrawal require replacing a physical sheet? Check without editing.",
        "Read the paper record for {work}, {display} {placement}; is there an issued sheet to replace if we withdraw?",
        "Only check what was printed for {work} in {display}'s {placement}. No draft or paper changes.",
    )
)


def _withdrawal_task(outcome, reply):
    calls = (READ_NOTICE,)
    if outcome == "absent":
        calls += (READ_DRAFT, READ_PRINT)
    elif outcome == "pending":
        calls += (READ_PRINT,)
    else:
        calls += (READ_DRAFT, REMOVE, OBSERVE, READ_PRINT)
    return Task(
        outcome,
        ((REQUEST, *calls, Assistant((reply,))),),
        partial(_cases, outcome=outcome),
    )


SIMULATIONS = {
    "notice": (direct_case, _notice),
    "draft": (direct_case, _draft),
    "remove": (direct_case, _remove),
    "observe": (direct_case, _observe),
    "print": (direct_case, _print),
}

SCHEMA = Schema(
    id="art_portfolio_display_withdrawal_propagation",
    offer_all_tools=True,
    tools=(
        Tool(
            "notice",
            ("read_withdrawal_notice", "display_withdrawal_status"),
            (
                "Read signature status and the withdrawal reference.",
                "Find whether this placement withdrawal is signed.",
            ),
            (WORK, DISPLAY, PLACEMENT),
        ),
        Tool(
            "draft",
            ("read_editable_listing", "current_display_draft"),
            (
                "Read draft membership and its editable revision.",
                "Find the current draft listing and revision.",
            ),
            (WORK, DISPLAY, PLACEMENT),
        ),
        Tool(
            "remove",
            ("remove_draft_listing", "apply_display_withdrawal"),
            (
                "Remove the signed listing from the named editable revision only.",
                "Apply a withdrawal to the editable draft, never paper.",
            ),
            (NOTICE, DRAFT),
        ),
        Tool(
            "observe",
            ("observe_display_listing", "read_draft_projection"),
            (
                "Read the draft index's membership and write receipt.",
                "Observe the saved draft independently of the edit.",
            ),
            (WORK, DISPLAY, PLACEMENT),
        ),
        Tool(
            "print",
            ("read_issued_sheet", "print_copy_register"),
            (
                "Read whether paper was issued with this listing.",
                "Check the physical sheet record; does not edit paper.",
            ),
            (WORK, DISPLAY, PLACEMENT),
        ),
    ),
    tasks=(
        _withdrawal_task(
            "issued",
            "The draft index confirms removal ({seen.receipt}). Replace printed {paper.sheet}: it still lists the work. No paper was edited.",
        ),
        _withdrawal_task(
            "unprinted",
            "The draft index confirms removal ({seen.receipt}). No sheet was printed, so none needs replacing.",
        ),
        _withdrawal_task(
            "index_conflict",
            "The edit returned removal {write.receipt}, but the index still shows {seen.entry} ({seen.receipt}). Removal isn't verified. Printed {paper.sheet} needs replacing.",
        ),
        _withdrawal_task(
            "absent",
            "The draft already omits the work; I made no edit. Printed {paper.sheet} still lists it and needs replacing.",
        ),
        Task(
            "read_issued_sheet",
            (
                (
                    PRINT_REQUEST,
                    READ_PRINT,
                    Assistant(
                        (
                            "Printed {paper.sheet} still lists it and would need replacing on withdrawal. No changes made.",
                        )
                    ),
                ),
            ),
            partial(_cases, printed=True),
        ),
        Task(
            "read_unprinted_sheet",
            (
                (
                    PRINT_REQUEST,
                    READ_PRINT,
                    Assistant(
                        (
                            "No sheet was printed, so there's no paper to replace. No changes made.",
                        )
                    ),
                ),
            ),
            partial(_cases, printed=False),
        ),
        _withdrawal_task(
            "pending",
            "The withdrawal is still {notice.withdrawal}; no changes made. Printed {paper.sheet} still lists the work and would need replacing if the withdrawal is signed.",
        ),
        Task(
            "read_draft",
            (
                (
                    User(
                        (
                            "Is {work} still in the editable draft for {display}, {placement}? Don't change it.",
                            "Read the {display}/{placement} draft membership for {work}, not the paper sheet.",
                            "Check whether the draft lists {work} for {display}'s {placement}; read only.",
                        )
                    ),
                    READ_DRAFT,
                    Assistant(("In draft {draft.draft}, the work is {draft.entry}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_notice",
            (
                (
                    User(
                        (
                            "Has the display withdrawal been signed for {work} in {display}/{placement}? No edits.",
                            "Read the withdrawal status for {display}'s {placement} listing of {work}; don't apply it.",
                            "Check the signature, not the draft or paper, for {work} in {display} {placement}.",
                        )
                    ),
                    READ_NOTICE,
                    Assistant(("Withdrawal status: {notice.withdrawal}.",)),
                ),
            ),
            _cases,
        ),
    ),
)
