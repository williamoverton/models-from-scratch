"""Corroborate circulation options for a fictional shared-corridor window."""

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


def _files():
    """Build independent booking and desk records keyed by opaque request refs."""
    rng = Random(87029)
    for number in rng.sample(range(1000, 10000), 800):
        start = rng.randrange(8 * 60, 16 * 60, 15)
        end = start + rng.choice((30, 45, 60))
        # Include adjacent reservations: touching endpoints don't consume the window.
        offset = rng.choice((-45, -30, -15, 0, 15, end - start))
        reserved_start = start + offset
        reserved_end = reserved_start + 30
        overlap = reserved_start < end and start < reserved_end
        shared = "booked" if overlap else "clear"
        desk_shared = rng.choice(
            (shared, shared, shared, "unknown", "clear" if overlap else "booked")
        )
        side = rng.choice(("clear", "clear", "clear", "booked", "unknown"))
        desk_side = rng.choice((side, side, "unknown", "booked", "clear"))
        yield (
            f"W{number}",
            (
                (start, end),
                (reserved_start, reserved_end),
                {"shared": shared, "ref": f"B{rng.randrange(100, 1000)}"},
                {
                    "shared": desk_shared,
                    "side": desk_side,
                    "ref": f"D{rng.randrange(100, 1000)}",
                },
                {"side": side, "ref": f"O{rng.randrange(100, 1000)}"},
            ),
        )


FILES = dict(_files())
WINDOWS = tuple(FILES)


def _span(period):
    """Render a pair of same-day times."""
    return "–".join(f"{minute // 60:02}:{minute % 60:02}" for minute in period)


def _intake(window):
    """Read the requested window without making an availability claim."""
    return {"requested": _span(FILES[window][0]), "preferred": "Shared"}


def _bookings(window):
    """Read the shared corridor's booking and its overlap with this window."""
    _, reservation, booking, _, _ = FILES[window]
    return {**booking, "reservation": _span(reservation)}


def _desk(window):
    """Read separate circulation desk marks for the requested window."""
    return FILES[window][3]


def _options(window):
    """Read the alternate Side passage's filed availability."""
    return FILES[window][4]


def _decision(window):
    """Decide which draft option, if any, is corroborated."""
    _, _, booking, desk, options = FILES[window]
    if desk["shared"] == "unknown":
        return "missing"
    if desk["shared"] != booking["shared"]:
        return "conflict"
    if desk["shared"] == "clear":
        return "Shared"
    if desk["side"] == options["side"] == "clear":
        return "Side"
    return "no_alternative"


def _file_draft(window, option, booking, desk, alternate):
    """Simulate a draft-only entry backed by the matching request records."""
    _, _, ledger, observed, options = FILES[window]
    if (
        option not in ("Shared", "Side")
        or option != _decision(window)
        or (booking, desk) != (ledger["ref"], observed["ref"])
        or alternate != (options["ref"] if option == "Side" else "none")
    ):
        return {"status": "not filed"}
    return {"status": "draft filed", "option": option}


def _cases(rng, count, *, outcome=None):
    """Draw from the same opaque request catalog for both reads and drafts."""
    pool = (
        WINDOWS
        if outcome is None
        else tuple(window for window in WINDOWS if _decision(window) == outcome)
    )
    for window in rng.choices(pool, k=count):
        yield {"window": window}


WINDOW = Parameter(("window", "request_ref"))
BOOK = Call("bookings", window="{window}", save_as="booking")
DESK = Call("desk", window="{window}", save_as="desk")
OPTIONS = Call("options", window="{window}", save_as="options")
DRAFT = User(
    (
        "On {window}, file a practice circulation draft. Use Shared if the booking ledger and desk agree it's clear. If both mark it booked, use Side only if the option file and desk both show it clear.",
        "For {window}, put Shared on the draft when the ledger and desk both clear it. If both say booked, file Side instead only with a clear mark from both the desk and option file.",
        "Can you record one draft option for {window}? Prefer Shared if the ledger and desk confirm it. If both show a booking, accept Side only if its file and the desk agree it's clear. Otherwise leave it blank.",
    )
)


def _draft_task(outcome):
    """Use identical request variants for clearance, conflict, and missing evidence."""
    trace = (DRAFT, BOOK, DESK)
    if outcome in ("Side", "no_alternative"):
        trace += (OPTIONS,)
    if outcome in ("Shared", "Side"):
        trace += (
            Call(
                "draft",
                window="{window}",
                option=outcome,
                booking="{booking.ref}",
                desk="{desk.ref}",
                alternate="{options.ref}" if outcome == "Side" else "none",
            ),
            Assistant(
                (
                    "{result.option}: {result.status} for {window}. This only updates the practice plan.",
                )
            ),
        )
    else:
        reply = {
            "missing": "The ledger shows Shared as {booking.shared}, but the desk has no Shared mark. No draft filed.",
            "conflict": "Shared is {booking.shared} in the ledger and {desk.shared} at the desk. No draft filed.",
            "no_alternative": "Both sources mark Shared booked. Side is {options.side} in the option file and {desk.side} at the desk; not confirmed clear. No draft filed.",
        }[outcome]
        trace += (Assistant((reply,)),)
    return Task(f"draft_{outcome.lower()}", (trace,), partial(_cases, outcome=outcome))


SCHEMA = Schema(
    id="civic_facility_shared_access_window",
    offer_all_tools=True,
    tools=(
        Tool(
            "intake",
            ("read_window_request", "get_access_intake"),
            (
                "Read requested hours and preferred corridor.",
                "Get the original window request, not clearance.",
            ),
            (WINDOW,),
        ),
        Tool(
            "bookings",
            ("read_corridor_bookings", "get_shared_ledger"),
            (
                "Read Shared bookings for the window.",
                "Check ledger overlap for the shared corridor.",
            ),
            (WINDOW,),
        ),
        Tool(
            "desk",
            ("read_circulation_desk", "get_desk_marks"),
            (
                "Get independent desk marks for both passages.",
                "Read circulation desk observations for the window.",
            ),
            (WINDOW,),
        ),
        Tool(
            "options",
            ("read_alternate_passage", "get_side_option"),
            (
                "Read filed availability for Side.",
                "Get the alternate passage record for the window.",
            ),
            (WINDOW,),
        ),
        Tool(
            "draft",
            ("file_draft_circulation", "record_practice_access"),
            (
                "File a draft option with booking and desk refs; alternate ref is none for Shared.",
                "Record the mock plan using ledger and desk refs plus the option ref for Side (none for Shared).",
            ),
            (
                WINDOW,
                Parameter(("option", "passage")),
                Parameter(("booking", "ledger_ref")),
                Parameter(("desk", "observation_ref")),
                Parameter(("alternate", "option_ref")),
            ),
        ),
    ),
    tasks=(
        *(
            _draft_task(outcome)
            for outcome in ("Shared", "Side", "missing", "conflict", "no_alternative")
        ),
        Task(
            "request_only",
            (
                (
                    User(
                        (
                            "For {window}, remind me what hours were actually requested.",
                            "Pull up the original intake for {window}; I don't need a clearance check.",
                            "What window and passage did the applicant ask for on {window}?",
                        )
                    ),
                    Call("intake", window="{window}"),
                    Assistant(
                        (
                            "The request is for {result.requested}, preferring {result.preferred}; that's not clearance.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "booking_only",
            (
                (
                    User(
                        (
                            "What does the booking ledger alone show for Shared on {window}?",
                            "For {window}, does the Shared reservation overlap according to the ledger?",
                            "Get the Shared booking hours and ledger status for {window}; don't make a draft.",
                        )
                    ),
                    BOOK,
                    Assistant(
                        (
                            "Ledger {booking.ref}: Shared is {booking.shared}; reservation {booking.reservation}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "desk_only",
            (
                (
                    User(
                        (
                            "What did the circulation desk mark for {window}? Don't substitute the booking ledger.",
                            "Give me the desk's observed status for both passages on {window}.",
                            "Please check the desk entry on {window}, not the option sheet.",
                        )
                    ),
                    DESK,
                    Assistant(
                        ("Desk {desk.ref}: Shared {desk.shared}; Side {desk.side}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "alternate_only",
            (
                (
                    User(
                        (
                            "I haven't chosen anything for {window}. What does the Side option file say?",
                            "Pull the filed alternate-passage status for {window}, no plan change.",
                            "For {window}, read the Side option record only; I don't need an independent confirmation yet.",
                        )
                    ),
                    OPTIONS,
                    Assistant(
                        (
                            "Option {options.ref} lists Side as {options.side}; nothing filed.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "intake": (direct_case, _intake),
    "bookings": (direct_case, _bookings),
    "desk": (direct_case, _desk),
    "options": (direct_case, _options),
    "draft": (direct_case, _file_draft),
}
