"""Keep access requirements hard and leave competing seating preferences visible."""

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


NAMES = ("Alcove", "Birch", "Cove", "Deck", "Elm", "Loft", "Nook", "Porch")


def _rooms():
    rng = Random(76318)
    for number in rng.sample(range(10000, 99000), 360):
        names = rng.sample(NAMES, 4)
        # Two layouts trade quiet for view, a third may dominate, and a stair route has tempting scores.
        quiet, view = rng.randint(8, 9), rng.randint(8, 9)
        widths = rng.sample((84, 88, 92, 96, 100, 104), 4)
        seats = [
            rng.randint(6, 8),
            rng.randint(6, 8),
            rng.randint(4, 8),
            rng.randint(6, 9),
        ]
        scores = (
            (quiet, rng.randint(2, 4)),
            (rng.randint(2, 4), view),
            (rng.choice((3, 5, 10)), rng.choice((3, 5, 10))),
            (10, 10),
        )
        cards = tuple(
            (name, seat, width, route, q, v)
            for name, seat, width, route, (q, v) in zip(
                names, seats, widths, ("flat", "flat", "flat", "stairs"), scores
            )
        )
        memo = rng.choice(
            (
                "quiet first",
                "view first",
                "quiet and view unranked",
                "no preference recorded",
            )
        )
        yield f"S{number}", (cards, memo)


ROOMS = dict(_rooms())


def _map(session):
    return {"cards": "; ".join(":".join(map(str, card)) for card in ROOMS[session][0])}


def _memo(session):
    return {"priority": ROOMS[session][1]}


def _access(seats, width, route, party, minimum):
    failures = []
    if int(seats) < int(party):
        failures.append("too few seats")
    if int(width) < int(minimum):
        failures.append("route too narrow")
    if route != "flat":
        failures.append("route has stairs")
    return {"finding": ", ".join(failures) or "all hard requirements met"}


def _front(cards, party, minimum):
    eligible = []
    for card in cards.split("; "):
        name, seats, width, route, quiet, view = card.split(":")
        if (
            _access(seats, width, route, party, minimum)["finding"]
            == "all hard requirements met"
        ):
            eligible.append((name, int(quiet), int(view)))
    front = [
        (name, quiet, view)
        for name, quiet, view in eligible
        if not any(
            q >= quiet and v >= view and (q > quiet or v > view) for _, q, v in eligible
        )
    ]
    return {
        "front": "; ".join(f"{name} (quiet {q}, view {v})" for name, q, v in front)
        or "none"
    }


def _verify(session, layout, walk):
    surveyed = next(
        width for name, _, width, _, _, _ in ROOMS[session][0] if name == layout
    )
    measured = int(walk)
    return {
        "survey": surveyed,
        "tape": measured,
        "comparison": "agree" if measured == surveyed else "differ",
    }


def _cases(rng, count):
    for session in rng.sample(tuple(ROOMS), count):
        cards, _ = ROOMS[session]
        layout, seats, width, route, _, _ = rng.choice(cards)
        yield {
            "session": session,
            "layout": layout,
            "seats": seats,
            "width": width,
            "route": route,
            "walk": width + rng.choice((-8, -4, 0, 0, 4, 8)),
            "party": rng.randint(5, 8),
            "minimum": rng.choice((84, 88, 92, 96, 100, 104)),
        }


SESSION = Parameter(("session", "seating_ref"))
PARTY = Parameter(("party", "guest_count"))
MINIMUM = Parameter(("minimum", "min_clear_cm"))
MAP = Call("map", session="{session}")
CARDS = "Cards (layout:seats:clear cm:route:quiet:view): {result.cards}."

SCHEMA = Schema(
    id="club_seating_preference_tradeoffs",
    offer_all_tools=True,
    tools=(
        Tool(
            "map",
            ("read_layout_cards", "seating_survey"),
            (
                "Read layout cards: name:seats:cm:route:quiet:view.",
                "Get surveyed routes, capacities and preference scores.",
            ),
            (SESSION,),
        ),
        Tool(
            "memo",
            ("read_seating_preferences", "club_seating_memo"),
            (
                "Read the club's recorded soft priority.",
                "Find any saved ranking of quiet and view.",
            ),
            (SESSION,),
        ),
        Tool(
            "access",
            ("check_hard_access", "screen_seating_constraints"),
            (
                "Test seat count, clear width and flat route.",
                "Check only hard constraints; route is flat or stairs.",
            ),
            (
                Parameter(("seats", "capacity")),
                Parameter(("width", "clear_cm")),
                Parameter(("route", "route_type")),
                PARTY,
                MINIMUM,
            ),
        ),
        Tool(
            "front",
            ("pareto_seating_options", "nondominated_layouts"),
            (
                "From layout cards, filter hard requirements then retain the quiet/view Pareto front.",
                "Filter for flat access, seats and width; discard layouts worse on one score and no better on the other.",
            ),
            (Parameter(("cards", "layout_cards")), PARTY, MINIMUM),
        ),
        Tool(
            "verify",
            ("compare_route_measurements", "verify_survey_width"),
            (
                "Compare surveyed route width with an independent tape reading in cm.",
                "Check whether the new width measurement agrees with the room survey.",
            ),
            (
                SESSION,
                Parameter(("layout", "layout_name")),
                Parameter(("walk", "tape_cm")),
            ),
        ),
    ),
    tasks=(
        Task(
            "survey",
            (
                (
                    User(
                        (
                            "Read the layout cards for {session}; don't pick seats.",
                            "What's in the seating survey for {session}? Include access and both scores.",
                            "Pull up the surveyed layouts for {session}, not a recommendation.",
                        )
                    ),
                    MAP,
                    Assistant((CARDS,)),
                ),
            ),
            _cases,
        ),
        Task(
            "saved_preferences",
            (
                (
                    User(
                        (
                            "What priority did the club record for {session}: quiet or view?",
                            "Look at {session}'s preference memo, not the room survey. Did we rank quiet vs view?",
                            "Read the saved seating preference for {session}; don't infer it from the scores.",
                        )
                    ),
                    Call("memo", session="{session}"),
                    Assistant(("Preference memo: {result.priority}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "hard_screen",
            (
                (
                    User(
                        (
                            "{layout} has {seats} seats and a {route} route, {width} cm clear. We need {party} seats, a flat route and at least {minimum} cm. Does it qualify?",
                            "Check access only: candidate seats {seats}, route {route}, clearance {width} cm. Required: {party} seats, flat route, {minimum} cm minimum.",
                            "Can {layout} serve {party} on a flat route at least {minimum} cm wide? The card says {seats} seats, {width} cm clear, route {route}.",
                        )
                    ),
                    Call(
                        "access",
                        seats="{seats}",
                        width="{width}",
                        route="{route}",
                        party="{party}",
                        minimum="{minimum}",
                    ),
                    Assistant(("Hard-access check: {result.finding}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "unranked_options",
            (
                (
                    User(
                        (
                            "From {session}'s survey, show the Pareto layouts: {party} seats, flat access, at least {minimum} cm. Quiet and view both higher is better; don't rank them or book.",
                            "For {session}, we need {party} seats and flat access at least {minimum} cm wide. Drop any layout with an eligible rival that's at least as good on both quiet and view and better on one. No booking.",
                            "Use {session}'s layout cards. Hard limits: {party} seats, flat access, {minimum} cm clear minimum. Keep all nondominated quiet/view scores, higher better. No booking.",
                        )
                    ),
                    MAP,
                    Call(
                        "front",
                        save_as="options",
                        cards="{result.cards}",
                        party="{party}",
                        minimum="{minimum}",
                    ),
                    Assistant(
                        (
                            "Eligible Pareto alternatives: {options.front}. No seating selected.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "tape_check",
            (
                (
                    User(
                        (
                            "At {session}, I got {walk} cm on {layout}'s route. Does the survey agree?",
                            "Compare my independent {walk} cm tape reading for {layout} at {session} with the survey.",
                            "Verify the clear width shown for {layout} at {session}; my walkthrough measured {walk} cm. Just flag any discrepancy.",
                        )
                    ),
                    Call(
                        "verify", session="{session}", layout="{layout}", walk="{walk}"
                    ),
                    Assistant(
                        (
                            "Survey: {result.survey} cm. Tape: {result.tape} cm. The readings {result.comparison}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "await_access_requirement",
            (
                (
                    User(
                        (
                            "Read the options for {session}. We need flat access, but I don't know the required clear width yet. Don't assign a layout.",
                            "We haven't confirmed the minimum clear width for {session}. Pull up the layout cards but hold off on choosing.",
                            "For {session}, show the survey only. The minimum route clearance is still unknown, so don't sign off on access.",
                        )
                    ),
                    MAP,
                    Assistant(
                        (
                            CARDS
                            + " Confirm the required clearance before selecting a layout.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "map": (direct_case, _map),
    "memo": (direct_case, _memo),
    "access": (direct_case, _access),
    "front": (direct_case, _front),
    "verify": (direct_case, _verify),
}
