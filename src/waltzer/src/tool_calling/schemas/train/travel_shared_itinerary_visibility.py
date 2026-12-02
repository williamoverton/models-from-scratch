"""Distinguish a trip owner's lodging record from views approved for named recipients."""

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


RECIPIENTS = ("Mina", "Orin", "Inez", "Paz", "Tavi", "Ruth", "Lev", "Sana")
PLANS = ("09:10 ferry", "10:45 coach", "16:20 train", "12:05 tram", "08:30 shuttle")
LODGINGS = (
    "Ivy Inn",
    "Bramble House",
    "Juniper Lodge",
    "Elm Court",
    "Rowan Guesthouse",
)
SCOPES = ("group-only", "include lodging", "denied")


def _build_trips():
    rng = Random(82913)
    trips = {}
    for number in rng.sample(range(100, 999), 240):
        plan, lodging = rng.choice(PLANS), rng.choice(LODGINGS)
        public = rng.choice(("listed", "withheld"))
        preference = rng.choice(("listed", "withheld"))
        grants = dict(zip(RECIPIENTS, rng.choices(SCOPES, k=len(RECIPIENTS))))
        trips[f"T{number}"] = (plan, lodging, public, preference, grants)
    return trips


TRIPS = _build_trips()


def _group(trip):
    plan, lodging, public, _, _ = TRIPS[trip]
    result = {"plan": plan, "lodging_visibility": public, "group_lodging": "not shown"}
    if public == "listed":
        result["group_lodging"] = lodging
    return result


def _private(trip):
    _, lodging, _, preference, _ = TRIPS[trip]
    return {"lodging": lodging, "group_preference": preference}


def _grant(trip, recipient):
    return {"scope": TRIPS[trip][4].get(recipient, "denied")}


def _stage(trip, recipient, scope):
    if scope not in SCOPES[:2] or _grant(trip, recipient)["scope"] != scope:
        return {"status": "not staged"}
    plan, lodging, _, _, _ = TRIPS[trip]
    packet = {"status": "staged locally", "recipient": recipient, "plan": plan}
    if scope == "include lodging":
        packet["lodging"] = lodging
    return packet


def _compare(preference, actual):
    return {"finding": "matches" if preference == actual else "differs"}


def _cases(scope=None):
    eligible = tuple(
        (trip, recipient)
        for trip, (_, _, _, _, grants) in TRIPS.items()
        for recipient, grant in grants.items()
        if scope is None or scope == grant
    )

    def generate(rng, count):
        for trip, recipient in rng.sample(eligible, count):
            yield {"trip": trip, "recipient": recipient}

    return generate


TRIP = Parameter(("trip", "itinerary_id"))
RECIPIENT = Parameter(("recipient", "member"))
GROUP = Call("group", save_as="shared", trip="{trip}")
PRIVATE = Call("private", save_as="owner", trip="{trip}")
GRANT = Call("grant", save_as="access", trip="{trip}", recipient="{recipient}")
STAGE = Call("stage", trip="{trip}", recipient="{recipient}", scope="{access.scope}")
APPROVED_PACKET = User(
    (
        "Stage a local packet for {recipient} on {trip}, but only if they're approved. Include lodging only if their specific grant allows it. Don't send anything.",
        "For {trip}, prepare a local copy for {recipient} at their approved scope. If there's no grant, don't make a copy.",
        "I'd like a draft itinerary for {recipient}, trip {trip}. Use only what their grant covers; if denied, leave it unstaged. No delivery.",
    )
)

SCHEMA = Schema(
    id="travel_shared_itinerary_visibility",
    offer_all_tools=True,
    tools=(
        Tool(
            "group",
            ("read_group_itinerary", "view_shared_plan"),
            (
                "Read the itinerary displayed to the travel group.",
                "See the group's plan and displayed lodging.",
            ),
            (TRIP,),
        ),
        Tool(
            "private",
            ("read_owner_lodging", "view_private_stay"),
            (
                "Read the owner's lodging and group visibility preference.",
                "Look up private lodging and its intended group visibility.",
            ),
            (TRIP,),
        ),
        Tool(
            "grant",
            ("read_recipient_grant", "check_trip_access"),
            (
                "Read a trip recipient's approved export scope.",
                "Check which itinerary fields this recipient can receive.",
            ),
            (TRIP, RECIPIENT),
        ),
        Tool(
            "stage",
            ("stage_recipient_packet", "draft_scoped_itinerary"),
            (
                "Stage a local itinerary for one approved recipient; group-only excludes lodging.",
                "Draft a recipient-scoped trip copy without sending it.",
            ),
            (TRIP, RECIPIENT, Parameter(("scope", "access_level"))),
        ),
        Tool(
            "compare",
            ("compare_group_visibility", "audit_lodging_display"),
            (
                "Compare expected and observed group lodging visibility.",
                "Check whether the group's display honors the owner's preference.",
            ),
            (Parameter(("preference", "intended")), Parameter(("actual", "observed"))),
        ),
    ),
    tasks=(
        Task(
            "authorized_group_only",
            (
                (
                    APPROVED_PACKET,
                    GRANT,
                    STAGE,
                    Assistant(
                        (
                            "{result.status} for {result.recipient}: {result.plan}, without lodging. Nothing was sent.",
                        )
                    ),
                ),
            ),
            _cases("group-only"),
        ),
        Task(
            "authorized_include_lodging",
            (
                (
                    APPROVED_PACKET,
                    GRANT,
                    STAGE,
                    Assistant(
                        (
                            "{result.status} for {result.recipient} with lodging, as their grant permits. Nothing was sent.",
                        )
                    ),
                ),
            ),
            _cases("include lodging"),
        ),
        Task(
            "denied_no_packet",
            (
                (
                    APPROVED_PACKET,
                    GRANT,
                    Assistant(
                        (
                            "{recipient} doesn't have an export grant for {trip}; I didn't stage a packet.",
                        )
                    ),
                ),
            ),
            _cases("denied"),
        ),
        Task(
            "read_group",
            (
                (
                    User(
                        (
                            "Show only what the group can see for {trip}.",
                            "How does {trip} look in the shared itinerary?",
                            "Check the group's view for {trip}, not my private notes.",
                        )
                    ),
                    GROUP,
                    Assistant(
                        (
                            "Group plan: {shared.plan}. Group lodging: {shared.group_lodging}.",
                        )
                    ),
                ),
            ),
            _cases(),
        ),
        Task(
            "read_private",
            (
                (
                    User(
                        (
                            "For {trip}, remind just me where I've booked to stay.",
                            "What's in my own lodging record for {trip}? Don't share it.",
                            "Check my private stay for {trip}, not the group itinerary.",
                        )
                    ),
                    PRIVATE,
                    Assistant(("Your private lodging record shows {owner.lodging}.",)),
                ),
            ),
            _cases(),
        ),
        Task(
            "check_only",
            (
                (
                    User(
                        (
                            "Can {recipient} receive lodging for {trip}? Check permission only.",
                            "Before I decide about a packet, what's {recipient}'s grant on {trip}?",
                            "Look up the export allowance for {recipient} on {trip}, but don't stage a copy.",
                        )
                    ),
                    GRANT,
                    Assistant(
                        (
                            "{recipient}'s export scope is {access.scope}. I didn't create a copy.",
                        )
                    ),
                ),
            ),
            _cases(),
        ),
        Task(
            "audit_group",
            (
                (
                    User(
                        (
                            "For {trip}, does the group display honor my lodging visibility preference?",
                            "Compare what the group sees about lodging on {trip} with what I set.",
                            "Audit {trip}'s shared lodging visibility against my private setting; fix nothing.",
                        )
                    ),
                    PRIVATE,
                    GROUP,
                    Call(
                        "compare",
                        preference="{owner.group_preference}",
                        actual="{shared.lodging_visibility}",
                    ),
                    Assistant(
                        (
                            "You set {owner.group_preference}; the group shows {shared.lodging_visibility}. The display {result.finding}.",
                        )
                    ),
                ),
            ),
            _cases(),
        ),
    ),
)

SIMULATIONS = {
    "group": (direct_case, _group),
    "private": (direct_case, _private),
    "grant": (direct_case, _grant),
    "stage": (direct_case, _stage),
    "compare": (direct_case, _compare),
}
