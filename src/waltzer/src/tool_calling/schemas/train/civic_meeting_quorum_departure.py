"""Assess fictional quorum from item rolls, not estimated departure times."""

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


ALTERNATES = ("none", "certified seated", "guest seated", "certified not seated")


def _rule(meeting):
    seats = Random(f"quorum/seats/{meeting}").choice((5, 7))
    return {
        "seats": seats,
        "needed": seats // 2 + 1,
        "rule": "One per seat: present principal or certified seated alternate for an absent principal. Use that item's roll, not estimated times.",
    }


def _roll(meeting, item):
    rng = Random(f"quorum/roll/{meeting}/{item}")
    return [
        (
            rng.choice(("present", "present", "absent", "unclear")),
            rng.choice(ALTERNATES),
        )
        for _ in range(_rule(meeting)["seats"])
    ]


def _attendance(meeting, item):
    return {
        "roll": "; ".join(
            f"{seat}: {principal}/{alternate}"
            for seat, (principal, alternate) in enumerate(_roll(meeting, item), 1)
        )
    }


def _seat_status(meeting, item, seat):
    roll = _roll(meeting, item)
    seat_number = int(seat)
    if not 1 <= seat_number <= len(roll):
        raise ValueError(
            f"Seat number must be between 1 and {len(roll)}: {seat_number}"
        )
    principal, alternate = roll[seat_number - 1]
    if alternate != "certified seated" or principal == "present":
        covers = "no"
    elif principal == "absent":
        covers = "yes"
    else:
        covers = "only if principal was absent"
    return {"principal": principal, "alternate": alternate, "covers": covers}


def _count(meeting, item):
    roll = _roll(meeting, item)
    principals = sum(p == "present" for p, _ in roll)
    substitutes = sum(p == "absent" and a == "certified seated" for p, a in roll)
    # With a certified seated alternate, an unclear principal still leaves one occupied seat.
    either = sum(p == "unclear" and a == "certified seated" for p, a in roll)
    low = principals + substitutes + either
    high = principals + substitutes + sum(p == "unclear" for p, _ in roll)
    needed = _rule(meeting)["needed"]
    return {
        "min": low,
        "max": high,
        "need": needed,
        "substitutes": substitutes,
        "status": "met"
        if low >= needed
        else "short"
        if high < needed
        else "unresolved",
    }


def _check_chair(meeting, item, expected):
    # The chair's separately issued sheet can disagree with the roll assessment.
    posted = Random(f"quorum/chair/{meeting}/{item}").choice(
        ("met", "short", "unresolved")
    )
    return {"posted": posted, "check": "match" if posted == expected else "mismatch"}


def _cases(rng, count):
    for _ in range(count):
        meeting = f"M{rng.randrange(10000, 99999)}"
        index = rng.randrange(2, 8)
        yield {
            "meeting": meeting,
            "item": f"A{index}",
            "next_item": f"A{index + 1}",
            "seat": str(rng.randint(1, _rule(meeting)["seats"])),
            "estimate": rng.choice(
                ("around six", "just before the break", "sometime after roll call")
            ),
        }


MEETING = Parameter(("meeting", "session"))
ITEM = Parameter(("item", "agenda_entry"))
ASSESS = Call("count", save_as="assessment", meeting="{meeting}", item="{item}")
SCHEMA = Schema(
    id="civic_meeting_quorum_departure",
    offer_all_tools=True,
    tools=(
        Tool(
            "rule",
            ("get_quorum_rule", "read_seat_threshold"),
            (
                "Read the session's quorum threshold and alternate rule.",
                "Get governing seat requirements, not attendance.",
            ),
            (MEETING,),
        ),
        Tool(
            "attendance",
            ("read_item_roll", "list_agenda_attendance"),
            (
                "Show principal and alternate attendance for an agenda item.",
                "Read the raw per-seat roll for one item.",
            ),
            (MEETING, ITEM),
        ),
        Tool(
            "seat",
            ("check_alternate_seat", "read_substitute_eligibility"),
            (
                "Check whether an alternate covers a specific seat at one item.",
                "Read the principal and alternate evidence for one seat.",
            ),
            (MEETING, ITEM, Parameter(("seat", "seat_number"))),
        ),
        Tool(
            "count",
            ("assess_item_quorum", "compute_seat_range"),
            (
                "Compute quorum and the count range from one agenda item's roll.",
                "Count eligible seats and report if missing evidence could change quorum.",
            ),
            (MEETING, ITEM),
        ),
        Tool(
            "chair",
            ("compare_chair_quorum", "check_posted_quorum"),
            (
                "Compare the independent chair sheet to the expected item status.",
                "Read the posted finding and compare to met, short or unresolved.",
            ),
            (MEETING, ITEM, Parameter(("expected", "roll_status"))),
        ),
    ),
    tasks=(
        Task(
            "explain_standard",
            (
                (
                    User(
                        (
                            "What quorum threshold and substitute rule apply to {meeting}?",
                            "For {meeting}, how many seats do we need and when does an alternate count?",
                            "Read {meeting}'s quorum rule only; I'm not asking who attended.",
                        )
                    ),
                    Call("rule", meeting="{meeting}"),
                    Assistant(
                        (
                            "{result.needed} of {result.seats} seats are needed. {result.rule}",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_roll",
            (
                (
                    User(
                        (
                            "Show the raw attendance roll for {meeting} item {item}; no quorum conclusion.",
                            "Who was recorded at each seat on {item} in {meeting}, alternates included?",
                            "Pull {meeting}'s principal and alternate entries for {item} only.",
                        )
                    ),
                    Call("attendance", meeting="{meeting}", item="{item}"),
                    Assistant(("Principal/alternate roll for {item}: {result.roll}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_substitute",
            (
                (
                    User(
                        (
                            "Does the alternate cover seat {seat} at {meeting} item {item}?",
                            "On {item} in {meeting}, check if the substitute can count for seat {seat}.",
                            "For seat {seat} at {meeting}/{item}, give me the eligibility finding and evidence.",
                        )
                    ),
                    Call("seat", meeting="{meeting}", item="{item}", seat="{seat}"),
                    Assistant(
                        (
                            "Principal: {result.principal}; alternate: {result.alternate}. Covers the seat: {result.covers}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "assess_after_departure_report",
            (
                (
                    User(
                        (
                            "Someone remembers a departure {estimate}. Was quorum documented for {meeting} item {item}? Use the item roll.",
                            "I heard someone left {estimate}. Count eligible seats on {item} in {meeting} without assuming when they left.",
                            "Review {meeting}/{item} for quorum. The only time anyone gave me was '{estimate}'; don't treat it as exact.",
                        )
                    ),
                    ASSESS,
                    Assistant(
                        (
                            "The roll supports {assessment.min}–{assessment.max} occupied seats, including {assessment.substitutes} confirmed substitute seats. Need {assessment.need}: {assessment.status}. The estimate was not used.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "compare_items",
            (
                (
                    User(
                        (
                            "Assess {meeting}'s quorum separately for {item} and {next_item}. Don't carry attendance forward.",
                            "Give me the seat range at {item} and again at {next_item} in {meeting}.",
                            "At {meeting}, what were the separate quorum findings for agenda items {item} and {next_item}?",
                        )
                    ),
                    ASSESS,
                    Call("count", meeting="{meeting}", item="{next_item}"),
                    Assistant(
                        (
                            "Need {assessment.need}. {item}: {assessment.min}–{assessment.max}, {assessment.status}; {next_item}: {result.min}–{result.max}, {result.status}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "verify_chair_sheet",
            (
                (
                    User(
                        (
                            "Does the chair's quorum sheet for {meeting}/{item} agree with a fresh item-roll assessment?",
                            "Compare the posted claim about quorum to the attendance count for {item} in {meeting}.",
                            "Cross-check {meeting} item {item}: chair sheet versus seat evidence. Don't reconcile the record.",
                        )
                    ),
                    ASSESS,
                    Call(
                        "chair",
                        meeting="{meeting}",
                        item="{item}",
                        expected="{assessment.status}",
                    ),
                    Assistant(
                        (
                            "Item roll: {assessment.status}; chair sheet: {result.posted}. Comparison: {result.check}. I left the record unchanged.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "decline_time_only_amendment",
            (
                (
                    User(
                        (
                            "Can you mark {meeting}/{item} short on quorum? My only evidence is that someone left {estimate}.",
                            "For {item} in {meeting}, change the quorum record based just on someone leaving {estimate}.",
                            "I don't have an item roll for {meeting} item {item}; is an estimate of '{estimate}' enough to mark it short?",
                        )
                    ),
                    Call("rule", meeting="{meeting}"),
                    Assistant(
                        (
                            "I can't mark {item} short from an estimated departure. {result.rule} I made no change.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "rule": (direct_case, _rule),
    "attendance": (direct_case, _attendance),
    "seat": (direct_case, _seat_status),
    "count": (direct_case, _count),
    "chair": (direct_case, _check_chair),
}
