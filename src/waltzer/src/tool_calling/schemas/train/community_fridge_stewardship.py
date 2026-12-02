"""Work with published fridge policies, shelf maps, and volunteer pickup slots."""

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


_CATEGORIES = ("whole fruit", "sealed yogurt", "homemade soup", "sealed bread")
# Shelf assignments are a layout record, not a donation acceptance decision.
_FRIDGES = {
    "Elm Court": (
        ("produce crate", "blue cooler shelf", "no assigned zone", "bread rack"),
        (
            "listed as accepted",
            "listed as accepted",
            "not accepted",
            "ask the steward first",
        ),
        {"Monday": {"09:00": 2, "16:00": 0}, "Wednesday": {"16:00": 1}},
    ),
    "Quay Hall": (
        ("green bin", "bottom cooler shelf", "no assigned zone", "bread rack"),
        (
            "listed as accepted",
            "ask the steward first",
            "not accepted",
            "listed as accepted",
        ),
        {"Monday": {"16:00": 1}, "Wednesday": {"09:00": 0, "16:00": 1}},
    ),
    "Park Steps": (
        ("porch basket", "no assigned zone", "no assigned zone", "side rack"),
        ("listed as accepted", "not accepted", "not accepted", "listed as accepted"),
        {"Monday": {"09:00": 0}, "Friday": {"16:00": 2}},
    ),
}
_DONATIONS = {
    "Box A16": "whole fruit",
    "Box L28": "sealed yogurt",
    "Box P43": "homemade soup",
    "Box T71": "sealed bread",
}


def _category_cases(rng, count):
    """Supply the same fridge and donation categories for policy and layout."""
    for _ in range(count):
        yield {
            "fridge": rng.choice(tuple(_FRIDGES)),
            "category": rng.choice(_CATEGORIES),
        }


def _pickup_cases(rng, count):
    """Mix available slots, full slots, and times not listed at a site."""
    for _ in range(count):
        yield {
            "fridge": rng.choice(tuple(_FRIDGES)),
            "day": rng.choice(("Monday", "Wednesday", "Friday")),
            "time": rng.choice(("09:00", "16:00")),
        }


def _box_cases(rng, count):
    """Sample manifested boxes independently of their intended destination."""
    for _ in range(count):
        yield {
            "fridge": rng.choice(tuple(_FRIDGES)),
            "box": rng.choice(tuple(_DONATIONS)),
        }


def _zone(fridge, category):
    """Read the posted shelf assignment, not an approval to stock it."""
    return _FRIDGES[fridge][0][_CATEGORIES.index(category)]


def _policy(fridge, category):
    """Read the site's published donation category rule."""
    return _FRIDGES[fridge][1][_CATEGORIES.index(category)]


def _intake_card(box):
    """Return the category declared on the box's donation card."""
    return {"category": _DONATIONS[box]}


def _pickup_times(fridge, day):
    """List open times from the volunteer pickup roster."""
    slots = _FRIDGES[fridge][2].get(day, {})
    open_times = [time for time, spaces in slots.items() if spaces]
    return ", ".join(open_times) if open_times else "no openings"


def _reserve(fridge, day, time):
    """Simulate reserving one volunteer pickup at the requested time."""
    spaces = _FRIDGES[fridge][2].get(day, {}).get(time)
    if spaces is None:
        return "No pickup is scheduled at that time. Nothing was reserved."
    if not spaces:
        return "That pickup is full. Nothing was reserved."
    return f"One pickup reserved: {fridge}, {day} at {time}."


_FRIDGE = Parameter(("fridge", "site", "pantry"))
_CATEGORY = Parameter(("category", "donation_type", "item_group"))
_BOX = Parameter(("box", "intake_id", "crate_ref"))
_DAY = Parameter(("day", "weekday", "pickup_day"))

SCHEMA = Schema(
    id="community_fridge_stewardship",
    tools=(
        Tool(
            "zone",
            ("find_storage_zone", "read_fridge_map", "get_shelf_assignment"),
            (
                "Read the posted storage zone for a category.",
                "Find where a category goes on the shelf map.",
                "Fetch a category's designated spot; not an acceptance rule.",
            ),
            (_FRIDGE, _CATEGORY),
        ),
        Tool(
            "policy",
            ("read_donation_rule", "fetch_acceptance_policy", "lookup_posted_category"),
            (
                "Read the published acceptance rule for a donation category.",
                "Find the site's posted intake policy.",
                "Report category acceptance, not the condition of the food.",
            ),
            (_FRIDGE, _CATEGORY),
        ),
        Tool(
            "card",
            ("read_box_card", "lookup_intake_manifest", "get_declared_contents"),
            (
                "Read the category written on an intake card.",
                "Find a donation box's declared category.",
                "Fetch the category from a box record.",
            ),
            (_BOX,),
        ),
        Tool(
            "times",
            ("list_pickup_openings", "read_volunteer_slots", "find_open_collections"),
            (
                "List open pickup times without reserving.",
                "Find openings in the pickup roster for a day.",
                "Show available times for volunteer collection.",
            ),
            (_FRIDGE, _DAY),
        ),
        Tool(
            "reserve",
            ("book_pickup_time", "reserve_collection", "claim_volunteer_slot"),
            (
                "Reserve one pickup at the requested time.",
                "Claim a specific volunteer pickup slot.",
                "Book a listed pickup if it has space.",
            ),
            (_FRIDGE, _DAY, Parameter(("time", "start", "window"))),
        ),
    ),
    tasks=(
        Task(
            "locate_zone",
            (
                (
                    User(
                        (
                            "Where on the {fridge} shelf map does {category} go?",
                            "Which spot is marked for {category} at {fridge}?",
                            "I'm printing shelf signs for {fridge}. What's the designated place for {category}?",
                        )
                    ),
                    Call("zone", fridge="{fridge}", category="{category}"),
                    Assistant(("The posted map lists: {result}.",)),
                ),
            ),
            _category_cases,
        ),
        Task(
            "read_acceptance",
            (
                (
                    User(
                        (
                            "What does the {fridge} donation notice say about taking {category}?",
                            "Does the posted policy at {fridge} list {category} as accepted?",
                            "Before someone brings {category} to {fridge}, what intake rule should I quote?",
                        )
                    ),
                    Call("policy", fridge="{fridge}", category="{category}"),
                    Assistant(
                        (
                            "For {category}, {fridge}'s posted policy says: {result}.",
                            "The rule at {fridge} for {category}: {result}.",
                        )
                    ),
                ),
            ),
            _category_cases,
        ),
        Task(
            "read_donation_card",
            (
                (
                    User(
                        (
                            "What donation category is written on the card for {box}?",
                            "I have {box} but can't see its card. What is it listed as?",
                            "Before I sort {box}, tell me what the intake record calls its contents.",
                        )
                    ),
                    Call("card", box="{box}"),
                    Assistant(("{box} is declared as {result.category}.",)),
                ),
            ),
            _box_cases,
        ),
        Task(
            "show_pickup_options",
            (
                (
                    User(
                        (
                            "What pickup times are still open at {fridge} on {day}?",
                            "I'm free on {day}. When could I do a collection at {fridge}?",
                            "Show me when volunteers can collect from {fridge} on {day}; don't book yet.",
                        )
                    ),
                    Call("times", fridge="{fridge}", day="{day}"),
                    Assistant(("{fridge}, {day}: {result}.",)),
                ),
            ),
            _pickup_cases,
        ),
        Task(
            "reserve_pickup",
            (
                (
                    User(
                        (
                            "Put me down for a pickup at {fridge} on {day} at {time} if it's open.",
                            "I'd like to take the {time} collection at {fridge} on {day}. Please sign me up.",
                            "Hold a volunteer pickup spot for me at {fridge}, {day} at {time}.",
                        )
                    ),
                    Call("reserve", fridge="{fridge}", day="{day}", time="{time}"),
                    Assistant(("{result}",)),
                ),
            ),
            _pickup_cases,
        ),
        Task(
            "match_card_to_policy",
            (
                (
                    User(
                        (
                            "Does {fridge} list the category on {box}'s card as accepted?",
                            "Read the card on {box} and check what {fridge}'s rules say about that category.",
                            "I'm routing {box} to {fridge}. What's the posted rule for the category it declares?",
                        )
                    ),
                    Call("card", save_as="card", box="{box}"),
                    Call("policy", fridge="{fridge}", category="{card.category}"),
                    Assistant(
                        (
                            "{box} declares {card.category}. {fridge}'s posted rule: {result}."
                            " This doesn't assess the condition of the food.",
                        )
                    ),
                ),
            ),
            _box_cases,
        ),
    ),
)

SIMULATIONS = {
    "zone": (direct_case, _zone),
    "policy": (direct_case, _policy),
    "card": (direct_case, _intake_card),
    "times": (direct_case, _pickup_times),
    "reserve": (direct_case, _reserve),
}
