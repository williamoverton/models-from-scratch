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


TICKETS = {
    "RC-104": "canvas tote",
    "RC-118": "oak stool",
    "RC-127": "wind-up clock",
    "RC-139": "wool cardigan",
    "RC-146": "wooden picture frame",
    "RC-152": "quartz wall clock",
    "RC-163": "bicycle basket bracket",
    "RC-171": "denim jacket",
    "RC-185": "step-through bicycle",
}
BENCHES = {
    "canvas tote": "textiles",
    "oak stool": "woodwork",
    "wind-up clock": "mechanical clocks",
    "wool cardigan": "textiles",
    "wooden picture frame": "woodwork",
    "quartz wall clock": "battery clocks",
    "bicycle basket bracket": "bicycles",
    "denim jacket": "textiles",
    "step-through bicycle": "bicycles",
}
UNCLEAR = {
    "wall clock": "is it wind-up or battery-powered",
    "storage box": "is the box made of wood or fabric",
    "basket": "is this a bicycle-mounted basket or a basket with a fabric body",
}
VOLUNTEERS = {
    "Dee": ("textiles", "bicycles"),
    "Samir": ("woodwork",),
    "Ruth": ("battery clocks", "mechanical clocks"),
    "Ivo": ("bicycles",),
    "Mai": ("textiles", "woodwork"),
    "Ada": ("mechanical clocks",),
}
SLOTS = {"Saturday": ("Sat 10:00", "Sat 11:00"), "Sunday": ("Sun 13:00", "Sun 14:00")}
OPENINGS = {
    "Dee": ("Sat 11:00", "Sun 13:00"),
    "Samir": ("Sat 10:00", "Sat 11:00"),
    "Ruth": ("Sun 13:00", "Sun 14:00"),
    "Ivo": ("Sat 10:00", "Sun 14:00"),
    "Mai": ("Sat 11:00", "Sun 14:00"),
    "Ada": ("Sat 11:00",),
}
BOOKINGS = {"RC-139": "Dee, Sat 10:00", "RC-146": "Samir, Sun 13:00"}


def cases(rng, count):
    """Sample repair intake, volunteer, and time combinations with near misses."""
    for _ in range(count):
        ticket, item = rng.choice(tuple(TICKETS.items()))
        bench = BENCHES[item]
        eligible = tuple(
            name for name, benches in VOLUNTEERS.items() if bench in benches
        )
        volunteer = rng.choice(eligible if rng.randrange(3) else tuple(VOLUNTEERS))
        day = rng.choice(tuple(SLOTS))
        yield {
            "ticket": ticket,
            "item": item,
            "bench": bench,
            "volunteer": volunteer,
            "day": day,
            "slot": rng.choice(SLOTS[day]),
        }


def available_cases(rng, count):
    """Draw workflows scoped to an authorized booking with an open shift."""
    for _ in range(count):
        ticket, item = rng.choice(
            tuple(entry for entry in TICKETS.items() if entry[0] not in BOOKINGS)
        )
        volunteer = rng.choice(
            tuple(
                name for name, benches in VOLUNTEERS.items() if BENCHES[item] in benches
            )
        )
        day = rng.choice(
            tuple(
                day
                for day, slots in SLOTS.items()
                if any(slot in OPENINGS[volunteer] for slot in slots)
            )
        )
        yield {"ticket": ticket, "item": item, "volunteer": volunteer, "day": day}


def unclear_cases(rng, count):
    """Sample descriptions that do not uniquely identify an intake specialty."""
    for _ in range(count):
        yield {"item": rng.choice(tuple(UNCLEAR))}


def specialty(item):
    """Route an item description or report the detail required to choose a bench."""
    if item in UNCLEAR:
        return {"needed": UNCLEAR[item]}
    return {"bench": BENCHES[item]}


def eligibility(volunteer, bench):
    """Read the volunteer's approved intake specialties, independent of scheduling."""
    return "eligible" if bench in VOLUNTEERS[volunteer] else "not eligible"


def availability(volunteer, day):
    """Return the earliest currently open slot in the requested day."""
    return {
        "slot": next(
            (slot for slot in SLOTS[day] if slot in OPENINGS[volunteer]), "no open slot"
        )
    }


def booking_record(ticket):
    """Read any existing booking for the intake ticket."""
    return BOOKINGS.get(ticket, "not booked")


def book(ticket, volunteer, slot):
    """Book a specific intake slot only if the volunteer and time qualify."""
    if ticket in BOOKINGS:
        return f"{ticket} is already booked: {BOOKINGS[ticket]}. No change made."
    bench = BENCHES[TICKETS[ticket]]
    if bench not in VOLUNTEERS[volunteer]:
        return f"Not booked: {volunteer} isn't cleared for {bench} intake."
    if slot not in OPENINGS[volunteer]:
        return f"Not booked: {volunteer} has no opening at {slot}."
    return f"Booked {ticket} with {volunteer} at {slot} for {bench} intake."


ITEM = Parameter(("item", "intake_item", "item_description"))
VOLUNTEER = Parameter(("volunteer", "helper", "staff_name"))
TICKET = Parameter(("ticket", "intake_ref", "request_id"))

SCHEMA = Schema(
    id="repair_cafe_intake",
    tools=(
        Tool(
            "specialty",
            ("match_repair_bench", "route_item_specialty", "lookup_intake_category"),
            (
                "Identify the intake specialty or required detail from an item description.",
                "Find the right bench for a described item, or identify what is ambiguous.",
            ),
            (ITEM,),
        ),
        Tool(
            "eligibility",
            (
                "check_volunteer_clearance",
                "verify_bench_eligibility",
                "read_helper_specialties",
            ),
            (
                "Check whether a named volunteer is approved for an intake specialty.",
                "Match the volunteer's approved benches against a specialty.",
            ),
            (VOLUNTEER, Parameter(("bench", "specialty", "desk_category"))),
        ),
        Tool(
            "availability",
            (
                "find_first_volunteer_slot",
                "read_day_opening",
                "lookup_volunteer_schedule",
            ),
            (
                "Read a volunteer's earliest open intake time for a day.",
                "Find the first free time on the named helper's schedule.",
            ),
            (VOLUNTEER, Parameter(("day", "workshop_day", "service_day"))),
        ),
        Tool(
            "status",
            ("read_intake_booking", "lookup_appointment_record", "get_ticket_schedule"),
            (
                "Read the existing appointment for a ticket without changing it.",
                "Find out whether the intake is already booked, and with whom and when.",
            ),
            (TICKET,),
        ),
        Tool(
            "book",
            ("book_repair_intake", "reserve_cafe_appointment", "assign_intake_slot"),
            (
                "Book a ticket with a named volunteer in an exact open slot if eligible.",
                "Reserve an intake appointment after checking volunteer clearance and availability.",
            ),
            (TICKET, VOLUNTEER, Parameter(("slot", "appointment_time", "opening"))),
        ),
    ),
    tasks=(
        Task(
            "bench_assignment",
            (
                (
                    User(
                        (
                            "Which repair table would handle a {item}?",
                            "Can you tell me the right intake specialty for a {item}? No appointment yet.",
                            "I'm bringing a {item}. Where should I take it at check-in?",
                        )
                    ),
                    Call("specialty", item="{item}"),
                    Assistant(("Bring the {item} to the {result.bench} bench.",)),
                ),
            ),
            cases,
        ),
        Task(
            "volunteer_clearance",
            (
                (
                    User(
                        (
                            "Is {volunteer} approved to take {bench} intakes?",
                            "Before I look at times, tell me whether {volunteer} is cleared for the {bench} table.",
                            "Can {volunteer} be assigned to {bench} intake? I only need their eligibility.",
                        )
                    ),
                    Call("eligibility", volunteer="{volunteer}", bench="{bench}"),
                    Assistant(("{volunteer} is {result} for {bench} intake.",)),
                ),
            ),
            cases,
        ),
        Task(
            "volunteer_opening",
            (
                (
                    User(
                        (
                            "When is {volunteer} first free on {day}? Don't take the slot.",
                            "On {day}, what is the earliest intake time still open with {volunteer}?",
                            "Just check {volunteer}'s earliest opening for {day}; I am not ready to book.",
                        )
                    ),
                    Call("availability", volunteer="{volunteer}", day="{day}"),
                    Assistant(
                        ("Earliest opening with {volunteer} on {day}: {result.slot}.",)
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "appointment_status",
            (
                (
                    User(
                        (
                            "Is there an appointment already attached to {ticket}?",
                            "Can you check when {ticket} is booked and who has it, if anyone?",
                            "Look up the existing appointment for {ticket}; don't make or move one.",
                        )
                    ),
                    Call("status", ticket="{ticket}"),
                    Assistant(("{ticket}: {result}.",)),
                ),
            ),
            cases,
        ),
        Task(
            "exact_booking",
            (
                (
                    User(
                        (
                            "Book {ticket} with {volunteer} at {slot}, if they can take it.",
                            "Can you reserve {volunteer}'s {slot} appointment for {ticket}? No substitutions.",
                            "Please put {ticket} down for {slot} with {volunteer}. Tell me if it can't be booked.",
                        )
                    ),
                    Call(
                        "book",
                        ticket="{ticket}",
                        volunteer="{volunteer}",
                        slot="{slot}",
                    ),
                    Assistant(("{result}",)),
                ),
            ),
            cases,
        ),
        Task(
            "earliest_booking",
            (
                (
                    User(
                        (
                            "Put {ticket} in the first opening with {volunteer} on {day}.",
                            "For {ticket}, take {volunteer}'s earliest appointment on {day}, if there's one.",
                            "Please find and book the first time on {day} that {volunteer} can take {ticket}.",
                        )
                    ),
                    Call(
                        "availability",
                        save_as="opening",
                        volunteer="{volunteer}",
                        day="{day}",
                    ),
                    Call(
                        "book",
                        ticket="{ticket}",
                        volunteer="{volunteer}",
                        slot="{opening.slot}",
                    ),
                    Assistant(("{result}",)),
                ),
            ),
            available_cases,
        ),
        Task(
            "ambiguous_item",
            (
                (
                    User(
                        (
                            "Which table takes a {item}? I'm not sure which kind it is.",
                            "I need to bring in a {item}. Can you point me to the right desk?",
                            "I'd like an intake appointment for a {item}, but that's the only description I have.",
                        )
                    ),
                    Call("specialty", item="{item}"),
                    Assistant(
                        ("To choose the right bench for the {item}, {result.needed}?",)
                    ),
                ),
            ),
            unclear_cases,
        ),
    ),
)

SIMULATIONS = {
    "specialty": (direct_case, specialty),
    "eligibility": (direct_case, eligibility),
    "availability": (direct_case, availability),
    "status": (direct_case, booking_record),
    "book": (direct_case, book),
}
