from ...schema_types import (
    Decision,
    Parameter,
    Schema,
    Task,
    Tool,
    Assistant,
    Call,
    User,
)


HOURS = {
    "North": {"weekday": "08:00-18:00", "Saturday": "09:00-14:00", "Sunday": "closed"},
    "South": {"weekday": "07:00-19:00", "Saturday": "10:00-16:00", "Sunday": "closed"},
    "Central": {
        "weekday": "06:00-22:00",
        "Saturday": "08:00-20:00",
        "Sunday": "10:00-18:00",
    },
    "West": {"weekday": "09:00-17:00", "Saturday": "closed", "Sunday": "closed"},
}
DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")


def cases(rng, count):
    for _ in range(count):
        yield {"building": rng.choice(tuple(HOURS)), "day": rng.choice(DAYS)}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


RECEPTION = {
    "North": {"weekday": "08:30-16:00", "Saturday": "10:00-13:00"},
    "South": {"weekday": "09:00-17:30"},
    "Central": {"weekday": "08:00-19:00", "Saturday": "11:00-15:00"},
    "West": {"weekday": "10:00-15:00"},
}
ENTRANCES = {
    "North": "Atrium doors on Loom Walk, under the brass canopy",
    "South": "East courtyard, beside the circular planter",
    "Central": "Glass doors on Market Lane, opposite the clock tower",
    "West": "Maple Court doors, at the end of the blue path",
}
HOLIDAYS = {
    "North": {"2028-04": "2028-04-17 closed"},
    "South": {"2028-05": "2028-05-01 opens at noon"},
    "Central": {"2028-12": "2028-12-24 closes at 13:00; 2028-12-25 closed"},
    "West": {"2028-12": "2028-12-26 closed"},
}


def reception_cases(rng, count):
    for i, case in enumerate(cases(rng, count)):
        if i % 6 == 0:
            case = {"building": "Central", "day": "Sunday"}
        yield case


def reception_hours(building, day):
    category = "weekday" if day in DAYS[:5] else day
    return RECEPTION[building].get(category, "unstaffed")


def entrance_cases(rng, count):
    for _ in range(count):
        yield {"building": rng.choice(tuple(ENTRANCES))}


def entrance_location(building):
    return ENTRANCES[building]


def holiday_cases(rng, count):
    months = ("2028-04", "2028-05", "2028-12")
    for i in range(count):
        building = rng.choice(tuple(HOLIDAYS))
        if i % 2 == 0:
            month = rng.choice(tuple(HOLIDAYS[building]))
        else:
            month = rng.choice(months)
        yield {"building": building, "month": month}


def holiday_exceptions(building, month):
    return HOLIDAYS[building].get(month, "none listed")


SCHEMA = Schema(
    id="facilities_building_hours",
    tools=(
        Tool(
            id="facilities_building_hours",
            names=(
                "lookup_building_hours",
                "get_building_schedule",
                "find_sample_building_hours",
                "check_building_hours",
                "get_sample_opening_hours",
                "lookup_sample_schedule",
                "building_hours_for_day",
                "find_building_opening_times",
                "get_building_day_hours",
                "report_sample_building_hours",
            ),
            descriptions=(
                "Look up sample building opening hours for a named day of the week.",
                "Return a sample building’s opening hours or closed status on a specified day.",
                "Find the sample opening schedule for a building and weekday.",
                "Check whether a sample building is open and its hours on a given day.",
                "Retrieve the sample hours or closed status for a building on a named day.",
                "Look up a sample building’s daily opening interval.",
                "Report the sample schedule for the specified building and day of the week.",
                "Get the daily opening hours or closed status from the sample building schedule.",
                "Find a building’s sample opening hours for the requested day.",
                "Return the sample building schedule entry for a given day.",
            ),
            parameters=(
                Parameter(names=("building", "building_name")),
                Parameter(names=("day", "day_of_week")),
            ),
        ),
        Tool(
            id="get_reception_desk_hours",
            names=("get_reception_desk_hours",),
            descriptions=(
                "Look up when the reception desk is staffed, independently of building access.",
            ),
            parameters=(Parameter(("building",)), Parameter(("day",))),
        ),
        Tool(
            id="lookup_entrance_location",
            names=("lookup_entrance_location",),
            descriptions=(
                "Return a building's public entrance location and wayfinding notes.",
            ),
            parameters=(Parameter(("building",)),),
        ),
        Tool(
            id="list_facilities_holiday_exceptions",
            names=("list_facilities_holiday_exceptions",),
            descriptions=(
                "List dated holiday schedule exceptions, omitting the regular weekly schedule.",
            ),
            parameters=(Parameter(("building",)), Parameter(("month",))),
        ),
        Tool(
            id="check_after_hours_badge_access",
            names=("check_after_hours_badge_access",),
            descriptions=(
                "Report whether a badge category allows entry outside public hours.",
            ),
            parameters=(Parameter(("building",)), Parameter(("badge_category",))),
        ),
    ),
    tasks=(
        Task(
            id="hours",
            traces=(
                (
                    User(
                        (
                            "What are the sample {building} building hours on {day}?",
                            "Find the {day} opening hours for the sample {building} building.",
                            "Look up the sample opening hours of the {building} building for {day}.",
                            "On {day}, when is the sample {building} building open?",
                            "Report the sample {building} building schedule for {day}, including if it is closed.",
                            "Find whether the sample {building} building is open on {day} and its hours.",
                            "For {day}, retrieve the sample hours or closed status of the {building} building.",
                            "What schedule does the sample {building} building have on {day}?",
                            "Check the sample {building} building opening times for {day}.",
                            "Give the {day} hours for the sample building named {building}.",
                            "Is the sample {building} building open on {day}, and what are its hours?",
                            "Consult the sample schedule for the {building} building on {day}.",
                        )
                    ),
                    Call("facilities_building_hours"),
                    Assistant(
                        (
                            "The {building} building on {day}: {result}.",
                            "On {day}, {building} is {result}.",
                        )
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="reception",
            traces=(
                (
                    User(
                        (
                            "When is the reception desk at the sample {building} building staffed on {day}? I do not need the opening hours for the building.",
                            "For {day}, give the sample {building} reception staffing hours, or say if nobody staffs the desk that day.",
                        )
                    ),
                    Call("get_reception_desk_hours"),
                    Assistant(
                        (
                            "Reception desk: {result}.",
                            "{building} reception on {day}: {result}.",
                        )
                    ),
                ),
            ),
            cases=reception_cases,
        ),
        Task(
            id="public_entrance",
            traces=(
                (
                    User(
                        (
                            "Where should a first-time visitor enter the sample {building} building? Give the public entrance and a landmark.",
                            "Direct a guest to the public doors of the sample {building} building using the directory’s wayfinding notes.",
                        )
                    ),
                    Call("lookup_entrance_location"),
                    Assistant(
                        ("Public entrance: {result}.", "Use this entrance: {result}.")
                    ),
                ),
            ),
            cases=entrance_cases,
        ),
        Task(
            id="holiday_exceptions",
            traces=(
                (
                    User(
                        (
                            "Which dated holiday exceptions are posted for the sample {building} building in {month}? Do not include the regular schedule.",
                            "For {month}, list any holiday changes to {building} building hours in the sample schedule, with dates; omit normal opening hours.",
                        )
                    ),
                    Call("list_facilities_holiday_exceptions"),
                    Assistant(
                        ("Holiday exceptions: {result}.", "Posted changes: {result}.")
                    ),
                ),
            ),
            cases=holiday_cases,
        ),
    ),
)


def resolve(building, day):
    category = "weekday" if day in DAYS[:5] else day
    hours = HOURS[building][category]
    return "closed" if hours == "closed" else f"open {hours}"


SIMULATIONS = {
    "facilities_building_hours": (prepare, resolve),
    "get_reception_desk_hours": (prepare, reception_hours),
    "lookup_entrance_location": (prepare, entrance_location),
    "list_facilities_holiday_exceptions": (prepare, holiday_exceptions),
}
