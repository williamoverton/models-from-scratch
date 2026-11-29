from ...schema_types import (
    Decision,
    Parameter,
    Schema,
    Task,
    Tool,
    direct_case,
    Assistant,
    Call,
    User,
)


def cases(rng, count):
    for _ in range(count):
        slots = rng.sample(("A", "B", "C", "D", "E", "F"), 3)
        attendees = rng.sample(("Ari", "Bo", "Chen", "Dev", "Emi", "Fran"), 3)
        common = rng.choice(slots)
        others = [slot for slot in slots if slot != common]
        availability = [
            (attendees[0], [common, others[0]]),
            (attendees[1], [common, others[1]]),
            (attendees[2], [common, rng.choice(others)]),
        ]
        rng.shuffle(availability)
        for _, available in availability:
            rng.shuffle(available)
        yield {
            "availability": "; ".join(
                f"{name}: {', '.join(available)}" for name, available in availability
            )
        }


def prepare(*, task_id, case):
    sets = [
        set(entry.split(": ")[1].split(", "))
        for entry in case["availability"].split("; ")
    ]
    (slot,) = set.intersection(*sets)
    return Decision(fields=case, arguments={"slot": slot})


def resolve(slot):
    return f"Selected slot: {slot}"


def attendance_count_cases(rng, count):
    for case in cases(rng, count):
        yield {"slot_id": rng.choice(("A", "B", "C", "D", "E", "F")), **case}


def resolve_attendance_count(slot_id, availability):
    available = (entry.split(": ")[1].split(", ") for entry in availability.split("; "))
    return str(sum(slot_id in slots for slots in available))


_PREFERRED_WEEKDAYS = {
    "Ari": "Monday",
    "Bo": "Wednesday",
    "Chen": "Tuesday",
    "Dev": "Thursday",
    "Emi": "Monday",
    "Fran": "Friday",
}


def weekday_cases(rng, count):
    for _ in range(count):
        yield {"organizer_id": rng.choice(tuple(_PREFERRED_WEEKDAYS))}


def resolve_weekday(organizer_id):
    return _PREFERRED_WEEKDAYS[organizer_id]


def quorum_cases(rng, count):
    for _ in range(count):
        yield {
            "invitee_count": str(rng.randint(3, 60)),
            "quorum_percent": str(rng.choice((40, 50, 60, 67, 75, 80))),
        }


def resolve_quorum(invitee_count, quorum_percent):
    return str((int(invitee_count) * int(quorum_percent) + 99) // 100)


_PROFILE_ZONES = {
    "Ari": "Europe/London",
    "Bo": "America/Chicago",
    "Chen": "Asia/Singapore",
    "Dev": "Asia/Kolkata",
    "Emi": "Europe/Paris",
    "Fran": "Europe/London",
}


def timezones_cases(rng, count):
    for _ in range(count):
        yield {
            "attendee_ids": ", ".join(
                rng.sample(tuple(_PROFILE_ZONES), rng.randint(2, 4))
            )
        }


def resolve_timezones(attendee_ids):
    return "; ".join(
        f"{name}: {_PROFILE_ZONES[name]}" for name in attendee_ids.split(", ")
    )


SCHEMA = Schema(
    id="schedule_all_attendees_available",
    tools=(
        Tool(
            id="schedule_all_attendees_available",
            names=(
                "select_common_slot",
                "choose_meeting_slot",
                "record_selected_slot",
                "acknowledge_slot_selection",
                "submit_meeting_slot",
                "confirm_selected_slot",
                "register_slot_choice",
                "report_chosen_slot",
                "set_meeting_slot",
                "acknowledge_meeting_slot",
            ),
            descriptions=(
                "Acknowledge the selected slot ID.",
                "Record a meeting slot selection.",
                "Return the supplied meeting slot as the selected slot.",
                "Acknowledge a chosen slot by its ID.",
                "Report the meeting slot ID supplied as the selection.",
                "Record the specified slot ID as selected.",
                "Confirm the provided slot identifier as the choice.",
                "Return an acknowledgement of the chosen meeting slot.",
                "Register the supplied slot identifier as the selection.",
                "Identify the selected meeting slot by its provided ID.",
            ),
            parameters=(Parameter(names=("slot", "slot_id")),),
        ),
        Tool(
            id="count_available_attendees",
            names=("count_available_attendees",),
            descriptions=("Count the attendees available for one given slot.",),
            parameters=(Parameter(("slot_id",)), Parameter(("availability",))),
        ),
        Tool(
            id="get_organizer_preference",
            names=("get_organizer_preference",),
            descriptions=("Return the organizer's preferred weekday for meetings.",),
            parameters=(Parameter(("organizer_id",)),),
        ),
        Tool(
            id="list_attendee_timezones",
            names=("list_attendee_timezones",),
            descriptions=("Return the timezones set in attendee profiles.",),
            parameters=(Parameter(("attendee_ids",)),),
        ),
        Tool(
            id="estimate_quorum_size",
            names=("estimate_quorum_size",),
            descriptions=("Compute the number of attendees needed to reach quorum.",),
            parameters=(Parameter(("invitee_count",)), Parameter(("quorum_percent",))),
        ),
    ),
    tasks=(
        Task(
            id="common",
            traces=(
                (
                    User(
                        (
                            "Each attendee lists their available slot IDs: {availability}. Select the slot available to everyone.",
                            "Choose the slot common to every attendee in {availability}.",
                            "Find the shared slot ID in {availability} and select it.",
                            "Which slot is every person available for? {availability}. Select it.",
                            "From the availability lists {availability}, select their intersection.",
                            "Pick the slot that all attendees can attend: {availability}.",
                            "Identify and select the universally available slot from {availability}.",
                            "Use {availability} to choose the slot appearing in every list.",
                            "Select the meeting slot shared by all attendees: {availability}.",
                            "Which slot ID is common across {availability}? Select it.",
                            "Compare the attendees in {availability} and select their common slot.",
                            "Please select the slot for which everyone is available: {availability}.",
                        )
                    ),
                    Call("schedule_all_attendees_available"),
                    Assistant(("{result}.", "{result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="attendance_count",
            traces=(
                (
                    User(
                        (
                            "Here is everyone’s availability: {availability}. How many people could attend slot {slot_id}? Don’t select a slot.",
                            "Count the people who list {slot_id} among their available slots: {availability}.",
                        )
                    ),
                    Call("count_available_attendees"),
                    Assistant(
                        (
                            "Available headcount: {result}.",
                            "Number of people available: {result}.",
                        )
                    ),
                ),
            ),
            cases=attendance_count_cases,
        ),
        Task(
            id="weekday",
            traces=(
                (
                    User(
                        (
                            "Which weekday does the sample organizer {organizer_id} prefer for meetings?",
                            "Check {organizer_id}’s profile in the sample calendar and tell me their preferred meeting weekday.",
                        )
                    ),
                    Call("get_organizer_preference"),
                    Assistant(
                        (
                            "Preferred weekday: {result}.",
                            "The organizer prefers {result}.",
                        )
                    ),
                ),
            ),
            cases=weekday_cases,
        ),
        Task(
            id="quorum",
            traces=(
                (
                    User(
                        (
                            "We invited {invitee_count} people and quorum is at least {quorum_percent}% of invitees. How many must attend?",
                            "Find the smallest whole number of attendees that meets the {quorum_percent}% quorum for {invitee_count} invitees.",
                        )
                    ),
                    Call("estimate_quorum_size"),
                    Assistant(
                        (
                            "Minimum attendance: {result}.",
                            "Quorum requires at least {result} attendees.",
                        )
                    ),
                ),
            ),
            cases=quorum_cases,
        ),
        Task(
            id="timezones",
            traces=(
                (
                    User(
                        (
                            "Which time zones are set in the sample meeting profiles for {attendee_ids}?",
                            "Give the configured profile time zone for each of {attendee_ids}. No need to convert any times.",
                        )
                    ),
                    Call("list_attendee_timezones"),
                    Assistant(
                        (
                            "Profile time zones: {result}.",
                            "The attendee profiles show {result}.",
                        )
                    ),
                ),
            ),
            cases=timezones_cases,
        ),
    ),
)


SIMULATIONS = {
    "schedule_all_attendees_available": (prepare, resolve),
    "count_available_attendees": (direct_case, resolve_attendance_count),
    "get_organizer_preference": (direct_case, resolve_weekday),
    "estimate_quorum_size": (direct_case, resolve_quorum),
    "list_attendee_timezones": (direct_case, resolve_timezones),
}
