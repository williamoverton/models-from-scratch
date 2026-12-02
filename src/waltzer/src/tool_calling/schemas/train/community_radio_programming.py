from functools import partial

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


DAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
CLEARANCE = (
    "release missing",
    "broadcast denied",
    "cleared for broadcast",
    "cleared for broadcast",
    "cleared for broadcast",
)


def _number(code):
    return int(code[2:])


def _cases(rng, count):
    for _ in range(count):
        yield {
            "episode": f"EP{rng.randint(100, 999)}",
            "slot": f"SL{rng.randint(10, 99)}",
            "editor": f"ED{rng.randint(10, 99)}",
        }


def _booking_cases(rng, count, *, authorized):
    for case in _cases(rng, count):
        while _can_book(case["editor"], case["slot"]) != authorized:
            case["editor"] = f"ED{rng.randint(10, 99)}"
        yield case


def _missing_clearance_cases(rng, count):
    for case in _cases(rng, count):
        case["episode"] = f"EP{5 * rng.randint(20, 199)}"
        yield case


def episode_duration(episode):
    return str(12 + _number(episode) % 47)


def _slot_minutes(slot):
    return 30 if _number(slot) % 2 == 0 else 60


def _vacant(slot):
    return _number(slot) % 6 != 0


def station_slot(slot):
    number = _number(slot)
    day = DAYS[number % len(DAYS)]
    start = 9 + number // len(DAYS)
    minutes = _slot_minutes(slot)
    end = f"{start:02d}:30" if minutes == 30 else f"{start + 1:02d}:00"
    return {
        "window": f"{day} {start:02d}:00–{end}",
        "minutes": str(minutes),
        "state": "open" if _vacant(slot) else "occupied",
    }


def recording_clearance(episode):
    return CLEARANCE[_number(episode) % len(CLEARANCE)]


def _can_book(editor, slot):
    return (_number(editor) + _number(slot)) % 3 != 0


def scheduling_authority(editor, slot):
    if not _can_book(editor, slot):
        return {"state": "not authorized for this slot", "grant": "none"}
    return {"state": "authorized for this slot", "grant": f"G-{editor}-{slot}"}


def schedule_episode(episode, slot, grant):
    prefix, _, rest = grant.partition("-")
    editor, _, target = rest.partition("-")
    if (
        prefix != "G"
        or target != slot
        or not editor.startswith("ED")
        or not editor[2:].isdigit()
        or not _can_book(editor, slot)
    ):
        return "Not scheduled: no valid booking grant for this slot."
    clearance = recording_clearance(episode)
    if clearance != "cleared for broadcast":
        return f"Not scheduled: {episode} has clearance marked '{clearance}'."
    if not _vacant(slot):
        return f"Not scheduled: {slot} is occupied."
    duration, minutes = episode_duration(episode), _slot_minutes(slot)
    if int(duration) > minutes:
        return f"Not scheduled: {episode} runs {duration} min; {slot} allows {minutes}."
    return f"{episode} scheduled in {slot}: {station_slot(slot)['window']} local time."


EPISODE = Parameter(("episode", "recording_id", "program_cut"))
SLOT = Parameter(("slot", "slot_code", "air_window"))
EDITOR = Parameter(("editor", "staff_id", "scheduler_code"))
SIMULATIONS = {
    "duration": (direct_case, episode_duration),
    "slot": (direct_case, station_slot),
    "clearance": (direct_case, recording_clearance),
    "authority": (direct_case, scheduling_authority),
    "schedule": (direct_case, schedule_episode),
}

BOOKING_REQUEST = User(
    (
        "Staff member {editor} here. Put {episode} in {slot} if I'm allowed and the recording meets the station checks.",
        "Can you book {episode} into {slot} on behalf of {editor}? Don't change the grid if the checks don't pass.",
        "I'd like an actual grid entry for {episode} in {slot}. Verify {editor}'s permissions first and only book if it qualifies.",
    )
)

SCHEMA = Schema(
    id="community_radio_programming",
    offer_all_tools=True,
    tools=(
        Tool(
            "duration",
            ("get_episode_runtime", "read_recording_length", "lookup_program_duration"),
            (
                "Read the finished recording's runtime in minutes.",
                "Show how long the identified cut runs, regardless of its airtime.",
                "Find the duration of an episode in the archive.",
            ),
            (EPISODE,),
        ),
        Tool(
            "slot",
            ("get_air_slot_window", "read_program_grid_slot", "lookup_schedule_window"),
            (
                "Look up a slot's local window, length and occupancy.",
                "Read the clock times and open or occupied state of a grid entry.",
                "Show the duration and availability of an on-air slot.",
            ),
            (SLOT,),
        ),
        Tool(
            "clearance",
            (
                "get_broadcast_clearance",
                "read_recording_release",
                "lookup_airplay_permission",
            ),
            (
                "Read whether the recording release permits radio broadcast.",
                "Look up the archived permission for airing an episode.",
                "Show if broadcast permission is on file, denied or missing.",
            ),
            (EPISODE,),
        ),
        Tool(
            "authority",
            (
                "get_editor_slot_grant",
                "check_scheduler_authority",
                "read_booking_permissions",
            ),
            (
                "Verify whether a staff member may book this slot; return their grant if allowed.",
                "Look up the booking authorization for an editor and slot.",
                "Read staff scheduling privileges for the specified air window.",
            ),
            (EDITOR, SLOT),
        ),
        Tool(
            "schedule",
            (
                "book_episode_airtime",
                "place_recording_on_grid",
                "schedule_program_with_grant",
            ),
            (
                "Book an episode using a slot grant if cleared, short enough and the slot is open.",
                "Put the recording on the grid only with authorization, clearance and room.",
                "Assign the episode to an open air window after checking rights, runtime and grant.",
            ),
            (EPISODE, SLOT, Parameter(("grant", "booking_grant", "authorization_ref"))),
        ),
    ),
    tasks=(
        Task(
            "recording_length",
            (
                (
                    User(
                        (
                            "For {episode}, how many minutes does the recording run?",
                            "I need the actual length of {episode}, not the size of an air window.",
                            "I'm updating my programming notes. What's the runtime on file for {episode}?",
                        )
                    ),
                    Call("duration", episode="{episode}"),
                    Assistant(("{episode} runs {result} minutes.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "air_window",
            (
                (
                    User(
                        (
                            "For {slot}, how long is the airtime and is it free?",
                            "Read me the times for {slot} and tell me whether it's taken.",
                            "I'm updating my programming notes. What's on the grid for window {slot}?",
                        )
                    ),
                    Call("slot", slot="{slot}"),
                    Assistant(
                        (
                            "{slot}: {result.window} local time, {result.minutes} min, {result.state}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "airplay_rights",
            (
                (
                    User(
                        (
                            "For {episode}, are we allowed to play the recording on air?",
                            "Before I think about airtime, what's on file for {episode}'s broadcast permission?",
                            "I'm updating my programming notes. Where do we stand on the release for {episode}?",
                        )
                    ),
                    Call("clearance", episode="{episode}"),
                    Assistant(("The release status for {episode} is: {result}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "staff_may_book",
            (
                (
                    User(
                        (
                            "For {slot}, can staff member {editor} make bookings? Don't place anything yet.",
                            "Before I think about airtime, is {editor} allowed to use {slot} for scheduling?",
                            "I'm updating my programming notes. Does {editor} have booking privileges for {slot}?",
                        )
                    ),
                    Call("authority", editor="{editor}", slot="{slot}"),
                    Assistant(("{editor}: {result.state}. Nothing booked.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "book_on_approved_grid",
            (
                (
                    BOOKING_REQUEST,
                    Call(
                        "authority",
                        editor="{editor}",
                        slot="{slot}",
                        save_as="permission",
                    ),
                    Call(
                        "schedule",
                        episode="{episode}",
                        slot="{slot}",
                        grant="{permission.grant}",
                    ),
                    Assistant(("{result}",)),
                ),
            ),
            partial(_booking_cases, authorized=True),
        ),
        Task(
            "booking_blocked_by_permissions",
            (
                (
                    BOOKING_REQUEST,
                    Call("authority", editor="{editor}", slot="{slot}"),
                    Assistant(
                        (
                            "{editor} is {result.state}. I haven't booked {episode}; a staff member with booking permission for {slot} needs to handle it.",
                        )
                    ),
                ),
            ),
            partial(_booking_cases, authorized=False),
        ),
        Task(
            "no_release_on_file",
            (
                (
                    User(
                        (
                            "I'd like to air {episode}. Check the recording release first; if we're missing one, ask me instead of putting anything on the grid.",
                            "Check whether {episode} has a broadcast release. If there's no paperwork, tell me what you need from me.",
                            "Before we pick airtime for {episode}, check permission to broadcast. If there isn't a form on file, ask me for it.",
                        )
                    ),
                    Call("clearance", episode="{episode}"),
                    Assistant(
                        (
                            "{episode}: {result}. I haven't booked airtime. Can you provide the signed broadcast release?",
                        )
                    ),
                ),
            ),
            _missing_clearance_cases,
        ),
        Task(
            "timing_followup",
            (
                (
                    User(
                        (
                            "How many minutes is {episode} as delivered?",
                            "Give me the duration of {episode} before I choose a slot.",
                            "What length should I write down for the cut labeled {episode}?",
                        )
                    ),
                    Call("duration", episode="{episode}", save_as="runtime"),
                    Assistant(("The recording runs {runtime} minutes.",)),
                    User(
                        (
                            "I'm looking at {slot}. Can you put both lengths side by side without making a booking?",
                            "And for {slot}, what is the window length next to that runtime? Keep this as planning only.",
                            "Now give me the airtime in {slot} beside the runtime you just found. No changes to the grid.",
                        )
                    ),
                    Call("slot", slot="{slot}"),
                    Assistant(
                        (
                            "{episode}: {runtime} min. {slot}: {result.minutes} min ({result.state}). Nothing booked.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)
