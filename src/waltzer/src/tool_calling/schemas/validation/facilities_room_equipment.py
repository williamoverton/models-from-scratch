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


EQUIPMENT = {
    "Ash": ("projector", "whiteboard"),
    "Birch": ("video conferencing", "whiteboard"),
    "Cedar": ("projector", "microphone"),
    "Elm": ("video conferencing", "microphone", "projector"),
    "Fir": ("whiteboard",),
    "Hazel": ("microphone", "whiteboard"),
}


def cases(rng, count):
    for _ in range(count):
        yield {
            "room": rng.choice(tuple(EQUIPMENT)),
            "equipment": rng.choice(
                ("projector", "whiteboard", "microphone", "video conferencing")
            ),
        }


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


PORTABLE_STOCK = {
    "projector": 4,
    "whiteboard": 2,
    "microphone": 7,
    "video conferencing kit": 0,
}
AV_GUIDES = {
    "Ash": "Plug the lectern HDMI lead into the laptop and set the projector input to HDMI 1",
    "Birch": "Turn on the room console, then choose Guest Meeting on its home screen",
    "Cedar": "Power the projector with the wall panel and set the microphone channel to 2",
    "Elm": "Select Presentation on the touch panel and test audio with the room speaker",
}
SERVICE_WINDOWS = {
    "projector": {
        "2028-02-07": "2028-02-08 08:30-10:00",
        "2028-02-14": "2028-02-16 12:00-13:30",
    },
    "whiteboard": {"2028-02-14": "2028-02-15 15:00-16:00"},
    "microphone": {"2028-02-21": "2028-02-23 10:30-11:30"},
}


def portable_stock_cases(rng, count):
    for _ in range(count):
        yield {
            "room": rng.choice(tuple(EQUIPMENT)),
            "equipment": rng.choice(tuple(PORTABLE_STOCK)),
        }


def prepare_portable_stock(*, task_id, case):
    return Decision(fields=case, arguments={"equipment": case["equipment"]})


def portable_stock(equipment):
    return str(PORTABLE_STOCK[equipment])


def av_guide_cases(rng, count):
    for _ in range(count):
        yield {"room": rng.choice(tuple(AV_GUIDES))}


def av_guide(room):
    return AV_GUIDES[room]


def service_window_cases(rng, count):
    weeks = ("2028-02-07", "2028-02-14", "2028-02-21")
    for i in range(count):
        equipment = rng.choice(tuple(SERVICE_WINDOWS))
        week = rng.choice(tuple(SERVICE_WINDOWS[equipment]) if i % 2 == 0 else weeks)
        yield {"equipment": equipment, "week_start": week}


def equipment_service_windows(equipment, week_start):
    return SERVICE_WINDOWS[equipment].get(week_start, "none scheduled")


SCHEMA = Schema(
    id="facilities_room_equipment",
    tools=(
        Tool(
            id="facilities_room_equipment",
            names=(
                "check_room_equipment",
                "room_has_equipment",
                "lookup_room_equipment",
                "check_sample_room_item",
                "room_equipment_available",
                "find_room_equipment_status",
                "has_sample_room_equipment",
                "get_room_item_status",
                "check_facility_room_equipment",
                "report_room_equipment_presence",
            ),
            descriptions=(
                "Check whether a sample room has a specified item of equipment.",
                "Look up equipment availability in the sample facilities directory.",
                "Report whether the named sample room contains the specified equipment.",
                "Check an equipment item against the sample room directory.",
                "Find whether a sample room has the requested equipment item.",
                "Return the presence or absence of an item in a sample room.",
                "Look up whether a named sample room has a particular equipment item.",
                "Determine from the sample directory if the room has the specified equipment.",
                "Get the sample equipment status for a room and item.",
                "Report the sample directory’s room and equipment match.",
            ),
            parameters=(
                Parameter(names=("room", "room_name")),
                Parameter(names=("equipment", "equipment_item")),
            ),
        ),
        Tool(
            id="lookup_room_seating_capacity",
            names=("lookup_room_seating_capacity",),
            descriptions=(
                "Find the seated capacity for a room under a specified layout.",
            ),
            parameters=(Parameter(("room",)), Parameter(("layout",))),
        ),
        Tool(
            id="find_portable_equipment_stock",
            names=("find_portable_equipment_stock",),
            descriptions=(
                "Count units of a requested item available in the shared equipment store.",
            ),
            parameters=(Parameter(("equipment",)),),
        ),
        Tool(
            id="read_room_av_setup_guide",
            names=("read_room_av_setup_guide",),
            descriptions=("Return setup guidance for a room's audio-visual system.",),
            parameters=(Parameter(("room",)),),
        ),
        Tool(
            id="list_equipment_service_windows",
            names=("list_equipment_service_windows",),
            descriptions=(
                "List scheduled maintenance windows for an equipment category.",
            ),
            parameters=(Parameter(("equipment",)), Parameter(("week_start",))),
        ),
    ),
    tasks=(
        Task(
            id="equipment",
            traces=(
                (
                    User(
                        (
                            "Does the sample {room} room have {equipment}?",
                            "Check the sample directory for {equipment} in room {room}.",
                            "Check whether {equipment} is present in the sample room {room}.",
                            "In the sample directory, does room {room} contain {equipment}?",
                            "Look up {room} in the sample rooms and determine whether it has {equipment}.",
                            "Is {equipment} available in sample room {room}?",
                            "Report whether sample room {room} has the equipment item {equipment}.",
                            "For sample room {room}, check the presence of {equipment}.",
                            "Does the sample equipment list for room {room} include {equipment}?",
                            "Find out from the sample directory whether {equipment} is in {room}.",
                            "Determine whether the sample {room} room contains {equipment}.",
                            "Check the sample facilities directory: is {equipment} in room {room}?",
                        )
                    ),
                    Call("facilities_room_equipment"),
                    Assistant(("{result}", "Sample equipment result: {result}")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="portable_stock",
            traces=(
                (
                    User(
                        (
                            "For a meeting in {room}, how many portable units of {equipment} can I borrow from the sample shared store? Exclude anything installed in the room.",
                            "I am booked in {room} but only care about the shared loan pool. How many units of {equipment} are available from that pool?",
                        )
                    ),
                    Call("find_portable_equipment_stock"),
                    Assistant(
                        (
                            "The shared store has {result} available.",
                            "Portable stock: {result} units.",
                        )
                    ),
                ),
            ),
            cases=portable_stock_cases,
        ),
        Task(
            id="av_guide",
            traces=(
                (
                    User(
                        (
                            "What setup steps does the sample directory give for the audiovisual system in {room}?",
                            "I need to get the sample {room} room ready for a presentation. What AV setup instructions are posted?",
                        )
                    ),
                    Call("read_room_av_setup_guide"),
                    Assistant(
                        (
                            "AV setup: {result}.",
                            "Follow these setup instructions: {result}.",
                        )
                    ),
                ),
            ),
            cases=av_guide_cases,
        ),
        Task(
            id="equipment_maintenance",
            traces=(
                (
                    User(
                        (
                            "What maintenance windows are scheduled for {equipment} in the sample calendar for the week starting {week_start}?",
                            "Read the sample maintenance calendar for {equipment}. List any date and time windows during the week beginning {week_start}.",
                        )
                    ),
                    Call("list_equipment_service_windows"),
                    Assistant(
                        (
                            "Maintenance windows: {result}.",
                            "The calendar shows: {result}.",
                        )
                    ),
                ),
            ),
            cases=service_window_cases,
        ),
    ),
)


def resolve(room, equipment):
    status = "has" if equipment in EQUIPMENT[room] else "does not have"
    return f"Room {room} {status} {equipment}."


SIMULATIONS = {
    "facilities_room_equipment": (prepare, resolve),
    "find_portable_equipment_stock": (prepare_portable_stock, portable_stock),
    "read_room_av_setup_guide": (direct_case, av_guide),
    "list_equipment_service_windows": (direct_case, equipment_service_windows),
}
