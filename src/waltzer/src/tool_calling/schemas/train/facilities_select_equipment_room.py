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
    equipment = (
        "projector",
        "whiteboard",
        "video conference",
        "speakerphone",
        "display",
    )
    for _ in range(count):
        requested = rng.choice(equipment)
        names = rng.sample(("Ash", "Birch", "Cedar", "Elm", "Fir", "Maple"), 3)
        match = rng.randrange(3)
        rooms = []
        for index, name in enumerate(names):
            items = rng.sample([item for item in equipment if item != requested], 2)
            if index == match:
                items.append(requested)
            rng.shuffle(items)
            rooms.append(f"{name}: {' + '.join(items)}")
        yield {"requested": requested, "rooms": "; ".join(rooms)}


def prepare(*, task_id, case):
    room = next(
        entry.split(": ")[0]
        for entry in case["rooms"].split("; ")
        if case["requested"] in entry.split(": ")[1].split(" + ")
    )
    return Decision(fields=case, arguments={"room": room})


def resolve(room):
    return f"Selected room: {room}."


_EQUIPMENT_GUIDES = {
    "projector": "AV Handbook §2: Projection and input selection",
    "whiteboard": "Room Manual §4: Dry-erase board care",
    "speakerphone": "Conference Guide §1: Speakerphone controls",
    "display": "AV Handbook §5: Display and source selection",
    "video conference": "Conference Guide §3: Joining a video call",
}

_EQUIPMENT_FAULTS = {
    "Ash": "Projector input intermittently drops",
    "Birch": "No open reports",
    "Cedar": "Whiteboard tray loose; display remote missing",
    "Elm": "Speakerphone mute button sticks",
}

_CONNECTORS = {
    "Lantern D20": "HDMI",
    "Pebble C4": "USB-C",
    "Gable V2": "VGA",
    "Kestrel P6": "DisplayPort",
}


def _inventory_cases(rng, count):
    for _ in range(count):
        rooms = rng.sample(("Ash", "Birch", "Cedar", "Elm"), rng.randint(2, 4))
        inventories = []
        for room in rooms:
            items = rng.sample(tuple(_EQUIPMENT_GUIDES), rng.randint(1, 3))
            inventories.append(f"{room}: {' + '.join(items)}")
        yield {"inventories": "; ".join(inventories)}


def _guide_cases(rng, count):
    for _ in range(count):
        yield {"equipment": rng.choice(tuple(_EQUIPMENT_GUIDES))}


def _fault_cases(rng, count):
    for _ in range(count):
        yield {"room": rng.choice(tuple(_EQUIPMENT_FAULTS))}


def _connector_cases(rng, count):
    for _ in range(count):
        yield {"model": rng.choice(tuple(_CONNECTORS))}


def _count_distinct_equipment_types(inventories):
    items = {
        item
        for row in inventories.split("; ")
        for item in row.split(": ")[1].split(" + ")
    }
    return f"{len(items)} types"


def _get_equipment_user_guide(equipment):
    return _EQUIPMENT_GUIDES[equipment]


def _list_room_equipment_faults(room):
    return _EQUIPMENT_FAULTS[room]


def _find_equipment_connector_type(model):
    return _CONNECTORS[model]


SCHEMA = Schema(
    id="facilities_select_equipment_room",
    tools=(
        Tool(
            id="facilities_select_equipment_room",
            names=(
                "select_equipped_room",
                "report_equipment_room",
                "record_selected_room",
                "identify_equipment_room",
                "report_selected_equipment_room",
                "mark_equipped_room",
                "register_selected_room",
                "return_equipment_room",
                "record_equipment_room",
                "name_selected_room",
            ),
            descriptions=(
                "Record the name of the selected room.",
                "Report a selected room by name.",
                "Return the name of the room selected for its equipment.",
                "Record the supplied room as the equipment-room selection.",
                "Identify the selected room by its name.",
                "Report the named room as the selection.",
                "Register the room chosen for its equipment.",
                "Mark the specified room as selected.",
                "Return the selected equipment room's name.",
                "Record which room was selected.",
            ),
            parameters=(Parameter(names=("room", "room_name")),),
        ),
        Tool(
            id="get_equipment_user_guide",
            names=("get_equipment_user_guide",),
            descriptions=("Find the user guide for an equipment category.",),
            parameters=(Parameter(("equipment",)),),
        ),
        Tool(
            id="list_room_equipment_faults",
            names=("list_room_equipment_faults",),
            descriptions=("Return open fault reports for fixtures in a room.",),
            parameters=(Parameter(("room",)),),
        ),
        Tool(
            id="count_distinct_equipment_types",
            names=("count_distinct_equipment_types",),
            descriptions=("Count distinct equipment categories across inventories.",),
            parameters=(Parameter(("inventories",)),),
        ),
        Tool(
            id="find_equipment_connector_type",
            names=("find_equipment_connector_type",),
            descriptions=("Look up the connector used by an equipment model.",),
            parameters=(Parameter(("model",)),),
        ),
    ),
    tasks=(
        Task(
            id="select",
            traces=(
                (
                    User(
                        (
                            "Room equipment: {rooms}. Select the room with a {requested}.",
                            "Choose the room containing {requested} from these inventories: {rooms}.",
                            "Which room in {rooms} has {requested}?",
                            "Select the room equipped with {requested}: {rooms}.",
                            "Find the room offering {requested} among these inventories: {rooms}.",
                            "Given {rooms}, identify the room that contains {requested}.",
                            "We need {requested}; choose the matching room from {rooms}.",
                            "From the room equipment list {rooms}, report the room with {requested}.",
                            "Pick the room that has {requested}. Equipment by room: {rooms}.",
                            "Identify the {requested}-equipped room using {rooms}.",
                            "Which of these rooms includes {requested} in its equipment: {rooms}?",
                            "Use the inventories {rooms} to select the room with {requested}.",
                        )
                    ),
                    Call("facilities_select_equipment_room"),
                    Assistant(("{result}", "{result}")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="count_distinct_equipment_types",
            traces=(
                (
                    User(
                        (
                            "Room inventories: {inventories}. How many different equipment types are listed across all rooms?",
                            "Count each equipment category once across these rooms, even when multiple rooms list it: {inventories}.",
                        )
                    ),
                    Call("count_distinct_equipment_types"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=_inventory_cases,
        ),
        Task(
            id="get_equipment_user_guide",
            traces=(
                (
                    User(
                        (
                            "Which section of the demo manual explains how to use the {equipment} equipment?",
                            "Give the handbook reference for operating a {equipment} device in the sample facilities.",
                        )
                    ),
                    Call("get_equipment_user_guide"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=_guide_cases,
        ),
        Task(
            id="list_room_equipment_faults",
            traces=(
                (
                    User(
                        (
                            "What unresolved equipment issues are logged for sample room {room}?",
                            "Read the outstanding fixture problems for {room} from the demo maintenance register.",
                        )
                    ),
                    Call("list_room_equipment_faults"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=_fault_cases,
        ),
        Task(
            id="find_equipment_connector_type",
            traces=(
                (
                    User(
                        (
                            "What kind of cable plugs into equipment model {model} in the sample catalog?",
                            "Give the standard port name for fictional model {model}.",
                        )
                    ),
                    Call("find_equipment_connector_type"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=_connector_cases,
        ),
    ),
)


SIMULATIONS = {
    "facilities_select_equipment_room": (prepare, resolve),
    "count_distinct_equipment_types": (direct_case, _count_distinct_equipment_types),
    "get_equipment_user_guide": (direct_case, _get_equipment_user_guide),
    "list_room_equipment_faults": (direct_case, _list_room_equipment_faults),
    "find_equipment_connector_type": (direct_case, _find_equipment_connector_type),
}
