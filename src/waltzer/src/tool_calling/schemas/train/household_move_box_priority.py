from functools import partial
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


ROOMS = ("hall", "kitchen", "office", "bedroom", "utility")
CONTENTS = ("desk lamp", "kettle", "linens", "toolkit", "extension lead", "curtains")


def _sticker(box):
    rng = Random(f"sticker/{box}")
    return {
        "room": rng.choice(ROOMS),
        "priority": rng.choice(("open first", "later", "no sticker")),
    }


def _packing(box):
    rng = Random(f"packing/{box}")
    return {
        "room": rng.choice(ROOMS),
        "proof": rng.choice(("signed", "signed", "unsigned")),
        "item": rng.choice(CONTENTS),
        "day": rng.choice((0, 0, 1, 2, 4, 7)),
    }


def _destination(sticker_room, note_room, proof):
    if sticker_room == note_room:
        return {"finding": f"{sticker_room} (label and note agree)"}
    if proof == "signed":
        return {"finding": f"{note_room} (signed packing note overrides the sticker)"}
    return {
        "finding": f"hold for confirmation: sticker says {sticker_room}, unsigned note says {note_room}"
    }


def _priority(first, second):
    a, day_a = first.split(":")
    b, day_b = second.split(":")
    day_a, day_b = int(day_a), int(day_b)
    if day_a == day_b:
        return {"order": f"tie: {a} and {b} both first needed on day {day_a}"}
    if day_a > day_b:
        a, b, day_a, day_b = b, a, day_b, day_a
    return {"order": f"{a} first (day {day_a}), then {b} (day {day_b})"}


def _relabel(box, room):
    note = _packing(box)
    if (
        note["proof"] == "signed"
        and note["room"] == room
        and _sticker(box)["room"] != room
    ):
        return {"status": f"destination sticker changed to {room}; priority left alone"}
    return {"status": "sticker unchanged; no signed correction"}


def _cases(rng, count, *, signed_change=None):
    while count:
        a, b = rng.sample(range(100, 1000), 2)
        box, other = f"B{a}", f"B{b}"
        sticker, note = _sticker(box), _packing(box)
        can_change = note["proof"] == "signed" and sticker["room"] != note["room"]
        if signed_change is not None and can_change != signed_change:
            continue
        yield {
            "box": box,
            "other": other,
            "sticker_room": sticker["room"],
            "tag": sticker["priority"],
            "other_tag": _sticker(other)["priority"],
            "first": f"{box}:{note['day']}",
            "second": f"{other}:{_packing(other)['day']}",
        }
        count -= 1


BOX = Parameter(("box", "carton_id"))
STICKER = User(
    (
        "Read the outside sticker on {box}. What's the printed room and unpack tag? Don't correct it.",
        "What do the labels on carton {box} actually say? I want the sticker record, not the packing note.",
        "Before we sort {box}, tell me its written destination and urgency. Only read the stickers.",
    )
)
PACKING = User(
    (
        "Look up the packing note for {box}. What does it say is inside, when is it needed, and was the room confirmed?",
        "Can you read the packer's record for carton {box}? Tell me item, first-use day, and whether the destination was signed.",
        "For {box}, I need the packing slip rather than the outside sticker: what's inside, when do we need it, and is the room signed off?",
    )
)
DESTINATION = User(
    (
        "{box} is labeled {sticker_room}. Read the packing note and recommend a room. A conflicting unsigned note means hold; don't relabel it.",
        "Where would you send {box}? Sticker says {sticker_room}. If the note disagrees, trust it only with a signature; otherwise hold. No edits.",
        "Check where {box} should go given its {sticker_room} sticker and the packing note. A signed correction wins; hold for an unsigned conflict. Just advise me.",
    )
)
PRIORITY = User(
    (
        "Which should we open first: {box} (tag: {tag}) or {other} (tag: {other_tag})? Read both packing notes and use first-use day, not tags. Equal days are a tie.",
        "Rank {box} and {other} by earliest need from the packing slips. Ignore their '{tag}' and '{other_tag}' stickers, respectively. Don't break a tie.",
        "The tags on {box} and {other} say '{tag}' and '{other_tag}'. Set unpack order by when we'll need the contents per the notes. Same day means same priority.",
    )
)
FIRST_USE = User(
    (
        "I have both first-use days already: {first}, {second} (box:day). Which box should we open first? Call it a tie for equal days.",
        "Sort these carton entries by when we first need them: {first} and {second} (carton:day). No sticker lookup, and leave equal days tied.",
        "The unpack list has {first} and {second}. That's box ID followed by first-use day. Rank them by earliest need, with no tiebreaker.",
    )
)
RELABEL = User(
    (
        "The sticker on {box} says {sticker_room}. Change its destination only if the packing note is signed and names a different room. Leave the unpack tag alone.",
        "Please correct the {sticker_room} label on {box} if there is a signed move to another room in the packing slip. Otherwise leave it and report why.",
        "On {box}, replace the {sticker_room} destination sticker only if the note confirms a different room with a signature. Don't touch unpack priority.",
    )
)


SCHEMA = Schema(
    id="household_move_box_priority",
    offer_all_tools=True,
    tools=(
        Tool(
            "sticker",
            ("read_box_sticker", "carton_label_record"),
            (
                "Read the existing destination and unpack stickers.",
                "Fetch what's printed on a box label.",
            ),
            (BOX,),
        ),
        Tool(
            "packing",
            ("read_packing_note", "box_contents_slip"),
            (
                "Read contents, first-use day and signed room evidence.",
                "Fetch a packer's slip and destination sign-off.",
            ),
            (BOX,),
        ),
        Tool(
            "destination",
            ("recommend_box_room", "resolve_destination_conflict"),
            (
                "Compare label and note; a conflicting unsigned note means hold.",
                "Suggest a room without changing the label.",
            ),
            (
                Parameter(("sticker_room", "printed_room")),
                Parameter(("note_room", "packing_room")),
                Parameter(("proof", "signature_status")),
            ),
        ),
        Tool(
            "priority",
            ("rank_first_use", "sort_unpack_order"),
            (
                "Rank two box:day entries by earliest use; retain ties.",
                "Compare first-use days, not stickers, to set unpack order.",
            ),
            (Parameter(("first", "box_a_day")), Parameter(("second", "box_b_day"))),
        ),
        Tool(
            "relabel",
            ("change_box_destination", "replace_room_sticker"),
            (
                "Write a signed destination correction to the room label.",
                "Replace a box's destination sticker without changing urgency.",
            ),
            (BOX, Parameter(("room", "new_destination"))),
        ),
    ),
    tasks=(
        Task(
            "printed_label",
            (
                (
                    STICKER,
                    Call("sticker", box="{box}"),
                    Assistant(
                        ("Destination: {result.room}. Unpack tag: {result.priority}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "packing_slip",
            (
                (
                    PACKING,
                    Call("packing", box="{box}"),
                    Assistant(
                        (
                            "{result.item}, first needed on day {result.day}. Destination: {result.room} ({result.proof}).",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "room_review",
            (
                (
                    DESTINATION,
                    Call("packing", save_as="slip", box="{box}"),
                    Call(
                        "destination",
                        sticker_room="{sticker_room}",
                        note_room="{slip.room}",
                        proof="{slip.proof}",
                    ),
                    Assistant(
                        ("Recommendation: {result.finding}. No sticker changed.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "unpack_order",
            (
                (
                    PRIORITY,
                    Call("packing", save_as="a", box="{box}"),
                    Call("packing", save_as="b", box="{other}"),
                    Call("priority", first="{box}:{a.day}", second="{other}:{b.day}"),
                    Assistant(("By first use: {result.order}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "first_use_comparison",
            (
                (
                    FIRST_USE,
                    Call("priority", first="{first}", second="{second}"),
                    Assistant(("{result.order}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "sticker_review",
            (
                (
                    RELABEL,
                    Call("packing", save_as="slip", box="{box}"),
                    Call("relabel", box="{box}", room="{slip.room}"),
                    Assistant(("{box}: {result.status}.",)),
                ),
            ),
            partial(_cases, signed_change=True),
        ),
        Task(
            "sticker_followthrough",
            (
                (
                    RELABEL,
                    Call("packing", save_as="slip", box="{box}"),
                    Call("sticker", box="{box}"),
                    Assistant(
                        (
                            "The sticker says {result.room}, and the note says {slip.room} ({slip.proof}). No signed change to make.",
                        )
                    ),
                ),
            ),
            partial(_cases, signed_change=False),
        ),
    ),
)

SIMULATIONS = {
    "sticker": (direct_case, _sticker),
    "packing": (direct_case, _packing),
    "destination": (direct_case, _destination),
    "priority": (direct_case, _priority),
    "relabel": (direct_case, _relabel),
}
