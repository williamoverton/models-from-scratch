"""Resolve loom-relative warp numbering before marking a practice plan."""

from hashlib import blake2s

from ...schema_types import Assistant, Call, Schema, Task, Tool, User, direct_case
from ...schema_types import Parameter as P


def warp_count(plan):
    value = blake2s(plan.encode(), digest_size=1).digest()[0]
    return {"ends": 48 + value % 97}


def convention(plan):
    a, b = blake2s(plan.encode(), digest_size=2).digest()
    count = warp_count(plan)
    if a % 4 == 0:
        return {
            **count,
            "status": "missing",
            "detail": "No numbering convention is recorded.",
        }
    return {
        **count,
        "status": "recorded",
        "start": b % 2,
        "edge": ("left", "right")[b >> 1 & 1],
        "view": ("front", "back")[b >> 2 & 1],
    }


def front_slot(end, ends, start, edge, view):
    first = int(start)
    offset = int(end) - first
    width = int(ends)
    if not 0 <= offset < width:
        return {"error": f"Label {end} is out of range ({first}–{first + width - 1})."}
    from_front_left = (edge == "left") == (view == "front")
    return {"slot": offset + 1 if from_front_left else width - offset}


def add_marker(plan, slot, color):
    position = int(slot)
    if not 1 <= position <= warp_count(plan)["ends"]:
        return {
            "error": f"Slot {slot} is outside the plan's one-based front-left range."
        }
    return {"plan": plan, "front_left_slot": position, "color": color}


def find_dent(slot, per_dent):
    dent, within = divmod(int(slot) - 1, int(per_dent))
    return {"dent": dent + 1, "within": within + 1}


def cases_with_convention(required=None, *, invalid_label=False):
    def generate(rng, count):
        seen_plans = set()
        for _ in range(count):
            # These labels can be valid or invalid depending on the hidden convention.
            if required is not None:
                end = 0 if rng.randrange(8) == 0 else rng.randrange(48, 127)
            while True:
                plan = f"{rng.choice(('Alder', 'Cedar', 'Fern', 'Heather', 'Iris', 'Juniper', 'Reed'))} {rng.choice(('Band', 'Checks', 'Diamond', 'Grid', 'Herringbone', 'Sampler', 'Twill'))}"
                plan = f"{plan} {rng.randrange(100_000, 1_000_000)}"
                if plan in seen_plans:
                    continue
                numbering = convention(plan) if required is not None else None
                if numbering is None or numbering["status"] == required:
                    if required == "recorded":
                        first = numbering["start"]
                        valid = first <= end < first + numbering["ends"]
                        if valid == invalid_label:
                            continue
                    seen_plans.add(plan)
                    break
            start = rng.choice(("0", "1"))
            if required is None:
                first_label = int(start)
                end = (
                    first_label
                    if rng.randrange(8) == 0
                    else rng.randrange(first_label, 48)
                )
            yield {
                "plan": plan,
                "end": str(end),
                "ends": str(rng.randrange(48, 145)),
                "start": start,
                "edge": rng.choice(("left", "right")),
                "view": rng.choice(("front", "back")),
                "slot": str(rng.randrange(1, 49)),
                "color": rng.choice(
                    ("amber", "blue", "green", "orange", "violet", "white")
                ),
                "per_dent": str(rng.randrange(1, 5)),
            }

    return generate


CASES = cases_with_convention()
COUNT = Call("warp_count", save_as="width", plan="{plan}")
READ = Call("convention", save_as="numbering", plan="{plan}")
MARK_NAMED_END = User(
    (
        "Put a {color} marker in the {plan} plan on warp end {end} using its saved numbering convention.",
        "In {plan}, mark end {end} in {color}. Use the plan's documented origin and loom viewpoint.",
        "Add a {color} marker to the end labeled {end} on {plan}; check how that plan numbers its warp first.",
    )
)
MARKED = Assistant(
    (
        "Marked {result.plan} in {result.color} at slot {result.front_left_slot}, counted from 1 at the front-left.",
    )
)

SCHEMA = Schema(
    id="weaving_warp_thread_reference",
    offer_all_tools=True,
    tools=(
        Tool(
            "warp_count",
            ("read_warp_end_count", "get_threaded_width"),
            (
                "Read the number of loaded warp ends in a named plan.",
                "Get a loom plan's width in ends, independent of numbering origin.",
            ),
            (P(("plan", "warp_plan")),),
        ),
        Tool(
            "convention",
            ("read_numbering_convention", "lookup_loom_reference"),
            (
                "Read the warp count and saved zero-or-one origin, first edge, and viewing side if recorded.",
                "Load the plan's numbering convention; distinguish missing settings from explicit ones.",
            ),
            (P(("plan", "warp_plan")),),
        ),
        Tool(
            "front_slot",
            ("resolve_warp_end_slot", "map_to_front_left_slot"),
            (
                "Convert a valid warp label to a one-based front-left slot; report an error for an out-of-range label.",
                "Map an end label using warp count, first number, counting edge, and viewing side, or report its allowed range.",
            ),
            (
                P(("end", "end_label")),
                P(("ends", "warp_width")),
                P(("start", "first_number")),
                P(("edge", "counting_edge")),
                P(("view", "looking_from")),
            ),
        ),
        Tool(
            "add_marker",
            ("add_warp_plan_marker", "mark_physical_warp_slot"),
            (
                "Record a colored marker at a valid one-based front-left slot in the practice plan.",
                "Set a plan marker by physical slot counted from 1 at the loom's front-left; reject out-of-range slots.",
            ),
            (
                P(("plan", "warp_plan")),
                P(("slot", "front_left_slot")),
                P(("color", "marker_color")),
            ),
        ),
        Tool(
            "find_dent",
            ("locate_reed_dent", "find_dent_and_position"),
            (
                "Convert a one-based front-left warp slot to dent and position at uniform ends per dent.",
                "Find a physical thread's dent and one-based within-dent position from the front-left.",
            ),
            (P(("slot", "front_left_slot")), P(("per_dent", "ends_per_dent"))),
        ),
    ),
    tasks=(
        Task(
            "map_with_explicit_reference",
            (
                (
                    User(
                        (
                            "There are {ends} warp ends. Viewed from the {view}, number from {start} at the {edge}. What's end {end} as a one-based front-left slot?",
                            "Convert label {end} to a slot starting at 1 at front-left. Width {ends}; the label sequence starts at {start} on the {edge} when seen from the {view}.",
                            "On {ends} threads, I count from {start} at the {edge} looking from the {view}. Give me the front-left slot (starting at 1) for label {end}; don't mark it.",
                        )
                    ),
                    Call(
                        "front_slot",
                        end="{end}",
                        ends="{ends}",
                        start="{start}",
                        edge="{edge}",
                        view="{view}",
                    ),
                    Assistant(
                        (
                            "End {end} is slot {result.slot} counted from 1 at the front-left.",
                        )
                    ),
                ),
            ),
            CASES,
        ),
        Task(
            "read_width_then_map",
            (
                (
                    User(
                        (
                            "Look up the width of {plan} and convert label {end} to a one-based front-left slot. For this job use origin {start} on the {edge}, viewed from the {view}.",
                            "For {plan}, how far from front-left (first slot is 1) is end {end}? Use the saved end count, but number from {start} at the {edge} as seen from the {view}.",
                            "I have the numbering for {plan} ({start} first, {edge} edge from the {view}) but not its warp count. Look up the count and map label {end} to its 1-based front-left slot.",
                        )
                    ),
                    COUNT,
                    Call(
                        "front_slot",
                        end="{end}",
                        ends="{width.ends}",
                        start="{start}",
                        edge="{edge}",
                        view="{view}",
                    ),
                    Assistant(
                        (
                            "With {width.ends} ends, label {end} is slot {result.slot} counted from 1 at the front-left.",
                        )
                    ),
                ),
            ),
            CASES,
        ),
        Task(
            "mark_with_recorded_reference",
            (
                (
                    MARK_NAMED_END,
                    READ,
                    Call(
                        "front_slot",
                        save_as="physical",
                        end="{end}",
                        ends="{numbering.ends}",
                        start="{numbering.start}",
                        edge="{numbering.edge}",
                        view="{numbering.view}",
                    ),
                    Call(
                        "add_marker",
                        plan="{plan}",
                        slot="{physical.slot}",
                        color="{color}",
                    ),
                    MARKED,
                ),
            ),
            cases_with_convention("recorded"),
        ),
        Task(
            "hold_marker_for_invalid_label",
            (
                (
                    MARK_NAMED_END,
                    READ,
                    Call(
                        "front_slot",
                        end="{end}",
                        ends="{numbering.ends}",
                        start="{numbering.start}",
                        edge="{numbering.edge}",
                        view="{numbering.view}",
                    ),
                    Assistant(
                        (
                            "I didn't add the marker. {result.error} Which label should I use?",
                        )
                    ),
                ),
            ),
            cases_with_convention("recorded", invalid_label=True),
        ),
        Task(
            "hold_marker_without_convention",
            (
                (
                    MARK_NAMED_END,
                    READ,
                    Assistant(
                        (
                            "I haven't added the marker. {numbering.detail} Is the first label 0 or 1, and is it on the left or right when viewed from which side of the loom?",
                        )
                    ),
                ),
            ),
            cases_with_convention("missing"),
        ),
        Task(
            "mark_known_physical_slot",
            (
                (
                    User(
                        (
                            "Add a {color} marker in {plan} at slot {slot}, counted from 1 at the front-left.",
                            "Mark physical slot {slot} in {color} on {plan}; that's one-based from the loom's front-left, not a plan end label.",
                            "For {plan}, set a {color} marker at physical slot {slot} in front-left numbering starting at 1.",
                        )
                    ),
                    Call("add_marker", plan="{plan}", slot="{slot}", color="{color}"),
                    MARKED,
                ),
            ),
            CASES,
        ),
        Task(
            "group_physical_slot_into_dent",
            (
                (
                    User(
                        (
                            "From front-left, physical slot {slot} is counted from 1. With {per_dent} ends per dent, which dent and position is that?",
                            "Reed is threaded uniformly {per_dent} per dent. Give the dent and position for warp slot {slot}, one-based from front-left.",
                            "Where does slot {slot} (front-left, starting at 1) sit in the reed when each dent holds {per_dent} ends?",
                        )
                    ),
                    Call("find_dent", slot="{slot}", per_dent="{per_dent}"),
                    Assistant(
                        (
                            "Dent {result.dent} from front-left, position {result.within} within that dent.",
                        )
                    ),
                ),
            ),
            CASES,
        ),
    ),
)

SIMULATIONS = {
    "warp_count": (direct_case, warp_count),
    "convention": (direct_case, convention),
    "front_slot": (direct_case, front_slot),
    "add_marker": (direct_case, add_marker),
    "find_dent": (direct_case, find_dent),
}
