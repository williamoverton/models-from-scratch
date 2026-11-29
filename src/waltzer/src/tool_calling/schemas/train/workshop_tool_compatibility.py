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


TOOLS = {"T1": 6, "T2": 8, "T3": 10, "T4": 12, "T5": 6, "T6": 8}


def cases(rng, count):
    for _ in range(count):
        tool = rng.choice(tuple(TOOLS))
        size = rng.choice(
            (
                TOOLS[tool],
                rng.choice(tuple(n for n in (6, 8, 10, 12) if n != TOOLS[tool])),
            )
        )
        yield {"tool": tool, "size": str(size)}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(tool, size):
    return "compatible" if TOOLS[tool] == int(size) else "not compatible"


STORAGE = {
    "T1": "rack A, bin 2",
    "T2": "rack A, bin 5",
    "T3": "rack C, bin 1",
    "T4": "rack B, bin 4",
    "T5": "rack C, bin 2",
    "T6": "rack B, bin 1",
}
# Each sample attachment record lists thread pitch in mm and body material.
ATTACHMENTS = {
    "Jade-6": ("1.00", "stainless steel"),
    "Aster-8": ("1.25", "brass"),
    "Lumen-10": ("1.50", "anodized aluminum"),
    "Mica-12": ("1.75", "zinc-plated steel"),
}


def storage_cases(rng, count):
    for _ in range(count):
        yield {"tool": rng.choice(tuple(STORAGE))}


def attachment_cases(rng, count):
    for _ in range(count):
        yield {"attachment": rng.choice(tuple(ATTACHMENTS))}


def size_pair_cases(rng, count):
    sizes = (4, 5, 6, 8, 10, 12, 16)
    for _ in range(count):
        yield {"size_a": str(rng.choice(sizes)), "size_b": str(rng.choice(sizes))}


def resolve_look_up_tool_storage_location(tool):
    return STORAGE[tool]


def resolve_lookup_attachment_thread_pitch(attachment):
    return f"{ATTACHMENTS[attachment][0]} mm"


def resolve_compare_attachment_nominal_sizes(size_a, size_b):
    return f"{abs(int(size_a) - int(size_b))} mm"


def resolve_lookup_attachment_material(attachment):
    return ATTACHMENTS[attachment][1]


SCHEMA = Schema(
    id="workshop_tool_compatibility",
    tools=(
        Tool(
            id="workshop_tool_compatibility",
            names=(
                "check_tool_attachment",
                "check_attachment_compatibility",
                "compare_tool_fitting",
                "check_tool_fit",
                "verify_attachment_size",
                "assess_tool_attachment",
                "match_attachment_size",
                "determine_tool_compatibility",
                "check_sample_tool_fit",
                "compare_fitting_size",
            ),
            descriptions=(
                "Check exact attachment-size equality with a tool fitting in the sample registry.",
                "Look up the sample tool fitting size and compare the attachment.",
                "Determine whether the attachment exactly matches the sample tool fitting.",
                "Compare an attachment size with the tool’s recorded sample fitting size.",
                "Check compatibility by exact size match in the sample registry.",
                "Verify the given attachment size against a sample tool fitting.",
                "Report whether a sample tool and attachment have equal fitting sizes.",
                "Check a tool’s sample fitting size against an attachment size in millimetres.",
                "Look up a sample tool and test exact attachment-size equality.",
                "Determine attachment compatibility using the sample tool registry.",
            ),
            parameters=(
                Parameter(names=("tool", "tool_id")),
                Parameter(names=("size", "attachment_size_mm")),
            ),
        ),
        Tool(
            id="lookup_attachment_thread_pitch",
            names=("lookup_attachment_thread_pitch",),
            descriptions=(
                "Read the thread pitch specified for a named attachment model.",
            ),
            parameters=(Parameter(("attachment",)),),
        ),
        Tool(
            id="compare_attachment_nominal_sizes",
            names=("compare_attachment_nominal_sizes",),
            descriptions=(
                "Return the millimeter difference between two supplied attachment sizes.",
            ),
            parameters=(Parameter(("size_a",)), Parameter(("size_b",))),
        ),
        Tool(
            id="look_up_tool_storage_location",
            names=("look_up_tool_storage_location",),
            descriptions=("Find the workshop storage location recorded for a tool.",),
            parameters=(Parameter(("tool",)),),
        ),
        Tool(
            id="lookup_attachment_material",
            names=("lookup_attachment_material",),
            descriptions=(
                "Return the material listed for an attachment model rather than evaluating fit.",
            ),
            parameters=(Parameter(("attachment",)),),
        ),
    ),
    tasks=(
        Task(
            id="compatibility",
            traces=(
                (
                    User(
                        (
                            "Does a {size} mm attachment fit tool {tool} in the sample registry? The sizes must match exactly.",
                            "Check whether tool {tool} accepts a {size} mm attachment using its recorded fitting size; an exact match is required.",
                            "Compare tool {tool} with a {size} mm attachment in the sample registry; compatibility requires exact size equality.",
                            "Using the sample fitting size for {tool}, determine whether a {size} mm attachment matches exactly.",
                            "Is a {size} mm attachment compatible with sample tool {tool}? Its fitting size must be identical.",
                            "Check the sample registry fitting for tool {tool} against {size} mm; only an exact match fits.",
                            "Does tool {tool} accept an attachment measuring {size} mm? Use the sample registry and exact equality.",
                            "For sample tool {tool}, compare its recorded fitting size to {size} mm and report exact-match compatibility.",
                            "Determine if the {size} mm attachment fits {tool} in the sample registry, requiring equal sizes.",
                            "Look up sample tool {tool} and check whether its fitting exactly matches {size} mm.",
                            "Assess compatibility of tool {tool} and a {size} mm attachment using exact fitting-size equality in the sample registry.",
                            "Would a {size} mm attachment fit sample tool {tool}? Compare sizes exactly.",
                        )
                    ),
                    Call("workshop_tool_compatibility"),
                    Assistant(("The attachment is {result}.", "Result: {result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="look_up_tool_storage_location",
            traces=(
                (
                    User(
                        (
                            "Which rack and bin holds tool {tool} in the sample workshop?",
                            "Check the sample inventory for tool {tool} and give its rack and bin, not its attachment size.",
                        )
                    ),
                    Call("look_up_tool_storage_location"),
                    Assistant(("Tool storage: {result}.", "Look in {result}.")),
                ),
            ),
            cases=storage_cases,
        ),
        Task(
            id="lookup_attachment_thread_pitch",
            traces=(
                (
                    User(
                        (
                            "What thread pitch in millimeters is listed for attachment {attachment} in the sample catalog?",
                            "Read the distance from one thread to the next for sample attachment {attachment}; I do not need its nominal fitting diameter.",
                        )
                    ),
                    Call("lookup_attachment_thread_pitch"),
                    Assistant(
                        (
                            "The thread pitch is {result}.",
                            "Sample thread spacing: {result}.",
                        )
                    ),
                ),
            ),
            cases=attachment_cases,
        ),
        Task(
            id="compare_attachment_nominal_sizes",
            traces=(
                (
                    User(
                        (
                            "How many millimeters apart are nominal attachment sizes {size_a} mm and {size_b} mm? Give the absolute difference.",
                            "Compare {size_a} mm with {size_b} mm and report the non-negative difference in their nominal sizes.",
                        )
                    ),
                    Call("compare_attachment_nominal_sizes"),
                    Assistant(
                        (
                            "The sizes differ by {result}.",
                            "Absolute size difference: {result}.",
                        )
                    ),
                ),
            ),
            cases=size_pair_cases,
        ),
        Task(
            id="lookup_attachment_material",
            traces=(
                (
                    User(
                        (
                            "What is the body material of sample attachment {attachment}?",
                            "Look up what attachment {attachment} is made from in the sample catalog; no fit check is needed.",
                        )
                    ),
                    Call("lookup_attachment_material"),
                    Assistant(
                        ("The body is made of {result}.", "Catalog material: {result}.")
                    ),
                ),
            ),
            cases=attachment_cases,
        ),
    ),
)


SIMULATIONS = {
    "workshop_tool_compatibility": (prepare, resolve),
    "look_up_tool_storage_location": (prepare, resolve_look_up_tool_storage_location),
    "lookup_attachment_thread_pitch": (prepare, resolve_lookup_attachment_thread_pitch),
    "compare_attachment_nominal_sizes": (
        prepare,
        resolve_compare_attachment_nominal_sizes,
    ),
    "lookup_attachment_material": (prepare, resolve_lookup_attachment_material),
}
