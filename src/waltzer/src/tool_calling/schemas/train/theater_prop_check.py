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
        required = rng.sample(("lantern", "letter", "crown", "sword", "book", "hat"), 3)
        missing = rng.choice(required)
        present = [prop for prop in required if prop != missing]
        rng.shuffle(present)
        yield {
            "missing": missing,
            "required": ", ".join(required),
            "present": ", ".join(present),
        }


def prepare(*, task_id, case):
    return Decision(fields=case, arguments={"prop": case["missing"]})


def resolve(prop):
    return f"Missing prop: {prop}"


_PROP_BINS = {
    "lantern": "rack A / bin 2",
    "letter": "flat file / drawer 3",
    "crown": "rack B / bin 1",
    "book": "rack C / bin 4",
    "hat": "rack B / bin 5",
    "cup": "rack A / bin 6",
}


def unlisted_prop_cases(rng, count):
    for index in range(count):
        props = rng.sample(tuple(_PROP_BINS), 5)
        required = props[:3]
        present = props[1:3] + props[3 : 4 + index % 2]
        rng.shuffle(present)
        yield {"required": ", ".join(required), "present": ", ".join(present)}


def prop_checklist_cases(rng, count):
    for _ in range(count):
        yield {
            "required": ", ".join(
                rng.sample(tuple(_PROP_BINS), rng.randrange(1, len(_PROP_BINS) + 1))
            )
        }


def prop_storage_cases(rng, count):
    for _ in range(count):
        yield {
            "prop_ids": ", ".join(rng.sample(tuple(_PROP_BINS), rng.randrange(1, 5)))
        }


def prop_condition_cases(rng, count):
    for _ in range(count):
        yield {
            "prop": rng.choice(tuple(_PROP_BINS)),
            "condition": rng.choice(
                (
                    "ready for use",
                    "needs dusting",
                    "paint chipped",
                    "set aside for repair",
                )
            ),
        }


def resolve_unlisted_props(required, present):
    checklist = set(required.split(", "))
    return (
        ", ".join(prop for prop in present.split(", ") if prop not in checklist)
        or "none"
    )


def resolve_required_count(required):
    count = len(required.split(", "))
    return f"{count} prop" if count == 1 else f"{count} props"


def resolve_prop_storage(prop_ids):
    return "; ".join(f"{prop}: {_PROP_BINS[prop]}" for prop in prop_ids.split(", "))


def resolve_prop_condition(prop, condition):
    return f"{prop}: condition recorded as {condition}"


SCHEMA = Schema(
    id="theater_prop_check",
    tools=(
        Tool(
            id="theater_prop_check",
            names=(
                "record_missing_prop",
                "flag_missing_prop",
                "report_missing_prop",
                "show_missing_prop",
                "identify_missing_prop",
                "return_missing_prop",
                "report_absent_prop",
                "display_missing_prop",
                "state_missing_prop",
                "specify_missing_prop",
            ),
            descriptions=(
                "Report the specified missing prop.",
                "Record the name of a missing prop.",
                "Flag the given prop as missing.",
                "Return the supplied missing prop name.",
                "Show which prop is missing.",
                "Identify a missing prop by name.",
                "Report the provided missing prop.",
                "Display the name of the absent prop.",
                "State the missing prop.",
                "Report a prop absent from the checklist.",
            ),
            parameters=(Parameter(names=("prop", "prop_name")),),
        ),
        Tool(
            id="count_required_props",
            names=("count_required_props",),
            descriptions=("Count the props listed on the scene checklist.",),
            parameters=(Parameter(("required",)),),
        ),
        Tool(
            id="find_unlisted_stage_props",
            names=("find_unlisted_stage_props",),
            descriptions=(
                "Identify present props that do not appear on the required checklist.",
            ),
            parameters=(Parameter(("required",)), Parameter(("present",))),
        ),
        Tool(
            id="list_prop_storage_locations",
            names=("list_prop_storage_locations",),
            descriptions=("Look up storage bins for the specified theater props.",),
            parameters=(Parameter(("prop_ids",)),),
        ),
        Tool(
            id="record_prop_condition",
            names=("record_prop_condition",),
            descriptions=("Save a condition note for a prop already in inventory.",),
            parameters=(Parameter(("prop",)), Parameter(("condition",))),
        ),
    ),
    tasks=(
        Task(
            id="check",
            traces=(
                (
                    User(
                        (
                            "Required props: {required}. Present props: {present}. Record the one missing prop.",
                            "Which one required prop is missing? Required: {required}; present: {present}.",
                            "Compare required props {required} against those present, {present}; record the absent prop.",
                            "From the required list {required}, which prop is absent from {present}? Record it.",
                            "The checklist calls for {required}; we have {present}. Identify the missing prop.",
                            "Inventory {present} against requirements {required} and report the one missing prop.",
                            "A production needs {required}, but has {present}. Record the missing item.",
                            "Find the sole missing prop: required {required}; available {present}.",
                            "Given required props {required} and present props {present}, report the missing one.",
                            "Which prop must be flagged missing when {required} are required and {present} are present?",
                            "The required set is {required}; the present set is {present}. Identify the missing prop.",
                            "Record the prop not present in {present} from the required props {required}.",
                        )
                    ),
                    Call("theater_prop_check"),
                    Assistant(("{result}.", "{result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="find_unlisted_stage_props",
            traces=(
                (
                    User(
                        (
                            "Onstage: {present}. Checklist: {required}. Which props are onstage but not on the checklist? Do not report missing props.",
                            "Find the extra props present onstage in {present} when the scene calls for {required}. List extras in stage-list order.",
                        )
                    ),
                    Call("find_unlisted_stage_props"),
                    Assistant(
                        (
                            "Unlisted stage props: {result}.",
                            "These props are onstage but not required: {result}.",
                        )
                    ),
                ),
            ),
            cases=unlisted_prop_cases,
        ),
        Task(
            id="count_required_props",
            traces=(
                (
                    User(
                        (
                            "The scene checklist lists {required}. How many props are required?",
                            "Count the items on this required props list: {required}. Do not check whether they are onstage.",
                        )
                    ),
                    Call("count_required_props"),
                    Assistant(
                        (
                            "Number of required props: {result}.",
                            "The checklist contains {result}.",
                        )
                    ),
                ),
            ),
            cases=prop_checklist_cases,
        ),
        Task(
            id="list_prop_storage_locations",
            traces=(
                (
                    User(
                        (
                            "Where are these props stored in the sample inventory: {prop_ids}? Give a location for each, in the supplied order.",
                            "Find the storage label or bin for each of {prop_ids} in the theater inventory.",
                        )
                    ),
                    Call("list_prop_storage_locations"),
                    Assistant(
                        (
                            "Storage locations: {result}.",
                            "The props are filed as follows: {result}.",
                        )
                    ),
                ),
            ),
            cases=prop_storage_cases,
        ),
        Task(
            id="record_prop_condition",
            traces=(
                (
                    User(
                        (
                            "Make this condition note on the inventory entry for the {prop}: {condition}.",
                            "For the {prop} already in inventory, record its condition as “{condition}”.",
                        )
                    ),
                    Call("record_prop_condition"),
                    Assistant(("{result}.", "Inventory note: {result}.")),
                ),
            ),
            cases=prop_condition_cases,
        ),
    ),
)


SIMULATIONS = {
    "theater_prop_check": (prepare, resolve),
    "find_unlisted_stage_props": (direct_case, resolve_unlisted_props),
    "count_required_props": (direct_case, resolve_required_count),
    "list_prop_storage_locations": (direct_case, resolve_prop_storage),
    "record_prop_condition": (direct_case, resolve_prop_condition),
}
