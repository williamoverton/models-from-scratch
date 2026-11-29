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
        booths = rng.sample(("B101", "B102", "B103", "B104", "B105"), 3)
        required = rng.randint(3, 8)
        sizes = [
            rng.randint(1, required - 1),
            *rng.sample(range(required, required + 8), 2),
        ]
        eligible = [rng.choice((True, False)), True, rng.choice((True, False))]
        options = list(zip(sizes, eligible))
        rng.shuffle(options)
        rows = [
            (booth, size, allowed) for booth, (size, allowed) in zip(booths, options)
        ]
        details = "; ".join(
            f"{booth}: {size} sq m, {'eligible' if allowed else 'ineligible'}"
            for booth, size, allowed in rows
        )
        yield {"required": required, "rows": rows, "booths": details}


def prepare(*, task_id, case):
    booth = min(
        (row for row in case["rows"] if row[2] and row[1] >= case["required"]),
        key=lambda row: row[1],
    )[0]
    return Decision(fields=case, arguments={"booth": booth})


def resolve(booth):
    return f"Assigned booth: {booth}"


_DISPLAY_RULES = {
    "B101": "Tabletop signs only",
    "B102": "No freestanding displays",
    "B103": "Maximum display height 1.8 m",
    "B104": "Displays must remain behind the booth line",
    "B105": "Fabric backdrops only",
}


def _dimensions_cases(rng, count):
    for _ in range(count):
        yield {
            "width_metres": str(rng.randint(2, 12)),
            "depth_metres": str(rng.randint(2, 8)),
        }


def _display_cases(rng, count):
    for _ in range(count):
        yield {"booth_id": rng.choice(tuple(_DISPLAY_RULES))}


def _eligibility_cases(rng, count):
    for _ in range(count):
        booths = rng.sample(tuple(_DISPLAY_RULES), rng.randint(2, 5))
        yield {
            "booths": "; ".join(
                f"{booth}: {rng.choice(('eligible', 'ineligible'))}" for booth in booths
            )
        }


def _waitlist_cases(rng, count):
    for _ in range(count):
        yield {"vendor_id": f"V-{rng.randint(100, 999)}"}


def _count_ineligible_booths(booths):
    return f"{booths.count(': ineligible')} booths"


def _estimate_booth_flooring_area(width_metres, depth_metres):
    return f"{int(width_metres) * int(depth_metres)} m²"


def _read_booth_display_rules(booth_id):
    return _DISPLAY_RULES[booth_id]


def _label_vendor_waitlist_entry(vendor_id):
    return f"WAITLIST/{vendor_id}"


SCHEMA = Schema(
    id="events_vendor_assignment",
    tools=(
        Tool(
            id="events_vendor_assignment",
            names=(
                "assign_vendor_booth",
                "record_booth_assignment",
                "confirm_vendor_booth",
                "record_selected_booth",
                "assign_selected_booth",
                "acknowledge_booth_choice",
                "report_booth_assignment",
                "confirm_booth_identifier",
                "record_vendor_space",
                "mark_assigned_booth",
            ),
            descriptions=(
                "Record the booth assigned to the vendor.",
                "Assign the selected booth ID.",
                "Confirm the supplied booth assignment.",
                "Record the chosen booth identifier.",
                "Acknowledge the booth selected for the vendor.",
                "Assign the provided booth to the vendor.",
                "Report the booth that was assigned.",
                "Record the selected vendor booth.",
                "Confirm the named booth ID.",
                "Mark the supplied booth as assigned.",
            ),
            parameters=(Parameter(names=("booth", "booth_id")),),
        ),
        Tool(
            id="estimate_booth_flooring_area",
            names=("estimate_booth_flooring_area",),
            descriptions=("Compute flooring needed for a rectangular booth.",),
            parameters=(
                Parameter(("width_metres",)),
                Parameter(("depth_metres",)),
            ),
        ),
        Tool(
            id="read_booth_display_rules",
            names=("read_booth_display_rules",),
            descriptions=("Get the display restrictions for a booth.",),
            parameters=(Parameter(("booth_id",)),),
        ),
        Tool(
            id="count_ineligible_booths",
            names=("count_ineligible_booths",),
            descriptions=("Count booth entries marked ineligible.",),
            parameters=(Parameter(("booths",)),),
        ),
        Tool(
            id="label_vendor_waitlist_entry",
            names=("label_vendor_waitlist_entry",),
            descriptions=("Return a waitlist label for a vendor application.",),
            parameters=(Parameter(("vendor_id",)),),
        ),
    ),
    tasks=(
        Task(
            id="assign",
            traces=(
                (
                    User(
                        (
                            "A vendor needs at least {required} sq m. Assign the smallest eligible booth that fits: {booths}.",
                            "Select the eligible booth with the least space that is at least {required} sq m: {booths}.",
                            "Assign a vendor needing {required} sq m to the smallest eligible booth that accommodates them: {booths}.",
                            "Booth options: {booths}. Choose the smallest eligible one with at least {required} sq m for the vendor.",
                            "Which eligible booth has the least space while fitting a vendor requiring {required} sq m? Assign it from {booths}.",
                            "A vendor requires at least {required} sq m. From {booths}, assign the smallest booth that is eligible and large enough.",
                            "Choose a booth for a {required} sq m minimum requirement: {booths}. It must be eligible and the smallest fitting one.",
                            "Review {booths} and assign the smallest eligible booth of at least {required} sq m.",
                            "Find the least spacious eligible booth that meets the vendor's {required} sq m minimum and assign it: {booths}.",
                            "Assign the vendor to the smallest eligible booth that fits {required} sq m or more: {booths}.",
                            "Given booth sizes and eligibility {booths}, select the smallest eligible space no smaller than {required} sq m.",
                            "The vendor needs {required} sq m minimum. Assign the tightest-fitting eligible booth among {booths}.",
                        )
                    ),
                    Call("events_vendor_assignment"),
                    Assistant(("{result}.", "{result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="count_ineligible_booths",
            traces=(
                (
                    User(
                        (
                            "Eligibility list: {booths}. How many are ineligible? Do not assign a booth.",
                            "For {booths}, tally the entries that cannot be assigned, without recording a selection.",
                        )
                    ),
                    Call("count_ineligible_booths"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=_eligibility_cases,
        ),
        Task(
            id="estimate_booth_flooring_area",
            traces=(
                (
                    User(
                        (
                            "A rectangular booth is {width_metres} m wide and {depth_metres} m deep. What area must the floor covering span?",
                            "How many square metres of flooring cover a {width_metres}-metre by {depth_metres}-metre stand?",
                        )
                    ),
                    Call("estimate_booth_flooring_area"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=_dimensions_cases,
        ),
        Task(
            id="read_booth_display_rules",
            traces=(
                (
                    User(
                        (
                            "What restriction applies to displays at {booth_id} in the sample expo manual?",
                            "Find the sample exhibitor rule for putting up signs or displays at stand {booth_id}.",
                        )
                    ),
                    Call("read_booth_display_rules"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=_display_cases,
        ),
        Task(
            id="label_vendor_waitlist_entry",
            traces=(
                (
                    User(
                        (
                            "Create the demo waitlist reference for vendor application {vendor_id} using WAITLIST followed by a slash and the vendor ID.",
                            "Give just the mock queue label for {vendor_id}, prefixed with WAITLIST/.",
                        )
                    ),
                    Call("label_vendor_waitlist_entry"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=_waitlist_cases,
        ),
    ),
)


SIMULATIONS = {
    "events_vendor_assignment": (prepare, resolve),
    "count_ineligible_booths": (direct_case, _count_ineligible_booths),
    "estimate_booth_flooring_area": (direct_case, _estimate_booth_flooring_area),
    "read_booth_display_rules": (direct_case, _read_booth_display_rules),
    "label_vendor_waitlist_entry": (direct_case, _label_vendor_waitlist_entry),
}
