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
        names = rng.sample(("A", "B", "C", "D", "E", "F"), 3)
        durations = rng.sample(range(15, 121, 5), 3)
        entries = list(zip(names, durations))
        rng.shuffle(entries)
        yield {
            "slots": "; ".join(
                f"{name}={duration} minutes" for name, duration in entries
            )
        }


def prepare(*, task_id, case):
    entries = [entry.split("=") for entry in case["slots"].split("; ")]
    name, _ = max(entries, key=lambda entry: int(entry[1].split()[0]))
    return Decision(fields=case, arguments={"slot": name})


def resolve(slot):
    return f"Selected slot: {slot}"


def _free_durations(slots):
    return [entry.split("=")[1].split()[0] for entry in slots.split("; ")]


def total_free_cases(rng, count):
    for case in cases(rng, count):
        yield {"slot_durations": ", ".join(_free_durations(case["slots"]))}


def resolve_total_free(slot_durations):
    return str(sum(int(value) for value in slot_durations.split(", ")))


def gap_count_cases(rng, count):
    for case in cases(rng, count):
        durations = _free_durations(case["slots"])
        minimum = rng.choice((*durations, "15", "60", "125"))
        yield {"free_slot_minutes": ", ".join(durations), "minimum_minutes": minimum}


def resolve_gap_count(free_slot_minutes, minimum_minutes):
    minimum = int(minimum_minutes)
    return str(sum(int(value) >= minimum for value in free_slot_minutes.split(", ")))


_SLOT_BUFFERS = {"A": 5, "B": 10, "C": 0, "D": 15, "E": 20, "F": 10}


def buffer_cases(rng, count):
    for _ in range(count):
        yield {"slot_id": rng.choice(tuple(_SLOT_BUFFERS))}


def resolve_buffer(slot_id):
    return str(_SLOT_BUFFERS[slot_id])


SCHEMA = Schema(
    id="schedule_longest_free_slot",
    tools=(
        Tool(
            id="schedule_longest_free_slot",
            names=(
                "select_longest_free_slot",
                "choose_free_slot",
                "record_free_slot_choice",
                "acknowledge_free_slot",
                "report_selected_free_slot",
                "confirm_free_slot_selection",
                "register_free_slot_choice",
                "submit_selected_free_slot",
                "identify_chosen_free_slot",
                "set_selected_free_slot",
            ),
            descriptions=(
                "Acknowledge a selected free slot ID.",
                "Record a free slot selection.",
                "Return the supplied free slot identifier as selected.",
                "Acknowledge the chosen free slot by ID.",
                "Report the specified free slot as the selection.",
                "Record the provided free slot identifier.",
                "Confirm the supplied slot ID as the chosen free slot.",
                "Identify the free slot selected by its given ID.",
                "Return an acknowledgement of a free slot choice.",
                "Register the selected free slot identifier.",
            ),
            parameters=(Parameter(names=("slot", "slot_id")),),
        ),
        Tool(
            id="sum_free_slot_minutes",
            names=("sum_free_slot_minutes",),
            descriptions=("Add together the durations of all candidate free slots.",),
            parameters=(Parameter(("slot_durations",)),),
        ),
        Tool(
            id="get_slot_buffer_minutes",
            names=("get_slot_buffer_minutes",),
            descriptions=("Look up the reset time reserved around a specific slot.",),
            parameters=(Parameter(("slot_id",)),),
        ),
        Tool(
            id="count_gaps_large_enough",
            names=("count_gaps_large_enough",),
            descriptions=("Count gaps that meet a minimum duration.",),
            parameters=(
                Parameter(("free_slot_minutes",)),
                Parameter(("minimum_minutes",)),
            ),
        ),
        Tool(
            id="find_longest_booked_block",
            names=("find_longest_booked_block",),
            descriptions=("Return the ID of the longest occupied calendar block.",),
            parameters=(Parameter(("booked_blocks",)),),
        ),
    ),
    tasks=(
        Task(
            id="longest",
            traces=(
                (
                    User(
                        (
                            "Free slots and durations: {slots}. Select the longest free slot.",
                            "Choose the free slot with the greatest duration: {slots}.",
                            "Select the free slot ID with the most minutes in {slots}.",
                            "Which available slot lasts longest? {slots}. Select it.",
                            "From {slots}, choose the maximum-duration free slot.",
                            "Pick the free slot with the largest duration: {slots}.",
                            "Identify and select the longest opening among {slots}.",
                            "Use {slots} to select the slot with the greatest length.",
                            "Select the free slot that offers the most time: {slots}.",
                            "Compare the free slot durations in {slots} and choose the longest.",
                            "Which slot in {slots} has the highest duration? Select it.",
                            "Please choose the longest free slot from {slots}.",
                        )
                    ),
                    Call("schedule_longest_free_slot"),
                    Assistant(("{result}.", "{result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="total_free",
            traces=(
                (
                    User(
                        (
                            "The available blocks last {slot_durations} minutes. How many free minutes do they provide altogether?",
                            "Add up the minutes across these free blocks: {slot_durations}. I only need the combined time.",
                        )
                    ),
                    Call("sum_free_slot_minutes"),
                    Assistant(
                        (
                            "Total free time: {result} minutes.",
                            "Those blocks provide {result} minutes in all.",
                        )
                    ),
                ),
            ),
            cases=total_free_cases,
        ),
        Task(
            id="gap_count",
            traces=(
                (
                    User(
                        (
                            "Our free blocks last {free_slot_minutes} minutes. How many last at least {minimum_minutes} minutes?",
                            "Count the gaps that can fit a {minimum_minutes}-minute meeting, allowing an exact fit. Gap lengths in minutes: {free_slot_minutes}.",
                        )
                    ),
                    Call("count_gaps_large_enough"),
                    Assistant(
                        (
                            "Qualifying gaps: {result}.",
                            "The number of gaps that fit is {result}.",
                        )
                    ),
                ),
            ),
            cases=gap_count_cases,
        ),
        Task(
            id="buffer",
            traces=(
                (
                    User(
                        (
                            "What reset buffer is set aside around slot {slot_id} in the sample calendar?",
                            "How many minutes of turnaround time does the calendar reserve for slot {slot_id}?",
                        )
                    ),
                    Call("get_slot_buffer_minutes"),
                    Assistant(
                        (
                            "Reserved buffer: {result} minutes.",
                            "The calendar reserves {result} minutes for reset.",
                        )
                    ),
                ),
            ),
            cases=buffer_cases,
        ),
    ),
)


SIMULATIONS = {
    "schedule_longest_free_slot": (prepare, resolve),
    "sum_free_slot_minutes": (direct_case, resolve_total_free),
    "count_gaps_large_enough": (direct_case, resolve_gap_count),
    "get_slot_buffer_minutes": (direct_case, resolve_buffer),
}
