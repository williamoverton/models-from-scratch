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
        names = rng.sample(("A", "B", "C", "D", "E"), 3)
        capacities = rng.sample(range(8, 25), 3)
        size = rng.randint(8, max(capacities))
        groups = "; ".join(
            f"{name}: {capacity}" for name, capacity in zip(names, capacities)
        )
        yield {"groups": groups, "size": str(size)}


def prepare(*, task_id, case):
    groups = [
        (name, int(capacity))
        for name, capacity in (
            entry.split(": ") for entry in case["groups"].split("; ")
        )
    ]
    name, _ = min(
        (item for item in groups if item[1] >= int(case["size"])),
        key=lambda item: (item[1], item[0]),
    )
    return Decision(fields=case, arguments={"group": name})


def resolve(group):
    return f"Selected group: {group}."


MEETING_TIMES = {
    "A": "Monday 09:00",
    "B": "Tuesday 14:00",
    "C": "Wednesday 11:00",
    "D": "Thursday 10:00",
    "E": "Friday 15:30",
}


def exact_fit_cases(rng, count):
    for _ in range(count):
        names = rng.sample(tuple(MEETING_TIMES), rng.randint(3, 5))
        size = rng.randint(10, 22)
        matches = rng.randrange(len(names) + 1)
        offsets = [0] * matches + rng.choices((-2, -1, 1, 2), k=len(names) - matches)
        rng.shuffle(offsets)
        groups = "; ".join(
            f"{name}: {size + offset}" for name, offset in zip(names, offsets)
        )
        yield {"groups": groups, "size": str(size)}


def total_seat_cases(rng, count):
    for case in cases(rng, count):
        yield {"groups": case["groups"]}


def meeting_cases(rng, count):
    for _ in range(count):
        yield {"group_id": rng.choice(tuple(MEETING_TIMES))}


def pair_count_cases(rng, count):
    for _ in range(count):
        yield {"size": str(rng.randint(1, 35))}


def group_seats(groups):
    return [int(entry.split(":", 1)[1]) for entry in groups.split(";")]


def resolve_count_lab_group_exact_fits(groups, size):
    return str(group_seats(groups).count(int(size)))


def resolve_sum_lab_group_seats(groups):
    return str(sum(group_seats(groups)))


def resolve_get_lab_group_meeting_time(group_id):
    return MEETING_TIMES[group_id]


def resolve_estimate_lab_pair_count(size):
    return str(int(size) // 2)


SCHEMA = Schema(
    id="education_lab_group_capacity",
    tools=(
        Tool(
            id="education_lab_group_capacity",
            names=(
                "select_lab_group",
                "record_lab_group",
                "report_lab_group",
                "record_selected_group",
                "report_selected_lab_group",
                "register_lab_group_selection",
                "identify_lab_group",
                "return_lab_group_selection",
                "report_group_id",
                "record_group_selection",
            ),
            descriptions=(
                "Record the selected lab group ID.",
                "Report the selected lab group.",
                "Report the supplied selected lab group ID.",
                "Record the specified lab group selection.",
                "Report the selected lab group identifier.",
                "Register the supplied lab group selection.",
                "Identify the given selected lab group.",
                "Return the supplied lab group selection.",
                "Report the selected lab group by ID.",
                "Record the supplied selected group ID.",
            ),
            parameters=(Parameter(names=("group", "group_id")),),
        ),
        Tool(
            id="sum_lab_group_seats",
            names=("sum_lab_group_seats",),
            descriptions=("Add the open seats across all lab groups.",),
            parameters=(Parameter(("groups",)),),
        ),
        Tool(
            id="count_lab_group_exact_fits",
            names=("count_lab_group_exact_fits",),
            descriptions=("Count groups with exactly the requested seats.",),
            parameters=(
                Parameter(("groups",)),
                Parameter(("size",)),
            ),
        ),
        Tool(
            id="get_lab_group_meeting_time",
            names=("get_lab_group_meeting_time",),
            descriptions=("Look up when an identified lab group meets.",),
            parameters=(Parameter(("group_id",)),),
        ),
        Tool(
            id="estimate_lab_pair_count",
            names=("estimate_lab_pair_count",),
            descriptions=("Count full student pairs for lab work.",),
            parameters=(Parameter(("size",)),),
        ),
    ),
    tasks=(
        Task(
            id="select",
            traces=(
                (
                    User(
                        (
                            "Lab group available seats: {groups}. Place {size} students together in the group with the fewest seats that fits; break ties by group ID alphabetically. Select the group.",
                            "Choose a lab group for {size} students from {groups}. Use the smallest available seat count that fits everyone, breaking ties alphabetically by group ID.",
                            "Available lab seats are {groups}. Fit all {size} students into one group with the fewest sufficient seats; resolve ties alphabetically by ID.",
                            "Which group should take {size} students together? Capacities available: {groups}. Pick the smallest fitting group, then the alphabetically first ID if tied.",
                            "Assign {size} students to one of these lab groups: {groups}. Select the fewest available seats that accommodate them, with alphabetical group ID tie-breaking.",
                            "From {groups}, select the group with the smallest available capacity at least {size}; if tied, choose the alphabetically first group ID. Keep the students together.",
                            "Lab groups have available seats {groups}. Place the {size} students together in the tightest fit, breaking ties alphabetically by group ID.",
                            "Find a single group for {size} students among {groups}; minimize sufficient available seats and break equal-capacity ties by alphabetical group ID.",
                            "For {size} students, choose from {groups} the group with fewest available seats that fits them all. Use alphabetical ID order for ties.",
                            "Select a lab group from {groups} for all {size} students: use the lowest adequate seat count, then alphabetical group ID for a tie.",
                            "The lab needs one group for {size} students. Available seats: {groups}. Pick the smallest fitting capacity and break ties alphabetically by group ID.",
                        )
                    ),
                    Call("education_lab_group_capacity"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="exact_fits",
            traces=(
                (
                    User(
                        (
                            "Open lab seats by group: {groups}. How many groups could take exactly {size} students without empty seats?",
                            "From {groups}, count groups with precisely {size} places open; do not choose a group.",
                        )
                    ),
                    Call("count_lab_group_exact_fits"),
                    Assistant(("Number of exact-fit groups: {result}.",)),
                ),
            ),
            cases=exact_fit_cases,
        ),
        Task(
            id="total_seats",
            traces=(
                (
                    User(
                        (
                            "The open seats by group are {groups}. How many seats are available in total?",
                            "Add all the open lab seats in this list: {groups}.",
                        )
                    ),
                    Call("sum_lab_group_seats"),
                    Assistant(("There are {result} open seats in total.",)),
                ),
            ),
            cases=total_seat_cases,
        ),
        Task(
            id="meeting_time",
            traces=(
                (
                    User(
                        (
                            "When does group {group_id} meet in the sample lab timetable?",
                            "Find the scheduled day and time for lab group {group_id} in the sample timetable.",
                        )
                    ),
                    Call("get_lab_group_meeting_time"),
                    Assistant(("The group meets {result}.",)),
                ),
            ),
            cases=meeting_cases,
        ),
        Task(
            id="pairs",
            traces=(
                (
                    User(
                        (
                            "How many two-person teams can be formed from {size} students, ignoring any student left over?",
                            "Split {size} lab students into pairs and report only the number of complete pairs.",
                        )
                    ),
                    Call("estimate_lab_pair_count"),
                    Assistant(("Full pairs: {result}.",)),
                ),
            ),
            cases=pair_count_cases,
        ),
    ),
)


SIMULATIONS = {
    "education_lab_group_capacity": (prepare, resolve),
    "count_lab_group_exact_fits": (direct_case, resolve_count_lab_group_exact_fits),
    "sum_lab_group_seats": (direct_case, resolve_sum_lab_group_seats),
    "get_lab_group_meeting_time": (direct_case, resolve_get_lab_group_meeting_time),
    "estimate_lab_pair_count": (direct_case, resolve_estimate_lab_pair_count),
}
