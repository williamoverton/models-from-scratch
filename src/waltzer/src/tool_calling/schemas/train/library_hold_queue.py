from math import ceil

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
        ids = rng.sample(range(100, 999), 4)
        statuses = ["blocked", "eligible", "eligible", "blocked"]
        rng.shuffle(statuses)
        yield {
            "queue": "; ".join(
                f"P-{patron}={status}" for patron, status in zip(ids, statuses)
            )
        }


def prepare(*, task_id, case):
    entries = [entry.strip().split("=") for entry in case["queue"].split(";")]
    patron = next(patron for patron, status in entries if status == "eligible")
    return Decision(fields=case, arguments={"patron": patron})


def resolve(patron):
    return f"Hold assigned to {patron}"


PICKUP_BRANCHES = {
    "P-114": "Central",
    "P-207": "North",
    "P-312": "East",
    "P-425": "West",
}


def notice_cases(rng, count):
    for case in cases(rng, count):
        patrons = [entry.split("=")[0].strip() for entry in case["queue"].split(";")]
        yield {**case, "patron_id": rng.choice(patrons)}


def prepare_notice(*, task_id, case):
    patron_id = case["patron_id"]
    patrons = [entry.split("=")[0].strip() for entry in case["queue"].split(";")]
    return Decision(
        fields=case,
        arguments={
            "patron_id": patron_id,
            "queue_position": str(patrons.index(patron_id) + 1),
        },
    )


def resolve_notice(patron_id, queue_position):
    return f"{patron_id}, you are number {queue_position} in the hold queue"


def blocked_cases(rng, count):
    for _ in range(count):
        patrons = rng.sample(range(100, 999), rng.randint(3, 6))
        yield {
            "queue": "; ".join(
                f"P-{patron}={rng.choice(('blocked', 'eligible'))}"
                for patron in patrons
            )
        }


def resolve_blocked(queue):
    return str(sum(row.split("=")[1].strip() == "blocked" for row in queue.split(";")))


def pickup_cases(rng, count):
    for _ in range(count):
        yield {"patron_id": rng.choice(tuple(PICKUP_BRANCHES))}


def resolve_pickup(patron_id):
    return PICKUP_BRANCHES[patron_id]


def wait_cases(rng, count):
    for _ in range(count):
        yield {
            "queue_size": str(rng.randint(1, 40)),
            "weekly_returns": str(rng.randint(1, 15)),
        }


def resolve_wait(queue_size, weekly_returns):
    return str(ceil(7 * int(queue_size) / int(weekly_returns)))


SCHEMA = Schema(
    id="library_hold_queue",
    tools=(
        Tool(
            id="library_hold_queue",
            names=(
                "assign_library_hold",
                "allocate_hold_to_patron",
                "assign_hold_to_patron",
                "allocate_library_hold",
                "record_hold_assignment",
                "assign_available_hold",
                "allocate_available_hold",
                "assign_selected_patron_hold",
                "record_patron_hold_allocation",
                "assign_hold_by_patron_id",
            ),
            descriptions=(
                "Assign the available hold to the specified patron ID.",
                "Allocate a hold to a supplied patron.",
                "Record assignment of the available library hold to the selected patron.",
                "Assign the hold to the patron identified by the supplied ID.",
                "Allocate the available hold to a specified library patron.",
                "Record a hold allocation for the selected patron ID.",
                "Assign a library hold to the given patron.",
                "Allocate the hold using the chosen patron identifier.",
                "Record that the available hold is assigned to the specified patron.",
                "Assign the selected patron to the available library hold.",
            ),
            parameters=(Parameter(names=("patron", "patron_id")),),
        ),
        Tool(
            id="count_blocked_hold_entries",
            names=("count_blocked_hold_entries",),
            descriptions=("Count the blocked entries in a patron hold queue.",),
            parameters=(Parameter(("queue",)),),
        ),
        Tool(
            id="lookup_hold_pickup_branch",
            names=("lookup_hold_pickup_branch",),
            descriptions=("Read a patron's preferred pickup branch for a hold.",),
            parameters=(Parameter(("patron_id",)),),
        ),
        Tool(
            id="estimate_hold_wait_days",
            names=("estimate_hold_wait_days",),
            descriptions=(
                "Estimate the hold wait from queue size and the weekly return count.",
            ),
            parameters=(Parameter(("queue_size",)), Parameter(("weekly_returns",))),
        ),
        Tool(
            id="render_hold_queue_notice",
            names=("render_hold_queue_notice",),
            descriptions=("Draft a queue status notice without assigning a copy.",),
            parameters=(Parameter(("patron_id",)), Parameter(("queue_position",))),
        ),
    ),
    tasks=(
        Task(
            id="assign",
            traces=(
                (
                    User(
                        (
                            "Assign the available hold to the first eligible patron in this queue, listed front to back. Skip blocked patrons. Entries are patron=status: {queue}.",
                            "Queue order is front to back: {queue} (patron=status). Assign the hold to the earliest eligible patron, skipping blocked entries.",
                            "The queue {queue} runs front to back with entries patron=status. Skip blocked patrons and assign the available hold to the first eligible one.",
                            "Who should receive the available hold? In {queue}, patron=status entries run front to back; skip blocked patrons and assign it to the first eligible patron.",
                            "Read {queue} from front to back, where entries are patron=status. Assign the hold to the earliest eligible patron, passing over blocked patrons.",
                            "Allocate the available hold using queue {queue} (patron=status, front to back): skip blocked entries and choose the first eligible patron.",
                            "In this front-to-back queue {queue}, entries are patron=status. Bypass blocked patrons and assign the hold to the first eligible one.",
                            "Assign the available hold to the earliest eligible patron in {queue}; the patron=status list is ordered front to back, and blocked patrons are skipped.",
                            "Starting at the front of {queue}, find the first eligible patron and assign the hold. Entries are patron=status, ordered front to back; skip blocked patrons.",
                            "The hold queue is {queue}, listed front to back as patron=status. Skip anyone blocked and allocate the available hold to the first eligible patron.",
                            "Use {queue} to assign the available hold: entries are patron=status in front-to-back order, and blocked patrons must be skipped before choosing the first eligible one.",
                            "From the front-to-back patron=status queue {queue}, assign the hold to the first eligible patron rather than any blocked patron.",
                        )
                    ),
                    Call("library_hold_queue"),
                    Assistant(("{result}.", "{result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="notice",
            traces=(
                (
                    User(
                        (
                            "Draft an unsent notice for {patron_id} stating their place in this front-to-back queue: {queue}. Count blocked entries too; do not assign a copy.",
                            "Read {queue} from the front. Write the queue-position message for {patron_id}, including every entry ahead in the count. No allocation.",
                        )
                    ),
                    Call("render_hold_queue_notice"),
                    Assistant(("Draft: {result}.", "Suggested notice: {result}.")),
                ),
            ),
            cases=notice_cases,
        ),
        Task(
            id="blocked",
            traces=(
                (
                    User(
                        (
                            "In the hold roster {queue}, how many patrons are marked blocked? Give a count, without allocating anything.",
                            "Tally only entries with blocked status in {queue}. Do not change the queue.",
                        )
                    ),
                    Call("count_blocked_hold_entries"),
                    Assistant(
                        (
                            "Blocked patrons: {result}.",
                            "The blocked-entry count is {result}.",
                        )
                    ),
                ),
            ),
            cases=blocked_cases,
        ),
        Task(
            id="pickup",
            traces=(
                (
                    User(
                        (
                            "Which branch did {patron_id} choose for collecting holds?",
                            "Tell me the pickup location saved for {patron_id}, not their place in line.",
                        )
                    ),
                    Call("lookup_hold_pickup_branch"),
                    Assistant(
                        (
                            "The preferred pickup branch is {result}.",
                            "Pickup branch on file: {result}.",
                        )
                    ),
                ),
            ),
            cases=pickup_cases,
        ),
        Task(
            id="wait",
            traces=(
                (
                    User(
                        (
                            "There are {queue_size} holds to fill and an average of {weekly_returns} returns per week. At that constant pace, how many days to fill the queue, rounded up?",
                            "With {weekly_returns} copies returned per week, estimate days to clear {queue_size} holds. Round up to a full day.",
                        )
                    ),
                    Call("estimate_hold_wait_days"),
                    Assistant(
                        (
                            "Estimated wait: {result} days.",
                            "Allow {result} days at that pace.",
                        )
                    ),
                ),
            ),
            cases=wait_cases,
        ),
    ),
)


SIMULATIONS = {
    "library_hold_queue": (prepare, resolve),
    "render_hold_queue_notice": (prepare_notice, resolve_notice),
    "count_blocked_hold_entries": (direct_case, resolve_blocked),
    "lookup_hold_pickup_branch": (direct_case, resolve_pickup),
    "estimate_hold_wait_days": (direct_case, resolve_wait),
}
