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
        ids = rng.sample(range(100, 999), 3)
        scores = rng.sample(range(1, 100), 3)
        yield {
            "tickets": "; ".join(
                f"T-{ticket}={score}" for ticket, score in zip(ids, scores)
            )
        }


def prepare(*, task_id, case):
    entries = [entry.strip().split("=") for entry in case["tickets"].split(";")]
    ticket, _ = max(entries, key=lambda entry: int(entry[1]))
    return Decision(fields=case, arguments={"ticket": ticket})


def resolve(ticket):
    return f"Selected ticket: {ticket}"


_PRIORITY_RUBRICS = {
    "Service Desk": "Impact 0–5 plus urgency 0–5",
    "Repairs": "Two times safety impact 0–5 plus backlog age 0–3",
    "Accounts": "Access impact 0–4 plus deadline pressure 0–6",
    "Returns": "Three times shipping urgency 0–3 plus order impact 0–3",
}


def ticket_score_cases(rng, count):
    for _ in range(count):
        yield {
            "ticket": f"T-{rng.randrange(100, 1000)}",
            "score": str(rng.randrange(101)),
        }


def queue_rubric_cases(rng, count):
    for _ in range(count):
        yield {"queue": rng.choice(tuple(_PRIORITY_RUBRICS))}


def resolve_priority_spread(tickets):
    scores = [int(entry.split("=")[1]) for entry in tickets.split(";")]
    return f"{max(scores) - min(scores)} points"


def resolve_ticket_id_order(tickets):
    return ", ".join(
        sorted(entry.strip().split("=")[0] for entry in tickets.split(";"))
    )


def resolve_score_update(ticket, score):
    return f"{ticket} priority set to {int(score)} points"


def resolve_priority_rubric(queue):
    return _PRIORITY_RUBRICS[queue]


SCHEMA = Schema(
    id="support_highest_priority_ticket",
    tools=(
        Tool(
            id="support_highest_priority_ticket",
            names=(
                "select_priority_ticket",
                "report_ticket_selection",
                "return_priority_ticket",
                "record_priority_selection",
                "submit_priority_ticket",
                "provide_selected_ticket",
                "confirm_priority_ticket",
                "acknowledge_ticket_selection",
                "report_priority_ticket",
                "return_selected_ticket_id",
            ),
            descriptions=(
                "Report the selected ticket ID.",
                "Return the ticket ID selected for priority handling.",
                "Record the ticket selected for priority handling.",
                "Submit the selected priority ticket ID.",
                "Provide the selected ticket identifier.",
                "Confirm the priority ticket selection.",
                "Acknowledge the selected ticket ID.",
                "Report the ticket chosen for priority handling.",
                "Return the supplied priority ticket ID.",
                "Identify the ticket selected for priority handling.",
            ),
            parameters=(Parameter(names=("ticket", "ticket_id", "selected_ticket")),),
        ),
        Tool(
            id="calculate_priority_score_spread",
            names=("calculate_priority_score_spread",),
            descriptions=(
                "Report the difference between highest and lowest supplied scores without naming a ticket.",
            ),
            parameters=(Parameter(("tickets",)),),
        ),
        Tool(
            id="order_ticket_ids_alphabetically",
            names=("order_ticket_ids_alphabetically",),
            descriptions=(
                "Sort supplied ticket IDs by identifier regardless of their scores.",
            ),
            parameters=(Parameter(("tickets",)),),
        ),
        Tool(
            id="set_ticket_priority_score",
            names=("set_ticket_priority_score",),
            descriptions=("Replace the priority score of a specified ticket.",),
            parameters=(Parameter(("ticket",)), Parameter(("score",))),
        ),
        Tool(
            id="lookup_priority_rubric",
            names=("lookup_priority_rubric",),
            descriptions=("Fetch the scoring rubric for a support queue.",),
            parameters=(Parameter(("queue",)),),
        ),
    ),
    tasks=(
        Task(
            id="highest",
            traces=(
                (
                    User(
                        (
                            "Tickets and priority scores: {tickets}. The highest numeric score has highest priority. Select that ticket.",
                            "Using higher score as higher priority, select the highest-priority ticket from {tickets}.",
                            "Which ticket in {tickets} has the highest numeric priority score? Select it.",
                            "From these ticket scores, {tickets}, pick the highest-priority ticket; larger numbers mean higher priority.",
                            "Select the ticket with the greatest numeric score from {tickets}; higher scores indicate higher priority.",
                            "Rank the tickets in {tickets} by numeric score and select the highest, since a higher score means higher priority.",
                            "Find the top-priority ticket in {tickets}, where priority increases with the numeric score.",
                            "Given {tickets}, identify the ticket whose numeric priority score is highest.",
                            "Which ticket should be selected from {tickets} if the highest numeric score is highest priority?",
                            "Choose the highest-priority entry in {tickets}; priority is determined by the largest numeric score.",
                            "For {tickets}, select the ticket with the largest priority score, treating higher numbers as higher priority.",
                            "Ticket scores are {tickets}. Return the ticket at the highest numeric score, which has highest priority.",
                        )
                    ),
                    Call("support_highest_priority_ticket"),
                    Assistant(("{result}.", "The selection is {result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="calculate_priority_score_spread",
            traces=(
                (
                    User(
                        (
                            "Tickets and scores: {tickets}. How many points separate the maximum and minimum? Give the difference without choosing a ticket.",
                            "For this set of ID=priority score entries, {tickets}, subtract the smallest score from the largest and report only the gap.",
                        )
                    ),
                    Call("calculate_priority_score_spread"),
                    Assistant(
                        (
                            "Priority score spread: {result}.",
                            "The scores are {result} apart at the extremes.",
                        )
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="order_ticket_ids_alphabetically",
            traces=(
                (
                    User(
                        (
                            "Sort the ticket IDs from {tickets} alphabetically. Ignore their scores.",
                            "From these ID=score pairs, {tickets}, list IDs in ascending lexical order, not priority order.",
                        )
                    ),
                    Call("order_ticket_ids_alphabetically"),
                    Assistant(("Sorted IDs: {result}.", "Identifier order: {result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="set_ticket_priority_score",
            traces=(
                (
                    User(
                        (
                            "Replace the priority score on {ticket} with {score}. Do not pick a ticket from a ranking.",
                            "Update the recorded numeric priority for {ticket} to {score} points.",
                        )
                    ),
                    Call("set_ticket_priority_score"),
                    Assistant(("{result}.", "Priority update: {result}.")),
                ),
            ),
            cases=ticket_score_cases,
        ),
        Task(
            id="lookup_priority_rubric",
            traces=(
                (
                    User(
                        (
                            "What scoring rule does the sample {queue} queue use for ticket priority?",
                            "Read the priority point formula for {queue} in the sample support handbook.",
                        )
                    ),
                    Call("lookup_priority_rubric"),
                    Assistant(
                        ("Priority rubric: {result}.", "The scoring rule is {result}.")
                    ),
                ),
            ),
            cases=queue_rubric_cases,
        ),
    ),
)


SIMULATIONS = {
    "support_highest_priority_ticket": (prepare, resolve),
    "calculate_priority_score_spread": (direct_case, resolve_priority_spread),
    "order_ticket_ids_alphabetically": (direct_case, resolve_ticket_id_order),
    "set_ticket_priority_score": (direct_case, resolve_score_update),
    "lookup_priority_rubric": (direct_case, resolve_priority_rubric),
}
