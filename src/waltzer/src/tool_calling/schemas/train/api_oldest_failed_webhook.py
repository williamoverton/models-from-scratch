from datetime import datetime, timedelta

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


def cases(rng, count):
    for _ in range(count):
        base = datetime(2026, 1, 1) + timedelta(minutes=rng.randrange(300 * 24 * 60))
        ids = rng.sample(range(100, 1000), 3)
        ages = sorted(rng.sample(range(1, 1000), 3))
        entries = [
            (ids[0], "delivered", base - timedelta(minutes=ages[2])),
            (ids[1], "failed", base - timedelta(minutes=ages[1])),
            (ids[2], "failed", base - timedelta(minutes=ages[0])),
        ]
        rng.shuffle(entries)
        yield {
            "webhooks": "; ".join(
                f"W-{ident} {status} {created.isoformat(timespec='minutes')}"
                for ident, status, created in entries
            )
        }


def prepare(*, task_id, case):
    entries = [entry.split() for entry in case["webhooks"].split("; ")]
    webhook, _, _ = min(
        (entry for entry in entries if entry[1] == "failed"),
        key=lambda entry: datetime.fromisoformat(entry[2]),
    )
    return Decision(fields=case, arguments={"webhook": webhook})


def resolve(webhook):
    return f"Inspected webhook {webhook}"


DELIVERY_TIMESTAMPS = {
    "W-110": ("2026-03-17T08:11", "2026-03-17T08:14"),
    "W-165": ("2026-03-17T23:56", "2026-03-18T00:07"),
    "W-244": ("2026-03-18T10:20", "2026-03-18T10:21"),
    "W-389": ("2026-03-19T06:21", "2026-03-19T06:57"),
    "W-503": ("2026-03-19T16:31", "2026-03-19T16:48"),
    "W-805": ("2026-03-19T22:31", "2026-03-20T00:00"),
}


def delivery_latency_cases(rng, count):
    for _ in range(count):
        delivery = rng.choice(tuple(DELIVERY_TIMESTAMPS))
        entries = [(delivery, "delivered")]
        entries.extend(
            (f"W-{number}", "failed") for number in rng.sample(range(900, 1000), 2)
        )
        rng.shuffle(entries)
        yield {
            "delivery_statuses": "; ".join(
                f"{ident}={status}" for ident, status in entries
            )
        }


def prepare_delivery_latency(*, task_id, case):
    entries = (entry.split("=") for entry in case["delivery_statuses"].split("; "))
    delivery = next(ident for ident, status in entries if status == "delivered")
    return Decision(fields=case, arguments={"webhook_id": delivery})


def resolve_delivery_latency(webhook_id):
    created, dispatched = map(datetime.fromisoformat, DELIVERY_TIMESTAMPS[webhook_id])
    return str((dispatched - created) // timedelta(minutes=1))


SUBSCRIPTION_TOPICS = {
    "S-19": "order.created and order.shipped",
    "S-32": "invoice.paid",
    "S-44": "product.updated and product.retired",
    "S-58": "ticket.opened, ticket.updated, and ticket.closed",
}


def subscription_topics_cases(rng, count):
    for _ in range(count):
        yield {"subscription_id": rng.choice(tuple(SUBSCRIPTION_TOPICS))}


def prepare_webhook_lookup(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve_subscription_topics(subscription_id):
    return SUBSCRIPTION_TOPICS[subscription_id]


RETRY_DEADLINES = {
    "W-904": "2026-03-20 09:30",
    "W-917": "2026-03-20 13:45",
    "W-948": "2026-03-21 00:15",
    "W-986": "2026-03-21 16:20",
}


def retry_deadline_cases(rng, count):
    for _ in range(count):
        yield {"webhook_id": rng.choice(tuple(RETRY_DEADLINES))}


def resolve_retry_deadline(webhook_id):
    return RETRY_DEADLINES[webhook_id]


DAILY_DELIVERY_COUNTS = {
    "2026-03-17": (2, 1, 0),
    "2026-03-18": (1, 2, 0),
    "2026-03-19": (3, 1, 1),
    "2026-03-20": (0, 2, 1),
    "2026-03-21": (2, 0, 3),
}


def delivery_counts_cases(rng, count):
    days = tuple(DAILY_DELIVERY_COUNTS)
    for _ in range(count):
        first, last = sorted(rng.choices(days, k=2))
        yield {"from_date": first, "to_date": last}


def resolve_delivery_counts(from_date, to_date):
    daily = [
        counts
        for day, counts in DAILY_DELIVERY_COUNTS.items()
        if from_date <= day <= to_date
    ]
    delivered, failed, pending = map(sum, zip(*daily))
    return f"{delivered} delivered, {failed} failed, {pending} pending"


SCHEMA = Schema(
    id="api_inspect_oldest_failed_webhook",
    tools=(
        Tool(
            id="api_inspect_oldest_failed_webhook",
            names=(
                "inspect_webhook",
                "inspect_webhook_delivery",
                "review_webhook_by_id",
                "simulate_webhook_inspection",
                "inspect_selected_webhook",
                "examine_webhook_delivery",
                "request_webhook_inspection",
                "inspect_delivery_by_id",
                "review_selected_webhook",
                "simulate_delivery_inspection",
            ),
            descriptions=(
                "Simulate inspection of a webhook ID.",
                "Inspect the supplied webhook in the simulation.",
                "Simulate inspecting the specified webhook delivery.",
                "Return an inspection confirmation for the given webhook ID.",
                "Inspect the selected webhook by its identifier in the simulation.",
                "Request simulated inspection of one webhook.",
                "Review the webhook identified by the supplied ID in the simulation.",
                "Produce a simulated webhook inspection result.",
                "Examine the specified delivery ID in the sample workflow.",
                "Simulate a review of the selected webhook identifier.",
            ),
            parameters=(Parameter(names=("webhook", "webhook_id")),),
        ),
        Tool(
            id="summarize_webhook_delivery_counts",
            names=("summarize_webhook_delivery_counts",),
            descriptions=("Count simulated deliveries by status across a date range.",),
            parameters=(
                Parameter(("from_date",)),
                Parameter(("to_date",)),
            ),
        ),
        Tool(
            id="view_webhook_subscription_topics",
            names=("view_webhook_subscription_topics",),
            descriptions=(
                "List event topics for a sample subscription, not its deliveries.",
            ),
            parameters=(Parameter(("subscription_id",)),),
        ),
        Tool(
            id="lookup_webhook_retry_deadline",
            names=("lookup_webhook_retry_deadline",),
            descriptions=("Show the retry deadline for the supplied delivery.",),
            parameters=(Parameter(("webhook_id",)),),
        ),
        Tool(
            id="measure_webhook_delivery_latency",
            names=("measure_webhook_delivery_latency",),
            descriptions=(
                "Report elapsed time between creation and dispatch for a delivery.",
            ),
            parameters=(Parameter(("webhook_id",)),),
        ),
    ),
    tasks=(
        Task(
            id="inspect",
            traces=(
                (
                    User(
                        (
                            "Inspect the oldest failed webhook by creation time: {webhooks}. Entries are ID, status, timestamp in the same timezone.",
                            "From {webhooks}, inspect the failed webhook with the earliest creation time. Each entry is ID, status, timestamp; timestamps share a timezone.",
                            "For a simulated inspection, select the earliest-created failed delivery from {webhooks}; each entry lists ID, status and creation timestamp in the same timezone.",
                            "These webhook entries contain ID, status and creation time, all times in one timezone: {webhooks}. Inspect the oldest one whose status is failed.",
                            "Ignore successful deliveries in {webhooks} and inspect the failed webhook created first. The entries are ID, status, timestamp, with a common timezone.",
                            "Which failed delivery was created earliest? Inspect it using {webhooks}, where each record gives ID, status and creation timestamp in the same timezone.",
                            "Arrange the failed entries in {webhooks} by creation time and simulate inspection of the earliest. Fields are ID, status and timestamp; all timestamps share a timezone.",
                            "A webhook inspection is needed for the oldest failure, not the oldest delivery overall. Use {webhooks}, formatted ID, status, creation timestamp with a shared timezone.",
                            "Among the ID/status/creation-time entries {webhooks}, inspect the first-created webhook marked failed. The timestamps are in the same timezone.",
                            "Using {webhooks}, find the minimum creation timestamp among failed webhooks and inspect that ID. Each entry is ID, status, timestamp in a common timezone.",
                            "Review the earliest failure by creation timestamp in {webhooks}. Entries list webhook ID, status and timestamp, and all timestamps use the same timezone; simulate inspecting it.",
                            "From the failed deliveries in {webhooks}, choose the one created longest ago and request its inspection. Each entry gives ID, status and creation timestamp in the same timezone.",
                        )
                    ),
                    Call("api_inspect_oldest_failed_webhook"),
                    Assistant(("{result}.", "{result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="delivery_latency",
            traces=(
                (
                    User(
                        (
                            "The sample delivery log is {delivery_statuses}. How many minutes elapsed between creation and dispatch for the delivered entry?",
                            "In {delivery_statuses}, find the delivery marked delivered and report its time from creation to dispatch in minutes.",
                        )
                    ),
                    Call("measure_webhook_delivery_latency"),
                    Assistant(("Creation-to-dispatch time: {result} minutes.",)),
                ),
            ),
            cases=delivery_latency_cases,
        ),
        Task(
            id="subscription_topics",
            traces=(
                (
                    User(
                        (
                            "What event topics are registered on sample subscription {subscription_id}?",
                            "Read the fictional subscription settings for {subscription_id} and tell me which events it listens for.",
                        )
                    ),
                    Call("view_webhook_subscription_topics"),
                    Assistant(("Subscribed topics: {result}.",)),
                ),
            ),
            cases=subscription_topics_cases,
        ),
        Task(
            id="retry_deadline",
            traces=(
                (
                    User(
                        (
                            "What cutoff does the sample delivery record give for another attempt on {webhook_id}? Do not queue anything.",
                            "For sample webhook delivery {webhook_id}, read the last allowed retry time in UTC without requesting another attempt.",
                        )
                    ),
                    Call("lookup_webhook_retry_deadline"),
                    Assistant(("The retry window closes at {result} UTC.",)),
                ),
            ),
            cases=retry_deadline_cases,
        ),
        Task(
            id="delivery_counts",
            traces=(
                (
                    User(
                        (
                            "In the sample webhook log, give the delivery counts by status from {from_date} through {to_date}, inclusive.",
                            "How many deliveries were delivered, failed, or pending in the fictional registry over the inclusive dates {from_date} to {to_date}?",
                        )
                    ),
                    Call("summarize_webhook_delivery_counts"),
                    Assistant(("Sample delivery totals: {result}.",)),
                ),
            ),
            cases=delivery_counts_cases,
        ),
    ),
)


SIMULATIONS = {
    "api_inspect_oldest_failed_webhook": (prepare, resolve),
    "measure_webhook_delivery_latency": (
        prepare_delivery_latency,
        resolve_delivery_latency,
    ),
    "view_webhook_subscription_topics": (
        prepare_webhook_lookup,
        resolve_subscription_topics,
    ),
    "lookup_webhook_retry_deadline": (prepare_webhook_lookup, resolve_retry_deadline),
    "summarize_webhook_delivery_counts": (
        prepare_webhook_lookup,
        resolve_delivery_counts,
    ),
}
