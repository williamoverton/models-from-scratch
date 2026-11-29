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
        ids = rng.sample(("A101", "A102", "A103", "A104", "A105", "A106"), 3)
        limit = rng.randint(40, 80)
        values = [rng.randint(1, limit) for _ in ids]
        values[rng.randrange(3)] = limit + rng.randint(1, 20)
        rows = list(zip(ids, values))
        yield {
            "rows": rows,
            "limit": str(limit),
            "readings": "; ".join(f"{alert}: {value}" for alert, value in rows),
        }


def prepare(*, task_id, case):
    alert = next(alert for alert, value in case["rows"] if value > int(case["limit"]))
    return Decision(fields=case, arguments={"alert": alert})


def resolve(alert):
    return f"Acknowledged alert: {alert}."


ACKNOWLEDGED = {"A101", "A104", "A106"}
RULE_CHANNELS = {
    "RULE-11": "demo email digest",
    "RULE-12": "sample dashboard inbox",
    "RULE-13": "demo operations room",
    "RULE-14": "sample weekly report",
}
ANNOTATION_NOTES = (
    "Review the dashboard after the sample run",
    "Compare with the previous exercise",
    "Waiting for the exercise summary",
    "Check the simulated baseline",
)


def prepare_ack_state(*, task_id, case):
    decision = prepare(task_id=task_id, case=case)
    return Decision(
        fields=decision.fields, arguments={"alert_id": decision.arguments["alert"]}
    )


def resolve_ack_state(alert_id):
    return "acknowledged" if alert_id in ACKNOWLEDGED else "not acknowledged"


def breach_count_cases(rng, count):
    for _ in range(count):
        alerts = rng.sample(
            ("A101", "A102", "A103", "A104", "A105", "A106"), rng.randint(3, 6)
        )
        limit = rng.randint(40, 80)
        yield {
            "readings": "; ".join(
                f"{alert}: {limit + rng.randint(-3, 3)}" for alert in alerts
            ),
            "limit": str(limit),
        }


def resolve_breach_count(readings, limit):
    return str(
        sum(int(row.split(":", 1)[1]) > int(limit) for row in readings.split(";"))
    )


def channel_cases(rng, count):
    for _ in range(count):
        yield {"rule_id": rng.choice(tuple(RULE_CHANNELS))}


def resolve_channel(rule_id):
    return RULE_CHANNELS[rule_id]


def annotation_cases(rng, count):
    for _ in range(count):
        yield {
            "alert_id": f"A{rng.randint(101, 106)}",
            "note": rng.choice(ANNOTATION_NOTES),
        }


def resolve_annotation(alert_id, note):
    return f"{alert_id} — {note}"


SCHEMA = Schema(
    id="observability_acknowledge_alert",
    tools=(
        Tool(
            id="observability_acknowledge_alert",
            names=(
                "acknowledge_metric_alert",
                "ack_alert",
                "acknowledge_alert_by_id",
                "record_alert_acknowledgment",
                "mark_alert_acknowledged",
                "confirm_alert_acknowledgment",
                "register_alert_acknowledgment",
                "acknowledge_selected_alert",
                "submit_alert_acknowledgment",
                "acknowledge_specified_alert",
            ),
            descriptions=(
                "Acknowledge an alert by ID.",
                "Record acknowledgment of the specified alert.",
                "Mark the selected alert ID as acknowledged.",
                "Register acknowledgment for the given alert.",
                "Submit acknowledgment of the specified alert ID.",
                "Record that the identified alert has been acknowledged.",
                "Acknowledge the selected alert using its ID.",
                "Mark the given alert as acknowledged.",
                "Register an acknowledgment for the selected alert.",
                "Confirm acknowledgment of the alert identified by ID.",
            ),
            parameters=(Parameter(names=("alert", "alert_id")),),
        ),
        Tool(
            id="read_alert_acknowledgment_state",
            names=("read_alert_acknowledgment_state",),
            descriptions=(
                "Read whether an alert has already been acknowledged without changing it.",
            ),
            parameters=(Parameter(("alert_id",)),),
        ),
        Tool(
            id="count_alerts_above_limit",
            names=("count_alerts_above_limit",),
            descriptions=(
                "Return the number of readings strictly above a metric limit.",
            ),
            parameters=(Parameter(("readings",)), Parameter(("limit",))),
        ),
        Tool(
            id="get_alert_notification_channel",
            names=("get_alert_notification_channel",),
            descriptions=("Read the delivery channel configured for an alert rule.",),
            parameters=(Parameter(("rule_id",)),),
        ),
        Tool(
            id="preview_alert_annotation",
            names=("preview_alert_annotation",),
            descriptions=(
                "Preview an annotation on an alert without acknowledging it.",
            ),
            parameters=(Parameter(("alert_id",)), Parameter(("note",))),
        ),
    ),
    tasks=(
        Task(
            id="acknowledge",
            traces=(
                (
                    User(
                        (
                            "Acknowledge the alert whose metric is above {limit}; equality is within the limit. Alerts: {readings}.",
                            "For these alerts, acknowledge the one with a value strictly greater than {limit}: {readings}.",
                            "From {readings}, acknowledge the alert exceeding {limit}; a value equal to the limit does not exceed it.",
                            "Please acknowledge the alert with a metric strictly above {limit}. Readings: {readings}.",
                            "Which alert exceeds {limit}? Acknowledge it, treating equality as within the limit: {readings}.",
                            "Look at {readings} and acknowledge the alert whose value is greater than {limit}, not equal to it.",
                            "The threshold is {limit}. Acknowledge the alert above it, excluding equality: {readings}.",
                            "Find and acknowledge the alert whose reading exceeds {limit}; equal values are within bounds. Alerts: {readings}.",
                            "For {readings}, acknowledge the alert with a reading strictly over {limit}.",
                            "Acknowledge the alert over the {limit} limit in these readings: {readings}. A reading at the limit is not over it.",
                            "Among {readings}, select and acknowledge the alert where the metric is greater than {limit}, excluding equality.",
                            "These alerts have readings {readings}; acknowledge the one above {limit}, not one equal to it.",
                        )
                    ),
                    Call("observability_acknowledge_alert"),
                    Assistant(("{result}", "{result}")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="ack_state",
            traces=(
                (
                    User(
                        (
                            "The limit is {limit} and the alerts are {readings}. Has the one strictly above the limit been acknowledged already? Do not update it.",
                            "Identify the alert with a reading greater than {limit} in {readings}. Read back its acknowledgment status without changing anything.",
                        )
                    ),
                    Call("read_alert_acknowledgment_state"),
                    Assistant(
                        (
                            "The alert is {result}.",
                            "Recorded acknowledgment status: {result}.",
                        )
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="breach_count",
            traces=(
                (
                    User(
                        (
                            "With threshold {limit}, count how many in {readings} exceed it. Do not acknowledge anything and do not count ties.",
                            "How many alert readings in {readings} are strictly greater than {limit}? Just tally the readings.",
                        )
                    ),
                    Call("count_alerts_above_limit"),
                    Assistant(
                        (
                            "Alerts exceeding the limit: {result}.",
                            "There are {result} readings above the limit.",
                        )
                    ),
                ),
            ),
            cases=breach_count_cases,
        ),
        Task(
            id="channel",
            traces=(
                (
                    User(
                        (
                            "Where does the sample configuration send notifications for {rule_id}?",
                            "Read the configured notification destination for rule {rule_id}; do not send a message.",
                        )
                    ),
                    Call("get_alert_notification_channel"),
                    Assistant(
                        (
                            "The delivery channel is {result}.",
                            "Notification destination: {result}.",
                        )
                    ),
                ),
            ),
            cases=channel_cases,
        ),
        Task(
            id="annotation",
            traces=(
                (
                    User(
                        (
                            "Show a draft note for {alert_id} with the text “{note}”. Do not post it or acknowledge the alert.",
                            "Preview how “{note}” would look as an annotation on {alert_id}. Leave the alert unchanged.",
                        )
                    ),
                    Call("preview_alert_annotation"),
                    Assistant(
                        ("Annotation preview: {result}.", "Draft only: {result}.")
                    ),
                ),
            ),
            cases=annotation_cases,
        ),
    ),
)


SIMULATIONS = {
    "observability_acknowledge_alert": (prepare, resolve),
    "read_alert_acknowledgment_state": (prepare_ack_state, resolve_ack_state),
    "count_alerts_above_limit": (direct_case, resolve_breach_count),
    "get_alert_notification_channel": (direct_case, resolve_channel),
    "preview_alert_annotation": (direct_case, resolve_annotation),
}
