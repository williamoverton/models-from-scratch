from datetime import date, timedelta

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
        days = rng.sample(range(1, 31), 3)
        entries = [
            (f"P{number}", (date(2026, 11, 1) + timedelta(days=offset)).isoformat())
            for number, offset in zip(ids, days)
        ]
        rng.shuffle(entries)
        yield {
            "shipments": "; ".join(
                f"{number}: {deadline}" for number, deadline in entries
            )
        }


def prepare(*, task_id, case):
    entries = [item.split(": ") for item in case["shipments"].split("; ")]
    shipment, _ = min(entries, key=lambda item: item[1])
    return Decision(fields=case, arguments={"shipment": shipment})


def latest_deadline(shipments):
    return max(entry.split(": ", 1)[1] for entry in shipments.split("; "))


DISPATCH_CUTOFFS = {
    "Grove": {"ground": "17:10", "air": "14:25", "regional": "16:35"},
    "Junction": {"ground": "16:45", "air": "15:20", "regional": "15:55"},
    "Towpath": {"ground": "18:15", "air": "13:40", "regional": "17:00"},
}
EXPEDITE_STATUS = {
    "EX-V184": "accepted and awaiting handoff",
    "EX-V298": "awaiting review",
    "EX-V376": "withdrawn",
    "EX-V524": "completed",
    "EX-V611": "declined",
}


def cutoff_cases(rng, count):
    for _ in range(count):
        depot = rng.choice(tuple(DISPATCH_CUTOFFS))
        yield {"depot": depot, "service": rng.choice(tuple(DISPATCH_CUTOFFS[depot]))}


def dispatch_cutoff(depot, service):
    return DISPATCH_CUTOFFS[depot][service]


def expedite_status_cases(rng, count):
    for _ in range(count):
        yield {"request_id": rng.choice(tuple(EXPEDITE_STATUS))}


def expedite_request_status(request_id):
    return EXPEDITE_STATUS[request_id]


EXPEDITE_FEES = {
    "P-V137": {"next-day": 1850, "same-day": 3200},
    "P-V209": {"next-day": 925, "same-day": 2100},
    "P-V314": {"next-day": 1300, "same-day": 2650},
    "P-V482": {"next-day": 2750, "same-day": 4350},
}


def expedite_fee_cases(rng, count):
    for _ in range(count):
        shipment = rng.choice(tuple(EXPEDITE_FEES))
        yield {
            "shipment_id": shipment,
            "service_level": rng.choice(tuple(EXPEDITE_FEES[shipment])),
        }


def expedite_fee(shipment_id, service_level):
    cents = EXPEDITE_FEES[shipment_id][service_level]
    return f"${cents // 100}.{cents % 100:02d}"


SCHEMA = Schema(
    id="parcel_expedite_earliest_deadline",
    tools=(
        Tool(
            id="parcel_expedite_earliest_deadline",
            names=(
                "report_shipment_expedite",
                "report_priority_shipment",
                "acknowledge_shipment_expedite",
                "report_expedite_request",
                "confirm_shipment_priority",
                "report_shipment_expedite_request",
                "report_selected_expedite_shipment",
                "confirm_expedite_request",
                "acknowledge_expedite_shipment",
                "acknowledge_priority_shipment",
            ),
            descriptions=(
                "Acknowledge an expedite request for a shipment.",
                "Report an expedite request for a specified shipment.",
                "Confirm the supplied shipment ID in an expedite-request message.",
                "Return a simulated expedite request for the given shipment.",
                "Acknowledge the selected shipment as requested for expedited handling.",
                "Report that an expedite was requested for the provided shipment ID.",
                "Output an expedite-request confirmation for a selected shipment.",
                "Present the supplied shipment ID as the subject of an expedite request.",
                "Echo the given shipment in an expedite-request acknowledgment.",
                "Return an acknowledgment of an expedite request for the specified shipment.",
            ),
            parameters=(Parameter(names=("shipment", "shipment_id")),),
        ),
        Tool(
            id="estimate_parcel_expedite_fee",
            names=("estimate_parcel_expedite_fee",),
            descriptions=(
                "Estimate the handling surcharge without requesting an expedite.",
            ),
            parameters=(Parameter(("shipment_id",)), Parameter(("service_level",))),
        ),
        Tool(
            id="show_latest_shipment_deadline",
            names=("show_latest_shipment_deadline",),
            descriptions=(
                "Return the last deadline in a set without taking any handling action.",
            ),
            parameters=(Parameter(("shipments",)),),
        ),
        Tool(
            id="check_parcel_dispatch_cutoff",
            names=("check_parcel_dispatch_cutoff",),
            descriptions=(
                "Return the daily handoff cutoff for a dispatch depot and service.",
            ),
            parameters=(Parameter(("depot",)), Parameter(("service",))),
        ),
        Tool(
            id="lookup_expedite_request_status",
            names=("lookup_expedite_request_status",),
            descriptions=(
                "Show the status of an existing expedite request by request ID.",
            ),
            parameters=(Parameter(("request_id",)),),
        ),
    ),
    tasks=(
        Task(
            id="expedite",
            traces=(
                (
                    User(
                        (
                            "Shipment deadlines are {shipments}. Request an expedite for the shipment with the earliest deadline.",
                            "Prioritize the earliest-due shipment from {shipments} for expedited handling.",
                            "Request expedited handling for the shipment with the earliest deadline in {shipments}.",
                            "From {shipments}, find the earliest deadline and request an expedite for that shipment.",
                            "Which shipment in {shipments} is due first? Request an expedite for it.",
                            "Compare the deadlines in {shipments} and request an expedite for the earliest shipment.",
                            "Select the shipment with the soonest deadline from {shipments} and request expedited handling.",
                            "For {shipments}, request an expedite for the shipment whose deadline comes first.",
                            "Identify the earliest-due shipment in {shipments} and request its expedite.",
                            "The shipment deadlines are {shipments}; request expedited handling for the first due.",
                            "Request an expedite for the earliest deadline among these shipments: {shipments}.",
                            "Use {shipments} to select the shipment due soonest and request an expedite.",
                        )
                    ),
                    Call("parcel_expedite_earliest_deadline"),
                    Assistant(("{result}", "{result}")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="latest_deadline",
            traces=(
                (
                    User(
                        (
                            "Of these shipment deadlines, {shipments}, what is the latest date? Give only the date and leave handling unchanged.",
                            "For the planning board, tell me the last date listed in chronological order from {shipments}. Do not request expedited handling.",
                        )
                    ),
                    Call("show_latest_shipment_deadline"),
                    Assistant(
                        ("Latest deadline: {result}.", "The last date due is {result}.")
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="dispatch_cutoff",
            traces=(
                (
                    User(
                        (
                            "What is the sample daily cutoff for handing off a {service} parcel at the {depot} depot?",
                            "By what time does the sample {depot} depot need a parcel for same-day dispatch on its {service} service?",
                        )
                    ),
                    Call("check_parcel_dispatch_cutoff"),
                    Assistant(
                        ("Daily handoff cutoff: {result}.", "Hand it off by {result}.")
                    ),
                ),
            ),
            cases=cutoff_cases,
        ),
        Task(
            id="expedite_status",
            traces=(
                (
                    User(
                        (
                            "What status is on file for the existing sample expedite request {request_id}? No new request is needed.",
                            "Read the current state of request {request_id} in the sample expedite register without changing it.",
                        )
                    ),
                    Call("lookup_expedite_request_status"),
                    Assistant(
                        ("Request status: {result}.", "The request is {result}.")
                    ),
                ),
            ),
            cases=expedite_status_cases,
        ),
        Task(
            id="expedite_fee",
            traces=(
                (
                    User(
                        (
                            "What would {service_level} expedited handling add to sample shipment {shipment_id}? Estimate the surcharge without submitting a request.",
                            "For sample shipment {shipment_id}, quote just the handling surcharge for upgrading to {service_level}. Leave the shipment unchanged.",
                        )
                    ),
                    Call("estimate_parcel_expedite_fee"),
                    Assistant(
                        (
                            "Estimated handling surcharge: {result}.",
                            "The handling upgrade would add {result}.",
                        )
                    ),
                ),
            ),
            cases=expedite_fee_cases,
        ),
    ),
)


def resolve(shipment):
    return f"Expedite requested for shipment {shipment}."


SIMULATIONS = {
    "parcel_expedite_earliest_deadline": (prepare, resolve),
    "show_latest_shipment_deadline": (direct_case, latest_deadline),
    "check_parcel_dispatch_cutoff": (direct_case, dispatch_cutoff),
    "lookup_expedite_request_status": (direct_case, expedite_request_status),
    "estimate_parcel_expedite_fee": (direct_case, expedite_fee),
}
