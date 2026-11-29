from datetime import date, timedelta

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
        dispatch = date(2026, 1, 1) + timedelta(days=rng.randrange(365))
        yield {"dispatch": dispatch.isoformat(), "days": str(rng.randrange(1, 31))}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


DELIVERY_GUARANTEES = {
    "ECON": "5–7 business days",
    "STD": "3–5 business days",
    "EXP": "1–2 business days",
    "NEXT": "by the end of the next business day",
}


def weekday_cases(rng, count):
    for case in cases(rng, count):
        arrival = date.fromisoformat(case["dispatch"]) + timedelta(
            days=int(case["days"])
        )
        yield {"dispatch_date": case["dispatch"], "arrival_date": arrival.isoformat()}


def resolve_weekdays(dispatch_date, arrival_date):
    dispatch, arrival = (
        date.fromisoformat(dispatch_date),
        date.fromisoformat(arrival_date),
    )
    total = (arrival - dispatch).days
    weeks, remainder = divmod(total, 7)
    weekdays = weeks * 5 + sum(
        (dispatch.weekday() + day) % 7 < 5 for day in range(1, remainder + 1)
    )
    return str(weekdays)


def hub_cases(rng, count):
    for case in cases(rng, count):
        yield {
            "dispatch_date": case["dispatch"],
            "hub_transit_days": str(rng.randint(1, 8)),
        }


def resolve_hub(dispatch_date, hub_transit_days):
    return (
        date.fromisoformat(dispatch_date) + timedelta(days=int(hub_transit_days))
    ).isoformat()


def guarantee_cases(rng, count):
    for _ in range(count):
        yield {"service_code": rng.choice(tuple(DELIVERY_GUARANTEES))}


def resolve_guarantee(service_code):
    return DELIVERY_GUARANTEES[service_code]


def ready_cases(rng, count):
    for case in cases(rng, count):
        yield {"order_date": case["dispatch"], "handling_days": str(rng.randint(0, 6))}


def resolve_ready(order_date, handling_days):
    return (
        date.fromisoformat(order_date) + timedelta(days=int(handling_days))
    ).isoformat()


SCHEMA = Schema(
    id="parcel_delivery_estimate",
    tools=(
        Tool(
            id="parcel_delivery_estimate",
            names=(
                "estimate_delivery_date",
                "add_transit_days",
                "calculate_parcel_arrival",
                "compute_delivery_date",
                "project_shipment_arrival",
                "find_delivery_date",
                "calculate_transit_arrival",
                "estimate_parcel_delivery",
                "add_calendar_transit_days",
                "determine_arrival_date",
            ),
            descriptions=(
                "Calculate delivery date by adding calendar days to dispatch.",
                "Estimate arrival from a dispatch date and calendar-day transit duration.",
                "Add the transit duration in calendar days to the dispatch date.",
                "Compute the estimated delivery date from dispatch and transit days.",
                "Determine parcel arrival by adding calendar days to dispatch.",
                "Project a shipment's delivery date using its calendar-day transit time.",
                "Find the estimated arrival date after the specified transit days.",
                "Calculate when delivery is expected by counting calendar days from dispatch.",
                "Estimate the parcel's arrival from its dispatch date and transit duration.",
                "Return the dispatch date plus the given number of calendar days.",
            ),
            parameters=(
                Parameter(names=("dispatch", "dispatch_date")),
                Parameter(names=("days", "transit_days")),
            ),
        ),
        Tool(
            id="project_hub_arrival",
            names=("project_hub_arrival",),
            descriptions=("Estimate when a parcel reaches its first sorting hub.",),
            parameters=(
                Parameter(("dispatch_date",)),
                Parameter(("hub_transit_days",)),
            ),
        ),
        Tool(
            id="count_delivery_weekdays",
            names=("count_delivery_weekdays",),
            descriptions=("Count Monday-to-Friday delivery days between two dates.",),
            parameters=(Parameter(("dispatch_date",)), Parameter(("arrival_date",))),
        ),
        Tool(
            id="lookup_delivery_guarantee",
            names=("lookup_delivery_guarantee",),
            descriptions=(
                "Return the guaranteed transit window for a shipping service.",
            ),
            parameters=(Parameter(("service_code",)),),
        ),
        Tool(
            id="estimate_dispatch_ready_date",
            names=("estimate_dispatch_ready_date",),
            descriptions=("Add the warehouse handling time to the order date.",),
            parameters=(Parameter(("order_date",)), Parameter(("handling_days",))),
        ),
    ),
    tasks=(
        Task(
            id="estimate",
            traces=(
                (
                    User(
                        (
                            "Dispatch is {dispatch} and transit takes {days} calendar days. What is the estimated delivery date?",
                            "Add {days} calendar days to dispatch date {dispatch} to estimate arrival.",
                            "When should a parcel dispatched {dispatch} arrive after {days} calendar days?",
                            "Estimate delivery by adding {days} calendar days to {dispatch}.",
                            "A shipment leaves on {dispatch}; its transit is {days} calendar days. Find the arrival date.",
                            "What date is {days} calendar days after dispatch on {dispatch}?",
                            "Project the delivery date for a {dispatch} dispatch with {days} calendar days in transit.",
                            "Count {days} calendar days from {dispatch} to estimate the parcel's delivery.",
                            "The dispatch date is {dispatch}, with a {days}-calendar-day transit. When is delivery estimated?",
                            "Calculate arrival for dispatch {dispatch} and transit of {days} calendar days.",
                            "For a parcel sent {dispatch}, add {days} calendar days to find estimated delivery.",
                            "Give the estimated delivery date: dispatch {dispatch}, transit {days} calendar days.",
                        )
                    ),
                    Call("parcel_delivery_estimate"),
                    Assistant(("{result}", "{result}")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="weekdays",
            traces=(
                (
                    User(
                        (
                            "The parcel leaves on {dispatch_date} and arrives on {arrival_date}. How many weekdays fall after dispatch through arrival inclusive? Count Monday to Friday only.",
                            "Count Monday-to-Friday days from the day after {dispatch_date} through {arrival_date}. Include arrival if it is a weekday.",
                        )
                    ),
                    Call("count_delivery_weekdays"),
                    Assistant(
                        ("{result} weekdays.", "There are {result} delivery weekdays.")
                    ),
                ),
            ),
            cases=weekday_cases,
        ),
        Task(
            id="hub",
            traces=(
                (
                    User(
                        (
                            "A parcel leaves on {dispatch_date}; the first sorting hub is {hub_transit_days} calendar days away. When will it reach that hub, not the customer?",
                            "What is the expected first-hub scan date if the parcel dispatches {dispatch_date} and takes {hub_transit_days} calendar days to reach the sorting facility?",
                        )
                    ),
                    Call("project_hub_arrival"),
                    Assistant(("Estimated first hub arrival: {result}.",)),
                ),
            ),
            cases=hub_cases,
        ),
        Task(
            id="guarantee",
            traces=(
                (
                    User(
                        (
                            "What transit window does sample service {service_code} guarantee?",
                            "Look up the published delivery guarantee for the sample service code {service_code}, not a date for a specific parcel.",
                        )
                    ),
                    Call("lookup_delivery_guarantee"),
                    Assistant(("Guaranteed window: {result}.",)),
                ),
            ),
            cases=guarantee_cases,
        ),
        Task(
            id="ready",
            traces=(
                (
                    User(
                        (
                            "An order placed on {order_date} takes {handling_days} calendar days to prepare in the warehouse. When is it ready to dispatch?",
                            "Add {handling_days} calendar days of handling to the order date {order_date}. Give the date it can leave, not the arrival date.",
                        )
                    ),
                    Call("estimate_dispatch_ready_date"),
                    Assistant(("Expected dispatch-ready date: {result}.",)),
                ),
            ),
            cases=ready_cases,
        ),
    ),
)


def resolve(dispatch, days):
    arrival = date.fromisoformat(dispatch) + timedelta(days=int(days))
    return f"Estimated delivery: {arrival.isoformat()}."


SIMULATIONS = {
    "parcel_delivery_estimate": (prepare, resolve),
    "count_delivery_weekdays": (prepare, resolve_weekdays),
    "project_hub_arrival": (prepare, resolve_hub),
    "lookup_delivery_guarantee": (prepare, resolve_guarantee),
    "estimate_dispatch_ready_date": (prepare, resolve_ready),
}
