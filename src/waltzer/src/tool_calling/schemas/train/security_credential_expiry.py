from collections import Counter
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
        ids = rng.sample([f"CR-{n}" for n in range(100, 200)], 3)
        days = rng.sample(range(1, 300), 3)
        records = [
            (identifier, (date(2027, 1, 1) + timedelta(days=day)).isoformat())
            for identifier, day in zip(ids, days)
        ]
        yield {
            "credentials": "; ".join(
                f"{identifier} expires {expiry}" for identifier, expiry in records
            )
        }


def prepare(*, task_id, case):
    records = [entry.split(" expires ") for entry in case["credentials"].split("; ")]
    identifier, _ = min(records, key=lambda entry: entry[1])
    return Decision(fields=case, arguments={"credential": identifier})


def resolve(credential):
    return f"Flagged credential: {credential}"


def expiry_months_cases(rng, count):
    for case in cases(rng, count):
        yield {
            "expiry_dates": ", ".join(
                record.split(" expires ")[1]
                for record in case["credentials"].split("; ")
            )
        }


def resolve_expiry_months(expiry_dates):
    months = Counter(
        date.fromisoformat(value).strftime("%Y-%m")
        for value in expiry_dates.split(", ")
    )
    return "; ".join(f"{month}: {months[month]}" for month in sorted(months))


_CREDENTIAL_RECORDS = {
    "CR-104": ("2026-03-18", "Aster Operations"),
    "CR-117": ("2026-05-20", "Birch Records"),
    "CR-128": ("2026-07-09", "Cedar Support"),
    "CR-142": ("2026-09-25", "Aster Operations"),
    "CR-156": ("2026-11-11", "Birch Records"),
    "CR-181": ("2026-12-02", "Meadow Services"),
}


def credential_record_cases(rng, count):
    for _ in range(count):
        yield {"credential_id": rng.choice(tuple(_CREDENTIAL_RECORDS))}


def resolve_creation_date(credential_id):
    return _CREDENTIAL_RECORDS[credential_id][0]


def resolve_custodian(credential_id):
    return _CREDENTIAL_RECORDS[credential_id][1]


_ROTATION_DAYS = {
    "demo badge": 30,
    "training pass": 60,
    "practice token": 90,
    "exercise key": 180,
}


def rotation_cases(rng, count):
    for _ in range(count):
        yield {"credential_type": rng.choice(tuple(_ROTATION_DAYS))}


def resolve_rotation(credential_type):
    return str(_ROTATION_DAYS[credential_type])


SCHEMA = Schema(
    id="security_credential_expiry",
    tools=(
        Tool(
            id="security_credential_expiry",
            names=(
                "flag_credential",
                "mark_credential",
                "flag_credential_by_id",
                "mark_credential_by_id",
                "flag_security_credential",
                "mark_security_credential",
                "flag_specified_credential",
                "mark_specified_credential",
                "set_credential_flag",
                "flag_credential_record",
            ),
            descriptions=(
                "Flag a credential by ID.",
                "Mark the specified credential.",
                "Flag the supplied credential.",
                "Mark a credential identified by its ID.",
                "Flag the given security credential.",
                "Mark the supplied credential record.",
                "Flag a specified credential by identifier.",
                "Mark a security credential by ID.",
                "Set a flag on the identified credential.",
                "Flag the credential matching the supplied ID.",
            ),
            parameters=(Parameter(names=("credential", "credential_id")),),
        ),
        Tool(
            id="lookup_credential_creation_date",
            names=("lookup_credential_creation_date",),
            descriptions=("Read when a credential metadata record was created.",),
            parameters=(Parameter(("credential_id",)),),
        ),
        Tool(
            id="get_credential_rotation_interval",
            names=("get_credential_rotation_interval",),
            descriptions=("Read a credential type's scheduled rotation interval.",),
            parameters=(Parameter(("credential_type",)),),
        ),
        Tool(
            id="summarize_expiry_by_month",
            names=("summarize_expiry_by_month",),
            descriptions=("Count sample credential expiry dates by month.",),
            parameters=(Parameter(("expiry_dates",)),),
        ),
        Tool(
            id="get_credential_custodian",
            names=("get_credential_custodian",),
            descriptions=(
                "Look up the custodian listed for a sample credential record.",
            ),
            parameters=(Parameter(("credential_id",)),),
        ),
    ),
    tasks=(
        Task(
            id="earliest",
            traces=(
                (
                    User(
                        (
                            "Credentials: {credentials}. Flag the one with the earliest expiry date.",
                            "Which credential expires first? Flag it: {credentials}.",
                            "From {credentials}, flag the credential with the earliest expiration.",
                            "Compare the expiry dates in {credentials} and flag the first to expire.",
                            "Flag the credential whose expiration date comes earliest: {credentials}.",
                            "Among {credentials}, identify and flag the soonest-expiring credential.",
                            "Select the minimum expiry date in {credentials} and flag its credential.",
                            "Use {credentials} to flag the credential that expires before the others.",
                            "Flag the credential associated with the earliest date in {credentials}.",
                            "Review {credentials}; flag whichever credential has the first expiry.",
                            "For {credentials}, flag the ID with the oldest expiration date.",
                            "Find the earliest expiring credential in {credentials} and flag it.",
                        )
                    ),
                    Call("security_credential_expiry"),
                    Assistant(("{result}.", "{result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="expiry_months",
            traces=(
                (
                    User(
                        (
                            "These fictional credential records expire on {expiry_dates}. How many expiries fall in each year and month? Do not flag the records.",
                            "Group these sample expiry dates by calendar month and give the count in each group: {expiry_dates}.",
                        )
                    ),
                    Call("summarize_expiry_by_month"),
                    Assistant(
                        ("Monthly counts: {result}.", "Expiries by month: {result}.")
                    ),
                ),
            ),
            cases=expiry_months_cases,
        ),
        Task(
            id="creation_date",
            traces=(
                (
                    User(
                        (
                            "On what date was fictional credential record {credential_id} created?",
                            "Find the date that entry {credential_id} was first added to the sample credential register.",
                        )
                    ),
                    Call("lookup_credential_creation_date"),
                    Assistant(
                        ("Created on {result}.", "The record was created on {result}.")
                    ),
                ),
            ),
            cases=credential_record_cases,
        ),
        Task(
            id="custodian",
            traces=(
                (
                    User(
                        (
                            "Which team is listed as the custodian of sample credential record {credential_id}?",
                            "For a fictional register correction, which team keeps entry {credential_id}?",
                        )
                    ),
                    Call("get_credential_custodian"),
                    Assistant(
                        (
                            "Listed custodian: {result}.",
                            "The entry lists {result} as custodian.",
                        )
                    ),
                ),
            ),
            cases=credential_record_cases,
        ),
        Task(
            id="rotation",
            traces=(
                (
                    User(
                        (
                            "How many days does the fictional training catalog specify between routine rotations for a {credential_type}?",
                            "For the sample credential type {credential_type}, what is the scheduled rotation period in days?",
                        )
                    ),
                    Call("get_credential_rotation_interval"),
                    Assistant(
                        (
                            "Scheduled interval: {result} days.",
                            "The training catalog lists {result} days between rotations.",
                        )
                    ),
                ),
            ),
            cases=rotation_cases,
        ),
    ),
)


SIMULATIONS = {
    "security_credential_expiry": (prepare, resolve),
    "summarize_expiry_by_month": (direct_case, resolve_expiry_months),
    "lookup_credential_creation_date": (direct_case, resolve_creation_date),
    "get_credential_custodian": (direct_case, resolve_custodian),
    "get_credential_rotation_interval": (direct_case, resolve_rotation),
}
