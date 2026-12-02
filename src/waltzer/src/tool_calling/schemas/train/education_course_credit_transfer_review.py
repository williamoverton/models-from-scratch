"""Distinguish requirement equivalence from elective credit and registrar review."""

from functools import partial
from hashlib import sha256

from ...schema_types import (
    Assistant,
    Call,
    Parameter,
    Schema,
    Task,
    Tool,
    User,
    direct_case,
)


TOPICS = ("statistics", "economics", "computing", "psychology")


def _source(record):
    topic, units, proof = sha256(record.encode()).digest()[:3]
    hold = (
        ("missing syllabus", "transcript not verified")[proof % 2]
        if proof % 5 == 0
        else "none"
    )
    return {"topic": TOPICS[topic % 4], "units": str(1 + units % 5), "hold": hold}


def _requirement(requirement):
    topic, units = sha256(requirement.encode()).digest()[:2]
    return {
        "target": f"R-{requirement}",
        "topic": TOPICS[topic % len(TOPICS)],
        "minimum": str(3 + units % 2),
        "elective_minimum": "2",
    }


def _route(record, requirement):
    source = _source(record)
    rule = _requirement(requirement)
    if source["hold"] != "none":
        return 2
    if source["topic"] == rule["topic"] and int(source["units"]) >= int(
        rule["minimum"]
    ):
        return 0
    return 1 if int(source["units"]) >= int(rule["elective_minimum"]) else 3


def _equivalence(record, target):
    if _route(record, target.removeprefix("R-")) != 0:
        return {"status": "not posted"}
    return {
        "status": "requirement satisfied",
        "target": target,
        "posting": f"P-{record}",
    }


def _elective(record, units):
    source = _source(record)
    if source["hold"] != "none" or units != source["units"] or int(units) < 2:
        return {"status": "not posted"}
    return {"status": "elective posted", "units": units, "posting": f"E-{record}"}


def _review(record, reason):
    return {
        "ticket": f"Q-{record}",
        "reason": reason,
        "status": "registrar review pending",
    }


def _cases(rng, count, *, branch=None):
    for _ in range(count):
        while True:
            record = f"X{rng.randrange(10000, 99999)}"
            requirement = f"C{rng.randrange(100, 999)}"
            if branch is None or _route(record, requirement) == branch:
                yield {
                    "record": record,
                    "requirement": requirement,
                    "exception": rng.choice(
                        (
                            "repeat credit",
                            "catalog year exception",
                            "cross-listed credit",
                        )
                    ),
                }
                break


RECORD = Parameter(("record", "transfer_ref"))
REQUIREMENT = Parameter(("requirement", "degree_rule"))
ROUTE = User(
    (
        "Process {record} against requirement {requirement}. Post equivalence for a verified topic and unit match, otherwise eligible elective credit. Send evidence holds or courses below both thresholds to the registrar without posting.",
        "Evaluate {record} for {requirement}. Prefer the requirement if topic and minimum units match, then elective if eligible. Route incomplete or ineligible records to registrar review; don't award those credit.",
        "Review {record} for rule {requirement}: satisfy it if verified evidence meets topic and units. Otherwise post eligible elective units. If evidence is incomplete or neither credit rule fits, request human review only.",
    )
)
SOURCE = Call("source", record="{record}", save_as="transcript")
RULE = Call("rule", requirement="{requirement}", save_as="rule")

SCHEMA = Schema(
    id="education_course_credit_transfer_review",
    offer_all_tools=True,
    tools=(
        Tool(
            "source",
            ("read_transfer_evidence", "inspect_external_course"),
            (
                "Read the incoming course's syllabus topic, transcript units and verification hold.",
                "Look up the source course and check whether the registrar has both evidence documents.",
            ),
            (RECORD,),
        ),
        Tool(
            "rule",
            ("read_degree_requirement", "lookup_credit_rule"),
            (
                "Read the requirement's posting target, required topic and minimum units for both routes.",
                "Read the catalog's topic and unit criteria for equivalence and the elective fallback.",
            ),
            (REQUIREMENT,),
        ),
        Tool(
            "equivalence",
            ("post_requirement_equivalence", "satisfy_degree_rule"),
            (
                "Post transfer credit against a specific requirement target.",
                "Apply a verified matching course to the degree requirement, not the elective pool.",
            ),
            (RECORD, Parameter(("target", "requirement_slot"))),
        ),
        Tool(
            "elective",
            ("post_elective_credit", "award_general_units"),
            (
                "Apply verified transferable units to the elective pool only.",
                "Post elective units without marking any degree requirement satisfied.",
            ),
            (RECORD, Parameter(("units", "elective_units"))),
        ),
        Tool(
            "review",
            ("refer_to_registrar", "queue_transfer_review"),
            (
                "Open human review without awarding credit. Use 'below both unit minimums' when neither unit threshold is met.",
                "Send the evidence hold or exception reason to the registrar; label unit shortfalls 'below both unit minimums'.",
            ),
            (RECORD, Parameter(("reason", "review_issue"))),
        ),
    ),
    tasks=(
        Task(
            "evaluate_a",
            (
                (
                    ROUTE,
                    SOURCE,
                    RULE,
                    Call("equivalence", record="{record}", target="{rule.target}"),
                    Assistant(
                        (
                            "The verified {transcript.topic} course meets the {rule.minimum}-unit minimum with {transcript.units} units. I posted {result.posting} against {result.target}.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch=0),
        ),
        Task(
            "evaluate_b",
            (
                (
                    ROUTE,
                    SOURCE,
                    RULE,
                    Call("elective", record="{record}", units="{transcript.units}"),
                    Assistant(
                        (
                            "Source: {transcript.topic}, {transcript.units} units. The rule needs {rule.topic} and {rule.minimum}. I posted {result.units} elective units only ({result.posting}).",
                        )
                    ),
                ),
            ),
            partial(_cases, branch=1),
        ),
        Task(
            "evaluate_c",
            (
                (
                    ROUTE,
                    SOURCE,
                    RULE,
                    Call("review", record="{record}", reason="{transcript.hold}"),
                    Assistant(
                        (
                            "No credit posted. I sent the evidence hold ({result.reason}) to the registrar under {result.ticket}.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch=2),
        ),
        Task(
            "evaluate_d",
            (
                (
                    ROUTE,
                    SOURCE,
                    RULE,
                    Call(
                        "review", record="{record}", reason="below both unit minimums"
                    ),
                    Assistant(
                        (
                            "The course has {transcript.units} unit, below both minimums. I referred it as {result.ticket} and posted nothing.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch=3),
        ),
        Task(
            "catalog_readout",
            (
                (
                    User(
                        (
                            "What topic and unit minimum does {requirement} require? Include the elective minimum; don't evaluate an external course.",
                            "Read the catalog rule for {requirement}, including the threshold for electives. No postings.",
                            "For rule {requirement}, just give me the topic and both thresholds.",
                        )
                    ),
                    RULE,
                    Assistant(
                        (
                            "{rule.topic} requires at least {rule.minimum} units. The elective minimum is {rule.elective_minimum} units.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "declared_exception",
            (
                (
                    User(
                        (
                            "Send transfer record {record} to the registrar for {exception}. Don't post credit.",
                            "Open a human review for {record}; the exception reason is {exception}. Leave the credit record alone.",
                            "Refer {record} to a registrar reviewer for this issue: {exception}. No award yet.",
                        )
                    ),
                    Call("review", record="{record}", reason="{exception}"),
                    Assistant(
                        (
                            "I filed {result.ticket} for {result.reason}. No credit was posted.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "source": (direct_case, _source),
    "rule": (direct_case, _requirement),
    "equivalence": (direct_case, _equivalence),
    "elective": (direct_case, _elective),
    "review": (direct_case, _review),
}
