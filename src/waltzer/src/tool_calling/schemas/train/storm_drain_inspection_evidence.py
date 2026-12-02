from random import Random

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


def _work_note(drain):
    rng = Random(drain + "/work")
    action = rng.choice(
        ("grate swept", "silt removed from apron", "collection basket emptied")
    )
    return {
        "status": "work complete",
        "note": action,
        "walkthrough": "not documented in work note",
    }


def _inspection(drain):
    rng = Random(drain + "/inspection")
    observation = rng.choice(("clear", "obstructed", "not recorded"))
    if observation == "clear":
        reference = f"EV-{rng.randrange(100000, 1000000)}"
        return {"observation": observation, "attachment": reference}
    if observation == "obstructed":
        detail = rng.choice(
            (
                "leaves cover the slots",
                "a branch blocks the inlet",
                "sediment covers the opening",
            )
        )
        return {"observation": observation, "detail": detail}
    return {
        "observation": observation,
        "detail": "No field observation was entered after the work.",
    }


def _verify_attachment(attachment):
    rng = Random(attachment)
    verified, reason = rng.choice(
        (
            (True, "a signed post-work check confirms the inlet is open"),
            (True, "a dated post-work grate and throat check confirms free flow"),
            (False, "the image is from before the work"),
            (False, "the attachment is a crew completion slip, not an inlet check"),
            (False, "the image does not show this inlet"),
        )
    )
    return {
        "verification": "verified clear" if verified else "unverified",
        "detail": reason,
    }


def _close(drain, attachment):
    inspection = _inspection(drain)
    if (
        inspection.get("attachment") != attachment
        or _verify_attachment(attachment)["verification"] != "verified clear"
    ):
        raise ValueError(
            "Closure needs a matched, verified-clear inspection attachment"
        )
    return {"drain": drain, "status": "inspection closed as verified clear"}


def _request_check(drain, shift):
    return {
        "drain": drain,
        "shift": shift,
        "status": "field inspection queued; existing status unchanged",
    }


def _cases(branch=None):
    def build(rng, count):
        for _ in range(count):
            while True:
                drain = f"SD-{rng.randrange(100000, 1000000)}"
                if branch is None:
                    break
                inspection = _inspection(drain)
                state = inspection["observation"]
                if state == "clear":
                    state = _verify_attachment(inspection["attachment"])["verification"]
                if state == branch:
                    break
            yield {
                "drain": drain,
                "shift": rng.choice(("next morning route", "next afternoon route")),
            }

    return build


_CLOSE_REQUEST = User(
    (
        "The crew marked work complete for {drain}. Close the inspection only if there is verified post-work evidence of a clear inlet; otherwise tell me what is missing or failed.",
        "Please check the inspection evidence for {drain}. A completion note alone isn't enough. Close it only with a verified clear inlet.",
        "Can we close {drain}'s inspection? Do so only if a post-work inlet check actually verifies it is clear. Report why it stays open otherwise.",
    )
)
_READ = Call("inspection", save_as="inspection", drain="{drain}")
_VERIFY = Call("attachment", save_as="evidence", attachment="{inspection.attachment}")

SCHEMA = Schema(
    id="storm_drain_inspection_evidence",
    offer_all_tools=True,
    tools=(
        Tool(
            "work",
            ("read_drain_work_note", "fetch_drain_crew_record"),
            (
                "Read actions and completion status from the maintenance crew work note, not inspection evidence.",
                "Look up what work was marked done on a drain; a work note does not verify inlet condition.",
            ),
            (Parameter(("drain", "asset_id")),),
        ),
        Tool(
            "inspection",
            ("read_drain_inspection", "get_inlet_observation"),
            (
                "Read the drain's post-work field observation and any linked evidence reference.",
                "Fetch the latest post-work inlet condition entry, including absent observations and attached evidence IDs.",
            ),
            (Parameter(("drain", "asset_id")),),
        ),
        Tool(
            "attachment",
            ("verify_drain_attachment", "check_inlet_evidence"),
            (
                "Verify whether an attachment documents a clear inlet after the drain work.",
                "Examine a linked inspection attachment for a valid post-work clearance check, not a completion slip.",
            ),
            (Parameter(("attachment", "evidence_id")),),
        ),
        Tool(
            "close",
            ("close_verified_drain_inspection", "record_inlet_clearance"),
            (
                "Close a drain inspection only with a linked verified-clear attachment and authorization.",
                "Record verified inlet clearance against a drain using the evidence that passed verification.",
            ),
            (
                Parameter(("drain", "asset_id")),
                Parameter(("attachment", "evidence_id")),
            ),
        ),
        Tool(
            "request",
            ("queue_drain_field_check", "request_inlet_inspection"),
            (
                "Schedule a new field check of a drain on the requested route without closing the inspection.",
                "Add an inlet inspection to a chosen field shift; leave the existing inspection record open.",
            ),
            (Parameter(("drain", "asset_id")), Parameter(("shift", "route_slot"))),
        ),
    ),
    tasks=(
        Task(
            "closure_1",
            (
                (
                    _CLOSE_REQUEST,
                    _READ,
                    _VERIFY,
                    Call(
                        "close",
                        drain="{drain}",
                        attachment="{inspection.attachment}",
                    ),
                    Assistant(
                        (
                            "{result.drain}: {result.status}. Evidence {inspection.attachment}: {evidence.detail}.",
                        )
                    ),
                ),
            ),
            _cases("verified clear"),
        ),
        Task(
            "closure_2",
            (
                (
                    _CLOSE_REQUEST,
                    _READ,
                    _VERIFY,
                    Assistant(
                        (
                            "I left {drain} open. The field entry says clear, but {evidence.detail}; that does not verify post-work clearance.",
                        )
                    ),
                ),
            ),
            _cases("unverified"),
        ),
        Task(
            "closure_3",
            (
                (
                    _CLOSE_REQUEST,
                    _READ,
                    Assistant(
                        (
                            "I left {drain} open. The post-work inspection found an obstruction: {inspection.detail}.",
                        )
                    ),
                ),
            ),
            _cases("obstructed"),
        ),
        Task(
            "closure_4",
            (
                (
                    _CLOSE_REQUEST,
                    _READ,
                    Assistant(
                        (
                            "I left {drain} open. {inspection.detail} The completed job alone does not establish clearance.",
                        )
                    ),
                ),
            ),
            _cases("not recorded"),
        ),
        Task(
            "work_handoff",
            (
                (
                    User(
                        (
                            "What did the crew actually do on {drain}? Read the maintenance note, not the inlet inspection.",
                            "Pull the completion note for {drain}. I only need the work action and status, not a clearance decision.",
                            "For the work handoff on {drain}, quote the recorded action and completion state. Do not close the inspection.",
                        )
                    ),
                    Call("work", drain="{drain}"),
                    Assistant(
                        (
                            "Crew note: {result.status}; {result.note}. Site walkthrough: {result.walkthrough}.",
                        )
                    ),
                ),
            ),
            _cases(),
        ),
        Task(
            "observation_only",
            (
                (
                    User(
                        (
                            "What's the field observation in {drain}'s post-work inspection? I only need the recorded condition, not verification or closure.",
                            "Read the inlet condition on file for {drain}. Don't validate supporting evidence or change the record.",
                            "Tell me what the inspection entry says about {drain}; stop at the field observation.",
                        )
                    ),
                    _READ,
                    Assistant(
                        (
                            "Recorded inlet condition: {inspection.observation}. No verification or closure performed.",
                        )
                    ),
                ),
            ),
            _cases(),
        ),
        Task(
            "route_request",
            (
                (
                    User(
                        (
                            "Add a field inspection for {drain} to the {shift}. Leave the old inspection record alone.",
                            "Send a crew to check the inlet at {drain} on the {shift}; this is a new inspection request, not closure.",
                            "Please schedule an on-site inlet check for {drain}, using the {shift}.",
                        )
                    ),
                    Call("request", drain="{drain}", shift="{shift}"),
                    Assistant(("{result.drain}, {result.shift}: {result.status}.",)),
                ),
            ),
            _cases(),
        ),
    ),
)

SIMULATIONS = {
    "work": (direct_case, _work_note),
    "inspection": (direct_case, _inspection),
    "attachment": (direct_case, _verify_attachment),
    "close": (direct_case, _close),
    "request": (direct_case, _request_check),
}
