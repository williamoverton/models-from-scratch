"""Distinguish same-title submissions without conflating revision leads and collaborators."""

from functools import partial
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


TITLES = ("Salt Maps", "Feather Season", "Blue Stair", "Borrowed Fog", "Wind Index")
HANDLES = ("inkcomet", "cloudwisp", "tinsparrow", "reedstatic", "slatemoth", "lampfern")


def _revisions(packet):
    rng = Random(f"anthology/submission-intake/{packet}")
    first, second, reserved = (
        f"R{number}" for number in rng.sample(range(100, 999), 3)
    )
    return first, second, reserved


def _intake(packet):
    first, second, _ = _revisions(packet)
    return {"ids": f"{first},{second}", "stamp": "same intake minute"}


def _role_rows(packet):
    first, second, reserved = _revisions(packet)
    rng = Random(f"anthology/contributor-declarations/{packet}")
    left, right = rng.sample(HANDLES, 2)
    second_lead = rng.choice((right, right, left))
    if rng.randrange(5) == 0:
        second = reserved
    return {
        first: (left, right),
        second: (second_lead, right if second_lead == left else left),
    }


def _roles(packet):
    return {
        "credits": " / ".join(
            f"{key}: lead {lead}, collaborator {partner}"
            for key, (lead, partner) in _role_rows(packet).items()
        )
    }


def _match(packet, ids, contributor):
    rows = _role_rows(packet)
    if set(rows) != set(ids.split(",")):
        return {
            "finding": f"intake and declarations disagree (declarations list {', '.join(rows)})"
        }
    matches = [revision for revision, (lead, _) in rows.items() if lead == contributor]
    if not matches:
        partnered = any(partner == contributor for _, partner in rows.values())
        return {
            "finding": "listed only as collaborator"
            if partnered
            else "not listed in the declarations"
        }
    if len(matches) > 1:
        return {"finding": f"named lead on both {' and '.join(matches)}"}
    return {"finding": f"unique lead revision {matches[0]}", "revision": matches[0]}


def _manifest(packet, revision):
    first, second, _ = _revisions(packet)
    if revision not in (first, second):
        return {"finding": "no file received under that intake ID"}
    rng = Random(f"anthology/submitted-file/{packet}/{revision}")
    return {
        "finding": f"{rng.randrange(2, 15)} pages; seal {rng.randrange(0x1000, 0xFFFF):04x}"
    }


def _queue(packet, revision, contributor):
    match = _match(packet, _intake(packet)["ids"], contributor)
    return {
        "status": "queued for review"
        if match.get("revision") == revision
        else "not queued: identity unverified"
    }


def _cases(rng, count, *, unique=None):
    while count:
        packet = f"{rng.choice(TITLES)} / {rng.randrange(1000, 9999)}"
        intake = _intake(packet)
        handles = sorted(
            {handle for pair in _role_rows(packet).values() for handle in pair}
        )
        contributor = rng.choice([*handles, *handles, rng.choice(HANDLES)])
        if (
            unique is not None
            and ("revision" in _match(packet, intake["ids"], contributor)) != unique
        ):
            continue
        yield {
            "packet": packet,
            "contributor": contributor,
            "revision": rng.choice(intake["ids"].split(",")),
        }
        count -= 1


PACKET = Parameter(("packet", "submission_packet"))
REVISION = Parameter(("revision", "intake_id"))
CONTRIBUTOR = Parameter(("contributor", "credit_handle"))
SHELF = User(
    (
        "List the intake IDs under {packet}; the title alone doesn't identify a revision.",
        "What revisions arrived under {packet}, and did they share an intake minute?",
        "Give me the submissions shelf's IDs and timestamp relationship for {packet}.",
    )
)
CREDIT = User(
    (
        "Show the lead and collaborator declarations filed under {packet}, as recorded.",
        "Which roles does the credit sheet list for the revisions on {packet}?",
        "Read the contributor declarations for {packet}; don't infer roles from intake order.",
    )
)
FILE = User(
    (
        "For {packet} revision {revision}, what page count and file seal were received?",
        "Look up the file manifest on {packet} at intake ID {revision}.",
        "I already know it's {revision} on {packet}; just read that file's intake manifest.",
    )
)
IDENTIFY = User(
    (
        "Which revision of {packet} did {contributor} lead? Reconcile intake and declared roles; don't queue anything.",
        "Find out if {contributor} uniquely led a revision on {packet}, not just collaborated.",
        "Compare intake IDs and credit declarations for {packet}. Is {contributor} the lead on exactly one?",
    )
)
ROUTE = User(
    (
        "Queue the revision of {packet} that {contributor} led, only if intake and declared roles identify exactly one.",
        "Send {contributor}'s lead revision on {packet} to review if the intake IDs and role sheet agree uniquely.",
        "You may queue one revision of {packet}: the only one verified as led by {contributor}. Otherwise leave the queue alone.",
    )
)

INTAKE = Call("intake", save_as="intake", packet="{packet}")
MATCH = Call(
    "match",
    save_as="match",
    packet="{packet}",
    ids="{intake.ids}",
    contributor="{contributor}",
)

SCHEMA = Schema(
    id="anthology_submission_simultaneous_revision_identity",
    tools=(
        Tool(
            "intake",
            ("list_submission_intake", "intake_shelf"),
            (
                "List intake IDs and time relationship for a packet.",
                "Read the arrival shelf for same-title revisions.",
            ),
            (PACKET,),
        ),
        Tool(
            "roles",
            ("read_role_declarations", "contributor_credit_sheet"),
            (
                "Read declared lead and collaborator by revision ID.",
                "Show the independent contributor role records.",
            ),
            (PACKET,),
        ),
        Tool(
            "manifest",
            ("read_submitted_manifest", "revision_file_seal"),
            (
                "Get the page count and seal of an exact intake ID.",
                "Read received file details for one revision.",
            ),
            (PACKET, REVISION),
        ),
        Tool(
            "match",
            ("match_revision_lead", "verify_intake_attribution"),
            (
                "Compare shelf IDs to declared roles and resolve a unique lead revision.",
                "Check intake membership and lead credit; collaborators do not count.",
            ),
            (PACKET, Parameter(("ids", "shelf_revision_ids")), CONTRIBUTOR),
        ),
        Tool(
            "queue",
            ("queue_exact_revision", "route_lead_submission"),
            (
                "Queue the exact revision for the verified lead.",
                "Send one identified lead revision to review.",
            ),
            (PACKET, REVISION, CONTRIBUTOR),
        ),
    ),
    tasks=(
        Task(
            "intake-ids",
            (
                (
                    SHELF,
                    INTAKE,
                    Assistant(("IDs {intake.ids} arrived in the {intake.stamp}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "declared-roles",
            (
                (
                    CREDIT,
                    Call("roles", packet="{packet}"),
                    Assistant(("{result.credits}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "received-file",
            (
                (
                    FILE,
                    Call("manifest", packet="{packet}", revision="{revision}"),
                    Assistant(("{revision}: {result.finding}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "identify-lead",
            (
                (
                    IDENTIFY,
                    INTAKE,
                    MATCH,
                    Assistant(("For {contributor}: {match.finding}. Nothing queued.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "route-unique",
            (
                (
                    ROUTE,
                    INTAKE,
                    MATCH,
                    Call(
                        "queue",
                        packet="{packet}",
                        revision="{match.revision}",
                        contributor="{contributor}",
                    ),
                    Assistant(("{match.revision}: {result.status}.",)),
                ),
            ),
            partial(_cases, unique=True),
        ),
        Task(
            "withhold-route",
            (
                (
                    ROUTE,
                    INTAKE,
                    MATCH,
                    Assistant(("Nothing queued for {contributor}: {match.finding}.",)),
                ),
            ),
            partial(_cases, unique=False),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "intake": (direct_case, _intake),
    "roles": (direct_case, _roles),
    "manifest": (direct_case, _manifest),
    "match": (direct_case, _match),
    "queue": (direct_case, _queue),
}
