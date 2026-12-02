"""Preview recusal routing for fictional applications; never assign reviewers."""

from itertools import product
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


_RULES = {
    "Pine": ("mentor", "household"),
    "Cove": ("collaborator", "household"),
    "Basin": ("collaborator", "mentor", "household"),
}
_RELATIONS = ("none", "mentor", "collaborator", "household")


def _route(revision, policy, declaration):
    if not declaration:
        return "hold for declaration"
    declared_revision, relation = declaration
    if declared_revision != revision:
        return "hold for renewal"
    return "recuse" if relation in _RULES[policy] else "eligible"


def _fixtures():
    rng = Random(7961)
    tracks = (
        "poetry",
        "translation",
        "essay",
        "hybrid",
        "stage",
        "sound",
        "fiction",
        "comics",
    )
    specs = list(product(tracks, range(1, 73)))
    apps = rng.sample(range(10000, 99999), len(specs))
    receipts = rng.sample(range(1 << 36), len(specs))
    files = rng.sample(range(10000, 99999), len(specs))
    for app, receipt, file, (track, round_no) in zip(apps, receipts, files, specs):
        panelist = rng.choice(
            ("Teal", "Aster", "Clay", "Ash", "Reed", "Fern", "Linden", "Sparrow")
        )
        policy = rng.choice(tuple(_RULES))
        revision = rng.choice((2, 3, 4, 5))
        exists = rng.randrange(6) != 0
        stale = rng.randrange(5) == 0
        disclosure = (revision - int(stale), rng.choice(_RELATIONS)) if exists else None
        # The clerk's queue is a separate snapshot of the revision and filing indexes.
        queued_revision = revision - int(rng.randrange(6) == 0)
        queued_disclosure = disclosure if rng.randrange(8) else None
        docketed = _route(queued_revision, policy, queued_disclosure)
        yield (
            f"A{app}",
            (
                track,
                round_no,
                panelist,
                policy,
                revision,
                f"D{file}" if exists else "none",
                disclosure,
                f"{receipt:09x}",
                docketed,
            ),
        )


_RECORDS = dict(_fixtures())
_QUEUE = {record[7]: record[8] for record in _RECORDS.values()}


def _cases(rng, count):
    for app in rng.sample(tuple(_RECORDS), count):
        track, round_no, panelist, *_ = _RECORDS[app]
        yield {
            "application": app,
            "panelist": panelist,
            "track": track,
            "round": round_no,
        }


def _docket(application):
    track, round_no, panelist, *_ = _RECORDS[application]
    return {"track": track, "round": round_no, "candidate": panelist}


def _policy(application):
    _, _, _, policy, revision, *_ = _RECORDS[application]
    return {
        "policy": policy,
        "revision": revision,
        "rule": f"Require a declaration for this revision; recuse for {', '.join(_RULES[policy])}.",
    }


def _declaration(application, panelist):
    _, _, owner, _, _, ref, signed, _, _ = _RECORDS[application]
    if owner != panelist or not signed:
        return {"file": "none", "covers": "no declaration"}
    revision, relation = signed
    return {"file": ref, "covers": f"revision {revision}; relationship: {relation}"}


def _preview(application, panelist, policy, declaration):
    _, _, exact_panelist, exact_policy, revision, file, signed, receipt, _ = _RECORDS[
        application
    ]
    if (panelist, policy, declaration) != (exact_panelist, exact_policy, file):
        return {"error": "evidence does not bind to this case"}
    return {"route": _route(revision, policy, signed), "receipt": receipt}


def _compare(receipt, expected_route):
    observed = _QUEUE[receipt]
    return {
        "observed": observed,
        "status": "agrees" if observed == expected_route else "disagrees",
    }


A = Parameter(("application", "submission_ref"))
P = Parameter(("panelist", "reviewer_label"))
POLICY = Call("policy", application="{application}", save_as="rule")
DECLARATION = Call(
    "declaration",
    application="{application}",
    panelist="{panelist}",
    save_as="disclosure",
)
SIMULATIONS = {
    key: (direct_case, fn)
    for key, fn in (
        ("docket", _docket),
        ("policy", _policy),
        ("declaration", _declaration),
        ("preview", _preview),
        ("compare", _compare),
    )
}

SCHEMA = Schema(
    "residency_application_panel_conflict_routing",
    (
        Tool(
            "docket",
            ("read_panel_docket", "application_candidate"),
            (
                "Read the proposed reviewer and cohort, not an assignment.",
                "Get the unassigned panel prospect for the application.",
            ),
            (A,),
        ),
        Tool(
            "policy",
            ("read_recusal_rule", "application_conflict_policy"),
            (
                "Read the documented rule and current application revision.",
                "Get the application revision and its applicable recusal standard.",
            ),
            (A,),
        ),
        Tool(
            "declaration",
            ("read_conflict_declaration", "panelist_disclosure"),
            (
                "Get disclosure, covered revision and reference for the exact pair.",
                "Look up the panelist's signed declaration on this application.",
            ),
            (A, P),
        ),
        Tool(
            "preview",
            ("preview_recusal_route", "draft_panel_disposition"),
            (
                "Preview a disposition from the exact pair's policy and declaration; never assign.",
                "Calculate an offline route recommendation without applying it.",
            ),
            (
                A,
                P,
                Parameter(("policy", "rule_ref")),
                Parameter(("declaration", "disclosure_ref")),
            ),
        ),
        Tool(
            "compare",
            ("compare_coordinator_queue", "verify_routing_preview"),
            (
                "Compare a preview to the separate coordinator queue by receipt.",
                "Check whether the clerk's recorded route agrees; no edits.",
            ),
            (
                Parameter(("receipt", "preview_ref")),
                Parameter(("expected_route", "proposed_route")),
            ),
        ),
    ),
    (
        Task(
            "docket",
            (
                (
                    User(
                        (
                            "Who is listed as the proposed reviewer for {track} application {application} in round {round}? Docket only.",
                            "Look up the candidate on the round {round} {track} docket for {application}. Don't decide their routing.",
                            "Check the proposed panelist in the docket for {application}, round {round} ({track}). Do not assign anyone.",
                        )
                    ),
                    Call("docket", application="{application}", save_as="entry"),
                    Assistant(
                        (
                            "The docket lists {entry.candidate} as the candidate, not an assignment.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "policy",
            (
                (
                    User(
                        (
                            "What recusal standard and revision apply to {application} in the round {round} {track} cohort? No panelist decision.",
                            "Read the conflict policy for {track} application {application} (round {round}) and tell me the version it applies to.",
                            "Tell me the written rule and current revision for round {round} application {application}, {track}. Don't check anyone's disclosure.",
                        )
                    ),
                    POLICY,
                    Assistant(
                        ("Revision {rule.revision}, {rule.policy} policy: {rule.rule}",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "disclosure",
            (
                (
                    User(
                        (
                            "What did {panelist} actually declare for {track} application {application}? I only need the signed disclosure.",
                            "Read {panelist}'s declaration for {application} ({track}). Give its covered revision and relationship, if filed.",
                            "Has a disclosure been filed by {panelist} for {track} application {application}? Report the file particulars, no decision.",
                        )
                    ),
                    DECLARATION,
                    Assistant(("Disclosure: {disclosure.covers}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "record_review",
            (
                (
                    User(
                        (
                            "Before a routing request, compare the current revision and recusal rule with {panelist}'s declaration on {track} application {application}. Don't preview a route.",
                            "For {application} ({track}), show me the applicable rule and {panelist}'s evidence, including any absent or old form. No routing yet.",
                            "Gather the rule and exact disclosure for {panelist} on {track} application {application}. I haven't authorized a routing preview.",
                        )
                    ),
                    POLICY,
                    DECLARATION,
                    Assistant(
                        (
                            "Current revision {rule.revision}. {rule.rule} Disclosure: {disclosure.covers}. No route prepared.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "route_preview",
            (
                (
                    User(
                        (
                            "For {panelist} on {track} application {application}, preview the conflict route from the rule and declaration, then check the coordinator queue. Don't assign.",
                            "Check {application} ({track}) policy and {panelist}'s exact disclosure. Preview the route and verify it against the clerk's queue; no live assignment.",
                            "I'd like an offline disposition for {track} application {application} and {panelist}, with a check against the coordinator's record. Do not change assignments.",
                        )
                    ),
                    POLICY,
                    DECLARATION,
                    Call(
                        "preview",
                        application="{application}",
                        panelist="{panelist}",
                        policy="{rule.policy}",
                        declaration="{disclosure.file}",
                        save_as="preview",
                    ),
                    Call(
                        "compare",
                        receipt="{preview.receipt}",
                        expected_route="{preview.route}",
                        save_as="queue",
                    ),
                    Assistant(
                        (
                            "Preview {preview.receipt}: {preview.route}. The queue {queue.status} ({queue.observed}). No assignment made.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)
