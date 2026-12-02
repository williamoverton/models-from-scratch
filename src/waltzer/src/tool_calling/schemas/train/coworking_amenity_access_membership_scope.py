"""Compare documented amenity eligibility with a separate access directory, read only."""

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


BRANCHES = (
    "inactive",
    "guest_at_members_room",
    "unsponsored",
    "no_local_record",
    "local_near_miss",
    "documented",
    "directory_conflict",
)


def _fixtures():
    rng = Random(220734)
    codes = iter(rng.sample(range(10000, 999999), (len(BRANCHES) + 4) * 224 * 2))
    for branch in BRANCHES:
        eligible = branch in BRANCHES[5:]
        for index in range(672 if eligible else 224):
            request, proof = (str(next(codes)) for _ in range(2))
            site, other_site = rng.sample(("Bramble", "Seam", "Aster", "Grain"), 2)
            room, other_room = rng.sample(
                ("photo bay", "sound booth", "sewing lab", "print studio"), 2
            )
            scopes = ("sponsored guest or member", "member", "member with local grant")
            scope = scopes[index // 224] if eligible else rng.choice(scopes)
            role = (
                "member"
                if scope != "sponsored guest or member"
                else rng.choice(("member", "guest"))
            )
            if branch == "guest_at_members_room":
                role, scope = "guest", rng.choice(("member", "member with local grant"))
            elif branch == "unsponsored":
                role, scope = "guest", "sponsored guest or member"
            elif branch in {"no_local_record", "local_near_miss"}:
                role, scope = "member", "member with local grant"
            credential = {
                "role": role,
                "current": branch != "inactive",
                "host_confirmed": branch != "unsponsored" if role == "guest" else False,
                "grant": "none" if branch == "no_local_record" else proof,
            }
            grant = {"site": site, "room": room, "current": True}
            if branch == "local_near_miss":
                key = ("site", "room", "current")[index % 3]
                grant[key] = {"site": other_site, "room": other_room, "current": False}[
                    key
                ]
            directory = {
                "access_list": "not listed"
                if branch == "directory_conflict"
                else "listed"
            }
            yield (
                request,
                (branch, site, room, scope, credential, proof, grant, directory),
            )


REQUESTS = dict(_fixtures())
GRANTS = {entry[5]: entry[6] for entry in REQUESTS.values()}


def _credential(request):
    return REQUESTS[request][4]


def _policy(request):
    _, site, room, scope, *_ = REQUESTS[request]
    return {"site": site, "room": room, "admits_current": scope}


def _grant(grant):
    return GRANTS[grant]


def _directory(request):
    return REQUESTS[request][7]


def _listing(request):
    _, site, room, *_ = REQUESTS[request]
    return {"site": site, "room": room}


def _cases(rng, count, *, branch=None, local=None):
    branches = BRANCHES[5:] if branch == "eligible" else (branch,)
    pool = [
        key
        for key, entry in REQUESTS.items()
        if (branch is None or entry[0] in branches)
        and (local is None or (entry[3] == "member with local grant") == local)
    ]
    for request in rng.sample(pool, count):
        _, site, room, _, _, _, grant, directory = REQUESTS[request]
        reason = ""
        if branch == "local_near_miss":
            reason = next(
                reason
                for failed, reason in (
                    (grant["site"] != site, "it covers another location"),
                    (grant["room"] != room, "it covers another amenity"),
                    (not grant["current"], "it is no longer current"),
                )
                if failed
            )
        comparison = (
            "The directory agrees."
            if directory["access_list"] == "listed"
            else "The directory disagrees; working access isn't confirmed."
        )
        yield {
            "request": request,
            "site": site,
            "room": room,
            "reason": reason,
            "comparison": comparison,
        }


REQUEST = Parameter(("request", "access_ref"))
CREDENTIAL = Call("credential", request="{request}", save_as="credential")
POLICY = Call("policy", request="{request}", save_as="policy")
GRANT = Call("grant", grant="{credential.grant}", save_as="local_grant")
DIRECTORY = Call("directory", request="{request}", save_as="directory")
LISTING = Call("listing", request="{request}", save_as="listing")
REVIEW = User(
    (
        "For {request}, is my access to the {room} at {site} documented? Check role and local requirements, then compare with the directory only if I qualify. Don't activate anything.",
        "Check what my credential on {request} actually covers at {site}'s {room}. If it qualifies on paper, check whether I'm listed. This isn't an activation request.",
        "Does {request} document access for the {room} at {site}? Respect guest, member and local-grant rules. Compare eligible access with the directory, without changing it.",
    )
)


def _review(branch, *, local=False):
    trace = (REVIEW, CREDENTIAL)
    if branch == "inactive":
        reply = "The credential isn't current, so it doesn't support access. Nothing was activated."
    else:
        trace += (POLICY,)
        if branch == "guest_at_members_room":
            reply = "{site}'s {room} requires a member. The credential is a guest credential, so it doesn't qualify."
        elif branch == "unsponsored":
            reply = "Guests need host confirmation here, and the credential has none. Access isn't documented."
        elif branch == "no_local_record":
            reply = "Membership alone doesn't cover {site}'s {room}. There's no local grant linked, so access isn't documented."
        elif branch == "local_near_miss":
            trace += (GRANT,)
            reply = "The grant doesn't qualify because {reason}. Membership alone doesn't cover this amenity."
        else:
            if local:
                trace += (GRANT,)
            trace += (DIRECTORY,)
            reply = "The {credential.role} credential meets the documented rule at {site}. Directory: {directory.access_list}. {comparison} Nothing was activated or changed."
    return trace + (Assistant((reply,)),)


SCHEMA = Schema(
    "coworking_amenity_access_membership_scope",
    (
        Tool(
            "credential",
            ("read_access_credential", "credential_scope"),
            (
                "Read role, current status, sponsorship and grant link.",
                "Look up the request's membership or guest credential.",
            ),
            (REQUEST,),
        ),
        Tool(
            "policy",
            ("amenity_access_rule", "site_eligibility"),
            (
                "Read guest, member and local-grant requirements.",
                "Find the access rule for the requested amenity.",
            ),
            (REQUEST,),
        ),
        Tool(
            "grant",
            ("read_location_grant", "local_access_record"),
            (
                "Open a grant's site, amenity and current status.",
                "Read a local grant by its reference.",
            ),
            (Parameter(("grant", "grant_ref")),),
        ),
        Tool(
            "directory",
            ("read_amenity_directory", "check_access_listing"),
            (
                "Read the requester's existing access-list entry.",
                "Check the independent access directory, without activation.",
            ),
            (REQUEST,),
        ),
        Tool(
            "listing",
            ("amenity_request_location", "lookup_amenity_site"),
            (
                "Identify the amenity and location named on the request.",
                "Read the request's site and room, not its access status.",
            ),
            (REQUEST,),
        ),
    ),
    tuple(
        Task(branch, (_review(branch),), partial(_cases, branch=branch))
        for branch in BRANCHES[:5]
    )
    + tuple(
        Task(
            f"eligible_{kind}",
            (_review("eligible", local=local),),
            partial(_cases, branch="eligible", local=local),
        )
        for kind, local in (("general", False), ("local", True))
    )
    + (
        Task(
            "requirements",
            (
                (
                    User(
                        (
                            "What eligibility rule is recorded for {request}? Don't look up my personal access.",
                            "Does the amenity on {request} require guests, members, or a location grant? I just need the posted rule.",
                            "Look up the policy on {request}, not whether my credential qualifies.",
                        )
                    ),
                    POLICY,
                    Assistant(
                        (
                            "The {policy.room} at {policy.site} admits current credentials under this rule: {policy.admits_current}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "directory_only",
            (
                (
                    User(
                        (
                            "Do I already have a directory listing on {request}? Don't infer policy or activate access.",
                            "Just read my access-list entry on {request}.",
                            "What's in the access directory for {request}? No changes.",
                        )
                    ),
                    DIRECTORY,
                    Assistant(
                        (
                            "The directory says {directory.access_list}. That's a listing check, not an eligibility decision.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "location_only",
            (
                (
                    User(
                        (
                            "Which amenity and site did I put on {request}? Don't check access.",
                            "Tell me the room and location from request {request}, nothing about eligibility.",
                            "Read back the requested amenity and its site on {request}.",
                        )
                    ),
                    LISTING,
                    Assistant(
                        ("The request is for the {listing.room} at {listing.site}.",)
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("credential", _credential),
        ("policy", _policy),
        ("grant", _grant),
        ("directory", _directory),
        ("listing", _listing),
    )
}
