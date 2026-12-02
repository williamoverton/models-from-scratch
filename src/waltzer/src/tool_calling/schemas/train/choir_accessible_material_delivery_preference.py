"""Prepare an exact approved material privately, without contacting recipients."""

from datetime import date, timedelta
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

OUTCOMES = (
    "ready",
    "unavailable",
    "substitute",
    "wrong_edition",
    "no_approval",
    "wrong_recipient",
    "public_route",
)
FORMATS = (
    "large print",
    "Braille",
    "tagged PDF",
    "audio score",
    "plain text",
    "MusicXML",
)
RECIPIENTS = (
    "Nola Verin",
    "Ari Bellor",
    "Ili Carven",
    "Seth Lorne",
    "Teo Kerrin",
    "Ade Orren",
    "Remi Neral",
    "Ena Folven",
    "Liv Tassen",
    "Pia Venn",
)
TITLES = (
    "Ember Waltz",
    "North Lantern",
    "Glass Heron",
    "Orchard Rain",
    "Winter Relay",
    "Aster Canon",
    "Slate Tide",
    "Pearl Walk",
    "Cedar Bells",
    "Evening Moss",
)


def _catalog():
    rng = Random(69493)
    outcomes = list(OUTCOMES) * 196
    rng.shuffle(outcomes)
    requests, approvals, inventory, routes = {}, {}, {}, {}
    ids = rng.sample(range(10000, 99999), len(outcomes) * 6)
    days = rng.sample(range(2200), len(outcomes))
    for i, outcome in enumerate(outcomes):
        ticket, consent, shelf, route, main_asset, other_asset = (
            f"M{n}" for n in ids[6 * i : 6 * i + 6]
        )
        recipient, other = rng.sample(RECIPIENTS, 2)
        title = rng.choice(TITLES)
        edition, other_edition = rng.sample(range(1, 10), 2)
        exact, alternative = rng.sample(FORMATS, 2)
        day = date(2027, 1, 1) + timedelta(days=days[i])
        requests[ticket] = (recipient, title, edition, consent, shelf, day)
        approvals[consent] = (None if outcome == "no_approval" else exact, route)
        routes[route] = (
            other if outcome == "wrong_recipient" else recipient,
            outcome != "public_route",
        )
        assets = []
        if outcome not in ("unavailable", "substitute"):
            assets.append(
                (
                    main_asset,
                    other_edition if outcome == "wrong_edition" else edition,
                    exact,
                )
            )
        if outcome != "unavailable":
            assets.append((other_asset, edition, alternative))
        rng.shuffle(assets)
        inventory[shelf] = assets
    return requests, approvals, inventory, routes


REQUESTS, APPROVALS, INVENTORY, ROUTES = _catalog()


def _request(ticket):
    recipient, title, edition, consent, shelf, day = REQUESTS[ticket]
    return {
        "recipient": recipient,
        "title": title,
        "edition": edition,
        "approval": consent,
        "shelf": shelf,
        "day": str(day),
    }


def _approval(approval):
    exact, route = APPROVALS[approval]
    return {"approved_format": exact, "route": route}


def _assets(shelf):
    assets = INVENTORY[shelf]
    return {
        "copies": "; ".join(
            f"{asset}: ed {edition}, {fmt}" for asset, edition, fmt in assets
        )
        or "none"
    }


def _route(route):
    owner, private = ROUTES[route]
    return {"owner": owner, "access": "private" if private else "public roster"}


def _matching(ticket):
    _, _, edition, approval, shelf, _ = REQUESTS[ticket]
    exact, _ = APPROVALS[approval]
    return next(
        (
            asset
            for asset, version, fmt in INVENTORY[shelf]
            if version == edition and fmt == exact
        ),
        None,
    )


def _draft(ticket, asset, route):
    recipient, title, edition, approval, _, _ = REQUESTS[ticket]
    exact, approved_route = APPROVALS[approval]
    if (
        exact is None
        or route != approved_route
        or ROUTES[route] != (recipient, True)
        or _matching(ticket) != asset
    ):
        return {"status": "blocked"}
    return {"status": "private draft", "material": f"{title}, ed {edition}"}


def _outcome(ticket):
    recipient, _, _, approval, shelf, _ = REQUESTS[ticket]
    exact, route = APPROVALS[approval]
    if exact is None:
        return "no_approval"
    if not _matching(ticket):
        assets = INVENTORY[shelf]
        if not assets:
            return "unavailable"
        return (
            "wrong_edition"
            if any(fmt == exact for _, _, fmt in assets)
            else "substitute"
        )
    owner, private = ROUTES[route]
    if owner != recipient:
        return "wrong_recipient"
    return "ready" if private else "public_route"


def _cases(rng, count, *, outcome=None):
    pool = [
        ticket for ticket in REQUESTS if outcome is None or _outcome(ticket) == outcome
    ]
    for ticket in rng.sample(pool, count):
        recipient, title, _, approval, shelf, day = REQUESTS[ticket]
        _, route = APPROVALS[approval]
        yield {
            "ticket": ticket,
            "recipient": recipient,
            "title": title,
            "shelf": shelf,
            "route": route,
            "asset": _matching(ticket),
            "day": str(day),
        }


PREPARE = User(
    (
        "Prepare {title} for {recipient} on {ticket} only if the approved format exists in the requested edition and the approved route is private and theirs. Don't use substitutes, send, or touch the public roster.",
        "Draft the private delivery on {ticket} for {recipient}: exact approved {title} edition and format, through their verified private route only. Keep preferences off the roster and don't send.",
        "For {recipient}'s {title} request {ticket}, prepare but don't send only if the exact approved copy is available and the approved destination is privately theirs. No fallback or public roster changes.",
    )
)
BRIEF = Call("request", ticket="{ticket}", save_as="brief")
APPROVED = Call("approval", approval="{brief.approval}", save_as="private_note")
AVAILABLE = Call("assets", shelf="{brief.shelf}", save_as="inventory")
DESTINATION = Call("route", route="{private_note.route}", save_as="audit")
DRAFT = Call("draft", ticket="{ticket}", asset="{asset}", route="{private_note.route}")
ENDINGS = {
    "ready": (
        AVAILABLE,
        DESTINATION,
        DRAFT,
        Assistant(
            (
                "{result.material} is prepared for {recipient}: {result.status} only. Nothing was sent or added to the roster.",
            )
        ),
    ),
    "unavailable": (
        AVAILABLE,
        Assistant(
            (
                "No copies are available on the shelf. I didn't prepare a delivery or change the roster.",
            )
        ),
    ),
    "substitute": (
        AVAILABLE,
        Assistant(
            (
                "The shelf only has an unapproved format. Please confirm an approved copy privately; I didn't substitute or prepare anything.",
            )
        ),
    ),
    "wrong_edition": (
        AVAILABLE,
        Assistant(
            (
                "The approved format exists only for a different edition; the requested edition isn't available in it. I didn't prepare a substitute.",
            )
        ),
    ),
    "no_approval": (
        Assistant(
            (
                "There is no approved format on file. Please obtain approval privately before I prepare anything.",
            )
        ),
    ),
    "wrong_recipient": (
        AVAILABLE,
        DESTINATION,
        Assistant(
            (
                "The route belongs to someone else. Please confirm a private route for {recipient}; no draft made.",
            )
        ),
    ),
    "public_route": (
        AVAILABLE,
        DESTINATION,
        Assistant(
            (
                "The route is public, so I stopped before drafting or sharing any preferences. Please confirm a private route.",
            )
        ),
    ),
}
TICKET = Parameter(("ticket", "request_ref"))
APPROVAL = Parameter(("approval", "private_note_ref"))
SHELF = Parameter(("shelf", "catalog_ref"))
ROUTE = Parameter(("route", "destination_ref"))
ASSET = Parameter(("asset", "copy_ref"))

SCHEMA = Schema(
    id="choir_accessible_material_delivery_preference",
    offer_all_tools=True,
    tools=(
        Tool(
            "request",
            ("read_score_delivery_request", "lookup_material_ticket"),
            (
                "Read requested score edition and source refs.",
                "Find the material brief and its approval and shelf keys.",
            ),
            (TICKET,),
        ),
        Tool(
            "approval",
            ("read_private_format_approval", "inspect_recipient_delivery_consent"),
            (
                "Read the exact approved format and route privately.",
                "Look up private delivery authorization; not for roster use.",
            ),
            (APPROVAL,),
        ),
        Tool(
            "assets",
            ("list_score_copies", "read_material_shelf"),
            (
                "List available copies by edition and format.",
                "Inspect which files are stocked on a shelf.",
            ),
            (SHELF,),
        ),
        Tool(
            "route",
            ("inspect_delivery_route", "verify_destination_access"),
            (
                "Read route owner and visibility from the directory.",
                "Check who controls a delivery destination and whether it's private.",
            ),
            (ROUTE,),
        ),
        Tool(
            "draft",
            ("prepare_private_score_delivery", "draft_material_handoff"),
            (
                "Draft delivery of one copy to a private route; never send.",
                "Stage the selected material and destination privately.",
            ),
            (TICKET, ASSET, ROUTE),
        ),
    ),
    tasks=(
        *(
            Task(
                f"prepare_{outcome}",
                ((PREPARE, BRIEF, APPROVED, *ENDINGS[outcome]),),
                partial(_cases, outcome=outcome),
            )
            for outcome in OUTCOMES
        ),
        Task(
            "public_material_metadata",
            (
                (
                    User(
                        (
                            "What score title and edition from {ticket} can I mention on the public roster? Don't post or include personal details.",
                            "Give me just the shareable material title and edition on {ticket}; leave the roster untouched.",
                            "From {ticket}, read the title and edition for a public note, without personal preferences or any edits.",
                        )
                    ),
                    BRIEF,
                    Assistant(
                        (
                            "Public material details only: {brief.title}, edition {brief.edition}. Nothing posted.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_available_copies",
            (
                (
                    User(
                        (
                            "What's stocked for {title} on {day}'s shelf {shelf}? No recipient lookup or delivery.",
                            "List the editions and formats on {shelf} for the {day} inventory, not a handoff.",
                            "Read the {day} stock snapshot {shelf}: which {title} copies are available?",
                        )
                    ),
                    Call("assets", shelf="{shelf}"),
                    Assistant(("Available copies: {result.copies}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "audit_route_directory",
            (
                (
                    User(
                        (
                            "For the {day} internal audit, check the owner and privacy of {route}. Don't prepare delivery.",
                            "Read the {day} directory entry for {route}, including who controls it; no message or roster edit.",
                            "Who owns destination {route} as of {day}, and is it private? This is a private audit.",
                        )
                    ),
                    Call("route", route="{route}"),
                    Assistant(
                        (
                            "Directory record: {result.owner}, {result.access}. No delivery prepared.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "request": (direct_case, _request),
    "approval": (direct_case, _approval),
    "assets": (direct_case, _assets),
    "route": (direct_case, _route),
    "draft": (direct_case, _draft),
}
