"""Keep contributor permission separate from consent to exhibit the group work."""

from functools import partial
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

_OUTLETS = (
    "wall",
    "kiosk",
    "web",
    "program",
    "window",
    "newsletter",
    "catalog",
    "archive",
    "class",
    "jury",
    "lobby",
    "tour",
    "brochure",
    "preview",
)
_VIEWS = (
    "scan",
    "photo",
    "detail",
    "crop",
    "slide",
    "sketch",
    "render",
    "screenshot",
    "diagram",
    "thumbnail",
    "contact sheet",
    "proof",
    "negative",
    "silhouette",
)
_CREDITS = (
    "printmaker",
    "illustrator",
    "photographer",
    "letterer",
    "designer",
    "collagist",
)
_TILES = ("A tile", "B tile", "C tile", "D tile")


def _records():
    rng = Random(62547)
    # Consent is recorded per outlet and per view of the work, not per artist name.
    specs = list(
        product(
            _OUTLETS,
            _VIEWS,
            _TILES,
            ("whole", "solo"),
            (
                "confirmed",
                "diverged",
                "wrong_staged_view",
                "other_scope",
                "other_outlet",
                "other_view",
                "wrong_signer",
                "wrong_contributor",
            ),
        )
    )
    specs = [
        spec for spec in specs if spec[3] == "solo" or spec[4] != "wrong_contributor"
    ]
    rng.shuffle(specs)
    codes = iter(rng.sample(range(0x1000, 0x10000), 4 * len(specs)))
    for outlet, view, tile, mode, outcome in specs:
        piece, grant, receipt, alternate = (f"{next(codes):04x}" for _ in range(4))
        scope = "whole" if mode == "whole" else tile
        other = tile if mode == "whole" else "whole"
        authority = other if outcome == "other_scope" else scope
        approved_outlet = (
            rng.choice([value for value in _OUTLETS if value != outlet])
            if outcome == "other_outlet"
            else outlet
        )
        approved_view = (
            rng.choice([value for value in _VIEWS if value != view])
            if outcome == "other_view"
            else view
        )
        staged_view = (
            rng.choice([value for value in _VIEWS if value != view])
            if outcome == "wrong_staged_view"
            else view
        )
        collective = (authority == "whole") != (outcome == "wrong_signer")
        craft = rng.choice(_CREDITS)
        person, other_person = rng.sample(range(1, 33), 2)
        credit = f"{craft} {person}"
        other_credit = f"{craft} {other_person}"
        group = f"studio group {rng.randrange(1, 17)}"
        signer = (
            group
            if collective
            else other_credit
            if outcome == "wrong_contributor"
            else credit
        )
        yield (
            piece,
            {
                "scope": scope,
                "outlet": outlet,
                "view": view,
                "tile": tile,
                "credit": credit,
                "collective": group,
                "signer": signer,
                "other_tile": rng.choice([value for value in _TILES if value != tile]),
                "other_credit": other_credit,
                "authority": authority,
                "approved_outlet": approved_outlet,
                "approved_view": approved_view,
                "grant": grant,
                "receipt": receipt,
                "outcome": outcome,
                "by": "collective" if collective else "contributor",
                "index": {
                    "scope": other if outcome == "diverged" else scope,
                    "view": staged_view,
                    "receipt": alternate if outcome == "diverged" else receipt,
                },
            },
        )


_RECORDS = dict(_records())


def _roster(piece):
    row = _RECORDS[piece]
    return {
        "component": row["tile"],
        "credited": row["credit"],
        "collective": row["collective"],
        "other_tile": row["other_tile"],
        "other_credit": row["other_credit"],
    }


def _consent(piece):
    row = _RECORDS[piece]
    return {
        "scope": row["authority"],
        "by": row["by"],
        "signer": row["signer"],
        "outlet": row["approved_outlet"],
        "view": row["approved_view"],
        "grant": row["grant"],
    }


def _stage(piece, scope, outlet, view, grant):
    record = _consent(piece)
    expected = (record["scope"], record["outlet"], record["view"], record["grant"])
    credit = _roster(piece)
    if scope == "whole":
        required_signer = ("collective", credit["collective"])
    elif scope == credit["component"]:
        required_signer = ("contributor", credit["credited"])
    else:
        return {"status": "unknown scope"}
    if (scope, outlet, view, grant) != expected or (
        record["by"],
        record["signer"],
    ) != required_signer:
        return {"status": "scope not authorized"}
    return {"receipt": _RECORDS[piece]["receipt"], "scope": scope, "view": view}


def _observe(piece, outlet):
    row = _RECORDS[piece]
    return (
        dict(row["index"]) if outlet == row["outlet"] else {"status": "no draft slot"}
    )


def _uses(piece):
    row = _RECORDS[piece]
    return {"outlet": row["outlet"], "view": row["view"], "scope": row["scope"]}


def _cases(rng, count, *, outcome=None, intent="proposal"):
    pool = {}
    for piece, row in _RECORDS.items():
        if outcome is not None and row["outcome"] != outcome:
            continue
        if intent == "credit":
            key = (row["tile"], row["credit"], row["collective"])
        elif intent == "consent":
            key = (
                row["authority"],
                row["by"],
                row["approved_outlet"],
                row["approved_view"],
            )
        else:
            key = (row["scope"], row["outlet"], row["view"])
        pool.setdefault(key, piece)
    for piece in rng.sample(list(pool.values()), count):
        row = _RECORDS[piece]
        yield {
            "piece": piece,
            "scope": row["scope"],
            "outlet": row["outlet"],
            "view": row["view"],
        }


def _other_use_cases(rng, count):
    cases = [
        *_cases(rng, (count + 1) // 2, outcome="other_view"),
        *_cases(rng, count // 2, outcome="other_outlet"),
    ]
    rng.shuffle(cases)
    yield from cases


PIECE = Parameter(("piece", "work_ref"))
SCOPE = Parameter(("scope", "display_unit"))
OUTLET = Parameter(("outlet", "destination"))
VIEW = Parameter(("view", "image_use"))
GRANT = Parameter(("grant", "consent_ref"))
CONSENT = Call("consent", piece="{piece}")
ROSTER = Call("roster", piece="{piece}", save_as="credit")
REQUEST = User(
    (
        "For {piece}, stage the {view} of {scope} for {outlet} only if that use is signed. Whole needs collective consent; a tile needs its own contributor's consent. Confirm the draft entry.",
        "Put {piece}'s {scope} {view} in the {outlet} draft if the right signer cleared that exact use: collective for whole, contributor for a tile. Check the draft after staging.",
        "Check consent for {piece}: {scope}, {view}, {outlet}. Stage only on an exact grant (collective for whole, contributor for their tile), then verify in the draft index.",
    )
)
STAGE = Call(
    "stage",
    piece="{piece}",
    scope="{scope}",
    outlet="{outlet}",
    view="{view}",
    grant="{result.grant}",
    save_as="write",
)
OBSERVE = Call("observe", piece="{piece}", outlet="{outlet}", save_as="seen")


def _stage_task(outcome, reply):
    calls = (CONSENT,)
    if outcome in ("confirmed", "diverged", "wrong_staged_view"):
        calls += (ROSTER, STAGE, OBSERVE)
    elif outcome == "wrong_contributor":
        calls += (ROSTER,)
    cases = (
        _other_use_cases if outcome == "other_use" else partial(_cases, outcome=outcome)
    )
    return Task(outcome, ((REQUEST, *calls, Assistant((reply,))),), cases)


SIMULATIONS = {
    "roster": (direct_case, _roster),
    "consent": (direct_case, _consent),
    "stage": (direct_case, _stage),
    "observe": (direct_case, _observe),
    "uses": (direct_case, _uses),
}

SCHEMA = Schema(
    id="art_portfolio_group_work_consent_partition",
    offer_all_tools=True,
    tools=(
        Tool(
            "roster",
            ("read_group_roster", "component_membership"),
            (
                "Read the credited individual component and collective body.",
                "Find the tile attribution and group membership.",
            ),
            (PIECE,),
        ),
        Tool(
            "consent",
            ("read_display_grant", "signed_use_scope"),
            (
                "Read signed scope, signer and permitted use.",
                "Find the actual permission, not the proposed display.",
            ),
            (PIECE,),
        ),
        Tool(
            "stage",
            ("stage_consented_view", "add_to_display_draft"),
            (
                "Stage an exactly authorized view in the editable draft.",
                "Add the scope and use covered by the signed grant.",
            ),
            (PIECE, SCOPE, OUTLET, VIEW, GRANT),
        ),
        Tool(
            "observe",
            ("observe_display_index", "read_staged_slot"),
            (
                "Read the draft index by artwork and outlet.",
                "Observe which receipt, scope and view the draft index shows.",
            ),
            (PIECE, OUTLET),
        ),
        Tool(
            "uses",
            ("read_proposed_use", "group_display_plan"),
            (
                "Read the proposed use without inferring consent.",
                "Show the requested scope, outlet and view.",
            ),
            (PIECE,),
        ),
    ),
    tasks=(
        _stage_task(
            "confirmed",
            "Verified the {seen.view} of {seen.scope} in the {outlet} draft under receipt {seen.receipt}.",
        ),
        _stage_task(
            "diverged",
            "The write returned {write.receipt} for {write.scope}, but the index shows {seen.receipt} for {seen.scope}. I can't confirm staging.",
        ),
        _stage_task(
            "wrong_staged_view",
            "The draft index shows the {seen.view} of {seen.scope} under receipt {seen.receipt}, but the write was for the {write.view}. I can't confirm staging.",
        ),
        _stage_task(
            "other_scope",
            "Nothing staged: the {result.by} grant covers {result.scope}, not {scope}.",
        ),
        _stage_task(
            "other_use",
            "Nothing staged: the grant covers the {result.view} at {result.outlet}, not the requested use ({view} at {outlet}).",
        ),
        _stage_task(
            "wrong_signer",
            "Nothing staged: the {result.by} signed for {result.scope}, but that's not the required signer for that scope.",
        ),
        _stage_task(
            "wrong_contributor",
            "Nothing staged: {result.signer} is credited on {credit.other_tile}, not {scope}. Consent for {scope} needs {credit.credited}.",
        ),
        Task(
            "read_credit",
            (
                (
                    User(
                        (
                            "Who is credited for the individual component of {piece} versus the collective work?",
                            "Read {piece}'s tile and collective credits, not its consent record.",
                            "Which component has a separate credit on {piece}, and who is the collective credit?",
                        )
                    ),
                    Call("roster", piece="{piece}"),
                    Assistant(
                        (
                            "{result.component}: {result.credited}; collective: {result.collective}.",
                        )
                    ),
                ),
            ),
            partial(_cases, intent="credit"),
        ),
        Task(
            "read_proposal",
            (
                (
                    User(
                        (
                            "What use is proposed for {piece}, regardless of what was cleared?",
                            "Show the display proposal for {piece}; don't stage the work.",
                            "Which scope, outlet and view does the proposal list for {piece}?",
                        )
                    ),
                    Call("uses", piece="{piece}"),
                    Assistant(
                        (
                            "Proposed: {result.scope}, {result.view}, {result.outlet}. This is not consent.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_consent",
            (
                (
                    User(
                        (
                            "What did the signer actually clear for {piece}? Don't stage anything.",
                            "Read the approved scope and use for {piece}, not the display plan.",
                            "Which signer granted which display use for {piece}? Read only.",
                        )
                    ),
                    CONSENT,
                    Assistant(
                        (
                            "Signed by {result.signer} ({result.by}) for {result.scope}, {result.view}, at {result.outlet}.",
                        )
                    ),
                ),
            ),
            partial(_cases, intent="consent"),
        ),
    ),
)
