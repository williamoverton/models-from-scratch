"""Use a fictional reuse ledger for the exact edition component and territory."""

from dataclasses import dataclass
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


_PD = "public domain"
_RESTRICTED = "restricted"
_UNREVIEWED = "no ruling"
_PARTS = (
    "frontispiece",
    "map",
    "portrait",
    "insert",
    "glossary",
    "plate",
    "vignette",
    "translation note",
)
_TERRITORIES = ("North Reach", "Fenn Coast", "West Shoal")


@dataclass(frozen=True)
class Component:
    edition: str
    part: str
    embedded: str | None
    asset: str
    receipt: str


def _registers():
    rng = Random(19339)
    components, ledger, volume, listings = {}, {}, {}, {}
    for kind, number in product(_PARTS, range(1, 26)):
        part = f"{kind} {number}"
        assessments = [
            (_PD, False, True),
            (_PD, False, False),
            (_RESTRICTED, False, False),
            (_UNREVIEWED, False, False),
            (_PD, True, False),
        ]
        rng.shuffle(assessments)
        for ruling, bundled, listed in assessments:
            edition, asset, receipt = (f"{rng.getrandbits(48):012x}" for _ in range(3))
            other_kind = rng.choice([name for name in _PARTS if name != kind])
            embedded = f"{other_kind} {rng.randint(1, 25)}" if bundled else None
            row = Component(edition, part, embedded, asset, receipt)
            components[edition, part] = row
            primary = rng.choice(_TERRITORIES)
            for territory in _TERRITORIES:
                volume[edition, territory] = rng.choice((_PD, _RESTRICTED, _UNREVIEWED))
                if territory == primary:
                    ledger[edition, part, territory] = ruling
                    listings[receipt, territory] = asset if listed else None
                else:
                    ledger[edition, part, territory] = rng.choice(
                        (_PD, _RESTRICTED, _UNREVIEWED)
                    )
                    listings[receipt, territory] = rng.choice((asset, None))
    return components, ledger, volume, listings


_COMPONENTS, _LEDGER, _VOLUME, _LISTINGS = _registers()
_ASSETS = {row.asset: row for row in _COMPONENTS.values()}


def _volume(edition, territory):
    return {"ruling": _VOLUME[edition, territory]}


def _component(edition, component, territory):
    return {"ruling": _LEDGER[edition, component, territory]}


def _asset(edition, component):
    row = _COMPONENTS[edition, component]
    return {"asset": row.asset, "also_contains": row.embedded}


def _release(asset, territory):
    row = _ASSETS[asset]
    if row.embedded is not None or _LEDGER[row.edition, row.part, territory] != _PD:
        return {"status": "rejected"}
    return {"receipt": row.receipt, "asset": asset}


def _listing(receipt, territory):
    return {"asset": _LISTINGS[receipt, territory]}


def _cases(rng, count, *, route=None):
    by_part = {}
    for row in _COMPONENTS.values():
        for territory in _TERRITORIES:
            ruling = _LEDGER[row.edition, row.part, territory]
            if ruling != _PD:
                branch = ruling
            elif row.embedded is not None:
                branch = "bundled"
            elif row.asset == _LISTINGS[row.receipt, territory]:
                branch = "verified"
            else:
                branch = "not_listed"
            if route is None or route == branch:
                by_part.setdefault(row.part, []).append((row.edition, territory))
    for part in rng.sample(list(by_part), count):
        edition, territory = rng.choice(by_part[part])
        yield {
            "edition": edition,
            "component": part,
            "territory": territory,
            "parent_flag": _VOLUME[edition, territory],
        }


_EDITION = Parameter(("edition", "edition_ref"))
_COMPONENT = Parameter(("component", "part_name"))
_TERRITORY = Parameter(("territory", "reuse_region"))
_FAMILY = Call("volume", edition="{edition}", territory="{territory}", save_as="volume")
_LEDGER_ENTRY = Call(
    "component",
    edition="{edition}",
    component="{component}",
    territory="{territory}",
    save_as="entry",
)
_FILE = Call("asset", edition="{edition}", component="{component}", save_as="file")
_REUSE = User(
    (
        "The {territory} volume flag for {edition} is {parent_flag}. Release only {component}, only if its own ledger says public domain there; check the listing if released.",
        "For {edition}, the {territory} volume entry says {parent_flag}. Check {component} separately and release it alone if public domain there. Confirm any release in the listing.",
        "I need just {component} from {edition} in {territory}. The book flag says {parent_flag}; require public domain for the part itself, and verify the listing after any release.",
    )
)


def _reuse(route, reply):
    steps = (_REUSE, _LEDGER_ENTRY)
    if route not in (_RESTRICTED, _UNREVIEWED):
        steps += (_FILE,)
    if route in ("verified", "not_listed"):
        steps += (
            Call(
                "release",
                asset="{file.asset}",
                territory="{territory}",
                save_as="write",
            ),
            Call(
                "listing",
                receipt="{write.receipt}",
                territory="{territory}",
                save_as="listing",
            ),
        )
    return Task(
        route.replace(" ", "_"),
        ((*steps, Assistant(reply)),),
        partial(_cases, route=route),
    )


SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("volume", _volume),
        ("component", _component),
        ("asset", _asset),
        ("release", _release),
        ("listing", _listing),
    )
}

SCHEMA = Schema(
    "facsimile_public_domain_edition_component_boundary",
    (
        Tool(
            "volume",
            ("read_volume_ruling", "book_reuse_flag"),
            (
                "Read the fictional ledger's volume-level ruling only.",
                "Look up a book flag, not its individual parts.",
            ),
            (_EDITION, _TERRITORY),
        ),
        Tool(
            "component",
            ("read_component_ruling", "edition_part_rights"),
            (
                "Read the exact part's fictional rights ruling.",
                "Look up a component ruling for one territory.",
            ),
            (_EDITION, _COMPONENT, _TERRITORY),
        ),
        Tool(
            "asset",
            ("read_asset_contents", "component_file_scope"),
            (
                "Read the asset reference and any other embedded part.",
                "Check if the release file includes another component.",
            ),
            (_EDITION, _COMPONENT),
        ),
        Tool(
            "release",
            ("release_component_asset", "publish_cleared_part"),
            (
                "Release an isolated asset cleared for that territory.",
                "Publish a component file with a public-domain ruling.",
            ),
            (Parameter(("asset", "asset_ref")), _TERRITORY),
        ),
        Tool(
            "listing",
            ("read_territory_listing", "served_reuse_entry"),
            (
                "Read the actual listed asset by receipt and territory.",
                "Check the independent public listing for a release.",
            ),
            (Parameter(("receipt", "release_receipt")), _TERRITORY),
        ),
    ),
    (
        Task(
            "book_flag",
            (
                (
                    User(
                        (
                            "I'm looking at {component} in {edition}; read the {territory} volume flag only.",
                            "For my work on {component}, what does the book-level ledger say for {edition} in {territory}?",
                            "Show {edition}'s overall flag in {territory}, not the status of {component}.",
                        )
                    ),
                    _FAMILY,
                    Assistant(
                        (
                            "The volume-level flag is {volume.ruling}; it doesn't rule on that part.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "part_ruling",
            (
                (
                    User(
                        (
                            "Read the ledger for {component} in {edition}, in {territory}.",
                            "What's the exact {territory} reuse ruling for {edition}'s {component}?",
                            "I need {component}'s own {territory} ledger entry for edition {edition}.",
                        )
                    ),
                    _LEDGER_ENTRY,
                    Assistant(("The component ruling is {entry.ruling}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "file_scope",
            (
                (
                    User(
                        (
                            "Which asset contains {component} of {edition}? Is another part embedded?",
                            "Read the file scope for {component} in {edition}, not its reuse status.",
                            "For {edition}'s {component}, show the file reference and whether it includes another part.",
                        )
                    ),
                    _FILE,
                    Assistant(
                        (
                            "Asset {file.asset}; additional part: {file.also_contains} (None means standalone).",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        _reuse(
            _RESTRICTED,
            (
                "The component's own entry is restricted in {territory}. I didn't release it.",
            ),
        ),
        _reuse(
            _UNREVIEWED,
            (
                "The part has no ruling in {territory}; the book flag doesn't fill that gap. I didn't release it.",
            ),
        ),
        _reuse(
            "bundled",
            (
                "The part is cleared, but its file also contains {file.also_contains}. No release: you asked for the component alone.",
            ),
        ),
        _reuse(
            "verified",
            (
                "I released the standalone {component} and confirmed the listed asset in {territory}.",
            ),
        ),
        _reuse(
            "not_listed",
            (
                "The release logged asset {write.asset}, but no asset appears for it in {territory}. Delivery isn't verified.",
            ),
        ),
    ),
    offer_all_tools=True,
)
