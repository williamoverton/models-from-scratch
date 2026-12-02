"""Resolve historical illustration references without treating a reused key as an ID."""

from collections import defaultdict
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

_LOCALITIES = (
    "East Quay",
    "North Beck",
    "Mill Bank",
    "Cinder Hill",
    "Old Ferry",
    "South Weir",
    "Ash Common",
    "High Causey",
)
_SUBJECTS = (
    "toll arch",
    "stone bridge",
    "sluice",
    "market cross",
    "ferry steps",
    "signal mast",
    "pump house",
    "kiln",
)
_MODES = ("confirmed", "duplicate", "tentative", "wrong_scope")


def _fixtures():
    rng = Random(37215)
    modes = list(_MODES) * 180
    rng.shuffle(modes)
    codes = iter(rng.sample(range(0x1000, 0xFFFF), 7 * len(modes)))
    for mode in modes:
        ref, slip, atlas, *entries = (f"{next(codes):04X}" for _ in range(7))
        plate, other_plate = map(str, rng.sample(range(3, 91), 2))
        place, other_place = rng.sample(_LOCALITIES, 2)
        key = rng.choice(("A", "B", "D", "F", "K", "R")) + str(rng.randrange(1, 10))
        subjects = rng.sample(_SUBJECTS, 4)
        rows = [
            (
                entries[0],
                plate,
                place if mode != "wrong_scope" else other_place,
                subjects[0],
            ),
            (
                entries[1],
                plate,
                place if mode == "duplicate" else other_place,
                subjects[1],
            ),
            (entries[2], other_plate, place, subjects[2]),
        ]
        if rng.getrandbits(1):
            rows.append((entries[3], other_plate, other_place, subjects[3]))
        rng.shuffle(rows)
        stamp = "tentative" if mode == "tentative" else "clear"
        yield ref, (atlas, key, slip, plate, place, rows, stamp, mode)


_REFS = dict(_fixtures())
_SLIPS = {
    slip: (plate, place, stamp)
    for _, _, slip, plate, place, _, stamp, _ in _REFS.values()
}
_REUSE = {(atlas, key): rows for atlas, key, _, _, _, rows, _, _ in _REFS.values()}
_BY_MODE = defaultdict(list)
for _ref, (_atlas, _key, _slip, _plate, _place, _, _, _mode) in _REFS.items():
    _BY_MODE[_mode].append(
        {
            "ref": _ref,
            "atlas": _atlas,
            "key": _key,
            "slip": _slip,
            "plate": _plate,
            "place": _place,
        }
    )


def _reference(ref):
    atlas, key, slip, *_ = _REFS[ref]
    return {"atlas": atlas, "key": key, "slip": slip}


def _slip(slip):
    plate, place, stamp = _SLIPS[slip]
    return {"plate": plate, "place": place, "reading": stamp}


def _summary(rows):
    return "; ".join(
        f"{entry}: {subject} (plate {plate}, {place})"
        for entry, plate, place, subject in rows
    )


def _exact(atlas, key, plate, place):
    rows = [row for row in _REUSE.get((atlas, key), ()) if row[1:3] == (plate, place)]
    return {
        "hits": len(rows),
        "entry": rows[0][0] if len(rows) == 1 else "",
        "matches": _summary(rows) or "none",
    }


def _inventory(atlas, key):
    return {"rows": _summary(_REUSE[atlas, key])}


def _link(ref, entry):
    atlas, key, slip, *_ = _REFS[ref]
    scope = _slip(slip)
    match = _exact(atlas, key, scope["plate"], scope["place"])
    if scope["reading"] != "clear" or not entry or match["entry"] != entry:
        return {"status": "refused"}
    return {"status": "linked"}


def _cases(rng, count, *, mode=None):
    pool = (
        _BY_MODE[mode]
        if mode
        else [case for group in _BY_MODE.values() for case in group]
    )
    return rng.sample(pool, count)


REF = Parameter(("ref", "reference_id"))
SLIP = Parameter(("slip", "margin_card"))
ATLAS = Parameter(("atlas", "volume"))
KEY = Parameter(("key", "illustration_letter"))
PLATE = Parameter(("plate", "printed_plate"))
PLACE = Parameter(("place", "locality"))
READ_REF = Call("reference", ref="{ref}", save_as="source")
READ_SLIP = Call("slip", slip="{source.slip}", save_as="scope")
MATCH = Call(
    "exact",
    atlas="{source.atlas}",
    key="{source.key}",
    plate="{scope.plate}",
    place="{scope.place}",
    save_as="match",
)
LINK = User(
    (
        "Resolve atlas reference {ref}. Link it only if the margin slip is clear and exactly one key occurrence matches both plate and locality.",
        "Check {ref} against its margin slip and the illustration register. Link a single exact plate-and-place match, never a guess.",
        "Can you link {ref} to its illustration? Do so only with a definite margin reading and one occurrence in that exact scope.",
    )
)


def _link_trace(mode):
    steps = (LINK, READ_REF, READ_SLIP)
    if mode == "tentative":
        return (
            *steps,
            Assistant(
                ("Left {ref} unlinked: the margin slip's reading is tentative.",)
            ),
        )
    steps += (MATCH,)
    if mode == "duplicate":
        return (
            *steps,
            Assistant(
                (
                    "Left {ref} unlinked. Two entries share that exact scope: {match.matches}.",
                )
            ),
        )
    if mode == "wrong_scope":
        return (
            *steps,
            Assistant(
                (
                    "No link for {ref}: that key has no occurrence on plate {scope.plate} at {scope.place}.",
                )
            ),
        )
    return (
        *steps,
        Call("link", ref="{ref}", entry="{match.entry}"),
        Assistant(("Reference {ref}: {result.status} to {match.entry}.",)),
    )


SIMULATIONS = {
    "reference": (direct_case, _reference),
    "slip": (direct_case, _slip),
    "exact": (direct_case, _exact),
    "inventory": (direct_case, _inventory),
    "link": (direct_case, _link),
}

SCHEMA = Schema(
    id="atlas_index_illustration_key_reuse_by_plate",
    offer_all_tools=True,
    tools=(
        Tool(
            "reference",
            ("read_atlas_reference", "reference_sources"),
            (
                "Read a citation's atlas, illustration key and margin slip ID.",
                "Find the key and slip recorded for a citation.",
            ),
            (REF,),
        ),
        Tool(
            "slip",
            ("read_margin_slip", "transcribe_plate_note"),
            (
                "Read a margin slip's plate, locality and reading confidence.",
                "Get the recorded scope and certainty from a margin card.",
            ),
            (SLIP,),
        ),
        Tool(
            "exact",
            ("match_scoped_key", "find_plate_occurrences"),
            (
                "Find all key occurrences at an exact plate and locality.",
                "Search a key within both printed plate and locality.",
            ),
            (ATLAS, KEY, PLATE, PLACE),
        ),
        Tool(
            "inventory",
            ("list_key_reuse", "all_key_occurrences"),
            (
                "List a key's occurrences across all plates and places.",
                "Read every indexed occurrence of a reused key in one atlas.",
            ),
            (ATLAS, KEY),
        ),
        Tool(
            "link",
            ("link_illustration_ref", "attach_index_occurrence"),
            (
                "Link one citation to a specific occurrence ID.",
                "Attach an exact register entry to the citation.",
            ),
            (REF, Parameter(("entry", "occurrence_id"))),
        ),
    ),
    tasks=(
        *(
            Task(mode, (_link_trace(mode),), partial(_cases, mode=mode))
            for mode in _MODES
        ),
        Task(
            "read_citation",
            (
                (
                    User(
                        (
                            "Which atlas, key and slip does citation {ref} record? Just pull its source record.",
                            "Give me the atlas ID, illustration key and margin card ID for {ref}.",
                            "Open reference {ref}. I only need the fields on the citation itself.",
                        )
                    ),
                    READ_REF,
                    Assistant(
                        (
                            "Atlas {source.atlas}, key {source.key}, margin slip {source.slip}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_margin",
            (
                (
                    User(
                        (
                            "Read the plate, place and certainty recorded on margin slip {slip}.",
                            "Transcribe {slip}'s scope and tell me if the reading is clear.",
                            "What plate and locality are penciled on slip {slip}, and how certain is the reading?",
                        )
                    ),
                    Call("slip", slip="{slip}"),
                    Assistant(
                        (
                            "Plate {result.plate}, {result.place}; reading: {result.reading}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_exact_scope",
            (
                (
                    User(
                        (
                            "List the {key} entries in atlas {atlas} for plate {plate}, locality {place}. No links.",
                            "In {atlas} find every {key} occurrence at {place} on plate {plate} only.",
                            "Check atlas {atlas}, key {key}, within plate {plate} and {place}; list the exact matches.",
                        )
                    ),
                    Call(
                        "exact",
                        atlas="{atlas}",
                        key="{key}",
                        plate="{plate}",
                        place="{place}",
                    ),
                    Assistant(("Exact matches: {result.matches}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_key_inventory",
            (
                (
                    User(
                        (
                            "List every use of {key} in atlas {atlas}, including other plates and places.",
                            "Where does illustration key {key} occur across the whole of atlas {atlas}? Don't filter by plate.",
                            "Pull the atlas-wide register for {atlas}, key {key}, without narrowing the locality.",
                        )
                    ),
                    Call("inventory", atlas="{atlas}", key="{key}"),
                    Assistant(("Register: {result.rows}.",)),
                ),
            ),
            _cases,
        ),
    ),
)
