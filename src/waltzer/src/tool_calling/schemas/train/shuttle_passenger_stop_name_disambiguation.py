"""Disambiguate stop labels in archived handouts without giving directions."""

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


_LANDMARKS = (
    "Clock",
    "Fountain",
    "Orchard",
    "Glasshouse",
    "Pavilion",
    "Arch",
    "Library",
    "Cloister",
    "Rotunda",
    "Bell Tower",
    "Sundial",
    "Greenhouse",
    "Bandstand",
    "Mosaic",
)
_EDITIONS = (
    "art fair",
    "book fair",
    "community day",
    "family day",
    "guest weekend",
    "member preview",
    "open day",
    "press day",
    "reunion",
    "school visit",
    "science fair",
    "spring festival",
    "student week",
    "volunteer day",
)
_LEGS = (
    "initial",
    "return",
    "connection",
    "closing",
    "inbound",
    "outbound",
    "arrival",
    "departure",
)
_QUALIFIERS = (
    "Annex",
    "Gallery",
    "Plaza",
    "Court",
    "Hall",
    "Entrance",
    "Terrace",
    "Atrium",
)
_OUTCOMES = (
    "match",
    "no_leg",
    "unlisted_leg",
    "duplicate_leg",
    "copy_missing",
    "copy_differs",
)


def _fixtures():
    rng = Random(78322)
    specs = list(product(_LANDMARKS, _EDITIONS, _OUTCOMES))
    rng.shuffle(specs)
    codes = iter(rng.sample(range(0x10000, 0x100000), len(specs) * 4))
    directories, archive = {}, {}
    for landmark, edition, outcome in specs:
        guide, entry, other, duplicate = (f"{next(codes):05x}" for _ in range(4))
        leg, second, absent = rng.sample(_LEGS, 3)
        qualifier, other_qualifier, different = rng.sample(_QUALIFIERS, 3)
        wording = f"{landmark} {qualifier}"
        index = [
            (leg, entry, wording),
            (second, other, f"{landmark} {other_qualifier}"),
        ]
        if outcome == "duplicate_leg":
            index.append((leg, duplicate, f"{landmark} {different}"))
        rng.shuffle(index)
        if outcome != "copy_missing":
            archive[entry] = {
                "leg": leg,
                "printed": f"{landmark} {different}"
                if outcome == "copy_differs"
                else wording,
            }
        archive[other] = {"leg": second, "printed": f"{landmark} {other_qualifier}"}
        directories[guide] = {
            "landmark": landmark,
            "edition": edition,
            "request_leg": "not specified"
            if outcome == "no_leg"
            else absent
            if outcome == "unlisted_leg"
            else leg,
            "leg": leg,
            "second": second,
            "entry": entry,
            "other": other,
            "wording": wording,
            "index": index,
            "outcome": outcome,
            "style": rng.choice(("card", "foldout", "leaflet")),
        }
    return directories, archive


_DIRECTORIES, _ARCHIVE = _fixtures()


def _index(guide, landmark):
    row = _DIRECTORIES[guide]
    return {
        "columns": "leg, entry, printed label",
        "matches": row["index"] if row["landmark"] == landmark else [],
    }


def _copy(entry):
    return _ARCHIVE.get(entry, {"printed": "no filed copy"})


def _cover(guide):
    row = _DIRECTORIES[guide]
    return {"edition": row["edition"], "format": row["style"]}


def _legend(guide):
    row = _DIRECTORIES[guide]
    return {"primary_leg": row["leg"], "companion_leg": row["second"]}


def _alias(guide, landmark):
    row = _DIRECTORIES[guide]
    entries = row["index"] if row["landmark"] == landmark else ()
    return {
        "count": len(entries),
        "legs": ", ".join(sorted({item[0] for item in entries})) or "none",
    }


def _cases(rng, count, outcome=None):
    pool = [
        (guide, row)
        for guide, row in _DIRECTORIES.items()
        if outcome is None or row["outcome"] == outcome
    ]
    for guide, row in rng.sample(pool, count):
        yield {
            "guide": guide,
            "edition": row["edition"],
            "landmark": row["landmark"],
            "leg": row["request_leg"],
            "entry": row["entry"],
            "other": row["other"],
            "wording": row["wording"],
            "candidates": f"{row['leg']} or {row['second']}",
        }


GUIDE = Parameter(("guide", "handout_ref"))
LANDMARK = Parameter(("landmark", "shared_label"))
ENTRY = Parameter(("entry", "label_ref"))
INDEX = Call("index", guide="{guide}", landmark="{landmark}", save_as="idx")
ARCHIVE = Call("copy", entry="{entry}", save_as="file")
MATCH = User(
    (
        "For {edition} guide {guide}, landmark '{landmark}', requested leg: {leg}. Give the exact label only if there's one matching entry and the filed print agrees; otherwise clarify.",
        "Which label was actually printed for '{landmark}' in {guide} ({edition})? My leg is {leg}. Require a unique leg match and the filed copy before confirming.",
        "Check the wording for {landmark} in {edition} handout {guide}. Leg supplied: {leg}. Confirm only if the leg has one entry and its archived print matches.",
    )
)


def _task(task_id, prompt, reply, *calls, outcome=None):
    return Task(
        task_id,
        ((prompt, *calls, Assistant((reply,))),),
        partial(_cases, outcome=outcome),
    )


SCHEMA = Schema(
    id="shuttle_passenger_stop_name_disambiguation",
    offer_all_tools=True,
    tools=(
        Tool(
            "index",
            ("find_landmark_entries", "search_handout_labels"),
            (
                "List indexed spellings and entry IDs by landmark and leg.",
                "Find all label entries sharing the named landmark.",
            ),
            (GUIDE, LANDMARK),
        ),
        Tool(
            "copy",
            ("read_printed_stop_label", "archive_label_copy"),
            (
                "Read the archived printed wording and leg for an entry.",
                "Look up a filed label copy by its exact entry ID.",
            ),
            (ENTRY,),
        ),
        Tool(
            "cover",
            ("read_handout_edition", "guide_cover_metadata"),
            (
                "Read edition and print format from the archived cover.",
                "Look up the cover's edition label and handout format.",
            ),
            (GUIDE,),
        ),
        Tool(
            "legend",
            ("read_leg_legend", "lookup_guide_leg_keys"),
            (
                "Read the two leg headings defined in a handout legend.",
                "Find the guide's primary and companion leg labels.",
            ),
            (GUIDE,),
        ),
        Tool(
            "alias",
            ("count_landmark_labels", "summarize_landmark_uses"),
            (
                "Count uses of a landmark alias and list their leg headings.",
                "Summarize alias occurrences without exposing exact printed labels.",
            ),
            (GUIDE, LANDMARK),
        ),
    ),
    tasks=(
        _task(
            "match",
            MATCH,
            "The {leg} leg is printed as '{file.printed}'. It matches the index.",
            INDEX,
            ARCHIVE,
            outcome="match",
        ),
        _task(
            "no_leg",
            MATCH,
            "That landmark appears on two legs. Which do you mean: {candidates}?",
            INDEX,
            outcome="no_leg",
        ),
        _task(
            "unlisted_leg",
            MATCH,
            "The index has no '{landmark}' label for the {leg} leg. Did you mean {candidates}?",
            INDEX,
            outcome="unlisted_leg",
        ),
        _task(
            "duplicate_leg",
            MATCH,
            "The index has two entries for '{landmark}' on the {leg} leg. Which printed label or entry ID did you mean?",
            INDEX,
            outcome="duplicate_leg",
        ),
        _task(
            "copy_missing",
            MATCH,
            "The index has one match for the {leg} leg, but no filed copy is available. Can you provide the printed label so I can compare?",
            INDEX,
            ARCHIVE,
            outcome="copy_missing",
        ),
        _task(
            "copy_differs",
            MATCH,
            "The {leg} index says '{wording}', but the filed copy says '{file.printed}'. Which edition should I check?",
            INDEX,
            ARCHIVE,
            outcome="copy_differs",
        ),
        _task(
            "alias_count",
            User(
                (
                    "How many labels use '{landmark}' in {edition} guide {guide}? Give the count and leg headings, not the spellings.",
                    "Summarize '{landmark}' occurrences in {guide}: count and listed legs only.",
                    "For {guide}, count entries under the shared landmark {landmark} and list the legs without choosing one.",
                )
            ),
            "There are {result.count} entries under that landmark. Legs: {result.legs}.",
            Call("alias", guide="{guide}", landmark="{landmark}"),
        ),
        _task(
            "legend",
            User(
                (
                    "Read the primary and companion leg headings from guide {guide}; no stop labels.",
                    "What leg headings does {edition} guide {guide} define in its legend?",
                    "Just give me the leg keys in {guide}'s legend, not the locations.",
                )
            ),
            "Legend: primary {result.primary_leg}; companion {result.companion_leg}.",
            Call("legend", guide="{guide}"),
        ),
        _task(
            "cover",
            User(
                (
                    "What's the format and edition on the cover of {guide}?",
                    "Read guide {guide}'s recorded edition label and print format. No entry lookup.",
                    "Identify archived handout {guide} by its cover edition and format only.",
                )
            ),
            "Cover: {result.edition} edition, {result.format}.",
            Call("cover", guide="{guide}"),
        ),
    ),
)

SIMULATIONS = {
    "index": (direct_case, _index),
    "copy": (direct_case, _copy),
    "cover": (direct_case, _cover),
    "legend": (direct_case, _legend),
    "alias": (direct_case, _alias),
}
