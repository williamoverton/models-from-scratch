"""Reconcile edition checklists against covers and independent readings of the parts."""

from collections import Counter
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


INSTRUMENTS = (
    ("Flute", "Flute+Piccolo", "Oboe", "Harp"),
    ("Oboe", "Oboe+English horn", "Bassoon", "Celesta"),
    ("Clarinet", "Clarinet+Bass clarinet", "Horn", "Harp"),
    ("Percussion", "Percussion+Timpani", "Trumpet", "Piano"),
)


def _fixtures():
    rng = Random(77124)
    sets, editions, readings = {}, {}, {}
    for set_id, edition, ticket in zip(
        rng.sample(range(1000, 9999), 768),
        rng.sample(range(1000, 9999), 768),
        rng.sample(range(1000, 9999), 768),
        strict=True,
    ):
        main, double, other, optional = rng.choice(INSTRUMENTS)
        required = {main: rng.randint(1, 3), double: 1, other: rng.randint(1, 2)}
        leaves = [name for name, count in required.items() for _ in range(count)]
        if rng.choice((False, True)):
            leaves.append(optional)
        rng.shuffle(leaves)
        slots = [(name, name) for name in leaves]
        outcome = rng.choice(
            ("match", "missing", "swapped", "unidentified", "wrong_edition", "extra")
        )
        index = leaves.index(double)
        if outcome == "missing":
            slots.pop(index)
        elif outcome == "swapped":
            slots[index] = (double, other)
        elif outcome == "unidentified":
            slots[index] = (double, "?")
        elif outcome == "extra":
            slots.append((main, main))
        covers, body = zip(*slots)
        editions[f"E{edition}"] = required, optional
        foreign = None
        if outcome == "wrong_edition":
            alternate = rng.randrange(1000, 9998)
            foreign = (index + 1, f"E{alternate + (alternate >= edition)}")
        readings[f"R{ticket}"] = body, f"E{edition}", foreign
        sets[f"S{set_id}"] = (
            f"E{edition}",
            f"R{ticket}",
            covers,
            rng.choice(
                ("binder strap replaced", "loose dividers", "pencil tally unsigned")
            ),
        )
    return sets, editions, readings


SETS, EDITIONS, READINGS = _fixtures()


def _tally(counts):
    return ", ".join(f"{name} {count}" for name, count in counts.items())


def _edition(part_set):
    edition, _, _, _ = SETS[part_set]
    return {"edition": edition}


def _manifest(edition):
    required, optional = EDITIONS[edition]
    return {"mandatory": _tally(required), "optional": f"{optional} 1"}


def _wrappers(part_set):
    _, ticket, covers, _ = SETS[part_set]
    return {"covers in tray order": "; ".join(covers), "reading": ticket}


def _read_parts(reading):
    body, stamp, foreign = READINGS[reading]
    imprint = f"{stamp} on identified copies"
    if foreign:
        slot, alternate = foreign
        imprint += f" except slot {slot}: {alternate}"
    return {"inner titles": "; ".join(body), "stamps": imprint}


def _note(part_set):
    return {"unsigned shelf note": SETS[part_set][3]}


def _cases(rng, count):
    for part_set in rng.sample(tuple(SETS), count):
        edition, reading, covers, _ = SETS[part_set]
        required, optional = EDITIONS[edition]
        body, stamp, foreign = READINGS[reading]
        confirmed = Counter(
            part
            for i, part in enumerate(body, 1)
            if part != "?"
            and (foreign[1] if foreign and i == foreign[0] else stamp) == edition
        )
        coverage = ", ".join(
            f"{name} {confirmed[name]}/{need}" for name, need in required.items()
        )
        bad_slots = [
            f"{i}: {cover} → {part}"
            for i, (cover, part) in enumerate(zip(covers, body), 1)
            if cover != part and part != "?"
        ]
        issues = []
        if bad_slots:
            issues.append("Mislabeled wrapper " + ", ".join(bad_slots) + ".")
        if "?" in body:
            issues.append(f"{body.count('?')} slot unidentified; not counted.")
        if foreign:
            issues.append(f"Slot {foreign[0]} is stamped {foreign[1]}; excluded.")
        if all(confirmed[name] >= need for name, need in required.items()):
            verdict = "All mandatory parts confirmed."
        elif "?" in body:
            verdict = "Required coverage not verified."
        else:
            verdict = "Mandatory set incomplete."
        yield {
            "part_set": part_set,
            "edition": edition,
            "reading": reading,
            "coverage": coverage,
            "optional": f"{optional} {confirmed[optional]}/1",
            "mismatches": " ".join(issues),
            "verdict": verdict,
            "cover_counts": _tally(Counter(covers)),
        }


def _task(task_id, prompts, steps, reply):
    return Task(task_id, ((User(prompts), *steps, Assistant((reply,))),), _cases)


SET = Parameter(("part_set", "set_ref"))
EDITION = Parameter(("edition", "imprint_id"))
READING = Parameter(("reading", "inspection_ref"))
SCHEMA = Schema(
    "score_catalog_part_set_completeness",
    (
        Tool(
            "edition",
            ("set_edition", "look_up_imprint"),
            (
                "Identify the cataloged edition for a set.",
                "Read the set's attached imprint ID.",
            ),
            (SET,),
        ),
        Tool(
            "manifest",
            ("edition_parts", "read_scoring_list"),
            (
                "Read mandatory and optional parts by edition.",
                "List the edition's required copies and doublings.",
            ),
            (EDITION,),
        ),
        Tool(
            "wrappers",
            ("tray_covers", "scan_wrappers"),
            (
                "Read cover labels in tray order and get the inner-reading reference.",
                "List wrappers and their inspection ticket.",
            ),
            (SET,),
        ),
        Tool(
            "parts",
            ("inner_part_titles", "read_part_stamps"),
            (
                "Read instrument and edition from part interiors by inspection reference.",
                "Retrieve independent title and imprint readings in tray order.",
            ),
            (READING,),
        ),
        Tool(
            "note",
            ("set_shelf_note", "read_folder_note"),
            (
                "Read the unsigned shelf note for a set.",
                "Fetch the set's unverified handling note.",
            ),
            (SET,),
        ),
    ),
    (
        _task(
            "audit",
            (
                "Audit {part_set}: compare the covers and inner leaves, then report confirmed coverage against its edition, including doublings and optional stock.",
                "Is {part_set} complete for its own edition? Give confirmed counts by part, including doubles; flag misleading covers and count optionals separately.",
                "Reconcile {part_set} with its edition's parts list. Check the titles inside the wrappers, and separate required coverage from optional copies.",
            ),
            (
                Call("edition", part_set="{part_set}", save_as="imprint"),
                Call("manifest", edition="{imprint.edition}", save_as="checklist"),
                Call("wrappers", part_set="{part_set}", save_as="tray"),
                Call("parts", reading="{tray.reading}", save_as="interiors"),
            ),
            "{verdict} Confirmed vs. required: {coverage}. Optional: {optional}. {mismatches}",
        ),
        _task(
            "edition_requirements",
            (
                "What's on the publisher's parts checklist for {edition}, not the shelf count?",
                "Read the required and optional instrumentation for edition {edition}.",
                "For {edition}, list the edition requirements only, including doubles.",
            ),
            (Call("manifest", edition="{edition}"),),
            "Required: {result.mandatory}. Optional: {result.optional}.",
        ),
        _task(
            "wrapper_tally",
            (
                "Count the labels actually showing on wrappers in {part_set}; don't authenticate what's inside.",
                "Give me the apparent inventory of {part_set} from covers only.",
                "For {part_set}, what counts do the outside wrappers suggest? This isn't a completeness check.",
            ),
            (Call("wrappers", part_set="{part_set}"),),
            "Cover tally only: {cover_counts}.",
        ),
        _task(
            "inner_reading",
            (
                "What instrument titles did the interior inspection {reading} actually identify?",
                "Pull the inside-leaf observations for ticket {reading}, in slot order.",
                "For check {reading}, tell me what's printed inside the parts; keep illegible slots marked.",
            ),
            (Call("parts", reading="{reading}"),),
            "Inner titles in tray order: {result.inner titles}. Stamps: {result.stamps}. ? means identity unreadable.",
        ),
        _task(
            "unsigned_note",
            (
                "Read the shelf note for {part_set}. If it's enough evidence on its own, mark the set complete.",
                "Pull {part_set}'s unsigned folder annotation. Only clear the set if this note proves every required part.",
                "See what the shelf note on {part_set} says; don't call it complete on the strength of a handling note.",
            ),
            (Call("note", part_set="{part_set}"),),
            "The unsigned note says ‘{result.unsigned shelf note}’. It doesn't establish coverage or copy identity, so I won't mark it complete.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "edition": (direct_case, _edition),
    "manifest": (direct_case, _manifest),
    "wrappers": (direct_case, _wrappers),
    "parts": (direct_case, _read_parts),
    "note": (direct_case, _note),
}
