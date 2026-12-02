"""Separate a plate inspection, an index hit, and the index's editorial scope."""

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

_SUBJECTS = {
    "structures": ("lime kiln", "chapel", "footbridge", "tollhouse", "windmill"),
    "landforms": ("sea stack", "river bend", "sand bar", "rock arch", "ravine"),
}
_RULES = {
    "both classes": ("structures", "landforms"),
    "structures only": ("structures",),
    "landforms only": ("landforms",),
    "no vignettes": (),
}
_MARKS = (
    "lower border vignette",
    "upper margin sketch",
    "inset at left",
    "corner cartouche",
    "side panel",
)
_NOTES = (
    "printed in one color",
    "hand-tinted border",
    "fold at the gutter",
    "text on reverse",
    "trimmed foot margin",
)


def _fixtures():
    rng = Random(78144)
    codes = iter(rng.sample(range(0x1000, 0xFFFF), 1800))
    policies = list(_RULES) * 225
    rng.shuffle(policies)
    for rule in policies:
        plate, edition = (f"{next(codes):04X}" for _ in range(2))
        category = rng.choice(tuple(_SUBJECTS))
        subject = rng.choice(_SUBJECTS[category])
        # Editorial policy is independent of what the copy examiner could observe.
        coverage = rng.choice(("complete", "partial", "no report"))
        mark = (
            rng.choice(_MARKS)
            if coverage != "no report" and rng.getrandbits(1)
            else "none"
        )
        listed = rng.random() < (
            0.62 if mark != "none" and category in _RULES[rule] else 0.18
        )
        yield (
            plate,
            (
                edition,
                category,
                subject,
                rule,
                listed,
                coverage,
                mark,
                rng.choice(_NOTES),
            ),
        )


_PLATES = dict(_fixtures())
_EDITIONS = {edition: rule for edition, _, _, rule, *_ in _PLATES.values()}


def _index(plate, subject):
    edition, _, indexed_subject, _, listed, *_ = _PLATES[plate]
    return {
        "edition": edition,
        "listing": "found" if listed and subject == indexed_subject else "not found",
    }


def _policy(edition, category):
    rule = _EDITIONS[edition]
    return {
        "rule": rule,
        "class": "included" if category in _RULES[rule] else "excluded",
    }


def _inspect(plate, subject):
    _, _, examined_subject, _, _, coverage, mark, _ = _PLATES[plate]
    if subject != examined_subject:
        return {"coverage": "no report", "mark": "none"}
    return {"coverage": coverage, "mark": mark}


def _copy_note(plate):
    return {"note": _PLATES[plate][-1]}


def _edition_index(edition):
    return {"classes": ", ".join(_RULES[_EDITIONS[edition]]) or "none"}


def _assessment(index, policy, inspection):
    listed = index["listing"] == "found"
    included = policy["class"] == "included"
    coverage, mark = inspection["coverage"], inspection["mark"]
    scope = (
        "The class is in scope." if included else "The class is outside policy scope."
    )
    if mark != "none":
        depiction = f"Depiction documented in the {mark}."
        if listed:
            index_note = (
                "The listing corroborates it."
                if included
                else "A listing exists despite that scope."
            )
        else:
            index_note = (
                "Eligible but unindexed."
                if included
                else "Unindexed under the exclusion."
            )
    elif coverage == "complete":
        depiction = "No depiction in the complete plate inspection."
        index_note = (
            "The existing listing conflicts with that inspection."
            if listed
            else "No listing found."
        )
    else:
        reason = (
            "inspection was partial"
            if coverage == "partial"
            else "there is no inspection report"
        )
        depiction = f"Depiction unknown: {reason}."
        index_note = (
            "There is an unverified listing."
            if listed
            else "No listing found; that does not establish absence."
        )
    return f"{depiction} {scope} {index_note}"


def _cases(rng, count):
    for plate in rng.sample(tuple(_PLATES), count):
        edition, category, subject, *_ = _PLATES[plate]
        yield {
            "plate": plate,
            "edition": edition,
            "category": category,
            "subject": subject,
            "assessment": _assessment(
                _index(plate, subject),
                _policy(edition, category),
                _inspect(plate, subject),
            ),
        }


PLATE = Parameter(("plate", "plate_id"))
EDITION = Parameter(("edition", "edition_id"))
SUBJECT = Parameter(("subject", "vignette_subject"))
CATEGORY = Parameter(("category", "subject_class"))
INDEX = Call("index", plate="{plate}", subject="{subject}", save_as="catalog")
INSPECT = Call("inspect", plate="{plate}", subject="{subject}", save_as="observed")

SIMULATIONS = {
    "index": (direct_case, _index),
    "policy": (direct_case, _policy),
    "inspect": (direct_case, _inspect),
    "note": (direct_case, _copy_note),
    "classes": (direct_case, _edition_index),
}

SCHEMA = Schema(
    id="atlas_index_illustration_absence_vs_unindexed",
    offer_all_tools=True,
    tools=(
        Tool(
            "index",
            ("search_plate_index", "lookup_vignette_listing"),
            (
                "Check for an exact subject listing and identify the plate's index edition.",
                "Find the edition and whether it lists a subject on this plate.",
            ),
            (PLATE, SUBJECT),
        ),
        Tool(
            "policy",
            ("read_index_class_rule", "vignette_scope_for_class"),
            (
                "Check if a subject class is covered by an edition's editorial rule.",
                "Read the index rule and its inclusion status for one class.",
            ),
            (EDITION, CATEGORY),
        ),
        Tool(
            "inspect",
            ("read_plate_examination", "lookup_visual_evidence"),
            (
                "Read visual evidence for a subject and how fully the plate was inspected.",
                "Get the examiner's subject finding and inspection coverage.",
            ),
            (PLATE, SUBJECT),
        ),
        Tool(
            "note",
            ("read_plate_copy_note", "get_print_condition_note"),
            (
                "Read the physical copy note, not its illustration inventory.",
                "Get the copy-level print or binding observation.",
            ),
            (PLATE,),
        ),
        Tool(
            "classes",
            ("list_vignette_classes", "read_edition_index_scope"),
            (
                "List all vignette classes covered by an edition's index.",
                "Show the classes in an edition's scope, without a subject search.",
            ),
            (EDITION,),
        ),
    ),
    tasks=(
        Task(
            "audit_depiction_and_index",
            (
                (
                    User(
                        (
                            "For plate {plate}, audit the {subject} vignette (class: {category}). Separate what inspection establishes from whether the index covers and lists it.",
                            "Is {subject} depicted on plate {plate}, and should the index cover it? It's in {category}. Check the listing, scope rule and inspection separately.",
                            "Compare index and inspection for {subject} on {plate} (class {category}). Distinguish a missing listing, a policy exclusion and an unproven depiction.",
                        )
                    ),
                    INDEX,
                    Call("policy", edition="{catalog.edition}", category="{category}"),
                    INSPECT,
                    Assistant(("{assessment}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "lookup_listing_only",
            (
                (
                    User(
                        (
                            "Is {subject} listed for plate {plate}? I only want the index lookup.",
                            "Check the catalog for a {subject} entry on {plate}; no inspection or policy check.",
                            "Run an exact listing search for {subject} on {plate} and include the edition ID.",
                        )
                    ),
                    INDEX,
                    Assistant(
                        (
                            "Edition {catalog.edition}: {subject} listing {catalog.listing}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "check_one_class_rule",
            (
                (
                    User(
                        (
                            "Does index edition {edition} cover the {category} class? Quote the scope rule.",
                            "Check {category} against {edition}'s editorial rule, not its actual listings.",
                            "For {edition}, I only need the index's yes/no scope decision for {category} and its rule.",
                        )
                    ),
                    Call("policy", edition="{edition}", category="{category}"),
                    Assistant(("Rule: {result.rule}; {category} is {result.class}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "lookup_visual_report",
            (
                (
                    User(
                        (
                            "Read the examiner's report on {subject} on plate {plate}; include inspection coverage.",
                            "What did the physical plate review find for {subject} on {plate}? Don't consult the index.",
                            "Pull just the visual evidence for {subject} on plate {plate}, including how much was examined.",
                        )
                    ),
                    INSPECT,
                    Assistant(
                        (
                            "Inspection coverage: {observed.coverage}. Recorded depiction location: {observed.mark}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_physical_copy_note",
            (
                (
                    User(
                        (
                            "What physical copy note was filed for plate {plate}?",
                            "Read the print or binding observation for {plate}, not the illustration report.",
                            "Pull the cataloger's copy note for plate {plate}; no subject search.",
                        )
                    ),
                    Call("note", plate="{plate}"),
                    Assistant(("Copy note: {result.note}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "list_covered_classes",
            (
                (
                    User(
                        (
                            "List all vignette classes covered by the index for edition {edition}.",
                            "What classes are in scope for {edition}'s atlas index? Don't search listings.",
                            "Show every subject class included by edition {edition}'s editorial policy.",
                        )
                    ),
                    Call("classes", edition="{edition}"),
                    Assistant(("Covered classes: {result.classes}.",)),
                ),
            ),
            _cases,
        ),
    ),
)
