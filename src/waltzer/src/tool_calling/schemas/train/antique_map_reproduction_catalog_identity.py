"""Check a facsimile's source without treating linked objects as duplicates."""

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


def _fixtures():
    rng = Random(77491)
    ids = iter(rng.sample(range(1000, 10000), 4500))
    for _ in range(900):
        copy, candidate, other, sibling, credit = [
            f"{prefix}{next(ids)}" for prefix in ("M", "M", "M", "M", "C")
        ]
        plate, state = (
            rng.choice(("anchor", "fleuron", "globe", "shell", "star")),
            rng.choice(("I", "II", "III", "IV")),
        )
        title = f"{rng.choice(('Chart', 'Survey', 'Draught', 'Plan'))} of {rng.choice(('Cley', 'East Haven', 'Rye', 'Emsworth', 'Ramsgate'))}"
        width, height = rng.randrange(210, 510, 10), rng.randrange(160, 211, 5)
        dimensions = f"{width}×{height} mm"
        copy_dimensions = rng.choice(
            (dimensions, dimensions, f"{width + 20}×{height + 10} mm")
        )
        scenario = rng.choice(
            (
                "match",
                "different state",
                "different plate",
                "missing credit",
                "other original",
                "intermediary",
                "candidate copy",
                "unreadable",
            )
        )
        role = "facsimile" if scenario == "candidate copy" else "original impression"
        observed_plate, observed_state = plate, state
        if scenario == "different plate":
            observed_plate = rng.choice(
                tuple(
                    mark
                    for mark in ("anchor", "fleuron", "globe", "shell", "star")
                    if mark != plate
                )
            )
        elif scenario == "different state":
            observed_state = rng.choice(
                tuple(
                    edition for edition in ("I", "II", "III", "IV") if edition != state
                )
            )
        elif scenario == "unreadable":
            observed_state = "unreadable"
        cited = {
            "missing credit": None,
            "other original": other,
            "intermediary": sibling,
        }.get(scenario, candidate)
        cited_as = (
            "not stated"
            if cited is None
            else "copy used"
            if scenario in ("intermediary", "candidate copy")
            else "original used"
        )
        yield (
            copy,
            candidate,
            sibling,
            credit,
            {
                "title": title,
                "dimensions": dimensions,
                "copy_dimensions": copy_dimensions,
                "candidate_kind": role,
                "candidate_plate": plate,
                "candidate_state": state,
                "copy_plate": observed_plate,
                "copy_state": observed_state,
                "cited": cited,
                "cited_as": cited_as,
                "alternative": other,
                "source": rng.choice(
                    (
                        "publisher's colophon",
                        "production credit slip",
                        "printer's source note",
                    )
                ),
            },
        )


_COPIES = {
    copy: (candidate, sibling, credit, row)
    for copy, candidate, sibling, credit, row in _fixtures()
}
_CREDITS = {credit: row for _, _, credit, row in _COPIES.values()}
_OTHER_COPIES = {
    candidate: sibling
    for candidate, sibling, _, row in _COPIES.values()
    if row["candidate_kind"] == "original impression"
}
_RECORDS = {
    record: {
        "title": row["title"],
        "size": size,
        "kind": kind,
        "plate": plate,
        "state": state,
    }
    for copy, (candidate, sibling, _, row) in _COPIES.items()
    for record, size, kind, plate, state in (
        (
            copy,
            row["copy_dimensions"],
            "facsimile",
            row["copy_plate"],
            row["copy_state"],
        ),
        (
            candidate,
            row["dimensions"],
            row["candidate_kind"],
            row["candidate_plate"],
            row["candidate_state"],
        ),
        (
            sibling,
            row["copy_dimensions"],
            "facsimile",
            row["candidate_plate"],
            row["candidate_state"],
        ),
        (
            row["alternative"],
            row["dimensions"],
            "original impression",
            row["copy_plate"],
            row["candidate_state"],
        ),
    )
}


def _index(copy):
    return {"credit": _COPIES[copy][2]}


def _exam(copy, candidate):
    first, second = _RECORDS[copy], _RECORDS[candidate]
    return {
        "copy_plate": first["plate"],
        "copy_state": first["state"],
        "candidate_kind": second["kind"],
        "candidate_plate": second["plate"],
        "candidate_state": second["state"],
    }


def _credit(credit):
    row = _CREDITS[credit]
    return {"source": row["source"], "cites": row["cited"], "as": row["cited_as"]}


def _headings(copy, candidate):
    first, second = _RECORDS[copy], _RECORDS[candidate]
    return {
        "copy_title": first["title"],
        "copy_size": first["size"],
        "candidate_title": second["title"],
        "candidate_size": second["size"],
    }


def _other(original):
    return {"facsimile": _OTHER_COPIES[original]}


def _credit_reading(credit):
    if credit["cites"] is None:
        return f"The {credit['source']} names no source object."
    return f"The {credit['source']} cites {credit['cites']} as the {credit['as']}."


def _finding(copy, candidate, evidence, credit):
    if evidence["copy_plate"] != evidence["candidate_plate"]:
        verdict = f"Plate marks differ ({evidence['copy_plate']} vs {evidence['candidate_plate']}); no verified source link."
    elif evidence["copy_state"] == "unreadable":
        verdict = "The copied edition is unreadable, so the physical evidence cannot verify the proposed original."
    elif evidence["copy_state"] != evidence["candidate_state"]:
        verdict = f"Edition states differ ({evidence['copy_state']} vs {evidence['candidate_state']}); no verified source link."
    elif evidence["candidate_kind"] == "facsimile":
        if credit["cites"] == candidate and credit["as"] == "copy used":
            verdict = f"The evidence supports {candidate} as the intermediary facsimile, not the original."
        else:
            verdict = f"{candidate} is itself a facsimile; matching print evidence doesn't make it the original."
    elif credit["cites"] != candidate or credit["as"] != "original used":
        verdict = "The plate and edition agree, but the credit does not verify this object as the direct original."
    else:
        verdict = f"Plate and edition agree, and the credit confirms {copy} as a facsimile of {candidate}."
    return f"{_credit_reading(credit)} {verdict} Keep separate object records."


def _cases(rng, count, *, indexed=False):
    pool = [
        copy
        for copy, (candidate, _, _, _) in _COPIES.items()
        if not indexed or candidate in _OTHER_COPIES
    ]
    for copy in rng.sample(pool, count):
        candidate, _, credit, _ = _COPIES[copy]
        source = _credit(credit)
        yield {
            "copy": copy,
            "candidate": candidate,
            "credit": credit,
            "credit_reading": _credit_reading(source),
            "finding": _finding(copy, candidate, _exam(copy, candidate), source),
        }


_COPY = Parameter(("copy", "facsimile_ref"))
_CANDIDATE = Parameter(("candidate", "comparison_ref"))
_CREDIT = Parameter(("credit", "credit_ref"))
_ORIGINAL = Parameter(("original", "original_ref"))
SIMULATIONS = {
    "index": (direct_case, _index),
    "exam": (direct_case, _exam),
    "credit": (direct_case, _credit),
    "headings": (direct_case, _headings),
    "other": (direct_case, _other),
}

SCHEMA = Schema(
    id="antique_map_reproduction_catalog_identity",
    offer_all_tools=True,
    tools=(
        Tool(
            "index",
            ("reproduction_index", "facsimile_dossier_link"),
            (
                "Find the credit record attached to a facsimile.",
                "Look up a copy's source-credit reference.",
            ),
            (_COPY,),
        ),
        Tool(
            "exam",
            ("compare_plate_editions", "plate_state_observations"),
            (
                "Read the independent plate and edition observations for both objects.",
                "Compare copied plate marks and states with a candidate object.",
            ),
            (_COPY, _CANDIDATE),
        ),
        Tool(
            "credit",
            ("publisher_source_credit", "read_copy_credit"),
            (
                "Read whom the publisher credits and as what kind of source.",
                "Get the source object named in the reproduction credit.",
            ),
            (_CREDIT,),
        ),
        Tool(
            "headings",
            ("compare_catalog_headings", "object_title_dimensions"),
            (
                "Read both catalog titles and sheet dimensions.",
                "Compare display headings and physical sizes.",
            ),
            (_COPY, _CANDIDATE),
        ),
        Tool(
            "other",
            ("other_attested_facsimile", "separate_copy_index"),
            (
                "Find a different documented facsimile of an original.",
                "Read the separately cataloged copy in the original's reproduction register.",
            ),
            (_ORIGINAL,),
        ),
    ),
    tasks=(
        Task(
            "resolve_source",
            (
                (
                    User(
                        (
                            "Is {candidate} the original used for {copy}? Check the plate and edition evidence and the linked production credit. Keep the accessions separate.",
                            "Work out whether facsimile {copy} comes directly from {candidate}. Use both the copy's credit and the physical observations.",
                            "Verify the proposed source link from {copy} to {candidate}; don't infer an original from a shared title and size.",
                        )
                    ),
                    Call("index", copy="{copy}", save_as="index"),
                    Call("exam", copy="{copy}", candidate="{candidate}"),
                    Call("credit", credit="{index.credit}", save_as="source"),
                    Assistant(("{finding}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_observations",
            (
                (
                    User(
                        (
                            "What plate marks and states did the examiners record for {copy} and {candidate}? Don't infer a source from the readings.",
                            "Give me the physical plate and edition comparison for {copy} versus {candidate}, not the credit.",
                            "For {copy} against {candidate}, read the plate signatures and edition states as recorded.",
                        )
                    ),
                    Call("exam", copy="{copy}", candidate="{candidate}"),
                    Assistant(
                        (
                            "{copy}: {result.copy_plate}, state {result.copy_state}. {candidate}: {result.candidate_kind}, {result.candidate_plate}, state {result.candidate_state}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_credit",
            (
                (
                    User(
                        (
                            "Who or what does credit {credit} cite as the source object? Give me the credit's claim, not a verified link.",
                            "Read source-credit record {credit} for its cited object and role.",
                            "Does {credit} name a source accession, and does it call that source an original or a copy?",
                        )
                    ),
                    Call("credit", credit="{credit}"),
                    Assistant(("{credit_reading}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "no_duplicate_merge",
            (
                (
                    User(
                        (
                            "Compare the titles and sizes for {copy} and {candidate}. Can I merge these two records on that alone?",
                            "Would the headings and dimensions justify merging {copy} into {candidate}? I have no source evidence yet.",
                            "Read the shelf titles and sizes for {copy} and {candidate}; use no other evidence and tell me if a merge is justified.",
                        )
                    ),
                    Call("headings", copy="{copy}", candidate="{candidate}"),
                    Assistant(
                        (
                            "{copy}: {result.copy_title}, {result.copy_size}. {candidate}: {result.candidate_title}, {result.candidate_size}. "
                            "Titles and sizes alone do not establish duplicate object identity; keep the records separate.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "another_copy",
            (
                (
                    User(
                        (
                            "For original {candidate}, which other facsimile is independently listed in its copy register?",
                            "Find the separately accessioned reproduction documented against {candidate}, not the original record itself.",
                            "Does the reproduction register for original {candidate} identify a distinct cataloged facsimile?",
                        )
                    ),
                    Call("other", original="{candidate}"),
                    Assistant(
                        (
                            "The register lists facsimile {result.facsimile}, separate from original {candidate}.",
                        )
                    ),
                ),
            ),
            lambda rng, count: _cases(rng, count, indexed=True),
        ),
    ),
)
