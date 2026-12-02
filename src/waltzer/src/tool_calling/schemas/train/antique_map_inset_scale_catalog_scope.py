"""Attribute historical scale statements to the specific depiction that bears them."""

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
    rng = Random(63327)
    ids = iter(rng.sample(range(1000, 10000), 1800))
    for _ in range(900):
        sheet, proof = f"M{next(ids)}", f"P{next(ids)}"
        main, inset = rng.sample(
            (
                "East Haven",
                "Ferry Point",
                "North Roads",
                "Little Marsh",
                "Sable Head",
                "West Basin",
            ),
            2,
        )
        bar, detail, other = [
            f"1:{n:,}" for n in rng.sample(range(10000, 125001, 2500), 3)
        ]
        if rng.randrange(3) == 0:
            bar, detail, other = (
                f"{n} miles to an inch" for n in rng.sample(range(1, 12), 3)
            )
        observed = rng.choice(
            (
                (bar, detail),
                (detail, bar),
                (bar, other),
                (bar, "unreadable"),
                ("unreadable", detail),
                (bar, "no printed scale"),
            )
        )
        yield (
            sheet,
            proof,
            {
                "main": main,
                "inset": inset,
                "bars": (bar, detail),
                "observed": observed,
                "percent": rng.choice((60, 75, 80, 100, 125, 150)),
                "source": rng.choice(
                    (
                        "dealer card",
                        "accession slip",
                        "exhibition handlist",
                        "catalog worksheet",
                    )
                ),
            },
        )


_SHEETS = {sheet: (proof, row) for sheet, proof, row in _fixtures()}
_PROOFS = {proof: row for proof, row in _SHEETS.values()}


def _claim(sheet):
    proof, row = _SHEETS[sheet]
    return dict(zip(("main_scale", "inset_scale"), row["bars"]), proof=proof)


def _read(proof):
    row = _PROOFS[proof]
    main, inset = row["observed"]
    return {
        "main": row["main"],
        "inset": row["inset"],
        "main_mark": main,
        "inset_mark": inset,
    }


def _repro(sheet):
    return {"percent": _SHEETS[sheet][1]["percent"]}


def _frames(sheet):
    _, row = _SHEETS[sheet]
    return {"main": row["main"], "inset": row["inset"]}


def _source(sheet):
    return {"source": _SHEETS[sheet][1]["source"]}


def _cases(rng, count):
    for sheet in rng.sample(tuple(_SHEETS), count):
        proof, row = _SHEETS[sheet]
        findings = []
        for scope, claim, seen in zip(("main", "inset"), row["bars"], row["observed"]):
            label = row[scope]
            if seen == "no printed scale":
                findings.append(
                    f"{label} ({scope}): no printed scale found; catalog claims {claim}."
                )
            elif seen == "unreadable":
                findings.append(
                    f"{label} ({scope}): {seen}; catalog {claim} unverified."
                )
            elif seen == claim:
                findings.append(
                    f"{label} ({scope}): printed {seen}, matching the catalog."
                )
            else:
                findings.append(
                    f"{label} ({scope}): printed {seen}; catalog instead says {claim}."
                )
        yield {"sheet": sheet, "proof": proof, "comparison": " ".join(findings)}


_SHEET = Parameter(("sheet", "map_ref"))
_PROOF = Parameter(("proof", "inspection_ref"))
SIMULATIONS = {
    "claim": (direct_case, _claim),
    "read": (direct_case, _read),
    "repro": (direct_case, _repro),
    "frames": (direct_case, _frames),
    "source": (direct_case, _source),
}

SCHEMA = Schema(
    id="antique_map_inset_scale_catalog_scope",
    offer_all_tools=True,
    tools=(
        Tool(
            "claim",
            ("catalog_scales", "filed_scale_claims"),
            (
                "Read filed main and inset scales and the inspection link.",
                "Get cataloged frame scales and their linked inspection.",
            ),
            (_SHEET,),
        ),
        Tool(
            "read",
            ("inspect_scale_marks", "printed_frame_scales"),
            (
                "Read scale marks and frame names from an inspection.",
                "Get the examiner's printed scale readings by depiction.",
            ),
            (_PROOF,),
        ),
        Tool(
            "repro",
            ("copy_resize", "facsimile_size_ratio"),
            (
                "Read the reproduction's size relative to the sheet.",
                "Get the derivative copy's resizing percentage.",
            ),
            (_SHEET,),
        ),
        Tool(
            "frames",
            ("depiction_index", "map_frame_names"),
            (
                "Name the main and inset depictions.",
                "List map frames by catalog scope.",
            ),
            (_SHEET,),
        ),
        Tool(
            "source",
            ("scale_citation", "scale_entry_source"),
            (
                "Find the cited source of the scale entry.",
                "Read the provenance of filed scales.",
            ),
            (_SHEET,),
        ),
    ),
    tasks=(
        Task(
            "audit_scopes",
            (
                (
                    User(
                        (
                            "For {sheet}, compare the filed scales with the linked print inspection. Attribute each to the right frame; no edits.",
                            "Do {sheet}'s catalog scale entries agree with the examined print? Report main and inset separately.",
                            "Cross-check each scale claim on {sheet} against the linked evidence, not the resized copy.",
                        )
                    ),
                    Call("claim", sheet="{sheet}", save_as="filed"),
                    Call("read", proof="{filed.proof}"),
                    Assistant(
                        (
                            "{comparison} These are historical markings, not navigation scales.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "transcribe_markings",
            (
                (
                    User(
                        (
                            "From inspection {proof}, give both printed scale readings as seen, without supplying illegible numbers.",
                            "Which scales could the examiner read on each frame in {proof}? Ignore the catalog's figures.",
                            "I need the observed scale marks by depiction from {proof}, with unreadable marks left unresolved.",
                        )
                    ),
                    Call("read", proof="{proof}"),
                    Assistant(
                        (
                            "Main ({result.main}): {result.main_mark}. Inset ({result.inset}): {result.inset_mark}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "copy_percentage",
            (
                (
                    User(
                        (
                            "How large is {sheet}'s reproduction relative to the original sheet? I don't need the printed scales.",
                            "Look up {sheet}'s copy resizing percentage, not its cartographic ratio.",
                            "What percentage of original size did they use for the facsimile of {sheet}?",
                        )
                    ),
                    Call("repro", sheet="{sheet}"),
                    Assistant(
                        (
                            "The reproduction is {result.percent}% of the original sheet size. This does not replace the printed frame statements.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "caption_copy",
            (
                (
                    User(
                        (
                            "Draft a caption for {sheet}'s facsimile with its resize and the inspected scale marks under each frame name.",
                            "For a caption on the copy of {sheet}, start with its relative size, then give the original printed scales from the linked inspection.",
                            "What size is the copy of {sheet}, and what scale text actually appears in each frame? I need both for a historical display.",
                        )
                    ),
                    Call("repro", sheet="{sheet}", save_as="resize"),
                    Call("claim", sheet="{sheet}", save_as="filed"),
                    Call("read", proof="{filed.proof}"),
                    Assistant(
                        (
                            "Facsimile at {resize.percent}% of original size. Printed scales: main ({result.main}), {result.main_mark}; "
                            "inset ({result.inset}), {result.inset_mark}. Historical markings, not for navigation.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "unscoped_edit",
            (
                (
                    User(
                        (
                            "Enter a single printed scale for {sheet}; I'm not sure which frame this note was meant for.",
                            "Can you fill the printed scale for {sheet}? My request doesn't specify a depiction.",
                            "File the map scale on {sheet}. I don't have the frame assignment from the worksheet yet.",
                        )
                    ),
                    Call("frames", sheet="{sheet}"),
                    Assistant(
                        (
                            "I haven't changed the record. {result.main} is the main depiction and {result.inset} is the inset. Which frame and documented scale should the entry use?",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "find_citation",
            (
                (
                    User(
                        (
                            "What source is cited for {sheet}'s existing scale entries? Just give the citation.",
                            "Trace the filed scales on {sheet} to the recorded source, without verifying the numbers.",
                            "Which document was used to populate {sheet}'s scale fields?",
                        )
                    ),
                    Call("source", sheet="{sheet}"),
                    Assistant(("The scale entries cite the {result.source}.",)),
                ),
            ),
            _cases,
        ),
    ),
)
