"""Keep a fictional clock's literal mark separate from a sourced expansion."""

from functools import partial
import random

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


_EXPANSIONS = {
    "L. & Br.": "Lark and Brindle",
    "L & Br": "Lark and Brindle",
    "Mº R.": "Morrow Roundworks",
    "M° R.": "Morrow Roundworks",
    "N•F": "Nettle and Fern",
    "N.F": "Nettle and Fern",
    "T/Wks": "Thistle Works",
    "T Wks": "Thistle Works",
}


def _glossary():
    rng = random.Random(1849)
    revisions = tuple(f"R{ref}" for ref in rng.sample(range(100, 999), 160))
    refs = iter(rng.sample(range(1000, 9999), len(revisions) * len(_EXPANSIONS)))
    entries = {}
    for revision in revisions:
        for mark, expansion in _EXPANSIONS.items():
            if rng.randrange(3) != 0:
                entries[revision, mark] = (expansion, f"G{next(refs)}")
    return revisions, entries


_REVISIONS, _GLOSSARY = _glossary()


def _records():
    rng = random.Random(3821)
    refs = rng.sample(range(10000, 99999), 2400)
    marks = tuple(_EXPANSIONS)
    for ref in refs:
        index = rng.randrange(len(marks))
        photo = marks[index ^ 1] if rng.randrange(7) == 0 else marks[index]
        bench = marks[index ^ 1] if rng.randrange(4) == 0 else marks[index]
        literal = marks[index ^ 1] if rng.randrange(3) == 0 else marks[index]
        yield f"TC{ref}", (photo, bench, literal, rng.choice(_REVISIONS))


_DIALS = dict(_records())


def _photo(clock):
    photo, _, _, revision = _DIALS[clock]
    return {"mark": photo, "revision": revision}


def _bench(clock):
    return {"mark": _DIALS[clock][1]}


def _gloss(revision, mark):
    expansion, source = _GLOSSARY.get((revision, mark), ("unlisted", "none"))
    return {"expansion": expansion, "source": source}


def _catalog(clock):
    return {"literal": _DIALS[clock][2]}


def _record(clock, mark, source):
    photo, bench, literal, revision = _DIALS[clock]
    gloss = _gloss(revision, mark)
    if photo != mark or bench != mark or source == "none" or source != gloss["source"]:
        return "Not filed: mark or citation unverified."
    return (
        f"Expansion filed: {gloss['expansion']} ({source}). Literal left as {literal}."
    )


def _cases(rng, count, *, route=None):
    pool = []
    for clock, (photo, bench, _, revision) in _DIALS.items():
        branch = (
            "disagree"
            if photo != bench
            else "file"
            if (revision, photo) in _GLOSSARY
            else "uncited"
        )
        if route is None or route == branch:
            pool.append({"clock": clock, "mark": photo, "revision": revision})
    return rng.sample(pool, count)


CLOCK = Parameter(("clock", "accession"))
MARK = Parameter(("mark", "exact_text"))
REVISION = Parameter(("revision", "glossary_edition"))
SOURCE = Parameter(("source", "citation"))
PHOTO = Call("photo", clock="{clock}", save_as="photo")
BENCH = Call("bench", clock="{clock}", save_as="bench")
REVIEW = User(
    (
        "For {clock}, file a separate maker expansion only if photo and bench agree exactly and the glossary revision on the photo slip cites the mark. Keep the literal field.",
        "Add a sourced expansion for {clock} if photo and bench match character for character and the photo slip's glossary edition covers the text. Don't change the literal.",
        "Check {clock}'s photo and bench readings. If they match and the photo slip's glossary revision cites that exact text, file the expansion separately. Preserve the literal.",
    )
)


def _review(route):
    reads = (REVIEW, PHOTO, BENCH)
    if route == "disagree":
        return (
            *reads,
            Assistant(
                (
                    "Photo ‘{photo.mark}’ and bench ‘{bench.mark}’ disagree. No expansion filed.",
                )
            ),
        )
    reads = (
        *reads,
        Call(
            "gloss", revision="{photo.revision}", mark="{photo.mark}", save_as="gloss"
        ),
    )
    if route == "uncited":
        return (
            *reads,
            Assistant(
                (
                    "Both read ‘{photo.mark}’, but revision {photo.revision} has no exact citation. Nothing filed.",
                )
            ),
        )
    return (
        *reads,
        Call("record", clock="{clock}", mark="{photo.mark}", source="{gloss.source}"),
        Assistant(("{result}",)),
    )


SIMULATIONS = {
    "photo": (direct_case, _photo),
    "bench": (direct_case, _bench),
    "gloss": (direct_case, _gloss),
    "catalog": (direct_case, _catalog),
    "record": (direct_case, _record),
}

SCHEMA = Schema(
    id="toy_clock_accession_inscription_transcription_layers",
    offer_all_tools=True,
    tools=(
        Tool(
            "photo",
            ("read_dial_photo", "photo_mark"),
            (
                "Read exact photo text and the slip's glossary revision.",
                "Get the photo transcription and referenced glossary edition.",
            ),
            (CLOCK,),
        ),
        Tool(
            "bench",
            ("read_bench_mark", "bench_transcription"),
            (
                "Read an independent bench transcription.",
                "Get the mark logged at physical inspection.",
            ),
            (CLOCK,),
        ),
        Tool(
            "gloss",
            ("lookup_mark_gloss", "maker_glossary"),
            (
                "Find a citation for exact mark text in one glossary revision.",
                "Look up an exact inscription in the named maker glossary edition.",
            ),
            (REVISION, MARK),
        ),
        Tool(
            "catalog",
            ("read_literal_field", "catalog_literal"),
            (
                "Read the stored literal field, not the dial.",
                "Show the accession's existing literal transcription.",
            ),
            (CLOCK,),
        ),
        Tool(
            "record",
            ("file_maker_expansion", "set_sourced_gloss"),
            (
                "File a cited expansion separately from literal text.",
                "Save the sourced gloss without editing the literal field.",
            ),
            (CLOCK, MARK, SOURCE),
        ),
    ),
    tasks=(
        *(
            Task(route, (_review(route),), partial(_cases, route=route))
            for route in ("file", "uncited", "disagree")
        ),
        Task(
            "read_photo",
            (
                (
                    User(
                        (
                            "For {clock}, transcribe the dial photo as seen, punctuation and all.",
                            "What's the exact text read from the photo of {clock}? Don't expand it.",
                            "Read only the photographic dial transcription for {clock}.",
                        )
                    ),
                    PHOTO,
                    Assistant(("The photo reads ‘{photo.mark}’.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_bench",
            (
                (
                    User(
                        (
                            "What did the physical inspection log for {clock}'s dial?",
                            "Find the bench transcription of {clock}, not the photo reading.",
                            "Give me only the exact mark noted at the bench for {clock}.",
                        )
                    ),
                    BENCH,
                    Assistant(("The bench reading is ‘{bench.mark}’.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "lookup_gloss",
            (
                (
                    User(
                        (
                            "What does glossary revision {revision} say about the exact mark ‘{mark}’? Include its citation if any.",
                            "Look up ‘{mark}’ verbatim in maker glossary edition {revision}. Don't file anything.",
                            "Does revision {revision} give a sourced expansion for the exact text ‘{mark}’?",
                        )
                    ),
                    Call("gloss", revision="{revision}", mark="{mark}"),
                    Assistant(
                        ("Glossary: {result.expansion}; citation: {result.source}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_literal",
            (
                (
                    User(
                        (
                            "Show me the literal field already in the catalog for {clock}.",
                            "What exact transcription is currently stored under {clock}? Don't inspect the dial.",
                            "Read {clock}'s catalog literal, not a maker expansion or fresh reading.",
                        )
                    ),
                    Call("catalog", clock="{clock}"),
                    Assistant(("The stored literal is ‘{result.literal}’.",)),
                ),
            ),
            _cases,
        ),
    ),
)
