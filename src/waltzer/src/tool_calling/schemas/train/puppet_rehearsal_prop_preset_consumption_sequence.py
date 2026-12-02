"""Count paper-prop cue occurrences, distinct IDs, reuse notes and spares separately."""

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
    rng = Random(58139)
    refs = iter(rng.sample(range(1000, 10000), 6600))
    sheets, reuse_notes, spares, tallies, uses = {}, {}, {}, {}, {}
    for _ in range(800):
        sheet, note, tally, a, b, c, reserve = (str(next(refs)) for _ in range(7))
        prop = rng.choice(
            ("paper moon", "paper fan", "paper fern", "paper flag", "paper sail")
        )
        sequence = [a, b, rng.choice((a, b, c, "?"))]
        if rng.choice((True, False)):
            sequence.append(rng.choice((a, b)))
        rng.shuffle(sequence)
        sheets[sheet] = (prop, tuple(sequence), note, tally)
        spares[sheet] = {"ids": reserve if c in sequence else f"{c}, {reserve}"}
        documented = [
            f"{sequence.index(ref) + 1} to {i}"
            for i, ref in enumerate(sequence, 1)
            if sequence.index(ref) < i - 1 and ref != "?" and rng.choice((True, False))
        ]
        reuse_notes[note] = {"reuse": ", ".join(documented) or "none logged"}
        tallies[tally] = {"desk_count": rng.choice((1, 2, 2, 3, "not entered"))}
        for ref in (a, b, c, reserve):
            cues = [str(i) for i, used in enumerate(sequence, 1) if used == ref]
            uses[ref] = {"cues": ", ".join(cues) or "none", "sheet": sheet}
    return sheets, reuse_notes, spares, tallies, uses


_SHEETS, _REUSE, _SPARES, _TALLIES, _USES = _fixtures()


def _cues(sheet):
    prop, seq, note, tally = _SHEETS[sheet]
    return {
        "prop": prop,
        "ordered_ids": ", ".join(seq),
        "reuse_ref": note,
        "tally_ref": tally,
    }


def _reuse(note):
    return _REUSE[note]


def _spares(sheet):
    return _SPARES[sheet]


def _tally(tally):
    return _TALLIES[tally]


def _usage(object_id):
    return _USES[object_id]


def _cases(rng, count):
    objects = {}
    for ref, row in _USES.items():
        objects.setdefault(row["sheet"], []).append(ref)
    rows = []
    for sheet, (_, seq, note, tally) in _SHEETS.items():
        unresolved = "?" in seq
        distinct = len(set(seq) - {"?"})
        desk = _TALLIES[tally]["desk_count"]
        if desk == "not entered":
            verdict = "Desk count missing"
        elif not distinct <= desk <= distinct + unresolved:
            verdict = "Mismatch"
        else:
            verdict = "Not verifiable" if unresolved else "Match"
        rows.append(
            {
                "sheet": sheet,
                "note": note,
                "object": rng.choice(objects[sheet]),
                "occurrences": len(seq),
                "distinct": f"at least {distinct} (one ID unresolved)"
                if unresolved
                else str(distinct),
                "verdict": verdict,
            }
        )
    return rng.sample(rows, count)


SHEET = Parameter(("sheet", "preset_ref"))
NOTE = Parameter(("note", "reuse_ref"))
TALLY = Parameter(("tally", "count_ref"))
OBJECT = Parameter(("object_id", "prop_ref"))
CUES = Call("cues", sheet="{sheet}", save_as="sequence")

SIMULATIONS = {
    "cues": (direct_case, _cues),
    "reuse": (direct_case, _reuse),
    "spares": (direct_case, _spares),
    "tally": (direct_case, _tally),
    "usage": (direct_case, _usage),
}

SCHEMA = Schema(
    id="puppet_rehearsal_prop_preset_consumption_sequence",
    offer_all_tools=True,
    tools=(
        Tool(
            "cues",
            ("read_preset_sequence", "read_paper_cue_list"),
            (
                "List ordered cue IDs, ? for unknown, and linked notes.",
                "Read preset cue occurrences and their assigned object IDs (or ?).",
            ),
            (SHEET,),
        ),
        Tool(
            "reuse",
            ("read_reuse_note", "lookup_reuse_record"),
            (
                "Read documented reuse by cue number.",
                "Look up which cue transitions are explicitly logged as reuse.",
            ),
            (NOTE,),
        ),
        Tool(
            "spares",
            ("list_preset_spares", "read_reserve_register"),
            (
                "List IDs marked spare in the preset register.",
                "Read the separate spare-object list for a preset.",
            ),
            (SHEET,),
        ),
        Tool(
            "tally",
            ("read_desk_tally", "get_independent_count"),
            (
                "Read the desk's independently entered distinct-object count.",
                "Look up the separate count of used IDs from the desk.",
            ),
            (TALLY,),
        ),
        Tool(
            "usage",
            ("find_object_cues", "lookup_prop_occurrences"),
            (
                "Look up cue positions for a specific object ID.",
                "List the preset cue numbers that explicitly name one prop ID.",
            ),
            (OBJECT,),
        ),
    ),
    tasks=(
        Task(
            "reconcile_preset",
            (
                (
                    User(
                        (
                            "For preset {sheet}, count cue occurrences and distinct IDs separately; show logged reuse and spare IDs too.",
                            "Summarize {sheet}: cue count, distinct objects used, documented reuse, and spares. Flag unknown IDs.",
                            "What's listed for {sheet} in the preset records? Separate cue occurrences, distinct used IDs, reuse notes and spares.",
                        )
                    ),
                    CUES,
                    Call("reuse", note="{sequence.reuse_ref}", save_as="reuse"),
                    Call("spares", sheet="{sheet}", save_as="spares"),
                    Assistant(
                        (
                            "{sequence.prop}: {occurrences} cue occurrences, {distinct} distinct objects. Logged reuse: {reuse.reuse}. Spares: {spares.ids}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "count_cue_occurrences",
            (
                (
                    User(
                        (
                            "How many cue occurrences does preset {sheet} list? Include repeats and unresolved IDs.",
                            "Count rows in the cue sequence for {sheet}, not unique prop IDs.",
                            "Tell me the number of cue occurrences on sheet {sheet}; repeats still count.",
                        )
                    ),
                    CUES,
                    Assistant(
                        (
                            "{occurrences} cue occurrences for {sequence.prop}, counting every listed cue.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "verify_distinct_count",
            (
                (
                    User(
                        (
                            "Check the distinct paper-prop count for {sheet} against the desk tally.",
                            "Does the desk's independent count for {sheet} agree with the cue IDs? Don't edit anything.",
                            "Compare the desk tally and distinct cue IDs for preset {sheet}; flag gaps and discrepancies.",
                        )
                    ),
                    CUES,
                    Call("tally", tally="{sequence.tally_ref}"),
                    Assistant(
                        (
                            "{verdict}: the cue sequence has {distinct} distinct IDs; the desk tally is {result.desk_count}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_logged_reuse",
            (
                (
                    User(
                        (
                            "Which cue transitions are explicitly documented in reuse note {note}?",
                            "Read reuse note {note}; I only want logged reuse, not guesses from repeated labels.",
                            "Does note {note} document any repeated use of a paper object?",
                        )
                    ),
                    Call("reuse", note="{note}"),
                    Assistant(("Logged reuse (cue numbers): {result.reuse}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "list_spares",
            (
                (
                    User(
                        (
                            "List the object IDs marked spare for preset {sheet}.",
                            "Which IDs are on the spare register for {sheet}?",
                            "Only give me the listed reserve paper props for {sheet}, not the cue list.",
                        )
                    ),
                    Call("spares", sheet="{sheet}"),
                    Assistant(("Spare IDs: {result.ids}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "locate_specific_id",
            (
                (
                    User(
                        (
                            "Where does paper prop ID {object} appear in the cue sequence?",
                            "Find cues explicitly naming object {object}.",
                            "Which preset cue positions list the exact prop ID {object}?",
                        )
                    ),
                    Call("usage", object_id="{object}"),
                    Assistant(
                        (
                            "Explicit cue positions for {object} in preset {result.sheet}: {result.cues}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)
