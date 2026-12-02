"""Bound original transcript span without reconstructing text removed by a fictional edit."""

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
    rng = Random(37226)
    selections, checks = {}, {}
    for item_id, key_id in zip(
        rng.sample(range(1000, 9000), 600), rng.sample(range(1000, 9000), 600)
    ):
        section, key = f"S{item_id}", f"G{key_id}"
        speech = tuple(rng.randint(2, 11) for _ in range(3))
        pause = rng.randint(1, 4)
        gap = rng.randint(4, 22)
        mode = rng.choice(
            ("exact", "bounded", "conflict", "slate_only", "edit_only", "unknown")
        )
        edit = {
            "exact": (gap, gap),
            "bounded": (gap - 2, gap + 3),
            "conflict": (gap - 2, gap),
            "slate_only": None,
            "edit_only": (gap - 1, gap + 1),
            "unknown": None,
        }[mode]
        slate = {
            "exact": (gap - 1, gap + 1),
            "bounded": (gap - 1, gap + 4),
            "conflict": (gap + rng.randint(1, 3), gap + 4),
            "slate_only": (gap - 2, gap + 2),
            "edit_only": None,
            "unknown": None,
        }[mode]
        note = rng.choice(
            (
                "private aside removed",
                "interruption cut",
                "unusable audio omitted",
                "cut without a reason note",
            )
        )
        selections[section] = (speech, pause, edit, slate, note, key)
        checks[key] = section
    return selections, checks


SECTIONS, CHECKS = _fixtures()
SECTION_IDS = tuple(SECTIONS)


def _range(interval):
    if interval is None:
        return "unlogged"
    low, high = interval
    return f"{low} s" if low == high else f"{low}–{high} s"


def _sheet(section):
    speech, pause, edit, _, _, key = SECTIONS[section]
    return {
        "kept_span_s": sum(speech) + pause,
        "edit_gap": _range(edit),
        "timing_ref": key,
    }


def _speech(section):
    runs, pause, _, _, _, _ = SECTIONS[section]
    return {"speech_s": sum(runs), "kept_pause_s": pause}


def _slate(section):
    return {"gap": _range(SECTIONS[section][3])}


def _note(section):
    return {"note": SECTIONS[section][4], "removed_words": "not in transcript"}


def _reconcile(timing_ref):
    speech, pause, edit, slate, _, _ = SECTIONS[CHECKS[timing_ref]]
    spoken = sum(speech)
    kept = spoken + pause
    if edit is None and slate is None:
        span = f"at least {kept} s elapsed; no finite upper bound"
        evidence = "neither source times the gap"
    elif edit is not None and slate is not None:
        low, high = max(edit[0], slate[0]), min(edit[1], slate[1])
        if low > high:
            span = "no reconciled elapsed estimate"
            evidence = (
                f"edit {_range(edit)} conflicts with independent slate {_range(slate)}"
            )
        else:
            span = f"{_range((kept + low, kept + high))} elapsed"
            evidence = f"both sources allow a gap of {_range((low, high))}"
    else:
        low, high = slate if edit is None else edit
        source = "slate only" if edit is None else "edit sheet only"
        span = f"{_range((kept + low, kept + high))} elapsed"
        evidence = f"gap {_range((low, high))} from {source}; not corroborated"
    return {"summary": f"{span}; {spoken} s of retained speech. Timing: {evidence}"}


def _cases(rng, count):
    for section in rng.sample(SECTION_IDS, count):
        yield {"section": section}


def _task(id, prompts, calls, reply):
    return Task(id, ((User(prompts), *calls, Assistant((reply,))),), _cases)


SECTION = Parameter(("section", "selection"))
SHEET = Call("sheet", section="{section}", save_as="edit")
SCHEMA = Schema(
    id="walking_story_transcript_edit_gap_duration_bounds",
    offer_all_tools=True,
    tools=(
        Tool(
            "sheet",
            ("read_edit_clock", "edit_timing_sheet"),
            (
                "Read kept span, editor gap timing and reconciliation reference.",
                "Get edit-side timing only for a selection.",
            ),
            (SECTION,),
        ),
        Tool(
            "speech",
            ("retained_speech", "kept_voice_duration"),
            (
                "Sum retained speech, excluding pauses and cuts.",
                "Read kept speaking time and separately tally silence.",
            ),
            (SECTION,),
        ),
        Tool(
            "slate",
            ("read_field_slate", "slate_gap_timing"),
            (
                "Read independent gap timing from the field slate.",
                "Find the slate's cut duration, without using the edit sheet.",
            ),
            (SECTION,),
        ),
        Tool(
            "note",
            ("read_cut_note", "omission_annotation"),
            (
                "Read the omission note and check whether words were retained.",
                "Look up the cut reason and availability of removed text.",
            ),
            (SECTION,),
        ),
        Tool(
            "reconcile",
            ("reconcile_gap_clocks", "bound_original_span"),
            (
                "Compare edit and slate gap bounds using the timing reference.",
                "Resolve original elapsed span versus retained speech when the sources allow.",
            ),
            (Parameter(("timing_ref", "gap_ref")),),
        ),
    ),
    tasks=(
        _task(
            "original_elapsed",
            (
                "For {section}, report original elapsed time across the cut and retained speech separately. Check edit and slate.",
                "How much time did {section} originally span, versus time actually speaking that survived? Reconcile the gap evidence.",
                "Give an exact or bounded pre-cut duration for {section} alongside kept speech, flagging any timing disagreement.",
            ),
            (SHEET, Call("reconcile", timing_ref="{edit.timing_ref}")),
            "{result.summary}.",
        ),
        _task(
            "retained_words_time",
            (
                "Only count speaking time still present in {section}, not pauses or the cut.",
                "What's the duration of kept speech in {section}, excluding all silence?",
                "For {section}, report the seconds of surviving words alone.",
            ),
            (Call("speech", section="{section}"),),
            "Retained speech: {result.speech_s} s.",
        ),
        _task(
            "slate_only",
            (
                "What gap duration did the field slate log for {section}? No reconciliation.",
                "Read just the slate's estimate of the missing time in {section}.",
                "For {section}, tell me what the independent slate says about the cut duration.",
            ),
            (Call("slate", section="{section}"),),
            "Slate gap: {result.gap}.",
        ),
        _task(
            "edit_only",
            (
                "For {section}, read only the edit sheet's kept span and gap estimate.",
                "What retained span and cut timing did the editor log for {section}?",
                "Show the editor's timing for {section}, without checking the slate.",
            ),
            (SHEET,),
            "Edit sheet: {edit.kept_span_s} s kept including pauses; gap {edit.edit_gap}.",
        ),
        _task(
            "omitted_text_availability",
            (
                "Can you quote what got cut from {section}? Check the annotation; don't invent words.",
                "Look up whether we still have the omitted words from {section}, and what the cut note says.",
                "Read the cut annotation for {section}; is the removed wording still in the transcript?",
            ),
            (Call("note", section="{section}"),),
            "Cut note: {result.note}. Removed words are {result.removed_words}.",
        ),
    ),
)
SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("sheet", _sheet),
        ("speech", _speech),
        ("slate", _slate),
        ("note", _note),
        ("reconcile", _reconcile),
    )
}
