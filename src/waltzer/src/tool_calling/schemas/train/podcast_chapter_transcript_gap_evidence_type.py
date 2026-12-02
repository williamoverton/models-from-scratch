"""Classify fictional chapter transcript gaps using exact, independent observations."""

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


def _caption(span):
    return {"caption": _SPANS[span][0]}


def _listen(span):
    return {"listen": _SPANS[span][1]}


def _cut(span):
    return {"cut": _SPANS[span][2]}


def _bundle(span):
    caption, listen, cut, _ = _SPANS[span]
    return {"caption": caption, "listen": listen, "cut": cut}


def _classify(caption, listen, cut):
    if caption != "no cue":
        status = "unsupported"
        reason = (
            "The export has a cue despite a recorded omission."
            if cut == "omit from transcript"
            else "The export already has a cue for this span."
        )
    elif cut == "omit from transcript":
        status, reason = (
            "omitted",
            "The cut sheet explicitly omits the span from the transcript.",
        )
    elif listen.startswith("clear speech: "):
        status, reason = (
            "untranscribed",
            "The listening log records clear words with no export cue.",
        )
    elif listen == "speech indistinct":
        status, reason = (
            "inaudible",
            "The listener heard speech but could not make out the words.",
        )
    else:
        status, reason = (
            "unsupported",
            "No observation establishes missing intelligible or indistinct speech.",
        )
    return {"type": status, "reason": reason}


_WORDS = (
    "Chalk dust in the drawer.",
    "Put the tin by the step.",
    "The ribbon tore at the fold.",
    "Meet me behind the painted arch.",
    "The blue frame dries first.",
    "Try the wooden lever.",
    "Turn the lantern down.",
    "I swept the last paper stars.",
)
_rng = Random(47194)
_SPANS = {}
for _ref in _rng.sample(range(0x1000, 0x10000), 1000):
    _start = _rng.randint(18, 580)
    _end = _start + _rng.randint(2, 6)
    _recorded, _heard = _rng.choices(_WORDS, k=2)
    _caption_row = _rng.choice(("no cue", "no cue", "no cue", f"cue: {_recorded}"))
    _listen_row = _rng.choice(
        (
            f"clear speech: {_heard}",
            f"clear speech: {_heard}",
            "speech indistinct",
            "speech indistinct",
            "no listening pass",
            "paper rustle logged",
        )
    )
    _cut_row = _rng.choice(
        (
            "omit from transcript",
            "retain in transcript",
            "retain in transcript",
            "no entry",
        )
    )
    _SPANS[f"g{_ref:x}"] = (_caption_row, _listen_row, _cut_row, f"{_start}–{_end} s")


def _cases(rng, count):
    for span in rng.sample(tuple(_SPANS), count):
        yield {"span": span, "window": _SPANS[span][3]}


_SPAN = Parameter(("span", "span_ref"))
SIMULATIONS = {
    key: (direct_case, resolve)
    for key, resolve in (
        ("caption", _caption),
        ("listen", _listen),
        ("cut", _cut),
        ("bundle", _bundle),
        ("classify", _classify),
    )
}

SCHEMA = Schema(
    "podcast_chapter_transcript_gap_evidence_type",
    (
        Tool(
            "caption",
            ("read_caption_cue", "get_export_row"),
            (
                "Read the exact caption export record for a span.",
                "Check whether the exported transcript has a cue and read it.",
            ),
            (_SPAN,),
        ),
        Tool(
            "listen",
            ("read_listen_log", "get_audition_entry"),
            (
                "Read the logged audition of the master.",
                "Get what the listener actually heard in the span.",
            ),
            (_SPAN,),
        ),
        Tool(
            "cut",
            ("read_cut_sheet", "get_omission_entry"),
            (
                "Read the exact transcript cut-sheet instruction.",
                "Get the editor's retain or omit entry for the span.",
            ),
            (_SPAN,),
        ),
        Tool(
            "bundle",
            ("read_span_sources", "get_evidence_rows"),
            (
                "Get caption, listening and cut-sheet rows together.",
                "Read all three exact sources for one span.",
            ),
            (_SPAN,),
        ),
        Tool(
            "classify",
            ("classify_gap", "assess_missing_words"),
            (
                "Classify a gap from exact caption, listen and cut rows.",
                "Compare export, audition and cut evidence for a gap type.",
            ),
            (
                Parameter(("caption", "export_row")),
                Parameter(("listen", "audition_row")),
                Parameter(("cut", "edit_row")),
            ),
        ),
    ),
    (
        Task(
            "caption_export",
            (
                (
                    User(
                        (
                            "For {span} at {window}, show what's in the caption export.",
                            "Pull the exact exported cue or absence for {span}.",
                            "What caption entry, if any, was exported for {span}? Don't infer a gap type.",
                        )
                    ),
                    Call("caption", span="{span}"),
                    Assistant(("Caption export: {result.caption}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "listen_log",
            (
                (
                    User(
                        (
                            "What did the listener log for {span} at {window}?",
                            "Get the independent audition entry for {span}.",
                            "Read what was heard at {span}; don't tell me what ended up in captions.",
                        )
                    ),
                    Call("listen", span="{span}"),
                    Assistant(("Listening log: {result.listen}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "cut_sheet",
            (
                (
                    User(
                        (
                            "Was there a transcript cut instruction for {span}? Give me its wording.",
                            "Show the cut-sheet row for {span} at {window}.",
                            "For {span}, read the editor's omit or retain entry, if there is one.",
                        )
                    ),
                    Call("cut", span="{span}"),
                    Assistant(("Cut sheet: {result.cut}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "source_snapshot",
            (
                (
                    User(
                        (
                            "Gather the three source rows for {span}; I'll classify it later.",
                            "Show the caption, listening, and cut entries at {span} without judging them.",
                            "For {span} at {window}, give me each record as written, no gap label.",
                        )
                    ),
                    Call("bundle", span="{span}"),
                    Assistant(
                        (
                            "Export: {result.caption}; listen: {result.listen}; cut: {result.cut}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "gap_type",
            (
                (
                    User(
                        (
                            "Classify {span} at {window}: untranscribed, inaudible, omitted, or unsupported. Don't edit captions.",
                            "Use all available evidence to label the suspected transcript gap at {span}. Keep the transcript unchanged.",
                            "What kind of transcript gap, if any, can we substantiate for {span}? A missing cue alone doesn't prove silence.",
                        )
                    ),
                    Call("bundle", save_as="evidence", span="{span}"),
                    Call(
                        "classify",
                        caption="{evidence.caption}",
                        listen="{evidence.listen}",
                        cut="{evidence.cut}",
                    ),
                    Assistant(("Gap type: {result.type}. {result.reason}",)),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)
