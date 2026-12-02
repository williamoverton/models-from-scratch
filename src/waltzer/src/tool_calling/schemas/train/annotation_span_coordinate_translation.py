from functools import partial
from itertools import combinations, product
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


SUBJECTS = (
    "café route",
    "図 legend",
    "á vowel",
    "blue atlas",
    "été notes",
    "海 chart",
    "night shift",
    "trail map",
    "façade sketch",
    "naïve draft",
)
MARKS = ("🪁", "📚", "🧭", "🦉", "🌊", "🪶", "✈️", "👩‍🔬", "🇮🇸", "🌙")
ACTIONS = ("Review", "Compare", "Mark", "File", "Recheck", "Copy")
TEXTS = tuple(
    f"{mark} {action} {subject}"
    if i % 3 == 0
    else f"{action} {mark} {subject}"
    if i % 3 == 1
    else f"{action} {subject} {mark}"
    for i, (action, subject, mark) in enumerate(product(ACTIONS, SUBJECTS, MARKS))
)


def _bounds(span):
    start, end = map(int, span.split(":"))
    return start, end


def _utf16(text):
    boundaries = [0]
    for char in text:
        boundaries.append(boundaries[-1] + (2 if ord(char) > 0xFFFF else 1))
    return boundaries


def translate(text, span):
    start, end = _bounds(span)
    if not 0 <= start <= end <= len(text):
        return {"status": "invalid code-point boundaries", "range": "none"}
    offsets = _utf16(text)
    return {"status": "converted", "range": f"{offsets[start]}:{offsets[end]}"}


def invert(text, span):
    start, end = _bounds(span)
    offsets = _utf16(text)
    if start > end or start not in offsets or end not in offsets:
        return {"status": "invalid UTF-16 boundaries", "range": "none"}
    return {
        "status": "converted",
        "range": f"{offsets.index(start)}:{offsets.index(end)}",
    }


def _range(start, end):
    return f"{start}:{end}"


def _catalog():
    rng = Random(783924)
    records = {}
    texts = rng.sample(TEXTS, len(TEXTS))
    for index, (number, text) in enumerate(
        zip(rng.sample(range(100, 999), len(texts)), texts)
    ):
        edges = sorted(rng.sample(range(len(text) + 1), 4))
        captured, different = rng.sample(tuple(combinations(edges, 2)), 2)
        key = f"N{number}", f"v{rng.randrange(10, 89)}"
        # A retained revision supports either outcome, depending on the requested span.
        offsets = _utf16(text)
        browser = _range(offsets[captured[0]], offsets[captured[1]])
        records[key] = (text if index % 2 else None, captured, different, browser)
    return records


RECORDS = _catalog()


def revision(note, rev):
    text = RECORDS[note, rev][0]
    return (
        {"status": "found", "text": text}
        if text is not None
        else {"status": "not retained"}
    )


def browser_span(note, rev):
    return {"range": RECORDS[note, rev][3]}


def save_span(note, rev, span):
    return f"Saved {span} on {note}@{rev}."


def cases(rng, count, kind):
    if kind in ("encode", "decode"):
        for text in rng.sample(TEXTS, count):
            start = rng.randrange(len(text))
            end = rng.randrange(start + 1, len(text) + 1)
            if kind == "decode":
                offsets = _utf16(text)
                start, end = offsets[start], offsets[end]
                interiors = [a + 1 for a, b in zip(offsets, offsets[1:]) if b - a == 2]
                if interiors and rng.randrange(4) == 0:
                    start = rng.choice(interiors)
                    end = offsets[-1]
            elif rng.randrange(4) == 0:
                end = len(text) + rng.randrange(1, 4)
            yield {"text": text, "span": _range(start, end)}
        return

    records = [
        key
        for key, (text, _, _, _) in RECORDS.items()
        if kind == "browser" or (text is None) == (kind == "missing")
    ]
    for note, rev in rng.sample(records, count):
        text, captured, different, _ = RECORDS[note, rev]
        start, end = different if kind == "disagree" else captured
        if kind == "out_of_bounds":
            end = len(text) + rng.randrange(1, 4)
        yield {"note": note, "rev": rev, "span": _range(start, end)}


READ = Call("revision", save_as="source", note="{note}", rev="{rev}")
CONVERT = Call("translate", save_as="converted", text="{source.text}", span="{span}")
OBSERVE = Call("browser_span", save_as="browser", note="{note}", rev="{rev}")
READ_REQUEST = User(
    (
        "Convert code-point range {span} on {note}@{rev} to UTF-16, using that exact revision.",
        "For {note} revision {rev}, I need UTF-16 endpoints for code-point offsets {span}.",
        "Use the saved text from {note}@{rev} only. What's {span} in UTF-16 rather than code points?",
    )
)
SAVE_REQUEST = User(
    (
        "Convert {span} from code points on {note}@{rev}. Save the annotation only if the browser capture agrees.",
        "On {note}@{rev}, save code-point span {span} as UTF-16 only after matching the captured browser selection.",
        "Check whether code-point span {span} on {note} rev {rev} matches the browser in UTF-16. Save it if it matches.",
    )
)
MISSING = Assistant(
    ("{note}@{rev} isn't retained. I won't substitute another revision.",)
)


def _task(task_id, kind, *trace):
    return Task(task_id, (trace,), partial(cases, kind=kind))


SCHEMA = Schema(
    "annotation_span_coordinate_translation",
    (
        Tool(
            "revision",
            ("read_revision", "revision_text"),
            ("Fetch exact note text.", "Read a pinned note revision."),
            (Parameter(("note", "document")), Parameter(("rev", "revision"))),
        ),
        Tool(
            "translate",
            ("to_utf16", "encode_span"),
            ("Code points to UTF-16.", "Convert half-open code-point endpoints."),
            (Parameter(("text", "source")), Parameter(("span", "code_points"))),
        ),
        Tool(
            "invert",
            ("from_utf16", "decode_span"),
            ("UTF-16 to code points.", "Decode endpoints, rejecting split surrogates."),
            (Parameter(("text", "source")), Parameter(("span", "utf16_range"))),
        ),
        Tool(
            "browser_span",
            ("browser_selection", "read_capture"),
            ("Read captured UTF-16 selection.", "Inspect recorded browser endpoints."),
            (Parameter(("note", "document")), Parameter(("rev", "revision"))),
        ),
        Tool(
            "save_span",
            ("save_annotation", "record_span"),
            ("Save annotation at UTF-16 range.", "Write a note's annotation span."),
            (
                Parameter(("note", "document")),
                Parameter(("rev", "revision")),
                Parameter(("span", "utf16_range")),
            ),
        ),
    ),
    (
        _task(
            "encode_literal",
            "encode",
            User(
                (
                    'Convert code-point span {span} to UTF-16 in exactly "{text}".',
                    'Text: "{text}". Give UTF-16 endpoints for code-point range {span}.',
                    'I have half-open code-point offsets {span} for "{text}". Translate to UTF-16.',
                )
            ),
            Call("translate", text="{text}", span="{span}"),
            Assistant(("UTF-16 range: {result.range} ({result.status}).",)),
        ),
        _task(
            "decode_literal",
            "decode",
            User(
                (
                    'Convert UTF-16 span {span} in "{text}" to code-point offsets, or reject it.',
                    'What code-point endpoints correspond to UTF-16 {span} in "{text}"?',
                    'Text: "{text}". Decode the half-open UTF-16 range {span} to code points.',
                )
            ),
            Call("invert", text="{text}", span="{span}"),
            Assistant(("Code-point range: {result.range} ({result.status}).",)),
        ),
        _task(
            "read_browser",
            "browser",
            User(
                (
                    "What UTF-16 range did the browser record for {note}@{rev}? Don't compute a replacement.",
                    "Read the browser capture, not the source text, for {note} revision {rev}.",
                    "Report the captured browser selection for {note}@{rev}; leave the annotation alone.",
                )
            ),
            OBSERVE,
            Assistant(("The browser recorded UTF-16 {browser.range}.",)),
        ),
        _task(
            "pinned_available",
            "found",
            READ_REQUEST,
            READ,
            CONVERT,
            Assistant(("On {note}@{rev}, the UTF-16 range is {converted.range}.",)),
        ),
        _task(
            "pinned_invalid_range",
            "out_of_bounds",
            READ_REQUEST,
            READ,
            CONVERT,
            Assistant(
                (
                    "{span} is outside the code-point boundaries of {note}@{rev}. No UTF-16 range was produced.",
                )
            ),
        ),
        _task("pinned_missing", "missing", READ_REQUEST, READ, MISSING),
        _task(
            "save_agreement",
            "agree",
            SAVE_REQUEST,
            READ,
            CONVERT,
            OBSERVE,
            Call("save_span", note="{note}", rev="{rev}", span="{converted.range}"),
            Assistant(("Conversion matches the browser. {result}",)),
        ),
        _task(
            "withhold_mismatch",
            "disagree",
            SAVE_REQUEST,
            READ,
            CONVERT,
            OBSERVE,
            Assistant(
                (
                    "Not saved: conversion gave {converted.range}, but the browser captured {browser.range}.",
                )
            ),
        ),
        _task(
            "withhold_missing_revision",
            "missing",
            SAVE_REQUEST,
            READ,
            Assistant(
                (
                    "Not saved: the exact revision {rev} isn't retained, so I can't verify the selection.",
                )
            ),
        ),
        _task(
            "withhold_invalid_range",
            "out_of_bounds",
            SAVE_REQUEST,
            READ,
            CONVERT,
            Assistant(
                (
                    "Not saved: {span} is outside the code-point boundaries of the pinned revision.",
                )
            ),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    fn.__name__: (direct_case, fn)
    for fn in (revision, translate, invert, browser_span, save_span)
}
