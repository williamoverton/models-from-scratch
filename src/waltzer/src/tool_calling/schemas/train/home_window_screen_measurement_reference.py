"""Keep the frame opening and removable screen dimensions labeled separately."""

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


OPENING = "frame opening"
SCREEN = "removable screen"


def _read_tape(rng, size):
    width, height = size
    return width + rng.choice((0, 0, 0, 1, 4)), height + rng.choice((0, 0, 0, -2, 3))


def _records():
    rng = Random(60614)
    for number in rng.sample(range(10000, 99999), 900):
        width, height = rng.randint(480, 940), rng.randint(520, 1340)
        opening = (width, height)
        screen = (width - rng.randint(3, 18), height - rng.randint(3, 18))
        survey = {
            OPENING: _read_tape(rng, opening),
            SCREEN: _read_tape(rng, screen) if rng.random() < 0.62 else None,
        }
        witness = {OPENING: _read_tape(rng, opening), SCREEN: _read_tape(rng, screen)}
        label = rng.choice((OPENING, SCREEN, "unlabeled", "none"))
        prior_size = (
            rng.choice((opening, screen))
            if label == "unlabeled"
            else (opening if label == OPENING else screen if label == SCREEN else None)
        )
        yield f"W{number}", (survey, witness, label, prior_size)


WINDOWS = dict(_records())


def _size(dimensions):
    return f"{dimensions[0]} x {dimensions[1]} mm" if dimensions else "not recorded"


def _measurement(window, reference):
    return WINDOWS[window][0].get(reference)


def _opening(window):
    return {"size": _size(_measurement(window, OPENING))}


def _screen(window):
    return {"size": _size(_measurement(window, SCREEN))}


def _read_note(window):
    *_, label, dimensions = WINDOWS[window]
    return {"label": label, "size": _size(dimensions)}


def _save_note(window, reference, dimensions):
    saved = _measurement(window, reference)
    if saved is None or dimensions != _size(saved):
        return {"status": "not saved: no matching measurement of that reference"}
    return {"status": "saved with reference label"}


def _compare(window, reference, tape_size):
    recorded = _size(_measurement(window, reference))
    if recorded == "not recorded":
        verdict = "no like-for-like record"
    else:
        verdict = "agrees" if recorded == tape_size else "differs"
    return {"logged": recorded, "comparison": verdict}


def _cases(rng, count, has_screen=None):
    candidates = [
        window
        for window, (survey, _, _, _) in WINDOWS.items()
        if has_screen is None or (survey[SCREEN] is not None) == has_screen
    ]
    for window in rng.sample(candidates, count):
        reference = rng.choice((OPENING, SCREEN))
        yield {
            "window": window,
            "reference": reference,
            "tape_size": _size(WINDOWS[window][1][reference]),
        }


def _measured(rng, count):
    return _cases(rng, count, True)


def _missing(rng, count):
    return _cases(rng, count, False)


WINDOW = Parameter(("window", "window_ref"))
REFERENCE = Parameter(("reference", "measurement_basis"))
OPENING_READ = Call("opening", window="{window}")
SCREEN_READ = Call("screen", window="{window}")
REPLACEMENT_NOTE = User(
    (
        "Save a labeled removable screen size note for {window} if the field sheet has the screen's own outer dimensions. Don't substitute the opening.",
        "For {window}, file a frame size note labeled removable screen only if there's a logged measurement of the actual screen. No opening-size proxy.",
        "Check the removable screen entry for {window}; if measured, record it as a removable screen note. Leave the notes alone otherwise.",
    )
)

SCHEMA = Schema(
    "home_window_screen_measurement_reference",
    (
        Tool(
            "opening",
            ("read_window_opening", "inside_frame_size"),
            (
                "Read clear width and height inside the window frame.",
                "Get the survey dimensions of the frame opening, in width by height order.",
            ),
            (WINDOW,),
        ),
        Tool(
            "screen",
            ("read_actual_screen", "removable_frame_size"),
            (
                "Read logged outer dimensions of the removable screen.",
                "Find the measured width and height of the screen itself, not its opening.",
            ),
            (WINDOW,),
        ),
        Tool(
            "note",
            ("read_measurement_note", "saved_size_label"),
            (
                "Read the size note and its reference label as filed.",
                "Show the current labeled or unlabeled window note.",
            ),
            (WINDOW,),
        ),
        Tool(
            "save",
            ("save_labeled_size", "file_measurement_note"),
            (
                "File dimensions under the verified frame opening or removable screen label.",
                "Record a measured size and what was measured; does not order parts.",
            ),
            (WINDOW, REFERENCE, Parameter(("dimensions", "width_height_mm"))),
        ),
        Tool(
            "compare",
            ("compare_tape_to_log", "verify_size_reference"),
            (
                "Compare new dimensions with the logged measurement of the same reference.",
                "Cross-check an independent size reading without changing any notes.",
            ),
            (WINDOW, REFERENCE, Parameter(("tape_size", "observed_width_height"))),
        ),
    ),
    (
        Task(
            "frame_opening_lookup",
            (
                (
                    User(
                        (
                            "Read the clear frame opening dimensions for {window}, not the screen.",
                            "For {window}, what's the width by height inside the jamb?",
                            "What's the logged opening size on {window}?",
                        )
                    ),
                    OPENING_READ,
                    Assistant(("Frame opening, width by height: {result.size}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "screen_size_lookup",
            (
                (
                    User(
                        (
                            "What outer dimensions were measured on the removable screen for {window}?",
                            "Read the screen's own size for {window}; I don't want the frame opening.",
                            "What size is logged for the removable screen in {window}?",
                        )
                    ),
                    SCREEN_READ,
                    Assistant(
                        (
                            "Removable screen field entry, width by height: {result.size}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_prior_note",
            (
                (
                    User(
                        (
                            "Does the note already filed for {window} label what it measures? Show it as written.",
                            "Quote the size and reference label from the existing note on {window}.",
                            "For {window}, read the saved measurement note, not the raw survey.",
                        )
                    ),
                    Call("note", window="{window}"),
                    Assistant(
                        ("Filed note: reference {result.label}; size {result.size}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "file_screen_size",
            (
                (
                    REPLACEMENT_NOTE,
                    SCREEN_READ,
                    Call(
                        "save",
                        save_as="write",
                        window="{window}",
                        reference=SCREEN,
                        dimensions="{result.size}",
                    ),
                    Assistant(
                        (
                            "Removable screen: {result.size}, width by height. Note {write.status}.",
                        )
                    ),
                ),
            ),
            _measured,
        ),
        Task(
            "withhold_unknown_screen_size",
            (
                (
                    REPLACEMENT_NOTE,
                    SCREEN_READ,
                    Assistant(
                        (
                            "The removable screen size isn't recorded. I left the notes unchanged rather than using the opening.",
                        )
                    ),
                ),
            ),
            _missing,
        ),
        Task(
            "file_opening_size",
            (
                (
                    User(
                        (
                            "Save the logged width by height for {window} under the frame opening label only.",
                            "Put the measured inside-frame dimensions for {window} in a note labeled frame opening.",
                            "For {window}, file the field measurement as a frame opening note, not a removable screen note.",
                        )
                    ),
                    OPENING_READ,
                    Call(
                        "save",
                        save_as="write",
                        window="{window}",
                        reference=OPENING,
                        dimensions="{result.size}",
                    ),
                    Assistant(
                        (
                            "Frame opening: {result.size}, width by height. Note {write.status}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "verify_new_tape_reading",
            (
                (
                    User(
                        (
                            "I measured {window}'s {reference} independently: {tape_size} width by height. Does the survey agree?",
                            "Compare the recorded {reference} measurement for {window} against my new reading, {tape_size} width by height.",
                            "My tape check on {window} was {tape_size} width by height for the {reference}. Compare like with like and don't edit.",
                        )
                    ),
                    Call(
                        "compare",
                        window="{window}",
                        reference="{reference}",
                        tape_size="{tape_size}",
                    ),
                    Assistant(
                        (
                            "Logged {reference}: {result.logged}. Tape comparison: {result.comparison}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "opening": (direct_case, _opening),
    "screen": (direct_case, _screen),
    "note": (direct_case, _read_note),
    "save": (direct_case, _save_note),
    "compare": (direct_case, _compare),
}
