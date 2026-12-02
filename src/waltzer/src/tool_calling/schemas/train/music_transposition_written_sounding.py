"""Convert written and concert pitch without guessing an unlabeled part's interval."""

from functools import partial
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


def _catalog():
    rng = Random(71002)
    intervals = (-14, -9, -7, -3, -2, 0, 2, 12)
    states = [
        state for state in ("agrees", "conflicts", "unspecified") for _ in range(280)
    ]
    rng.shuffle(states)
    for ref, state in zip(rng.sample(range(1000, 10000), len(states)), states):
        written = rng.randrange(54, 83)
        interval = rng.choice(intervals)
        # The independent tuner snapshot is not recomputed from the exposed part metadata.
        heard = (
            written
            + interval
            + (rng.choice((-2, -1, 1, 2)) if state == "conflicts" else 0)
        )
        yield f"P{ref}", (written, None if state == "unspecified" else interval, heard)


PARTS = dict(_catalog())
FORWARD = "written to concert"
REVERSE = "concert to written"


def _read_interval(part):
    value = PARTS[part][1]
    return {"offset": "unspecified" if value is None else f"{value:+d}"}


def _read_note(part):
    return {"written_midi": PARTS[part][0]}


def _transpose(midi, offset, direction):
    if direction not in (FORWARD, REVERSE):
        return {"error": "direction required"}
    pitch = int(midi) + int(offset) * (1 if direction == FORWARD else -1)
    return {"midi": pitch}


def _read_tuner(part):
    return {"heard_midi": PARTS[part][2]}


def _save(part, concert_midi):
    written, offset, heard = PARTS[part]
    if offset is None or written + offset != heard or str(heard) != concert_midi:
        return {"status": "not saved"}
    return {"status": "saved"}


def _cases(rng, count, *, outcome=None):
    eligible = []
    for part, (written, offset, heard) in PARTS.items():
        branch = (
            "unspecified"
            if offset is None
            else "agrees"
            if written + offset == heard
            else "conflicts"
        )
        if (
            outcome is None
            or branch == outcome
            or (outcome == "specified" and offset is not None)
        ):
            eligible.append(part)
    for part in rng.sample(eligible, count):
        yield {
            "part": part,
            "note": str(PARTS[part][0]),
            "target": str(rng.randrange(50, 81)),
        }


def _given(rng, count):
    for _ in range(count):
        offset = rng.choice((-14, -12, -9, -7, -3, -2, 0, 2, 12))
        yield {"note": str(rng.randrange(48, 89)), "offset": f"{offset:+d}"}


PART = Parameter(("part", "part_ref"))
INTERVAL = Call("interval", save_as="interval", part="{part}")
TUNER = Call("tuner", save_as="tuner", part="{part}")
TO_CONCERT = Call(
    "transpose",
    save_as="concert",
    midi="{note}",
    offset="{interval.offset}",
    direction=FORWARD,
)
PART_WRITTEN = User(
    (
        "Look up the documented transposition for {part}. What written MIDI should produce concert MIDI {target}?",
        "Using {part}'s own offset, convert concert MIDI {target} to written MIDI.",
        "If the sounding pitch needs to be MIDI {target}, what do I write in {part}? Check the part's transposition.",
    )
)
CUE = User(
    (
        "Save the concert pitch cue for written MIDI {note} in {part}, but only if the part setting and tuner agree.",
        "Use the documented offset for {part} on written MIDI {note}. File a cue only if the tuner capture matches the computed concert pitch.",
        "For {part}, please record the sounding pitch for written MIDI {note} if you can confirm it against the recorded tuner reading.",
    )
)


SCHEMA = Schema(
    "music_transposition_written_sounding",
    tools=(
        Tool(
            "interval",
            ("part_interval", "read_part_transposition"),
            (
                "Read the signed written-to-concert semitone offset.",
                "Get the part's recorded concert-minus-written offset.",
            ),
            (PART,),
        ),
        Tool(
            "transpose",
            ("convert_pitch", "shift_written_concert"),
            (
                "Convert MIDI with a signed concert-minus-written offset.",
                "Transpose one MIDI pitch in either direction using the part offset.",
            ),
            (
                Parameter(("midi", "pitch")),
                Parameter(("offset", "semitones")),
                Parameter(("direction", "conversion")),
            ),
        ),
        Tool(
            "notes",
            ("read_printed_pitch", "part_reference_note"),
            (
                "Read the written MIDI note at a part's reference cue.",
                "Get the printed reference pitch without transposing it.",
            ),
            (PART,),
        ),
        Tool(
            "tuner",
            ("read_tuner_capture", "captured_sounding_pitch"),
            (
                "Read the tuner capture for the part's reference cue.",
                "Get recorded sounding MIDI from the tuner log.",
            ),
            (PART,),
        ),
        Tool(
            "save",
            ("save_concert_cue", "file_pitch_cue"),
            (
                "Save a concert cue corroborated by the tuner.",
                "File the verified sounding MIDI cue for this part.",
            ),
            (PART, Parameter(("concert_midi", "sounding_pitch"))),
        ),
    ),
    tasks=(
        Task(
            "given_to_concert",
            (
                (
                    User(
                        (
                            "Written MIDI {note}, concert-minus-written offset {offset} semitones. Convert from written to concert.",
                            "With a written-to-concert offset of {offset} semitones, what concert MIDI does written {note} produce?",
                            "In MIDI numbers, transpose written {note} to concert. The part's concert-minus-written shift is {offset} semitones.",
                        )
                    ),
                    Call(
                        "transpose", midi="{note}", offset="{offset}", direction=FORWARD
                    ),
                    Assistant(("The sounding pitch is concert MIDI {result.midi}.",)),
                ),
            ),
            _given,
        ),
        Task(
            "given_to_written",
            (
                (
                    User(
                        (
                            "Concert MIDI {note}; concert-minus-written offset {offset} semitones. Convert from concert to written.",
                            "What MIDI number should the player read to sound concert {note}? The written-to-concert offset is {offset} semitones.",
                            "I need written MIDI for concert {note}. Use a concert-minus-written shift of {offset} semitones.",
                        )
                    ),
                    Call(
                        "transpose", midi="{note}", offset="{offset}", direction=REVERSE
                    ),
                    Assistant(("Write MIDI {result.midi} for the player.",)),
                ),
            ),
            _given,
        ),
        Task(
            "part_to_written",
            (
                (
                    PART_WRITTEN,
                    INTERVAL,
                    Call(
                        "transpose",
                        midi="{target}",
                        offset="{interval.offset}",
                        direction=REVERSE,
                    ),
                    Assistant(
                        (
                            "Write MIDI {result.midi} in {part} to sound concert MIDI {target}.",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="specified"),
        ),
        Task(
            "part_to_written_unspecified",
            (
                (
                    PART_WRITTEN,
                    INTERVAL,
                    Assistant(
                        (
                            "The offset for {part} is {interval.offset}. What's the written-to-concert interval for this part?",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="unspecified"),
        ),
        Task(
            "printed_reference",
            (
                (
                    User(
                        (
                            "Read the printed cue in {part} and give me its written MIDI, not concert pitch.",
                            "Which written MIDI number is on the reference cue for {part}?",
                            "I only want the notated reference pitch in {part}, in MIDI numbers.",
                        )
                    ),
                    Call("notes", part="{part}"),
                    Assistant(
                        ("The reference is written MIDI {result.written_midi}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "tuner_reference",
            (
                (
                    User(
                        (
                            "Give me the tuner capture for {part}'s reference cue, not the notated note.",
                            "What sounding MIDI was recorded by the tuner for {part}?",
                            "Read the tuner log for {part}; report its observed MIDI pitch.",
                        )
                    ),
                    TUNER,
                    Assistant(("The tuner recorded MIDI {tuner.heard_midi}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "cue_agrees",
            (
                (
                    CUE,
                    INTERVAL,
                    TO_CONCERT,
                    TUNER,
                    Call("save", part="{part}", concert_midi="{concert.midi}"),
                    Assistant(
                        (
                            "The computed pitch and tuner agree on MIDI {concert.midi}; the cue was {result.status}.",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="agrees"),
        ),
        Task(
            "cue_conflicts",
            (
                (
                    CUE,
                    INTERVAL,
                    TO_CONCERT,
                    TUNER,
                    Assistant(
                        (
                            "I didn't save the cue. The part yields MIDI {concert.midi}; the tuner recorded {tuner.heard_midi}.",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="conflicts"),
        ),
        Task(
            "cue_unspecified",
            (
                (
                    CUE,
                    INTERVAL,
                    Assistant(
                        (
                            "I didn't save a cue. The part's offset is {interval.offset}; what's its signed written-to-concert interval?",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="unspecified"),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "interval": (direct_case, _read_interval),
    "transpose": (direct_case, _transpose),
    "notes": (direct_case, _read_note),
    "tuner": (direct_case, _read_tuner),
    "save": (direct_case, _save),
}
