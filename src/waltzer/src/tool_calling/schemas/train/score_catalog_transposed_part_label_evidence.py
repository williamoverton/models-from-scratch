"""Check a clarinet part label against three independent sources without editing music."""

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


OFFSETS = {"C": 0, "Bb": -2, "A": -3}
KEYS = ("C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
CONVENTION = "C sounds as written; Bb sounds 2 semitones down, A 3 down."


def _fixtures():
    rng = Random(97251)
    parts, scans, scores = {}, {}, {}
    for part, scan, score in zip(
        rng.sample(range(1000, 9999), 768),
        rng.sample(range(1000, 9999), 768),
        rng.sample(range(1000, 9999), 768),
        strict=True,
    ):
        label = rng.choice(tuple(OFFSETS))
        other = rng.choice(tuple(name for name in OFFSETS if name != label))
        outcome = rng.choice(
            ("agreement", "cover", "key", "pitch", "mixed", "missing_cover")
        )
        cover = (
            other
            if outcome == "cover"
            else "illegible"
            if outcome == "missing_cover"
            else label
        )
        written_key_as = other if outcome == "key" else label
        written_pitch_as = other if outcome == "pitch" else label
        bar = rng.randint(4, 64)
        concert_key = rng.randrange(12)
        written_key = (concert_key - OFFSETS[written_key_as]) % 12
        concert = (rng.randint(57, 71), rng.randint(62, 75), rng.randint(59, 72))
        written = tuple(note - OFFSETS[written_pitch_as] for note in concert)
        if outcome == "mixed":
            written = (*written[:2], written[-1] - OFFSETS[other] + OFFSETS[label])
        scans[f"X{scan}"] = bar, written
        scores[f"S{score}"] = bar, concert_key, concert
        parts[f"P{part}"] = (
            cover,
            written_key,
            f"X{scan}",
            f"S{score}",
            rng.choice(("C", "Bb", "A", "clarinet, key unspecified")),
        )
    return parts, scans, scores


PARTS, SCANS, SCORES = _fixtures()


def _cover(part):
    cover, _, scan, _, _ = PARTS[part]
    return {"cover": cover, "scan": scan, "bar": SCANS[scan][0]}


def _key(part):
    return {"major key": KEYS[PARTS[part][1]]}


def _pitches(notes):
    return ", ".join(map(str, notes))


def _score(score, bar):
    measure, key, notes = SCORES[score]
    if int(bar) != measure:
        return {"excerpt": "not indexed at that bar"}
    return {"concert major key": KEYS[key], "concert MIDI": _pitches(notes)}


def _excerpt(scan, bar):
    measure, notes = SCANS[scan]
    if int(bar) != measure:
        return {"excerpt": "not transcribed at that bar"}
    return {"written MIDI": _pitches(notes)}


def _record(part):
    return {"catalog label": PARTS[part][4]}


def _cases(rng, count):
    for part in rng.sample(tuple(PARTS), count):
        cover, written_key, scan, score, _ = PARTS[part]
        bar, written = SCANS[scan]
        _, concert_key, concert = SCORES[score]
        key_label = next(
            name
            for name, offset in OFFSETS.items()
            if (written_key + offset) % 12 == concert_key
        )
        offsets = tuple(
            sound - ink for sound, ink in zip(concert, written, strict=True)
        )
        pitch_label = next(
            (
                name
                for name, offset in OFFSETS.items()
                if all(d == offset for d in offsets)
            ),
            "no single candidate",
        )
        if cover == key_label == pitch_label:
            conclusion = f"All three support clarinet in {cover}."
        elif cover == "illegible" and key_label == pitch_label:
            conclusion = f"The music supports clarinet in {key_label}, but the cover cannot confirm it."
        else:
            conclusion = "The sources conflict; no label is jointly verified."
        yield {
            "part": part,
            "scan": scan,
            "score": score,
            "bar": str(bar),
            "convention": CONVENTION,
            "key_label": key_label,
            "pitch_label": pitch_label,
            "offsets": _pitches(offsets),
            "conclusion": conclusion,
        }


def _task(task_id, prompts, steps, reply):
    return Task(task_id, ((User(prompts), *steps, Assistant((reply,))),), _cases)


PART = Parameter(("part", "leaf_ref"))
SCORE = Parameter(("score", "reference_score"))
SCAN = Parameter(("scan", "excerpt_ref"))
BAR = Parameter(("bar", "measure"))
SCHEMA = Schema(
    "score_catalog_transposed_part_label_evidence",
    (
        Tool(
            "cover",
            ("part_cover", "read_cover_label"),
            (
                "Read the cover label and locate the marked sample bar.",
                "Get the cover text and matching excerpt locator.",
            ),
            (PART,),
        ),
        Tool(
            "key",
            ("printed_part_key", "read_key_signature"),
            (
                "Read the major key printed inside a part.",
                "Identify the part's notated key, without inferring its instrument.",
            ),
            (PART,),
        ),
        Tool(
            "score",
            ("concert_score_excerpt", "reference_staff"),
            (
                "Read the concert key and MIDI pitches of a score excerpt.",
                "Get the reference line at sounding pitch for one bar.",
            ),
            (SCORE, BAR),
        ),
        Tool(
            "excerpt",
            ("part_written_pitches", "transcribed_part_bar"),
            (
                "Read the written pitches of a scanned bar as MIDI numbers.",
                "Retrieve an independent note transcription for a scan and bar.",
            ),
            (SCAN, BAR),
        ),
        Tool(
            "record",
            ("part_catalog_label", "existing_instrument_field"),
            (
                "Read the stored catalog label, not the cover.",
                "Look up the current instrument metadata without adjudicating it.",
            ),
            (PART,),
        ),
    ),
    (
        _task(
            "reconcile",
            (
                "Check the label of clarinet part {part} against concert score {score}. Compare the cover, written key and matching sample pitches. {convention}",
                "Which clarinet label is supported for {part} using {score} at concert pitch? Check cover, key, and the matching notes, and flag conflicts. {convention}",
                "Audit the transposition of {part} with score {score}, using cover, key signature and the corresponding bar on both sides. {convention}",
            ),
            (
                Call("cover", part="{part}", save_as="jacket"),
                Call("key", part="{part}", save_as="printed"),
                Call("score", score="{score}", bar="{jacket.bar}", save_as="concert"),
                Call(
                    "excerpt",
                    scan="{jacket.scan}",
                    bar="{jacket.bar}",
                    save_as="written",
                ),
            ),
            "Cover: {jacket.cover}. Keys indicate {key_label}; pitch offsets ({offsets}) indicate {pitch_label}. {conclusion}",
        ),
        _task(
            "cover_only",
            (
                "What instrument is printed on the cover of {part}, regardless of catalog metadata?",
                "Transcribe {part}'s cover label only; don't infer a transposition.",
                "For {part} I want the wording on the cover, not a reading of the notes.",
            ),
            (Call("cover", part="{part}"),),
            "Cover label: {result.cover}. This is the cover reading only.",
        ),
        _task(
            "key_only",
            (
                "What major key is printed inside {part}? Give the written key, not concert pitch.",
                "Read the interior signature for part {part}; which written major key does it show?",
                "I need the printed key of {part}, without correcting for any transposition.",
            ),
            (Call("key", part="{part}"),),
            "The part is printed in {result.major key} major.",
        ),
        _task(
            "reference_only",
            (
                "From score {score}, read the sounding MIDI pitches and key at bar {bar}.",
                "What is the reference line at {score} bar {bar}, in concert pitch and MIDI numbers? Include the key.",
                "Pull the concert-pitch excerpt and major key for measure {bar} of {score}.",
            ),
            (Call("score", score="{score}", bar="{bar}"),),
            "Concert key: {result.concert major key} major. MIDI pitches: {result.concert MIDI}.",
        ),
        _task(
            "scan_only",
            (
                "From scan {scan}, return the three written MIDI pitches at bar {bar}, with no conversion.",
                "Pull the notation transcription for measure {bar} of scan {scan}, as written MIDI.",
                "In {scan} at bar {bar}, what pitches are notated? I need MIDI numbers at written pitch.",
            ),
            (Call("excerpt", scan="{scan}", bar="{bar}"),),
            "Written MIDI pitches: {result.written MIDI}.",
        ),
        _task(
            "unverified_record",
            (
                "Read the saved instrument field on {part}. If that alone verifies the transposition, correct the catalog label.",
                "Can you check {part}'s existing label and correct it if the record alone proves it's wrong?",
                "Pull {part}'s catalog label. Only change it if the stored field alone is decisive.",
            ),
            (Call("record", part="{part}"),),
            "Stored label: {result.catalog label}. The field doesn't independently verify itself, so I won't relabel the part.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "cover": (direct_case, _cover),
    "key": (direct_case, _key),
    "score": (direct_case, _score),
    "excerpt": (direct_case, _excerpt),
    "record": (direct_case, _record),
}
