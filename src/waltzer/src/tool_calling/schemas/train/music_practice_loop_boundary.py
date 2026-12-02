"""Keep a literal score loop distinct from a loop that lets its last note ring."""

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


def _scores():
    rng = Random(41819)
    refs = iter(map(str, rng.sample(range(10000, 99999), 1800)))
    mapped = [True, False] * 300
    rng.shuffle(mapped)
    for timed in mapped:
        score, literal_ref, sustain_ref = next(refs), next(refs), next(refs)
        first = rng.randrange(5, 70)
        last = first + rng.randrange(2, 7)
        release = last + rng.randrange(1, 4) if rng.randrange(3) else last
        old_span = first - rng.randrange(1, 5), last - rng.randrange(3)
        # Captures come from a different subsystem and can be truncated.
        captured = (
            first,
            release if rng.randrange(4) else rng.randrange(last - 1, last + 1),
        )
        yield (
            score,
            (first, last, release, timed, old_span),
            literal_ref,
            sustain_ref,
            captured,
        )


SCORES, AUDITIONS, CAPTURES = {}, {}, {}
for _score, _row, _literal, _sustain, _captured in _scores():
    SCORES[_score] = _row
    _first, _last, _release, _timed, _ = _row
    AUDITIONS[_score, _first, _last] = _literal
    CAPTURES[_literal] = _first, min(_last, _captured[1])
    if _timed and _release != _last:
        AUDITIONS[_score, _first, _release] = _sustain
        CAPTURES[_sustain] = _captured


def _written(score):
    first, last, *_ = SCORES[score]
    return {"start": first, "end": last}


def _sounding(score):
    first, last, release, timed, *_ = SCORES[score]
    if not timed:
        return {"start": first, "written_end": last, "release": "unmapped fermata"}
    return {"start": first, "written_end": last, "release": release}


def _current(score):
    start, end = SCORES[score][4]
    return {"start": start, "end": end}


def _set(score, start, end):
    audition = AUDITIONS.get((score, int(start), int(end)))
    if audition is None:
        return {"status": "range not indexed for this score"}
    return {"saved": f"{start}–{end}", "audition": audition}


def _verify(audition, expected):
    start, end = CAPTURES[audition]
    observed = f"{start}–{end}"
    return {
        "observed": observed,
        "comparison": "matches" if observed == expected else "does not match",
    }


def _cases(timed=None):
    def cases(rng, count):
        eligible = [
            score for score, row in SCORES.items() if timed is None or row[3] == timed
        ]
        for score in rng.sample(eligible, count):
            yield {"score": score}

    return cases


SCORE = Parameter(("score", "practice_ref"))
START = Parameter(("start", "first_bar"))
END = Parameter(("end", "last_bar"))
AUDITION = Parameter(("audition", "playback_ref"))
EXPECTED = Parameter(("expected", "saved_bars"))
SUSTAIN = User(
    (
        "For score {score}, set the practice loop to let the final sound finish, if its release is mapped. Verify with playback.",
        "I want a loop on {score} that doesn't cut the tail. Apply it only with a known release and check the audible end.",
        "Use the sounding boundary for {score}. If you can place it, save the loop and check where playback actually ends.",
    )
)
WRITTEN = Call("written", score="{score}")
SOUNDING = Call("sounding", score="{score}")

SCHEMA = Schema(
    "music_practice_loop_boundary",
    tools=(
        Tool(
            "written",
            ("marked_bars", "notation_span"),
            ("Read the marked bar range.", "Find the literal score brackets."),
            (SCORE,),
        ),
        Tool(
            "sounding",
            ("release_bar", "sounding_span"),
            (
                "Locate the last audible release.",
                "Read the score's mapped sustain endpoint.",
            ),
            (SCORE,),
        ),
        Tool(
            "current",
            ("active_loop", "loop_settings"),
            ("Read the current loop settings.", "Show the existing playback range."),
            (SCORE,),
        ),
        Tool(
            "set",
            ("save_loop", "apply_loop_range"),
            (
                "Set inclusive loop bars and start an audition.",
                "Save start and end bars; return a playback reference.",
            ),
            (SCORE, START, END),
        ),
        Tool(
            "verify",
            ("audition_readback", "check_loop_playback"),
            (
                "Compare audible bars with saved bars.",
                "Read the audition and compare its endpoint to the setting.",
            ),
            (AUDITION, EXPECTED),
        ),
    ),
    tasks=(
        Task(
            "literal_preview",
            (
                (
                    User(
                        (
                            "What is the literal loop marked on {score}? Don't adjust it for sustained notes.",
                            "Give me just the bracketed bars on score {score}; don't change playback.",
                            "For {score}, read the inked practice range, not the sounding range.",
                        )
                    ),
                    WRITTEN,
                    Assistant(
                        ("The written span is bars {result.start}–{result.end}.",)
                    ),
                ),
            ),
            _cases(),
        ),
        Task(
            "literal_apply",
            (
                (
                    User(
                        (
                            "Set the loop for {score} to exactly the marked bars, even if the tail gets cut.",
                            "Apply the printed brackets as the loop on {score}; no sustain extension.",
                            "Save the literal notation range as the practice loop for {score}.",
                        )
                    ),
                    WRITTEN,
                    Call(
                        "set",
                        save_as="applied",
                        score="{score}",
                        start="{result.start}",
                        end="{result.end}",
                    ),
                    Assistant(("Saved bars {applied.saved} as written.",)),
                ),
            ),
            _cases(),
        ),
        Task(
            "sustain_apply",
            (
                (
                    SUSTAIN,
                    SOUNDING,
                    Call(
                        "set",
                        save_as="applied",
                        score="{score}",
                        start="{result.start}",
                        end="{result.release}",
                    ),
                    Call(
                        "verify",
                        save_as="heard",
                        audition="{applied.audition}",
                        expected="{applied.saved}",
                    ),
                    Assistant(
                        (
                            "Saved bars {applied.saved}; playback at {heard.observed} {heard.comparison} that span.",
                        )
                    ),
                ),
            ),
            _cases(True),
        ),
        Task(
            "sustain_unmapped",
            (
                (
                    SUSTAIN,
                    SOUNDING,
                    Assistant(
                        (
                            "The written end is bar {result.written_end}, but the release is an {result.release}. I left the loop alone.",
                        )
                    ),
                ),
            ),
            _cases(False),
        ),
        Task(
            "sustain_preview",
            (
                (
                    User(
                        (
                            "Find the written end and audible release on {score}. Don't set the loop.",
                            "How far does the last sound carry on score {score}? This is a preview only.",
                            "Check where the notation and sound end in {score}; leave the loop unchanged.",
                        )
                    ),
                    SOUNDING,
                    Assistant(
                        (
                            "Written end: bar {result.written_end}. Release boundary: {result.release} (bar number when mapped).",
                        )
                    ),
                ),
            ),
            _cases(),
        ),
        Task(
            "current_only",
            (
                (
                    User(
                        (
                            "What loop is active on {score} right now? Don't fit anything to the score.",
                            "Read back the saved playback range for {score}; leave it where it is.",
                            "Get the existing loop boundaries on {score}, not a suggested range.",
                        )
                    ),
                    Call("current", score="{score}"),
                    Assistant(("The saved loop is bars {result.start}–{result.end}.",)),
                ),
            ),
            _cases(),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "written": (direct_case, _written),
    "sounding": (direct_case, _sounding),
    "current": (direct_case, _current),
    "set": (direct_case, _set),
    "verify": (direct_case, _verify),
}
