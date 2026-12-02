"""Check a clip against a running exhibit loop and its published future cue."""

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
    rng = Random(457218)
    clocks, clips, sheets, decoders = {}, {}, {}, {}
    refs = iter(rng.sample(range(0x100000, 0x1000000), 48000))
    for _ in range(16000):
        player, clip, sheet = (f"{next(refs):06x}" for _ in range(3))
        cycle = rng.randrange(105, 181, 5)
        offset = rng.randrange(10, cycle, 5)
        duration = rng.randrange(25, 171, 5)
        clips[clip] = duration if rng.randrange(5) else None
        clocks[player] = (cycle, offset, sheet, clip)
        cue = f"{rng.randrange(13, 18)}:{rng.randrange(60):02}:{rng.randrange(0, 60, 5):02}"
        sheets[sheet] = (cue, rng.randrange(105, 181, 5)) if rng.randrange(4) else None
        decoders[player] = rng.choice(("ready", "warming up", "not reporting"))
    return clocks, clips, sheets, decoders


CLOCKS, CLIPS, SHEETS, DECODERS = _catalog()


def _clock(player):
    cycle, offset, sheet, _ = CLOCKS[player]
    return {"loop_s": cycle, "elapsed_s": offset, "cue_sheet": sheet}


def _duration(clip):
    return {"length_s": CLIPS[clip]}


def _opening(sheet):
    entry = SHEETS[sheet]
    if entry is None:
        return {"published": False}
    cue, window = entry
    return {"published": True, "start_local": cue, "window_s": window}


def _decoder(player):
    return {"decoder": DECODERS[player]}


def _reset(player):
    cycle, offset, _, _ = CLOCKS[player]
    return {"reset_in_s": cycle - offset}


def _outcome(player):
    cycle, offset, sheet, clip = CLOCKS[player]
    duration = CLIPS[clip]
    if duration is None:
        return "unknown"
    remaining = cycle - offset
    if duration < remaining:
        return "before_reset"
    if duration == remaining:
        return "at_reset"
    if SHEETS[sheet] is None:
        return "no_cue"
    return "next_cue" if duration <= SHEETS[sheet][1] else "short_cue"


def _cases(rng, count, *, outcome=None, measured=False, published=False):
    pool = [
        player
        for player, (_, _, sheet, clip) in CLOCKS.items()
        if (outcome is None or _outcome(player) == outcome)
        and (not measured or CLIPS[clip] is not None)
        and (not published or SHEETS[sheet] is not None)
    ]
    for player in rng.sample(pool, count):
        cycle, offset, sheet, clip = CLOCKS[player]
        yield {"player": player, "clip": clip, "sheet": sheet, "left": cycle - offset}


PLAYER = Parameter(("player", "exhibit_player"))
CLIP = Parameter(("clip", "segment_ref"))
SHEET = Parameter(("sheet", "run_sheet"))
CLOCK = Call("clock", player="{player}", save_as="clock")
DURATION = Call("duration", clip="{clip}", save_as="clip_info")
FIT = User(
    (
        "Will clip {clip} finish if I start it now on {player}? If it runs past reset, give me the next documented start that fits.",
        "Check {clip} against the time left on {player}'s current loop. If it overruns, is there a published cue that can take it?",
        "For {player}, can I play {clip} from the current point without cutting it off at reset? If not, look for a documented later slot that fits.",
    )
)
FIT_REPLIES = {
    "before_reset": "Yes. The clip needs {clip_info.length_s}s and the loop has {left}s left, so it finishes before reset.",
    "at_reset": "The clip needs {clip_info.length_s}s and the loop has {left}s left. It finishes exactly at reset, not before it; there is no spare time.",
    "unknown": "The loop has {left}s left, but the catalog has no length for {clip}. I can't tell whether it fits or recommend another start.",
    "next_cue": "No: {clip_info.length_s}s of clip with {left}s left. The next published cue is {opening.start_local} local and allows {opening.window_s}s, so it fits there.",
    "no_cue": "No: the clip needs {clip_info.length_s}s and only {left}s remain. There's no published later cue to recommend.",
    "short_cue": "No: the clip needs {clip_info.length_s}s and only {left}s remain. The next published cue allows just {opening.window_s}s; no later fit is documented.",
}


def _fit_task(outcome):
    trace = (FIT, CLOCK, DURATION)
    if outcome in ("next_cue", "no_cue", "short_cue"):
        trace += (Call("opening", sheet="{clock.cue_sheet}", save_as="opening"),)
    return Task(
        f"fit_{outcome}",
        (trace + (Assistant((FIT_REPLIES[outcome],)),),),
        partial(_cases, outcome=outcome),
    )


SCHEMA = Schema(
    id="museum_exhibit_loop_window_fit",
    offer_all_tools=True,
    tools=(
        Tool(
            "clock",
            ("read_loop_clock", "get_exhibit_loop_position"),
            (
                "Read cycle length, elapsed seconds and cue sheet.",
                "Get current loop timing and the linked cue sheet.",
            ),
            (PLAYER,),
        ),
        Tool(
            "duration",
            ("read_clip_runtime", "lookup_segment_length"),
            (
                "Read catalog duration in seconds, or null.",
                "Get a clip's measured length if recorded.",
            ),
            (CLIP,),
        ),
        Tool(
            "opening",
            ("read_next_published_cue", "get_next_bookable_window"),
            (
                "Read the next and only published future cue with its usable seconds.",
                "Look up the sole published future start and its time allowance, if any.",
            ),
            (SHEET,),
        ),
        Tool(
            "decoder",
            ("inspect_exhibit_decoder", "get_decoder_readiness"),
            (
                "Read decoder readiness for a player.",
                "Check whether the exhibit decoder reports ready.",
            ),
            (PLAYER,),
        ),
        Tool(
            "reset",
            ("read_reset_countdown", "get_seconds_to_loop_reset"),
            (
                "Read seconds until the player's next reset.",
                "Show the exhibit player's reset countdown.",
            ),
            (PLAYER,),
        ),
    ),
    tasks=(
        *(_fit_task(outcome) for outcome in FIT_REPLIES),
        Task(
            "runtime_only",
            (
                (
                    User(
                        (
                            "Is there a measured runtime for clip {clip}? Don't queue it anywhere.",
                            "Just read the catalog length for {clip}; I'm not scheduling it yet.",
                            "What does the clip catalog say about the length of {clip}?",
                        )
                    ),
                    DURATION,
                    Assistant(("The catalog lists {clip_info.length_s}s for {clip}.",)),
                ),
            ),
            partial(_cases, measured=True),
        ),
        Task(
            "cue_only",
            (
                (
                    User(
                        (
                            "What's the next published start on cue sheet {sheet}, and how much time does it allow?",
                            "Read the next start and time allowance from {sheet}; I don't have a clip picked yet.",
                            "Pull the upcoming bookable window from {sheet} without scheduling a segment.",
                        )
                    ),
                    Call("opening", sheet="{sheet}"),
                    Assistant(
                        (
                            "The sheet lists {result.start_local} local, with a {result.window_s}s window.",
                        )
                    ),
                ),
            ),
            partial(_cases, published=True),
        ),
        Task(
            "decoder_check",
            (
                (
                    User(
                        (
                            "Does the decoder on {player} report ready? I don't need its loop timing.",
                            "Check decoder readiness on {player} before I do anything else.",
                            "What's the latest decoder status for {player}?",
                        )
                    ),
                    Call("decoder", player="{player}"),
                    Assistant(("Decoder on {player}: {result.decoder}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "countdown_only",
            (
                (
                    User(
                        (
                            "How many seconds until {player} resets? I don't know which clip I'll play.",
                            "Give me the current reset countdown for {player}; don't schedule anything.",
                            "Read just the time remaining before {player}'s next loop reset.",
                        )
                    ),
                    Call("reset", player="{player}"),
                    Assistant(("{player} resets in {result.reset_in_s}s.",)),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "clock": (direct_case, _clock),
    "duration": (direct_case, _duration),
    "opening": (direct_case, _opening),
    "decoder": (direct_case, _decoder),
    "reset": (direct_case, _reset),
}
