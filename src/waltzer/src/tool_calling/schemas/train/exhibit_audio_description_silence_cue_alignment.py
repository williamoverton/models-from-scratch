"""Place measured narration between exact audible cue boundaries, never across them."""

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


_PAD = 250


def _registry():
    rng = Random(81276)
    sheets, clips, placements, captures = {}, {}, {}, {}
    keys = iter(rng.sample(range(0x10000, 0x100000), 6 * 4 * 480))
    for scenario in ("fits", "too_short", "wrong_cut", "unmeasured"):
        for i in range(480):
            sheet, clip, cut, earlier_cut, placement, capture = (
                f"{next(keys):05x}" for _ in range(6)
            )
            duration = rng.randrange(1200, 12000)
            required = duration + 2 * _PAD
            short = (
                required - rng.choice((1, rng.randrange(2, 750))),
                required - rng.randrange(1, 900),
            )
            long = (
                required + rng.choice((0, rng.randrange(1, 1300))),
                required + rng.randrange(0, 1500),
            )
            mode = rng.randrange(3)
            lengths = (
                short
                if scenario == "too_short"
                else (
                    long[0] if mode != 0 else short[0],
                    long[1] if mode != 1 else short[1],
                )
            )
            left = rng.randrange(2200, 185000)
            next_left = left + lengths[0] + rng.randrange(400, 9000)
            quiet = [(left, left + lengths[0]), (next_left, next_left + lengths[1])]
            rng.shuffle(quiet)
            sheets[sheet] = {"cut": cut, "quiet_boundaries_ms": quiet}
            clips[clip] = {
                "cut": earlier_cut if scenario == "wrong_cut" else cut,
                "measured_ms": None if scenario == "unmeasured" else duration,
                "sheet": sheet,
            }
            # An older scheduling receipt and a separate render measurement can disagree.
            saved_start = rng.randrange(1000, 260000)
            saved_end = saved_start + duration
            placements[placement] = {
                "capture": capture,
                "in_ms": saved_start,
                "out_ms": saved_end,
            }
            drift = rng.randrange(1, 451) * rng.choice((-1, 1))
            offset, tail = ((0, 0), (drift, drift), (0, drift))[i % 3]
            captures[capture] = {
                "in_ms": saved_start + offset,
                "out_ms": saved_end + tail,
            }
    return sheets, clips, placements, captures


_SHEETS, _CLIPS, _PLACEMENTS, _CAPTURES = _registry()


def _cues(sheet):
    return _SHEETS[sheet]


def _runtime(clip):
    take = _CLIPS[clip]
    return {"cut": take["cut"], "measured_ms": take["measured_ms"]}


def _eligible(sheet, duration):
    return [
        (left + _PAD, right - _PAD)
        for left, right in sorted(sheet["quiet_boundaries_ms"])
        if right - left >= duration + 2 * _PAD
    ]


def _outcome(sheet, runtime):
    if runtime["measured_ms"] is None:
        return "unmeasured", []
    if runtime["cut"] != sheet["cut"]:
        return "wrong_cut", []
    slots = _eligible(sheet, runtime["measured_ms"])
    return ("fits" if slots else "too_short"), slots


def _place(sheet, clip, start_ms):
    runtime = _CLIPS[clip]
    outcome, slots = _outcome(_SHEETS[sheet], runtime)
    if outcome != "fits" or start_ms != str(slots[0][0]):
        return {"status": "not scheduled"}
    start = slots[0][0]
    return {
        "status": "scheduled",
        "in_ms": start,
        "out_ms": start + runtime["measured_ms"],
    }


def _saved(placement):
    return _PLACEMENTS[placement]


def _capture(capture):
    return _CAPTURES[capture]


def _cases(rng, count, *, outcome=None, comparable=False):
    pool = []
    for clip, runtime in _CLIPS.items():
        sheet = runtime["sheet"]
        state, slots = _outcome(_SHEETS[sheet], runtime)
        if (outcome is None or outcome == state) and (
            not comparable or state in ("fits", "too_short")
        ):
            pool.append(
                {
                    "clip": clip,
                    "sheet": sheet,
                    "first_start": slots[0][0] if slots else None,
                    "window_summary": ", ".join(
                        f"{left}–{right} ms" for left, right in slots
                    )
                    or "none",
                }
            )
    return rng.sample(pool, count)


def _capture_cases(rng, count):
    return ({"capture": capture} for capture in rng.sample(list(_CAPTURES), count))


def _verify_cases(rng, count, *, agrees):
    pool = []
    for placement, saved in _PLACEMENTS.items():
        observed = _CAPTURES[saved["capture"]]
        exact = (observed["in_ms"], observed["out_ms"]) == (
            saved["in_ms"],
            saved["out_ms"],
        )
        if exact == agrees:
            pool.append(placement)
    return ({"placement": placement} for placement in rng.sample(pool, count))


_BOOK = User(
    (
        "Place {clip} on cue sheet {sheet} only if the measured take matches its cut. Use the earliest start that leaves at least 250 ms clear before and after the take.",
        "Schedule {clip} on {sheet} at the first possible millisecond, with 250 ms clearance on either side. Require a measured take for the sheet's cut.",
        "Put {clip} into the earliest fitting silence on {sheet}, starting 250 ms after the last cue ends and finishing at least 250 ms before the next. Require a measured runtime for this cut.",
    )
)
_VERIFY = User(
    (
        "Verify placement {placement}: compare both saved times with the independent render capture.",
        "Did the narration actually begin and end where {placement} says it should? Read the linked capture.",
        "Compare the planned and observed millisecond boundaries for {placement}; leave the render alone.",
    )
)
_CUES = Call("cues", sheet="{sheet}", save_as="cues")
_RUNTIME = Call("runtime", clip="{clip}", save_as="take")


def _booking_task(outcome, reply, *tail):
    return Task(
        outcome,
        ((_BOOK, _CUES, _RUNTIME, *tail, Assistant((reply,))),),
        partial(_cases, outcome=outcome),
    )


def _verify_task(agrees, reply):
    return Task(
        "verify_exact" if agrees else "verify_drift",
        (
            (
                _VERIFY,
                Call("saved", placement="{placement}", save_as="schedule"),
                Call("capture", capture="{schedule.capture}"),
                Assistant((reply,)),
            ),
        ),
        partial(_verify_cases, agrees=agrees),
    )


_SHEET = Parameter(("sheet", "cue_sheet"))
_CLIP = Parameter(("clip", "narration_take"))
_CAPTURE = Parameter(("capture", "render_capture"))
SCHEMA = Schema(
    id="exhibit_audio_description_silence_cue_alignment",
    offer_all_tools=True,
    tools=(
        Tool(
            "cues",
            ("read_quiet_cue_boundaries", "get_sound_cue_gaps"),
            (
                "Read cut and unpadded quiet boundary pairs [cue end, next cue start] in ms.",
                "Get the unpadded quiet gaps for a cut as ordered start/end pairs in milliseconds.",
            ),
            (_SHEET,),
        ),
        Tool(
            "runtime",
            ("read_narration_runtime", "measure_catalog_take"),
            (
                "Read the measured duration in ms and cut of a narration take.",
                "Get known runtime in ms or null if unmeasured, and the cut it belongs to.",
            ),
            (_CLIP,),
        ),
        Tool(
            "place",
            ("schedule_narration_in_gap", "save_quiet_window_placement"),
            (
                "Place a measured take at a start time in ms using 250 ms cue clearance.",
                "Save the earliest safe start for the take on its matching cue sheet.",
            ),
            (_SHEET, _CLIP, Parameter(("start_ms", "narration_in_ms"))),
        ),
        Tool(
            "saved",
            ("read_saved_narration_placement", "get_scheduled_boundaries"),
            (
                "Read planned in/out times and the linked render capture.",
                "Retrieve the schedule's saved boundaries, not actual playback.",
            ),
            (Parameter(("placement", "schedule_entry")),),
        ),
        Tool(
            "capture",
            ("read_rendered_narration_times", "inspect_capture_boundaries"),
            (
                "Read the observed in/out times in ms from a render capture.",
                "Get measured narration boundaries from playback rather than the schedule.",
            ),
            (_CAPTURE,),
        ),
    ),
    tasks=(
        Task(
            "cue_boundaries",
            (
                (
                    User(
                        (
                            "Read the raw quiet boundary pairs in {sheet}; don't add timing clearance.",
                            "Which cue-end and next-cue-start times are recorded on {sheet}?",
                            "Show the unpadded quiet gaps in cue sheet {sheet} without placing a take.",
                        )
                    ),
                    _CUES,
                    Assistant(
                        (
                            "Cut {cues.cut}, raw gap pairs in ms: {cues.quiet_boundaries_ms}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "take_length",
            (
                (
                    User(
                        (
                            "What's the measured length of narration take {clip}?",
                            "Read the runtime and cut for {clip}; don't place it.",
                            "Tell me what the take catalog records for the duration of {clip}.",
                        )
                    ),
                    _RUNTIME,
                    Assistant(
                        (
                            "Take {clip}, cut {take.cut}: catalog runtime (ms): {take.measured_ms}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "raw_capture",
            (
                (
                    User(
                        (
                            "When did the voice actually start and end in capture {capture}?",
                            "Read the observed narration times from render capture {capture}, not the saved plan.",
                            "Give me the measured in and out points for {capture} in milliseconds.",
                        )
                    ),
                    Call("capture", capture="{capture}"),
                    Assistant(
                        (
                            "The capture starts narration at {result.in_ms} ms and ends it at {result.out_ms} ms.",
                        )
                    ),
                ),
            ),
            _capture_cases,
        ),
        Task(
            "all_eligible_windows",
            (
                (
                    User(
                        (
                            "Report all usable quiet windows of {sheet} that hold {clip} after padding both boundaries by 250 ms. Don't schedule it.",
                            "For {clip} on {sheet}, list every gap that fits with 250 ms to spare on each side; give the padded window boundaries only.",
                            "Which quiet windows of {sheet} fit the whole measured take {clip} with a quarter second of clearance at both ends? Read only.",
                        )
                    ),
                    _CUES,
                    _RUNTIME,
                    Assistant(
                        (
                            "For this {take.measured_ms} ms take, eligible padded windows: {window_summary}.",
                        )
                    ),
                ),
            ),
            partial(_cases, comparable=True),
        ),
        _booking_task(
            "fits",
            "I scheduled {clip} from {result.in_ms} to {result.out_ms} ms in the earliest eligible gap.",
            Call("place", sheet="{sheet}", clip="{clip}", start_ms="{first_start}"),
        ),
        _booking_task(
            "too_short",
            "{clip} needs {take.measured_ms} ms plus 250 ms on each side. Neither gap fits; nothing was scheduled.",
        ),
        _booking_task(
            "wrong_cut",
            "The take is for cut {take.cut}; the cue sheet is for {cues.cut}. I didn't schedule a placement.",
        ),
        _booking_task(
            "unmeasured",
            "There is no measured runtime for {clip}. I couldn't establish fit and didn't schedule it.",
        ),
        _verify_task(
            True,
            "Both boundaries match: {result.in_ms}–{result.out_ms} ms in the schedule and capture.",
        ),
        _verify_task(
            False,
            "The schedule calls for {schedule.in_ms}–{schedule.out_ms} ms, but the render measured {result.in_ms}–{result.out_ms} ms.",
        ),
    ),
)
SIMULATIONS = {
    "cues": (direct_case, _cues),
    "runtime": (direct_case, _runtime),
    "place": (direct_case, _place),
    "saved": (direct_case, _saved),
    "capture": (direct_case, _capture),
}
