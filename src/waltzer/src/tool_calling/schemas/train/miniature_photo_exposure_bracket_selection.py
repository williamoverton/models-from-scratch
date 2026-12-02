"""Rank only eligible bracket frames with comparable clipping measurements."""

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


INELIGIBLE = (
    "movement",
    "flash misfire",
    "crop mismatch",
    "missing raw",
    "focus slipped",
)
PRIORITIES = {"highlights": 0, "shadows": 1}


def _ranking(eligibility, clipping, priority):
    candidates = [
        frame for frame, (_, status) in eligibility.items() if status == "eligible"
    ]
    if not candidates:
        return None, "No frame is independently marked eligible."
    missing = [frame for frame in candidates if clipping[frame] is None]
    if missing:
        return (
            None,
            f"Missing clipping measurements for eligible frame(s) {', '.join(sorted(missing))}; no defensible ranking.",
        )
    index = PRIORITIES[priority]
    order = sorted(
        candidates,
        key=lambda frame: (clipping[frame][index], clipping[frame][1 - index]),
    )
    first = order[0]
    tied = [frame for frame in order if clipping[frame] == clipping[first]]
    if len(tied) > 1:
        return (
            None,
            f"{', '.join(sorted(tied))} tie on both clipping measures; there is no unique selection.",
        )
    high, low = clipping[first]
    return (
        first,
        f"{first} ranks first among eligible frames: {high}% highlight and {low}% shadow clipping.",
    )


def _fixtures():
    rng = Random(86771)
    modes = ["ready"] * 420 + ["report missing", "ineligible", "tie"] * 140
    rng.shuffle(modes)
    used_eligibility, used_clipping, used_setup = set(), set(), set()
    brackets = rng.sample(range(10000, 99999), len(modes))
    views = iter(rng.sample(range(10000, 99999), len(modes) * len(PRIORITIES)))
    for bracket, mode in zip(brackets, modes, strict=True):
        frames = [f"F-{value}" for value in rng.sample(range(1000, 9999), 3)]
        while True:
            statuses = [rng.choice(INELIGIBLE) for _ in frames]
            good = rng.sample(
                range(3), 0 if mode == "ineligible" else rng.choice((2, 3))
            )
            for i in good:
                statuses[i] = "eligible"
            brackets_ev = sorted(rng.sample(range(-30, 31), 3))
            frame_settings = tuple(zip(brackets_ev, statuses, strict=True))
            if frame_settings not in used_eligibility:
                used_eligibility.add(frame_settings)
                break
        while True:
            pairs = [(rng.randrange(81) / 10, rng.randrange(81) / 10) for _ in frames]
            if mode == "report missing":
                pairs[rng.choice(good)] = None
            elif mode == "tie":
                tied = rng.sample(good, 2)
                pairs[tied[1]] = pairs[tied[0]] = (
                    rng.randrange(31) / 10,
                    rng.randrange(31) / 10,
                )
                for i in set(good) - set(tied):
                    pairs[i] = (rng.randrange(31, 81) / 10, rng.randrange(31, 81) / 10)
            elif mode == "ready" and len({pairs[i] for i in good}) != len(good):
                continue
            if mode == "ready" and len(good) < len(frames) and rng.random() < 0.4:
                pairs[next(i for i in range(3) if i not in good)] = None
            key = tuple(sorted(repr(pair) for pair in pairs))
            if key not in used_clipping:
                used_clipping.add(key)
                break
        while True:
            setup = (
                rng.choice((64, 80, 100, 125, 160, 200, 250, 320, 400)),
                rng.choice((4, 4.5, 5, 5.6, 6.3, 7.1, 8, 9, 10, 11)),
                rng.choice(
                    (
                        "1/8",
                        "1/15",
                        "1/30",
                        "1/40",
                        "1/60",
                        "1/80",
                        "1/100",
                        "1/125",
                        "1/160",
                        "1/250",
                    )
                ),
            )
            if setup not in used_setup:
                used_setup.add(setup)
                break
        eligibility = {
            frames[i]: (brackets_ev[i] / 10, statuses[i])
            for i in rng.sample(range(3), 3)
        }
        clipping = {frames[i]: pairs[i] for i in rng.sample(range(3), 3)}
        choices = {
            priority: _ranking(eligibility, clipping, priority)
            for priority in PRIORITIES
        }
        writes, publications = {}, {}
        for priority, (winner, _) in choices.items():
            if winner is None:
                continue
            reader = f"V-{next(views)}"
            receipt = f"{rng.getrandbits(40):010x}"
            writes[priority] = {"receipt": receipt, "reader": reader}
            observed = rng.choice(
                ("same", "same", "same", "different", "stale receipt", "absent")
            )
            published_frame = (
                rng.choice([frame for frame in frames if frame != winner])
                if observed == "different"
                else winner
            )
            published_receipt = (
                f"{rng.getrandbits(40):010x}"
                if observed == "stale receipt"
                else receipt
            )
            publications[reader] = (
                {"selection": None}
                if observed == "absent"
                else {"receipt": published_receipt, "frame": published_frame}
            )
        yield (
            f"B-{bracket}",
            {
                "eligibility": eligibility,
                "clipping": clipping,
                "setup": setup,
                "choices": choices,
                "writes": writes,
                "publications": publications,
            },
        )


BRACKETS = dict(_fixtures())
READERS = {
    key: entry for r in BRACKETS.values() for key, entry in r["publications"].items()
}


def _eligibility(bracket):
    return {"frame_ev_status": BRACKETS[bracket]["eligibility"]}


def _clipping(bracket):
    return {"frame_high_shadow_pct": BRACKETS[bracket]["clipping"]}


def _setup(bracket):
    iso, aperture, shutter = BRACKETS[bracket]["setup"]
    return {"iso": iso, "f_number": aperture, "base_shutter_s": shutter}


def _select(bracket, frame, priority):
    r = BRACKETS[bracket]
    if r["choices"][priority][0] != frame:
        return {"accepted": False}
    return r["writes"][priority]


def _selected(reader):
    return READERS[reader]


def _verification(record, priority, frame):
    if frame is None:
        return ""
    expected = record["writes"][priority]
    actual = record["publications"][expected["reader"]]
    if "frame" not in actual:
        return "No selection is visible in the reader; the change isn't verified."
    if actual["frame"] != frame:
        return (
            f"The reader shows {actual['frame']} instead; the selection isn't verified."
        )
    if actual["receipt"] != expected["receipt"]:
        return "The frame matches, but the reader's receipt differs; this write isn't verified."
    return "The independent reader shows the same receipt and frame."


def _cases(rng, count, *, ready=None):
    pool = [
        key
        for key, r in BRACKETS.items()
        if ready is None or (r["choices"]["highlights"][0] is not None) == ready
    ]
    for bracket in rng.sample(pool, count):
        r = BRACKETS[bracket]
        priority = rng.choice(tuple(PRIORITIES))
        frame, ranking = r["choices"][priority]
        other = "shadows" if priority == "highlights" else "highlights"
        eligibility = "; ".join(
            f"{key} {ev:+g} EV: {status}"
            for key, (ev, status) in sorted(r["eligibility"].items())
        )
        clipping = "; ".join(
            f"{key}: {p[0]}% / {p[1]}%" if p is not None else f"{key}: no report"
            for key, p in sorted(r["clipping"].items())
        )
        iso, aperture, shutter = r["setup"]
        check = _verification(r, priority, frame)
        yield {
            "bracket": bracket,
            "priority": priority,
            "other": other,
            "eligibility_text": eligibility,
            "clipping_text": clipping,
            "setup_text": f"ISO {iso}, f/{aperture}, base {shutter} s",
            "frame": frame,
            "ranking": ranking,
            "check": check,
        }


BRACKET = Parameter(("bracket", "series"))
PRIORITY = Parameter(("priority", "primary_tones"))
ELIGIBILITY = Call("eligibility", bracket="{bracket}", save_as="eligible")
CLIPPING = Call("clipping", bracket="{bracket}", save_as="report")
APPLY = User(
    (
        "Select a frame in {bracket}. Minimize {priority} clipping first, then {other}, across eligible frames with a complete comparison. Verify the unique winner.",
        "Set and verify the top eligible frame for {bracket} by least clipped {priority}, then least clipped {other}. Hold if any eligible report is missing or there's a tie.",
        "For {bracket}, record the winner only if all eligible clipping reports are present and the result is unique. Prioritize {priority}, then {other}; check the reader.",
    )
)


def _task(name, steps, ready=None):
    return Task(name, (steps,), partial(_cases, ready=ready))


SCHEMA = Schema(
    "miniature_photo_exposure_bracket_selection",
    (
        Tool(
            "eligibility",
            ("read_frame_eligibility", "bracket_frame_status"),
            (
                "Read each frame's EV and eligibility finding.",
                "Inspect independent frame acceptance and rejection reasons.",
            ),
            (BRACKET,),
        ),
        Tool(
            "clipping",
            ("read_clipping_report", "frame_tone_losses"),
            (
                "Read [highlight, shadow] clipped percentages by frame.",
                "Inspect highlight then shadow clipping (%); null means unmeasured.",
            ),
            (BRACKET,),
        ),
        Tool(
            "setup",
            ("read_bracket_settings", "bracket_base_exposure"),
            (
                "Read aperture, ISO and base shutter.",
                "Look up nominal camera settings, not image quality.",
            ),
            (BRACKET,),
        ),
        Tool(
            "select",
            ("save_bracket_pick", "set_preferred_frame"),
            (
                "Record a unique eligible frame under the requested priority.",
                "Save the winner with highlights or shadows as the primary criterion.",
            ),
            (BRACKET, Parameter(("frame", "chosen_frame")), PRIORITY),
        ),
        Tool(
            "selected",
            ("read_bracket_pick", "inspect_current_selection"),
            (
                "Read the independent selection view.",
                "Check the exported pick by reader reference.",
            ),
            (Parameter(("reader", "view_ref")),),
        ),
    ),
    (
        _task(
            "frame_eligibility",
            (
                User(
                    (
                        "Which frames are eligible in {bracket}? Show the recorded reasons.",
                        "Read the acceptance findings for the frames in {bracket}.",
                        "List each frame status and EV in {bracket}, without ranking them.",
                    )
                ),
                ELIGIBILITY,
                Assistant(("{eligibility_text}.",)),
            ),
        ),
        _task(
            "clipping_report",
            (
                User(
                    (
                        "Read the highlight and shadow clipping report for {bracket}.",
                        "Show measured clipping by frame for {bracket}, including missing reports.",
                        "Pull the clipping percentages on {bracket}, not a frame recommendation.",
                    )
                ),
                CLIPPING,
                Assistant(("Highlights / shadows: {clipping_text}.",)),
            ),
        ),
        _task(
            "base_exposure",
            (
                User(
                    (
                        "Read the nominal exposure settings for {bracket}.",
                        "Which ISO, aperture and base shutter were used for {bracket}?",
                        "Pull the camera settings for {bracket}; no frame ranking.",
                    )
                ),
                Call("setup", bracket="{bracket}"),
                Assistant(("{setup_text}.",)),
            ),
        ),
        _task(
            "selection_preview",
            (
                User(
                    (
                        "Rank eligible frames in {bracket} by least clipped {priority}, then {other}. Only preview a unique winner from complete reports.",
                        "Read-only pick for {bracket}: minimize {priority} clipping, then {other}. Don't choose if eligible evidence is missing or tied.",
                        "Can we pick a unique eligible frame in {bracket}, least clipping in {priority} then {other}, with all eligible reports? Don't save.",
                    )
                ),
                ELIGIBILITY,
                CLIPPING,
                Assistant(("{ranking} No selection saved.",)),
            ),
        ),
        _task(
            "conditional_pick_b",
            (
                APPLY,
                ELIGIBILITY,
                CLIPPING,
                Call(
                    "select",
                    bracket="{bracket}",
                    frame="{frame}",
                    priority="{priority}",
                    save_as="write",
                ),
                Call("selected", reader="{write.reader}"),
                Assistant(
                    ("{ranking} Submitted under receipt {write.receipt}. {check}",)
                ),
            ),
            True,
        ),
        _task(
            "conditional_pick_a",
            (
                APPLY,
                ELIGIBILITY,
                CLIPPING,
                Assistant(("{ranking} I didn't select a frame.",)),
            ),
            False,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "eligibility": (direct_case, _eligibility),
    "clipping": (direct_case, _clipping),
    "setup": (direct_case, _setup),
    "select": (direct_case, _select),
    "selected": (direct_case, _selected),
}
