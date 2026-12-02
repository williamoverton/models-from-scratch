"""Choose a burst representative from confirmed membership, focus, and eye observations."""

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


def _records():
    rng = Random(80231)
    ids = iter(rng.sample(range(1000, 9999), 8400))
    for _ in range(1400):
        strip, group, a, b, c, near = (str(next(ids)) for _ in range(6))
        members = [a, b, c]
        rng.shuffle(members)
        scores = {frame: rng.randrange(2, 10) for frame in (*members, near)}
        if rng.random() < 0.36:
            scores[a] = scores[b]
        eyes = {
            frame: rng.choice(("open", "open", "closed", "unknown"))
            for frame in (*members, near)
        }
        expected = rng.choice(members)
        observed = rng.choice((expected, expected, a, b, c, "none"))
        yield strip, (group, members, near, scores, eyes, expected, observed)


_STRIPS = dict(_records())
_GROUPS = {row[0]: row for row in _STRIPS.values()}


def _membership(strip):
    group, members, near, *_ = _STRIPS[strip]
    return {"sequence": group, "members": members, "adjacent_nonmember": near}


def _focus(sequence):
    return _GROUPS[sequence][3]


def _eyes(sequence):
    return _GROUPS[sequence][4]


def _selection(row):
    _, members, _, scores, eyes, *_ = row
    eligible = [frame for frame in members if eyes[frame] == "open"]
    if not eligible:
        return [], "No member has confirmed open eyes."
    high = max(scores[frame] for frame in eligible)
    best = [frame for frame in eligible if scores[frame] == high]
    if len(best) > 1:
        return (
            best,
            f"Confirmed-open frames {', '.join(best)} tie at {high}; no unique pick.",
        )
    return (
        best,
        f"Frame {best[0]} has the highest focus score ({high}) among confirmed-open members.",
    )


def _mark(sequence, frame):
    if _selection(_GROUPS[sequence])[0] != [frame]:
        return "No representative marked."
    return "Representative flag set; all source files kept."


def _index(sequence):
    return {"observed_frame": _GROUPS[sequence][6]}


def _cases(mode):
    def generate(rng, count):
        pool = [
            (strip, row)
            for strip, row in _STRIPS.items()
            if mode not in ("mark", "hold")
            or (len(_selection(row)[0]) == 1) == (mode == "mark")
        ]
        for strip, row in rng.sample(pool, count):
            sequence, members, near, scores, eyes, expected, observed = row
            best, reason = _selection(row)
            sharp = max(scores.values())
            leaders = ", ".join(
                frame for frame, score in scores.items() if score == sharp
            )
            open_frames = (
                ", ".join(frame for frame, state in eyes.items() if state == "open")
                or "none"
            )
            verdict = (
                f"The index agrees: {expected}."
                if observed == expected
                else f"The index has {observed}, not the expected frame {expected}."
                if observed != "none"
                else f"The index has no representative; {expected} is unverified."
            )
            yield {
                "strip": strip,
                "sequence": sequence,
                "members": ", ".join(members),
                "near": near,
                "winner": best[0] if len(best) == 1 else "",
                "reason": reason,
                "leaders": leaders,
                "sharp": sharp,
                "open_frames": open_frames,
                "expected": expected,
                "verdict": verdict,
            }

    return generate


_RULE = "Use sequence members only. Among confirmed-open eyes pick the highest focus score; exact ties or no eligible frame mean no pick."
_MEMBERS = Call("membership", strip="{strip}", save_as="membership")
_EVIDENCE = (
    _MEMBERS,
    Call("focus", sequence="{membership.sequence}", save_as="focus"),
    Call("eyes", sequence="{membership.sequence}", save_as="eyes"),
)
_MARK_REQUEST = User(
    (
        "Mark a representative for strip {strip} only if there is one clear winner. Keep all files. "
        + _RULE,
        "You may flag one frame from strip {strip}, without deleting anything. "
        + _RULE,
        "Set the representative flag for {strip} only when the evidence is decisive. Preserve originals. "
        + _RULE,
    )
)
SIMULATIONS = {
    key: (direct_case, resolver)
    for key, resolver in (
        ("membership", _membership),
        ("focus", _focus),
        ("eyes", _eyes),
        ("mark", _mark),
        ("index", _index),
    )
}


SCHEMA = Schema(
    id="personal_media_burst_representative_selection",
    offer_all_tools=True,
    tools=(
        Tool(
            "membership",
            ("read_burst_membership", "inspect_contact_strip"),
            (
                "Identify the sequence and its confirmed members.",
                "Read the strip's group, members and adjacent frame.",
            ),
            (Parameter(("strip", "contact_strip")),),
        ),
        Tool(
            "focus",
            ("read_focus_scores", "inspect_frame_sharpness"),
            (
                "Read independent focus scores from a sequence's review strip.",
                "Show sharpness scores, including reviewed neighbors.",
            ),
            (Parameter(("sequence", "burst_id")),),
        ),
        Tool(
            "eyes",
            ("read_eye_observations", "inspect_eye_review"),
            (
                "Read open, closed or unknown eye observations.",
                "Show eye review labels for a sequence's strip.",
            ),
            (Parameter(("sequence", "burst_id")),),
        ),
        Tool(
            "mark",
            ("mark_burst_representative", "flag_cover_frame"),
            (
                "Set one representative flag without deleting originals.",
                "Flag one frame as the burst cover; retain all sources.",
            ),
            (Parameter(("sequence", "burst_id")), Parameter(("frame", "frame_id"))),
        ),
        Tool(
            "index",
            ("read_representative_index", "inspect_cover_index"),
            (
                "Read the independently indexed representative.",
                "Look up the visible cover flag in the separate index.",
            ),
            (Parameter(("sequence", "burst_id")),),
        ),
    ),
    tasks=(
        Task(
            "membership",
            (
                (
                    User(
                        (
                            "Which files actually belong to the burst in strip {strip}?",
                            "Read membership for {strip}; don't count the nearby frame.",
                            "List confirmed members of strip {strip}, no picks.",
                        )
                    ),
                    _MEMBERS,
                    Assistant(
                        (
                            "Sequence {membership.sequence} contains {members}; adjacent frame {near} isn't a member.",
                        )
                    ),
                ),
            ),
            _cases("read"),
        ),
        Task(
            "focus",
            (
                (
                    User(
                        (
                            "In sequence {sequence}'s review scores, which reviewed frame or frames are sharpest? Include neighbors.",
                            "Report the highest focus score and all holders for the {sequence} review strip.",
                            "Read sharpness only for the full review strip of {sequence}, even adjacent frames.",
                        )
                    ),
                    Call("focus", sequence="{sequence}"),
                    Assistant(("Highest focus: {sharp}, held by {leaders}.",)),
                ),
            ),
            _cases("read"),
        ),
        Task(
            "eyes",
            (
                (
                    User(
                        (
                            "Which reviewed frames have confirmed open eyes on sequence {sequence}'s strip, neighbors included?",
                            "Read open-eye observations for the full strip of {sequence}, not focus.",
                            "For {sequence}, list every frame the eye review says is open, even adjacent ones.",
                        )
                    ),
                    Call("eyes", sequence="{sequence}"),
                    Assistant(("Confirmed open: {open_frames}.",)),
                ),
            ),
            _cases("read"),
        ),
        Task(
            "recommend",
            (
                (
                    User(
                        (
                            "Recommend a cover for strip {strip} without flagging it. "
                            + _RULE,
                            "What's the strongest frame on {strip}? Read only. "
                            + _RULE,
                            "Compare the frames in {strip}; don't change the cover. "
                            + _RULE,
                        )
                    ),
                    *_EVIDENCE,
                    Assistant(("{reason} No flags changed.",)),
                ),
            ),
            _cases("read"),
        ),
        Task(
            "mark_unique",
            (
                (
                    _MARK_REQUEST,
                    *_EVIDENCE,
                    Call(
                        "mark",
                        sequence="{membership.sequence}",
                        frame="{winner}",
                        save_as="receipt",
                    ),
                    Assistant(("{reason} {receipt}",)),
                ),
            ),
            _cases("mark"),
        ),
        Task(
            "hold_mark",
            (
                (
                    _MARK_REQUEST,
                    *_EVIDENCE,
                    Assistant(("{reason} No flag set; all source files kept.",)),
                ),
            ),
            _cases("hold"),
        ),
        Task(
            "verify",
            (
                (
                    User(
                        (
                            "I expected frame {expected} to be the cover for {sequence}. Check the independent index.",
                            "Verify sequence {sequence}'s cover against my expected {expected}.",
                            "Does the separate cover index for {sequence} actually show frame {expected}?",
                        )
                    ),
                    Call("index", sequence="{sequence}"),
                    Assistant(("{verdict}",)),
                ),
            ),
            _cases("read"),
        ),
    ),
)
