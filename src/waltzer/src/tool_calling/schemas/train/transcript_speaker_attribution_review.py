from hashlib import blake2s

from ...schema_types import Assistant, Call, Schema, Task, Tool, User, direct_case
from ...schema_types import Parameter as P


# Production tags are fictional roles. The roster contains no names or contact data.
ROSTER = (
    "Host",
    "Reader",
    "Narrator",
    "Panelist",
    "Interpreter",
    "Reviewer",
    "Moderator",
)
LANES = ("A", "B", "C", "D")


def fixture(reel):
    flavor, segment, minute, second, length, lane, role, omitted = blake2s(
        reel.encode(), digest_size=8
    ).digest()
    start = 60 * (1 + minute % 24) + second % 60
    return (
        flavor % 5,
        f"S{segment % 64 + 1}",
        start,
        start + 3 + length % 12,
        lane % 3,
        role % len(ROSTER),
        LANES[omitted % len(LANES)],
    )


def stamp(second):
    minute, second = divmod(second, 60)
    return f"{minute:02}:{second:02}"


def to_seconds(stamp_text):
    minute, second = map(int, stamp_text.split(":"))
    return minute * 60 + second


def read_segment(reel, segment):
    _, reference, start, end, *_ = fixture(reel)
    if segment != reference:
        return {"status": "excerpt not found"}
    return {
        "reel": reel,
        "segment": segment,
        "start": stamp(start),
        "end": stamp(end),
        "label": "Unknown",
    }


def read_cues(reel, start, end):
    mode, _, left, right, active, _, omitted = fixture(reel)
    assigned = tuple(lane for lane in LANES if lane != omitted)
    other = assigned[(active + 1) % len(assigned)]
    lane = omitted if mode == 4 else assigned[active]
    cues = [(lane, left - 1, right + 1)]
    if mode == 1:
        cues.append((other, left + 1, right - 1))
    elif mode == 2:
        cues[0] = (lane, left - 1, right - 2)
    elif mode == 3:
        cues = []
    a, b = to_seconds(start), to_seconds(end)
    hits = [
        (mic, begin, finish) for mic, begin, finish in cues if begin < b and finish > a
    ]
    evidence = (
        "; ".join(
            f"{mic} {stamp(begin)}–{stamp(finish)}" for mic, begin, finish in hits
        )
        or "no cues"
    )
    unique = len(hits) == 1 and hits[0][1] <= a and hits[0][2] >= b
    status = (
        "full window on one lane"
        if unique
        else "overlapping lanes"
        if len(hits) > 1
        else "partial window"
        if hits
        else "no cues in window"
    )
    return {
        "reel": reel,
        "lane": hits[0][0] if unique else "",
        "status": status,
        "evidence": evidence,
    }


def roster(reel):
    *_, shift, omitted = fixture(reel)
    assigned = (lane for lane in LANES if lane != omitted)
    return {
        mic: ROSTER[(shift + index) % len(ROSTER)] for index, mic in enumerate(assigned)
    }


def roster_summary(reel):
    assignments = roster(reel)
    return ", ".join(f"{lane}—{assignments.get(lane, 'unassigned')}" for lane in LANES)


def roster_tag(reel, lane):
    return {"lane": lane, "tag": roster(reel).get(lane, "unassigned")}


def label_draft(reel, segment, tag):
    excerpt = read_segment(reel, segment)
    if "start" in excerpt:
        cue = read_cues(reel, excerpt["start"], excerpt["end"])
        expected = roster(reel).get(cue["lane"])
        if expected is not None and expected == tag:
            return {"segment": segment, "tag": tag, "state": "offline draft only"}
    return {"segment": segment, "tag": "Unknown", "state": "no supported label applied"}


def cases(modes):
    def generate(rng, count):
        for _ in range(count):
            while True:
                reel = f"TR-{rng.randrange(10000, 99000)}"
                mode, segment, start, end, *_ = fixture(reel)
                if mode in modes:
                    break
            yield {
                "reel": reel,
                "segment": segment,
                "start": stamp(start),
                "end": stamp(end),
            }

    return generate


REVIEW = User(
    (
        "Can we replace Unknown on {reel}/{segment}? Check the cue window against the roster and tell me what is supported. Don't edit the draft.",
        "Review the speaker for {segment} on {reel}. Use timestamps and approved production tags; leave the transcript unchanged.",
        "Is there enough cue and roster evidence to attribute {reel}/{segment}? I just want a recommendation, not an edit.",
    )
)
APPLY = User(
    (
        "In a simulated draft, label {reel}/{segment} only if one mic covers the full excerpt and has an approved roster tag. Otherwise keep Unknown.",
        "Check the window and roster for {segment} on {reel}. You may update the test draft if a single full-window lane has a listed tag; otherwise leave it alone.",
        "Simulate replacing Unknown for {reel}/{segment} only with a roster tag supported by one uninterrupted, unambiguous mic. Don't guess.",
    )
)
SEGMENT = Call("segment", save_as="excerpt", reel="{reel}", segment="{segment}")
CUES = Call(
    "cues",
    save_as="cue",
    reel="{excerpt.reel}",
    start="{excerpt.start}",
    end="{excerpt.end}",
)
TAG = Call("tag", save_as="match", reel="{cue.reel}", lane="{cue.lane}")
HOLD = Assistant(
    (
        "Keep {segment} Unknown. At {excerpt.start}–{excerpt.end} the cue log shows {cue.status} ({cue.evidence}). No draft edit.",
    )
)
UNLISTED = Assistant(
    (
        "Lane {match.lane} covers the excerpt, but it has no approved roster tag. Keep {segment} Unknown; no draft edit.",
    )
)

SCHEMA = Schema(
    id="transcript_speaker_attribution_review",
    offer_all_tools=True,
    tools=(
        Tool(
            "segment",
            ("read_transcript_excerpt", "get_segment_bounds"),
            (
                "Read a segment's timestamps and current speaker tag.",
                "Look up the transcript excerpt window and label by reel and segment.",
            ),
            (P(("reel", "transcript_reel")), P(("segment", "excerpt_id"))),
        ),
        Tool(
            "cues",
            ("read_mic_cues", "find_lanes_in_window"),
            (
                "Read mic activity over a time window and identify unique full coverage.",
                "Inspect timestamped mic intervals for a reel, including overlaps and gaps.",
            ),
            (
                P(("reel", "transcript_reel")),
                P(("start", "window_from")),
                P(("end", "window_to")),
            ),
        ),
        Tool(
            "tag",
            ("lookup_lane_tag", "read_roster_assignment"),
            (
                "Find the approved production tag for one mic lane.",
                "Read a reel's roster entry for the specified lane, if assigned.",
            ),
            (P(("reel", "transcript_reel")), P(("lane", "mic_lane"))),
        ),
        Tool(
            "roster",
            ("list_production_tags", "read_reel_roster"),
            (
                "List all approved lane-to-tag mappings on the reel.",
                "Read the production-role roster in full, with no personal data.",
            ),
            (P(("reel", "transcript_reel")),),
        ),
        Tool(
            "draft",
            ("simulate_speaker_label", "tag_test_transcript"),
            (
                "Apply an evidence-supported roster tag to an offline draft segment.",
                "Simulate replacing a draft excerpt's Unknown label with an approved tag.",
            ),
            (
                P(("reel", "transcript_reel")),
                P(("segment", "excerpt_id")),
                P(("tag", "speaker_label")),
            ),
        ),
    ),
    tasks=(
        Task(
            "review_a",
            (
                (
                    REVIEW,
                    SEGMENT,
                    CUES,
                    TAG,
                    Assistant(
                        (
                            "Use {match.tag} for {segment}: lane {match.lane} covers {excerpt.start}–{excerpt.end} and the roster confirms the tag. No edit made.",
                        )
                    ),
                ),
            ),
            cases((0,)),
        ),
        Task("review_b", ((REVIEW, SEGMENT, CUES, HOLD),), cases((1, 2, 3))),
        Task("review_c", ((REVIEW, SEGMENT, CUES, TAG, UNLISTED),), cases((4,))),
        Task(
            "draft_a",
            (
                (
                    APPLY,
                    SEGMENT,
                    CUES,
                    TAG,
                    Call(
                        "draft",
                        reel="{excerpt.reel}",
                        segment="{excerpt.segment}",
                        tag="{match.tag}",
                    ),
                    Assistant(
                        (
                            "Simulated draft: {result.segment} is now tagged {result.tag}. The original is unchanged.",
                        )
                    ),
                ),
            ),
            cases((0,)),
        ),
        Task("draft_b", ((APPLY, SEGMENT, CUES, HOLD),), cases((1, 2, 3))),
        Task("draft_c", ((APPLY, SEGMENT, CUES, TAG, UNLISTED),), cases((4,))),
        Task(
            "window_evidence",
            (
                (
                    User(
                        (
                            "For {reel}, show the mic activity between {start} and {end}. I'm checking the cue sheet, not asking for speaker names or tags.",
                            "Which mic lanes were active from {start} to {end} on {reel}? No labeling.",
                            "Pull the time-stamped mic cues for {reel}, {start}–{end}; don't consult the roster.",
                        )
                    ),
                    Call("cues", reel="{reel}", start="{start}", end="{end}"),
                    Assistant(
                        (
                            "{start}–{end}: {result.evidence}. Coverage: {result.status}.",
                        )
                    ),
                ),
            ),
            cases((0, 1, 2, 3, 4)),
        ),
        Task(
            "roster_reference",
            (
                (
                    User(
                        (
                            "What's the full list of mic lanes and their approved production roles for {reel}? Don't infer who spoke.",
                            "Read all lane-to-tag assignments for {reel}. I only need the roster.",
                            "Give me the role tags and lanes registered for {reel}, without checking timestamps.",
                        )
                    ),
                    Call("roster", reel="{reel}"),
                    Assistant(("Roster for {reel}: {result}.",)),
                ),
            ),
            cases((0, 1, 2, 3, 4)),
        ),
    ),
)

SIMULATIONS = {
    "segment": (direct_case, read_segment),
    "cues": (direct_case, read_cues),
    "tag": (direct_case, roster_tag),
    "roster": (direct_case, roster_summary),
    "draft": (direct_case, label_draft),
}
