"""Resolve interleaved newspaper issue claims against independent frame records."""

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


def _fixtures():
    rng = Random(31214)
    records = {}
    for serial in rng.sample(range(10000, 99999), 832):
        start = rng.randrange(14, 270)
        frames = tuple(str(start + i) for i in range(4))
        early, late, stray = (f"I{n}" for n in rng.sample(range(12, 99), 3))
        a, b = rng.sample(tuple("KLMNPRS"), 2)
        markers = {frame: (a, b, a, b)[i] for i, frame in enumerate(frames)}
        target = rng.choice(frames)
        owner = {a: early, b: late}[markers[target]]
        other = late if owner == early else early
        first = rng.choice((owner, owner, stray))
        claims = tuple(rng.sample([first, other, rng.choice((first, other))], 3))
        survey = rng.choice((owner, owner, other, None))
        records[f"J{serial}"] = (target, markers, {a: early, b: late}, claims, survey)
    return records


REELS = _fixtures()


def _claims(reel, frame):
    target, _, _, claims, _ = REELS[reel]
    return {"claims": ", ".join(claims) if frame == target else "none"}


def _marker(reel, frame):
    _, frames, issues, _, _ = REELS[reel]
    mark = frames.get(frame)
    return {"mark": mark or "none", "issue": issues.get(mark, "unreadable")}


def _survey(reel, frame):
    target, _, _, _, survey = REELS[reel]
    return {"issue": (survey if frame == target else None) or "unreadable"}


def _sequence(reel):
    _, frames, issues, _, _ = REELS[reel]
    return {
        "order": ", ".join(f"{frame}:{issues[mark]}" for frame, mark in frames.items())
    }


def _bind(reel, frame, issue):
    target, frames, issues, claims, survey = REELS[reel]
    accepted = (
        frame == target
        and issues[frames[target]] == issue == survey
        and issue in claims
    )
    return {"status": "filed" if accepted else "not filed"}


def _state(reel):
    frame = REELS[reel][0]
    marker, survey = _marker(reel, frame)["issue"], _survey(reel, frame)["issue"]
    if survey == "unreadable":
        return "unclear"
    if marker != survey:
        return "conflict"
    return "match" if marker in REELS[reel][3] else "unclaimed"


def _cases(rng, count, *, state=None):
    pool = [reel for reel in REELS if state is None or _state(reel) == state]
    for reel in rng.choices(pool, k=count):
        yield {"reel": reel, "frame": REELS[reel][0]}


OWNER = User(
    (
        "Reel {reel}, frame {frame}: settle the issue claims. File only an indexed claimant supported by both the frame marker and independent survey.",
        "Which issue owns frame {frame} on {reel}? Record a claimant only if the marker and independent survey both name it.",
        "Resolve the duplicate claims for {reel} frame {frame}. You may file an owner only if both archival readings agree on an issue listed in the claims.",
    )
)


def _ownership(state, answer):
    trace = (
        OWNER,
        Call("claims", reel="{reel}", frame="{frame}", save_as="index"),
        Call("marker", reel="{reel}", frame="{frame}", save_as="stamp"),
        Call("survey", reel="{reel}", frame="{frame}", save_as="log"),
    )
    if state == "match":
        trace += (Call("bind", reel="{reel}", frame="{frame}", issue="{stamp.issue}"),)
    return Task(state, (trace + (Assistant((answer,)),),), partial(_cases, state=state))


def _read(name, variants, answer, **args):
    return Task(
        name, ((User(variants), Call(name, **args), Assistant((answer,))),), _cases
    )


REEL = Parameter(("reel", "reel_ref"))
FRAME = Parameter(("frame", "frame_no"))
ISSUE = Parameter(("issue", "issue_ref"))
SCHEMA = Schema(
    "library_microfilm_frame_issue_interleave",
    (
        Tool(
            "claims",
            ("frame_claims", "index_claimants"),
            (
                "List raw issue claims, keeping duplicates.",
                "Read every indexed owner claim for a frame.",
            ),
            (REEL, FRAME),
        ),
        Tool(
            "marker",
            ("read_issue_mark", "frame_stamp"),
            (
                "Read the frame mark and its issue key.",
                "Look up a frame's archival marker and mapped issue.",
            ),
            (REEL, FRAME),
        ),
        Tool(
            "survey",
            ("survey_owner", "frame_witness"),
            (
                "Read the independently logged issue on a frame.",
                "Fetch a frame's issue from the separate survey.",
            ),
            (REEL, FRAME),
        ),
        Tool(
            "sequence",
            ("reel_order", "issue_run"),
            (
                "List issue marks in reel frame order.",
                "Show the physical sequence of marked issues.",
            ),
            (REEL,),
        ),
        Tool(
            "bind",
            ("file_frame_owner", "record_issue_link"),
            (
                "File an indexed claimant confirmed by the marker and survey.",
                "Save a frame link for a corroborated issue claim.",
            ),
            (REEL, FRAME, ISSUE),
        ),
    ),
    (
        _ownership(
            "match",
            "The marker and survey name {stamp.issue}; repeated index claims count only once. Owner link: {result.status}.",
        ),
        _ownership(
            "unclaimed",
            "The marker and survey both name {stamp.issue}, but the index claims are {index.claims}. I didn't file an owner.",
        ),
        _ownership(
            "unclear",
            "The marker names {stamp.issue}, but the survey is unreadable. Duplicate claims don't corroborate it. I didn't file an owner.",
        ),
        _ownership(
            "conflict",
            "The marker names {stamp.issue}; the survey names {log.issue}. I didn't file an owner.",
        ),
        _read(
            "claims",
            (
                "Give me the raw issue claims for {reel} frame {frame}; retain duplicates.",
                "Which issue claims did the index log for frame {frame} of {reel}? Don't reconcile.",
                "Transcribe all indexed owners for {reel}/{frame}, repeated entries included.",
            ),
            "Index claims: {result.claims}.",
            reel="{reel}",
            frame="{frame}",
        ),
        _read(
            "marker",
            (
                "Transcribe the issue mark on {reel} frame {frame} and give its issue key.",
                "For {reel}/{frame}, read the marker itself and its mapped issue; don't reconcile the owner.",
                "What archival mark is on frame {frame} of {reel}, and which issue does the marker table map it to?",
            ),
            "Marker {result.mark} maps to {result.issue}.",
            reel="{reel}",
            frame="{frame}",
        ),
        _read(
            "survey",
            (
                "What does the independent survey list for {reel} frame {frame}?",
                "Read the survey's issue attribution for frame {frame} on {reel}.",
                "Use just the separate frame survey for {reel}/{frame}. Which issue does it name?",
            ),
            "Survey entry: {result.issue}.",
            reel="{reel}",
            frame="{frame}",
        ),
        _read(
            "sequence",
            (
                "Show me the sequence of marked issues on reel {reel}.",
                "List the issue markers' owners in physical frame order for {reel}.",
                "How do issues alternate on reel {reel}? Give me the marked frames in order.",
            ),
            "Frame:issue, in reel order: {result.order}.",
            reel="{reel}",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("claims", _claims),
        ("marker", _marker),
        ("survey", _survey),
        ("sequence", _sequence),
        ("bind", _bind),
    )
}
