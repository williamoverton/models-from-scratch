"""Distinguish credible negative room-tone evidence from incomplete monitoring."""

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


def _span(start, end):
    return f"{start}–{end}s"


def _files():
    rng = Random(272638)
    for number in rng.sample(range(1000, 10000), 480):
        start = rng.randrange(10, 80)
        end = start + rng.randrange(6, 15)
        claim = {"window": _span(start, end), "label": "tone present"}
        clock_shift = rng.randint(-8, 8)
        offset = clock_shift if rng.randrange(5) else None
        monitor_start = start + rng.randint(-5, 3) - clock_shift
        monitor_end = end + rng.randint(-3, 5) - clock_shift
        coverage = rng.choice(
            ("continuous", "continuous", "continuous", "gapped", "none")
        )
        heard = (
            rng.choice(("quiet", "quiet", "tone"))
            if coverage != "none"
            else "no sample"
        )
        detection = rng.randint(monitor_start, monitor_end) if heard == "tone" else None
        monitor_reading = f"tone at {detection}s" if detection is not None else heard
        raw = {
            "monitor": _span(monitor_start, monitor_end)
            if coverage != "none"
            else "none",
            "offset": "unknown" if offset is None else f"{offset:+d}s",
            "coverage": coverage,
            "heard": monitor_reading,
        }
        aligned = (
            None
            if offset is None or coverage == "none"
            else (monitor_start + offset, monitor_end + offset)
        )
        adequate = (
            aligned is not None
            and coverage == "continuous"
            and aligned[0] <= start
            and aligned[1] >= end
        )
        assessment = {
            "claim": claim["window"],
            "aligned": _span(*aligned) if aligned is not None else "not established",
            "coverage": coverage,
            "finding": "contradiction"
            if adequate and heard == "quiet"
            else "inconclusive",
        }
        if offset is not None and detection is not None:
            tone_time = detection + offset
            finding = (
                "supports claim" if start <= tone_time <= end else "tone outside claim"
            )
            assessment.update(finding=finding, tone_at=f"{tone_time}s")
        backup = {
            "ref": f"Q{rng.randrange(10000, 90000)}",
            "finding": rng.choice(
                ("quiet throughout", "tone detected", "partial coverage")
            ),
        }
        yield (
            f"room-{number}",
            (
                rng.choice(
                    ("reading nook", "ceramics studio", "garden shop", "rehearsal room")
                ),
                claim,
                raw,
                assessment,
                backup,
            ),
        )


FILES = dict(_files())


def _claim(entry):
    return FILES[entry][1]


def _monitor(entry):
    return FILES[entry][2]


def _assess(entry):
    return FILES[entry][3]


def _review(entry):
    return {"window": FILES[entry][1]["window"], **FILES[entry][4]}


def _flag(entry, review):
    if (
        _assess(entry)["finding"] == "contradiction"
        and _review(entry)["finding"] == "quiet throughout"
        and review == _review(entry)["ref"]
    ):
        return {"flag": "tone label contradicted"}
    return {"flag": "not filed"}


def _outcome(entry):
    finding = _assess(entry)["finding"]
    if finding != "contradiction":
        return finding
    return _review(entry)["finding"]


def _cases(rng, count, *, outcome=None):
    pool = [entry for entry in FILES if outcome is None or _outcome(entry) == outcome]
    for entry in rng.choices(pool, k=count):
        yield {"entry": entry, "place": FILES[entry][0]}


ENTRY = Parameter(("entry", "archive_id"))
ASSESS = Call("assess", entry="{entry}", save_as="assessment")
REVIEW = Call("review", entry="{entry}", save_as="review")
AUDIT = User(
    (
        "Audit the tone-present label on {entry} ({place}). File a contradiction only if the aligned monitor covers the full claim continuously and the independent review confirms quiet throughout.",
        "Check {entry} for false room-tone metadata. Flag only with full aligned monitor coverage showing quiet and a separate review agreeing; otherwise explain why not.",
        "For {entry} ({place}), mark the tone label contradicted only on continuous, aligned coverage plus matching independent quiet evidence. Do not flag mere missing observations.",
    )
)


def _conditional(outcome):
    trace = (AUDIT, ASSESS)
    if outcome == "inconclusive":
        reply = "No flag. Full continuous coverage of {assessment.claim} is not established: aligned window {assessment.aligned}, coverage {assessment.coverage}."
    elif outcome == "supports claim":
        reply = "No flag. The monitor puts audible tone at clip time {assessment.tone_at}, within the claimed {assessment.claim} window."
    elif outcome == "tone outside claim":
        reply = "No flag. The detection at clip time {assessment.tone_at} falls outside {assessment.claim} and does not establish quiet within it."
    else:
        trace += (REVIEW,)
        if outcome == "quiet throughout":
            trace += (Call("flag", entry="{entry}", review="{review.ref}"),)
            reply = "Flag filed: {result.flag}. Both records show quiet throughout {assessment.claim}."
        else:
            reply = "No flag. The aligned monitor shows quiet, but independent review reports {review.finding} for {review.window}."
    return Task(
        outcome.replace(" ", "_"),
        (trace + (Assistant((reply,)),),),
        partial(_cases, outcome=outcome),
    )


SCHEMA = Schema(
    id="sound_catalog_room_tone_negative_evidence",
    tools=(
        Tool(
            "claim",
            ("read_tone_label", "lookup_tone_claim"),
            (
                "Read the archived room-tone claim and clip-time window.",
                "Show the catalog label and its stated interval.",
            ),
            (ENTRY,),
        ),
        Tool(
            "monitor",
            ("read_monitor_log", "raw_tone_samples"),
            (
                "Read monitor timestamps, coverage and offset to clip time.",
                "Show unaligned monitor observations and clock offset.",
            ),
            (ENTRY,),
        ),
        Tool(
            "assess",
            ("assess_tone_evidence", "align_monitor_claim"),
            (
                "Compare primary monitor coverage and sound to the claim in clip time.",
                "Evaluate the tone label against aligned monitor evidence.",
            ),
            (ENTRY,),
        ),
        Tool(
            "review",
            ("read_independent_review", "lookup_second_listen"),
            (
                "Read a separate review of the exact claimed interval.",
                "Get the independent listening finding and reference.",
            ),
            (ENTRY,),
        ),
        Tool(
            "flag",
            ("flag_tone_contradiction", "record_false_tone_label"),
            (
                "File a corroborated tone-label contradiction with its review reference.",
                "Mark disproven tone metadata with independent review evidence.",
            ),
            (ENTRY, Parameter(("review", "review_ref"))),
        ),
    ),
    tasks=(
        Task(
            "archived_claim",
            (
                (
                    User(
                        (
                            "What does the catalog actually claim for {entry} ({place}), and for which clip interval?",
                            "Read me the room-tone label and its stated window on {entry}; no listening assessment.",
                            "I want the original metadata for {entry}: tone label and interval only.",
                        )
                    ),
                    Call("claim", entry="{entry}"),
                    Assistant(("{result.window}: {result.label}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "raw_monitor",
            (
                (
                    User(
                        (
                            "Show the raw monitor observations for {entry}, in monitor time with the offset.",
                            "Pull the unaligned sample log for {entry} ({place}), including its coverage and clock offset.",
                            "For {entry}, give me the monitor window, what was heard, coverage and the offset to clip time.",
                        )
                    ),
                    Call("monitor", entry="{entry}"),
                    Assistant(
                        (
                            "Monitor window {result.monitor}; offset {result.offset}; coverage {result.coverage}; heard {result.heard}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "independent_listen",
            (
                (
                    User(
                        (
                            "What does the separate listening review of {entry} ({place}) say?",
                            "Read the second review for {entry}, not the primary monitor log.",
                            "Look up the independent listening note for {entry} and give me its reference, window and finding.",
                        )
                    ),
                    Call("review", entry="{entry}"),
                    Assistant(("{result.ref}, {result.window}: {result.finding}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "primary_assessment",
            (
                (
                    User(
                        (
                            "Does the primary monitor support the tone label on {entry} once aligned? No independent review or changes.",
                            "For {entry} ({place}), assess the label against aligned monitor coverage only.",
                            "Compare claim time with the primary monitor for {entry}. I want the evidence assessment, not a catalog flag.",
                        )
                    ),
                    ASSESS,
                    Assistant(
                        (
                            "Claim {assessment.claim}; aligned monitor {assessment.aligned} ({assessment.coverage}). Finding: {assessment.finding}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        *(
            _conditional(outcome)
            for outcome in (
                "inconclusive",
                "supports claim",
                "tone outside claim",
                "quiet throughout",
                "tone detected",
                "partial coverage",
            )
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("claim", _claim),
        ("monitor", _monitor),
        ("assess", _assess),
        ("review", _review),
        ("flag", _flag),
    )
}
