"""Record fictional nonverbal annotations only when two explicit cues support the same link."""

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
    rng = Random(37227)
    events, receipts = {}, {}
    pools = {
        mode: []
        for mode in (
            "match",
            "overlap",
            "other_target",
            "other_time",
            "missing_witness",
        )
    }
    ids = rng.sample(range(1000, 9000), 650)
    utterances = iter(rng.sample(range(1000, 9000), 2 * len(ids)))
    for event_id, receipt_id in zip(ids, rng.sample(range(1000, 9000), len(ids))):
        event, receipt = f"N{event_id}", f"B{receipt_id}"
        u1, u2 = (f"U{next(utterances)}" for _ in range(2))
        a, b = rng.sample(("Tess", "Oli", "Meg", "Sol", "Vic", "Roz"), 2)
        targets = (
            (f"speaker:{a}", f"speaker:{b}")
            if rng.choice((True, False))
            else (f"turn:{u1}", f"turn:{u2}")
        )
        mode = rng.choice(tuple(pools))
        marked = rng.randrange(2)
        target = None if mode == "overlap" else targets[marked]
        witness = {
            "match": targets[marked],
            "overlap": targets[marked],
            "other_target": targets[1 - marked],
            "other_time": targets[marked],
            "missing_witness": None,
        }[mode]
        base = rng.randint(8, 70)
        start = base + rng.randint(3, 4)
        end = start + rng.randint(2, 3)
        cue_bounds = (start, end)
        witness_bounds = (
            (end + 1, end + 2)
            if mode == "other_time"
            else (start + rng.randint(0, 1), end + rng.randint(0, 1))
        )
        lanes = f"{u1} {a} {base}–{base + 11} s; {u2} {b} {base + 2}–{base + 12} s"
        sound = rng.choice(("laugh", "tap", "breath", "chair scrape", "hand clap"))
        events[event] = (
            sound,
            cue_bounds,
            target,
            witness_bounds,
            witness,
            lanes,
            receipt,
            targets,
        )
        if (
            target is not None
            and target == witness
            and max(start, witness_bounds[0]) <= min(end, witness_bounds[1])
        ):
            receipts[receipt] = (
                event,
                target,
                (max(start, witness_bounds[0]), min(end, witness_bounds[1])),
            )
        pools[mode].append(event)
    return events, receipts, pools


EVENTS, RECEIPTS, POOLS = _fixtures()


def _window(bounds):
    return f"{bounds[0]}–{bounds[1]} s"


def _event(event):
    sound, bounds, target, _, _, _, _, _ = EVENTS[event]
    return {"sound": sound, "time": _window(bounds), "tag": target or "no explicit tag"}


def _witness(event):
    _, _, _, bounds, target, _, _, _ = EVENTS[event]
    return {
        "record": "no witness entry"
        if target is None
        else f"{target} at {_window(bounds)}"
    }


def _overlap(event):
    return {"lanes": EVENTS[event][5]}


def _proof(event, target):
    _, bounds, cue, other, witness, _, receipt, _ = EVENTS[event]
    if cue != target:
        return {"finding": "the event log does not explicitly tag that target"}
    if witness is None:
        return {"finding": "no independent witness entry"}
    if witness != target:
        return {"finding": f"witness marks {witness}, not {target}"}
    low, high = max(bounds[0], other[0]), min(bounds[1], other[1])
    if low > high:
        return {
            "finding": f"witness window {_window(other)} and event window {_window(bounds)} do not intersect"
        }
    return {
        "finding": f"both records explicitly match {target} at {_window((low, high))}",
        "receipt": receipt,
    }


def _attach(receipt):
    event, target, bounds = RECEIPTS[receipt]
    return {"annotation": f"{event} to {target} at {_window(bounds)}"}


def _cases(rng, count, *, modes):
    pool = [event for mode in modes for event in POOLS[mode]]
    for _ in range(count):
        event = rng.choice(pool)
        yield {"event": event, "target": rng.choice(EVENTS[event][7])}


def _task(id, prompt, calls, reply, *modes):
    return Task(
        id,
        ((prompt, *calls, Assistant((reply,))),),
        partial(_cases, modes=modes or tuple(POOLS)),
    )


BIND = User(
    (
        "Attach event {event} only if the event log and the independent witness explicitly match the same speaker or turn and share a time window.",
        "Please bind {event} with corroborated timing and attribution only. Leave overlapping voices unresolved if the records don't match.",
        "For {event}, write an annotation only when both sources mark the same explicit target and their time bounds intersect.",
    )
)
READ = Call("event", event="{event}", save_as="cue")
PROOF = Call("proof", event="{event}", target="{cue.tag}", save_as="proof")
EVENT = Parameter(("event", "sound_id"))
TARGET = Parameter(("target", "tag_to_check"))
SCHEMA = Schema(
    id="walking_story_transcript_nonverbal_event_binding",
    offer_all_tools=True,
    tools=(
        Tool(
            "event",
            ("read_event_cue", "sound_mark"),
            (
                "Read sound class, time bounds and explicit tag from the event log.",
                "Find an event's logged window and proposed attribution.",
            ),
            (EVENT,),
        ),
        Tool(
            "witness",
            ("read_witness_mark", "witness_record"),
            (
                "Read the independent witness note without comparing records.",
                "Get the witness's target and time for an event.",
            ),
            (EVENT,),
        ),
        Tool(
            "overlap",
            ("overlapping_turns", "active_voice_lanes"),
            (
                "List concurrent speaker and turn spans; no attribution.",
                "Show who speaks over an event's window.",
            ),
            (EVENT,),
        ),
        Tool(
            "proof",
            ("verify_sound_binding", "compare_sound_marks"),
            (
                "Check explicit log and witness tags and their window intersection; issue a receipt only when supported.",
                "Corroborate an event target and shared time bounds.",
            ),
            (EVENT, TARGET),
        ),
        Tool(
            "attach",
            ("attach_sound_event", "write_sound_binding"),
            (
                "Write a fictional transcript annotation from a verified receipt.",
                "Attach the verified event, target and shared time window.",
            ),
            (Parameter(("receipt", "binding_receipt")),),
        ),
    ),
    tasks=(
        _task(
            "bind_matched",
            BIND,
            (READ, PROOF, Call("attach", receipt="{proof.receipt}")),
            "Attached {result.annotation}.",
            "match",
        ),
        _task(
            "bind_unresolved_overlap",
            BIND,
            (READ, Call("overlap", event="{event}")),
            "Left unattached. The event is at {cue.time} with no explicit log tag; overlapping turns do not establish attribution.",
            "overlap",
        ),
        _task(
            "bind_failed_verification",
            BIND,
            (READ, PROOF),
            "Left unattached: {proof.finding}.",
            "other_target",
            "other_time",
            "missing_witness",
        ),
        _task(
            "event_timing_only",
            User(
                (
                    "What sound and time window does the event log show for {event}? Don't attach anything.",
                    "Read just the log's event timing and class for {event}.",
                    "Give me the logged label and time bounds for {event}, no link.",
                )
            ),
            (READ,),
            "The log marks a {cue.sound} at {cue.time}.",
        ),
        _task(
            "witness_only",
            User(
                (
                    "Read the independent witness mark for {event}, without cross-checking it.",
                    "What did the witness log for {event}? No edits.",
                    "For {event}, show the witness's own target and timing if present.",
                )
            ),
            (Call("witness", event="{event}"),),
            "Witness: {result.record}.",
        ),
        _task(
            "overlap_only",
            User(
                (
                    "Which turns overlap {event}? List speakers but don't assign the sound.",
                    "Read the voice lanes around {event}; I only want concurrent turns.",
                    "Who is talking across the window of {event}, regardless of who made the sound?",
                )
            ),
            (Call("overlap", event="{event}"),),
            "Overlapping turns: {result.lanes}.",
        ),
        _task(
            "verify_proposal_only",
            User(
                (
                    "Check if {event} is explicitly corroborated at {target}, including timing. Don't write the link.",
                    "Do the two records support {target} for {event} at a shared time? Read only.",
                    "Audit proposed pair {event} and {target} against both marks; don't attach it.",
                )
            ),
            (Call("proof", event="{event}", target="{target}"),),
            "Check: {result.finding}. No changes made.",
        ),
    ),
)
SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("event", _event),
        ("witness", _witness),
        ("overlap", _overlap),
        ("proof", _proof),
        ("attach", _attach),
    )
}
