"""Evaluate draft speaker transitions without editing a seminar timetable."""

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


def _agendas():
    rng = Random(83251)
    talks = ("Reeds", "Clay", "Bridges", "Glass", "Maps", "Orbits", "Seeds", "Paper")
    for number in rng.sample(range(10000, 99999), 320):
        titles = rng.sample(talks, 5)
        first_start = rng.randrange(540, 601, 5)
        starts = (
            first_start,
            first_start + 25,
            first_start + 45,
            first_start + 10,
            first_start + 40,
        )
        lengths = tuple(rng.choice((15, 20, 25, 30)) for _ in titles)
        rooms = ("A", rng.choice(("A", "B")), "B", "C", rng.choice(("C", "D")))
        primary, guest, other = rng.sample(("Lee", "Diaz", "Ives", "Rao", "Hart"), 3)
        people = (primary, primary, primary, guest, rng.choice((guest, guest, other)))
        rows = list(zip(titles, starts, lengths, rooms, people))
        anchor = rows[1]
        rng.shuffle(rows)
        shift = rng.choice((-5, 5))
        draft = tuple(
            (talk, start + shift, duration, room, speaker)
            if talk == anchor[0]
            else (talk, start, duration, room, speaker)
            for talk, start, duration, room, speaker in rows
        )
        same, cross = rng.choice((0, 5, 10)), rng.choice((5, 10, 15))
        observed = starts[1] + rng.choice((-5, 0, 0, 0, 5))
        yield (
            f"T{number}",
            (
                {"filed": tuple(rows), "alternate": draft},
                same,
                cross,
                anchor[0],
                observed,
            ),
        )


AGENDAS = dict(_agendas())


def _clock(minutes):
    hour, minute = divmod(minutes, 60)
    return f"{hour:02}:{minute:02}"


def _timetable(agenda, candidate):
    candidates, _, _, anchor, _ = AGENDAS[agenda]
    rows = candidates[candidate]
    summary = "; ".join(
        f"{talk} {_clock(start)} +{duration}m {room} ({speaker})"
        for talk, start, duration, room, speaker in rows
    )
    anchor_start = next(row[1] for row in rows if row[0] == anchor)
    return {"slots": summary, "anchor": anchor, "start": _clock(anchor_start)}


def _rule(agenda):
    _, same, cross, _, _ = AGENDAS[agenda]
    return {"same": same, "cross": cross}


def _gaps(agenda, candidate):
    rows = AGENDAS[agenda][0][candidate]
    speakers = {}
    for row in rows:
        speakers.setdefault(row[4], []).append(row)
    result = []
    for slots in speakers.values():
        slots.sort(key=lambda row: row[1])
        for left, right in zip(slots, slots[1:]):
            gap = right[1] - left[1] - left[2]
            result.append((f"{left[0]}→{right[0]}", gap, left[3] == right[3]))
    return result


def _clearances(agenda, candidate):
    return {
        "gaps": "; ".join(
            f"{pair}: {gap}m ({'same' if same else 'different'} room)"
            for pair, gap, same in _gaps(agenda, candidate)
        )
    }


def _assess(agenda, candidate, same_room, cross_room):
    findings = []
    for pair, gap, same in _gaps(agenda, candidate):
        minimum = int(same_room if same else cross_room)
        status = (
            "overlap"
            if gap < 0
            else "short"
            if gap < minimum
            else "exact"
            if gap == minimum
            else "passes"
        )
        findings.append(f"{pair}: {gap}m vs {minimum}m ({status})")
    return {"findings": "; ".join(findings)}


def _diary(agenda, session, filed_start):
    _, _, _, anchor, observed = AGENDAS[agenda]
    if session != anchor:
        return {"finding": f"No diary entry for {session}"}
    actual = _clock(observed)
    return {
        "finding": f"{session}: filed {filed_start}, diary {actual} ({'agree' if filed_start == actual else 'differ'})"
    }


def _cases(rng, count):
    for agenda in rng.sample(list(AGENDAS), count):
        _, _, _, anchor, _ = AGENDAS[agenda]
        yield {
            "agenda": agenda,
            "candidate": rng.choice(("filed", "alternate")),
            "anchor": anchor,
            "same": str(rng.choice((0, 5, 10))),
            "cross": str(rng.choice((5, 10, 15))),
        }


KEY = Parameter(("agenda", "timetable_id"))
CANDIDATE = Parameter(("candidate", "draft_name"))
TIMETABLE = Call("timetable", agenda="{agenda}", candidate="{candidate}")
RULE = Call("rule", agenda="{agenda}", save_as="policy")

SCHEMA = Schema(
    "seminar_timetable_speaker_transition_constraints",
    (
        Tool(
            "timetable",
            ("read_candidate_timetable", "get_draft_sessions"),
            (
                "Read a draft's starts, durations, rooms and speakers.",
                "List sessions for the filed or alternate draft.",
            ),
            (KEY, CANDIDATE),
        ),
        Tool(
            "rule",
            ("read_speaker_transition_rule", "get_room_change_minima"),
            (
                "Read the agenda's minimum same-room and cross-room gaps.",
                "Look up both filed speaker transition minima.",
            ),
            (KEY,),
        ),
        Tool(
            "gap",
            ("measure_speaker_gaps", "list_signed_clearances"),
            (
                "Measure signed end-to-start gaps for consecutive talks by the same speaker.",
                "Report raw speaker gaps without applying a rule.",
            ),
            (KEY, CANDIDATE),
        ),
        Tool(
            "assess",
            ("assess_speaker_transitions", "test_draft_clearances"),
            (
                "Evaluate same-speaker gaps using supplied minima in minutes, without edits.",
                "Compare draft transitions with supplied same-room and cross-room minima.",
            ),
            (
                KEY,
                CANDIDATE,
                Parameter(("same_room", "same_min")),
                Parameter(("cross_room", "cross_min")),
            ),
        ),
        Tool(
            "diary",
            ("compare_room_diary", "verify_filed_session_start"),
            (
                "Compare a filed start with the independent room diary.",
                "Reconcile a filed time against the room steward's entry.",
            ),
            (
                KEY,
                Parameter(("session", "talk")),
                Parameter(("filed_start", "printed_start")),
            ),
        ),
    ),
    (
        Task(
            "draft_details",
            (
                (
                    User(
                        (
                            "Read {agenda}'s {candidate} candidate with rooms, durations and speakers; don't evaluate it.",
                            "What sessions and times are in the {candidate} draft of {agenda}? Include rooms and speakers.",
                            "Show the starts, lengths, rooms and speakers in {agenda}'s {candidate} timetable.",
                        )
                    ),
                    TIMETABLE,
                    Assistant(("{result.slots}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "rule_lookup",
            (
                (
                    User(
                        (
                            "What are the booked same-room and room-change transition minima for {agenda}?",
                            "Read the transition rule for {agenda}. I'm not choosing a draft yet.",
                            "For {agenda}, give me the filed speaker buffer rule only, for same and different rooms.",
                        )
                    ),
                    RULE,
                    Assistant(
                        ("Same room: {policy.same}m. Different room: {policy.cross}m.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "raw_gaps",
            (
                (
                    User(
                        (
                            "Give the raw same-speaker gaps in {agenda}'s {candidate} draft; do not apply the policy.",
                            "In {agenda}, measure signed clearances in the {candidate} candidate. I haven't chosen a rule yet.",
                            "For the {candidate} draft at {agenda}, how many minutes separate each speaker's consecutive slots? Include overlaps.",
                        )
                    ),
                    Call("gap", agenda="{agenda}", candidate="{candidate}"),
                    Assistant(("{result.gaps}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "hypothetical_rule",
            (
                (
                    User(
                        (
                            "Test {agenda}'s {candidate} draft with {same}m in the same room and {cross}m across rooms. No edits.",
                            "Would the {candidate} candidate for {agenda} work with minima of {same}m same-room and {cross}m different-room?",
                            "For {agenda}, preview the {candidate} draft under {same}m same-room and {cross}m cross-room limits, not the filed rule.",
                        )
                    ),
                    Call(
                        "assess",
                        agenda="{agenda}",
                        candidate="{candidate}",
                        same_room="{same}",
                        cross_room="{cross}",
                    ),
                    Assistant(("{result.findings}. This is an evaluation only.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "filed_rule_on_candidate",
            (
                (
                    User(
                        (
                            "Apply the filed transition rule to the {candidate} draft of {agenda}; leave the timetable alone.",
                            "For {agenda}, check the {candidate} candidate against its actual same-room and room-change rules.",
                            "Evaluate same-speaker clearances on {agenda}'s {candidate} timetable using the rule on file. Don't reschedule.",
                        )
                    ),
                    RULE,
                    Call(
                        "assess",
                        agenda="{agenda}",
                        candidate="{candidate}",
                        same_room="{policy.same}",
                        cross_room="{policy.cross}",
                    ),
                    Assistant(("{result.findings}. No timetable changes.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "time_verification",
            (
                (
                    User(
                        (
                            "Compare the filed start of {anchor} in {agenda} with the room diary.",
                            "Does the diary confirm the filed timing of {anchor} at {agenda}? Don't correct either source.",
                            "For {agenda}, verify {anchor}'s filed slot against the room steward's start record.",
                        )
                    ),
                    Call(
                        "timetable",
                        agenda="{agenda}",
                        candidate="filed",
                        save_as="filed",
                    ),
                    Call(
                        "diary",
                        agenda="{agenda}",
                        session="{filed.anchor}",
                        filed_start="{filed.start}",
                    ),
                    Assistant(("{result.finding}. Neither record was edited.",)),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = dict(
    (key, (direct_case, resolve))
    for key, resolve in (
        ("timetable", _timetable),
        ("rule", _rule),
        ("gap", _clearances),
        ("assess", _assess),
        ("diary", _diary),
    )
)
