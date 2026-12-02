"""Join fictional catalog timestamps to archived clock-offset evidence."""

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


def _clock(minute):
    return f"{minute // 60:02d}:{minute % 60:02d}"


def _elapsed_choices(start, end, change):
    first_display, last_display, before, after = change
    early, late = first_display - after, last_display - after
    choices = set()
    for start_new in (False, True):
        for end_new in (False, True):
            a = start - (after if start_new else before)
            b = end - (after if end_new else before)
            lo = max(
                early,
                a + 1 if not start_new else early,
                b + 1 if not end_new else early,
            )
            hi = min(late, a if start_new else late, b if end_new else late)
            # Both marks must admit the same reference-clock switch minute.
            if b >= a and lo <= hi:
                choices.add(b - a)
    return sorted(choices)


def _fixtures():
    rng = Random(741936)
    logs, cards, witnesses = {}, {}, {}
    seen_marks, seen_changes, seen_witnesses = set(), set(), set()
    ids = iter(rng.sample(range(1000, 9999), 600))
    while len(logs) < 200:
        start_ref, end_ref = rng.randrange(440, 501), rng.randrange(605, 681)
        shape = rng.randrange(7)
        before = rng.choice((-12, -7, 0, 6, 11))
        delta = rng.choice((-13, -8, 5, 9))
        if shape == 3:
            delta = rng.choice((-13, -8))
        elif shape == 4:
            delta = 9
        elif shape == 5:
            delta = rng.choice((5, 9))
        after = before + delta
        earliest, latest = (
            (start_ref - 30, start_ref - 10),
            (start_ref + 15, end_ref - 15),
            (end_ref + 1, end_ref + 10),
            (end_ref - 8, end_ref + 8),
            (end_ref - 3, end_ref + 6),
            (end_ref, end_ref),
            (start_ref - 4, start_ref + 8),
        )[shape]
        switch = rng.randint(earliest, end_ref if shape == 4 else latest)
        start = start_ref + (before if start_ref < switch else after)
        end = end_ref + (before if end_ref < switch else after)
        if shape == 5:
            # The transcription puts the end mark in the forward jump's skipped minutes.
            end = switch + before + rng.randrange(delta)
        change = (earliest + after, latest + after, before, after)
        witness = start_ref, end_ref + rng.choice((0, 0, 0, -3, 4, 17))
        if (
            (start, end) in seen_marks
            or change in seen_changes
            or witness in seen_witnesses
        ):
            continue
        seen_marks.add((start, end))
        seen_changes.add(change)
        seen_witnesses.add(witness)
        leaf, card, slip = (f"{prefix}{next(ids)}" for prefix in ("L", "O", "D"))
        logs[leaf], cards[card], witnesses[slip] = (
            (start, end, card, slip),
            change,
            witness,
        )
    return logs, cards, witnesses


LOGS, CARDS, WITNESSES = _fixtures()


def _cases(rng, count):
    for leaf in rng.sample(tuple(LOGS), count):
        _, _, card, slip = LOGS[leaf]
        yield {"leaf": leaf, "card": card, "slip": slip}


def _leaf(leaf):
    start, end, card, slip = LOGS[leaf]
    return {
        "marks": f"Displayed, in order: {_clock(start)} → {_clock(end)} (same day)",
        "card": card,
        "slip": slip,
    }


def _card(card):
    early, late, before, after = CARDS[card]
    return {
        "evidence": f"Display = reference + offset ({before:+d} then {after:+d} min). "
        f"The first new-offset displayed minute is in [{_clock(early)}, {_clock(late)}], inclusive."
    }


def _elapsed(leaf, card):
    start, end, linked_card, _ = LOGS[leaf]
    if card != linked_card:
        return {"finding": "This card is not linked to that leaf."}
    choices = _elapsed_choices(start, end, CARDS[card])
    if not choices:
        return {
            "minutes": "none",
            "finding": "Impossible: no one switch can account for both displayed marks.",
        }
    values = ",".join(map(str, choices))
    finding = (
        f"Exactly {values} min."
        if len(choices) == 1
        else f"Supported values: {values} min; bounds {choices[0]}–{choices[-1]} min."
    )
    return {"minutes": values, "finding": finding}


def _witness(slip):
    a, b = WITNESSES[slip]
    return {"minutes": b - a, "reference_marks": f"{_clock(a)} → {_clock(b)}"}


def _compare(slip, minutes):
    a, b = WITNESSES[slip]
    observed = b - a
    if minutes == "none":
        finding = "No supported interval to corroborate."
    else:
        finding = (
            "Slip agrees." if str(observed) in minutes.split(",") else "Slip disagrees."
        )
    return {"observed": observed, "finding": finding}


def _task(task_id, prompts, *calls, reply):
    return Task(task_id, ((User(prompts), *calls, Assistant((reply,))),), _cases)


SCHEMA = Schema(
    id="kiln_log_clock_offset_evidence",
    offer_all_tools=True,
    tools=(
        Tool(
            "leaf",
            ("read_log_leaf", "open_clock_leaf"),
            (
                "Read raw marks and linked evidence IDs.",
                "Find the source times and related archive cards.",
            ),
            (Parameter(("leaf", "page")),),
        ),
        Tool(
            "card",
            ("read_offset_card", "lookup_clock_change"),
            (
                "Read the archived offset change and its window.",
                "Show old and new offsets and their transition evidence.",
            ),
            (Parameter(("card", "offset_ref")),),
        ),
        Tool(
            "elapsed",
            ("derive_clock_elapsed", "bound_corrected_interval"),
            (
                "Calculate supported elapsed minutes from a leaf and its offset card.",
                "Join log marks and offset evidence to bound elapsed time.",
            ),
            (Parameter(("leaf", "page")), Parameter(("card", "offset_ref"))),
        ),
        Tool(
            "witness",
            ("read_interval_slip", "open_duplicate_interval"),
            (
                "Read the independent reference-clock marks and interval.",
                "Get a separate copy's reference times and elapsed minutes.",
            ),
            (Parameter(("slip", "duplicate")),),
        ),
        Tool(
            "compare",
            ("compare_elapsed_slip", "check_interval_witness"),
            (
                "Compare the slip with possible minutes (CSV or 'none').",
                "Check the independent interval against listed values or 'none'.",
            ),
            (
                Parameter(("slip", "duplicate")),
                Parameter(("minutes", "possible_values")),
            ),
        ),
    ),
    tasks=(
        _task(
            "reconstruct",
            (
                "Reconstruct {leaf} using offset card {card}; bound the interval or flag inconsistent marks.",
                "What elapsed times can {leaf} support under {card}, if any?",
                "Use {card} to check elapsed time on {leaf}. Keep all supported values.",
            ),
            Call("elapsed", leaf="{leaf}", card="{card}"),
            reply="{result.finding}",
        ),
        _task(
            "check_reconstruction",
            (
                "For leaf {leaf}, derive elapsed time from the linked offset card and check it against the independent slip.",
                "Open {leaf}, work out the corrected interval, then compare the possible minutes with its duplicate slip.",
                "Please audit {leaf}: reconstruct the interval and tell me whether the linked independent reading fits.",
            ),
            Call("leaf", save_as="source", leaf="{leaf}"),
            Call("elapsed", save_as="derived", leaf="{leaf}", card="{source.card}"),
            Call("compare", slip="{source.slip}", minutes="{derived.minutes}"),
            reply="{derived.finding} Slip {source.slip} says {result.observed} min. {result.finding}",
        ),
        _task(
            "offset_evidence",
            (
                "What does offset card {card} actually say? Don't derive an interval.",
                "Read me the old and new offsets and the switch window on {card}.",
                "I need the clock-change evidence on {card}, not a corrected duration.",
            ),
            Call("card", card="{card}"),
            reply="{result.evidence}",
        ),
        _task(
            "duplicate_only",
            (
                "Read the reference-clock marks and interval on slip {slip}, without checking them.",
                "What times and elapsed minutes did the second copy record on {slip}?",
                "Transcribe {slip}'s reference marks and interval; no reconstruction.",
            ),
            Call("witness", slip="{slip}"),
            reply="Reference marks: {result.reference_marks}. Interval: {result.minutes} min.",
        ),
        _task(
            "hold_catalog_edit",
            (
                "Before I approve any catalog change to {leaf}, show its raw marks and evidence IDs only.",
                "Read {leaf} for a possible correction. I haven't approved an edit: list the marks and links.",
                "Leave {leaf} untouched for now. What times and evidence links are on the leaf?",
            ),
            Call("leaf", leaf="{leaf}"),
            reply="{result.marks}. Offset card {result.card}; independent slip {result.slip}. No catalog change made.",
        ),
    ),
)

SIMULATIONS = {
    "leaf": (direct_case, _leaf),
    "card": (direct_case, _card),
    "elapsed": (direct_case, _elapsed),
    "witness": (direct_case, _witness),
    "compare": (direct_case, _compare),
}
