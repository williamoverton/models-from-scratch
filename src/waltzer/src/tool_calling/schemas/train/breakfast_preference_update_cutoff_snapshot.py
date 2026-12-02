"""Read fictional breakfast preference updates and audit a fixed-cutoff snapshot."""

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


def _scoped(updates, scope):
    for row in updates.split(";"):
        key, rest = row.split("@")
        if key == scope:
            stamp, choice = rest.split("=")
            yield (None if stamp == "?" else int(stamp)), choice


def _show(rows):
    return (
        "/".join(
            f"{'?' if stamp is None else stamp}={choice}" for stamp, choice in rows
        )
        or "-"
    )


def _read_scope(updates, scope):
    return {"entries": _show(_scoped(updates, scope))}


def _partition(updates, scope, cutoff):
    eligible, late, undated = [], [], []
    for stamp, choice in _scoped(updates, scope):
        row = (stamp, choice)
        if stamp is None:
            undated.append(row)
        elif stamp > int(cutoff):
            late.append(row)
        else:
            eligible.append(row)
    return eligible, late, undated


def _timing(updates, scope, cutoff):
    eligible, late, undated = _partition(updates, scope, cutoff)
    return {"eligible": _show(eligible), "late": _show(late), "undated": _show(undated)}


def _snapshot(updates, scope, cutoff):
    eligible, late, undated = _partition(updates, scope, cutoff)
    winner = max(eligible, key=lambda row: row[0]) if eligible else None
    return {
        "entry": _show((winner,)) if winner else "none",
        "late": len(late),
        "undated": len(undated),
    }


def _read_card(card):
    if card == "?":
        note = "card is blank"
    elif card == "none":
        note = "card explicitly records no choice"
    elif card.startswith("?="):
        note = "card lacks a source minute"
    else:
        note = "card records a dated choice"
    return {"entry": card, "note": note}


def _compare(expected, entry):
    if entry == "?":
        return {"finding": "a blank card does not establish agreement"}
    if expected == entry:
        return {"finding": "the card agrees with the cutoff selection"}
    expected_drink = expected.partition("=")[2]
    stamp, _, observed_drink = entry.partition("=")
    if observed_drink and observed_drink == expected_drink:
        if stamp == "?":
            return {"finding": "the drink matches, but the card lacks a source minute"}
        return {"finding": "the drink matches, but the card cites the wrong minute"}
    return {"finding": "the card disagrees with the cutoff selection"}


def _cases(rng, count):
    for _ in range(count):
        guest, other = rng.sample(
            ("Ada", "Bea", "Cal", "Dev", "Eli", "Fay", "Gus", "Ivy"), 2
        )
        breakfast, other_service = rng.sample(("Hall", "Deck", "Nook", "Loft"), 2)
        scope = f"{guest}/{breakfast}"
        cutoff = rng.randint(12, 42)
        old, recent, future, unknown, wrong_person, wrong_service = rng.sample(
            ("tea", "milk", "juice", "coffee", "water", "cocoa", "cider"),
            6,
        )
        rows = [
            f"{other}/{breakfast}@{cutoff}={wrong_person}",
            f"{guest}/{other_service}@{cutoff}={wrong_service}",
        ]
        pattern = rng.randrange(6)
        old_minute = cutoff - rng.randint(7, 10)
        recent_minute = cutoff - rng.randint(1, 4) if pattern == 1 else cutoff
        future_minute = cutoff + rng.randint(1, 6)
        if rng.randrange(3) == 0:
            old = recent  # Reaffirmations can leave the drink unchanged but move its source minute.
        if pattern in (0, 1, 4):
            rows.append(f"{scope}@{old_minute}={old}")
        if pattern in (0, 1, 2):
            rows.append(f"{scope}@{recent_minute}={recent}")
        if pattern != 4:
            rows.append(f"{scope}@{future_minute}={future}")
        if pattern != 2:
            rows.append(f"{scope}@?={unknown}")
        rng.shuffle(rows)
        # A separate transcription can be current, stale, premature, undated, blank, or out of scope.
        older = f"{old_minute}={old}"
        entered = (
            f"{recent_minute}={recent}"
            if pattern in (0, 1, 2)
            else older
            if pattern == 4
            else "none"
        )
        card = rng.choice(
            (
                entered,
                entered,
                older,
                f"{future_minute}={future}",
                f"{cutoff}={wrong_person}",
                f"?={recent}",
                "?",
                "none",
            )
        )
        yield dict(scope=scope, cutoff=str(cutoff), updates=";".join(rows), card=card)


def _ask(evidence, *variants):
    return User(tuple(text + evidence for text in variants))


def _tool(id_, alias, desc, alternate, *params):
    return Tool(
        id_, (id_, alias), (desc, alternate), tuple(Parameter(p) for p in params)
    )


ROWS = " Scope {scope} (guest/service). Update rows scope@minute=drink: {updates}. ? is undated."
CUTOFF = " Cutoff minute {cutoff} inclusive."
SELECTION_RULE = " Use only the latest dated eligible choice."
CARD = " Independent card for {scope}: {card} (minute=drink, ? means missing, none means no choice)."
UPDATE_PARAM = ("updates", "drink_log")
SCOPE_PARAM = ("scope", "guest_service")
CUTOFF_PARAM = ("cutoff", "freeze_minute")
CARD_PARAM = ("card", "recorded_choice")
SNAP = Call(
    "select_cutoff_choice",
    save_as="snapshot",
    updates="{updates}",
    scope="{scope}",
    cutoff="{cutoff}",
)
READ = Call("read_preference_card", save_as="observed", card="{card}")

SCHEMA = Schema(
    "breakfast_preference_update_cutoff_snapshot",
    (
        _tool(
            "read_scoped_updates",
            "filter_drink_log",
            "Read only updates for the exact guest and service.",
            "List matching entries, including undated entries, without applying a cutoff.",
            UPDATE_PARAM,
            SCOPE_PARAM,
        ),
        _tool(
            "sort_updates_by_cutoff",
            "classify_drink_timing",
            "Separate scoped rows into eligible, late, and undated.",
            "Classify timing against a cutoff without choosing a winner.",
            UPDATE_PARAM,
            SCOPE_PARAM,
            CUTOFF_PARAM,
        ),
        _tool(
            "select_cutoff_choice",
            "freeze_drink_preference",
            "Find the latest dated scoped choice at or before the cutoff.",
            "Compute the frozen choice and count late and undated updates.",
            UPDATE_PARAM,
            SCOPE_PARAM,
            CUTOFF_PARAM,
        ),
        _tool(
            "read_preference_card",
            "transcribe_breakfast_choice",
            "Read the independent card without filling blanks.",
            "Transcribe the clerk’s drink entry, preserving explicit none.",
            CARD_PARAM,
        ),
        _tool(
            "compare_cutoff_card",
            "audit_frozen_drink",
            "Compare the computed selection with a separate card entry.",
            "Check the card’s drink and source minute; distinguish missing from none.",
            ("expected", "frozen_entry"),
            ("entry", "observed_entry"),
        ),
    ),
    (
        Task(
            "scope_only",
            (
                (
                    _ask(
                        ROWS,
                        "I don’t have an approved cutoff yet. Just read the entries for this guest and service.",
                        "Before we finalize anything, filter the preference log to this exact guest and service.",
                        "Show this guest’s rows for the named service, including undated rows; do not select or send a choice.",
                    ),
                    Call("read_scoped_updates", updates="{updates}", scope="{scope}"),
                    Assistant(
                        (
                            "Entries for {scope}, minute=drink: {result.entries}. No choice applied.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "timing_only",
            (
                (
                    _ask(
                        ROWS + CUTOFF,
                        "Separate all scoped rows into eligible, late, and undated without picking one.",
                        "Classify every scoped update by timing; I do not want a frozen choice.",
                        "Show all in-window, after-cutoff, and undated entries for this guest and service. Do not select a winner.",
                    ),
                    Call(
                        "sort_updates_by_cutoff",
                        updates="{updates}",
                        scope="{scope}",
                        cutoff="{cutoff}",
                    ),
                    Assistant(
                        (
                            "Eligible: {result.eligible}; late: {result.late}; undated: {result.undated}. Dashes indicate no entries.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "selection",
            (
                (
                    _ask(
                        ROWS + CUTOFF + SELECTION_RULE,
                        "What drink was selected as of the described cutoff? Do not send anything.",
                        "Give the frozen preference and its timestamp, noting ignored late and undated entries.",
                        "Rebuild this guest’s cutoff snapshot for the specified breakfast only.",
                    ),
                    SNAP,
                    Assistant(
                        (
                            "Cutoff choice (minute=drink): {snapshot.entry}. Excluded {snapshot.late} late and {snapshot.undated} undated. Nothing sent.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "transcribe",
            (
                (
                    _ask(
                        CARD,
                        "Read the clerk card as it stands; don’t interpret the update log.",
                        "I only need the existing card entry: was a choice written, explicitly absent, or blank?",
                        "Transcribe this one drink card without choosing a preference.",
                    ),
                    READ,
                    Assistant(("{scope}: {observed.entry} ({observed.note}).",)),
                ),
            ),
            _cases,
        ),
        Task(
            "audit",
            (
                (
                    _ask(
                        ROWS + CUTOFF + SELECTION_RULE + CARD,
                        "Does the separate card agree with this guest’s scoped cutoff snapshot?",
                        "Rebuild the frozen choice and audit the clerk’s card against it, without sending anything.",
                        "Reconcile the documented cutoff choice with the independent card entry.",
                    ),
                    SNAP,
                    READ,
                    Call(
                        "compare_cutoff_card",
                        save_as="audit",
                        expected="{snapshot.entry}",
                        entry="{observed.entry}",
                    ),
                    Assistant(
                        (
                            "Cutoff entry: {snapshot.entry}; card: {observed.entry}. Audit: {audit.finding}. Nothing sent.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "read_scoped_updates": (direct_case, _read_scope),
    "sort_updates_by_cutoff": (direct_case, _timing),
    "select_cutoff_choice": (direct_case, _snapshot),
    "read_preference_card": (direct_case, _read_card),
    "compare_cutoff_card": (direct_case, _compare),
}
