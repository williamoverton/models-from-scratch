"""Interpret sounding octave marks and audit approved voicing against edition stock."""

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

_GLYPHS = ("ringed plus", "boxed eight", "split caret", "double chevron")


def _show(pitches):
    return ", ".join(sorted(pitches)) or "none"


def _records():
    rng = Random(46339)
    refs = iter(rng.sample(range(10000, 99999), 2100))
    rows = []
    for _ in range(300):
        mark, key, card, roster, register, edition, other = (
            str(next(refs)) for _ in range(7)
        )
        bar = rng.randint(5, 96)
        pitch = rng.choice(("C", "D", "Eb", "F#", "G", "Bb"))
        octave = rng.randint(4, 6)
        base = f"{pitch}{octave}"
        shifted = f"{pitch}{octave + rng.choice((-1, 1))}"
        glyph = rng.choice(_GLYPHS)
        layer = rng.choice(("engraved", "engraved", "engraved", "pencil"))
        rule = rng.choice(("add", "replace", "unlisted"))
        if rule == "unlisted":
            interpretation = "the edition has no rule for this glyph; neither doubling nor substitution is established"
        elif layer == "pencil":
            interpretation = "the listed rule applies only to engraved marks; this pencil annotation does not authorize a pitch change"
        elif rule == "add":
            interpretation = f"ring {base} and add {shifted}; keep the original pitch"
        else:
            interpretation = (
                f"ring {shifted} instead of {base}; do not add a second bell"
            )

        # The signed voicing card is a separate audit target, not an approval of the mark.
        approved = rng.choice(({base, shifted}, {shifted}, {base}))
        candidates = (base, shifted)
        assigned = {p for p in candidates if rng.random() < 0.72}
        stock = {p for p in candidates if rng.random() < 0.76}
        archived_stock = {p for p in candidates if rng.random() < 0.86}
        current = rng.random() < 0.8
        status = f"unassigned: {_show(approved - assigned)}"
        if current:
            status += f"; missing from edition inventory: {_show(approved - stock)}"
        else:
            status += (
                f"; no inventory for edition {edition}, so stock cannot be verified"
            )
        rows.append(
            dict(
                mark=mark,
                key=key,
                card=card,
                roster=roster,
                register=register,
                edition=edition,
                other=other,
                bar=bar,
                base=base,
                shifted=shifted,
                layer=layer,
                glyph=glyph,
                rule=rule,
                interpretation=interpretation,
                approved=approved,
                assigned=assigned,
                stock=stock,
                archived_stock=archived_stock,
                current=current,
                status=status,
            )
        )
    return rows


_ROWS = _records()
_MARKS, _KEYS, _CARDS, _ROSTERS, _REGISTERS = (
    {row[key]: row for row in _ROWS}
    for key in ("mark", "key", "card", "roster", "register")
)


def _cases(rng, count):
    yield from rng.sample(_ROWS, count)


def _stock_cases(rng, count):
    for row in _cases(rng, count):
        yield {
            **row,
            "stock_edition": rng.choice((row["edition"], row["edition"], row["other"])),
        }


def _crop(mark):
    row = _MARKS[mark]
    return {
        key: row[key]
        for key in ("edition", "bar", "glyph", "layer", "base", "shifted", "key")
    }


def _key(entry):
    row = _KEYS[entry]
    clause = {
        "add": "Engraved only: add the indicated octave bell to the written pitch.",
        "replace": "Engraved only: ring the indicated octave instead of the written pitch.",
        "unlisted": "Glyph not listed in this edition.",
    }[row["rule"]]
    return {"edition": row["edition"], "glyph": row["glyph"], "clause": clause}


def _voicing(card):
    row = _CARDS[card]
    return {
        "edition": row["edition"],
        "bar": row["bar"],
        "required": _show(row["approved"]),
        "roster": row["roster"],
        "register": row["register"],
    }


def _allocation(roster):
    row = _ROSTERS[roster]
    return {
        "bar": row["bar"],
        "edition": row["edition"],
        "assigned": _show(row["assigned"]),
    }


def _inventory(register, edition):
    row = _REGISTERS[register]
    if edition == row["edition"] and row["current"]:
        return {"edition": edition, "finding": f"available: {_show(row['stock'])}"}
    if edition == row["other"]:
        return {
            "edition": edition,
            "finding": f"available: {_show(row['archived_stock'])}",
        }
    return {
        "edition": edition,
        "finding": f"no matching file; archived edition {row['other']} is not applicable",
    }


def _task(name, prompts, *steps, cases=_cases):
    return Task(name, ((User(prompts), *steps),), cases)


_CROP = Call("crop", mark="{mark}", save_as="print_view")
SCHEMA = Schema(
    "handbell_concert_octave_doubling_notation_evidence",
    (
        Tool(
            "crop",
            ("read_octave_crop", "inspect_octave_mark"),
            (
                "Read an octave mark's glyph, layer, and target pitches.",
                "Inspect the score crop and find its legend link.",
            ),
            (Parameter(("mark", "crop_ref")),),
        ),
        Tool(
            "key",
            ("read_octave_legend", "lookup_octave_rule"),
            (
                "Read an edition legend entry for an octave glyph.",
                "Find the printed rule and where it applies.",
            ),
            (Parameter(("entry", "key_ref")),),
        ),
        Tool(
            "voicing",
            ("read_signed_voicing", "lookup_approved_pitches"),
            (
                "Read approved pitches and audit references from a voicing card.",
                "Find edition, voicing, and roster and stock links.",
            ),
            (Parameter(("card", "voicing_ref")),),
        ),
        Tool(
            "allocation",
            ("read_bell_allocation", "list_rostered_pitches"),
            (
                "Read the pitches assigned in a roster entry.",
                "Look up planned bell assignments at a scored event.",
            ),
            (Parameter(("roster", "allocation_ref")),),
        ),
        Tool(
            "inventory",
            ("read_edition_inventory", "find_stock_for_edition"),
            (
                "Look up stocked pitches for an exact edition.",
                "Read edition-specific bell stock without borrowing another edition's list.",
            ),
            (
                Parameter(("register", "stock_ref")),
                Parameter(("edition", "edition_ref")),
            ),
        ),
    ),
    (
        _task(
            "interpret_mark",
            (
                "For octave mark {mark}, do we add a bell, substitute a pitch, or have no authority to do either? Use the crop and its edition legend.",
                "Read mark {mark} against its printed key. Does the written pitch stay, move by an octave, or lack a supported reading? No roster changes.",
                "What should actually sound at {mark}? Check the notation layer and legend rather than treating every octave mark as a double.",
            ),
            _CROP,
            Call("key", entry="{print_view.key}"),
            Assistant(("Bar {print_view.bar}: {interpretation}.",)),
        ),
        _task(
            "audit_allocation",
            (
                "Audit signed voicing {card}: which required pitches lack assignments or stock in that edition? Don't move any bells.",
                "For voicing card {card}, check both the existing roster and exact-edition stock for the approved pitches. This isn't an interpretation request.",
                "Can we cover approved card {card} with the allocated bells? Check the matching edition inventory separately and report any gaps.",
            ),
            Call("voicing", card="{card}", save_as="approved_card"),
            Call("allocation", roster="{approved_card.roster}"),
            Call(
                "inventory",
                register="{approved_card.register}",
                edition="{approved_card.edition}",
                save_as="stock_check",
            ),
            Assistant(
                (
                    "Required at bar {approved_card.bar}: {approved_card.required}; {status}. Nothing changed.",
                )
            ),
        ),
        _task(
            "inspect_crop",
            (
                "I haven't approved an octave change. Inspect the crop at {mark} and tell me what is visible.",
                "For {mark}, describe just the annotation layer and the pitches shown. Leave the roster alone.",
                "Read the notation crop {mark} without deciding whether to add or replace a bell.",
            ),
            _CROP,
            Assistant(
                (
                    "Bar {print_view.bar}: {print_view.layer} {print_view.glyph}, written {print_view.base}, indicated octave {print_view.shifted}.",
                )
            ),
        ),
        _task(
            "legend_only",
            (
                "What does octave legend entry {key} say? Don't apply it to a note.",
                "Quote the printed rule at legend reference {key}; no crop needed.",
                "Read the edition's key entry {key} and report its applicability.",
            ),
            Call("key", entry="{key}"),
            Assistant(("Edition {result.edition}, {result.glyph}: {result.clause}",)),
        ),
        _task(
            "allocation_only",
            (
                "Which pitches are already assigned on roster line {roster}? Don't check stock.",
                "Read the existing bell allocations at {roster}; I'm not asking for changes.",
                "Give me the current roster at {roster}, not whether the marks call for more bells.",
            ),
            Call("allocation", roster="{roster}"),
            Assistant(
                (
                    "Edition {result.edition}, bar {result.bar}: assigned {result.assigned}.",
                )
            ),
        ),
        _task(
            "inventory_only",
            (
                "Read stock register {register} for edition {stock_edition}. Don't substitute a different edition.",
                "What bells are stocked in {register} for exact edition {stock_edition}? No allocation audit.",
                "Find the pitch inventory at register {register}, edition {stock_edition}; flag a missing match.",
            ),
            Call("inventory", register="{register}", edition="{stock_edition}"),
            Assistant(("Edition {result.edition}: {result.finding}.",)),
            cases=_stock_cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "crop": (direct_case, _crop),
    "key": (direct_case, _key),
    "voicing": (direct_case, _voicing),
    "allocation": (direct_case, _allocation),
    "inventory": (direct_case, _inventory),
}
