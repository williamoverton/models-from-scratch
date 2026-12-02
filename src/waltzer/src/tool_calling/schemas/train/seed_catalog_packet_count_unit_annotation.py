"""Count archival packet, variety-label, and mix records in their own units."""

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


LABELS = ("Amber", "Cinder", "Glass", "Harbor", "Marble", "Willow", "Silver", "Moss")


def _fixtures():
    """Generate intake entries, separate inventory sheets, and independent tallies."""
    rng = Random(270602)
    refs = iter(rng.sample(range(14000, 96000), 4800))
    intakes, units, labels, mixes, tallies = {}, {}, {}, {}, {}
    for _ in range(1200):
        intake, sheet, register, tally = (f"AR{next(refs)}" for _ in range(4))
        unit = rng.choice(("packets", "bundles", "folders"))
        physical = rng.randint(4, 24)
        quantity = (
            physical + rng.choice((0, 0, 0, 1, -1))
            if unit == "packets"
            else rng.randint(2, 17)
        )
        intakes[intake] = {
            "amount": str(quantity),
            "sheet": sheet,
            "register": register,
            "tally": tally,
        }
        units[sheet] = {"unit": unit}
        names = rng.choices(LABELS, k=rng.randint(3, 8))
        labels[register] = {"labels": ", ".join(names), "count": str(len(set(names)))}
        mixes[register] = rng.choice(
            ("none filed", "one recipe card", "two recipe cards", "three recipe cards")
        )
        # The recount measures physical packets regardless of the intake's unit.
        observed = (
            None if rng.random() < 0.18 else physical + rng.choice((0, 0, 0, -1, 2))
        )
        tallies[tally] = observed
    return intakes, units, labels, mixes, tallies


INTAKES, UNITS, VARIETIES, MIXES, TALLIES = _fixtures()


def _cases(rng, count):
    """Sample overlapping accession references for contrasting inventory requests."""
    for intake in rng.sample(tuple(INTAKES), count):
        row = INTAKES[intake]
        yield {"intake": intake, **row, "unit": UNITS[row["sheet"]]["unit"]}


def _entry(intake):
    """Read the raw filing amount and pointers to its supporting records."""
    return INTAKES[intake]


def _unit(sheet, amount):
    """Annotate the supplied amount in the unit explicitly defined on its sheet."""
    unit = UNITS[sheet]["unit"]
    note = (
        "This is a recorded packet count."
        if unit == "packets"
        else "No packet conversion is documented on the sheet."
    )
    return {"annotation": f"{amount} {unit}", "note": note}


def _variety(register):
    """Count distinct names in the available variety-label register."""
    return VARIETIES[register]


def _mix(register):
    """Report filed mix documentation, not packet amounts or variety names."""
    return {"filed": MIXES[register]}


def _verify(tally, amount, unit):
    """Compare with an independent physical tally only at equal units."""
    observed = TALLIES[tally]
    if observed is None:
        return {"finding": "No independent packet tally is on file."}
    if unit != "packets":
        return {
            "finding": f"The separate tally lists {observed} physical packets; it cannot verify {amount} {unit}."
        }
    if observed == int(amount):
        return {"finding": f"The independent tally agrees: {observed} packets."}
    return {
        "finding": f"The entry says {amount} packets and the independent tally says {observed}; keep both."
    }


def _task(task_id, prompts, *steps, reply):
    """Share prompts across different outcomes of the same inventory request."""
    return Task(task_id, ((User(prompts), *steps, Assistant((reply,))),), _cases)


SCHEMA = Schema(
    "seed_catalog_packet_count_unit_annotation",
    (
        Tool(
            "entry",
            ("read_intake_amount", "intake_record"),
            (
                "Read raw intake amount and references.",
                "Fetch the number and source links on an entry.",
            ),
            (Parameter(("intake", "accession_ref")),),
        ),
        Tool(
            "unit",
            ("annotate_count_unit", "read_unit_note"),
            (
                "Label a value using its unit sheet; no edits.",
                "Explain an amount in the sheet's documented unit.",
            ),
            (Parameter(("sheet", "unit_ref")), Parameter(("amount", "raw_count"))),
        ),
        Tool(
            "variety",
            ("count_variety_labels", "distinct_label_names"),
            (
                "Count distinct names on variety labels.",
                "Summarize variety names, not physical objects.",
            ),
            (Parameter(("register", "label_register")),),
        ),
        Tool(
            "mix",
            ("read_mix_cards", "documented_mixes"),
            (
                "Read the number of mix cards filed.",
                "Count documented mix records only.",
            ),
            (Parameter(("register", "mix_register")),),
        ),
        Tool(
            "verify",
            ("check_packet_tally", "compare_physical_count"),
            (
                "Compare reported units and amount with an independent packet tally.",
                "Read the second packet count and check like units only.",
            ),
            (
                Parameter(("tally", "count_slip")),
                Parameter(("amount", "reported_count")),
                Parameter(("unit", "reported_unit")),
            ),
        ),
    ),
    (
        _task(
            "label_count",
            (
                "How many different variety names are listed in register {register}? Repeated names count once.",
                "For {register}, count distinct variety labels, not packets or mix cards.",
                "The same name can appear more than once in {register}. Give me the number of unique names.",
            ),
            Call("variety", register="{register}"),
            reply="{result.count} distinct labeled names. Register text: {result.labels}.",
        ),
        _task(
            "mix_count",
            (
                "For register {register}, what mix documentation is on file? I'm not asking for label counts.",
                "Count documented mix cards in {register}, not how many packets they might describe.",
                "Did they file any mix cards against register {register}, and if so how many?",
            ),
            Call("mix", register="{register}"),
            reply="Mix documentation: {result.filed}.",
        ),
        _task(
            "raw_entry",
            (
                "Read the number on intake {intake} verbatim; don't interpret the unit yet.",
                "What raw quantity is written in intake entry {intake}? Just the number.",
                "Look up {intake} and give its recorded amount before any unit lookup.",
            ),
            Call("entry", intake="{intake}"),
            reply="The raw amount is {result.amount}; that alone doesn't identify the unit.",
        ),
        _task(
            "annotate_intake",
            (
                "Find the recorded quantity and its unit for intake {intake}. Leave the record unchanged.",
                "Check {intake} and its linked unit sheet: how should this number be labeled?",
                "Read intake {intake} with its unit sheet. If it's not packets, don't convert it.",
            ),
            Call("entry", save_as="entry", intake="{intake}"),
            Call("unit", sheet="{entry.sheet}", amount="{entry.amount}"),
            reply="{result.annotation}. {result.note}",
        ),
        _task(
            "separate_counts",
            (
                "For intake {intake}, report the intake quantity with its unit, distinct variety names, and filed mix count separately.",
                "Read {intake}, its unit sheet and linked register. Give the raw quantity in its own unit, unique-name count, and documented mix count.",
                "I need three separate figures for {intake}: the annotated intake amount, number of distinct labeled varieties, and number of mix cards.",
            ),
            Call("entry", save_as="entry", intake="{intake}"),
            Call(
                "unit", save_as="units", sheet="{entry.sheet}", amount="{entry.amount}"
            ),
            Call("variety", save_as="varieties", register="{entry.register}"),
            Call("mix", register="{entry.register}"),
            reply="Intake: {units.annotation}. {units.note} Distinct variety names: {varieties.count}. Mix cards: {result.filed}.",
        ),
        _task(
            "hold_packet_field",
            (
                "Someone suggested entering {amount} as packets for {intake}. Check sheet {sheet} first; do not write anything.",
                "The amount is {amount}, but I haven't confirmed its unit on {sheet}. Is this actually a packet count?",
                "Before treating {amount} as a physical packet count, read the unit note {sheet}. No record changes.",
            ),
            Call("unit", sheet="{sheet}", amount="{amount}"),
            reply="The sheet supports {result.annotation}. {result.note} No field was changed.",
        ),
        _task(
            "verify_tally",
            (
                "Compare intake's {amount} {unit} with independent packet tally {tally}. Do they substantiate the same count?",
                "The intake reports {amount} {unit}. Check tally {tally} for like-unit agreement, without changing either.",
                "Use slip {tally} to check {amount} {unit}; keep any discrepant or unlike-unit count separate.",
            ),
            Call("verify", tally="{tally}", amount="{amount}", unit="{unit}"),
            reply="{result.finding}",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "entry": (direct_case, _entry),
    "unit": (direct_case, _unit),
    "variety": (direct_case, _variety),
    "mix": (direct_case, _mix),
    "verify": (direct_case, _verify),
}
