"""Count paper transfer units separately from a packer's physical tally."""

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


def _build():
    rng = Random(68215)
    manifests, loose, held, tallies, links, cases = {}, {}, {}, {}, {}, []
    piece_sets = (
        ("ramp", "cone", "sign", "flag", "barrel", "gate"),
        ("scarf", "hat", "boot", "belt", "cape", "bag"),
        ("wagon", "tender", "bridge", "van", "track", "signal"),
    )
    for packet, audit in zip(
        rng.sample(range(1000, 9999), 420), rng.sample(range(1000, 9999), 420)
    ):
        packet, audit = f"H{packet}", f"P{audit}"
        pieces = rng.choice(piece_sets)
        base = rng.randint(2, 8)
        included = tuple(rng.sample(pieces, rng.randint(2, 4)))
        retained = tuple(rng.sample(pieces, rng.randint(0, 3)))
        manifests[packet] = base
        loose[packet] = included
        held[packet] = retained
        links[packet] = audit
        # A separate loading tally can be short, over, or exactly on plan.
        loaded_assemblies = base + rng.choice((-1, 0, 0, 0, 1))
        loaded_pieces = tuple(
            piece
            for piece in pieces
            if rng.choices(
                (True, False),
                (9, 1) if piece in included and piece not in retained else (1, 15),
            )[0]
        )
        tallies[audit] = loaded_assemblies, loaded_pieces
        expected = base + sum(piece not in retained for piece in included)
        actual = loaded_assemblies + len(loaded_pieces)
        verdict = (
            "The counts agree."
            if actual == expected
            else f"Packed is {abs(actual - expected)} {'over' if actual > expected else 'short'}."
        )
        cases.append(dict(packet=packet, audit=audit, verdict=verdict))
    return manifests, loose, held, tallies, links, cases


MANIFESTS, LOOSE, RETAINED, TALLIES, LINKS, CASES = _build()


def _assemblies(packet):
    return {"units": MANIFESTS[packet]}


def _loose(packet):
    return {"pieces": ", ".join(LOOSE[packet])}


def _retained(packet):
    return {"pieces": ", ".join(RETAINED[packet]) or "none"}


def _expected(packet):
    base = MANIFESTS[packet]
    included = LOOSE[packet]
    removed = sum(piece in RETAINED[packet] for piece in included)
    return {
        "base": base,
        "loose": len(included),
        "removed": removed,
        "expected": base + len(included) - removed,
        "tally_ref": LINKS[packet],
    }


def _packed(audit):
    assemblies, pieces = TALLIES[audit]
    return {"units": assemblies + len(pieces)}


def _cases(rng, count):
    return rng.sample(CASES, count)


def _task(key, prompts, calls, answer):
    return Task(key, ((User(prompts), *calls, Assistant((answer,))),), _cases)


PACKET = Parameter(("packet", "handoff_ref"))
AUDIT = Parameter(("audit", "tally_ref"))
PLAN = Call("expected", packet="{packet}", save_as="plan")
SCHEMA = Schema(
    id="toy_handoff_piece_count_exception_schedule",
    tools=(
        Tool(
            "assemblies",
            ("read_assembled_manifest", "count_listed_assemblies"),
            (
                "Read base assemblies, one unit apiece, before loose parts.",
                "Get the assembly count alone from a handoff manifest.",
            ),
            (PACKET,),
        ),
        Tool(
            "loose",
            ("read_included_loose", "list_scheduled_extras"),
            (
                "List loose pieces scheduled to go before retention exceptions.",
                "Read the gross inclusion schedule for loose pieces.",
            ),
            (PACKET,),
        ),
        Tool(
            "retained",
            ("read_retained_pieces", "list_keepback_schedule"),
            (
                "List each expressly retained loose piece, even off-list pieces.",
                "Read the explicit keepback list without applying it.",
            ),
            (PACKET,),
        ),
        Tool(
            "expected",
            ("compute_transfer_units", "calculate_handoff_plan"),
            (
                "Count assemblies plus included loose pieces minus retained overlaps; link the packing tally.",
                "Calculate the paper transfer count from manifest and exception schedules and find its tally reference.",
            ),
            (PACKET,),
        ),
        Tool(
            "packed",
            ("read_pack_tally", "count_observed_units"),
            (
                "Read the independent count of units actually found in the pack.",
                "Count recorded packed assemblies and loose pieces by tally reference.",
            ),
            (AUDIT,),
        ),
    ),
    tasks=(
        _task(
            "base_assemblies",
            (
                "How many complete assemblies are on {packet}, not counting loose parts?",
                "Read the base assembly count alone for {packet}.",
                "For {packet}, count just the manifest assemblies as one unit each.",
            ),
            (Call("assemblies", packet="{packet}"),),
            "The manifest lists {result.units} assemblies.",
        ),
        _task(
            "listed_loose",
            (
                "Which loose pieces are on the inclusion list for {packet} before exceptions?",
                "Read the gross loose schedule for {packet}; don't net out keepbacks.",
                "What loose pieces are initially listed to go under {packet}?",
            ),
            (Call("loose", packet="{packet}"),),
            "Initially included: {result.pieces}.",
        ),
        _task(
            "keepback_scope",
            (
                "Which loose pieces are explicitly retained on {packet}, even if they were never scheduled to go?",
                "Read the keepback list on {packet} as written.",
                "What does {packet} reserve, without filtering by the inclusion list?",
            ),
            (Call("retained", packet="{packet}"),),
            "Explicitly retained: {result.pieces}.",
        ),
        _task(
            "planned_count",
            (
                "What's the transfer count for {packet} after the loose-piece exceptions?",
                "For {packet}, count one per assembly and apply the inclusion and keepback schedules.",
                "Calculate {packet}'s net planned units; don't use the packing tally.",
            ),
            (PLAN,),
            "{plan.base} assemblies + {plan.loose} included loose − {plan.removed} retained overlaps = {plan.expected} units.",
        ),
        _task(
            "measured_count",
            (
                "How many units did the packer actually count on {audit}?",
                "Read the observed packing total for {audit}, not a planned quantity.",
                "What is the count recorded on packing tally {audit}?",
            ),
            (Call("packed", audit="{audit}"),),
            "The packer counted {result.units} units.",
        ),
        _task(
            "check_pack",
            (
                "Does the packer's count for {packet} match the net schedule? Leave the pack alone.",
                "Reconcile {packet}'s planned total against its own packing tally, numbers only.",
                "Check whether {packet} was packed to the exception-adjusted count. Don't move anything.",
            ),
            (PLAN, Call("packed", audit="{plan.tally_ref}")),
            "The schedule calls for {plan.expected} units; the packer counted {result.units}. {verdict} Nothing moved.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, fn)
    for name, fn in (
        ("assemblies", _assemblies),
        ("loose", _loose),
        ("retained", _retained),
        ("expected", _expected),
        ("packed", _packed),
    )
}
