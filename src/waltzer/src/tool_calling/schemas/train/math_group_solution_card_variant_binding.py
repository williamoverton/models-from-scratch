"""Bind sealed card metadata to an exact edition and statement fingerprint."""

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


EDITIONS = ("Birch", "Flint", "Moss")
MISSING = "unrecorded"


def _prints(edition, exercise):
    # All editions reuse exercise numbers, but their registered fingerprints are distinct.
    rng = Random(f"variant/print/{exercise}")
    fingerprints = rng.sample(range(0x1000000, 0x10000000), 2 * len(EDITIONS))
    start = 2 * EDITIONS.index(edition)
    return tuple(
        f"{value:07x}" for value in fingerprints[start : start + rng.randint(1, 2)]
    )


def _edition(edition, exercise):
    return {"fingerprints": ",".join(_prints(edition, exercise))}


def _origin(card):
    rng = Random(f"variant/original/{card}")
    edition = rng.choice(EDITIONS)
    exercise = str(rng.randint(1, 12))
    fingerprint = rng.choice(_prints(edition, exercise))
    return edition, exercise, fingerprint


def _other_edition(edition):
    return EDITIONS[(EDITIONS.index(edition) + 1) % len(EDITIONS)]


def _sleeve(card):
    edition, exercise, fingerprint = _origin(card)
    rng = Random(f"variant/sleeve/{card}")
    condition = rng.choice(("exact", "exact", "missing", "other edition"))
    if condition == "missing":
        fingerprint = MISSING
    elif condition == "other edition":
        fingerprint = rng.choice(_prints(_other_edition(edition), exercise))
    return {"edition": edition, "exercise": exercise, "fingerprint": fingerprint}


def _bind(card, edition, exercise, fingerprint):
    slip = _sleeve(card)
    if slip != {"edition": edition, "exercise": exercise, "fingerprint": fingerprint}:
        return {"status": "not bound"}
    if _prints(edition, exercise).count(fingerprint) != 1:
        return {"status": "not bound"}
    return {"status": "bound"}


def _binding_record(card, source):
    edition, exercise, fingerprint = _origin(card)
    rng = Random(f"variant/{source}/{card}")
    if rng.randrange(4) == 0:
        edition = _other_edition(edition)
        fingerprint = rng.choice(_prints(edition, exercise))
    return f"{edition}/{exercise}/{fingerprint}"


def _receipt(card):
    return {"binding": _binding_record(card, "desk-receipt")}


def _archive(card, expected):
    observed = _binding_record(card, "archive-register")
    return {
        "binding": observed,
        "comparison": "matches" if observed == expected else "differs",
    }


def _cases(rng, count, *, branch=None):
    while count:
        card = f"V{rng.randrange(10000, 99999)}"
        slip = _sleeve(card)
        options = _prints(slip["edition"], slip["exercise"])
        fingerprint = slip["fingerprint"]
        if fingerprint == MISSING:
            condition = "ambiguous" if len(options) > 1 else "missing"
        else:
            condition = "exact" if fingerprint in options else "conflict"
        if branch is not None and condition != branch:
            continue
        yield {"card": card, "edition": slip["edition"], "exercise": slip["exercise"]}
        count -= 1


CARD = Parameter(("card", "sealed_card"))
EDITION = Parameter(("edition", "print_edition"))
EXERCISE = Parameter(("exercise", "exercise_number"))
BIND = User(
    (
        "Bind {card} only if its sleeve and the stated edition agree on the exact statement fingerprint. Keep it sealed.",
        "For {card}, record a binding only if the print index confirms the sleeve's exact edition, number and fingerprint.",
        "Can you bind {card} to its exact printed variant? Do it only on matching sleeve and print metadata; don't open it.",
    )
)
SLEEVE = User(
    (
        "Read the outside sleeve for {card}. I need the printed identifiers only, no binding or opening.",
        "What edition, exercise number and fingerprint does the sleeve of {card} claim? Just inspect the label.",
        "Show the sleeve metadata for {card} as filed. Don't check the print index or set a binding.",
    )
)
PRINT = User(
    (
        "What statement fingerprints are in the print index for {edition}, exercise {exercise}? Don't look up any card.",
        "List the registered print variants of exercise {exercise} in the {edition} edition by fingerprint only.",
        "Check {edition} exercise {exercise} in the print index. I want the variant identifiers, not the statements.",
    )
)
RECEIPT = User(
    (
        "Read the binding already filed for {card}. Don't rebind it or check the archive.",
        "What's the receipt's edition/number/fingerprint for {card}? Just the desk receipt.",
        "Show me the existing binding entry on {card}'s desk receipt, not the sleeve label.",
    )
)
AUDIT = User(
    (
        "Does the independent archive binding for {card} match the desk receipt exactly? No changes.",
        "Verify {card}'s filed edition, number and fingerprint against the archive register. Don't correct anything.",
        "Compare {card}'s desk receipt to the archive binding; matching exercise numbers alone aren't enough.",
    )
)

SLEEVE_READ = Call("sleeve", save_as="slip", card="{card}")
PRINT_READ = Call(
    "edition", save_as="printed", edition="{slip.edition}", exercise="{slip.exercise}"
)

SCHEMA = Schema(
    id="math_group_solution_card_variant_binding",
    tools=(
        Tool(
            "sleeve",
            ("read_card_sleeve", "get_sealed_cover_ids"),
            (
                "Read edition, exercise number and fingerprint from a card sleeve.",
                "Get the label on a sealed card without opening it.",
            ),
            (CARD,),
        ),
        Tool(
            "edition",
            ("list_edition_fingerprints", "read_print_variant_index"),
            (
                "List statement fingerprints for an edition and exercise number.",
                "Read registered variant IDs for an exact print location.",
            ),
            (EDITION, EXERCISE),
        ),
        Tool(
            "bind",
            ("bind_exact_print_variant", "file_sealed_card_binding"),
            (
                "Bind sealed card metadata only when sleeve and print fingerprint agree.",
                "File an exact edition, exercise and fingerprint binding without opening the card.",
            ),
            (CARD, EDITION, EXERCISE, Parameter(("fingerprint", "statement_hash"))),
        ),
        Tool(
            "receipt",
            ("read_binding_receipt", "get_desk_variant_binding"),
            (
                "Read the desk's saved card binding key.",
                "Get the recorded edition/number/fingerprint from the receipt.",
            ),
            (CARD,),
        ),
        Tool(
            "archive",
            ("compare_archive_binding", "check_register_variant"),
            (
                "Compare the independent archive binding to a supplied full key.",
                "Check all binding components against the archive register.",
            ),
            (CARD, Parameter(("expected", "receipt_key"))),
        ),
    ),
    tasks=(
        Task(
            "bind_matching_metadata",
            (
                (
                    BIND,
                    SLEEVE_READ,
                    PRINT_READ,
                    Call(
                        "bind",
                        card="{card}",
                        edition="{slip.edition}",
                        exercise="{slip.exercise}",
                        fingerprint="{slip.fingerprint}",
                    ),
                    Assistant(
                        (
                            "Card {result.status} to {slip.edition}/{slip.exercise}/{slip.fingerprint}. It stayed sealed.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="exact"),
        ),
        Task(
            "withhold_without_fingerprint",
            (
                (
                    BIND,
                    SLEEVE_READ,
                    PRINT_READ,
                    Assistant(
                        (
                            "The sleeve has no fingerprint; the print index lists {printed.fingerprints}. I didn't bind the card.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="missing"),
        ),
        Task(
            "withhold_ambiguous_variants",
            (
                (
                    BIND,
                    SLEEVE_READ,
                    PRINT_READ,
                    Assistant(
                        (
                            "The sleeve gives no fingerprint and the print index has two variants: {printed.fingerprints}. No binding.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="ambiguous"),
        ),
        Task(
            "withhold_conflicting_fingerprint",
            (
                (
                    BIND,
                    SLEEVE_READ,
                    PRINT_READ,
                    Assistant(
                        (
                            "The sleeve's {slip.fingerprint} is not among {printed.fingerprints} for {slip.edition}/{slip.exercise}. No binding.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="conflict"),
        ),
        Task(
            "inspect_sleeve_only",
            (
                (
                    SLEEVE,
                    Call("sleeve", card="{card}"),
                    Assistant(
                        (
                            "Sleeve: {result.edition}/{result.exercise}; fingerprint: {result.fingerprint}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "list_print_variants",
            (
                (
                    PRINT,
                    Call("edition", edition="{edition}", exercise="{exercise}"),
                    Assistant(
                        (
                            "Registered fingerprints for {edition}/{exercise}: {result.fingerprints}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_filed_binding",
            (
                (
                    RECEIPT,
                    Call("receipt", card="{card}"),
                    Assistant(("The desk receipt lists {result.binding}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "audit_full_binding",
            (
                (
                    AUDIT,
                    Call("receipt", save_as="desk", card="{card}"),
                    Call("archive", card="{card}", expected="{desk.binding}"),
                    Assistant(
                        (
                            "Archive: {result.binding}; desk: {desk.binding}. The archive {result.comparison}.",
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
    "sleeve": (direct_case, _sleeve),
    "edition": (direct_case, _edition),
    "bind": (direct_case, _bind),
    "receipt": (direct_case, _receipt),
    "archive": (direct_case, _archive),
}
