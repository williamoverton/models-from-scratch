"""Keep map editions intact when preparing a classroom kit handoff."""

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


EDITIONS = ("orchard", "harbor", "summit", "meadow")


def _records():
    rng = Random(40031)
    kits = rng.sample(range(10000, 99999), 900)
    bundles = rng.sample(range(10000, 99999), len(kits))
    for kit, bundle in zip(kits, bundles, strict=True):
        expected = rng.choice(EDITIONS)
        needed = rng.randint(8, 24)
        actual_edition = rng.choice((expected, expected, *EDITIONS))
        actual_count = needed + rng.choice((0, 0, 0, 0, -1, 1))
        intake = (actual_edition, actual_count + rng.choice((0, 0, 0, 0, 0, 1)))
        bench = (
            rng.choice((actual_edition, actual_edition, actual_edition, *EDITIONS)),
            actual_count + rng.choice((0, 0, 0, -1, 1, 2)),
        )
        slot = f"{rng.choice(('flat file', 'return rack', 'reserve drawer'))} {rng.randint(1, 12)}"
        yield (
            f"K{kit}",
            f"M{bundle}",
            (expected, needed),
            intake,
            (actual_edition, actual_count),
            bench,
            slot,
        )


RECORDS = tuple(_records())
KITS = {kit: spec for kit, _, spec, *_ in RECORDS}
BUNDLES = {bundle: intake for _, bundle, _, intake, _, _, _ in RECORDS}
ACTUAL = {bundle: actual for _, bundle, _, _, actual, _, _ in RECORDS}
BENCH = {bundle: bench for _, bundle, _, _, _, bench, _ in RECORDS}
SLOTS = {bundle: slot for _, bundle, _, _, _, _, slot in RECORDS}
PAIRS = tuple((kit, bundle) for kit, bundle, *_ in RECORDS)


def _bundle(bundle):
    edition, copies = BUNDLES[bundle]
    return {"edition": edition, "copies": copies, "slot": SLOTS[bundle]}


def _bench_count(bundle):
    edition, copies = ACTUAL[bundle]
    return {"edition": edition, "copies": copies}


def _kit(kit):
    edition, copies = KITS[kit]
    return {"edition": edition, "copies": copies}


def _save_handoff(kit, bundle):
    if KITS[kit] != ACTUAL[bundle]:
        return {"status": "not recorded: packing specification not met"}
    return {"status": "recorded for packing; maps retained"}


def _verify(bundle, bench_edition, bench_count):
    recorded = BUNDLES[bundle]
    observed = (bench_edition, int(bench_count))
    differences = [
        label
        for label, saved, seen in zip(
            ("edition", "count"), recorded, observed, strict=True
        )
        if saved != seen
    ]
    check = "differs on " + ", ".join(differences) if differences else "agrees"
    return {"shelf": f"{recorded[0]}, {recorded[1]} copies", "check": check}


def _cases(rng, count, matches=None):
    pairs = [
        pair
        for pair in PAIRS
        if matches is None or (KITS[pair[0]] == ACTUAL[pair[1]]) == matches
    ]
    for kit, bundle in rng.sample(pairs, count):
        edition, copies = BENCH[bundle]
        yield {
            "kit": kit,
            "bundle": bundle,
            "bench_edition": edition,
            "bench_count": str(copies),
        }


def _matching(rng, count):
    return _cases(rng, count, True)


def _held(rng, count):
    return _cases(rng, count, False)


KIT = Parameter(("kit", "kit_ref"))
BUNDLE = Parameter(("bundle", "map_ref"))
READ_MAP = Call("bundle", save_as="maps", bundle="{bundle}")
READ_KIT = Call("kit", save_as="spec", kit="{kit}")
READ_BENCH = Call("bench", save_as="observed", bundle="{bundle}")
HANDOFF = User(
    (
        "Check bundle {bundle} against kit {kit}. Record it for packing only if the edition and count match exactly. Keep all maps.",
        "For {kit}, use {bundle} in the packing handoff only if both its edition and copy count match the spec. Don't discard anything.",
        "Can you compare {bundle} with the requirements for {kit}? Save the packing handoff if both checks pass; retain every map either way.",
    )
)

SCHEMA = Schema(
    "education_map_set_edition_consistency",
    (
        Tool(
            "bundle",
            ("read_map_bundle", "bundle_intake"),
            (
                "Read the edition, copy count, and storage slot logged for a bundle.",
                "Look up the shelf intake record with the map label, quantity, and location.",
            ),
            (BUNDLE,),
        ),
        Tool(
            "kit",
            ("read_kit_spec", "kit_packing_rules"),
            (
                "Read the edition and exact quantity required by a kit.",
                "Get the edition and map count specified for packing.",
            ),
            (KIT,),
        ),
        Tool(
            "bench",
            ("read_bundle_bench_count", "latest_map_recount"),
            (
                "Read the printed edition and exact copy count observed at the bench.",
                "Get the physical bundle's edition and copy count from its latest bench check.",
            ),
            (BUNDLE,),
        ),
        Tool(
            "handoff",
            ("record_packing_handoff", "file_pack_assignment"),
            (
                "Record a compatible bundle for a kit; retain all maps.",
                "Save a verified kit-to-bundle packing assignment without moving stock.",
            ),
            (KIT, BUNDLE),
        ),
        Tool(
            "verify",
            ("compare_bench_check", "reconcile_map_count"),
            (
                "Compare a fresh bench count and edition with shelf intake.",
                "Check independently observed map labels and quantity against inventory.",
            ),
            (
                BUNDLE,
                Parameter(("bench_edition", "seen_label")),
                Parameter(("bench_count", "seen_copies")),
            ),
        ),
    ),
    (
        Task(
            "bundle_inventory",
            (
                (
                    User(
                        (
                            "What edition and copy count did intake log for {bundle}?",
                            "Read the stock entry for {bundle}: label and number of maps.",
                            "Which edition and how many copies are logged under {bundle}?",
                        )
                    ),
                    READ_MAP,
                    Assistant(
                        (
                            "Intake logged {maps.copies} copies of the {maps.edition} edition.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "kit_requirements",
            (
                (
                    User(
                        (
                            "For kit {kit}, which edition and how many maps does the spec require?",
                            "Look up the packing rules for {kit}; don't assign a bundle.",
                            "Just give me {kit}'s required map label and exact count.",
                        )
                    ),
                    READ_KIT,
                    Assistant(
                        ("Kit {kit} requires {spec.copies} copies of {spec.edition}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "save_matching_handoff",
            (
                (
                    HANDOFF,
                    READ_KIT,
                    READ_BENCH,
                    Call("handoff", kit="{kit}", bundle="{bundle}"),
                    Assistant(
                        (
                            "The bench check confirms {bundle} matches {kit}: {observed.copies} copies of "
                            "{observed.edition}. Handoff {result.status}.",
                        )
                    ),
                ),
            ),
            _matching,
        ),
        Task(
            "hold_unmatched_handoff",
            (
                (
                    HANDOFF,
                    READ_KIT,
                    READ_BENCH,
                    Assistant(
                        (
                            "No handoff recorded. The kit needs {spec.copies} {spec.edition} maps, but the bench "
                            "check found {observed.copies} {observed.edition} maps. Keep the bundle intact.",
                        )
                    ),
                ),
            ),
            _held,
        ),
        Task(
            "audit_bench_observation",
            (
                (
                    User(
                        (
                            "I just counted {bench_count} and read {bench_edition} on {bundle}. Does that agree with shelf intake?",
                            "Check my bench observation for {bundle} ({bench_edition}, {bench_count} copies) against the ledger.",
                            "My separate recount of {bundle} was {bench_count} maps labeled {bench_edition}; reconcile, don't edit.",
                        )
                    ),
                    Call(
                        "verify",
                        bundle="{bundle}",
                        bench_edition="{bench_edition}",
                        bench_count="{bench_count}",
                    ),
                    Assistant(
                        (
                            "Shelf intake says {result.shelf}. Bench comparison: {result.check}. No record changed.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "locate_preserved_bundle",
            (
                (
                    User(
                        (
                            "Where is {bundle} stored? Leave it there.",
                            "Find the storage slot for {bundle}, no packing changes.",
                            "Which shelf or drawer has {bundle}?",
                        )
                    ),
                    READ_MAP,
                    Assistant(("{bundle} is logged at {maps.slot}.",)),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "bundle": (direct_case, _bundle),
    "kit": (direct_case, _kit),
    "bench": (direct_case, _bench_count),
    "handoff": (direct_case, _save_handoff),
    "verify": (direct_case, _verify),
}
