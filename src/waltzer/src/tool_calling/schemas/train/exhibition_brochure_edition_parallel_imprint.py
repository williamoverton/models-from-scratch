"""Separate revision lineage from the publishers' parallel imprint records."""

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
    rng = Random(28419)
    outcomes = ("parallel", "shared", "different", "conflict", "missing")
    pool_size = 192
    refs = iter(rng.sample(range(1000, 10000), len(outcomes) * pool_size * 6))
    pairs, colophons, imprints, notes, pools = {}, {}, {}, {}, {}
    for outcome in outcomes:
        pool = pools[outcome] = []
        for _ in range(pool_size):
            batch, scan, a, b, x, y = (f"{prefix}{next(refs)}" for prefix in "KSCCTT")
            revision = f"R{rng.randrange(10, 90)}"
            other_revision = f"R{int(revision[1:]) + 1}"
            second = other_revision if outcome == "different" else revision
            owners = rng.sample(
                ("Glass Hall", "North Annex", "Field Editions", "Civic Gallery"), 2
            )
            languages = rng.choices(("en", "fr", "es", "nl"), k=2)
            sponsors = rng.choices(("Moss Trust", "Arts Circle", "none"), k=2)
            assigned = (x, x if outcome == "shared" else y)
            pairs[batch] = (a, b, scan, (revision, second), assigned)
            revision_conflict = outcome == "conflict" and rng.choice((True, False))
            imprint_conflict = outcome == "conflict" and not revision_conflict
            colophons[scan] = {
                a: {
                    "rev": revision,
                    "imprint": x,
                    "lang": languages[0],
                    "sponsor": sponsors[0],
                },
                b: {
                    "rev": other_revision if revision_conflict else second,
                    "imprint": x if imprint_conflict else assigned[1],
                    "lang": languages[1],
                    "sponsor": sponsors[1],
                },
            }
            if outcome == "missing":
                del colophons[scan][b]
            imprints.update(zip((x, y), owners))
            notes[batch] = (
                rng.choice(("different revisions", "under review", "none filed"))
                if outcome != "parallel"
                else "none filed"
            )
            pool.append({"pair": batch, "scan": scan, "imprint": assigned[1]})
    return pairs, colophons, imprints, notes, pools


PAIRS, COLOPHONS, IMPRINTS, NOTES, POOLS = _fixtures()


def _register(pair):
    a, b, scan, (first, second), (x, y) = PAIRS[pair]
    return {"scan": scan, a: f"{first}/{x}", b: f"{second}/{y}"}


def _scan(scan):
    return COLOPHONS[scan]


def _issuer(imprint):
    return {"publisher": IMPRINTS[imprint]}


def _relation(a, b, revisions, imprints, observed):
    if a not in observed or b not in observed:
        return "incomplete"
    if (
        tuple(observed[copy]["rev"] for copy in (a, b)) != revisions
        or tuple(observed[copy]["imprint"] for copy in (a, b)) != imprints
    ):
        return "conflicting"
    if revisions[0] != revisions[1]:
        return "different revisions"
    return (
        "parallel imprints"
        if imprints[0] != imprints[1]
        else "same revision and imprint"
    )


def _file(pair, scan):
    a, b, expected, revisions, imprints = PAIRS[pair]
    if (
        scan != expected
        or _relation(a, b, revisions, imprints, _scan(scan)) != "parallel imprints"
    ):
        return {"status": "not filed"}
    return {"status": "filed", "relation": "parallel imprints"}


def _note(pair):
    return {"relation": NOTES[pair]}


def _cases(rng, count, *, outcome=None):
    pool = (
        POOLS[outcome]
        if outcome
        else tuple(case for pool in POOLS.values() for case in pool)
    )
    yield from rng.sample(pool, count)


RECONCILE = User(
    (
        "For {pair}, compare the register with the printed colophons. File a parallel-imprint note only if both support it.",
        "Check {pair} against its actual colophons and save a parallel-imprint relation only on agreement.",
        "Reconcile the publication register and colophons for {pair}; record parallel imprints only if confirmed.",
    )
)
ANSWERS = {
    "parallel": "Filed: the records agree on a shared revision with two distinct imprints.",
    "shared": "The two sources agree on the same revision and imprint. No parallel-imprint note filed.",
    "different": "The sources agree the revisions differ. No parallel-imprint note filed.",
    "conflict": "The printed credits disagree with the register on a revision or imprint. I didn't file a new relation.",
    "missing": "One printed colophon is missing. The register alone isn't enough to file the relation.",
}


def _reconcile(outcome):
    trace = (
        RECONCILE,
        Call("register", pair="{pair}", save_as="entry"),
        Call("scan", scan="{entry.scan}"),
    )
    if outcome == "parallel":
        trace += (Call("file", pair="{pair}", scan="{entry.scan}", save_as="receipt"),)
    return Task(
        outcome,
        ((*trace, Assistant((ANSWERS[outcome],))),),
        partial(_cases, outcome=outcome),
    )


def _lookup(tool, parameter, prompts, reply):
    return Task(
        tool,
        (
            (
                User(prompts),
                Call(tool, **{parameter: "{" + parameter + "}"}),
                Assistant((reply,)),
            ),
        ),
        _cases,
    )


PAIR = Parameter(("pair", "register_key"))
SCAN = Parameter(("scan", "colophon_set"))
IMPRINT = Parameter(("imprint", "imprint_code"))
SCHEMA = Schema(
    id="exhibition_brochure_edition_parallel_imprint",
    tools=(
        Tool(
            "register",
            ("publication_register", "read_pair_register"),
            (
                "Read a pair's registered revisions and imprints.",
                "Find register entries and their colophon set.",
            ),
            (PAIR,),
        ),
        Tool(
            "scan",
            ("read_colophons", "inspect_printed_credits"),
            (
                "Read the credits as printed on copies in a scan set.",
                "Retrieve transcribed brochure colophons.",
            ),
            (SCAN,),
        ),
        Tool(
            "issuer",
            ("imprint_owner", "publisher_authority"),
            (
                "Resolve an imprint code to its publisher.",
                "Read the authority entry for an imprint.",
            ),
            (IMPRINT,),
        ),
        Tool(
            "file",
            ("file_parallel_note", "record_imprint_relation"),
            (
                "File parallel imprints given a confirming scan set.",
                "Save a verified parallel-imprint note.",
            ),
            (PAIR, SCAN),
        ),
        Tool(
            "note",
            ("read_relation_note", "look_up_imprint_note"),
            (
                "Read the currently filed relation.",
                "Look up a pair's existing catalog note.",
            ),
            (PAIR,),
        ),
    ),
    tasks=(
        *(_reconcile(outcome) for outcome in ANSWERS),
        _lookup(
            "register",
            "pair",
            (
                "Get the register entry for {pair}; don't reconcile it.",
                "Pull the registered revision and imprint for each copy in {pair}.",
                "Read just the publication register for {pair}.",
            ),
            "Register entries (revision/imprint): {result}.",
        ),
        _lookup(
            "scan",
            "scan",
            (
                "Transcribe the printed credits from {scan}.",
                "Show the actual colophons in scan set {scan}, not the register entries.",
                "What can you read on the printed colophons in {scan}?",
            ),
            "Printed colophons: {result}.",
        ),
        _lookup(
            "issuer",
            "imprint",
            (
                "Who publishes under {imprint}?",
                "Resolve imprint code {imprint} to its owner.",
                "Get the publisher authority entry for {imprint}, not its sponsor.",
            ),
            "Publisher: {result.publisher}.",
        ),
        _lookup(
            "note",
            "pair",
            (
                "Someone mentioned parallel imprints for {pair}. Is there a note on file?",
                "See if {pair} already has an imprint relation; don't file anything.",
                "What relation has already been recorded for {pair}?",
            ),
            "Relation note: {result.relation}.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    key: (direct_case, resolve)
    for key, resolve in (
        ("register", _register),
        ("scan", _scan),
        ("issuer", _issuer),
        ("file", _file),
        ("note", _note),
    )
}
