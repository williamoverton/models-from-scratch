"""Use a signed variant declaration and independent register assignments to interpret numbering."""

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


OUTCOMES = (
    "shared",
    "separate",
    "stale_index",
    "unsigned",
    "wrong_pair",
    "conflict",
    "missing",
)
VARIANTS = ("graphite", "sepia", "indigo", "ochre", "carmine", "slate", "moss", "sand")


def _mode(left_series, right_series):
    return "shared" if left_series == right_series else "separate"


def _fixtures():
    rng = Random(34813)
    size = 192
    identifiers = rng.sample(range(0x100000, 0x1000000), size * len(OUTCOMES))
    receipts = rng.sample(range(0x100000, 0x1000000), len(identifiers))
    rows = {}
    pools = {outcome: [] for outcome in OUTCOMES}
    index = {}
    for outcome in OUTCOMES:
        for _ in range(size):
            edition = f"ED-{identifiers.pop():06X}"
            left, right, other = rng.sample(VARIANTS, 3)
            first, second, spare = rng.sample(tuple("KLMNPQRST"), 3)
            shared = outcome == "shared" or (
                outcome != "separate" and rng.choice((False, True))
            )
            assigned = (first, first if shared else second)
            side = rng.randrange(2)
            declared_pair = [left, right]
            if outcome == "wrong_pair":
                declared_pair[side] = other
            signed = outcome != "unsigned"
            policy = {
                "signature": "signed" if signed else "unsigned",
                "a": declared_pair[0],
                "b": declared_pair[1],
                "series_a": assigned[0],
                "series_b": assigned[1],
            }
            registered = list(assigned)
            if outcome == "conflict":
                registered[side] = spare
            elif outcome == "missing":
                registered[side] = "not indexed"
            number = rng.randint(1, 48)
            # Separate series may reuse a number; differing numbers alone don't establish separation.
            other_number = (
                rng.randint(number + 1, 60)
                if shared
                else rng.choice((number, number + 1))
            )
            register = {"series_a": registered[0], "series_b": registered[1]}
            labels = [str(number), str(other_number)]
            if outcome == "missing":
                labels[side] = "—"
            marks = ", ".join(labels)
            receipt = f"{receipts.pop():06X}"
            rows[edition] = ((left, right), policy, register, receipt, marks)
            if outcome in ("shared", "separate", "stale_index"):
                expected = _mode(*assigned)
                index[receipt] = (
                    ("separate" if shared else "shared")
                    if outcome == "stale_index"
                    else expected
                )
            pools[outcome].append(edition)
    return rows, pools, index


ROWS, POOLS, INDEX = _fixtures()


def _declaration(edition):
    return ROWS[edition][1]


def _series(edition, variant_a, variant_b):
    pair, _, register, _, _ = ROWS[edition]
    return register if pair == (variant_a, variant_b) else {"status": "pair absent"}


def _record(edition, variant_a, variant_b, interpretation):
    pair, policy, register, receipt, _ = ROWS[edition]
    declared = (policy["series_a"], policy["series_b"])
    if (
        pair == (variant_a, variant_b) == (policy["a"], policy["b"])
        and policy["signature"] == "signed"
        and declared == (register["series_a"], register["series_b"])
        and interpretation == _mode(*declared)
    ):
        return {"receipt": receipt}
    return {"status": "not filed"}


def _index(receipt):
    return {"interpretation": INDEX.get(receipt, "not indexed")}


def _cases(rng, count, *, outcome=None):
    pool = tuple(ROWS) if outcome is None else POOLS[outcome]
    for edition in rng.sample(pool, count):
        pair, _, register, _, _ = ROWS[edition]
        yield {
            "edition": edition,
            "left": pair[0],
            "right": pair[1],
            "mode": _mode(register["series_a"], register["series_b"]),
        }


ADJUDICATE = User(
    (
        "Are {left} and {right} in {edition} numbered together or separately? File the interpretation only if the signed declaration and register agree, then check the index.",
        "For {edition} ({left}, {right}), reconcile the declared series with actual assignments. Record and verify the interpretation if both support it.",
        "Resolve the numbering for {left} and {right} in {edition}. Update the interpretation only from matching signed and register evidence; verify any filing.",
    )
)
DECLARATION = Call("declaration", edition="{edition}", save_as="document")
PAIR_ARGS = {"edition": "{edition}", "variant_a": "{left}", "variant_b": "{right}"}
SERIES = Call("series", **PAIR_ARGS, save_as="register")
REPLIES = {
    "shared": "Both variants use series {register.series_a}; the index confirms shared numbering ({filing.receipt}).",
    "separate": "Series {register.series_a} and {register.series_b} are separate; the index confirms the interpretation ({filing.receipt}).",
    "stale_index": "The records support {mode} numbering. Receipt {filing.receipt} was issued, but the index shows {readback.interpretation}; verification failed.",
    "unsigned": "The register matches the assignments, but the declaration is unsigned. I did not file an interpretation.",
    "wrong_pair": "The declaration covers {document.a} and {document.b}, not the requested pair. No interpretation filed.",
    "conflict": "The declaration assigns {document.series_a} / {document.series_b}, but the register shows {register.series_a} / {register.series_b} in pair order. No interpretation filed.",
    "missing": "The register is missing one requested variant's series ({left}: {register.series_a}; {right}: {register.series_b}). No interpretation filed.",
}


def _review(outcome):
    steps = (ADJUDICATE, DECLARATION, SERIES)
    if outcome in ("shared", "separate", "stale_index"):
        steps += (
            Call("record", **PAIR_ARGS, interpretation="{mode}", save_as="filing"),
            Call("index", receipt="{filing.receipt}", save_as="readback"),
        )
    return Task(
        outcome,
        ((*steps, Assistant((REPLIES[outcome],))),),
        partial(_cases, outcome=outcome),
    )


def _lookup(name, prompts, call, reply):
    return Task(name, ((User(prompts), call, Assistant((reply,))),), _cases)


EDITION = Parameter(("edition", "edition_ref"))
PAIR = (
    EDITION,
    Parameter(("variant_a", "first_variant")),
    Parameter(("variant_b", "second_variant")),
)
SCHEMA = Schema(
    "print_edition_variant_numbering_interpretation",
    (
        Tool(
            "declaration",
            ("read_variant_declaration", "lookup_series_statement"),
            (
                "Read the edition's filed numbering declaration.",
                "Retrieve declared variants, series, and signature status.",
            ),
            (EDITION,),
        ),
        Tool(
            "series",
            ("read_variant_series", "lookup_number_assignments"),
            (
                "Read the two variants' register assignments.",
                "Retrieve the registered series for the pair.",
            ),
            PAIR,
        ),
        Tool(
            "record",
            ("file_numbering_mode", "post_variant_interpretation"),
            (
                "File shared or separate numbering for a variant pair.",
                "Record the supported pair interpretation and return a receipt.",
            ),
            (*PAIR, Parameter(("interpretation", "numbering_mode"))),
        ),
        Tool(
            "index",
            ("read_numbering_index", "check_filed_interpretation"),
            (
                "Read the published interpretation by receipt.",
                "Check the independent interpretation index for a filing receipt.",
            ),
            (Parameter(("receipt", "filing_ref")),),
        ),
        Tool(
            "marks",
            ("read_edition_labels", "list_numbered_marks"),
            (
                "Read example impression labels without series assignments.",
                "List the marks on file for the requested pair.",
            ),
            PAIR,
        ),
    ),
    (
        *(_review(outcome) for outcome in OUTCOMES),
        _lookup(
            "declare_only",
            (
                "What variant series are written in the declaration for {edition}?",
                "Read the filed numbering statement for {edition}; don't interpret it.",
                "What's the signature status and variant mapping on {edition}'s declaration?",
            ),
            DECLARATION,
            "{document.signature}: {document.a} → {document.series_a}; {document.b} → {document.series_b}.",
        ),
        _lookup(
            "marks_only",
            (
                "For {edition}, what example marks are filed for {left} and {right}? Just the labels.",
                "Read the recorded impression labels for {left} and {right} in {edition}, not series.",
                "Which number marks show up on the examples for {edition}'s {left} and {right} variants?",
            ),
            Call("marks", **PAIR_ARGS),
            "The recorded marks in pair order are {result.marks}.",
        ),
        _lookup(
            "series_only",
            (
                "Which register series are {left} and {right} assigned to in {edition}?",
                "Read the series assignments in the register for {edition}: {left} and {right}.",
                "Look up the current registered series for {left} and {right}, edition {edition}.",
            ),
            SERIES,
            "{left}: {register.series_a}; {right}: {register.series_b}.",
        ),
    ),
    offer_all_tools=True,
)


def _marks(edition, variant_a, variant_b):
    pair, _, _, _, marks = ROWS[edition]
    return {"marks": marks if pair == (variant_a, variant_b) else "pair absent"}


SIMULATIONS = {
    "declaration": (direct_case, _declaration),
    "series": (direct_case, _series),
    "record": (direct_case, _record),
    "index": (direct_case, _index),
    "marks": (direct_case, _marks),
}
