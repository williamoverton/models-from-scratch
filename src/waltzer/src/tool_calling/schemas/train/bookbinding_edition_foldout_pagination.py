"""Compare numbered leaves and unnumbered inserts under per-edition rules."""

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
    rng = Random(952187)
    pairs, ledgers, proofs = {}, {}, {}
    editions = iter(rng.sample(range(10000, 99999), 1536))
    cards = iter(rng.sample(range(10000, 99999), 1536))
    for number in rng.sample(range(10000, 99999), 768):
        pair = f"C{number}"
        base = rng.randrange(24, 97, 4)
        members = []
        for delta in (0, rng.choice((-4, -2, 0, 0, 0, 2, 4))):
            edition, proof = f"D{next(editions)}", f"P{next(cards)}"
            ordinary, foldouts, slips = (
                base + delta,
                rng.randint(0, 4),
                rng.randint(0, 3),
            )
            numbered = rng.choice((True, False))
            mode = "numbered" if numbered else "insert"
            counts = [ordinary, foldouts, slips, mode]
            missing = rng.randrange(10)
            if missing < 2:
                counts[3] = "?"
            elif missing == 2:
                counts[rng.randrange(3)] = "?"
            record = " ".join(
                f"{key}={value}"
                for key, value in zip(("ordinary", "foldouts", "slips", "mode"), counts)
            )
            actual = (
                ordinary + (foldouts if numbered else 0),
                slips + (0 if numbered else foldouts),
            )
            tally_error = rng.randrange(10)
            if tally_error == 0:
                observed = str(ordinary), str(slips)
            elif tally_error == 1:
                observed = str(ordinary + foldouts), str(slips + foldouts)
            else:
                observed = tuple(
                    str(max(0, value + rng.choice((-1, 0, 0, 0, 0, 1))))
                    for value in actual
                )
            ledgers[edition] = (record, proof)
            proofs[proof] = observed
            members.append(edition)
        pairs[pair] = tuple(members)
    return pairs, ledgers, proofs


PAIRS, LEDGERS, PROOFS = _fixtures()


def _pair(pair):
    first, second = PAIRS[pair]
    return {"first": first, "second": second}


def _ledger(edition):
    record, proof = LEDGERS[edition]
    return {"record": record, "proof": proof}


def _count_options(record):
    values = dict(part.split("=") for part in record.split())

    def bounds(base, extra):
        lower = sum(int(value) for value in (base, extra) if value != "?")
        return lower, None if "?" in (base, extra) else lower

    mode = values["mode"]
    modes = ("numbered", "insert") if mode == "?" else (mode,)
    options = {}
    for candidate in modes:
        foldouts = values["foldouts"]
        numbered = bounds(
            values["ordinary"], foldouts if candidate == "numbered" else "0"
        )
        inserts = bounds(values["slips"], foldouts if candidate == "insert" else "0")
        options[numbered, inserts] = None
    return tuple(options)


def _describe(options):
    def display(bounds):
        low, high = bounds
        return str(low) if high is not None else f"≥{low}"

    return " or ".join(
        f"{display(numbered)}/{display(inserts)}" for numbered, inserts in options
    )


def _order(first, second):
    def extremes(bounds):
        lower = min(low for low, _ in bounds)
        upper = (
            None
            if any(high is None for _, high in bounds)
            else max(high for _, high in bounds)
        )
        return lower, upper

    first_min, first_max = extremes(first)
    second_min, second_max = extremes(second)
    if first_min == first_max and second_min == second_max:
        if first_min == second_min:
            return "tied"
        larger = "first" if first_min > second_min else "second"
        return f"{larger} has {abs(first_min - second_min)} more"
    for name, lower, other_upper in (
        ("first", first_min, second_max),
        ("second", second_min, first_max),
    ):
        if other_upper is not None and lower > other_upper:
            return f"{name} always has more"
        if other_upper is not None and lower == other_upper:
            return f"{name} has at least as many, possibly tied"
    return "ordering unresolved"


def _compare(first_record, second_record):
    first, second = _count_options(first_record), _count_options(second_record)
    leaf_order = _order(
        tuple(leaves for leaves, _ in first), tuple(leaves for leaves, _ in second)
    )
    insert_order = _order(
        tuple(inserts for _, inserts in first), tuple(inserts for _, inserts in second)
    )
    return {
        "finding": (
            f"Numbered leaves/unnumbered inserts: first {_describe(first)}; second {_describe(second)}. "
            f"Numbered leaves: {leaf_order}; unnumbered inserts: {insert_order}."
        )
    }


def _proof(proof):
    numbered, inserts = PROOFS[proof]
    return {"numbered": numbered, "inserts": inserts}


def _audit(record, observed_numbered, observed_inserts):
    options = _count_options(record)
    seen = int(observed_numbered), int(observed_inserts)

    def includes(bounds, value):
        low, high = bounds
        return low <= value and (high is None or value <= high)

    if not any(
        all(includes(bounds, value) for bounds, value in zip(option, seen))
        for option in options
    ):
        relation = "Mismatch: the proof is not a possible documented pair."
    elif len(options) == 1 and all(low == high for low, high in options[0]):
        relation = "The proof matches."
    else:
        relation = "The proof is possible, but the documented totals are unresolved."
    return {
        "finding": (
            f"Numbered leaves/unnumbered inserts: proof {seen[0]}/{seen[1]}; "
            f"documented {_describe(options)}. {relation}"
        )
    }


def _cases(rng, count):
    for pair in rng.sample(tuple(PAIRS), count):
        edition = rng.choice(PAIRS[pair])
        yield {"pair": pair, "edition": edition, "proof": LEDGERS[edition][1]}


def _task(id, prompts, *steps):
    return Task(id, ((User(prompts), *steps),), _cases)


PAIR = Parameter(("pair", "comparison_card"))
EDITION = Parameter(("edition", "edition_code"))
RECORD = Parameter(("record", "pagination_entry"))
PROOF = Parameter(("proof", "inspection_card"))
SCHEMA = Schema(
    "bookbinding_edition_foldout_pagination",
    (
        Tool(
            "pair",
            ("read_edition_pair", "paired_editions"),
            (
                "Look up both edition IDs in comparison order.",
                "Read the edition references on a comparison card.",
            ),
            (PAIR,),
        ),
        Tool(
            "ledger",
            ("read_pagination_ledger", "edition_foldout_entry"),
            (
                "Read numbered ordinary leaves, foldout leaves, unnumbered slips, foldout mode and proof ID.",
                "Read the ledger: foldout leaves go to numbered leaves or unnumbered inserts; slips are always unnumbered; ? is unknown.",
            ),
            (EDITION,),
        ),
        Tool(
            "compare",
            ("compare_pagination", "foldout_count_delta"),
            (
                "Compare numbered leaves and unnumbered inserts from two ledger records; preserve unknowns.",
                "Apply each edition record's own foldout mode and compare the two sets of totals.",
            ),
            (
                Parameter(("first_record", "left_entry")),
                Parameter(("second_record", "right_entry")),
            ),
        ),
        Tool(
            "proof",
            ("read_proof_pagination", "proof_leaf_counts"),
            (
                "Read independently observed numbered leaves and unnumbered inserts.",
                "Get the hand-counted totals on a bound proof card.",
            ),
            (PROOF,),
        ),
        Tool(
            "audit",
            ("audit_pagination_counts", "reconcile_pagination"),
            (
                "Compare observed proof counts with totals computed from the edition record.",
                "Check separately counted leaves and inserts against documented pagination.",
            ),
            (
                RECORD,
                Parameter(("observed_numbered", "proof_numbered")),
                Parameter(("observed_inserts", "proof_inserts")),
            ),
        ),
    ),
    (
        _task(
            "compare_editions",
            (
                "Compare the two editions on {pair}: numbered leaves and unnumbered inserts. Use each one's own convention.",
                "For comparison card {pair}, work out both pagination counts per edition, leaving unresolved totals unknown.",
                "How do the editions paired on {pair} differ in numbered leaves and unnumbered inserts after applying their foldout rules?",
            ),
            Call("pair", pair="{pair}", save_as="members"),
            Call("ledger", edition="{members.first}", save_as="left"),
            Call("ledger", edition="{members.second}", save_as="right"),
            Call(
                "compare", first_record="{left.record}", second_record="{right.record}"
            ),
            Assistant(
                ("First: {members.first}; second: {members.second}. {result.finding}",)
            ),
        ),
        _task(
            "verify_edition",
            (
                "Does the bound proof for {edition} match documented numbered leaves and unnumbered inserts? Check the actual tally.",
                "Audit {edition}'s pagination against the separate proof count; don't call missing expectations a match.",
                "For {edition}, compare the documented leaf and insert totals with what the finisher counted on the linked proof.",
            ),
            Call("ledger", edition="{edition}", save_as="entry"),
            Call("proof", proof="{entry.proof}", save_as="seen"),
            Call(
                "audit",
                record="{entry.record}",
                observed_numbered="{seen.numbered}",
                observed_inserts="{seen.inserts}",
            ),
            Assistant(("{result.finding}",)),
        ),
        _task(
            "pair_only",
            (
                "Which editions does {pair} refer to, in order? I'm not ready for a pagination comparison.",
                "Just identify the two editions on {pair}; leave the counts alone.",
                "Read the comparison roster for {pair}, first then second, without evaluating pagination.",
            ),
            Call("pair", pair="{pair}"),
            Assistant(("First: {result.first}; second: {result.second}.",)),
        ),
        _task(
            "read_convention",
            (
                "Show me the base counts and foldout convention in {edition}'s ledger, not the proof totals.",
                "What rule and source counts are recorded for {edition}? I only want the spec entry.",
                "Open the pagination ledger for {edition}. Keep missing fields unknown; don't substitute a proof count.",
            ),
            Call("ledger", edition="{edition}"),
            Assistant(("Ledger: {result.record}. A question mark is unspecified.",)),
        ),
        _task(
            "proof_only",
            (
                "Read the hand counts on proof {proof}. I don't have an edition spec to judge whether they're right.",
                "How many numbered leaves and unnumbered inserts were seen on proof {proof}? Don't certify it.",
                "For inspection card {proof}, give observed counts only, no comparison with a spec.",
            ),
            Call("proof", proof="{proof}"),
            Assistant(
                (
                    "Observed: {result.numbered} numbered leaves and {result.inserts} unnumbered inserts. Not checked against an edition spec.",
                )
            ),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, resolver)
    for name, resolver in (
        ("pair", _pair),
        ("ledger", _ledger),
        ("compare", _compare),
        ("proof", _proof),
        ("audit", _audit),
    )
}
