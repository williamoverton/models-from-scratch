"""Compare finished-display convention keys against independent photo notes."""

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
    rng = Random(8106)
    rows = {}

    def photo(mounted, flipped):
        visible = rng.choice((mounted, mounted, mounted, flipped))
        return {
            mark: position for mark, position in visible.items() if rng.randrange(5)
        }

    scopes = ["shared", "narrowing", "mixed", "open", "open"] * 6
    rng.shuffle(scopes)
    for bay, bundle, proof, scope in zip(
        rng.sample(range(100, 900), 30),
        rng.sample(range(1100, 9900), 30),
        rng.sample(range(100, 900), 30),
        scopes,
    ):
        anchor, first, second = rng.sample(("dot", "bar", "star", "ring", "cross"), 3)
        common, first_position, second_position = rng.sample(
            ("left", "right", "near", "far"), 3
        )
        primary = {anchor: common, first: first_position, second: second_position}
        alternate = {anchor: common, first: second_position, second: first_position}
        mounted, flipped = (
            (primary, alternate) if rng.randrange(2) else (alternate, primary)
        )
        if scope == "shared":
            a, b = {anchor: common}, {anchor: common}
        elif scope in ("narrowing", "mixed"):
            a_mark, b_mark = rng.choices((first, second), k=2)
            a = {a_mark: mounted[a_mark]}
            b = {b_mark: mounted[b_mark]} if scope == "narrowing" else {anchor: common}
            if rng.randrange(2):
                a, b = b, a
        else:
            a, b = photo(mounted, flipped), photo(mounted, flipped)
        posted = rng.choice(("Studio", "Venue"))
        rows[f"B{bay}"] = (f"K{bundle}", f"P{proof}", primary, alternate, a, b, posted)
    return rows


BAYS = _fixtures()
BUNDLES = {row[0]: row for row in BAYS.values()}
PROOFS = {row[1]: row for row in BAYS.values()}


def _cases(rng, count):
    for bay in rng.choices(tuple(BAYS), k=count):
        yield {"bay": bay}


def _key(bay):
    bundle, _, studio, venue, *_ = BAYS[bay]
    return {"Studio": studio, "Venue": venue, "bundle": bundle}


def _photos(bay):
    _, _, _, _, installer, visitor, _ = BAYS[bay]
    return {"installer": installer, "visitor": visitor}


def _compatible(keys, photo):
    return {
        name
        for name, key in keys.items()
        if all(key.get(mark) == position for mark, position in photo.items())
    }


def _witness_sets(studio, venue, installer, visitor):
    keys = {"Studio": studio, "Venue": venue}
    return _compatible(keys, installer), _compatible(keys, visitor)


def _compare(bundle):
    _, proof, studio, venue, installer, visitor, _ = BUNDLES[bundle]
    a, b = _witness_sets(studio, venue, installer, visitor)
    common = a & b
    if not common:
        finding = "Photos conflict; keep Studio and Venue as disputed alternatives."
    elif len(common) == 2:
        finding = "Neither photo distinguishes the keys; retain both correspondences."
    else:
        name = next(iter(common))
        if a == b:
            finding = f"Both photos independently narrow the correspondence to {name}."
        else:
            witness = "installer" if a == common else "visitor"
            finding = f"Only {name} fits the combined readings; only the {witness} photo distinguishes the keys."
    return {"finding": finding, "proof": proof}


def _label(bay):
    return {"printed": BAYS[bay][-1]}


def _verify(proof):
    _, _, studio, venue, installer, visitor, printed = PROOFS[proof]
    a, b = _witness_sets(studio, venue, installer, visitor)
    if not a & b:
        verdict = "is unresolved because the photos conflict"
    elif a == b == {printed}:
        verdict = "is supported independently by both photos"
    elif a == b and printed not in a:
        verdict = "is ruled out independently by both photos"
    elif printed not in a & b:
        witness = "installer" if printed not in a else "visitor"
        verdict = f"is ruled out by the {witness} photo only"
    else:
        verdict = (
            "is compatible with both photos but not independently verified by both"
        )
    return {"printed": printed, "verdict": verdict}


BAY = Parameter(("bay", "display_bay"))
SCHEMA = Schema(
    id="origami_display_convention_witness_comparison",
    tools=(
        Tool(
            "keys",
            ("read_display_keys", "get_convention_maps"),
            (
                "Read candidate mark mappings and the comparison bundle.",
                "Look up the two display convention keys.",
            ),
            (BAY,),
        ),
        Tool(
            "photos",
            ("read_photo_notes", "show_witness_photos"),
            (
                "Read installer and visitor photo transcriptions.",
                "Show what each independent photo recorded.",
            ),
            (BAY,),
        ),
        Tool(
            "compare",
            ("compare_display_keys", "reconcile_photo_witnesses"),
            (
                "Compare both candidate keys with two photos by bundle.",
                "Assess correspondence using an indexed evidence bundle.",
            ),
            (Parameter(("bundle", "key_bundle")),),
        ),
        Tool(
            "label",
            ("read_posted_convention", "show_wall_card"),
            (
                "Read the convention name printed on the wall card.",
                "Look up the posted claim, not its correctness.",
            ),
            (BAY,),
        ),
        Tool(
            "verify",
            ("verify_posted_convention", "audit_wall_claim"),
            (
                "Check the wall claim against both independent photos by proof ref.",
                "Audit the posted key using a photo-comparison proof reference.",
            ),
            (Parameter(("proof", "proof_ref")),),
        ),
    ),
    tasks=(
        Task(
            "key_text",
            (
                (
                    User(
                        (
                            "What are the two printed keys for bay {bay}?",
                            "Give me the Studio and Venue mappings for {bay}.",
                            "Which positions does each convention assign to the marks in {bay}?",
                        )
                    ),
                    Call("keys"),
                    Assistant(("Studio: {result.Studio}. Venue: {result.Venue}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "raw_witnesses",
            (
                (
                    User(
                        (
                            "What did the two photos of {bay} actually show?",
                            "Read the installer and visitor photo notes for bay {bay}.",
                            "For {bay}, list the marks the two photographers could read, separately.",
                        )
                    ),
                    Call("photos"),
                    Assistant(
                        ("Installer: {result.installer}. Visitor: {result.visitor}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "correspondence",
            (
                (
                    User(
                        (
                            "Which convention fits the witnessed positions in {bay}? Keep both if unresolved.",
                            "Compare the keys against both shots of {bay}; don't force a mapping.",
                            "Reconcile the candidates for {bay}; say when only one witness distinguishes them.",
                        )
                    ),
                    Call("keys", save_as="keys"),
                    Call("compare", bundle="{keys.bundle}"),
                    Assistant(("{result.finding}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "label_text",
            (
                (
                    User(
                        (
                            "Which convention does the wall card for {bay} name?",
                            "Just read the posted convention in {bay}, not the photo evidence.",
                            "For {bay}, what key is claimed on the wall label?",
                        )
                    ),
                    Call("label"),
                    Assistant(("The wall card names {result.printed}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "audit_label",
            (
                (
                    User(
                        (
                            "Do both photos substantiate the posted key in bay {bay}?",
                            "Audit the wall convention claim for {bay} against the independent shots.",
                            "Check whether the label of {bay} matches its photo evidence.",
                        )
                    ),
                    Call("keys", save_as="keys"),
                    Call("compare", save_as="comparison", bundle="{keys.bundle}"),
                    Call("verify", proof="{comparison.proof}"),
                    Assistant(
                        (
                            "{comparison.finding} The posted {result.printed} claim {result.verdict}.",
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
    "keys": (direct_case, _key),
    "photos": (direct_case, _photos),
    "compare": (direct_case, _compare),
    "label": (direct_case, _label),
    "verify": (direct_case, _verify),
}
