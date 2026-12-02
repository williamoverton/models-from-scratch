"""Record dependency-only seals for an inert index of math-group cards."""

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


def _links(card):
    rng = Random(f"dependency/worksheet/{card}")
    edition = rng.choice(("Lark", "Reed", "Aster"))
    numbers = rng.sample(range(1, 21), rng.randint(1, 3))
    exact = ",".join(f"{edition}/{n}@{rng.randint(1, 4)}" for n in sorted(numbers))
    state = rng.choice(("confirmed", "confirmed", "unreviewed"))
    gate = "all linked revisions checked" + rng.choice(
        ("", " + chair signoff", f" + day {rng.randint(5, 20)} reached")
    )
    return {"links": exact, "condition": gate, "review": state}


def _seal(card, links, condition):
    proof = _links(card)
    if (proof["review"], proof["links"], proof["condition"]) != (
        "confirmed",
        links,
        condition,
    ):
        return {"status": "not recorded"}
    return {"status": "recorded"}


def _access(card):
    rng = Random(f"dependency/access/{card}")
    return {
        "visibility": rng.choice(
            ("facilitators only", "metadata catalog only", "members only")
        )
    }


def _issued_revision(card):
    return Random(f"dependency/issued/{card}").randint(10, 29)


def _stored(card):
    rng = Random(f"dependency/desk/{card}")
    return {"revision": f"s{_issued_revision(card) - rng.choice((0, 0, 0, 1))}"}


def _mirror(card, expected):
    # Both ledgers capture the issued revisions independently and can lag.
    rng = Random(f"dependency/mirror/{card}")
    observed = f"s{_issued_revision(card) - rng.choice((0, 0, 1, 2))}"
    return {
        "observed": observed,
        "comparison": "matches" if observed == expected else "differs",
    }


def _cases(rng, count, *, confirmed=None):
    while count:
        card = f"D{rng.randrange(10000, 99999)}"
        if (
            confirmed is not None
            and (_links(card)["review"] == "confirmed") != confirmed
        ):
            continue
        yield {"card": card}
        count -= 1


CARD = Parameter(("card", "card_ref"))
APPLY = User(
    (
        "For {card}, record the exact exercise links and release condition if the worksheet is confirmed. Leave access alone.",
        "Set the dependency seal for {card} from the reviewed worksheet only. Don't grant access.",
        "Copy the confirmed exercise dependencies and its release rule into {card}'s seal, if reviewed. No visibility changes.",
    )
)
PREVIEW = User(
    (
        "Which exercise revisions and release rule are on the worksheet for {card}? Read only.",
        "Preview {card}'s dependency inputs without recording a seal.",
        "Show the proposed dependency list, review state, and release condition for {card}. Don't apply them.",
    )
)
ACCESS = User(
    (
        "Who currently has catalog access to {card}? Don't change any permissions.",
        "Check the recorded visibility for {card}, not whether its exercises are complete.",
        "What's the access setting on {card}? Metadata only, please.",
    )
)
DESK = User(
    (
        "What seal revision is filed at the desk for {card}? Just the filed revision.",
        "Read the primary seal ledger for {card}; no mirror check this time.",
        "Give me {card}'s current desk revision without reconciling the replica.",
    )
)
AUDIT = User(
    (
        "Does the independent mirror for {card} match the seal revision filed at the desk?",
        "Check whether {card}'s mirrored seal is still on the same revision as the desk record.",
        "Compare the seal revision shown by the replica with the primary desk ledger for {card}.",
    )
)

SCHEMA = Schema(
    id="math_group_solution_card_dependency_seal",
    tools=(
        Tool(
            "links",
            ("read_exercise_links", "get_seal_worksheet"),
            (
                "Read exact exercise links, review state and release condition.",
                "Get dependency policy inputs, not access rights.",
            ),
            (CARD,),
        ),
        Tool(
            "seal",
            ("set_dependency_seal", "record_link_policy"),
            (
                "Record confirmed links and release condition without changing access.",
                "Apply an exact reviewed dependency seal to the index only.",
            ),
            (
                CARD,
                Parameter(("links", "exercise_revisions")),
                Parameter(("condition", "release_rule")),
            ),
        ),
        Tool(
            "access",
            ("read_card_visibility", "get_card_access_label"),
            (
                "Read catalog access metadata.",
                "Read who can see the card entry, not its answers.",
            ),
            (CARD,),
        ),
        Tool(
            "stored",
            ("read_desk_seal_revision", "get_primary_seal_revision"),
            (
                "Read the seal revision filed at the desk.",
                "Get the primary seal ledger revision.",
            ),
            (CARD,),
        ),
        Tool(
            "mirror",
            ("compare_mirror_seal", "check_replica_revision"),
            (
                "Compare the replica's observed seal revision with an expected revision.",
                "Read the mirror and check its seal revision against the supplied value.",
            ),
            (CARD, Parameter(("expected", "desk_revision"))),
        ),
    ),
    tasks=(
        Task(
            "apply_confirmed_links",
            (
                (
                    APPLY,
                    Call("links", save_as="proof", card="{card}"),
                    Call(
                        "seal",
                        card="{card}",
                        links="{proof.links}",
                        condition="{proof.condition}",
                    ),
                    Assistant(
                        (
                            "Dependency seal {result.status}. Catalog access was not changed.",
                        )
                    ),
                ),
            ),
            partial(_cases, confirmed=True),
        ),
        Task(
            "hold_unreviewed_worksheet",
            (
                (
                    APPLY,
                    Call("links", card="{card}"),
                    Assistant(
                        (
                            "The worksheet is {result.review}, so I didn't set a seal or change access.",
                        )
                    ),
                ),
            ),
            partial(_cases, confirmed=False),
        ),
        Task(
            "preview_policy",
            (
                (
                    PREVIEW,
                    Call("links", card="{card}"),
                    Assistant(
                        (
                            "Worksheet ({result.review}): {result.links}. Release condition: {result.condition}. Nothing was recorded.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_access_only",
            (
                (
                    ACCESS,
                    Call("access", card="{card}"),
                    Assistant(
                        (
                            "Catalog visibility: {result.visibility}. I didn't change access.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_filed_revision",
            (
                (
                    DESK,
                    Call("stored", card="{card}"),
                    Assistant(("The desk lists seal revision {result.revision}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "audit_mirror",
            (
                (
                    AUDIT,
                    Call("stored", save_as="desk", card="{card}"),
                    Call("mirror", card="{card}", expected="{desk.revision}"),
                    Assistant(
                        (
                            "Mirror: {result.observed}; desk: {desk.revision}. The mirror {result.comparison}.",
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
    "links": (direct_case, _links),
    "seal": (direct_case, _seal),
    "access": (direct_case, _access),
    "stored": (direct_case, _stored),
    "mirror": (direct_case, _mirror),
}
