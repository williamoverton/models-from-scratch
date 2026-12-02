"""Use a collection's two-feature variant rule without collapsing card records."""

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

_BORDERS = ("thin rule", "wide rule", "double rule", "serrated", "no border")
_REVERSES = ("split back", "open back", "center rule", "offset rule", "boxed address")


def _observation(rng, domain):
    left, other = rng.sample(domain, 2)
    return rng.choice(
        (
            (left, left),
            (left, left),
            (left, other),
            (other, left),
            (left, "obscured"),
            ("obscured", other),
        )
    )


def _records():
    rng = Random(405721)
    ids = iter(rng.sample(range(1 << 20, 1 << 24), 5 * 4096))
    for _ in range(4096):
        pair, left, right, ticket, receipt = (f"{next(ids):06X}" for _ in range(5))
        axis = rng.choice(("border", "reverse layout"))
        border = _observation(rng, _BORDERS)
        reverse = _observation(rng, _REVERSES)
        field = rng.choice(("open", "open", "open", "locked", "already linked"))
        yield pair, (left, right, ticket, receipt, axis, border, reverse, field)


_PAIRS = dict(_records())
_TICKETS = {row[2]: row for row in _PAIRS.values()}


def _policy(pair):
    _, _, ticket, _, axis, _, _, field = _PAIRS[pair]
    rule = (
        "border differs; reverse layout matches"
        if axis == "border"
        else "border matches; reverse layout differs"
    )
    return {
        "rule": rule,
        "link_field": field,
        **({"ticket": ticket} if field == "open" else {}),
    }


def _border(pair):
    left, right = _PAIRS[pair][5]
    return {"left": left, "right": right}


def _reverse(pair):
    left, right = _PAIRS[pair][6]
    return {"left": left, "right": right}


def _members(pair):
    left, right, *_ = _PAIRS[pair]
    return {"left": left, "right": right}


def _assessment(axis, border, reverse):
    border_same = None if "obscured" in border else border[0] == border[1]
    reverse_same = None if "obscured" in reverse else reverse[0] == reverse[1]
    facts = (
        f"Borders {('cannot be compared (obscured)' if border_same is None else 'match' if border_same else 'differ')}; "
        f"reverse layouts {('cannot be compared (obscured)' if reverse_same is None else 'match' if reverse_same else 'differ')}."
    )
    border_must_match = axis != "border"
    reverse_must_match = not border_must_match
    if (border_same is not None and border_same != border_must_match) or (
        reverse_same is not None and reverse_same != reverse_must_match
    ):
        return False, facts
    if border_same is None or reverse_same is None:
        return None, facts
    return True, facts


def _link(ticket):
    left, right, _, receipt, axis, border, reverse, field = _TICKETS[ticket]
    if left == right or field != "open" or not _assessment(axis, border, reverse)[0]:
        return {"status": "refused"}
    return {"status": "variant link only", "receipt": receipt}


def _cases(rng, count, *, eligible=None):
    pool = []
    for pair, (_, _, _, _, axis, border, reverse, field) in _PAIRS.items():
        passes, facts = _assessment(axis, border, reverse)
        ready = passes is True and field == "open"
        assessment = (
            "The local feature rule is met."
            if passes
            else "There is not enough evidence for the rule."
            if passes is None
            else "That does not meet the local feature rule."
        )
        hold = (
            f"The feature rule is satisfied, but the link field is {field}."
            if passes
            else f"{facts} {assessment}"
        )
        if eligible is None or eligible == ready:
            pool.append(dict(pair=pair, facts=facts, assessment=assessment, hold=hold))
    return rng.sample(pool, count)


UPDATE = User(
    (
        "For pair {pair}, add a printing-variant link only if both visible features meet the local rule and the link field is open. Do not merge the cards.",
        "Check {pair}'s border and reverse layout against its collection's variant rule. If both support the rule and the link is writable, add just that link; keep both records.",
        "Link {pair} as variants only when its front border and back layout satisfy the local rule and the link field is open. Keep the two cards separate.",
    )
)
POLICY = Call("policy", pair="{pair}", save_as="policy")
BORDER = Call("border", pair="{pair}", save_as="border")
REVERSE = Call("reverse", pair="{pair}", save_as="back")
UPDATE_READS = (UPDATE, POLICY, BORDER, REVERSE)
PAIR = Parameter(("pair", "comparison_ref"))

SIMULATIONS = {
    "policy": (direct_case, _policy),
    "border": (direct_case, _border),
    "reverse": (direct_case, _reverse),
    "link": (direct_case, _link),
    "members": (direct_case, _members),
}

SCHEMA = Schema(
    id="postcard_printing_variant_plate_evidence",
    offer_all_tools=True,
    tools=(
        Tool(
            "policy",
            ("preview_variant_link", "read_local_plate_rule"),
            (
                "Read a pair's local feature rule and link-field state.",
                "Get the applicable rule and a ticket if the link field is open.",
            ),
            (PAIR,),
        ),
        Tool(
            "border",
            ("read_front_borders", "inspect_plate_edges"),
            (
                "Compare observed postcard borders without looking at the backs.",
                "Return the front border readings for both pair members.",
            ),
            (PAIR,),
        ),
        Tool(
            "reverse",
            ("read_reverse_layouts", "inspect_card_backs"),
            (
                "Return observed address layouts on both card backs.",
                "Read each pair member's reverse-side layout.",
            ),
            (PAIR,),
        ),
        Tool(
            "link",
            ("record_variant_relationship", "add_plate_variant_link"),
            (
                "Link the prepared pair as variants; do not merge records.",
                "Enter only a printing-variant relation using a preview ticket.",
            ),
            (Parameter(("ticket", "review_ref")),),
        ),
        Tool(
            "members",
            ("read_comparison_cards", "list_pair_members"),
            (
                "Read the two card IDs attached to a comparison.",
                "Look up the separate accessions without comparing features.",
            ),
            (PAIR,),
        ),
    ),
    tasks=(
        Task(
            "link_with_two_features",
            (
                (
                    *UPDATE_READS,
                    Call("link", ticket="{policy.ticket}"),
                    Assistant(
                        (
                            "Added only a printing-variant link. {facts} Both card records remain separate. Receipt: {result.receipt}.",
                        )
                    ),
                ),
            ),
            partial(_cases, eligible=True),
        ),
        Task(
            "withheld_variant_link",
            ((*UPDATE_READS, Assistant(("No link added. {hold} No cards merged.",))),),
            partial(_cases, eligible=False),
        ),
        Task(
            "border_only",
            (
                (
                    User(
                        (
                            "What front borders are visible on the two cards in {pair}? Ignore the backs.",
                            "Show the left and right border readings for {pair}. This is not a variant decision.",
                            "Read the front edge treatment in comparison {pair}, retaining any obscured reading.",
                        )
                    ),
                    BORDER,
                    Assistant(
                        ("Front border — left: {border.left}; right: {border.right}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "reverse_only",
            (
                (
                    User(
                        (
                            "Read the two reverse layouts in {pair}. Do not make a variant decision.",
                            "What address layouts are visible on the backs of pair {pair}?",
                            "Show the left and right back-layout readings for comparison {pair}; leave any obscured value unknown.",
                        )
                    ),
                    REVERSE,
                    Assistant(
                        ("Reverse layout — left: {back.left}; right: {back.right}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "feature_rule_read_only",
            (
                (
                    User(
                        (
                            "Does {pair} meet the local variant rule? Read both features but don't link or merge anything.",
                            "Assess the border and back layout under {pair}'s local rule, without changing the catalogue.",
                            "Check the printing-variant evidence for {pair}. I only need a finding; keep both records and links as they are.",
                        )
                    ),
                    POLICY,
                    BORDER,
                    REVERSE,
                    Assistant(("{facts} {assessment}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "membership_only",
            (
                (
                    User(
                        (
                            "What two postcard accessions are in comparison {pair}? Don't assess features.",
                            "Read the left and right card IDs registered to pair {pair}, without touching the records.",
                            "Which separate catalogue cards belong to {pair}? Just identify them.",
                        )
                    ),
                    Call("members", pair="{pair}"),
                    Assistant(
                        ("Left card: {result.left}. Right card: {result.right}.",)
                    ),
                ),
            ),
            _cases,
        ),
    ),
)
