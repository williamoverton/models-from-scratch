"""Compare fictional specimen pairs without treating label matches as directional."""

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

_UNKNOWN = "unclear"


def _tables():
    rng = Random(8923)
    pairs = rng.sample(range(1000, 9999), 1000)
    slips = rng.sample(range(1000, 9999), 1000)
    for i, (pair, slip) in enumerate(zip(pairs, slips)):
        branch = i % 5
        members = tuple(f"M{n}" for n in rng.sample(range(100, 999), 2))
        ranks = rng.sample(range(1, 40), 2)
        labels = rng.sample(("fern", "reed", "moth", "wren", "lark"), 2)
        match = rng.choice((True, False))
        if match:
            labels[1] = labels[0]
        before = int(ranks[1] < ranks[0])
        claimed_first = members[1 - before if branch in (0, 4) else before]
        claimed_labels = "same" if match != (branch in (1, 4)) else "different"
        if branch == 0 and rng.randrange(4) == 0:
            labels[rng.randrange(2)] = None
        elif branch == 1 and rng.randrange(4) == 0:
            ranks[1] = ranks[0]
        elif branch == 3:
            # Gaps may be in either evidence source or on the filed card.
            gap = rng.randrange(5)
            if gap == 0:
                ranks[rng.randrange(2)] = None
            elif gap == 1:
                labels[rng.randrange(2)] = None
            elif gap == 2:
                claimed_first = _UNKNOWN
            elif gap == 3:
                ranks[1] = ranks[0]
            else:
                claimed_labels = _UNKNOWN
        logged = rng.choice(("order", "labels", "none"))
        yield (
            f"P{pair}",
            (f"E{slip}", members, claimed_first, claimed_labels, ranks, labels, logged),
        )


_PAIRS = dict(_tables())
_REFERENCES = {
    ref: (members, ranks, labels)
    for ref, members, _, _, ranks, labels, _ in _PAIRS.values()
}


def _card(pair):
    ref, members, first, labels, _, _, _ = _PAIRS[pair]
    return {"members": "/".join(members), "first": first, "labels": labels, "ref": ref}


def _order(ref):
    members, ranks, _ = _REFERENCES[ref]
    a, b = ranks
    return {
        "first": _UNKNOWN if a is None or b is None or a == b else members[int(b < a)]
    }


def _labels(ref):
    _, _, readings = _REFERENCES[ref]
    a, b = readings
    return {
        "labels": _UNKNOWN
        if a is None or b is None
        else "same"
        if a == b
        else "different"
    }


def _compare(claim, observed):
    if _UNKNOWN in (claim, observed):
        return "insufficient evidence"
    return "agrees" if claim == observed else "contradicted"


def _assessment(pair):
    card = _card(pair)
    ref = card["ref"]
    order_status = _compare(card["first"], _order(ref)["first"])
    labels_status = _compare(card["labels"], _labels(ref)["labels"])
    disputed = [
        name
        for name, status in (("order", order_status), ("labels", labels_status))
        if status == "contradicted"
    ]
    return "+".join(disputed), order_status, labels_status


def _flag(pair, ref, claim):
    disputed, _, _ = _assessment(pair)
    if ref != _card(pair)["ref"] or not disputed or disputed != claim:
        return {"status": "not flagged"}
    return {"status": "flagged"}


def _log(pair):
    return {"prior_flag": _PAIRS[pair][-1]}


def _cases(rng, count, *, outcome=None):
    pool = []
    for pair, (ref, *_) in _PAIRS.items():
        disputed, order_status, labels_status = _assessment(pair)
        unclear = "insufficient evidence" in (order_status, labels_status)
        branch = disputed or ("unclear" if unclear else "matched")
        if outcome is None or branch == outcome:
            pool.append(
                {
                    "pair": pair,
                    "ref": ref,
                    "order_status": order_status,
                    "labels_status": labels_status,
                }
            )
    return rng.sample(pool, count)


PAIR = Parameter(("pair", "pair_id"))
REF = Parameter(("ref", "evidence_ref"))
CARD = Call("card", pair="{pair}", save_as="card")
VERIFY = (
    Call("order", ref="{card.ref}", save_as="sequence"),
    Call("labels", ref="{card.ref}", save_as="label_check"),
)
REVIEW = User(
    (
        "For pair {pair}, compare the card with independent order and label evidence. Flag only claims the evidence contradicts.",
        "Check both claims on {pair} against its references. Flag proven errors only; leave unclear claims alone.",
        "Review {pair}: flag any contradicted first-specimen or label-match claim, but don't flag gaps in evidence.",
    )
)


REPORT = (
    "Order: {order_status} (card first: {card.first}; ledger first: {sequence.first}). "
    "Labels: {labels_status} (card: {card.labels}; slips: {label_check.labels})."
)
NO_FLAG = ((REVIEW, CARD, *VERIFY, Assistant((REPORT + " No flag filed.",))),)


def _flag_trace(claim):
    return (
        (
            REVIEW,
            CARD,
            *VERIFY,
            Call("flag", pair="{pair}", ref="{card.ref}", claim=claim),
            Assistant((REPORT + " " + claim + ": {result.status}.",)),
        ),
    )


SIMULATIONS = {
    "card": (direct_case, _card),
    "order": (direct_case, _order),
    "labels": (direct_case, _labels),
    "flag": (direct_case, _flag),
    "log": (direct_case, _log),
}

SCHEMA = Schema(
    "glaze_registry_sample_pair_ordered_comparison",
    (
        Tool(
            "card",
            ("pair_card", "read_pair_claims"),
            (
                "Read filed order and label claims with evidence ref.",
                "Show recorded pair claims and reference.",
            ),
            (PAIR,),
        ),
        Tool(
            "order",
            ("accession_order", "read_sequence"),
            (
                "Read which specimen came first in the ledger.",
                "Check independent accession order by ref.",
            ),
            (REF,),
        ),
        Tool(
            "labels",
            ("label_agreement", "compare_label_slips"),
            (
                "Read symmetric label agreement from slips.",
                "Check if independently read labels match.",
            ),
            (REF,),
        ),
        Tool(
            "flag",
            ("flag_pair_claims", "note_pair_dispute"),
            (
                "Flag contradicted claims: order, labels, or order+labels.",
                "File proven disagreement for order, labels or order+labels.",
            ),
            (PAIR, REF, Parameter(("claim", "claim_set"))),
        ),
        Tool(
            "log",
            ("old_pair_flag", "pair_flag_log"),
            ("Read prior pair flags.", "Look up a pair's archived dispute."),
            (PAIR,),
        ),
    ),
    (
        Task(
            "view_card",
            (
                (
                    User(
                        (
                            "Read the filed claims for {pair}; don't check the evidence yet.",
                            "What does {pair}'s card say about first specimen and label agreement?",
                            "Give me the claims and evidence ref as entered for {pair}.",
                        )
                    ),
                    CARD,
                    Assistant(
                        (
                            "Card: {card.members}; first {card.first}; labels {card.labels}; ref {card.ref}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_order",
            (
                (
                    User(
                        (
                            "Which specimen came first according to accession reference {ref}?",
                            "Pull the recorded direction from {ref}, not its label agreement.",
                            "From {ref}'s ledger only, can we tell which specimen is earlier?",
                        )
                    ),
                    Call("order", ref="{ref}"),
                    Assistant(("First specimen in the ledger: {result.first}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_labels",
            (
                (
                    User(
                        (
                            "Do the two labels match on the independent slips for {ref}?",
                            "Check {ref} for label agreement only; ordering doesn't matter.",
                            "Were the pair's labels read as the same in reference {ref}?",
                        )
                    ),
                    Call("labels", ref="{ref}"),
                    Assistant(("Independent label comparison: {result.labels}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "view_log",
            (
                (
                    User(
                        (
                            "Did {pair} have an earlier flag in the archive? No new review.",
                            "Which claim was previously flagged for {pair}, if any?",
                            "Read the dispute log for {pair} rather than checking its evidence again.",
                        )
                    ),
                    Call("log", pair="{pair}"),
                    Assistant(("Previous flag: {result.prior_flag}.",)),
                ),
            ),
            _cases,
        ),
        Task("flag_order", _flag_trace("order"), partial(_cases, outcome="order")),
        Task("flag_labels", _flag_trace("labels"), partial(_cases, outcome="labels")),
        Task(
            "flag_both",
            _flag_trace("order+labels"),
            partial(_cases, outcome="order+labels"),
        ),
        Task("leave_matched", NO_FLAG, partial(_cases, outcome="matched")),
        Task("leave_unclear", NO_FLAG, partial(_cases, outcome="unclear")),
    ),
    offer_all_tools=True,
)
