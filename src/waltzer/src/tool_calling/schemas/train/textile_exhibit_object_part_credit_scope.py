"""Resolve textile credits at the exact accession node, without inheritance."""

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


_DONORS = (
    "Meadow Fund",
    "Marsh Circle",
    "Rowan Trust",
    "Northwick Guild",
    "Alder Family",
    "May Workshop",
)
_PARTS = (
    ("lining", "outer cloth"),
    ("mount", "binding"),
    ("sleeve", "yoke"),
    ("backing", "border"),
)
_SCOPES = ("exact", "ancestor", "descendant", "sibling", "unrelated")


def _fixtures():
    rng = Random(77239)
    refs = iter(rng.sample(range(0x10000, 0x100000), 240 * len(_SCOPES) * 2 * 8))
    accessions, cards, deeds, receipts, cases = {}, {}, {}, {}, []
    for scope in _SCOPES:
        for agrees in (False, True):
            for _ in range(240):
                whole, one, two, other, root, card, deed, receipt = (
                    f"{next(refs):05X}" for _ in range(8)
                )
                part_a, part_b = rng.choice(_PARTS)
                accessions.update(
                    {
                        whole: ("whole textile", None),
                        one: (part_a, whole),
                        two: (part_b, whole),
                        root: ("whole textile", None),
                        other: (part_a, root),
                    }
                )
                parts = (one, two)
                if scope == "exact":
                    target = holder = rng.choice((whole, *parts))
                elif scope == "ancestor":
                    target, holder = rng.choice(parts), whole
                elif scope == "descendant":
                    target, holder = whole, rng.choice(parts)
                elif scope == "sibling":
                    target, holder = rng.sample(parts, 2)
                else:
                    target, holder = (
                        rng.choice((whole, *parts)),
                        rng.choice((root, other)),
                    )
                donor = rng.choice(_DONORS)
                signed_holder, signed_donor = holder, donor
                if not agrees:
                    if rng.randrange(2):
                        signed_holder = rng.choice(
                            tuple(
                                n for n in (whole, one, two, root, other) if n != holder
                            )
                        )
                    else:
                        signed_donor = rng.choice(
                            tuple(n for n in _DONORS if n != donor)
                        )
                cards[card] = holder, donor, deed
                deeds[deed] = signed_holder, signed_donor
                if target == holder == signed_holder and donor == signed_donor:
                    receipts[target, deed, donor] = receipt
                cases.append((dict(node=target, card=card), scope, agrees))
    return accessions, cards, deeds, receipts, cases


_ACCESSIONS, _CARDS, _DEEDS, _RECEIPTS, _CASES = _fixtures()


def _node(node):
    part, parent = _ACCESSIONS[node]
    return {"part": part, "parent": parent or "none; top-level"}


def _card(card):
    node, credit, _ = _CARDS[card]
    return {"node": node, "credit": credit}


def _preview(node, card):
    holder, credit, deed = _CARDS[card]
    if holder == node:
        return {"match": True, "credit": credit, "deed": deed}
    return {
        "match": False,
        "target": _ACCESSIONS[node][0],
        "holder": holder,
        "part": _ACCESSIONS[holder][0],
    }


def _deed(deed):
    node, credit = _DEEDS[deed]
    return {"node": node, "credit": credit}


def _stage(node, deed, credit):
    receipt = _RECEIPTS.get((node, deed, credit))
    if receipt is None:
        return {"status": "refused"}
    return {"receipt": receipt}


def _cases(rng, count, *, scopes=_SCOPES, agrees=None):
    return rng.sample(
        [
            fields
            for fields, scope, signed in _CASES
            if scope in scopes and (agrees is None or signed == agrees)
        ],
        count,
    )


def _task(task_id, request, reply, *calls, **criteria):
    return Task(
        task_id, ((request, *calls, Assistant((reply,))),), partial(_cases, **criteria)
    )


_NODE = Parameter(("node", "accession_node"))
_CARD = Parameter(("card", "credit_record"))
_DEED = Parameter(("deed", "agreement_ref"))
_PREVIEW = Call("preview", save_as="match", node="{node}", card="{card}")
_SIGNED = Call("deed", save_as="signed", deed="{match.deed}")
_EXACT = ("exact",)
_OTHER = tuple(scope for scope in _SCOPES if scope != "exact")
_PREVIEW_ONLY = User(
    (
        "Does credit card {card} apply to accession node {node} itself? Just preview that scope.",
        "Compare {card} with node {node}; tell me whether they're an exact scope match. No edits.",
        "Check whether {node} can use credit card {card} on scope alone. Don't stage anything.",
    )
)
_APPLY = User(
    (
        "Stage the credit from {card} for {node} only if that exact node and credit agree with the signed deed. Otherwise leave it alone.",
        "For {node}, use card {card} only if it's scoped to this node and the deed confirms both scope and credit. Stage it if confirmed.",
        "Put the credit from {card} into the draft for {node} if the card is an exact match and its deed backs the same node and wording. No changes if either check fails.",
    )
)

SCHEMA = Schema(
    "textile_exhibit_object_part_credit_scope",
    (
        Tool(
            "node",
            ("read_accession_node", "lookup_part_parent"),
            (
                "Read an accession node's part and parent.",
                "Look up a textile's place in the accession hierarchy.",
            ),
            (_NODE,),
        ),
        Tool(
            "card",
            ("read_credit_card", "lookup_catalog_credit"),
            (
                "Read the node and credit listed on one card.",
                "Retrieve a catalog credit exactly as filed.",
            ),
            (_CARD,),
        ),
        Tool(
            "preview",
            ("preview_credit_scope", "compare_credit_node"),
            (
                "Match one card to the exact node; gives a deed ref on a match.",
                "Check credit applicability without staging.",
            ),
            (_NODE, _CARD),
        ),
        Tool(
            "deed",
            ("read_signed_deed", "inspect_credit_agreement"),
            (
                "Read the deed's signed node and credit.",
                "Check the original agreement's credit and accession node.",
            ),
            (_DEED,),
        ),
        Tool(
            "stage",
            ("stage_node_credit", "save_draft_credit"),
            (
                "Stage wording only when the card and its deed both name that credit and exact node.",
                "Save a draft credit when the linked card and signed agreement match the supplied node and wording.",
            ),
            (_NODE, _DEED, Parameter(("credit", "wording"))),
        ),
    ),
    (
        _task(
            "accession_parent",
            User(
                (
                    "Where in the accession tree is {node}?",
                    "Read the part and parent for {node}.",
                    "Is {node} a whole textile or a component? Give its recorded parent.",
                )
            ),
            "Part: {result.part}; parent: {result.parent}.",
            Call("node", node="{node}"),
        ),
        _task(
            "credit_as_filed",
            User(
                (
                    "Whose credit is on card {card}, and which node does it name?",
                    "Transcribe the credit and accession node filed under {card}.",
                    "Read card {card} as written. I don't need an applicability decision.",
                )
            ),
            "Card {card}: {result.credit}, node {result.node}.",
            Call("card", card="{card}"),
        ),
        _task(
            "preview_exact",
            _PREVIEW_ONLY,
            "Yes, {match.credit} is indexed on {node} itself. No changes.",
            _PREVIEW,
            scopes=_EXACT,
        ),
        _task(
            "preview_other_node",
            _PREVIEW_ONLY,
            "No. The card belongs to {match.holder} ({match.part}), not {node} ({match.target}). No changes.",
            _PREVIEW,
            scopes=_OTHER,
        ),
        _task(
            "stage_confirmed",
            _APPLY,
            "Staged {signed.credit} on {signed.node}. Receipt: {result.receipt}.",
            _PREVIEW,
            _SIGNED,
            Call("stage", node="{node}", deed="{match.deed}", credit="{signed.credit}"),
            scopes=_EXACT,
            agrees=True,
        ),
        _task(
            "stage_wrong_node",
            _APPLY,
            "The card is for {match.holder} ({match.part}), not {node} ({match.target}). I didn't stage a credit.",
            _PREVIEW,
            scopes=_OTHER,
        ),
        _task(
            "stage_deed_conflict",
            _APPLY,
            "The card lists {match.credit} for {node}, but the deed lists {signed.credit} for {signed.node}. Nothing staged.",
            _PREVIEW,
            _SIGNED,
            scopes=_EXACT,
            agrees=False,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("node", _node),
        ("card", _card),
        ("preview", _preview),
        ("deed", _deed),
        ("stage", _stage),
    )
}
