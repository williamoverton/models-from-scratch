"""Keep original strip authorship distinct from reprint lettering credit."""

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
    rng = Random(82461)
    refs = iter(rng.sample(range(10000, 100000), 8100))
    lettering_staff = ("E. Pike", "J. Moss", "H. Vale", "R. Moon")
    authors = ("M. Thimble", "P. Lark", "O. Verne", "S. Rill")
    for _ in range(2700):
        entry, proof, card = (str(next(refs)) for _ in range(3))
        letterer, other = rng.sample(lettering_staff, 2)
        panels, alternate = rng.sample(("P1", "P2", "P3", "P1+P3", "P2+P3"), 2)
        work_order = dict(
            letterer=letterer,
            scope=rng.choice((panels, panels, "not itemized")),
            proof=proof,
        )
        overlays = dict(
            letterer=rng.choice((letterer, letterer, letterer, other)),
            scope=rng.choice((panels, panels, panels, alternate)),
        )
        signature = dict(
            author=rng.choice(authors),
            strip=rng.choice(("The Paper Kite", "Milk Cart", "Tin Hat")),
        )
        index = dict(
            author=signature["author"],
            relettering=rng.choice(("none recorded", "unscoped note")),
        )
        yield entry, proof, card, work_order, overlays, signature, index


_ORDERS, _OVERLAYS, _SIGNATURES, _INDEX = {}, {}, {}, {}
for _entry, _proof, _card, _order, _overlay, _signature, _index_row in _fixtures():
    _ORDERS[_entry], _OVERLAYS[_proof] = _order, _overlay
    _SIGNATURES[_card], _INDEX[_entry] = _signature, _index_row


def _order(entry):
    return _ORDERS[entry]


def _overlay(proof):
    return _OVERLAYS[proof]


def _signature(card):
    return _SIGNATURES[card]


def _index(entry):
    return _INDEX[entry]


def _claim(observation):
    return observation["letterer"], observation["scope"]


def _file(entry, proof, letterer, scope):
    order = _ORDERS[entry]
    if proof != order["proof"] or scope == "not itemized":
        return {"status": "not filed: no exact proof and scope"}
    if (letterer, scope) != _claim(order) or (letterer, scope) != _claim(
        _OVERLAYS[proof]
    ):
        return {"status": "not filed: lettering claims disagree"}
    return {"status": "lettering credit filed; original authorship unchanged"}


def _cases(rng, count, *, outcome=None):
    candidates = []
    for entry, proof, card, order, overlay, _, _ in _fixtures():
        branch = (
            "vague"
            if order["scope"] == "not itemized"
            else ("verified" if _claim(order) == _claim(overlay) else "conflict")
        )
        if outcome is None or branch == outcome:
            candidates.append(dict(entry=entry, proof=proof, card=card))
    return rng.sample(candidates, count)


ENTRY = Parameter(("entry", "reprint_ref"))
PROOF = Parameter(("proof", "overlay_ref"))
CARD = Parameter(("card", "original_ref"))
CHANGE = User(
    (
        "On reprint {entry}, file lettering credit only if the work slip and signed overlays agree on who and exactly which panels. Don't touch the strip author.",
        "Add a panel-scoped relettering note for {entry} if production and proof independently corroborate the name and panel set; keep original authorship as is.",
        "For {entry}, update lettering alone if the signed panel marks confirm the full work-slip claim. Leave the existing author field alone.",
    )
)
ORDER = Call("order", entry="{entry}", save_as="order")
OVERLAY = Call("overlay", proof="{order.proof}", save_as="overlay")
SIMULATIONS = {
    key: (direct_case, resolve)
    for key, resolve in (
        ("order", _order),
        ("overlay", _overlay),
        ("signature", _signature),
        ("index", _index),
        ("file", _file),
    )
}
SCHEMA = Schema(
    id="comic_reprint_relettering_attribution_boundary",
    tools=(
        Tool(
            "order",
            ("read_lettering_slip", "get_relettering_claim"),
            (
                "Read the production claim and its proof pointer",
                "Find the named letterer and work-order panel scope",
            ),
            (ENTRY,),
        ),
        Tool(
            "overlay",
            ("inspect_signed_overlays", "read_lettering_proof"),
            (
                "Read letterer and panel scope from signed proof overlays",
                "Inspect the initials and panel marks on proof layers",
            ),
            (PROOF,),
        ),
        Tool(
            "signature",
            ("read_original_signature", "get_first_print_byline"),
            (
                "Read strip authorship from the original print card",
                "Get the original byline, not the reprint letterer",
            ),
            (CARD,),
        ),
        Tool(
            "index",
            ("read_index_credits", "get_reprint_credit_fields"),
            (
                "Read stored authorship and lettering as separate fields",
                "Show original credit and current relettering note",
            ),
            (ENTRY,),
        ),
        Tool(
            "file",
            ("file_relettering_credit", "record_panel_letterer"),
            (
                "File validated panel lettering without changing the author",
                "Record the corroborated person and exact panel set",
            ),
            (
                ENTRY,
                PROOF,
                Parameter(("letterer", "lettering_name")),
                Parameter(("scope", "panel_set")),
            ),
        ),
    ),
    tasks=(
        Task(
            "file_verified_lettering",
            (
                (
                    CHANGE,
                    ORDER,
                    OVERLAY,
                    Call(
                        "file",
                        entry="{entry}",
                        proof="{order.proof}",
                        letterer="{overlay.letterer}",
                        scope="{overlay.scope}",
                    ),
                    Assistant(
                        ("{overlay.letterer}, {overlay.scope}: {result.status}.",)
                    ),
                ),
            ),
            partial(_cases, outcome="verified"),
        ),
        Task(
            "withhold_conflicting_lettering",
            (
                (
                    CHANGE,
                    ORDER,
                    OVERLAY,
                    Assistant(
                        (
                            "Slip: {order.letterer} at {order.scope}; overlays: {overlay.letterer} at {overlay.scope}. No credit changed.",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="conflict"),
        ),
        Task(
            "withhold_unscoped_lettering",
            (
                (
                    CHANGE,
                    ORDER,
                    Assistant(
                        (
                            "The slip names {order.letterer} but doesn't itemize panels. I made no change.",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="vague"),
        ),
        Task(
            "transcribe_overlay_scope",
            (
                (
                    User(
                        (
                            "Read overlays {proof}. Whose marks are signed, and on which panels?",
                            "Which letterer and panel set do the signed layers on proof {proof} show? Don't file a credit.",
                            "Inspect the visible lettering labels on proof {proof}; give me the signer and panels, not the work order.",
                        )
                    ),
                    Call("overlay", proof="{proof}"),
                    Assistant(("Proof marks: {result.letterer}, {result.scope}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_original_author",
            (
                (
                    User(
                        (
                            "For original print card {card}, who is named as strip author? Ignore the reprint lettering.",
                            "Read the first-print byline on {card}; I want the author of the strip itself.",
                            "Who originally signed the strip on card {card}, and what's the strip name?",
                        )
                    ),
                    Call("signature", card="{card}"),
                    Assistant(("{result.author} signed {result.strip}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "report_current_credits",
            (
                (
                    User(
                        (
                            "Show the two credit fields currently on entry {entry}, without consulting proof.",
                            "What does reprint {entry} already have filed for author and lettering?",
                            "Read the index credit fields for {entry} as they stand; don't update them.",
                        )
                    ),
                    Call("index", entry="{entry}"),
                    Assistant(
                        (
                            "Original author: {result.author}; relettering: {result.relettering}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)
