"""Check tagged body and nib stock independently of the bench assembly card."""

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


_OUTCOMES = (
    "ready",
    "held",
    "already_linked",
    "body_mismatch",
    "nib_mismatch",
    "both_mismatch",
)
_MODELS = ("Reed", "Linework", "Silt", "Plover", "Rook", "Estuary", "Orchard", "Gable")
_FINISHES = ("clear", "slate", "copper", "fern", "ivory", "plum")
_GRADES = ("EF", "F", "M", "B", "stub", "left oblique")


def _fixtures():
    rng = Random(577329)
    outcomes = list(_OUTCOMES) * 224
    rng.shuffle(outcomes)
    ids = iter(rng.sample(range(0x100000, 0x1000000), len(outcomes) * 12))
    for outcome in outcomes:
        (
            card,
            body_tag,
            nib_tag,
            body,
            nib,
            alt_body_tag,
            alt_nib_tag,
            alt_body,
            alt_nib,
            other_bound,
            permit,
            receipt,
        ) = (f"{next(ids):06X}" for _ in range(12))
        model, finish, grade = (
            rng.choice(_MODELS),
            rng.choice(_FINISHES),
            rng.choice(_GRADES),
        )
        body_stock = {
            body_tag: {
                "stock": body,
                "model": model,
                "finish": finish,
                "drawer": rng.randint(1, 48),
            },
            alt_body_tag: {
                "stock": alt_body,
                "model": model,
                "finish": finish,
                "drawer": rng.randint(1, 48),
            },
        }
        nib_stock = {
            nib_tag: {
                "stock": nib,
                "grade": grade,
                "metal": rng.choice(("steel", "14k", "18k")),
                "tray": rng.randint(1, 48),
            },
            alt_nib_tag: {
                "stock": alt_nib,
                "grade": grade,
                "metal": rng.choice(("steel", "14k", "18k")),
                "tray": rng.randint(1, 48),
            },
        }
        planned = {"body": body, "nib": nib}
        observed_body = (
            alt_body_tag if outcome in ("body_mismatch", "both_mismatch") else body_tag
        )
        observed_nib = (
            alt_nib_tag if outcome in ("nib_mismatch", "both_mismatch") else nib_tag
        )
        linked = nib if outcome == "already_linked" else None
        hold = None
        if outcome == "held":
            hold = rng.choice(
                (
                    "fit gauge pending",
                    "bench ticket locked",
                    "nib on quality hold",
                    "body has another nib link",
                )
            )
            if hold == "body has another nib link":
                linked = other_bound
        yield (
            card,
            (
                planned,
                body_stock,
                nib_stock,
                observed_body,
                observed_nib,
                linked,
                hold,
                permit,
                receipt,
                outcome,
            ),
        )


_CARDS = dict(_fixtures())
_BODIES = {tag: stock for row in _CARDS.values() for tag, stock in row[1].items()}
_NIBS = {tag: stock for row in _CARDS.values() for tag, stock in row[2].items()}
_PERMITS = {row[7]: card for card, row in _CARDS.items()}


def _card(card):
    return _CARDS[card][0]


def _body(body_tag):
    return _BODIES[body_tag]


def _nib(nib_tag):
    return _NIBS[nib_tag]


def _preview(card, body, nib):
    planned, body_stock, nib_stock, body_tag, nib_tag, linked, hold, permit, _, _ = (
        _CARDS[card]
    )
    if not (
        body == planned["body"] == body_stock[body_tag]["stock"]
        and nib == planned["nib"] == nib_stock[nib_tag]["stock"]
    ):
        return {"status": "stock does not match card"}
    if linked == nib:
        return {"status": "already linked"}
    if hold:
        return {"status": "blocked", "reason": hold}
    return {"status": "eligible", "permit": permit}


def _link(permit):
    card = _PERMITS.get(permit)
    if card is None:
        return {"status": "refused"}
    _, _, _, body_tag, nib_tag, _, _, _, receipt, _ = _CARDS[card]
    if (
        _preview(card, _body(body_tag)["stock"], _nib(nib_tag)["stock"]).get("permit")
        != permit
    ):
        return {"status": "refused"}
    return {"status": "linked", "receipt": receipt}


def _cases(rng, count, *, outcome=None):
    pool = [
        card for card, row in _CARDS.items() if outcome is None or row[-1] == outcome
    ]
    for card in rng.sample(pool, count):
        _, _, _, body_tag, nib_tag, *_ = _CARDS[card]
        yield {"card": card, "body_tag": body_tag, "nib_tag": nib_tag}


CARD_READ = Call("card", card="{card}", save_as="plan")
BODY_READ = Call("body", body_tag="{body_tag}", save_as="body_scan")
NIB_READ = Call("nib", nib_tag="{nib_tag}", save_as="nib_scan")
PREVIEW = Call(
    "preview",
    card="{card}",
    body="{body_scan.stock}",
    nib="{nib_scan.stock}",
    save_as="gate",
)
LINK = User(
    (
        "On assembly card {card}, link the body under tag {body_tag} and nib under tag {nib_tag} only if their separate stock IDs match the card and the dry run allows it. Don't merge stock.",
        "Body tag {body_tag}, nib tag {nib_tag}, card {card}. Verify both stock identities against the card. If both match and the preview clears, record the association only.",
        "Save an assembly link for {card} only after the registries for body tag {body_tag} and nib tag {nib_tag} agree with its assignments and the preview is eligible. Leave stock alone.",
    )
)


def _review(outcome):
    steps = (LINK, CARD_READ, BODY_READ, NIB_READ)
    if outcome == "ready":
        steps += (PREVIEW, Call("link", permit="{gate.permit}"))
        reply = "Linked body {body_scan.stock} and nib {nib_scan.stock} on {card}, without merging stock. Receipt {result.receipt}."
    elif outcome == "held":
        steps += (PREVIEW,)
        reply = "Both stock records match the card, but the link is blocked: {gate.reason}. No change."
    elif outcome == "already_linked":
        steps += (PREVIEW,)
        reply = "The stock IDs match and are already linked on {card}. No change."
    elif outcome == "body_mismatch":
        reply = "No link: the tag identifies body {body_scan.stock}, not the card's {plan.body}. The nib matches."
    elif outcome == "nib_mismatch":
        reply = "No link: the tag identifies nib {nib_scan.stock}, not the card's {plan.nib}. The body matches."
    else:
        reply = "No link: the scans give body {body_scan.stock} and nib {nib_scan.stock}; the card has {plan.body} and {plan.nib}."
    return Task(
        outcome, ((*steps, Assistant((reply,))),), partial(_cases, outcome=outcome)
    )


def _read(task_id, prompts, call, reply):
    return Task(task_id, ((User(prompts), call, Assistant((reply,))),), _cases)


CARD = Parameter(("card", "assembly_ref"))
SCHEMA = Schema(
    id="fountain_pen_catalog_nib_unit_identity",
    offer_all_tools=True,
    tools=(
        Tool(
            "card",
            ("read_assembly_card", "assembly_assignments"),
            (
                "Read an assembly card's assigned stock IDs.",
                "Get the planned body and nib IDs, not bench tag scans.",
            ),
            (CARD,),
        ),
        Tool(
            "body",
            ("body_stock_by_tag", "scan_body_stock"),
            (
                "Read the body stock record behind a physical tag.",
                "Resolve a body tag without reading its assembly card.",
            ),
            (Parameter(("body_tag", "barrel_tag")),),
        ),
        Tool(
            "nib",
            ("nib_stock_by_tag", "read_nib_tag"),
            (
                "Read a tagged nib unit's independent stock record.",
                "Resolve the stock ID and grade of a scanned nib.",
            ),
            (Parameter(("nib_tag", "unit_tag")),),
        ),
        Tool(
            "preview",
            ("preview_assembly_link", "check_bench_link"),
            (
                "Dry-run the exact body/nib association on a card.",
                "Check holds and existing links without saving.",
            ),
            (CARD, Parameter(("body", "body_stock")), Parameter(("nib", "nib_stock"))),
        ),
        Tool(
            "link",
            ("link_assigned_units", "record_assembly_link"),
            (
                "Save only the assembly link bound to a permit.",
                "Attach two stock records using the preview permit; preserve both IDs.",
            ),
            (Parameter(("permit", "link_ticket")),),
        ),
    ),
    tasks=(
        *(_review(outcome) for outcome in _OUTCOMES),
        _read(
            "card_only",
            (
                "Give me the planned stock IDs on card {card}.",
                "Read the body and nib assignments for {card} as recorded.",
                "What's on assembly card {card}? Just the assigned body and nib, not the tag scans.",
            ),
            CARD_READ,
            "Assigned body {plan.body}; assigned nib {plan.nib}.",
        ),
        _read(
            "body_only",
            (
                "Find the stock record for body tag {body_tag}.",
                "Read the barrel tag {body_tag} as a body, not a complete pen.",
                "What model, finish and drawer are listed for the body wearing {body_tag}?",
            ),
            BODY_READ,
            "Body {body_scan.stock}: {body_scan.finish} {body_scan.model}, drawer {body_scan.drawer}.",
        ),
        _read(
            "nib_only",
            (
                "Find the independent nib stock for tag {nib_tag}.",
                "Read nib unit {nib_tag}, including its grade and tray.",
                "Which nib stock ID sits behind physical tag {nib_tag}?",
            ),
            NIB_READ,
            "Nib {nib_scan.stock}: {nib_scan.grade} {nib_scan.metal}, tray {nib_scan.tray}.",
        ),
    ),
)
SIMULATIONS = {
    key: (direct_case, resolve)
    for key, resolve in (
        ("card", _card),
        ("body", _body),
        ("nib", _nib),
        ("preview", _preview),
        ("link", _link),
    )
}
