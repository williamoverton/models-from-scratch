"""Place an insertion using stable IDs after a separate fictional proof edit."""

from functools import partial
from random import Random
from typing import NamedTuple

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


class Slip(NamedTuple):
    insert_id: str
    text: str
    anchor: str
    side: str
    edit: str
    handoff: tuple[str, str] | None
    revision: str
    current: tuple[tuple[str, str], ...]
    target: tuple[str, str] | None
    expected: tuple[str, ...]
    observed: tuple[str, ...]


def _place(order, item, boundary):
    anchor, side = boundary
    index = order.index(anchor) + (side == "after")
    return order[:index] + (item,) + order[index:]


def _compositor_order(order, insert, anchor, side):
    """Capture layout order, including builds that lost or moved the marker."""
    seen = []
    for token in order:
        if token == anchor and side == "before":
            seen.append(insert)
        seen.append(token)
        if token == anchor and side == "after":
            seen.append(insert)
    return tuple(seen)


def _records():
    rng = Random(89621)
    copies = (
        ("rain", "on", "rain", "again", "above", "softly"),
        ("we", "kept", "walking", "home", "went", "slowly"),
        ("blue", "glass", "below", "stairs", "light", "quietly"),
        ("salt", "on", "the", "sill", "by", "only"),
    )
    for ref in rng.sample(range(1000, 9999), 180):
        left, anchor, middle, right, insert = map(str, rng.sample(range(11, 99), 5))
        a, original, c, d, replacement, text = rng.choice(copies)
        side = rng.choice(("before", "after"))
        route = rng.choice(("retained", "handoff", "unassigned"))
        handoff = None
        current = ((left, a), (middle, c), (right, d))
        if route == "retained":
            edit = f"{anchor}: {original} → {replacement}; kept ID"
            target = (anchor, side)
            current = current[:1] + ((anchor, replacement),) + current[1:]
        else:
            edit = f"deleted {anchor}"
            if route == "handoff":
                handoff = rng.choice(((left, "after"), (right, "before")))
                if rng.choice((True, False)):
                    current = tuple(item for item in current if item[0] != handoff[0])
            target = (
                handoff
                if handoff and any(token == handoff[0] for token, _ in current)
                else None
            )
        order = tuple(token for token, _ in current)
        expected = _place(order, insert, target) if target else order
        print_anchor, print_side = rng.choice(
            (target or ("", ""), ("", ""), (right, "after"))
        )
        observed = _compositor_order(order, insert, print_anchor, print_side)
        revision = str(rng.randrange(1000, 9999))
        yield (
            str(ref),
            Slip(
                insert,
                text,
                anchor,
                side,
                edit,
                handoff,
                revision,
                current,
                target,
                expected,
                observed,
            ),
        )


_SLIPS = dict(_records())


def _order(ids):
    return " ".join(ids)


def _insertion(slip):
    record = _SLIPS[slip]
    return {
        "id": record.insert_id,
        "text": record.text,
        "anchor": record.anchor,
        "side": record.side,
    }


def _prior_edit(slip):
    record = _SLIPS[slip]
    handoff = record.handoff
    return {
        "done": record.edit,
        "anchor": handoff[0] if handoff else "none",
        "side": handoff[1] if handoff else "none",
    }


def _proof(slip):
    record = _SLIPS[slip]
    return {
        "revision": record.revision,
        "tokens": " ".join(f"{token}:{word}" for token, word in record.current),
    }


def _stage(slip, revision, anchor, side):
    record = _SLIPS[slip]
    if revision != record.revision or (anchor, side) != record.target:
        raise ValueError("boundary is not authorized on this working revision")
    return {
        "order": _order(
            _place(
                tuple(token for token, _ in record.current),
                record.insert_id,
                (anchor, side),
            )
        )
    }


def _export(slip):
    return {"order": _order(_SLIPS[slip].observed)}


def _cases(rng, count, *, route=None, agrees=None):
    eligible = []
    for slip, record in _SLIPS.items():
        if record.handoff:
            status = "handoff" if record.target else "handoff_missing"
        else:
            status = "retained" if record.target else "unassigned"
        if route is not None and status != route:
            continue
        if agrees is not None and (
            record.target is None or agrees != (record.expected == record.observed)
        ):
            continue
        eligible.append(dict(slip=slip, expected=_order(record.expected)))
    return rng.choices(eligible, k=count)


SLIP = Parameter(("slip", "insert_slip"))
NOTE = Call("insertion", slip="{slip}", save_as="note")
EDIT = Call("edit", slip="{slip}", save_as="prior")
PROOF = Call("proof", slip="{slip}", save_as="page")
STAGE = User(
    (
        "Stage the insert from {slip} after checking the completed edit and current proof. Use its marked side if the ID survives, otherwise only a signed handoff. Don't change the completed edit.",
        "Place {slip}'s insertion locally on its marked side if the anchor survives, or at a live signed fallback. Check the current proof and don't pick a substitute.",
        "For {slip}, check what the separate edit left behind. Stage the insert at its original boundary if intact, or the signed fallback if deleted. If neither works, leave it pending.",
    )
)
VERIFY = User(
    (
        "Check if {slip}'s existing export has the signed insertion in the right place without reordering the edited proof. Read only.",
        "Compare the token order in {slip}'s export with the working proof plus the authorized insertion. Don't fix differences.",
        "Audit the rendered token order for the signed placement on {slip}, including the tokens from the completed edit. No staging.",
    )
)


def _stage_trace(route):
    steps = (STAGE, NOTE, EDIT, PROOF)
    if route == "unassigned":
        return (
            *steps,
            Assistant(
                (
                    "Still pending: {note.anchor} is gone and no replacement boundary is signed.",
                )
            ),
        )
    if route == "handoff_missing":
        return (
            *steps,
            Assistant(
                (
                    "Still pending: signed fallback {prior.anchor} is absent from working proof {page.revision}. No substitute was used.",
                )
            ),
        )
    source = "prior" if route == "handoff" else "note"
    anchor, side = "{" + source + ".anchor}", "{" + source + ".side}"
    return (
        *steps,
        Call(
            "stage", slip="{slip}", revision="{page.revision}", anchor=anchor, side=side
        ),
        Assistant(
            (
                f"Staged '{{note.text}}' {side} {anchor}. New token order: {{result.order}}.",
            )
        ),
    )


def _verify_trace(agrees):
    reply = (
        "Export agrees with the signed placement and prior edit: {actual.order}."
        if agrees
        else "Order mismatch: expected {expected}; export shows {actual.order}. No edit made."
    )
    return (
        VERIFY,
        NOTE,
        EDIT,
        PROOF,
        Call("export", slip="{slip}", save_as="actual"),
        Assistant((reply,)),
    )


SIMULATIONS = {
    "insertion": (direct_case, _insertion),
    "edit": (direct_case, _prior_edit),
    "proof": (direct_case, _proof),
    "stage": (direct_case, _stage),
    "export": (direct_case, _export),
}

SCHEMA = Schema(
    id="literary_copy_slip_insert_boundary_handoff",
    offer_all_tools=True,
    tools=(
        Tool(
            "insertion",
            ("read_insert_mark", "insert_instruction"),
            (
                "Read insertion text, token ID, anchor and side.",
                "Get the original insertion boundary and text.",
            ),
            (SLIP,),
        ),
        Tool(
            "edit",
            ("read_prior_edit", "signed_boundary_handoff"),
            (
                "Read the completed edit and signed fallback boundary.",
                "Check anchor disposition and any authorized handoff.",
            ),
            (SLIP,),
        ),
        Tool(
            "proof",
            ("read_edited_tokens", "working_copy_tokens"),
            (
                "Read working revision and surviving tokens.",
                "Get the current proof revision and token IDs in order.",
            ),
            (SLIP,),
        ),
        Tool(
            "stage",
            ("stage_insert", "place_at_boundary"),
            (
                "Stage at the specified side of a live token on a working revision.",
                "Insert only the marked text at a surviving ID on the specified revision.",
            ),
            (
                SLIP,
                Parameter(("revision", "working_revision")),
                Parameter(("anchor", "token_id")),
                Parameter(("side", "before_or_after")),
            ),
        ),
        Tool(
            "export",
            ("read_insert_export", "rendered_token_order"),
            (
                "Read token order from an independent export.",
                "Get the observed order, not the plan.",
            ),
            (SLIP,),
        ),
    ),
    tasks=(
        *(
            Task(route, (_stage_trace(route),), partial(_cases, route=route))
            for route in ("retained", "handoff", "handoff_missing", "unassigned")
        ),
        Task(
            "original_boundary",
            (
                (
                    User(
                        (
                            "Where was the insertion on {slip} originally marked? Don't look at the later edit.",
                            "Read the original insertion on {slip}, including text, token ID and side of its anchor.",
                            "Transcribe slip {slip}'s insertion mark exactly, without placing it.",
                        )
                    ),
                    NOTE,
                    Assistant(
                        (
                            "Insert '{note.text}' as token {note.id} {note.side} {note.anchor}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "completed_edit",
            (
                (
                    User(
                        (
                            "What was done in the separate edit on {slip}, and is a fallback signed?",
                            "Read just the completed edit and boundary handoff for {slip}.",
                            "Did the prior edit for {slip} retain its anchor ID? List any signed fallback without using it.",
                        )
                    ),
                    EDIT,
                    Assistant(
                        (
                            "Prior edit: {prior.done}. Fallback anchor / side: {prior.anchor} / {prior.side}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "edited_proof",
            (
                (
                    User(
                        (
                            "Read the edited words and IDs on {slip} before inserting anything.",
                            "Show the working token sequence for {slip}, without carrying out the insertion.",
                            "Which tokens are currently present on {slip}, in order? No staging.",
                        )
                    ),
                    PROOF,
                    Assistant(("Current proof: {page.tokens}.",)),
                ),
            ),
            _cases,
        ),
        *(
            Task(task, (_verify_trace(agrees),), partial(_cases, agrees=agrees))
            for task, agrees in (
                ("order_matches", True),
                ("order_differs", False),
            )
        ),
    ),
)
