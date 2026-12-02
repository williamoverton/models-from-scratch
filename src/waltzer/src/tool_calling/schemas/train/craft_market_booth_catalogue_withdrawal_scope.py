"""Scope simulated withdrawals to one booth card or one event catalogue entry."""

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

_DISPLAY = "display only"
_CATALOGUE = "event catalogue"
_SCOPES = (_DISPLAY, _CATALOGUE)
_LABELS = {
    "card": "booth card",
    "catalogue": "event catalogue entry",
    "other_event": "other event listing",
    "same_title": "separate same-title entry",
}
_REMOVED = {_DISPLAY: ("card",), _CATALOGUE: ("card", "catalogue")}
_UNRELATED = ("other_event", "same_title")


def _fixtures():
    rng = Random(88913)
    refs = iter(rng.sample(range(0x100000, 0xFFFFFF), 3072 * 3))
    for index in range(3072):
        event = f"{('Cedar', 'Ash', 'Vale')[index // 1024]} {index % 1024 + 1}"
        sku = rng.choice(("TN9", "MH3", "FL4", "BZ2", "TS7", "KG6"))
        entry, neighbor, order = (f"{next(refs):x}" for _ in range(3))
        revision = rng.randint(2, 12)
        scope = rng.choice(_SCOPES)
        permit = dict(
            entry=entry if rng.random() < 0.85 else neighbor,
            scope=scope,
            signed=rng.random() < 0.80,
            revision=revision - (rng.random() < 0.16),
            remove="booth card"
            if scope == _DISPLAY
            else "event entry and its attached card",
        )
        before = {
            "card": True,
            "catalogue": True,
            "other_event": True,
            "same_title": True,
        }
        absent = rng.choice(_UNRELATED)
        if index % 3 == 0:
            before[absent] = False
        if index % 3 == 2:
            for key in _UNRELATED:
                before[key] = rng.random() < 0.90
            current = {
                "card": rng.random() < 0.20,
                "catalogue": rng.random() < 0.50,
                "other_event": rng.random() < 0.90,
                "same_title": rng.random() < 0.90,
            }
        else:
            current = before | dict.fromkeys(_REMOVED[scope], False)
            current[absent] = False
        snapshot = {"archived_before_withdrawal": before, "current": current}
        inventory = dict(
            entry=entry, revision=revision, order=order, same_title_entry=neighbor
        )
        yield event, sku, inventory, permit, snapshot


_INVENTORY = {}
_ENTRIES = {}
_PERMITS = {}
_PUBLIC = {}
for event, sku, inventory, permit, snapshot in _fixtures():
    _INVENTORY[event, sku] = inventory
    _ENTRIES[inventory["entry"]] = inventory
    _PERMITS[inventory["order"]] = permit
    _PUBLIC[event, sku] = snapshot


def _inventory(event, sku):
    return _INVENTORY[event, sku]


def _permit(order):
    return _PERMITS[order]


def _public(event, sku):
    return _PUBLIC[event, sku]


def _problem(entry, order, scope):
    inventory = _ENTRIES[entry]
    permit = _permit(order)
    problems = []
    if permit["entry"] != entry:
        problems.append("order names another entry")
    if permit["revision"] != inventory["revision"]:
        problems.append("order is for a different revision")
    if not permit["signed"]:
        problems.append("order is unsigned")
    if permit["scope"] != scope:
        problems.append(f"order covers {permit['scope']}, not {scope}")
    return "; ".join(problems)


def _effect(scope):
    removed = [_LABELS[key] for key in _REMOVED[scope]]
    retained = [label for key, label in _LABELS.items() if key not in _REMOVED[scope]]
    return f"Remove {', '.join(removed)}; leave {', '.join(retained)} unchanged"


def _preview(entry, order, scope):
    problem = _problem(entry, order, scope)
    return {"summary": "Ineligible: " + problem if problem else _effect(scope)}


def _simulate(entry, order, scope):
    problem = _problem(entry, order, scope)
    if problem:
        return {"blocked": problem}
    return {"simulated": _effect(scope)}


def _readback(snapshot, scope, problem):
    if problem:
        return "other", f"I can't verify a withdrawal to that scope: {problem}."
    before = snapshot["archived_before_withdrawal"]
    current = snapshot["current"]
    facts = []
    mismatches = []
    for key, label in _LABELS.items():
        was_visible, is_visible = before[key], current[key]
        if key in _REMOVED[scope]:
            expected = False
            status = "still visible" if is_visible else "absent as required"
        else:
            expected = was_visible
            if was_visible:
                status = (
                    "still visible"
                    if is_visible
                    else "was visible before and is now absent"
                )
            else:
                status = (
                    "was absent before and is now visible"
                    if is_visible
                    else "already absent and still absent"
                )
        if is_visible != expected:
            mismatches.append(key)
        facts.append(f"{label}: {status}")
    if not mismatches:
        kind = (
            "untouched_absence"
            if any(not before[key] for key in _UNRELATED)
            else "other"
        )
        prefix = "Live visibility matches the authorized scope"
    else:
        only_unrelated_loss = (
            len(mismatches) == 1
            and mismatches[0] in _UNRELATED
            and before[mismatches[0]]
        )
        kind = "wrong_removal" if only_unrelated_loss else "other"
        prefix = "Live visibility differs from the authorized scope"
    return kind, f"{prefix}: {'; '.join(facts)}."


def _cases(rng, count, *, scope=None, eligible=None, readback=None):
    candidates = []
    for (event, sku), inventory in _INVENTORY.items():
        requested = scope if scope is not None else rng.choice(_SCOPES)
        order = inventory["order"]
        problem = _problem(inventory["entry"], order, requested)
        if eligible is not None and eligible != (not problem):
            continue
        case = dict(event=event, sku=sku, scope=requested, order=order, problem=problem)
        if readback is not None:
            kind, verdict = _readback(_PUBLIC[event, sku], requested, problem)
            if kind != readback:
                continue
            case["verdict"] = verdict
        candidates.append(case)
    return rng.sample(candidates, count)


EVENT = Parameter(("event", "market_label"))
SKU = Parameter(("sku", "product_code"))
ENTRY = Parameter(("entry", "catalogue_ref"))
ORDER = Parameter(("order", "withdrawal_order_ref"))
SCOPE = Parameter(("scope", "requested_removal"))
LOOKUP = Call("inventory", event="{event}", sku="{sku}", save_as="item")
PERMIT = Call("permit", order="{item.order}", save_as="permit")
ARGS = {"entry": "{item.entry}", "order": "{item.order}", "scope": "{scope}"}
CHANGE = User(
    (
        "Simulate a {scope} withdrawal for {sku} at {event}, only if a signed order covers that exact scope and current entry revision. Keep unrelated listings.",
        "For {event}'s {sku}, run the {scope} withdrawal in the sandbox if its signed order matches the entry, revision and scope. No fallback scope.",
        "Apply a {scope} removal in simulation for {sku} at {event}. Go ahead only with a signed current order for that entry and exact scope.",
    )
)
VERIFY = (
    User(
        (
            "Does live visibility for {sku} at {event} match the signed plan for a {scope} withdrawal? Compare the before and current views for unrelated listings.",
            "Compare the public history of {event}'s {sku} with the current signed order for {scope} removal, including listings meant to stay unchanged. Read only.",
            "Verify the {scope} withdrawal of {sku} at {event} using the archived and current public snapshots and exact signed order. Don't fix anything.",
        )
    ),
    Call("public", event="{event}", sku="{sku}", save_as="public"),
    LOOKUP,
    PERMIT,
    Assistant(("{verdict}",)),
)


def _change(ok):
    if not ok:
        return (
            CHANGE,
            LOOKUP,
            PERMIT,
            Assistant(("Didn't simulate the withdrawal: {problem}.",)),
        )
    return (
        CHANGE,
        LOOKUP,
        PERMIT,
        Call("simulate", **ARGS),
        Assistant(("Simulation only: {result.simulated}. No live change.",)),
    )


SIMULATIONS = {
    key: (direct_case, resolver)
    for key, resolver in (
        ("inventory", _inventory),
        ("permit", _permit),
        ("public", _public),
        ("preview", _preview),
        ("simulate", _simulate),
    )
}
SCHEMA = Schema(
    id="craft_market_booth_catalogue_withdrawal_scope",
    tools=(
        Tool(
            "inventory",
            ("withdrawal_listing_index", "market_catalogue_entry"),
            (
                "Find exact event item, revision, and linked withdrawal order.",
                "Read the matched listing and distinguish a separate same-title entry.",
            ),
            (EVENT, SKU),
        ),
        Tool(
            "permit",
            ("withdrawal_order", "read_removal_approval"),
            (
                "Read the order's signed status, entry, revision, and authorized scope.",
                "Open one withdrawal authorization record by ref.",
            ),
            (ORDER,),
        ),
        Tool(
            "public",
            ("published_listing_state", "live_market_presence"),
            (
                "Compare the archived pre-withdrawal and current visibility of the booth card, event catalogue entry, and unrelated listings.",
                "Read public listing visibility before the withdrawal and now, separately from the withdrawal order.",
            ),
            (EVENT, SKU),
        ),
        Tool(
            "preview",
            ("preview_market_withdrawal", "dry_run_listing_removal"),
            (
                "Check eligibility and expected effect without applying anything.",
                "Preview display only (card) or event catalogue (entry and attached card).",
            ),
            (ENTRY, ORDER, SCOPE),
        ),
        Tool(
            "simulate",
            ("simulate_market_withdrawal", "apply_removal_in_sandbox"),
            (
                "Apply only the signed scope in simulation: card alone or event entry with its card.",
                "Simulate a withdrawal for one authorized listing; never change other entries.",
            ),
            (ENTRY, ORDER, SCOPE),
        ),
    ),
    tasks=(
        *(
            Task(
                f"{label}_{ok}",
                (_change(ok),),
                partial(_cases, scope=scope, eligible=ok),
            )
            for label, scope in (("display", _DISPLAY), ("catalogue", _CATALOGUE))
            for ok in (True, False)
        ),
        Task(
            "preview",
            (
                (
                    User(
                        (
                            "Preview a {scope} withdrawal of {sku} at {event}, including anything that blocks it. Don't apply it even in the sandbox.",
                            "What would {scope} removal of {event}'s {sku} change or leave alone? Preview only.",
                            "Show the dry-run eligibility and impact of a {scope} withdrawal for {sku} at {event}. No simulated application.",
                        )
                    ),
                    LOOKUP,
                    Call("preview", **ARGS),
                    Assistant(("Preview: {result.summary}. Nothing applied.",)),
                ),
            ),
            _cases,
        ),
        *(
            Task(f"verify_{kind}", (VERIFY,), partial(_cases, readback=kind))
            for kind in ("untouched_absence", "wrong_removal", "other")
        ),
        Task(
            "order",
            (
                (
                    User(
                        (
                            "Open withdrawal order {order}. I need the signed status and exact scope, not an action.",
                            "Which scope and revision does order {order} name, and is it signed?",
                            "Read the withdrawal approval {order}. Tell me what it covers and whether it was signed.",
                        )
                    ),
                    Call("permit", order="{order}"),
                    Assistant(
                        (
                            "Order {order}: {result.scope}, entry {result.entry} revision {result.revision}; signed: {result.signed}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "unclear",
            (
                (
                    User(
                        (
                            "I'd like to take {sku} at {event} down. Can you check the listing first?",
                            "Look up {sku} at {event} before we decide what to take down.",
                            "Check the entry for {event}'s {sku}; I'm considering removing it but haven't chosen where.",
                        )
                    ),
                    LOOKUP,
                    Assistant(
                        (
                            "I found entry {item.entry}; the other same-title entry is {item.same_title_entry}. Should I consider the booth card alone, or the event catalogue entry and its attached card? Nothing removed.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)
