"""Resolve fictional bundle purchase evidence to an exact serialized line item."""

from itertools import product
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


MODELS = (
    "Afton-4",
    "Afton-5",
    "Beryl-1",
    "Beryl-2",
    "Dale-2",
    "Dale-3",
    "Tern-6",
    "Tern-7",
)
STORES = ("Canopy", "Elm", "Juniper", "Loam", "Willow")
BUNDLES = (
    "Kitchen",
    "Move-in",
    "Studio",
    "Twin",
    "Weekend",
    "Welcome",
    "Workshop",
    "Year-end",
)


def _fixtures():
    rng = Random(85943)
    purchases, scans, receipts, cases = {}, {}, {}, []
    combinations = list(product(MODELS, STORES, BUNDLES))
    codes = iter(rng.sample(range(10000, 99999), len(combinations) * 6))
    for model, store, bundle in combinations:
        order, serial, alternate, token, alternate_token, scan_ref = (
            str(next(codes)) for _ in range(6)
        )
        sibling = MODELS[MODELS.index(model) ^ 1]
        other_model = rng.choice((model, sibling))
        item, other, extra = map(str, rng.sample(range(1, 8), 3))
        first_net, second_net, extra_net = (
            rng.randrange(90, 340),
            rng.randrange(90, 340),
            rng.randrange(12, 60),
        )
        lines = {
            item: (model, first_net),
            other: (other_model, second_net),
            extra: ("carry tote", extra_net),
        }
        has_receipt = rng.choice((True, True, True, False))
        listed = rng.choice(((item,), (item,), (other,), (), (item, other)))
        verified = {serial: listed, alternate: (other,)}
        receiving = (
            listed
            if rng.getrandbits(1)
            else rng.choice(((item,), (other,), (), (item, other)))
        )
        scans[order] = (
            scan_ref,
            {serial: receiving, alternate: rng.choice(((other,), (item,), ()))},
        )
        summary_total = sum(value for _, value in lines.values()) + rng.randrange(4, 36)
        purchases[order] = (has_receipt, lines, verified, summary_total)
        receipts[token] = (order, serial)
        receipts[alternate_token] = (order, alternate)
        cases.append(
            {
                "order": order,
                "serial": rng.choice((serial, serial, serial, alternate)),
                "line": rng.choice((item, other, extra)),
                "store": store,
                "bundle": bundle,
            }
        )
    return purchases, scans, receipts, cases


PURCHASES, SCANS, RECEIPTS, FIXTURES = _fixtures()
TOKENS = {scope: token for token, scope in RECEIPTS.items()}


def _paper(order):
    present, lines, _, total = PURCHASES[order]
    record = (
        f"itemized receipt on file ({len(lines)} lines)"
        if present
        else "no itemized receipt on file"
    )
    return {"record": f"{record}; order summary total: {total} credits"}


def _line(order, line):
    present, lines, _, _ = PURCHASES[order]
    if not present:
        return {"detail": "Itemized receipt missing."}
    if line not in lines:
        return {"detail": "No such receipt line."}
    model, net = lines[line]
    return {"detail": f"Line {line}: {model}, {net} credits net."}


def _links(order, serial):
    _, _, verified, _ = PURCHASES[order]
    matches = verified.get(serial, ())
    return {"links": ", ".join(sorted(matches)) or "none"}


def _preview(order, serial):
    present, lines, verified, _ = PURCHASES[order]
    matches = verified.get(serial, ())
    if not present:
        choice = "Receipt missing; no purchase line or amount can be reported."
    elif not matches:
        choice = (
            "Receipt on file, but the exact serial has no verified line association."
        )
    elif len(matches) > 1:
        choice = "Conflicting verified links; no unique line can be reported."
    else:
        (line,) = matches
        model, net = lines[line]
        choice = f"Verified link: line {line}, {model}, {net} credits net."
    return {"choice": choice, "receipt": TOKENS.get((order, serial), "not issued")}


def _scan(receipt):
    if receipt not in RECEIPTS:
        return {
            "comparison": "No scoped preview receipt; no receiving scan was matched."
        }
    order, serial = RECEIPTS[receipt]
    present, _, verified, _ = PURCHASES[order]
    reference, scanned = SCANS[order]
    claimed, recorded = set(verified.get(serial, ())), set(scanned.get(serial, ()))
    comparison = (
        "agrees with the serial register"
        if claimed == recorded
        else "conflicts with the serial register"
    )
    observed = ", ".join(sorted(recorded)) or "no line"
    if not present:
        state = "The scan cannot replace the missing receipt."
    elif claimed != recorded:
        state = "Leave allocation unconfirmed."
    elif len(recorded) == 1:
        state = "The receipt line is independently corroborated."
    else:
        state = "No unique receipt line is corroborated."
    return {
        "comparison": f"Receiving log {reference}: {observed}. It {comparison}. {state}"
    }


def _cases(rng, count):
    return rng.sample(FIXTURES, count)


def _task(task_id, prompts, reply, *calls):
    return Task(task_id, ((User(prompts), *calls, Assistant((reply,))),), _cases)


ORDER = Parameter(("order", "purchase_ref"))
SERIAL = Parameter(("serial", "unit_serial"))
PREVIEW = Call("preview", order="{order}", serial="{serial}")

SCHEMA = Schema(
    id="appliance_purchase_bundle_warranty_allocation",
    tools=(
        Tool(
            "preview",
            ("preview_bundle_allocation", "find_serial_receipt_line"),
            (
                "Preview the itemized receipt line and net amount using the exact verified serial link.",
                "Use the receipt and serial register to identify the unit's purchase evidence.",
            ),
            (ORDER, SERIAL),
        ),
        Tool(
            "scan",
            ("compare_receiving_scan", "verify_purchase_line_link"),
            (
                "Check the independently logged receiving scan against a purchase preview receipt.",
                "Verify the register link using the receiving log identified by the preview token.",
            ),
            (Parameter(("receipt", "preview_token")),),
        ),
        Tool(
            "paper",
            ("find_itemized_receipt", "read_receipt_availability"),
            (
                "Read itemized receipt availability and the order summary total, without assigning a serial.",
                "Check purchase-document availability and summary total, not warranty status.",
            ),
            (ORDER,),
        ),
        Tool(
            "line",
            ("read_purchase_line", "lookup_itemized_line"),
            (
                "Read model and net price from one named receipt line, not its serial assignment.",
                "Look up a line number's receipt details without claiming it is the unit's line.",
            ),
            (ORDER, Parameter(("line", "line_number"))),
        ),
        Tool(
            "links",
            ("read_verified_serial_links", "lookup_serial_register"),
            (
                "Read verified retailer links for an exact serial independently of receipt availability.",
                "Inspect the order's serial register without pulling price lines.",
            ),
            (ORDER, SERIAL),
        ),
    ),
    tasks=(
        _task(
            "preview",
            (
                "Preview the purchase line in order {order} for serial {serial}; no receiving check.",
                "Which itemized line belongs to unit {serial} in {order}? Only use verified retailer links and the receipt.",
                "For {order}/{serial}, give me a provisional receipt line, not an order total or warranty decision.",
            ),
            "{result.choice} Preview only.",
            PREVIEW,
        ),
        _task(
            "corroborate",
            (
                "Find the itemized line for {serial} on {order}, then corroborate it with the receiving log.",
                "Check whether purchase evidence for {order}/{serial} is independently supported by the receiving record.",
                "Resolve the warranty purchase line for unit {serial}, order {order}, and verify the serial link against receiving.",
            ),
            "{result.choice} {receiving.comparison}",
            PREVIEW,
            Call("scan", save_as="receiving", receipt="{result.receipt}"),
        ),
        _task(
            "receipt_only",
            (
                "For {store}'s {bundle} order {order}, is there an itemized receipt and what's the summary total?",
                "Check whether {order} has itemized paperwork and read its header total; don't allocate a unit.",
                "Give me the receipt availability and order summary total for {order}, not a warranty line.",
            ),
            "{result.record}. The summary is not a unit price.",
            Call("paper", order="{order}"),
        ),
        _task(
            "named_line",
            (
                "Read line {line} on receipt {order}; I am not asking if it belongs to my unit.",
                "What model and net amount appear at {order}, line {line}, if the receipt is available?",
                "Look up the receipt details for {order} / line {line}; no serial allocation.",
            ),
            "{result.detail} This is a line lookup, not a unit assignment.",
            Call("line", order="{order}", line="{line}"),
        ),
        _task(
            "links_only",
            (
                "What verified register links exist for {serial} on {order}? I don't need the receipt prices.",
                "Read just the serial registration for {order}/{serial}; don't pick an itemized amount.",
                "Which line numbers are associated with exact serial {serial} in order {order}'s register?",
            ),
            "Register lines: {result.links}. This does not establish the itemized amount.",
            Call("links", order="{order}", serial="{serial}"),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "preview": (direct_case, _preview),
    "scan": (direct_case, _scan),
    "paper": (direct_case, _paper),
    "line": (direct_case, _line),
    "links": (direct_case, _links),
}
