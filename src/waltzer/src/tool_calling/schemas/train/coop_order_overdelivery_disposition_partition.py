"""Partition counted excess without mistaking a disposition note for a count."""

import random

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


_POLICIES = {
    "bulk": 8,
    "ambient": 4,
    "short-life": 2,
    "no-retain": 0,
}


def _fixtures():
    rng = random.Random(83107)
    orders, tallies, notes, recounts = {}, {}, {}, {}
    for ids in zip(*(rng.sample(range(10000, 99999), 240) for _ in range(4))):
        order, tally, note, recount = (
            f"{prefix}-{key}" for prefix, key in zip("OTNR", ids)
        )
        ordered = rng.randint(20, 84)
        count = ordered + rng.choice(
            (rng.randint(-5, 0), rng.randint(1, 12), rng.randint(1, 12))
        )
        policy = rng.choice(tuple(_POLICIES))
        excess = max(0, count - ordered)
        retained = rng.randint(0, min(excess, _POLICIES[policy]))
        pending = rng.randint(0, excess - retained)
        if rng.random() < 0.22:
            retained += rng.randint(1, 9)
        if rng.random() < 0.12:
            pending += rng.randint(1, 6)
        signed = rng.random() < 0.72
        orders[order] = {"ordered": ordered, "tally": tally, "policy": policy}
        tallies[tally] = {"counted": count, "note": note, "recount": recount}
        notes[note] = {
            "hold_logged": pending,
            "retention_requested": retained,
            "signed": "yes" if signed else "no",
        }
        recounts[recount] = count + rng.choice((0, 0, 0, -3, -1, 1, 2))
    return orders, tallies, notes, recounts


_ORDERS, _TALLIES, _NOTES, _RECOUNTS = _fixtures()


def _order(order):
    return _ORDERS[order]


def _tally(tally):
    return _TALLIES[tally]


def _policy(policy):
    return {
        "retain_cap": _POLICIES[policy],
        "rule": (
            "Use accepted-grade counts. Honor signed retention requests only at or below cap. "
            "Holds are pending. The note buckets are disjoint; if their sum exceeds surplus, all surplus is unresolved."
        ),
    }


def _note(note):
    return _NOTES[note]


def _recount(recount):
    return {"counted": _RECOUNTS[recount]}


def _cases(rng, count):
    for order in rng.sample(tuple(_ORDERS), count):
        po = _ORDERS[order]
        tally = po["tally"]
        dock = _TALLIES[tally]
        note = dock["note"]
        proof = _NOTES[note]
        ordered, counted = po["ordered"], dock["counted"]
        cap = _POLICIES[po["policy"]]
        excess = max(counted - ordered, 0)
        request, hold = proof["retention_requested"], proof["hold_logged"]
        retained, pending = 0, 0
        if request + hold > excess:
            why = "The note claims more than the excess."
        else:
            pending = hold
            if proof["signed"] == "yes" and request <= cap:
                retained = request
                why = ""
            elif request and proof["signed"] == "no":
                why = "Retention isn't signed."
            elif request:
                why = "The retention request is over the cap."
            else:
                why = ""
        agreement = (
            "The counts agree."
            if _RECOUNTS[dock["recount"]] == counted
            else "The counts conflict; leave both as recorded."
        )
        partition = (
            f"Counted {counted}: {min(ordered, counted)} fulfill the order; of {excess} excess, "
            f"{retained} retained, {pending} pending and {excess - retained - pending} unresolved."
        )
        yield {
            "order": order,
            "tally": tally,
            "policy": po["policy"],
            "note": note,
            "partition": f"{partition} {why}".strip(),
            "agreement": agreement,
        }


ORDER = Parameter(("order", "po_number"))
TALLY = Parameter(("tally", "dock_count"))
POLICY = Parameter(("policy", "surplus_rule"))
NOTE = Parameter(("note", "disposition_ref"))
RECOUNT = Parameter(("recount", "second_count"))

SIMULATIONS = {
    "order": (direct_case, _order),
    "tally": (direct_case, _tally),
    "policy": (direct_case, _policy),
    "note": (direct_case, _note),
    "recount": (direct_case, _recount),
}

SCHEMA = Schema(
    "coop_order_overdelivery_disposition_partition",
    (
        Tool(
            "order",
            ("read_order_target", "get_purchase_line"),
            (
                "Read ordered units, receiving tally and policy.",
                "Find order quantity and linked receiving references.",
            ),
            (ORDER,),
        ),
        Tool(
            "tally",
            ("read_dock_quantity", "get_receiving_count"),
            (
                "Read the accepted-grade count and linked records.",
                "Find what passed dock inspection before any excess decision.",
            ),
            (TALLY,),
        ),
        Tool(
            "policy",
            ("read_surplus_policy", "get_retention_rule"),
            (
                "Read rules for holding and keeping excess.",
                "Find the retention cap and disposition criteria.",
            ),
            (POLICY,),
        ),
        Tool(
            "note",
            ("read_excess_note", "get_disposition_log"),
            (
                "Read retention request, signature and hold count.",
                "Find documented disposition for the excess.",
            ),
            (NOTE,),
        ),
        Tool(
            "recount",
            ("read_spot_recount", "get_second_tally"),
            (
                "Read a separate physical recount.",
                "Get the independent receiving count for comparison.",
            ),
            (RECOUNT,),
        ),
    ),
    (
        Task(
            "partition",
            (
                (
                    User(
                        (
                            "For {order}, split the dock count into units filling the order and excess retained, pending or unresolved. Don't change records.",
                            "Reconcile {order} under its overdelivery policy. How many units fill the order, and what's the breakdown of the surplus?",
                            "Report on {order}: keep the count intact and apply the disposition rule to the extra stock only.",
                        )
                    ),
                    Call("order", order="{order}", save_as="po"),
                    Call("tally", tally="{po.tally}", save_as="dock"),
                    Call("policy", policy="{po.policy}", save_as="rule"),
                    Call("note", note="{dock.note}", save_as="log"),
                    Assistant(("{partition}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "physical_count",
            (
                (
                    User(
                        (
                            "How many units did we physically count on {tally}? Ignore disposition.",
                            "Pull just the original dock quantity from {tally}, before any holds or decisions.",
                            "What's the receiving count on {tally}, regardless of how much we keep?",
                        )
                    ),
                    Call("tally", tally="{tally}"),
                    Assistant(("The dock counted {result.counted} units.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "policy_rule",
            (
                (
                    User(
                        (
                            "What's the surplus retention cap and rule on {policy}?",
                            "Show me the {policy} policy for deciding what stays and what's pending.",
                            "How does {policy} handle signed retention, holds and conflicting counts?",
                        )
                    ),
                    Call("policy", policy="{policy}"),
                    Assistant(("Cap: {result.retain_cap} units. {result.rule}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "disposition_note",
            (
                (
                    User(
                        (
                            "What did receiving document in excess note {note}? Don't infer what's approved.",
                            "Read the hold quantity, retention request and signature from {note}.",
                            "On {note}, how much was put on hold, how much was requested for retention, and was it signed?",
                        )
                    ),
                    Call("note", note="{note}"),
                    Assistant(
                        (
                            "Hold logged: {result.hold_logged} units. Retention requested: {result.retention_requested} units; signed: {result.signed}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "verify_count",
            (
                (
                    User(
                        (
                            "Verify {tally} using its linked independent recount; don't update quantities.",
                            "Do the two physical measurements for dock tally {tally} match?",
                            "Check whether the spot recount corroborates {tally}; leave disposition out of it.",
                        )
                    ),
                    Call("tally", tally="{tally}", save_as="dock"),
                    Call("recount", recount="{dock.recount}", save_as="second"),
                    Assistant(
                        (
                            "Dock counted {dock.counted}; spot recount found {second.counted}. {agreement}",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)
