"""Distinguish signed paper-prop custody from a later presence observation."""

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
    rng = Random(78941)
    ids = iter(rng.sample(range(1000, 10000), 4000))
    handoffs, receipts, sightings, gaps, objects = {}, {}, {}, {}, {}
    for _ in range(800):
        handoff, receipt, sighting, span, prop = (str(next(ids)) for _ in range(5))
        receiver, alternate = rng.sample(("Kit", "Ren", "Lou", "Jo", "Ash", "Bea"), 2)
        cue = rng.randrange(2, 15)
        later = cue + rng.randrange(3, 6)
        handoffs[handoff] = {
            "prop": prop,
            "due": receiver,
            "cue": cue,
            "ack": receipt,
            "spot": sighting,
            "span": span,
        }
        receipts[receipt] = rng.choice(
            (
                {"signed": True, "by": receiver, "cue": cue},
                {"signed": True, "by": alternate, "cue": cue},
                {"signed": True, "by": receiver, "cue": cue + 1},
                {"signed": False, "by": receiver, "cue": cue},
                {"signed": False, "by": "not entered", "cue": "not entered"},
            )
        )
        place = rng.choice(("prompt desk", "prop shelf", "paper tray"))
        sightings[sighting] = {
            "cue": later,
            "place": place,
            "finding": rng.choice(("present", "not seen", "no entry")),
        }
        gaps[span] = {
            "entry": rng.choice(
                ("no entries", "unsigned note only", "location note only")
            )
        }
        objects[prop] = {
            "label": rng.choice(
                ("paper fish", "paper sun", "paper leaf", "paper badge")
            ),
            "mark": rng.choice(("dot", "ring", "star", "stripe")),
        }
    return handoffs, receipts, sightings, gaps, objects


_HANDOFFS, _RECEIPTS, _SIGHTINGS, _GAPS, _OBJECTS = _fixtures()


def _handoff(handoff):
    return _HANDOFFS[handoff]


def _receipt(receipt):
    return _RECEIPTS[receipt]


def _sighting(sighting):
    return _SIGHTINGS[sighting]


def _gap(span):
    return _GAPS[span]


def _object(object_id):
    return _OBJECTS[object_id]


def _cases(rng, count):
    rows = []
    for handoff, row in _HANDOFFS.items():
        ack = _RECEIPTS[row["ack"]]
        observed = _SIGHTINGS[row["spot"]]
        if not ack["signed"]:
            verdict = (
                "Missing signed acknowledgment"
                if ack["by"] == "not entered"
                else "Acknowledgment unsigned"
            )
        elif (ack["by"], ack["cue"]) != (row["due"], row["cue"]):
            verdict = "Signed receipt does not match the planned transfer"
        else:
            verdict = "Temporary custody confirmed at the handoff cue"
        spot_text = (
            "no observation logged"
            if observed["finding"] == "no entry"
            else observed["finding"]
        )
        rows.append(
            {
                "handoff": handoff,
                "receipt_ref": row["ack"],
                "sighting_ref": row["spot"],
                "span_ref": row["span"],
                "object_id": row["prop"],
                "verdict": verdict,
                "spot_text": spot_text,
            }
        )
    return rng.sample(rows, count)


HANDOFF = Parameter(("handoff", "transfer_ref"))
RECEIPT = Parameter(("receipt", "ack_ref"))
SIGHTING = Parameter(("sighting", "spot_check_ref"))
SPAN = Parameter(("span", "interval_ref"))
OBJECT = Parameter(("object_id", "prop_ref"))
PLAN = Call("handoff", handoff="{handoff}", save_as="plan")
ACK = Call("receipt", receipt="{plan.ack}", save_as="ack")
SPOT = Call("sighting", sighting="{plan.spot}", save_as="spot")
SPAN_READ = Call("gap", span="{plan.span}", save_as="gap")

SIMULATIONS = {
    "handoff": (direct_case, _handoff),
    "receipt": (direct_case, _receipt),
    "sighting": (direct_case, _sighting),
    "gap": (direct_case, _gap),
    "object": (direct_case, _object),
}

SCHEMA = Schema(
    id="puppet_rehearsal_prop_handoff_acknowledgment_gap",
    offer_all_tools=True,
    tools=(
        Tool(
            "handoff",
            ("read_handoff_plan", "lookup_planned_custody"),
            (
                "Read the intended recipient, cue and linked record refs.",
                "Get a planned handoff and its evidence links.",
            ),
            (HANDOFF,),
        ),
        Tool(
            "receipt",
            ("read_custody_ack", "lookup_signed_receipt"),
            (
                "Read the recipient, cue and signature from an acknowledgment.",
                "Look up the receiving desk's custody receipt.",
            ),
            (RECEIPT,),
        ),
        Tool(
            "sighting",
            ("read_presence_check", "lookup_later_sighting"),
            (
                "Read a spot check for presence, not custody.",
                "Retrieve the independent later presence observation.",
            ),
            (SIGHTING,),
        ),
        Tool(
            "gap",
            ("read_interval_log", "lookup_between_cues"),
            (
                "Read the log for the interval between checkpoints.",
                "Check what was filed between handoff and spot check.",
            ),
            (SPAN,),
        ),
        Tool(
            "object",
            ("read_prop_tag", "lookup_paper_object"),
            (
                "Read the paper object's label and identifying mark.",
                "Look up catalog metadata for the exact prop ID.",
            ),
            (OBJECT,),
        ),
    ),
    tasks=(
        Task(
            "report_custody_gap",
            (
                (
                    User(
                        (
                            "For handoff {handoff}, separate confirmed custody, later presence and any gap. Don't change records.",
                            "Read transfer {handoff} end to end. What custody was acknowledged, what was only seen, and what remains undocumented?",
                            "Audit paper-prop handoff {handoff}: distinguish the signed transfer from the later check and note any gaps.",
                        )
                    ),
                    PLAN,
                    ACK,
                    SPOT,
                    SPAN_READ,
                    Assistant(
                        (
                            "{verdict} (planned: {plan.due} at cue {plan.cue}; receipt: {ack.by} at cue {ack.cue}). "
                            "Cue {spot.cue} at {spot.place}: {spot_text}. Between cues: {gap.entry}; continuity not established.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "verify_acknowledgment_only",
            (
                (
                    User(
                        (
                            "Does the acknowledgment confirm handoff {handoff} at the planned cue? Don't infer from a sighting.",
                            "Compare the signed receipt for {handoff} with the intended recipient and cue only.",
                            "For handoff {handoff}, verify whether the signature matches the planned transfer at that cue.",
                        )
                    ),
                    PLAN,
                    ACK,
                    Assistant(
                        (
                            "{verdict}. Planned {plan.due} at cue {plan.cue}; receipt lists {ack.by} at cue {ack.cue}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_receipt",
            (
                (
                    User(
                        (
                            "Read acknowledgment {receipt_ref}; give its recorded name, cue and signature status.",
                            "What's actually entered on custody receipt {receipt_ref}?",
                            "Pull the acknowledgment fields on receipt {receipt_ref} only.",
                        )
                    ),
                    Call("receipt", receipt="{receipt_ref}"),
                    Assistant(
                        (
                            "Receipt {receipt_ref}: name {result.by}; cue {result.cue}; signed: {result.signed}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_presence_only",
            (
                (
                    User(
                        (
                            "Was the paper prop seen in check {sighting_ref}? No custody inference, please.",
                            "Give me the cue, location and observation for spot check {sighting_ref}.",
                            "Read presence observation {sighting_ref}, not the transfer record.",
                        )
                    ),
                    Call("sighting", sighting="{sighting_ref}", save_as="spot"),
                    Assistant(
                        (
                            "Cue {spot.cue}, {spot.place}: {spot_text}. This is a presence check, not a custody receipt.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_interval",
            (
                (
                    User(
                        (
                            "What entries exist in custody interval log {span_ref}?",
                            "Read the intervening notes in span {span_ref} without filling in any gaps.",
                            "Look at interval {span_ref} only; does it document custody between cues?",
                        )
                    ),
                    Call("gap", span="{span_ref}"),
                    Assistant(
                        (
                            "Interval {span_ref}: {result.entry}. No documented custody for that span.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "identify_tag",
            (
                (
                    User(
                        (
                            "Read the label and mark on paper prop {object_id}.",
                            "Which catalog label and identifying mark go with object {object_id}?",
                            "I need the inventory tag for exact prop ID {object_id}, not a custody report.",
                        )
                    ),
                    Call("object", object_id="{object_id}"),
                    Assistant(
                        ("Prop {object_id}: {result.label}, mark {result.mark}.",)
                    ),
                ),
            ),
            _cases,
        ),
    ),
)
